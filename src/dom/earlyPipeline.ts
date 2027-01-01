import {
  type Camera,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  type BufferGeometry,
  type Material,
  Mesh,
  type Object3D,
  PerspectiveCamera,
  RedFormat,
  type RenderTarget,
  type WebGPURenderer,
} from 'three/webgpu'

import { prepareBatchAtlas } from '../atlas/buildAtlas.js'
import { atlasDevice, onPlatform, onWebGpu } from '../atlas/coldAtlas.js'
import type { DomLayoutSnapshot, SdfAtlas, TextBatchOptions } from '../types.js'

/** What `render()` calls, in Three.js r187 and r188. */
interface Internals {
  getMRT(): object | null
  /** The target behind the canvas; `null` while the app draws into one of its own. */
  _getFrameBufferTarget(): RenderTarget | null
  _renderScene(scene: Object3D, camera: Camera): void
}

/**
 * Let the driver build the first pipeline during capture. Three retires a pipeline with
 * the last object using it, so keep the empty mesh (no caller data) with the renderer.
 * Metal's pipeline setup is already cheaper than this speculative draw.
 */
export function startTextPipeline(
  renderer: WebGPURenderer,
  drawn: WeakMap<WebGPURenderer, Object3D>,
  options: Readonly<Record<string, unknown>>,
  create: (layout: DomLayoutSnapshot, atlas: SdfAtlas) => Object3D,
): void {
  if (
    drawn.has(renderer) ||
    !onWebGpu(renderer) ||
    !(
      onPlatform(/^Win/) ||
      /^(arm|qualcomm)$/.test(atlasDevice(renderer)?.adapterInfo?.vendor ?? '')
    ) ||
    // Never run application callbacks or keep the caller's resources on a speculative draw.
    options['fill'] ||
    options['vertex'] ||
    options['outline'] ||
    options['dropShadow'] ||
    (options['sharedAtlas'] as SdfAtlas | undefined)?.colorLayer
  )
    return

  let texture: DataTexture | undefined
  let text: Mesh | undefined
  let target: RenderTarget | undefined
  try {
    const inner = renderer as unknown as Internals
    if (inner.getMRT() || renderer.xr.isPresenting) return
    const current = renderer.getRenderTarget()
    target = (inner._getFrameBufferTarget() ?? current)?.clone()
    if (!target) return
    target.setSize(1, 1)
    target.depthTexture = null
    texture = new DataTexture(new Uint8Array(1), 1, 1, RedFormat)
    const mipmaps = (texture.generateMipmaps = options['quality'] === 'high')
    texture.magFilter = LinearFilter
    texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
    texture.needsUpdate = !mipmaps
    const shared = options['sharedAtlas'] as SdfAtlas | undefined
    const layout: DomLayoutSnapshot = {
      width: 1,
      height: 1,
      lineCount: 0,
      blocks: [],
      requests: [],
      glyphs: [],
      rects: [],
      atlasSignature: '',
    }
    text = create(layout, {
      texture,
      width: 1,
      height: 1,
      glyphs: new Map(),
      mode: 'cpu',
      pxRange: shared?.pxRange ?? Number(options['padding'] ?? 12),
      bakeSize: shared?.bakeSize ?? Number(options['bakeSize'] ?? 96),
      dispose: () => texture?.dispose(),
    }) as Mesh
    text.frustumCulled = false
    const face = renderer.getActiveCubeFace()
    const level = renderer.getActiveMipmapLevel()
    try {
      renderer.setRenderTarget(target)
      // Leave the start of Three's frame (and TSL time) to the application's render().
      inner._renderScene(text, new PerspectiveCamera())
    } finally {
      renderer.setRenderTarget(current, face, level)
    }
    drawn.set(renderer, text)
  } catch {
    // If the renderer internals differ, fall back to normal compilation on first draw.
    text?.geometry.dispose()
    if (text)
      for (const m of Array.isArray(text.material) ? text.material : [text.material]) m.dispose()
    texture?.dispose()
  } finally {
    target?.dispose()
  }
}

// A batch on a compatibility-mode device uses a texture instead of a vertex storage buffer.
export function needsTransformTexture(renderer: WebGPURenderer): boolean {
  const device = atlasDevice(renderer) as
    { readonly limits?: { readonly maxStorageBuffersInVertexStage?: number } } | undefined
  return device?.limits?.maxStorageBuffersInVertexStage === 0
}

const drawnBatches = new WeakMap<WebGPURenderer, Object3D>()

export function startBatchPipeline(
  renderer: WebGPURenderer,
  options: Readonly<TextBatchOptions>,
  signal: AbortSignal,
  pack: (atlas: SdfAtlas) => { geometry: BufferGeometry },
  material: (atlas: SdfAtlas) => Material,
): void {
  prepareBatchAtlas(
    renderer,
    options.atlasMode,
    options.padding ?? 12,
    options.quality === 'high',
    signal,
  )
  if (signal.aborted || needsTransformTexture(renderer)) return
  startTextPipeline(renderer, drawnBatches, options, (_, blank) => {
    const { geometry } = pack(blank)
    try {
      return new Mesh(geometry, material(blank))
    } catch (error) {
      geometry.dispose()
      throw error
    }
  })
}
