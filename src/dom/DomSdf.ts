import {
  BundleGroup,
  WebGPUBackend,
  Group,
  Mesh,
  type InstancedBufferGeometry,
  type Material,
  type Object3D,
  type WebGPURenderer,
} from 'three/webgpu'

import type * as AppendAtlas from '../atlas/appendAtlas.js'
import { buildSdfAtlas } from '../atlas/buildAtlas.js'
import { isWebGpuReady, prefersColdCpu } from '../atlas/coldAtlas.js'
import type { PreparedCpuWorker } from '../atlas/cpuWorker.js'
import { shouldUseCpuWorker } from '../atlas/cpuWorkerPolicy.js'
import type { AtlasDevice } from '../atlas/gpuAtlas.js'
import { prepareGpuAtlas, prepareGpuAtlasDevice } from '../atlas/gpuLoader.js'
import { TILED_MAX_TEXELS } from '../atlas/gpuState.js'
import {
  prewarmColorGlyphs,
  rasterizeGlyphAtlas,
  sdfAtlasCovers,
  sdfStorageBytes,
  type LargeText,
  type RasterizeOptions,
} from '../atlas/rasterize.js'
import { isAnimatedMotion, type GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { SdfTextMaterial } from '../text/SdfTextMaterial.js'
import {
  createGlyphGeometry,
  ensureGlyphMotionAttributes,
  forgetGlyphLayout,
} from '../text/glyphGeometry.js'
import {
  hasDecorations,
  isDomSnapshot,
  needsRunMotion,
  UNIFORM_DEPTH,
} from '../text/geometryUtils.js'
import type * as SdfUpdates from './updateSdfContent.js'
import type * as ReflowModule from '../text/directReflow.js'
import type { ReflowState } from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSdfStats,
  DomTextChangeReason,
  GlyphRequest,
  SdfAtlas,
  SdfDropShadowOptions,
  SdfMotionOptions,
  SdfOutlineOptions,
  SdfTextQuality,
  WindfoilOptions,
} from '../types.js'
import type { WindfoilBackend } from '../windfoil/runtime.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { PrewarmedTraceWorkers, TracedOutlines } from '../windfoil/tracedOutlines.js'
import type { AnalyticBuildCallbacks, AnalyticContentBundle } from './domAnalytic.js'
import type * as DomAnalyticModule from '../windfoil/mixed.js'
import type { ContentExtrasController } from './domExtras.js'
import type * as DomExtrasModule from './domExtras.js'
import { startTextPipeline } from './earlyPipeline.js'
import { lateFonts, needsGpuEncoder, readFirstLayout } from './fontCanvas.js'
import type * as SvgCaptureModule from './svgCapture.js'
import {
  DEFAULT_RECT_SELECTOR,
  observeLayoutEvents,
  resolveAnchorFactor,
  supportsIncrementalCapture,
  withImmutableCapture,
} from './markup.js'
import { collectDomSnapshot, pendingMultiRoots } from './snapshot.js'
import type * as SnapshotIncrementalModule from './snapshotIncremental.js'
import type { SnapshotIncrementalPatch } from './snapshotIncremental.js'
import { snapshotsEqual } from './snapshotsEqual.js'
import { capturedRootStyles, parseCssColor, resolveDomTextTone, showsBackground } from './tone.js'

const drawnEarly = new WeakMap<WebGPURenderer, Object3D>()

const EMPTY_STATS: Readonly<DomSdfStats> = Object.freeze({
  atlasBuildMs: 0,
  layoutReadMs: 0,
  geometryBuildMs: 0,
  glyphs: 0,
  shapes: 0,
  colorGlyphs: 0,
  fallbackGlyphs: 0,
  switchableGlyphs: 0,
  rects: 0,
  lines: 0,
  draws: 0,
  atlasWidth: 0,
  atlasHeight: 0,
  textBackend: 'sdf',
  atlasMode: null,
  textStorageBytes: 0,
})

type RetainedTextBackend = SdfAtlas | WindfoilBackend

// Decide before any speculative imports. A known upper bound can eliminate the entire
// analytic path. Leave the shader's narrow overlap at the switch to the hybrid renderer.
function useAutoSlug(renderer: WebGPURenderer, max: number | undefined, below: number): boolean {
  if (max !== undefined) {
    if (!(max > 0 && Number.isFinite(max)))
      throw new RangeError('DomSdf: maxProjectedEmPx must be finite and positive')
    if (below >= 1e-30 && below < 3e38 && max < below * (1 - 2 ** -12)) return false
  }
  interface CapBackend {
    readonly isWebGPUBackend?: boolean
    readonly device?: {
      readonly limits?: {
        readonly maxVertexBuffers?: number
        readonly maxStorageBuffersPerShaderStage?: number
        readonly maxStorageBuffersInFragmentStage?: number
      }
    }
  }
  const b = renderer.backend as CapBackend | undefined
  const limits = b?.device?.limits
  return (
    !!b &&
    (b.isWebGPUBackend === true || b instanceof WebGPUBackend) &&
    (limits?.maxVertexBuffers ?? 8) >= 8 &&
    (limits?.maxStorageBuffersInFragmentStage ?? 8) >= 2 &&
    (limits?.maxStorageBuffersPerShaderStage ?? 8) >= 2
  )
}

function isWindfoilBackend(backend: RetainedTextBackend): backend is WindfoilBackend {
  return 'kind' in backend
}

const loadBackend: AnalyticBuildCallbacks['loadBackend'] = async (kind) =>
  kind === 'slug'
    ? (await import('../slug/runtime.js')).buildSlugBackend
    : (await import('../windfoil/runtime.js')).buildWindfoilBackend

const loadTraced = (): Promise<typeof TracedOutlinesModule> =>
  import('../windfoil/tracedOutlines.js')

// Plain first frames need only the glyph packer. Edits and reflow load the
// buffer patcher once. A failed import must not poison future rebuilds.
let sdfUpdates: typeof SdfUpdates | undefined

interface ContentBundle extends ReflowModule.ReflowContent {
  readonly g: Group | Mesh
  sm(change: SdfMotionOptions, live: SdfMotionOptions): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: SdfAtlas, motion: SdfMotionOptions): void
  readonly rf?: undefined
  readonly cs?: undefined
  u(
    updates: typeof SdfUpdates,
    snapshot: DomLayoutSnapshot,
    backend: SdfAtlas,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
    patch?: SnapshotIncrementalPatch | null,
    patchMatches?: typeof SnapshotIncrementalModule.patchMatchesPrevSnapshot,
  ): boolean
  readonly d: () => void
}

/** Trailing debounce for attribute-only mutations (CSS transitions fire per frame). */
const ATTRIBUTE_DEBOUNCE_MS = 80
/** A perpetually animating page still refreshes at least this often. */
const ATTRIBUTE_MAX_WAIT_MS = 320

export interface DomSdfRebuildOptions {
  /**
   * Regenerate the font atlas even when the requested face/codepoint set has
   * not changed. Use this after a same-family webfont is replaced in place.
   */
  atlas?: boolean
}

function now(): number {
  return performance.now()
}

function prepareCpuAtlas(
  cpuWorker: boolean | undefined,
  expectedTexels: number,
): Promise<PreparedCpuWorker | null> | null {
  if (!shouldUseCpuWorker(expectedTexels, cpuWorker)) return null
  return import('../atlas/cpuAtlas.js')
    .then((mod) => mod.prepareCpuAtlas(cpuWorker, expectedTexels))
    .catch(() => null)
}

/** @internal Atlas size hint for pipeline preparation before font metrics are available. */
export function estimateAtlasTexels(
  source: HTMLElement,
  bakeSize: number,
  padding: number,
): number {
  const seen = new Set<number>()
  const walker = source.ownerDocument.createTreeWalker(source, 4 /* SHOW_TEXT */)
  for (let left = 2048; left > 0 && walker.nextNode();) {
    const text = (walker.currentNode as Text).data.slice(0, left)
    left -= text.length
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i)
      // Spaces and line breaks take no slot.
      if (code !== 32 && code !== 160 && (code < 9 || code > 13)) seen.add(code)
    }
  }
  return (
    seen.size * Math.ceil(bakeSize * 0.55 + padding * 2) * Math.ceil(bakeSize * 0.8 + padding * 2)
  )
}

function abortError(message = 'The DOM SDF build was aborted'): DOMException {
  return new DOMException(message, 'AbortError')
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) throw signal.reason ?? abortError()
}

/** Whether a capture draws more than its text: rectangles, or lines under or through it. */
function hasExtras(snapshot: DomLayoutSnapshot): boolean {
  return snapshot.rects.length > 0 || hasDecorations(snapshot)
}

type ResolvedEffectsOptions = Omit<DomSdfOptions, 'outline' | 'dropShadow'> & {
  readonly outline?: SdfOutlineOptions | undefined
  readonly dropShadow?: SdfDropShadowOptions | undefined
}

function sameEffect(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false
  const keys = Object.keys(a)
  return (
    keys.length === Object.keys(b).length &&
    keys.every((k) => (a as Record<string, unknown>)[k] === (b as Record<string, unknown>)[k])
  )
}

// Prepared text retains just this function and the generated objects, so its
// lifetime never keeps the editable bundle's DOM snapshot or caches alive.
function meshDisposer(meshes: Mesh[], group: Group | null): () => void {
  return () => {
    if (!meshes.length) return
    for (const mesh of meshes) {
      mesh.geometry.dispose()
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material])
        material.dispose()
    }
    meshes.length = 0
    group?.clear()
  }
}

function createContent(
  snapshot: DomLayoutSnapshot,
  backend: SdfAtlas,
  options: ResolvedEffectsOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  extrasMod?: typeof DomExtrasModule | null,
  initialGrowable = false,
): ContentBundle {
  // Every text material shows the tone this capture resolved, not the caller's option.
  const castShadow = options.castShadow !== false
  const group = extrasMod && hasExtras(snapshot) ? new Group() : null
  if (group) {
    group.name = 'ultra-text generated DOM content'
    group.matrixAutoUpdate = false
    group.updateMatrix()
  }

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  let growable = initialGrowable
  const { geometry: glyphGeometry, maxSequence } = createGlyphGeometry(
    snapshot,
    backend,
    strength,
    undefined,
    {
      omitUnclipped: !animated && !options.vertex,
      omitZeroMeta: !animated && !options.vertex,
      headroom: growable,
    },
  )
  let prevSnapshot = snapshot
  let prevBackend = backend
  let prevAtlasSize = backend.glyphs.size
  let canGeomOnly = true
  const usesColor = (layout: DomLayoutSnapshot): boolean =>
    !!backend.colorLayer &&
    (options.colorGlyphs !== 'none' || layout.requests.some((request) => request.shape?.bitmap))
  const colorEnabled = usesColor(snapshot)
  const runMotion = needsRunMotion(snapshot)
  let textMaterial: GlyphTextMaterial
  try {
    textMaterial = new SdfTextMaterial({
      ...options,
      tone: tone ?? (false as const),
      castShadow,
      runMotion,
      ...(colorEnabled ? { colorLayer: backend.colorLayer! } : {}),
      atlas: backend.texture,
      atlasWidth: backend.width,
      atlasHeight: backend.height,
      pxRange: backend.pxRange,
      bakeSize: backend.bakeSize,
      shapeTop: backend.shapeTop,
      maxSequence,
      motion: animated ? motion : false,
    })
  } catch (error) {
    glyphGeometry.dispose()
    throw error
  }
  const text = new Mesh(glyphGeometry, textMaterial)
  text.name = 'ultra-text text'
  text.castShadow = castShadow
  text.frustumCulled = false
  text.renderOrder = 2
  text.matrixAutoUpdate = false
  text.updateMatrix()
  group?.add(text)

  let lockedDepth: number | null = null
  const syncUniformDepth = (geom: InstancedBufferGeometry): void => {
    const depth = (geom as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH] ?? null
    if (depth !== lockedDepth) {
      textMaterial.lockUniformDepth(depth)
      lockedDepth = depth
    }
  }
  syncUniformDepth(glyphGeometry)

  const ownedMeshes: Mesh[] = [text]
  const disposeMeshes = meshDisposer(ownedMeshes, group)
  let ce: ContentExtrasController | null = null
  try {
    if (group && extrasMod) {
      ce = extrasMod.createContentExtras(
        snapshot,
        text.geometry,
        group,
        ownedMeshes,
        options,
        () => animated,
        motion,
        textMaterial.maxSequence.value,
        (key) => backend.glyphs.has(key),
      )
    }
  } catch (error) {
    disposeMeshes()
    throw error
  }

  const swapGeometry = (mesh: Mesh, geometry: InstancedBufferGeometry): void => {
    const previous = mesh.geometry
    mesh.geometry = geometry
    previous.dispose()
  }
  const setTone = (next: ResolvedTextTone | null): boolean => textMaterial.setTone(next)
  const toneFits = (next: ResolvedTextTone | null): boolean => {
    const current = textMaterial.tone
    return current && next ? current.fits(next) : !current && !next
  }

  return {
    g: group ?? text,
    get m(): GlyphTextMaterial {
      return textMaterial
    },
    get a(): boolean {
      return animated
    },
    sm(change, live) {
      if (animated) {
        textMaterial.setMotion(change)
        ce?.setMotion(change)
        return
      }
      if (!isAnimatedMotion(live)) return
      const decMesh = ce?.decMesh()
      const meshes: Mesh<InstancedBufferGeometry, GlyphTextMaterial>[] = decMesh
        ? [text, decMesh]
        : [text]
      const twins: GlyphTextMaterial[] = []
      try {
        for (const mesh of meshes) twins.push(mesh.material.withMotion(live))
      } catch (error) {
        for (const twin of twins) twin.dispose()
        throw error
      }
      const addedMotionAttrs = ensureGlyphMotionAttributes(text.geometry, prevSnapshot, prevBackend)
      meshes.forEach((mesh, index) => {
        const previous = mesh.material
        mesh.material = twins[index]!
        previous.dispose()
      })
      if (addedMotionAttrs) {
        ce?.updateDec(prevSnapshot, text.geometry, true, live, twins[0]!.maxSequence.value, (key) =>
          prevBackend.glyphs.has(key),
        )
      }
      textMaterial = twins[0]!
      animated = true
      lockedDepth = null
      syncUniformDepth(text.geometry)
    },
    st: setTone,
    ud(layout, retained, liveMotion) {
      prevSnapshot = layout
      prevBackend = retained
      canGeomOnly = false
      syncUniformDepth(text.geometry)
      ce?.updateDec(
        layout,
        text.geometry,
        animated,
        liveMotion,
        textMaterial.maxSequence.value,
        (key) => retained.glyphs.has(key),
      )
    },
    get tg(): InstancedBufferGeometry {
      return text.geometry
    },
    rg(geometry: InstancedBufferGeometry): void {
      canGeomOnly = false
      swapGeometry(text, geometry)
      syncUniformDepth(geometry)
    },
    u(
      updates: typeof SdfUpdates,
      nextSnapshot: DomLayoutSnapshot,
      nextBackend: SdfAtlas,
      liveMotion: SdfMotionOptions,
      nextTone?: ResolvedTextTone | null,
      patch?: SnapshotIncrementalPatch | null,
      patchMatches?: typeof SnapshotIncrementalModule.patchMatchesPrevSnapshot,
    ) {
      if (
        nextTone !== undefined &&
        (!toneFits(nextTone) || animated !== isAnimatedMotion(liveMotion))
      )
        return false
      if (runMotion !== needsRunMotion(nextSnapshot)) return false
      if (colorEnabled !== usesColor(nextSnapshot)) {
        return false
      }
      if (ce ? !ce.fitsLayout(nextSnapshot) : hasExtras(nextSnapshot)) return false
      const result = updates.updateSdfContent(
        {
          text,
          ce,
          animated,
          omit: !animated && !options.vertex,
          svg: !!options.svg,
          prevSnapshot,
          prevBackend,
          prevAtlasSize,
          canGeomOnly,
          growable,
          syncUniformDepth,
          swapGeometry,
        },
        nextSnapshot,
        nextBackend,
        liveMotion,
        patch && patchMatches?.(patch, prevSnapshot) ? patch : null,
      )
      growable = result.growable
      canGeomOnly = result.canGeomOnly
      prevSnapshot = nextSnapshot
      prevBackend = nextBackend
      prevAtlasSize = nextBackend.glyphs.size
      if (nextTone !== undefined) setTone(nextTone)
      return true
    },
    d: disposeMeshes,
  }
}

function hasOpaqueRootBackdrop(doc: Document, style: CSSStyleDeclaration): boolean {
  return (
    style.display !== 'contents' &&
    (!style.backgroundImage || style.backgroundImage === 'none') &&
    showsBackground(style) &&
    (parseCssColor(doc, style.backgroundColor)?.[3] ?? 0) >= 1
  )
}

/** What the platform's `'auto'` tone model reads from the root's style. */
function toneModelKey(style: CSSStyleDeclaration): string {
  return ['-webkit-font-smoothing', '-moz-osx-font-smoothing', 'text-rendering']
    .map((name) => style.getPropertyValue(name))
    .join('|')
}

/** The glyphs of a capture that are text, that are shapes, and that have colours of their own. */
function countGlyphs(
  { glyphs }: DomLayoutSnapshot,
  atlas: SdfAtlas | null | undefined,
): [text: number, shapes: number, color: number] {
  let shapes = 0
  let color = 0
  for (const glyph of glyphs) {
    if (glyph.shapeGroup !== undefined) shapes++
    else if (atlas?.glyphs.get(glyph.glyphKey)?.color) color++
  }
  return [glyphs.length - shapes, shapes, color]
}

/** @internal Transfer the static SDF meshes and owned atlas to prepareSdfText. */
export const takeSdfContent = Symbol()

export class DomSdf extends Group {
  readonly renderer: WebGPURenderer
  readonly source: HTMLElement
  readonly options: Readonly<DomSdfOptions>
  protected readonly pageBackdrop: boolean = true

  #r: RetainedTextBackend | null = null
  #o = false
  #c: ContentBundle | AnalyticContentBundle | null = null
  #renderBundle: BundleGroup | Group | null = null
  #a: AbortController | null = null
  #d = false
  #f = 0
  #t = 0
  #ht = 0
  #dl = 0
  /** Font arrivals the glyphs still have to be drawn again for. */
  #fa = 0
  #lc = lateFonts
  #ro: ResizeObserver | null = null
  #mo: MutationObserver | null = null
  #uf: (() => void) | null = null
  private snapshot: DomLayoutSnapshot | null = null
  #rf: ReflowState | null = null
  #rm: typeof ReflowModule | null = null
  #em: typeof DomExtrasModule | null = null
  #am: typeof DomAnalyticModule | null = null
  #sm: typeof SvgCaptureModule | null = null
  #w = 0
  #h = 0
  #ax = 0
  #ay = 0
  #in = false
  #as = ''
  #ps: DomLayoutSnapshot | null = null
  #cm = false
  #ga = false
  #gp = false
  #apm: typeof AppendAtlas | null = null
  #ac: Promise<typeof AppendAtlas | null> | undefined
  #im: typeof SnapshotIncrementalModule | null = null
  #ic: Promise<typeof SnapshotIncrementalModule | null> | undefined
  #sb = 0
  #st: Readonly<DomSdfStats> = EMPTY_STATS
  #m: SdfMotionOptions
  #to: TracedOutlines | null = null
  #fc: SdfAtlas | null = null
  /** The last tone, with the root colours and the tone model it was resolved for. */
  #lt: ResolvedTextTone | null = null
  #ltc = ''
  #ltm = ''
  #dh: Set<Node> | null = null
  #dhInvalid = false
  #roDirty = false
  #gg = false
  #fo = false
  #bg = ''
  #smMesh: Object3D | null = null
  #mp: Object3D | null | undefined = undefined
  /** Parent world matrix, then local position, quaternion and scale at the last update. */
  #pose = new Float64Array(26)

  protected constructor(renderer: WebGPURenderer, source: HTMLElement, options: DomSdfOptions) {
    super()
    this.name = 'ultra-text DOM SDF'
    this.renderer = renderer
    this.source = source
    const copy = { ...options }
    for (const key of [
      'motion',
      'windfoil',
      'slug',
      'svg',
      'tone',
      'outline',
      'dropShadow',
    ] as const) {
      if (typeof copy[key] === 'object')
        (copy as Record<string, unknown>)[key] = Object.freeze({ ...copy[key] })
    }
    const [ax, ay] = resolveAnchorFactor(options.anchor)
    this.#ax = ax
    this.#ay = ay
    if (Array.isArray(copy.anchor)) {
      ;(copy as Record<string, unknown>)['anchor'] = Object.freeze([ax, ay] as const)
    }
    this.options = Object.freeze(copy)
    this.#m = { ...options.motion }
    if (options.selectable) this.source.classList.add('sdf-selectable')
  }

  /**
   * Starts preparing the live SDF atlas pipelines on an initialized WebGPU renderer.
   * Call after `await renderer.init()` so compilation can overlap font loading and scene setup.
   * Pass `atlasMode: 'auto'` to skip preparation where a cold CPU atlas may be faster.
   * Atlas creation on the same device reuses the matching pending or completed pipelines.
   */
  static prewarmGpu(
    renderer: WebGPURenderer,
    options: {
      /** Defaults to explicit GPU preparation. CPU mode skips preparation. */
      readonly atlasMode?: DomSdfOptions['atlasMode']
      readonly padding?: number
      readonly quality?: SdfTextQuality
      /** Approximate area of the first glyph atlas, in texels. Defaults to 512 × 512. */
      readonly expectedTexels?: number
      readonly signal?: AbortSignal
    } = {},
  ): void {
    const { atlasMode, padding, signal, expectedTexels = 512 * 512 } = options
    const mipmaps = options.quality === 'high'
    if (
      signal?.aborted ||
      atlasMode === 'cpu' ||
      !isWebGpuReady(renderer) ||
      (atlasMode === 'auto' &&
        expectedTexels <= TILED_MAX_TEXELS &&
        prefersColdCpu(renderer, 'auto', mipmaps, padding ?? 12))
    ) {
      return
    }
    prepareGpuAtlas(
      renderer,
      padding,
      mipmaps,
      signal,
      expectedTexels > 0 ? expectedTexels : undefined,
    )
  }

  /** @internal Pre-warms GPU atlas passes or CPU SDF workers ahead of `DomSdf.create()`. */
  static prewarm(
    renderer: WebGPURenderer,
    options: {
      readonly atlasMode?: 'gpu' | 'cpu'
      readonly device?: unknown
      readonly padding?: number
      readonly quality?: SdfTextQuality
      readonly expectedTexels?: number
      readonly cpuWorkers?: number
      readonly colorGlyphs?: boolean
      readonly signal?: AbortSignal
    } = {},
  ): { dispose(): void } {
    const { signal, device, cpuWorkers = 4, expectedTexels = 0 } = options
    let disposed = false
    let workers: { dispose(): void } | undefined
    if (!signal?.aborted) {
      if (options.colorGlyphs) void prewarmColorGlyphs().catch(() => undefined)
      if (options.atlasMode === 'cpu') {
        const cpuAtlas = import('../atlas/cpuAtlas.js')
        void cpuAtlas.then((mod) => mod.loadCpuEncoder()).catch(() => undefined)
        if (cpuWorkers !== 0 && typeof Worker !== 'undefined') {
          void cpuAtlas
            .then((mod) => mod.loadCpuWorkers())
            .then(
              (mod) => {
                if (!disposed && !signal?.aborted) workers = mod.prewarmCpuWorkers(cpuWorkers)
              },
              () => undefined,
            )
        }
      } else if (device) {
        prepareGpuAtlasDevice(
          device as AtlasDevice,
          options.padding,
          options.quality === 'high',
          signal,
          expectedTexels > 0 ? expectedTexels : undefined,
        )
      } else DomSdf.prewarmGpu(renderer, { ...options, expectedTexels })
    }
    return {
      dispose(): void {
        disposed = true
        workers?.dispose()
        workers = undefined
      },
    }
  }

  static async create(
    renderer: WebGPURenderer,
    source: HTMLElement,
    options: DomSdfOptions = {},
  ): Promise<DomSdf> {
    const domSdf = new DomSdf(renderer, source, options)
    await domSdf.initialize()
    return domSdf
  }

  protected async initialize(): Promise<void> {
    try {
      await this.rebuild({ atlas: true })
      this.#co()
    } catch (error) {
      this.dispose()
      throw error
    }
  }

  override updateMatrixWorld(force = false): void {
    const children = this.children
    const singleMesh = this.#smMesh
    const cacheable =
      singleMesh !== null &&
      children.length === 1 &&
      children[0] === singleMesh &&
      this.matrixWorldAutoUpdate &&
      this.matrixAutoUpdate &&
      !singleMesh.matrixAutoUpdate &&
      singleMesh.children.length === 0
    const pose = this.#pose
    const p = this.position
    const q = this.quaternion
    const s = this.scale
    const parent = this.parent
    if (cacheable && !this.matrixWorldNeedsUpdate && !singleMesh.matrixWorldNeedsUpdate) {
      if (
        parent === this.#mp &&
        pose[16] === p.x &&
        pose[17] === p.y &&
        pose[18] === p.z &&
        pose[19] === q.x &&
        pose[20] === q.y &&
        pose[21] === q.z &&
        pose[22] === q.w &&
        pose[23] === s.x &&
        pose[24] === s.y &&
        pose[25] === s.z
      ) {
        if (parent === null) {
          if (!force) return
        } else {
          const pe = parent.matrixWorld.elements
          let same = true
          for (let i = 0; i < 16; i++) if (pe[i] !== pose[i]) same = false
          if (same) return
        }
      }
    }
    super.updateMatrixWorld(force)
    if (cacheable) {
      p.toArray(pose, 16)
      q.toArray(pose, 19)
      s.toArray(pose, 23)
      this.#mp = parent
      if (parent !== null) pose.set(parent.matrixWorld.elements)
    } else {
      this.#mp = undefined
    }
  }

  get width(): number {
    return this.#c ? this.#w : 0
  }

  get height(): number {
    return this.#c ? this.#h : 0
  }

  get stats(): Readonly<DomSdfStats> {
    return this.#st
  }

  get atlasTexture(): SdfAtlas['texture'] | null {
    const retained = this.#r
    return retained
      ? isWindfoilBackend(retained)
        ? (retained.companion?.texture ?? null)
        : retained.texture
      : null
  }

  setMotion(options: SdfMotionOptions): this {
    const motion = { ...this.#m, ...options }
    this.#c?.sm(options, motion)
    this.#ub(false)
    this.#m = motion
    return this
  }

  reflow(width: number): this {
    if (this.#d) throw new Error('DomSdf.reflow: this instance is disposed')
    this.#invalidateHints()
    const rm = this.#rm
    if (!this.snapshot || !rm) {
      throw new Error('DomSdf.reflow: create the instance with reflowable: true first')
    }
    if (!this.#r || !this.#c) return this
    const retained = this.#r
    const content = this.#c
    const started = now()
    let result: ReflowModule.ReflowSize
    if (content.rf) {
      try {
        const analytic = content.rf(this.snapshot, width, this.#m, rm, this.#rf)
        this.#rf = analytic.state
        result = analytic
      } catch (error) {
        this.#rf = null
        throw error
      }
    } else {
      const atlas = retained as SdfAtlas
      const reflowed = rm.reflowSdfContent(
        content,
        this.snapshot,
        width,
        atlas,
        this.#m.strength ?? 18,
        !this.options.vertex,
        (this.#rf ??= rm.createReflowState(this.snapshot)),
      )
      content.ud(reflowed.snapshot ?? this.snapshot, atlas, this.#m)
      result = reflowed
    }
    const { width: rw, height: rh, lines: rl } = result
    this.#cm = false
    this.#ps = null
    this.#w = rw
    this.#h = rh
    this.#pa(content.g, rw, rh)
    this.#ub(false)
    this.#st = Object.freeze({
      ...this.#st,
      lines: rl,
      layoutReadMs: 0,
      atlasBuildMs: 0,
      geometryBuildMs: now() - started,
    })
    this.#oc('reflow')
    return this
  }

  async rebuild(rebuildOptions: DomSdfRebuildOptions = {}): Promise<void> {
    const skipYield = this.#fo && !this.#a && this.#c && this.#r && this.#im
    this.#fo = false
    if (this.#d) throw new Error('DomSdf.rebuild: this instance is disposed')
    if (rebuildOptions.atlas === true || this.#a) this.#invalidateHints()
    // The build still running took the list of changed rows and will not draw them now.
    if (this.#a) this.#roDirty = true
    const externalSignal = this.options.signal
    if (externalSignal) throwIfAborted(externalSignal)

    this.#a?.abort(abortError('Superseded by a newer DOM SDF build'))
    const controller = new AbortController()
    const signal = controller.signal
    this.#a = controller
    // A newer build and `dispose` abort this one, so its signal is all there is to ask.
    const guard = (): void => {
      throwIfAborted(signal)
    }
    const forwardAbort = (): void => {
      controller.abort(externalSignal?.reason ?? abortError())
    }
    externalSignal?.addEventListener('abort', forwardAbort, { once: true })

    let nextRetained: RetainedTextBackend | null = null
    let ownsNextRetained = false
    let appended = false
    let nextContent: ContentBundle | AnalyticContentBundle | null = null
    let staged = null as { content: ContentBundle; atlas: SdfAtlas; ms: number } | null
    const clearStaged = (): void => {
      staged?.content.d()
      staged = null
    }
    let preparedWorkerPromise: Promise<PreparedCpuWorker | null> | null = null
    let preloadPrewarm: PrewarmedTraceWorkers | null = null
    let finished = false
    const cleanupTracePrewarm = (): void => {
      preloadPrewarm?.dispose()
      preloadPrewarm = null
    }
    signal.addEventListener('abort', cleanupTracePrewarm, { once: true })
    let reflowPromise: Promise<unknown> | null = null
    let forceRootRect = false
    let consumedHints = false
    try {
      const opts = this.options
      let choice = opts.textBackend ?? 'sdf'
      let analytic: WindfoilOptions | undefined =
        choice === 'slug' ? (opts.slug ?? opts.windfoil) : opts.windfoil
      if (choice === 'auto') {
        // Probe only after init, before loading curve, tracing or switching code.
        if (!this.renderer.initialized && typeof this.renderer.init === 'function') {
          await this.renderer.init()
          guard()
        }
        const below = opts.slug?.sdfBelowPx ?? opts.windfoil?.sdfBelowPx ?? opts.bakeSize ?? 96
        if (
          useAutoSlug(this.renderer, opts.maxProjectedEmPx, below) &&
          opts.textShaping !== 'browser'
        ) {
          choice = 'slug'
          analytic = { ...opts.windfoil, ...opts.slug, sdfBelowPx: below, fallback: 'sdf-glyphs' }
        } else choice = 'sdf'
      }
      const backendKind = choice
      const isAnalyticOption = backendKind !== 'sdf'
      // Text that the browser shapes is drawn from the atlas, whatever the backend.
      const drawsCurves = isAnalyticOption && opts.textShaping !== 'browser'
      const sharedAtlas = isAnalyticOption ? undefined : opts.sharedAtlas
      const needsSwitch = (analytic?.sdfBelowPx ?? 0) > 0
      const mayBuildSdf =
        !drawsCurves ||
        opts.outline !== undefined ||
        opts.dropShadow !== undefined ||
        needsSwitch ||
        (analytic?.fallback !== undefined && analytic.fallback !== 'error')
      const mipmaps = opts.quality === 'high'
      const padding = opts.padding ?? 12
      const isWebGpu = (): boolean => isWebGpuReady(this.renderer)
      let estimatedTexels: number | undefined
      let lazyCpu: boolean | undefined
      const estimate = (): number =>
        (estimatedTexels ??= estimateAtlasTexels(this.source, opts.bakeSize ?? 96, padding))
      const cpuUpload = (): boolean =>
        (lazyCpu ??=
          opts.atlasMode === 'cpu' ||
          (prefersColdCpu(this.renderer, opts.atlasMode, mipmaps, padding) &&
            estimate() <= TILED_MAX_TEXELS))
      const prewarmGpu = (useGpu: boolean): void => {
        if (useGpu && !this.#gp && !signal.aborted) {
          this.#gp = true
          prepareGpuAtlas(this.renderer, opts.padding, mipmaps, signal, estimate() || undefined)
        }
      }
      const prewarm = mayBuildSdf && !this.#r && !sharedAtlas
      const prewarmCpu = prewarm && (opts.atlasMode === 'cpu' || (isWebGpu() && cpuUpload()))
      if (prewarmCpu) preparedWorkerPromise = prepareCpuAtlas(opts.cpuWorker, estimate())
      const pendingUpdates =
        this.#r && !isWindfoilBackend(this.#r) && !sdfUpdates
          ? import('./updateSdfContent.js').then((mod) => (sdfUpdates = mod)).catch(() => null)
          : null
      const pretextPromise =
        opts.layoutEngine === 'pretext' ? import('./pretextLayout.js').catch(() => null) : null
      if (opts.reflowable === true && !this.#rm) {
        reflowPromise = import('../text/directReflow.js').then((mod) => {
          this.#rm = mod
          sdfUpdates ??= mod.sdfUpdates
        })
        // Observe speculative imports now in case the build exits before their awaits.
        // Await the original promises so a required import still fails the build.
        void reflowPromise.catch(() => undefined)
      }

      // The atlas passes' compile is the longest pole of a cold build, so it starts before the
      // first await: the device compiles them while this call reads the DOM. The later
      // `prewarmGpu()` still covers a renderer that only initialises after that await.
      if (prewarm && !prewarmCpu) prewarmGpu(isWebGpu())
      if (!isAnalyticOption && !this.#r) {
        startTextPipeline(
          this.renderer,
          drawnEarly,
          opts,
          (layout, atlas) =>
            createContent(
              layout,
              atlas,
              {
                ...(opts.quality && { quality: opts.quality }),
                ...(opts.side !== undefined && { side: opts.side }),
                ...(opts.castShadow !== undefined && { castShadow: opts.castShadow }),
              },
              this.#m,
              resolveDomTextTone(this.source, opts.tone),
              null,
              true,
            ).g,
        )
      }

      let preloadAnalytic: Promise<typeof DomAnalyticModule> | null = null
      let preloadBackend: AnalyticBuildCallbacks['preloadBackend'] = null
      let preloadTraced: Promise<typeof TracedOutlinesModule | null> | null = null
      if (drawsCurves) {
        // Load the mesh and its controller together, in parallel with the backend and tracer.
        if (!this.#am) {
          preloadAnalytic = import('../windfoil/mixed.js').then((m) => (this.#am = m))
          void preloadAnalytic.catch(() => undefined)
        }
        const hasProvider = !!analytic?.outlineProvider
        preloadBackend = loadBackend(backendKind).catch(() => null)
        if (!hasProvider && !this.#to) {
          preloadTraced = loadTraced()
            .then((mod) => {
              if (!finished && !signal.aborted) {
                cleanupTracePrewarm()
                preloadPrewarm =
                  (mod as Partial<typeof TracedOutlinesModule>).prewarmTraceWorkers?.(
                    this.source.ownerDocument,
                    2,
                  ) ?? null
              }
              return mod
            })
            .catch(() => null)
        }
        if (needsSwitch) void import('../windfoil/sizeSwitch.js').catch(() => undefined)
        if (
          needsSwitch ||
          !hasProvider ||
          analytic?.fallback === 'sdf-glyphs' ||
          opts.outline !== undefined ||
          opts.dropShadow !== undefined
        ) {
          void import('../windfoil/requests.js').catch(() => undefined)
        }
      }

      const loadAnalytic = async (): Promise<typeof DomAnalyticModule> => {
        const mod = (this.#am ??= await (preloadAnalytic ?? import('../windfoil/mixed.js')))
        guard()
        return mod
      }

      if (!skipYield) {
        await Promise.resolve()
        guard()
      }
      if (prewarm && !this.#gp && isWebGpu() && !cpuUpload()) prewarmGpu(true)
      const svgPromise: Promise<unknown> | null =
        opts.svg && !this.#sm ? import('./svgCapture.js').then((m) => (this.#sm = m)) : null
      void svgPromise?.catch(() => undefined)

      if (pretextPromise) await pretextPromise
      if (pendingUpdates) await pendingUpdates
      guard()

      let layoutStarted = now()
      const previousSnapshot = this.#ps ?? this.snapshot
      const incrementalEligible =
        supportsIncrementalCapture(opts) && !('mock' in collectDomSnapshot)
      const canIncremental =
        incrementalEligible &&
        previousSnapshot !== null &&
        previousSnapshot.blocks.length >= 1 &&
        (pendingMultiRoots.has(previousSnapshot) ||
          (this.#im ? this.#im.hasIncrementalCache(previousSnapshot) : this.#ic !== undefined))
      const incMod = this.#im ?? (canIncremental ? await this.#li() : null)
      if (canIncremental) guard()
      const useIncremental =
        canIncremental &&
        incMod !== null &&
        (pendingMultiRoots.has(previousSnapshot) || incMod.hasIncrementalCache(previousSnapshot))
      let dirtyHints: ReadonlySet<Node> | null = null
      if (useIncremental) {
        const pending = (this.#mo as Partial<MutationObserver> | null)?.takeRecords?.()
        if (pending?.length) this.#recordMutations(pending)
        if (!this.#dhInvalid && this.#dh?.size) dirtyHints = this.#dh
      }
      this.#dh = null
      this.#dhInvalid = false
      consumedHints = useIncremental
      forceRootRect = this.#roDirty
      this.#roDirty = false
      this.#ct(false)
      const pendingFa = this.#fa
      const forceAtlas = rebuildOptions.atlas === true || pendingFa > 0
      const read = (): DomLayoutSnapshot | Promise<DomLayoutSnapshot> => {
        layoutStarted = now()
        return withImmutableCapture(() =>
          useIncremental
            ? incMod.collectDomSnapshotIncremental(
                this.source,
                opts,
                previousSnapshot,
                dirtyHints,
                forceRootRect,
              )
            : collectDomSnapshot(this.source, opts),
        )
      }
      const rawSnap = previousSnapshot ? read() : readFirstLayout(this.source, read, signal)
      const snapshot = rawSnap instanceof Promise ? await rawSnap : rawSnap
      const incrementalUsed = useIncremental && incMod.isIncrementalSnapshot(snapshot)
      const patch = incrementalUsed ? incMod.getIncrementalPatch(snapshot) : null
      const resolvedOpts: ResolvedEffectsOptions =
        opts.dropShadow === 'css' || opts.outline === 'css'
          ? {
              ...opts,
              dropShadow: opts.dropShadow === 'css' ? snapshot.dropShadow : opts.dropShadow,
              outline: opts.outline === 'css' ? snapshot.outline : opts.outline,
            }
          : (opts as ResolvedEffectsOptions)
      const tone = this.#rt(snapshot, incrementalUsed, previousSnapshot)
      const layoutReadMs = now() - layoutStarted
      guard()

      const extrasPromise =
        !this.#em && hasExtras(snapshot)
          ? import('./domExtras.js').then((mod) => (this.#em = mod))
          : null
      void extrasPromise?.catch(() => undefined)

      const retained = this.#r
      const effectsChanged =
        previousSnapshot !== null &&
        ((opts.dropShadow === 'css' &&
          !sameEffect(previousSnapshot.dropShadow, snapshot.dropShadow)) ||
          (opts.outline === 'css' && !sameEffect(previousSnapshot.outline, snapshot.outline)))
      const needsAnalyticUnderlay =
        retained !== null &&
        isWindfoilBackend(retained) &&
        !retained.effects &&
        effectsChanged &&
        (resolvedOpts.outline !== undefined || resolvedOpts.dropShadow !== undefined)
      const canReuseRetainedText =
        !forceAtlas &&
        !needsAnalyticUnderlay &&
        retained !== null &&
        ((patch !== null && !patch.needsRequestRebuild) ||
          this.#as === snapshot.atlasSignature ||
          (isWindfoilBackend(retained)
            ? snapshot.requests.every((request) => retained.covers(request.key))
            : sdfAtlasCovers(retained, snapshot.requests, opts.colorGlyphs)))
      if (
        !incrementalUsed &&
        canReuseRetainedText &&
        this.#cm &&
        previousSnapshot &&
        snapshotsEqual(previousSnapshot, snapshot) &&
        this.#c?.st(tone)
      ) {
        this.#st = Object.freeze({
          ...this.#st,
          layoutReadMs,
          atlasBuildMs: 0,
          geometryBuildMs: 0,
        })
        consumedHints = false
        if (opts.svg) {
          if (svgPromise) await svgPromise
          this.#om()
        }
        forceRootRect = false
        return
      }

      let atlasBuildMs = 0
      if (canReuseRetainedText) {
        nextRetained = retained
      } else if (sharedAtlas && sdfAtlasCovers(sharedAtlas, snapshot.requests, opts.colorGlyphs)) {
        nextRetained = sharedAtlas
      } else {
        const atlasStarted = now()
        // Text over 2.5 times its bake on screen takes a finer glyph mask; see `drawMagnified`.
        const large = drawsCurves
          ? undefined
          : {
              glyphs: snapshot.glyphs,
              over: 2.5 / (opts.pixelsPerUnit ?? 1) / globalThis.devicePixelRatio,
            }
        // Beside a partial shared atlas, the worker still starts before the raster it waits for.
        if (sharedAtlas && !retained && cpuUpload()) {
          preparedWorkerPromise = prepareCpuAtlas(opts.cpuWorker, estimate())
        }
        // New glyphs first try to grow the retained text backend in place.
        if (!forceAtlas && retained) {
          if (isWindfoilBackend(retained)) {
            if (drawsCurves && (await retained.append?.(snapshot.requests, signal)))
              nextRetained = retained
          } else if (!isAnalyticOption && this.#o) {
            nextRetained = await this.#patchAtlas(retained, snapshot.requests, signal, large)
          }
          appended = !!nextRetained
        }
        const failedCompanion = this.#fc
        this.#fc = null
        const previousAtlas =
          !forceAtlas && retained !== null && retained !== opts.sharedAtlas
            ? isWindfoilBackend(retained)
              ? (failedCompanion ?? retained.companion ?? undefined)
              : retained
            : undefined
        const buildAtlas = async (
          requests: DomLayoutSnapshot['requests'],
          signal: AbortSignal,
          appendable?: RasterizeOptions['appendable'],
          allowProvisional = false,
        ): Promise<SdfAtlas> => {
          const wantsGpu = needsGpuEncoder(requests, opts.colorGlyphs)
          // Start the optional texture helper with colour detection. buildSdfAtlas still
          // owns the texture and only requires the import if a colour band survives.
          if (wantsGpu) void import('../atlas/colorTexture.js').catch(() => undefined)
          const cpuRaster = opts.atlasMode === 'cpu' || (!wantsGpu && cpuUpload())
          const isGpuUpload = !cpuRaster && isWebGpu()
          prewarmGpu(isGpuUpload)
          const raster = await rasterizeGlyphAtlas(this.source.ownerDocument, requests, {
            ...opts,
            signal,
            trimSideBearings: !mipmaps,
            previousAtlas,
            appendable,
            large,
            ...(isGpuUpload
              ? { gpuUpload: true, deferColorBleed: true }
              : cpuRaster || this.renderer.initialized
                ? { gpuUpload: false }
                : {}),
          })
          try {
            return await buildSdfAtlas(
              this.renderer,
              raster,
              {
                ...opts,
                signal,
                mipmaps,
                anisotropy: mipmaps ? 4 : 1,
                ...(opts.atlasMode && { mode: opts.atlasMode }),
              },
              allowProvisional && isGpuUpload
                ? {
                    stage: (atlas) => {
                      if (signal.aborted || staged || (extrasPromise && !this.#em)) return
                      const started = now()
                      try {
                        const content = createContent(
                          snapshot,
                          atlas,
                          resolvedOpts,
                          this.#m,
                          tone,
                          this.#em,
                        )
                        staged = { content, atlas, ms: now() - started }
                      } catch {
                        // Built again, and reported, once the atlas is final.
                      }
                    },
                    rollback: clearStaged,
                  }
                : undefined,
              preparedWorkerPromise ?? undefined,
              true,
            )
          } finally {
            raster.canvas.width = 0
            raster.canvas.height = 0
          }
        }
        if (!appended && drawsCurves) {
          if (forceAtlas) this.#ga = false
          else if (retained !== null) this.#ga = true
          const { buildAnalytic } = await loadAnalytic()
          const traced = this.#to
          const built = await buildAnalytic(
            this.renderer,
            this.source.ownerDocument,
            snapshot,
            resolvedOpts as DomSdfOptions,
            backendKind,
            analytic ?? {},
            this.#ga,
            traced,
            forceAtlas,
            signal,
            throwIfAborted,
            {
              preloadBackend,
              loadBackend,
              preloadTraced,
              loadTraced,
              buildAtlas,
              // The backend's SDF companion grows in place too.
              appendAtlas: async (atlas, requests, signal) => {
                const patched = await this.#patchAtlas(atlas, requests, signal)
                if (!patched) this.#fc = atlas
                return patched
              },
            },
          )
          // Only a newly created provider belongs to this build. An older one may already be gone.
          if (!traced && built.traced) {
            if (signal.aborted) built.traced.dispose?.()
            else this.#to = built.traced
          }
          nextRetained = built.retained
        }
        if (!appended) {
          nextRetained ??= await buildAtlas(
            snapshot.requests,
            signal,
            this.#ga || this.source.isContentEditable ? 'headroom' : true,
            true,
          )
          ownsNextRetained = true
        }
        atlasBuildMs = Math.max(0, now() - atlasStarted - (staged?.ms ?? 0))
      }
      guard()
      if (!nextRetained) throw abortError()

      let geometryBuildMs = 0
      if (staged?.atlas === nextRetained) {
        nextContent = staged.content
        geometryBuildMs = staged.ms
        staged = null
      } else {
        clearStaged()
        if (extrasPromise) await extrasPromise
        if (reflowPromise) await reflowPromise
        if (svgPromise) await svgPromise
        guard()
        const geometryStarted = now()
        const canUpdateInPlace = !effectsChanged && (canReuseRetainedText || appended)
        const activePatch = this.#cm ? patch : null
        const patchMatchesPrev = activePatch
          ? (incMod?.patchMatchesPrevSnapshot ?? undefined)
          : undefined
        if (isWindfoilBackend(nextRetained)) {
          const { applyAnalyticContent } = await loadAnalytic()
          // In-place writes can precede the awaited commit. A superseding rebuild must
          // refresh the whole geometry until #sw records the matching snapshot.
          if (canUpdateInPlace) this.#cm = false
          nextContent = await applyAnalyticContent(
            snapshot,
            nextRetained,
            resolvedOpts as DomSdfOptions,
            this.#m,
            tone,
            this.#c as AnalyticContentBundle | null,
            canUpdateInPlace,
            this.#em,
            signal,
            throwIfAborted,
            activePatch,
            patchMatchesPrev,
          )
        } else {
          const sdfBundle = this.#c as ContentBundle | null
          const updatedInPlace =
            canUpdateInPlace &&
            sdfUpdates &&
            sdfBundle?.u(
              sdfUpdates,
              snapshot,
              nextRetained,
              this.#m,
              tone,
              activePatch,
              patchMatchesPrev,
            )
          if (!updatedInPlace) {
            this.#gg ||= Boolean(
              sdfBundle &&
              snapshot.glyphs.length >
                ((sdfBundle.tg.getAttribute('sdfRect') as { count?: number } | undefined)?.count ??
                  0),
            )
            nextContent = createContent(
              snapshot,
              nextRetained,
              resolvedOpts,
              this.#m,
              tone,
              this.#em,
              this.#gg,
            )
          }
        }
        geometryBuildMs = now() - geometryStarted
      }
      if (reflowPromise) await reflowPromise
      if (svgPromise) await svgPromise
      guard()

      const oldContent = this.#c
      const oldRetained = this.#r
      const ownedPrevious = this.#o
      const activeContent = this.#sw(
        snapshot,
        nextContent,
        nextRetained,
        canReuseRetainedText || appended ? ownedPrevious : ownsNextRetained,
      )
      consumedHints = false
      forceRootRect = false
      // Only now: the build that supersedes this one has to draw them again too.
      this.#fa -= pendingFa
      this.#cs(
        snapshot,
        previousSnapshot,
        nextRetained,
        activeContent,
        nextRetained !== oldRetained || appended,
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
      )
      nextContent = null
      ownsNextRetained = false
      if (oldContent && oldContent !== activeContent) oldContent.d()
      if (oldRetained && oldRetained !== nextRetained && ownedPrevious && !appended) {
        oldRetained.dispose()
      }
      if (incrementalEligible && !(incrementalUsed && this.#im?.hasIncrementalCache(snapshot))) {
        this.#hy(snapshot, previousSnapshot !== null)
      }
      const reason: DomTextChangeReason = this.#in ? 'rebuild' : 'init'
      this.#in = true
      this.#oc(reason)
    } catch (error) {
      if (consumedHints) {
        this.#dhInvalid = true
        this.#dh = null
      }
      this.#roDirty ||= forceRootRect
      clearStaged()
      nextContent?.d()
      if (ownsNextRetained) nextRetained?.dispose()
      throw error
    } finally {
      finished = true
      cleanupTracePrewarm()
      signal.removeEventListener('abort', cleanupTracePrewarm)
      void preparedWorkerPromise?.then(
        (worker) => worker?.dispose(),
        () => undefined,
      )
      externalSignal?.removeEventListener('abort', forwardAbort)
      if (this.#a === controller) this.#a = null
    }
  }

  /** Loads the optional atlas-append chunk once and patches `atlas` in place. */
  async #patchAtlas(
    atlas: SdfAtlas,
    requests: readonly GlyphRequest[],
    signal: AbortSignal,
    large?: LargeText,
  ): Promise<SdfAtlas | null> {
    if (this.#d) return null
    const chunk =
      this.#apm ??
      (await (this.#ac ??= import('../atlas/appendAtlas.js')
        .then((mod) => (this.#apm = mod))
        .catch(() => null)))
    if (!chunk) return null
    this.#ga = true
    return chunk.appendGlyphs(
      this.renderer,
      this.source.ownerDocument,
      atlas,
      requests,
      this.options,
      signal,
      large,
    )
  }

  /** The text tone, reused while the root's colours and the page backdrop hold. */
  #rt(
    snapshot: DomLayoutSnapshot,
    incrementalUsed: boolean,
    previousSnapshot: DomLayoutSnapshot | null,
  ): ResolvedTextTone | null {
    const { tone: option, includeRootBackground, rectSelector } = this.options
    const { glyphs, rects } = snapshot
    const page = this.pageBackdrop
    const given = typeof option === 'object' ? option : undefined
    const explicitModel = (given?.model ?? 'auto') !== 'auto'
    const explicitBackdrop = (given?.backdrop ?? 'auto') !== 'auto'
    const fixedTone =
      option === false || (given && ('table' in given || (explicitModel && explicitBackdrop)))
    const rootStyle = fixedTone ? undefined : capturedRootStyles.get(glyphs)?.[1]
    const colors =
      fixedTone || rootStyle ? `${page}|${rootStyle?.backgroundColor}|${rootStyle?.color}` : ''
    let model: string | undefined
    const modelKey = (): string =>
      (model ??= rootStyle && !explicitModel ? toneModelKey(rootStyle) : '')
    const canReuse =
      colors &&
      colors === this.#ltc &&
      (!rootStyle ||
        ((!rects.length || rects === previousSnapshot?.rects) &&
          (incrementalUsed ||
            (modelKey() === this.#ltm &&
              (explicitBackdrop ||
                !page ||
                ((includeRootBackground === false || rects.length > 0) &&
                  hasOpaqueRootBackdrop(this.source.ownerDocument, rootStyle)))))))
    // An edit that keeps its tone does not read the model again.
    if (canReuse && incrementalUsed) return this.#lt
    this.#ltc = colors
    this.#ltm = modelKey()
    return canReuse
      ? this.#lt
      : (this.#lt = resolveDomTextTone(this.source, option, {
          glyphs,
          rects,
          rootRect:
            includeRootBackground !== false ||
            (rects.length > 0 && this.source.matches(rectSelector ?? DEFAULT_RECT_SELECTOR)),
          page,
          rootStyle,
        }))
  }

  /** Swaps the new content and backend in: returns the content now shown. */
  #sw(
    snapshot: DomLayoutSnapshot,
    nextContent: ContentBundle | AnalyticContentBundle | null,
    nextRetained: RetainedTextBackend,
    owns: boolean,
  ): ContentBundle | AnalyticContentBundle {
    this.source.ownerDocument.defaultView?.clearTimeout(this.#ht)
    this.#ht = 0
    const oldContent = this.#c
    let activeContent: ContentBundle | AnalyticContentBundle
    if (nextContent) {
      if (oldContent) (this.#renderBundle ?? this).remove(oldContent.g)
      if (
        !this.#renderBundle &&
        this.options.renderBundle &&
        (this.renderer.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend
      ) {
        // Cache the draw commands while keeping Three's transform and material checks active.
        // The shipped Three.js types omit the runtime BundleGroup.static property.
        let bundle: BundleGroup | Group
        try {
          bundle = Object.assign(new BundleGroup(), { static: false })
        } catch {
          bundle = new Group()
        }
        bundle.matrixAutoUpdate = false
        this.#renderBundle = bundle
        this.add(bundle)
      }
      ;(this.#renderBundle ?? this).add(nextContent.g)
      this.#c = nextContent
      activeContent = nextContent
      this.#smMesh = (activeContent.g as { isGroup?: boolean }).isGroup ? null : activeContent.g
      this.#mp = undefined
    } else {
      activeContent = oldContent!
    }
    this.#ub(nextContent !== null)
    const reflowable = this.options.reflowable === true
    this.#r = nextRetained
    this.#o = owns
    this.snapshot = reflowable ? snapshot : null
    this.#ps = reflowable ? null : snapshot
    this.#rf = null
    this.#w = snapshot.width
    this.#h = snapshot.height
    this.#pa(activeContent.g, snapshot.width, snapshot.height)
    this.#as = snapshot.atlasSignature
    this.#cm = true
    return activeContent
  }

  #pa(obj: Object3D, width: number, height: number): void {
    // From zero, so that no side of an unanchored text sits at -0.
    const x = 0 - width * this.#ax
    const y = 0 - height * this.#ay
    if (obj.position.x !== x || obj.position.y !== y || obj.position.z !== 0) {
      obj.position.set(x, y, 0)
      obj.updateMatrix()
      this.#mp = undefined
    }
  }

  #oc(reason: DomTextChangeReason): void {
    const onChange = this.options.onChange
    if (!onChange || this.#d) return
    try {
      onChange(this, reason)
    } catch (error) {
      this.options.onError?.(error)
    }
  }

  #ub(force: boolean): void {
    const b = this.#renderBundle
    const c = this.#c
    if (!b || !c) return
    // What the recorded draws depend on: buffers, instance counts and shaders.
    let s = ''
    b.traverse((x) => {
      const { geometry: g, material: m } = x as Partial<Mesh<InstancedBufferGeometry, Material>>
      if (g) s += `${g.id}:${g.instanceCount}:${m!.id}:${m!.version},`
    })
    if (force || s !== this.#bg) {
      this.#bg = s
      if ('isBundleGroup' in b) b.needsUpdate = true
    }
  }

  /** After a commit: the SVG overlay, traced outlines' retention and the stats. */
  #cs(
    snapshot: DomLayoutSnapshot,
    previousSnapshot: DomLayoutSnapshot | null,
    nextRetained: RetainedTextBackend,
    activeContent: ContentBundle | AnalyticContentBundle,
    storageChanged: boolean,
    atlasBuildMs: number,
    layoutReadMs: number,
    geometryBuildMs: number,
  ): void {
    const opts = this.options
    if (opts.svg) this.#om()
    if (this.#to && snapshot.requests !== previousSnapshot?.requests) {
      this.#to.retain(snapshot.requests.map((request) => request.key))
    }
    const windfoil = isWindfoilBackend(nextRetained) ? nextRetained : null
    const atlas = windfoil ? windfoil.companion : (nextRetained as SdfAtlas)
    // A plain capture holds no shapes and no colour glyphs: nothing to count.
    const plain =
      isDomSnapshot(snapshot) && !atlas?.colorLayer && !opts.svg && !snapshot.textShaping
    const [glyphs, shapes = 0, colorGlyphs = 0, fallbackGlyphs = 0, switchableGlyphs = 0] =
      activeContent.cs?.(snapshot) ??
      (plain ? [snapshot.glyphs.length] : countGlyphs(snapshot, atlas))
    if (storageChanged) {
      this.#sb = atlas ? sdfStorageBytes(atlas, opts.quality === 'high') : 0
    }
    this.#st = Object.freeze({
      atlasBuildMs,
      layoutReadMs,
      geometryBuildMs,
      glyphs,
      shapes,
      colorGlyphs,
      fallbackGlyphs,
      switchableGlyphs,
      rects: snapshot.rects.length,
      lines: snapshot.lineCount,
      draws: (activeContent.g as { isGroup?: boolean }).isGroup
        ? activeContent.g.children.length
        : 1,
      atlasWidth: atlas?.width ?? 0,
      atlasHeight: atlas?.height ?? 0,
      textBackend: windfoil ? windfoil.kind : ('sdf' as const),
      atlasMode: atlas?.mode ?? null,
      textStorageBytes: (windfoil?.storageBytes ?? 0) + (atlas ? this.#sb : 0),
    })
  }

  /** Cancels the scheduled rebuild (frame or timer) and optionally the incremental cache's hydrate timer. */
  #ct(cancelHydrate = true): void {
    const view = this.source.ownerDocument.defaultView
    view?.cancelAnimationFrame(this.#f)
    view?.clearTimeout(this.#t)
    this.#f = this.#t = 0
    if (cancelHydrate) {
      view?.clearTimeout(this.#ht)
      this.#ht = 0
    }
  }

  /** The incremental capture, loaded once: null when it does not load. */
  #li(): Promise<typeof SnapshotIncrementalModule | null> {
    return (this.#ic ??= import('./snapshotIncremental.js')
      .then((mod) => (this.#im = mod))
      .catch(() => null))
  }

  /** Fills the incremental snapshot cache: on microtask after an edit, 100 ms after a first build. */
  #hy(snapshot: DomLayoutSnapshot, hadPrevious: boolean): void {
    if (snapshot.blocks.length !== 1 && !pendingMultiRoots.has(snapshot)) return
    const run = (mod: typeof SnapshotIncrementalModule | null): void => {
      if (
        !this.#d &&
        snapshot === (this.#ps ?? this.snapshot) &&
        mod &&
        !mod.hasIncrementalCache(snapshot)
      ) {
        mod.hydrateCache(snapshot, this.source, this.options)
      }
    }
    const hydrate = (): void => {
      if (this.#im) run(this.#im)
      else void this.#li().then(run)
    }
    const view = this.source.ownerDocument.defaultView
    if (hadPrevious || !view) queueMicrotask(hydrate)
    else this.#ht = view.setTimeout(hydrate, 100)
  }

  #sr(forceAtlas = false, lazy = false): void {
    if (this.#d) return
    if (forceAtlas) this.#fa++
    const view = this.source.ownerDocument.defaultView
    if (!view) return
    const waiting = this.#t !== 0
    view.clearTimeout(this.#t)
    this.#t = 0
    if (this.#f !== 0) return
    const run = (): void => {
      this.#rr()
    }
    if (lazy) {
      const nowMs = now()
      if (!waiting) this.#dl = nowMs + ATTRIBUTE_MAX_WAIT_MS
      const delay = Math.min(ATTRIBUTE_DEBOUNCE_MS, Math.max(0, this.#dl - nowMs))
      this.#t = view.setTimeout(run, delay)
    } else this.#f = view.requestAnimationFrame(run)
  }

  #rr(): void {
    this.#f = this.#t = 0
    this.#fo = true
    void this.rebuild().catch((error: unknown) => {
      if (error instanceof DOMException && error.name === 'AbortError') return
      this.options.onError?.(error)
    })
  }

  #invalidateHints(): void {
    this.#dhInvalid = true
    this.#dh = null
  }

  #recordMutations(records: readonly MutationRecord[]): void {
    if (this.#dhInvalid) return
    const add = (n: Node): void => {
      ;(this.#dh ??= new Set()).add(n)
    }
    for (const record of records) {
      const target = record.target as Node | undefined
      if (record.type === 'characterData') {
        const parent = target?.parentElement
        if (target?.nodeType === 3 && parent) {
          add(parent)
          continue
        }
      } else if (
        record.type === 'childList' &&
        target?.nodeType === 1 &&
        target !== this.source &&
        (record as Partial<MutationRecord>).addedNodes?.length === 1 &&
        ((record as Partial<MutationRecord>).removedNodes?.length ?? 2) <= 1
      ) {
        const added = record.addedNodes[0]
        const removed = record.removedNodes[0]
        const fc = target.firstChild
        if (
          added?.nodeType === 3 &&
          (removed === undefined || removed.nodeType === 3) &&
          fc !== null &&
          fc === target.lastChild &&
          fc.nodeType === 3
        ) {
          add(target)
          continue
        }
      } else if (
        record.type === 'attributes' &&
        target?.nodeType === 1 &&
        (record.attributeName === 'style' || record.attributeName === 'class')
      ) {
        add(target)
        continue
      }
      this.#invalidateHints()
      return
    }
  }

  #co(): void {
    if (this.options.observe === false || this.#d) return
    const view = this.source.ownerDocument.defaultView
    if (!view) return

    let ro: number[] | undefined
    this.#ro = new ResizeObserver((entries) => {
      const e = entries[entries.length - 1] as Partial<ResizeObserverEntry> | undefined
      const b = e?.borderBoxSize?.[0]
      const r = e?.contentRect
      if (b || r) {
        const v = [b?.inlineSize ?? -1, b?.blockSize ?? -1, r?.width ?? -1, r?.height ?? -1]
        if (ro && v.every((n, i) => Math.abs(n - ro![i]!) <= 0.01)) return
        ro = v
      }
      this.#roDirty = true
      this.#sr()
    })
    this.#ro.observe(this.source)
    this.#mo = new MutationObserver((records) => {
      this.#recordMutations(records)
      this.#sr(
        false,
        records.every((record) => record.type === 'attributes'),
      )
    })
    this.#om()

    this.#uf = observeLayoutEvents(this.source, this.#lc !== lateFonts, (fontsLoaded) => {
      if (fontsLoaded) this.#to?.clear()
      this.#invalidateHints()
      this.#sr(fontsLoaded)
    })
  }

  #om(): void {
    const observer = this.#mo
    if (!observer) return
    observer.disconnect()
    const options = { attributes: true, characterData: true, childList: true, subtree: true }
    observer.observe(this.source, options)
    if (this.options.svg) this.#sm?.observeSvgUses(observer, this.source, options)
  }

  /** @internal Only used after a successful one-shot SDF capture. */
  [takeSdfContent]() {
    const { g, d, tg } = this.#c as ContentBundle
    forgetGlyphLayout(tg)
    const atlas = this.#o ? this.#r : null
    this.#c = null
    this.#o = false
    return { root: g, disposeMeshes: d, atlas }
  }

  override dispose(): void {
    if (this.#d) return
    this.#d = true
    this.#a?.abort(abortError('The DOM SDF instance was disposed'))
    this.#ct()
    this.#ro?.disconnect()
    this.#mo?.disconnect()
    this.#uf?.()
    if (this.#c) {
      ;(this.#renderBundle ?? this).remove(this.#c.g)
      this.#c.d()
    }
    this.#renderBundle?.removeFromParent()
    this.#renderBundle?.dispose()
    if (this.#o) this.#r?.dispose()
    this.#to?.clear()
    this.#to?.dispose?.()
    // What a disposed instance would keep alive.
    this.#renderBundle =
      this.#rf =
      this.#a =
      this.#ro =
      this.#mo =
      this.#uf =
      this.#c =
      this.#r =
      this.#to =
      this.#fc =
      this.snapshot =
      this.#ps =
      this.#dh =
      this.#lt =
      this.#smMesh =
      this.#mp =
        null
    this.#st = EMPTY_STATS
    if (this.options.selectable) this.source.classList.remove('sdf-selectable')
    this.clear()
    super.dispose()
  }
}
