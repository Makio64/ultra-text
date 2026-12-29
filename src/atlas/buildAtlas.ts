import type { WebGPURenderer } from 'three/webgpu'

import { isColorCandidate } from '../dom/fontCanvas.js'
import type {
  BuildSdfAtlasOptions,
  GlyphRequest,
  RasterAtlas,
  SdfAtlas,
  TextBatchOptions,
} from '../types.js'
import { prefersColdCpu } from './coldAtlas.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import { prepareAtlasPasses } from './gpuAtlas.js'
import { peekDeferredColorBleed, takeReadyGpuColorTexture, TILED_MAX_TEXELS } from './gpuCommon.js'
// Keep the first GPU atlas in the static graph. A deferred import stalls first draw on mobile.
import { buildGpuSdfAtlas } from './gpuEncode.js'
import type { RasterizeOptions } from './rasterize.js'

function prefersColdBatchCpu(
  renderer: WebGPURenderer,
  mode: BuildSdfAtlasOptions['mode'],
  mipmaps: boolean,
  padding: number,
  estimatedTexels: number,
): boolean {
  return estimatedTexels <= TILED_MAX_TEXELS && prefersColdCpu(renderer, mode, mipmaps, padding)
}

/** @internal Resolves batch rasterization and atlas build options using cold-CPU policy. */
export function planBatchAtlasOptions(
  renderer: WebGPURenderer,
  requests: readonly GlyphRequest[],
  options: Readonly<TextBatchOptions>,
  signal: AbortSignal,
  appendable: RasterizeOptions['appendable'],
  previousAtlas?: SdfAtlas,
): readonly [
  isGpuUpload: boolean,
  rasterOptions: RasterizeOptions,
  atlasOptions: BuildSdfAtlasOptions,
] {
  const isWebGpu =
    renderer.initialized &&
    (renderer.backend as { readonly isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend ===
      true
  const padding = options.padding ?? 12
  const bakeSize = options.bakeSize ?? 96
  const estimatedTexels =
    requests.length *
    Math.ceil(bakeSize * 0.55 + padding * 2) *
    Math.ceil(bakeSize * 0.8 + padding * 2)
  const hasColorOrShape = requests.some(
    (r) => Boolean(r.shape) || isColorCandidate(r, options.colorGlyphs),
  )
  const cpuRaster =
    options.atlasMode === 'cpu' ||
    (!hasColorOrShape &&
      prefersColdBatchCpu(
        renderer,
        options.atlasMode,
        options.quality === 'high',
        padding,
        estimatedTexels,
      ))
  const isGpuUpload = !cpuRaster && isWebGpu
  const rasterOptions: RasterizeOptions = {
    signal,
    previousAtlas,
    ...(options.quality !== 'high' ? { trimSideBearings: true } : {}),
    appendable,
    ...(isGpuUpload
      ? { gpuUpload: true, deferColorBleed: true }
      : cpuRaster
        ? { gpuUpload: false }
        : {}),
    ...(options.colorGlyphs !== undefined ? { colorGlyphs: options.colorGlyphs } : {}),
    ...(options.bakeSize !== undefined ? { bakeSize: options.bakeSize } : {}),
    ...(options.padding !== undefined ? { padding: options.padding } : {}),
    ...(options.maxAtlasSize !== undefined ? { maxAtlasSize: options.maxAtlasSize } : {}),
  }
  const atlasOptions: BuildSdfAtlasOptions = {
    signal,
    mipmaps: options.quality === 'high',
    anisotropy: options.quality === 'high' ? 4 : 1,
    ...(options.atlasMode === undefined ? {} : { mode: options.atlasMode }),
    ...(options.cpuWorker === undefined ? {} : { cpuWorker: options.cpuWorker }),
  }
  return [isGpuUpload, rasterOptions, atlasOptions]
}

function retainAtlas(atlas: SdfAtlas, signal?: AbortSignal): SdfAtlas {
  if (signal?.aborted) {
    atlas.dispose()
    signal.throwIfAborted()
  }
  return atlas
}

function attachColorLayer(
  atlas: SdfAtlas,
  colorLayer: NonNullable<SdfAtlas['colorLayer']>,
): SdfAtlas {
  let disposed = false
  return {
    ...atlas,
    colorLayer,
    dispose() {
      if (disposed) return
      disposed = true
      try {
        atlas.dispose()
      } finally {
        colorLayer.texture.dispose()
      }
    },
  }
}

import type * as ColorTextureModule from './colorTexture.js'
let cachedColorMod: typeof ColorTextureModule | undefined

const loadColorMod = async (): Promise<typeof ColorTextureModule> =>
  (cachedColorMod ??= await import('./colorTexture.js'))

async function withColorLayer(
  atlas: SdfAtlas,
  raster: RasterAtlas,
  renderer: WebGPURenderer,
  options: BuildSdfAtlasOptions,
): Promise<SdfAtlas> {
  let colorLayer: SdfAtlas['colorLayer']
  try {
    const { createColorLayer } = cachedColorMod ?? (await loadColorMod())
    options.signal?.throwIfAborted()
    colorLayer = createColorLayer(
      raster.colorBand!,
      raster.width,
      options,
      renderer.getMaxAnisotropy(),
    )
    options.signal?.throwIfAborted()
    return attachColorLayer(atlas, colorLayer)
  } catch (error) {
    try {
      atlas.dispose()
    } finally {
      // A failure before createColorLayer consumes the texture leaves it unowned.
      takeReadyGpuColorTexture(raster.colorBand!.data)?.destroy()
      colorLayer?.texture.dispose()
    }
    throw error
  }
}

let warnedGpuFallback = false

/** @internal Start compiling for live labels before DOM capture knows the atlas dimensions. */
export function prepareBatchAtlas(
  renderer: WebGPURenderer,
  mode: BuildSdfAtlasOptions['mode'],
  padding: number,
  mipmaps: boolean,
  signal: AbortSignal,
): void {
  // Preparing marks the device warm. Defer any possible cold CPU choice to the packed
  // raster, where its actual area and colour layers are known.
  if (
    mode === 'cpu' ||
    !renderer.initialized ||
    !(renderer.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend ||
    prefersColdCpu(renderer, mode, mipmaps, padding)
  )
    return
  try {
    // Same medium-atlas hint as DomSdf.prewarmGpu. The encoder uses the actual dimensions.
    prepareAtlasPasses(renderer, padding, mipmaps, signal, 512 * 512)
  } catch {
    // Speculative setup cannot bypass the normal GPU failure and CPU fallback paths.
  }
}

/** @internal Hook for overlapping GPU SDF validation with downstream geometry creation. */
export interface ProvisionalAtlasHook {
  stage(atlas: SdfAtlas): void
  rollback(): void
}

/**
 * Builds the retained single-channel SDF atlas from a packed glyph mask.
 *
 * `mode: 'gpu'` runs the WebGPU compute encoder and rethrows if a real WebGPU
 * backend is unavailable, if the device's limits cannot hold the passes, or if
 * the device reports an error for them; `'cpu'` runs the exact Euclidean
 * distance transform. Auto can choose CPU for a small cold Windows atlas.
 * Elsewhere it tries GPU and falls back to CPU with a warning once per page.
 * An aborted `signal` rejects with the abort reason and disposes any atlas
 * that was already produced. The caller owns the returned atlas.
 */
export function buildSdfAtlas(
  renderer: WebGPURenderer,
  raster: RasterAtlas,
  options?: BuildSdfAtlasOptions,
): Promise<SdfAtlas>
/** @internal */
export function buildSdfAtlas(
  renderer: WebGPURenderer,
  raster: RasterAtlas,
  options: BuildSdfAtlasOptions | undefined,
  provisional: ProvisionalAtlasHook | undefined,
  preparedWorker?: PreparedCpuWorker | Promise<PreparedCpuWorker | null> | null,
  controllerPolicy?: boolean,
): Promise<SdfAtlas>
export async function buildSdfAtlas(
  renderer: WebGPURenderer,
  raster: RasterAtlas,
  options: BuildSdfAtlasOptions = {},
  provisional?: ProvisionalAtlasHook,
  preparedWorker?: PreparedCpuWorker | Promise<PreparedCpuWorker | null> | null,
  controllerPolicy = false,
): Promise<SdfAtlas> {
  const mode = options.mode
  options.signal?.throwIfAborted()

  const buildCpu = async (useWorkerPolicy = controllerPolicy): Promise<SdfAtlas> => {
    const { buildCpuSdfAtlas } = await import('./cpuAtlas.js')
    const worker = preparedWorker ? await preparedWorker : undefined
    if (options.signal?.aborted) {
      worker?.dispose()
      options.signal.throwIfAborted()
    }
    return retainAtlas(
      await (worker || useWorkerPolicy
        ? buildCpuSdfAtlas(raster, options, worker ?? undefined, useWorkerPolicy)
        : buildCpuSdfAtlas(raster, options)),
      options.signal,
    )
  }
  let atlas: SdfAtlas
  if (mode === 'cpu') atlas = await buildCpu()
  else if (
    !raster.colorBand &&
    !('shapeTop' in raster) &&
    raster.width * raster.height <= TILED_MAX_TEXELS &&
    prefersColdCpu(renderer, mode, options.mipmaps === true, raster.pxRange)
  ) {
    try {
      atlas = await buildCpu(true)
    } catch {
      options.signal?.throwIfAborted()
      return buildSdfAtlas(renderer, raster, { ...options, mode: 'gpu' }, provisional)
    }
  } else {
    const isDeferredBleed = Boolean(
      raster.colorBand && peekDeferredColorBleed(raster.colorBand.data),
    )
    const canStageProvisional = Boolean(provisional && !isDeferredBleed)
    let stagedAtlas: SdfAtlas | undefined
    let stagedCandidate: SdfAtlas | undefined
    let stagedColorLayer: SdfAtlas['colorLayer']
    try {
      const colorMod =
        canStageProvisional && raster.colorBand
          ? (cachedColorMod ?? (await loadColorMod()))
          : undefined
      options.signal?.throwIfAborted()
      const built = canStageProvisional
        ? await buildGpuSdfAtlas(renderer, raster, options, (candidate) => {
            stagedCandidate = candidate
            if (raster.colorBand && colorMod) {
              stagedColorLayer = colorMod.createColorLayer(
                raster.colorBand,
                raster.width,
                options,
                renderer.getMaxAnisotropy(),
              )
              stagedAtlas = attachColorLayer(candidate, stagedColorLayer)
            } else {
              stagedAtlas = candidate
            }
            provisional!.stage(stagedAtlas)
          })
        : await buildGpuSdfAtlas(renderer, raster, options)
      const resolved = stagedAtlas && built === stagedCandidate ? stagedAtlas : built
      if (resolved !== stagedAtlas) stagedColorLayer?.texture.dispose()
      atlas = retainAtlas(resolved, options.signal)
    } catch (error) {
      // A late abort can discard the field before the colour layer is attached.
      if (isDeferredBleed) takeReadyGpuColorTexture(raster.colorBand!.data)?.destroy()
      provisional?.rollback()
      ;(stagedAtlas ?? stagedColorLayer?.texture)?.dispose()
      if (mode === 'gpu') throw error
      options.signal?.throwIfAborted()
      if (!warnedGpuFallback) {
        warnedGpuFallback = true
        console.warn('ultra-text: falling back to CPU SDF', error)
      }
      atlas = await buildCpu()
    }
  }
  // `SdfAtlas.shapeTop` names the rows of the monochrome shapes. The texture repeats it for
  // a material that is handed the texture without that field.
  if (atlas.shapeTop !== undefined) atlas.texture.userData['ultraShapeTop'] = atlas.shapeTop
  if (atlas.colorLayer || !raster.colorBand) return atlas
  return withColorLayer(atlas, raster, renderer, options)
}
