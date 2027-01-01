import type { WebGPURenderer } from 'three/webgpu'

import { needsGpuEncoder } from '../dom/fontCanvas.js'
import type {
  BuildSdfAtlasOptions,
  GlyphRequest,
  RasterAtlas,
  SdfAtlas,
  TextBatchOptions,
} from '../types.js'
import {
  atlasDevice,
  estimateTexels,
  onWebGpu,
  prefersColdCpu,
  usesWindowsCpuEdt,
} from './coldAtlas.js'
import { encodeSmallCpuAtlas } from './cpuSmall.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import { shouldUseCpuWorker } from './cpuWorkerPolicy.js'
import { loadGpuEncode, prepareGpuAtlas } from './gpuLoader.js'
import { peekDeferredColorBleed, takeReadyGpuColorTexture, TILED_MAX_TEXELS } from './gpuState.js'
import type { RasterizeOptions, RasterUpload } from './rasterize.js'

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
  const padding = options.padding ?? 12
  const bakeSize = options.bakeSize ?? 96
  const cpuRaster =
    options.atlasMode === 'cpu' ||
    (!needsGpuEncoder(requests, options.colorGlyphs) &&
      estimateTexels(requests.length, bakeSize, padding) <= TILED_MAX_TEXELS &&
      prefersColdCpu(renderer, options.atlasMode, options.quality === 'high', padding))
  const isGpuUpload = !cpuRaster && onWebGpu(renderer)
  const rasterOptions: RasterizeOptions = {
    signal,
    previousAtlas,
    ...(options.quality !== 'high' ? { trimSideBearings: true } : {}),
    appendable,
    ...(isGpuUpload
      ? { gpuUpload: true, deferColorBleed: true }
      : cpuRaster || renderer.initialized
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

/** @internal Starts the GPU encoder that labels need, before the DOM capture knows their atlas. */
export function prepareBatchAtlas(
  renderer: WebGPURenderer,
  mode: BuildSdfAtlasOptions['mode'],
  padding: number,
  mipmaps: boolean,
  signal?: AbortSignal,
): void {
  if (mode === 'cpu' || !onWebGpu(renderer) || prefersColdCpu(renderer, mode, mipmaps, padding))
    return
  // Same medium-atlas hint as DomSdf.prewarmGpu. The encoder uses the actual dimensions.
  prepareGpuAtlas(renderer, padding, mipmaps, signal, 512 * 512)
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
 * distance transform. Auto can choose CPU for a small cold monochrome atlas.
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

  const { width, height, pxRange } = raster
  const { gpuUpload } = raster as RasterAtlas & RasterUpload
  const cold =
    (!mode || mode === 'auto') &&
    !raster.colorBand &&
    !('shapeTop' in raster) &&
    !options.mipmaps &&
    pxRange <= 12 &&
    width * height <= TILED_MAX_TEXELS &&
    (gpuUpload === undefined ? prefersColdCpu(renderer, mode, false, pxRange) : !gpuUpload)

  const buildCpu = async (useWorkerPolicy = controllerPolicy): Promise<SdfAtlas> => {
    const worker = preparedWorker ? await preparedWorker : undefined
    if (options.signal?.aborted) {
      worker?.dispose()
      options.signal.throwIfAborted()
    }
    // Keep explicit CPU requests and WebGL fallback on the original distance transform.
    const device = cold && onWebGpu(renderer) && atlasDevice(renderer)
    if (
      device &&
      !worker &&
      !shouldUseCpuWorker(width * height, options.cpuWorker) &&
      !usesWindowsCpuEdt(device)
    ) {
      const small = encodeSmallCpuAtlas(raster, options)
      if (small) return small
    }
    const { buildCpuSdfAtlas } = await import('./cpuAtlas.js')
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
  // The WebGL fallback keeps the caller's worker policy and needs no GPU imports.
  const fallback = renderer.initialized && !onWebGpu(renderer) && gpuUpload === false
  if (mode === 'cpu' || (mode !== 'gpu' && fallback)) atlas = await buildCpu()
  else if (cold) {
    try {
      atlas = retainAtlas(await buildCpu(true), options.signal)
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
      const [{ buildGpuSdfAtlas }, colorMod] = await Promise.all([
        loadGpuEncode(),
        canStageProvisional && raster.colorBand ? loadColorMod() : undefined,
      ])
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
