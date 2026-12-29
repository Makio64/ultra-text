import {
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  UnsignedByteType,
} from 'three/webgpu'

import type { BuildSdfAtlasOptions, RasterAtlas, SdfAtlas } from '../types.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import type * as CpuSdfModule from './cpuSdf.js'
import { shouldUseCpuWorker } from './cpuWorkerPolicy.js'
import {
  takeRasterRgba,
  takeRasterSlices,
  type MagnifiedRaster,
  type ShapeRows,
} from './rasterize.js'

let loadedEncoder: typeof CpuSdfModule.encodeSdfFromRgba | undefined
let loadedSliceEncoder: typeof CpuSdfModule.encodeSdfFromRgbaSlices | undefined
let encoderPromise: Promise<typeof CpuSdfModule> | undefined

/** @internal Worker code stays behind the optional CPU atlas entry. */
export const loadCpuWorkers = () => import('./cpuWorker.js')

/** @internal Start the encoder or an eligible worker while the controller captures the DOM. */
export function prepareCpuAtlas(cpuWorker: boolean | undefined, expectedTexels: number) {
  if (shouldUseCpuWorker(expectedTexels, cpuWorker)) {
    return loadCpuWorkers().then(({ prepareCpuWorker }) => prepareCpuWorker())
  }
  void loadCpuEncoder().catch(() => undefined)
  return null
}

/** @internal Overlap the main-thread encoder import and WASM compile with a CPU capture. */
export const loadCpuEncoder = () =>
  (encoderPromise ??= import('./cpuSdf.js')
    .then((mod) => {
      if (Object.hasOwn(mod, 'prewarmCpuSdfWasm')) mod.prewarmCpuSdfWasm()
      loadedEncoder = mod.encodeSdfFromRgba
      loadedSliceEncoder = mod.encodeSdfFromRgbaSlices
      return mod
    })
    .catch((error: unknown) => {
      encoderPromise = undefined
      throw error
    }))

function readPixels(raster: RasterAtlas): Uint8ClampedArray {
  const cached = takeRasterRgba(raster.canvas)
  if (cached?.byteLength === raster.width * raster.height * 4) return cached
  const context = raster.canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('buildCpuSdfAtlas: Canvas 2D is unavailable')
  return context.getImageData(0, 0, raster.width, raster.height).data
}

export async function buildCpuSdfAtlas(
  raster: RasterAtlas,
  options: Omit<BuildSdfAtlasOptions, 'mode'> = {},
  /** @internal */
  preparedWorker?: PreparedCpuWorker | null,
  /** @internal */
  controllerPolicy = false,
): Promise<SdfAtlas> {
  const { width, height, pxRange, bakeSize, glyphs, shapeTop, magnified } = raster as RasterAtlas &
    ShapeRows &
    MagnifiedRaster
  const { signal, mipmaps = false, anisotropy = 1, cpuWorker } = options
  let sdf: Uint8Array | undefined
  let rgba: Uint8ClampedArray
  try {
    signal?.throwIfAborted()
    const useWorker = controllerPolicy
      ? shouldUseCpuWorker(
          width * height,
          cpuWorker,
          Boolean(preparedWorker && preparedWorker.error === undefined),
        )
      : cpuWorker !== false && typeof Worker !== 'undefined'
    const workerImport = useWorker ? loadCpuWorkers() : undefined
    if (workerImport) {
      rgba = readPixels(raster)
      try {
        const { encodeInWorker } = await workerImport
        // The worker takes the alpha out of the pixels directly via encodeSdfFromRgba.
        sdf = await encodeInWorker(
          rgba,
          width,
          height,
          pxRange,
          signal,
          preparedWorker,
          // Only the default policy may run strip zero on the caller after a prior CPU bake.
          cpuWorker === true ? undefined : loadedEncoder,
        )
      } catch {
        signal?.throwIfAborted()
        // A worker can fail to load under CSP or an older bundler. Its transferred
        // input may already be detached, so recapture before the synchronous fallback.
        if (rgba.byteLength === 0) rgba = readPixels(raster)
      }
      signal?.throwIfAborted()
      if (!sdf) {
        let encode = loadedEncoder
        if (!encode) {
          encode = (await loadCpuEncoder()).encodeSdfFromRgba
          signal?.throwIfAborted()
        }
        sdf = encode(rgba, width, height, pxRange)
      }
    } else {
      const pendingEncoder = loadedEncoder ? null : loadCpuEncoder()
      const slices = takeRasterSlices(raster.canvas)
      if (slices && slices.top.byteLength + slices.bottom.byteLength === width * height * 4) {
        const encodeSlices = loadedSliceEncoder ?? (await pendingEncoder!).encodeSdfFromRgbaSlices
        signal?.throwIfAborted()
        sdf = encodeSlices(slices.top, slices.bottom, width, height, pxRange)
        rgba = slices.top
      } else {
        rgba = readPixels(raster)
        const encode = loadedEncoder ?? (await pendingEncoder!).encodeSdfFromRgba
        signal?.throwIfAborted()
        sdf = encode(rgba, width, height, pxRange)
      }
    }
    if (magnified) {
      // A worker may have taken the pixels it encoded.
      if (!rgba.byteLength) rgba = readPixels(raster)
      magnified.refine(sdf, rgba, pxRange)
    }
  } finally {
    preparedWorker?.dispose()
  }
  const texture = new DataTexture(sdf, width, height, RedFormat, UnsignedByteType)
  texture.name = 'ultra-text runtime SDF atlas (CPU EDT)'
  texture.colorSpace = NoColorSpace
  texture.flipY = false
  texture.generateMipmaps = mipmaps
  texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
  texture.magFilter = LinearFilter
  texture.anisotropy = mipmaps ? Math.max(1, anisotropy) : 1
  texture.needsUpdate = true

  let disposed = false
  return {
    ...(shapeTop === undefined ? {} : { shapeTop }),
    texture,
    width,
    height,
    pxRange,
    bakeSize,
    glyphs,
    mode: 'cpu',
    dispose(): void {
      if (disposed) return
      disposed = true
      texture.dispose()
    },
  }
}
