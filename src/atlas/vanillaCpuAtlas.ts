import type { BuildSdfAtlasOptions, RasterAtlas } from '../types.js'
import type * as CpuSdfModule from './cpuSdf.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import { shouldUseCpuWorker } from './cpuWorkerPolicy.js'
import { takeRasterRgba, takeRasterSlices, type ShapeRows } from './rasterize.js'
import {
  createGpuColorLayer,
  resolveGpuDevice,
  uploadAtlasTexture,
  type VanillaGpuDeviceSource,
  type VanillaGpuTexture,
  type VanillaSdfAtlas,
  type VanillaSdfColorLayer,
} from './vanillaGpuHelpers.js'

let loadedVanillaEncoder: typeof CpuSdfModule.encodeSdfFromRgba | undefined
let loadedVanillaSliceEncoder: typeof CpuSdfModule.encodeSdfFromRgbaSlices | undefined
let vanillaEncoderPromise: Promise<typeof CpuSdfModule> | undefined

/** @internal Overlap the main-thread encoder import and WASM compile with a CPU capture. */
export const loadVanillaCpuEncoder = () =>
  (vanillaEncoderPromise ??= import('./cpuSdf.js')
    .then((mod) => {
      if (Object.hasOwn(mod, 'prewarmCpuSdfWasm')) mod.prewarmCpuSdfWasm()
      loadedVanillaEncoder = mod.encodeSdfFromRgba
      loadedVanillaSliceEncoder = mod.encodeSdfFromRgbaSlices
      return mod
    })
    .catch((error: unknown) => {
      vanillaEncoderPromise = undefined
      throw error
    }))

function readRasterPixels(raster: RasterAtlas): Uint8ClampedArray {
  const cached = takeRasterRgba(raster.canvas)
  if (cached?.byteLength === raster.width * raster.height * 4) return cached
  const context = raster.canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('buildVanillaCpuSdfAtlas: Canvas 2D is unavailable')
  return context.getImageData(0, 0, raster.width, raster.height).data
}

/** Engine-agnostic CPU EDT SDF atlas builder, with optional upload to a raw WebGPU `GPUDevice`. */
export async function buildVanillaCpuSdfAtlas(
  raster: RasterAtlas,
  options: Omit<BuildSdfAtlasOptions, 'mode'> & { device?: VanillaGpuDeviceSource } = {},
  /** @internal */
  preparedWorker?: PreparedCpuWorker | null,
  /** @internal */
  controllerPolicy = false,
): Promise<VanillaSdfAtlas> {
  let sdf: Uint8Array | undefined
  try {
    options.signal?.throwIfAborted()
    const useWorker = controllerPolicy
      ? shouldUseCpuWorker(
          raster.width * raster.height,
          options.cpuWorker,
          Boolean(preparedWorker && preparedWorker.error === undefined),
        )
      : options.cpuWorker !== false && typeof Worker !== 'undefined'
    const workerImport = useWorker ? import('./cpuWorker.js') : undefined
    if (workerImport) {
      let rgba = readRasterPixels(raster)
      try {
        const { encodeInWorker } = await workerImport
        sdf = await encodeInWorker(
          rgba,
          raster.width,
          raster.height,
          raster.pxRange,
          options.signal,
          preparedWorker,
        )
      } catch {
        options.signal?.throwIfAborted()
        if (rgba.byteLength === 0) rgba = readRasterPixels(raster)
      }
      options.signal?.throwIfAborted()
      if (!sdf) {
        let encode = loadedVanillaEncoder
        if (!encode) {
          encode = (await loadVanillaCpuEncoder()).encodeSdfFromRgba
          options.signal?.throwIfAborted()
        }
        sdf = encode(rgba, raster.width, raster.height, raster.pxRange)
      }
    } else {
      preparedWorker?.dispose()
      const slices = takeRasterSlices(raster.canvas)
      if (
        slices &&
        slices.top.byteLength + slices.bottom.byteLength === raster.width * raster.height * 4
      ) {
        const encodeSlices =
          loadedVanillaSliceEncoder ?? (await loadVanillaCpuEncoder()).encodeSdfFromRgbaSlices
        options.signal?.throwIfAborted()
        sdf = encodeSlices(slices.top, slices.bottom, raster.width, raster.height, raster.pxRange)
      } else {
        const rgba = readRasterPixels(raster)
        const encode = loadedVanillaEncoder ?? (await loadVanillaCpuEncoder()).encodeSdfFromRgba
        options.signal?.throwIfAborted()
        sdf = encode(rgba, raster.width, raster.height, raster.pxRange)
      }
    }
  } finally {
    preparedWorker?.dispose()
  }

  const device = resolveGpuDevice(options.device)
  const mipmaps = options.mipmaps === true
  let gpuTexture: VanillaGpuTexture | undefined
  let colorLayer: VanillaSdfColorLayer | undefined

  let disposed = false
  function dispose(): void {
    if (disposed) return
    disposed = true
    try {
      colorLayer?.gpuTexture?.destroy()
    } finally {
      gpuTexture?.destroy()
    }
  }

  try {
    if (device) {
      const mipMod = mipmaps ? await import('./gpuMipmaps.js') : undefined
      options.signal?.throwIfAborted()
      gpuTexture = uploadAtlasTexture(device, raster.width, raster.height, sdf, 'r8unorm', mipMod)
      if (raster.colorBand) {
        colorLayer = createGpuColorLayer(device, raster.width, raster.colorBand, mipMod)
      }
    } else if (raster.colorBand) {
      colorLayer = {
        data: raster.colorBand.data,
        width: raster.width,
        top: raster.colorBand.top,
        height: raster.colorBand.height,
      }
    }

    const { shapeTop } = raster as RasterAtlas & ShapeRows
    return {
      ...(shapeTop === undefined ? {} : { shapeTop }),
      ...(colorLayer ? { colorLayer } : {}),
      ...(gpuTexture ? { gpuTexture } : {}),
      data: sdf,
      width: raster.width,
      height: raster.height,
      pxRange: raster.pxRange,
      bakeSize: raster.bakeSize,
      glyphs: raster.glyphs,
      mode: 'cpu',
      mipmaps,
      anisotropy: mipmaps ? Math.max(1, options.anisotropy ?? 1) : 1,
      dispose,
    }
  } catch (error) {
    dispose()
    throw error
  }
}
