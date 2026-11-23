import type { BuildSdfAtlasOptions, RasterAtlas } from '../types.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import type { ShapeRows } from './rasterize.js'
import {
  createGpuColorLayer,
  encodeMipmapChain,
  getDeviceMipPipeline,
  mipCount,
  resolveGpuDevice,
  texUsageOf,
  type VanillaGpuDeviceSource,
  type VanillaGpuTexture,
  type VanillaSdfAtlas,
  type VanillaSdfColorLayer,
} from './vanillaGpuHelpers.js'

function readRasterPixels(raster: RasterAtlas): Uint8ClampedArray {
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
): Promise<VanillaSdfAtlas> {
  options.signal?.throwIfAborted()
  const useWorker = options.cpuWorker !== false && typeof Worker !== 'undefined'
  const workerImport = useWorker ? import('./cpuWorker.js') : undefined
  let rgba = readRasterPixels(raster)
  let sdf: Uint8Array | undefined
  if (workerImport) {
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
  } else {
    preparedWorker?.dispose()
  }
  options.signal?.throwIfAborted()
  if (!sdf) {
    const { encodeSdfFromRgba } = await import('./cpuSdf.js')
    options.signal?.throwIfAborted()
    sdf = encodeSdfFromRgba(rgba, raster.width, raster.height, raster.pxRange)
  }

  const device = resolveGpuDevice(options.device)
  const mipmaps = options.mipmaps === true
  let gpuTexture: VanillaGpuTexture | undefined
  let colorLayer: VanillaSdfColorLayer | undefined

  if (device) {
    const texUsage = texUsageOf()
    const mipLevelCount = mipCount(raster.width, raster.height, mipmaps)
    gpuTexture = device.createTexture({
      size: [raster.width, raster.height],
      mipLevelCount,
      format: 'r8unorm',
      usage:
        texUsage.TEXTURE_BINDING |
        texUsage.COPY_DST |
        texUsage.COPY_SRC |
        (mipLevelCount > 1 ? texUsage.RENDER_ATTACHMENT : 0),
    })
    device.queue.writeTexture(
      { texture: gpuTexture, mipLevel: 0 },
      sdf,
      { offset: 0, bytesPerRow: raster.width, rowsPerImage: raster.height },
      [raster.width, raster.height],
    )
    if (mipLevelCount > 1) {
      const mip = getDeviceMipPipeline(device, 'r8unorm')
      const encoder = device.createCommandEncoder()
      encodeMipmapChain(device, encoder, gpuTexture, mipLevelCount, mip.pipeline, mip.sampler)
      device.queue.submit([encoder.finish()])
    }
    if (raster.colorBand) {
      colorLayer = createGpuColorLayer(device, raster.width, raster.colorBand, mipmaps)
    }
  } else if (raster.colorBand) {
    colorLayer = {
      data: raster.colorBand.data,
      width: raster.width,
      top: raster.colorBand.top,
      height: raster.colorBand.height,
    }
  }

  let disposed = false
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
    dispose(): void {
      if (disposed) return
      disposed = true
      colorLayer?.gpuTexture?.destroy()
      gpuTexture?.destroy()
    },
  }
}
