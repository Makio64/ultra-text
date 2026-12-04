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
import { takeRasterRgba, type ShapeRows } from './rasterize.js'

/** @internal Overlap the main-thread encoder import with an intentional CPU capture. */
export const loadCpuEncoder = () => import('./cpuSdf.js')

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
): Promise<SdfAtlas> {
  const { width, height, pxRange, bakeSize, glyphs, shapeTop } = raster as RasterAtlas & ShapeRows
  const { signal, mipmaps = false, anisotropy = 1, cpuWorker } = options
  signal?.throwIfAborted()
  const useWorker = cpuWorker !== false && typeof Worker !== 'undefined'
  const workerImport = useWorker ? import('./cpuWorker.js') : undefined
  let rgba = readPixels(raster)
  let sdf: Uint8Array | undefined
  if (workerImport) {
    try {
      const { encodeInWorker } = await workerImport
      // The worker takes the alpha out of the pixels directly via encodeSdfFromRgba.
      sdf = await encodeInWorker(rgba, width, height, pxRange, signal, preparedWorker)
    } catch {
      signal?.throwIfAborted()
      // A worker can fail to load under CSP or an older bundler. Its transferred
      // input may already be detached, so recapture before the synchronous fallback.
      if (rgba.byteLength === 0) rgba = readPixels(raster)
    }
  } else {
    preparedWorker?.dispose()
  }
  signal?.throwIfAborted()
  if (!sdf) {
    const { encodeSdfFromRgba } = await loadCpuEncoder()
    signal?.throwIfAborted()
    sdf = encodeSdfFromRgba(rgba, width, height, pxRange)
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
