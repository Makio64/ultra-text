import {
  DataTexture,
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  RGBAFormat,
  SRGBColorSpace,
  UnsignedByteType,
  type Texture,
} from 'three/webgpu'
import type { BuildSdfAtlasOptions, RasterColorBand, SdfColorLayer } from '../types.js'

interface DeferredColorBleedState {
  readonly bleeds: WeakMap<Uint8Array, { readonly applyCpu: () => void }>
  readonly ready: WeakMap<Uint8Array, { destroy(): void }>
}

const COLOR_BLEED_STATE_KEY = Symbol.for('ultra-text.gpuColorBleed')

function colorBleedRegistry(): DeferredColorBleedState | undefined {
  return (globalThis as Record<symbol, DeferredColorBleedState | undefined>)[COLOR_BLEED_STATE_KEY]
}

/** @internal Upload-ready colour band; ownership transfers to its atlas wrapper. */
export function createColorLayer(
  band: RasterColorBand,
  width: number,
  options: BuildSdfAtlasOptions,
  maxAnisotropy: number,
): SdfColorLayer {
  const reg = colorBleedRegistry()
  const gpuTexture = reg?.ready.get(band.data)
  if (gpuTexture) {
    reg!.ready.delete(band.data)
    const mipmaps = options.mipmaps ?? false
    const texture: Texture = new ExternalTexture(gpuTexture)
    const baseDispose = texture.dispose.bind(texture)
    let disposed = false
    texture.dispose = () => {
      if (disposed) return
      disposed = true
      try {
        baseDispose()
      } finally {
        gpuTexture.destroy()
      }
    }
    ;(texture as { image: unknown }).image = { width, height: band.height }
    texture.colorSpace = SRGBColorSpace
    texture.flipY = false
    texture.format = RGBAFormat
    texture.generateMipmaps = false
    texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
    texture.magFilter = LinearFilter
    texture.anisotropy = Math.max(1, Math.min(options.anisotropy ?? 1, maxAnisotropy))
    return { texture, top: band.top, height: band.height }
  }
  const deferred = reg?.bleeds.get(band.data)
  if (deferred) {
    reg!.bleeds.delete(band.data)
    deferred.applyCpu()
  }
  const texture = new DataTexture(band.data, width, band.height, RGBAFormat, UnsignedByteType)
  texture.colorSpace = SRGBColorSpace
  texture.flipY = false
  texture.generateMipmaps = options.mipmaps ?? false
  texture.minFilter = texture.generateMipmaps ? LinearMipmapLinearFilter : LinearFilter
  texture.magFilter = LinearFilter
  texture.anisotropy = Math.max(1, Math.min(options.anisotropy ?? 1, maxAnisotropy))
  texture.needsUpdate = true
  return { texture, top: band.top, height: band.height }
}
