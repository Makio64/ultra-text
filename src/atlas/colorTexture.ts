import {
  DataTexture,
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  RedFormat,
  RGBAFormat,
  SRGBColorSpace,
  UnsignedByteType,
  type Node,
  type Texture,
} from 'three/webgpu'
import {
  dot,
  float,
  max,
  min,
  mix,
  sRGBTransferEOTF,
  step,
  texture as sampleTexture,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl'
import { LUMINANCE } from '../dom/tone.js'
import { outsideShadowPass } from '../text/GlyphTextMaterial.js'
import type { BuildSdfAtlasOptions, RasterColorBand, SdfColorLayer } from '../types.js'

interface DeferredColorBleedState {
  readonly bleeds: WeakMap<Uint8Array, { readonly applyCpu: () => void }>
  readonly ready: WeakMap<Uint8Array, { destroy(): void }>
}

const COLOR_BLEED_STATE_KEY = Symbol.for('ultra-text.gpuColorBleed')

function colorBleedRegistry(): DeferredColorBleedState | undefined {
  return (globalThis as Record<symbol, DeferredColorBleedState | undefined>)[COLOR_BLEED_STATE_KEY]
}

/** The see-through glyphs' opacity, in a one-channel texture that goes with the colour's. */
function opacityOf(
  { opacity: data, top, height }: RasterColorBand,
  width: number,
  colour: Texture,
): Required<Pick<SdfColorLayer, 'opacity' | 'ink'>> {
  const map = new DataTexture(data, width, height, RedFormat, UnsignedByteType)
  map.generateMipmaps = colour.minFilter === LinearMipmapLinearFilter
  map.minFilter = colour.minFilter
  map.magFilter = LinearFilter
  map.anisotropy = colour.anisotropy
  map.needsUpdate = true
  colour.addEventListener('dispose', () => map.dispose())
  // The band takes the atlas's last rows, so `top + height` is the atlas's height.
  const above = uniform(top / height)
  const opacity = (uv: Node<'vec2'>): Node<'float'> => {
    const at = vec2(uv.x, uv.y.add(uv.y.sub(1).mul(above))).toConst()
    // Rows above the band hold text, which is solid.
    return max(sampleTexture(map, at).r, step(at.y, 0)).toConst()
  }
  return {
    opacity,
    ink(uv, rgb, weight, tone) {
      const own = opacity(uv)
      let ink: Node<'vec4'> = vec4(rgb, own)
      if (tone) {
        // A browser blends sRGB values. The factor by which a linear blend has to differ is
        // another for each channel: the alpha takes the largest, and the others lean on the
        // backdrop.
        const factorOf = (channel: Node<'float'>) =>
          tone.apply(float(1), tone.inkTerms(vec3(channel)).toConst(), undefined, own)
        const each = vec3(factorOf(rgb.r), factorOf(rgb.g), factorOf(rgb.b)).toConst()
        // Over a backdrop nobody knows, one factor for all channels keeps the ink's own hue.
        const known = uniform(1).onRenderUpdate(() => (tone.resolved.assumed ? 0 : 1))
        const factors = mix(vec3(dot(each, vec3(...LUMINANCE))), each, known).toConst()
        const most = max(max(factors.r, factors.g), factors.b).toConst()
        const backdrop = sRGBTransferEOTF(vec3(tone.ink.x)) as Node<'vec3'>
        const shown = vec4(mix(backdrop, rgb, factors.div(most)), min(1, own.mul(most)))
        // Ink in the text's own colour is converted with the text's coverage.
        ink = mix(ink, shown, weight).toConst()
      }
      return {
        rgb: ink.rgb,
        weight,
        // A light's shadow map takes the exact opacity.
        fill: (fill) =>
          outsideShadowPass(
            vec4(fill?.rgb ?? ink.rgb, ink.a.mul(fill?.a ?? 1)),
            vec4(0, 0, 0, own.mul(fill?.a ?? 1)),
          ),
      }
    },
  }
}

/** @internal Upload-ready colour band; ownership transfers to its atlas wrapper. */
export function createColorLayer(
  band: RasterColorBand,
  width: number,
  options: BuildSdfAtlasOptions,
  maxAnisotropy: number,
): SdfColorLayer {
  const layerOf = (texture: Texture): SdfColorLayer => ({
    texture,
    top: band.top,
    height: band.height,
    ...(band.opacity ? opacityOf(band, width, texture) : {}),
  })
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
    return layerOf(texture)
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
  return layerOf(texture)
}
