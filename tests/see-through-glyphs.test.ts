import type { WebGPURenderer } from 'three/webgpu'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { appendGlyphs } from '../src/atlas/appendAtlas.js'
import { buildSdfAtlas, rasterizeGlyphAtlas } from '../src/atlas/index.js'
import { takeRasterRgba } from '../src/atlas/rasterize.js'
import type { GlyphRequest, RasterAtlas, SdfAtlas } from '../src/types.js'
import { rasterizeGlyphAtlas as rasterizeForVanilla } from '../src/vanilla.js'
import { installFakeGlyphCanvas } from './helpers/fake-glyph-canvas.js'

const font = {
  key: 'face',
  canvasFont: '32px sans-serif',
  family: 'sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 32,
} as const
const request = (character: string): GlyphRequest => ({ key: character, character, font })
const LETTER = request('A')
const SOLID = request('😀')
const GLASS = request('🫧')
const LATER = request('🍎')

beforeEach(() => {
  const square = { boxes: [[0, 0, 0.8, 0.8]], advance: 1, color: [40, 120, 220] } as const
  installFakeGlyphCanvas({
    A: { boxes: [[0, 0, 0.6, 0.7]], advance: 0.7 },
    '😀': square,
    '🍎': square,
    '🫧': { ...square, alpha: 0.6 },
  })
  vi.stubGlobal(
    'ImageData',
    class {
      constructor(
        readonly data: Uint8ClampedArray,
        readonly width: number,
        readonly height: number,
      ) {}
    },
  )
})

/** The texel in the middle of a glyph. */
function middle({ glyphs, width, height }: RasterAtlas, { key }: GlyphRequest) {
  const { u0, v0, u1, v1 } = glyphs.get(key)!
  return { x: Math.floor(((u0 + u1) / 2) * width), y: Math.floor(((v0 + v1) / 2) * height) }
}

/** What a raster says of a glyph: the mask its field is made from, and its opacity. */
function read(raster: RasterAtlas, mask: ArrayLike<number>, glyph: GlyphRequest) {
  const { x, y } = middle(raster, glyph)
  const { opacity, top } = raster.colorBand!
  return [mask[y * raster.width + x], opacity?.[(y - top) * raster.width + x]]
}

/** The alpha an encoder reads: the pixels cached for the CPU, or the canvas uploaded to a GPU. */
function maskOf({ canvas, width, height }: RasterAtlas): Uint8ClampedArray {
  const pixels =
    takeRasterRgba(canvas) ?? canvas.getContext('2d')!.getImageData(0, 0, width, height).data
  return pixels.filter((_, index) => index % 4 === 3)
}

describe('see-through colour glyphs', () => {
  it.each([
    ['CPU', false],
    ['GPU', true],
  ])('give the %s encoder their outline, and their opacity apart', async (_name, gpuUpload) => {
    const raster = await rasterizeGlyphAtlas(document, [SOLID, GLASS], { padding: 4, gpuUpload })
    const mask = maskOf(raster)
    expect(read(raster, mask, GLASS)).toEqual([255, 153])
    expect(read(raster, mask, SOLID)).toEqual([255, 255])
    expect(raster.glyphs.get(GLASS.key)!.color).toBe(true)

    const solid = await rasterizeGlyphAtlas(document, [SOLID], { padding: 4, gpuUpload })
    expect(solid.colorBand).toBeDefined()
    expect(solid.colorBand).not.toHaveProperty('opacity')
  })

  it('keep their alpha in the mask for shaders that know no opacity', async () => {
    const raster = await rasterizeForVanilla(document, [SOLID, GLASS], {
      padding: 4,
      gpuUpload: false,
    })
    expect(read(raster, maskOf(raster), GLASS)).toEqual([153, undefined])
  })

  it('need a full build when an edit adds them, and stay as they are beside later glyphs', async () => {
    const renderer = {
      copyTextureToTexture: vi.fn(),
      getMaxAnisotropy: () => 1,
    } as unknown as WebGPURenderer
    const build = async (requests: GlyphRequest[]) =>
      buildSdfAtlas(
        renderer,
        await rasterizeGlyphAtlas(document, requests, {
          bakeSize: 32,
          padding: 4,
          appendable: 'headroom',
        }),
        { mode: 'cpu', cpuWorker: false },
      )
    const { signal } = new AbortController()
    const add = (atlas: SdfAtlas, glyph: GlyphRequest) =>
      appendGlyphs(renderer, document, atlas, [glyph], { bakeSize: 32 }, signal)
    const solid = await build([LETTER, SOLID])
    expect(solid.colorLayer).not.toHaveProperty('opacity')
    // There is room for one more glyph, but a patch writes no opacity.
    expect(await add(solid, LATER)).not.toBeNull()
    expect(await add(solid, GLASS)).toBeNull()

    const mixed = await build([LETTER, SOLID, GLASS])
    expect(mixed.colorLayer!.opacity).toBeTypeOf('function')
    const patched = await add(mixed, LATER)
    expect(patched!.colorLayer).toBe(mixed.colorLayer)
    expect(patched!.glyphs.get(LATER.key)!.color).toBe(true)
  })
})
