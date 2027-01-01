import { LinearFilter, LinearMipmapLinearFilter, type WebGPURenderer } from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { encodeSmallCpuAtlas } from '../src/atlas/cpuSmall.js'
import { buildSdfAtlas } from '../src/atlas/buildAtlas.js'
import { appendGlyphs, encodeGustavsonSdfPatch } from '../src/atlas/appendAtlas.js'
import { rasterizeGlyphAtlas } from '../src/atlas/rasterize.js'
import type { GlyphRequest, RasterAtlas } from '../src/types.js'
import { installFakeGlyphCanvas } from './helpers/fake-glyph-canvas.js'

const { width, height } = { width: 48, height: 40 }

function coverage(): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const inside = 12.5 - Math.hypot(x - 20.3, y - 18.8)
      rgba[(y * width + x) * 4 + 3] = 255 * inside
    }
  return rgba
}

const drawn = (values: object = {}): RasterAtlas =>
  ({
    canvas: {
      width,
      height,
      getContext: () => ({ getImageData: () => ({ data: coverage() }) }),
    },
    glyphs: new Map(),
    width,
    height,
    bakeSize: 32,
    pxRange: 12,
    ...values,
  }) as unknown as RasterAtlas

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

describe('encodeSmallCpuAtlas', () => {
  it.each([2, 4, 7.5, 12])(
    'uses the same Gustavson field as a GPU patch with padding %s',
    (pxRange) => {
      const atlas = encodeSmallCpuAtlas(drawn({ pxRange }), {})!
      const { data } = atlas.texture.image as { data: Uint8Array }
      expect(data).toEqual(encodeGustavsonSdfPatch(coverage(), width, height, pxRange))
      atlas.dispose()
    },
  )

  it('describes the atlas as the full encoder does', () => {
    const atlas = encodeSmallCpuAtlas(drawn({ shapeTop: 7 }), {})!
    expect(atlas).toMatchObject({
      mode: 'cpu',
      width,
      height,
      pxRange: 12,
      bakeSize: 32,
      shapeTop: 7,
    })
    expect(atlas.texture.minFilter).toBe(LinearFilter)
    expect(atlas.texture.version).toBe(1)
    const freed = vi.fn()
    atlas.texture.addEventListener('dispose', freed)
    atlas.dispose()
    atlas.dispose()
    expect(freed).toHaveBeenCalledOnce()

    const mipped = encodeSmallCpuAtlas(drawn(), { mipmaps: true, anisotropy: 4 })!
    expect(mipped.texture.minFilter).toBe(LinearMipmapLinearFilter)
    expect(mipped.texture.anisotropy).toBe(4)
    mipped.dispose()
  })

  it('leaves to the full encoder what its own kernel does not cover or does slower', async () => {
    expect(encodeSmallCpuAtlas(drawn({ magnified: true }), {})).toBeNull()
    expect(encodeSmallCpuAtlas(drawn({ pxRange: 1 }), {})).toBeNull()
    expect(encodeSmallCpuAtlas(drawn({ pxRange: 12.5 }), {})).toBeNull()
    expect(encodeSmallCpuAtlas(drawn({ width: 0 }), {})).toBeNull()
    expect(encodeSmallCpuAtlas(drawn({ width: 1024, height: 1025 }), {})).toBeNull()
    vi.stubGlobal('WebAssembly', undefined)
    vi.resetModules()
    const fresh = await import('../src/atlas/cpuSmall.js')
    expect(fresh.encodeSmallCpuAtlas(drawn(), {})).toBeNull()
  })

  it('leaves the pixels to the full encoder where the page blocks WebAssembly', async () => {
    vi.stubGlobal('WebAssembly', {
      Module: vi.fn(() => {
        throw new Error('refused by the Content Security Policy')
      }),
    })
    vi.resetModules()
    const { rasterRgbaCache } = await import('../src/atlas/rasterize.js')
    const fresh = await import('../src/atlas/cpuSmall.js')
    const raster = drawn()
    // The colours of an emoji are only here: its canvas never got them.
    rasterRgbaCache.set(raster.canvas, coverage())
    expect(fresh.encodeSmallCpuAtlas(raster, {})).toBeNull()
    expect(rasterRgbaCache.get(raster.canvas)).toEqual(coverage())
  })
})

it.each([
  { platform: 'MacIntel', vendor: 'apple', architecture: 'metal-3', small: true },
  { platform: 'Win32', vendor: 'nvidia', architecture: 'blackwell', small: false },
  { platform: 'Win32', vendor: 'amd', architecture: 'rdna-3', small: false },
  { platform: 'Win32', vendor: 'intel', architecture: 'xe-2lpg', small: true },
])(
  'preserves the bytes of a full auto build after appending on $platform $vendor',
  async ({ platform, vendor, architecture, small }) => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform)
    const renderer = {
      initialized: true,
      backend: { isWebGPUBackend: true, device: { adapterInfo: { vendor, architecture } } },
    } as unknown as WebGPURenderer
    const letter = { boxes: [[0.05, 0, 0.55, 0.72]], advance: 0.7 } as const
    installFakeGlyphCanvas({ A: letter, B: { ...letter, advance: 0.61 } })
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
    const requests: GlyphRequest[] = ['A', 'B'].map((character) => ({
      font,
      character,
      key: character,
    }))
    const options = { bakeSize: 32, padding: 4, appendable: 'headroom' as const }
    const raster = await rasterizeGlyphAtlas(document, requests.slice(0, 1), options)
    const base = await buildSdfAtlas(renderer, raster)
    expect('encodeSmall' in base.texture).toBe(small)
    const updated = await appendGlyphs(
      renderer,
      document,
      base,
      requests,
      options,
      new AbortController().signal,
    )
    expect(updated!.texture).toBe(base.texture)
    const full = await buildSdfAtlas(
      renderer,
      await rasterizeGlyphAtlas(document, requests, options),
    )
    expect(updated!.width).toBe(full.width)
    const bytes = (base.texture.image as { data: Uint8Array }).data
    expect(bytes).toEqual((full.texture.image as { data: Uint8Array }).data)
    base.dispose()
    full.dispose()
  },
)

it.each([1, 2, 3, 4, 5, 17])('keeps edge lanes inside their own row for width %i', (w) => {
  // At width four the field nearly fills four pages before the padded row.
  const h = w === 4 ? 8190 : 15
  const rgba = new Uint8ClampedArray(4 * w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) rgba[4 * (y * w + x) + 3] = y % 2 ? 255 : 0
  }
  const field = encodeGustavsonSdfPatch(rgba, w, h, 12)!
  expect(field.length).toBe(w * h)
  expect(
    field.every((value, i) => {
      const y = Math.floor(i / w)
      return value === field[y * w] && value >= 128 === Boolean(y % 2)
    }),
  ).toBe(true)
})

it('releases the small workspace after ten idle seconds and rebuilds it on demand', async () => {
  vi.useFakeTimers()
  try {
    vi.resetModules()
    const { encodeGustavsonSdfPatch: encode } = await import('../src/atlas/cpuSmall.js')
    const allocate = vi.spyOn(WebAssembly, 'Memory')
    const pixels = coverage()
    const before = encode(pixels, width, height, 12)
    expect(before).not.toBeNull()
    vi.advanceTimersByTime(9_000)
    encode(pixels, width, height, 12)
    vi.advanceTimersByTime(9_000)
    expect(allocate).toHaveBeenCalledOnce()
    vi.advanceTimersByTime(1_000)
    expect(encode(pixels, width, height, 12)).toEqual(before)
    expect(allocate).toHaveBeenCalledTimes(2)
  } finally {
    vi.useRealTimers()
  }
})
