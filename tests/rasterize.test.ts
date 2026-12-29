import {
  DataTexture,
  RedFormat,
  Texture,
  UnsignedByteType,
  type WebGPURenderer,
} from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, expectTypeOf, it, vi, type Mock } from 'vitest'

import { appendGlyphs, encodeGustavsonSdfPatch } from '../src/atlas/appendAtlas.js'
import { buildSdfAtlas } from '../src/atlas/buildAtlas.js'
import { buildCpuSdfAtlas } from '../src/atlas/cpuAtlas.js'
import { encodeSdfFromRgba } from '../src/atlas/cpuSdf.js'
import { rememberConfirmedColorKeys, takeConfirmedColorKeys } from '../src/atlas/colorGlyphs.js'
import { peekDeferredColorBleed, takeDeferredColorBleed } from '../src/atlas/gpuCommon.js'
import {
  appendCursors,
  loadLargeText,
  prewarmColorGlyphs,
  rasterizeGlyphAtlas,
  setFontContext,
  takeRasterRgba,
  takeRasterSlices,
  type LargeText,
  type MagnifiedRaster,
  type ShapeRows,
} from '../src/atlas/rasterize.js'
import { refineContour } from '../src/atlas/shapeRaster.js'
import type { GlyphLayout, GlyphRequest, GlyphSlot, RasterAtlas, SdfAtlas } from '../src/types.js'

const request: GlyphRequest = {
  key: 'face\u0000A',
  character: 'A',
  font: {
    key: 'face',
    canvasFont: '600 32px sans-serif',
    family: 'sans-serif',
    weight: '600',
    style: 'normal',
    stretch: '100%',
    variant: 'normal',
    kerning: 'auto',
    featureSettings: 'normal',
    variationSettings: 'normal',
    opticalSizing: 'auto',
    size: 16,
  },
}

/** A small seeded generator, so the randomized layouts replay exactly. */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function glyph(character: string): GlyphRequest {
  return { ...request, key: `face\u0000${character}`, character }
}

/** A CPU atlas over a raster's glyph map, which `buildSdfAtlas` shares the same way. */
function cpuAtlas(raster: RasterAtlas): Omit<SdfAtlas, 'dispose'> & { dispose: Mock<() => void> } {
  const { width, height } = raster
  return {
    texture: new DataTexture(
      new Uint8Array(width * height),
      width,
      height,
      RedFormat,
      UnsignedByteType,
    ),
    width,
    height,
    pxRange: raster.pxRange,
    bakeSize: raster.bakeSize,
    glyphs: raster.glyphs,
    mode: 'cpu',
    dispose: vi.fn<() => void>(),
  }
}

/** A renderer that only copies between textures, and that copy's mock. */
function copyingRenderer(): [WebGPURenderer, Mock<WebGPURenderer['copyTextureToTexture']>] {
  const copy = vi.fn<WebGPURenderer['copyTextureToTexture']>()
  return [{ copyTextureToTexture: copy } as unknown as WebGPURenderer, copy]
}

type Sizes = ReadonlyMap<string, readonly [number, number]>

/** Slot rectangles in texels, from the UVs of whole text glyphs: u0 = (x + 1.5) / width. */
function slotRects(atlas: Pick<RasterAtlas, 'glyphs' | 'width' | 'height'>, sizes: Sizes) {
  return Array.from(atlas.glyphs.values(), (slot) => {
    const [w, h] = sizes.get(slot.character)!
    return {
      key: slot.key,
      x: Math.round(slot.u0 * atlas.width - 1.5),
      y: Math.round(slot.v0 * atlas.height - 1.5),
      w,
      h,
    }
  })
}

function layoutProblems(atlas: Pick<RasterAtlas, 'glyphs' | 'width' | 'height'>, sizes: Sizes) {
  const rects = slotRects(atlas, sizes)
  const problems: string[] = []
  for (const a of rects) {
    if (a.x < 0 || a.y < 0 || a.x + a.w > atlas.width || a.y + a.h > atlas.height)
      problems.push(`${a.key} out of ${atlas.width}x${atlas.height}`)
  }
  for (let i = 0; i < rects.length; i++) {
    for (let j = i + 1; j < rects.length; j++) {
      const a = rects[i]!
      const b = rects[j]!
      if (a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h)
        problems.push(`${a.key} overlaps ${b.key}`)
    }
  }
  return problems
}

/** A shelf layout never starts one slot inside another's rows; a skyline does. */
function isSkylineLayout(atlas: Pick<RasterAtlas, 'glyphs' | 'width' | 'height'>, sizes: Sizes) {
  const rects = slotRects(atlas, sizes)
  return rects.some((a) => rects.some((b) => a.y < b.y && b.y < a.y + a.h))
}

describe('rasterizeGlyphAtlas', () => {
  let context: CanvasRenderingContext2D
  let fillText: ReturnType<typeof vi.fn>
  let measureText: ReturnType<typeof vi.fn>

  function mockSlotSizes(entries: readonly (readonly [string, readonly [number, number]])[]): {
    requests: GlyphRequest[]
    sizes: ReadonlyMap<string, readonly [number, number]>
  } {
    const sizes = new Map<string, readonly [number, number]>(entries)
    measureText.mockImplementation((character: string) => {
      const [slotWidth, slotHeight] = sizes.get(character)!
      const inkWidth = slotWidth - 6
      return {
        width: inkWidth,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: inkWidth,
        actualBoundingBoxAscent: slotHeight - 7,
        actualBoundingBoxDescent: 1,
        fontBoundingBoxAscent: slotHeight - 7,
        fontBoundingBoxDescent: 1,
      }
    })
    return {
      sizes,
      requests: Array.from(sizes, ([character]) => ({
        ...request,
        key: `face\u0000${character}`,
        character,
      })),
    }
  }

  beforeEach(() => {
    fillText = vi.fn()
    measureText = vi.fn(() => ({
      width: 10,
      actualBoundingBoxLeft: 1,
      actualBoundingBoxRight: 10,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 9,
      fontBoundingBoxDescent: 3,
    }))
    context = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '',
      clearRect: vi.fn(),
      drawImage: vi.fn(),
      fillText,
      measureText,
    } as unknown as CanvasRenderingContext2D
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  /** Every read returns blank pixels: patches bake to empty fields. */
  function readsBlank(): void {
    Object.assign(context, {
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4),
      })),
    })
  }

  /** With padding 2 a slot is exactly [width, height] texels, as `mockSlotSizes` lays out. */
  function useSlotSizes(sizes: Sizes): void {
    measureText.mockImplementation((character: string) => {
      const [slotWidth, slotHeight] = sizes.get(character)!
      const inkWidth = slotWidth - 6
      return {
        width: inkWidth,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: inkWidth,
        actualBoundingBoxAscent: slotHeight - 7,
        actualBoundingBoxDescent: 1,
        fontBoundingBoxAscent: slotHeight - 7,
        fontBoundingBoxDescent: 1,
      }
    })
  }

  it('bakes a turned glyph about its pen, its slot measuring the turned ink', async () => {
    const rotate = vi.fn()
    Object.assign(context, { save: vi.fn(), restore: vi.fn(), translate: vi.fn(), rotate })
    const turned = { ...request, key: 'face\u0000\u000290\u0001A', rotation: 90 } as const
    const atlas = await rasterizeGlyphAtlas(document, [turned], { gpuUpload: false })

    // Ink 1 left, 10 right, 8 up and 2 down turns to 2 left, 8 right, 1 up and 10 down.
    expect(atlas.glyphs.get(turned.key)).toMatchObject({
      planeX0: -13.5,
      planeX1: 19.5,
      planeY0: -21.5,
      planeY1: 12.5,
    })
    const trimmed = await rasterizeGlyphAtlas(document, [turned], {
      gpuUpload: false,
      trimSideBearings: true,
    })
    expect(trimmed.glyphs.get(turned.key)).toMatchObject({
      planeX0: -13.5,
      planeX1: 19.5,
      planeY0: -21.5,
      planeY1: 12.5,
    })
    expect(rotate).toHaveBeenCalledWith(Math.PI / 2)
    expect(fillText).toHaveBeenCalledWith('A', 0, 0)
  })

  it('packs candidates in a lower band, verifies colours, and preserves untested mono slots', async () => {
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    const read = vi.fn((_x: number, _y: number, width: number, height: number) => {
      const data = new Uint8ClampedArray(width * height * 4)
      for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
        data.set([40, 120, 220, 255], (row * width + 2) * 4)
      }
      return { data }
    })
    Object.assign(context, { getImageData: read })
    const atlas = await rasterizeGlyphAtlas(document, [request, emoji], { padding: 4 })
    // Two reads classify the candidate on a pack of its own, two encode the band.
    expect(read).toHaveBeenCalledTimes(4)
    expect(atlas.colorBand).toBeDefined()
    const top = atlas.colorBand!.top
    expect(top).toBeGreaterThan(0)
    expect(top % 4).toBe(0)
    expect(atlas.glyphs.get('emoji')!.v0 * atlas.height).toBeGreaterThan(top)
    expect(atlas.glyphs.get(request.key)!.v1 * atlas.height).toBeLessThan(top)
    expect(atlas.glyphs.get('emoji')!.color).toBe(true)
    expect(atlas.glyphs.get(request.key)!.color).toBeUndefined()
    expect(fillText.mock.calls.filter(([text]) => text === emoji.character)).toHaveLength(4)
    const none = await rasterizeGlyphAtlas(document, [request, emoji], { colorGlyphs: 'none' })
    expect(none.colorBand).toBeUndefined()
    expect(none.glyphs.get('emoji')!.color).toBeUndefined()
    expect(read).toHaveBeenCalledTimes(4)
  })

  it('bakes a candidate the font draws in the fill colour as text, in the text rows', async () => {
    vi.stubGlobal(
      'Path2D',
      class {
        constructor(readonly d?: string) {}
      },
    )
    const draws: { text: string; fill: string; rendering: string }[] = []
    fillText.mockImplementation((text: string) =>
      draws.push({ text, fill: context.fillStyle as string, rendering: context.textRendering }),
    )
    // Every read shows ink that follows the fill: a copyright sign, not an emoji.
    const read = vi.fn((_x: number, _y: number, width: number, height: number) => {
      const data = new Uint8ClampedArray(width * height * 4)
      const ink = context.fillStyle === '#000' ? 0 : 255
      data.set([ink, ink, ink, 255], (2 * width + 2) * 4)
      return { data }
    })
    Object.assign(context, {
      textRendering: 'auto',
      canvas: document.createElement('canvas'),
      getImageData: read,
      save: vi.fn(),
      restore: vi.fn(),
      setTransform: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      transform: vi.fn(),
      fill: vi.fn(),
    })
    const sign = { ...request, key: 'sign', character: '\u00a9' }
    const shape: GlyphRequest = {
      ...request,
      key: 'shape',
      character: '',
      shape: {
        paths: [{ d: 'M0 0h10v10z', transform: [1, 0, 0, 1, 0, 0] }],
        box: [1000, 500],
        bounds: [100, 50, 600, 400],
      },
    }
    const atlas: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(
      document,
      [request, sign, shape],
      { padding: 4 },
    )
    // Tested in black and in white, then drawn once more as the text it is.
    expect(draws.filter((draw) => draw.text === sign.character)).toEqual([
      { text: sign.character, fill: '#000', rendering: 'auto' },
      { text: sign.character, fill: '#fff', rendering: 'auto' },
      { text: sign.character, fill: '#606060', rendering: 'geometricPrecision' },
    ])
    expect(read).toHaveBeenCalledTimes(2)
    // Tested without colour ink, as the slot's public flag says.
    expect(atlas.glyphs.get('sign')!.color).toBe(false)
    expect(atlas.glyphs.get(request.key)!.color).toBeUndefined()
    expect(atlas.colorBand).toBeUndefined()
    // With the text, above the rows of the shapes that keep their exact coverage.
    expect(atlas.glyphs.get('sign')!.v1 * atlas.height).toBeLessThan(atlas.shapeTop!)
    expect(atlas.glyphs.get('shape')!.v0 * atlas.height).toBeGreaterThan(atlas.shapeTop!)

    // Beside a real emoji, which keeps the band to itself. Slots are 21 texels wide here and
    // the emoji sorts first: its ink ignores the fill, the sign's follows it.
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    read.mockImplementation((_x, _y, width, height) => {
      const data = new Uint8ClampedArray(width * height * 4)
      const ink = context.fillStyle === '#000' ? 0 : 255
      for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
        data.set([40, 120, 220, 255], (row * width + 2) * 4)
        data.set([ink, ink, ink, 255], (row * width + 23) * 4)
      }
      return { data }
    })
    const mixed = await rasterizeGlyphAtlas(document, [request, sign, emoji], { padding: 4 })
    const top = mixed.colorBand!.top
    expect(mixed.glyphs.get('emoji')!.color).toBe(true)
    expect(mixed.glyphs.get('emoji')!.v0 * mixed.height).toBeGreaterThan(top)
    expect(mixed.glyphs.get('sign')!.color).toBe(false)
    expect(mixed.glyphs.get('sign')!.v1 * mixed.height).toBeLessThan(top)
  })

  it.each(['context', 'readback'])(
    'releases the GPU upload and colour probe canvases on %s failure',
    async (failure) => {
      const canvases: HTMLCanvasElement[] = []
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
        this: HTMLCanvasElement,
      ) {
        canvases.push(this)
        return failure === 'context' && canvases.length === 2 ? null : context
      } as never)
      Object.assign(context, {
        getImageData() {
          throw new Error('readback failed')
        },
      })
      await expect(
        rasterizeGlyphAtlas(document, [glyph('😀')], { gpuUpload: true }),
      ).rejects.toThrow(failure === 'context' ? 'Canvas 2D is unavailable' : 'readback failed')
      expect(canvases).toHaveLength(2)
      for (const canvas of canvases) {
        expect(canvas.isConnected).toBe(false)
        expect([canvas.width, canvas.height]).toEqual([0, 0])
      }
    },
  )

  it('bakes on a canvas that is in the document with font smoothing off, and takes it out', async () => {
    const attached: boolean[] = []
    const canvases = new Set<HTMLCanvasElement>()
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      canvases.add(this)
      return context
    } as never)
    fillText.mockImplementation(() => {
      for (const canvas of canvases) attached.push(canvas.isConnected)
    })
    // A page whose root would hand its own text settings down to a canvas in it.
    document.documentElement.dir = 'rtl'
    document.documentElement.lang = 'ja'
    try {
      const atlas = await rasterizeGlyphAtlas(document, [request])
      expect(attached).toEqual([true])
      const [canvas] = canvases
      expect(atlas.canvas).toBe(canvas)
      expect(canvas!.isConnected).toBe(false)
      const { style } = canvas!
      expect(style.getPropertyValue('display')).toBe('none')
      expect(style.getPropertyPriority('display')).toBe('important')
      expect(style.getPropertyValue('direction')).toBe('ltr')
      expect(style.getPropertyPriority('direction')).toBe('important')
      // jsdom drops the properties it does not know; a browser keeps the smoothing ones.
      expect(canvas!.dir).toBe('ltr')
      expect(canvas!.getAttribute('lang')).toBe('')

      // Out of the document again after a failure, an abort and a retried bake size.
      canvases.clear()
      fillText.mockImplementation(() => {
        throw new Error('draw failed')
      })
      await expect(rasterizeGlyphAtlas(document, [request])).rejects.toThrow('draw failed')
      const controller = new AbortController()
      fillText.mockImplementation(() => controller.abort(new Error('cancel bake')))
      await expect(
        rasterizeGlyphAtlas(document, [request, { ...request, key: 'B', character: 'B' }], {
          signal: controller.signal,
        }),
      ).rejects.toThrow('cancel bake')
      fillText.mockReset()
      measureText.mockImplementation(() => ({
        width: context.font.startsWith('600 32px') ? 200 : 10,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: context.font.startsWith('600 32px') ? 200 : 10,
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 9,
        fontBoundingBoxDescent: 3,
      }))
      await rasterizeGlyphAtlas(document, [request], {
        maxAtlasSize: 64,
        adaptiveBakeSize: true,
      })
      expect(canvases.size).toBe(4)
      for (const each of canvases) expect(each.isConnected).toBe(false)
      expect(document.querySelector('canvas')).toBeNull()
    } finally {
      document.documentElement.removeAttribute('dir')
      document.documentElement.removeAttribute('lang')
    }
  })

  it('keeps A and B tintable inside a coloured browser-shaped A😀B slot', async () => {
    const mixed: GlyphRequest = {
      ...request,
      character: 'A😀B',
      shaping: { direction: 'ltr', language: 'en', letterSpacing: 0, wordSpacing: 0 },
    }
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      getImageData: vi.fn((_x, _y, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        const foreground = context.fillStyle === '#000' ? 0 : 255
        data.set([foreground, foreground, foreground, 255], (2 * width + 2) * 4)
        data.set([230, 160, 20, 255], (2 * width + 3) * 4)
        data.set([foreground, foreground, foreground, 255], (2 * width + 4) * 4)
        return { data }
      }),
    })
    const result = await rasterizeGlyphAtlas(document, [mixed], { padding: 4 })
    const data = result.colorBand!.data
    expect([...data.slice((2 * result.width + 2) * 4, (2 * result.width + 5) * 4)]).toEqual([
      0, 0, 0, 0, 230, 160, 20, 255, 0, 0, 0, 0,
    ])
    expect(result.glyphs.get(mixed.key)!.color).toBe(true)
  })

  it('starts an all-candidate band at zero and omits verified monochrome colour storage', async () => {
    const read = vi.fn((_x, _y, width: number, height: number) => ({
      data: new Uint8ClampedArray(width * height * 4),
    }))
    Object.assign(context, { getImageData: read })
    const atlas = await rasterizeGlyphAtlas(document, [request], { colorGlyphs: 'all' })
    expect(read).toHaveBeenCalledWith(0, 0, atlas.width, atlas.height)
    expect(atlas.glyphs.get(request.key)!.color).toBe(false)
    expect(atlas.colorBand).toBeUndefined()
  })

  it('keeps tall emoji ink inside its slot even in monochrome mode', async () => {
    measureText.mockReturnValue({
      width: 10,
      actualBoundingBoxLeft: 1,
      actualBoundingBoxRight: 10,
      actualBoundingBoxAscent: 18,
      actualBoundingBoxDescent: 8,
      fontBoundingBoxAscent: 9,
      fontBoundingBoxDescent: 3,
    })
    const emoji = { ...request, key: 'emoji', character: '👍🏽' }
    const atlas = await rasterizeGlyphAtlas(document, [emoji], { colorGlyphs: 'none', padding: 4 })
    expect(atlas.glyphs.get('emoji')!.planeY0).toBe(-11.5)
    expect(atlas.glyphs.get('emoji')!.planeY1).toBe(21.5)
    expect(measureText).toHaveBeenCalledWith('👍🏽')
    expect(fillText).toHaveBeenCalledWith('👍🏽', expect.any(Number), expect.any(Number))
  })

  it('can yield between native emoji reads without changing the atlas', async () => {
    const read = vi.fn((_x: number, _y: number, width: number, height: number) => {
      const data = new Uint8ClampedArray(width * height * 4)
      data.set([40, 120, 220, 255], (width * 2 + 2) * 4)
      return { data }
    })
    Object.assign(context, { getImageData: read })
    const requests = [glyph('🔥')]
    const immediate = await rasterizeGlyphAtlas(document, requests)
    const reads = read.mock.calls.length
    read.mockClear()
    const yieldColorProbe = vi.fn(async () => {
      expect(read).toHaveBeenCalledOnce()
      await Promise.resolve()
    })
    const sliced = await rasterizeGlyphAtlas(document, requests, { yieldColorProbe })
    expect(yieldColorProbe).toHaveBeenCalledOnce()
    expect(read).toHaveBeenCalledTimes(reads)
    expect(sliced.glyphs).toEqual(immediate.glyphs)
    expect(sliced.colorBand).toBeDefined()
    expect(sliced.colorBand).toEqual(immediate.colorBand)
  })

  it.each([false, true])(
    'releases canvases if an emoji probe is interrupted (GPU %s)',
    async (gpuUpload) => {
      const controller = new AbortController()
      const canvases: HTMLCanvasElement[] = []
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
        this: HTMLCanvasElement,
      ) {
        canvases.push(this)
        return context
      } as never)
      Object.assign(context, {
        getImageData: vi.fn((_x, _y, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        })),
      })
      await expect(
        rasterizeGlyphAtlas(document, [glyph('🔥')], {
          gpuUpload,
          signal: controller.signal,
          yieldColorProbe: async () => {
            await Promise.resolve()
            controller.abort(new Error('stale emoji'))
          },
        }),
      ).rejects.toThrow('stale emoji')
      expect(fillText).toHaveBeenCalledOnce()
      expect(canvases.length).toBeGreaterThan(0)
      for (const canvas of canvases) expect([canvas.width, canvas.height]).toEqual([0, 0])
    },
  )

  it('aborts between colour classification draw passes', async () => {
    const controller = new AbortController()
    Object.assign(context, {
      getImageData: vi.fn((_x, _y, width: number, height: number) => {
        controller.abort(new Error('cancel colour'))
        return { data: new Uint8ClampedArray(width * height * 4) }
      }),
    })
    await expect(
      rasterizeGlyphAtlas(document, [request], { colorGlyphs: 'all', signal: controller.signal }),
    ).rejects.toThrow('cancel colour')
    expect(fillText).toHaveBeenCalledOnce()
  })

  it('measures, packs, and draws unique glyphs into a compact aligned mask', async () => {
    const atlas = await rasterizeGlyphAtlas(document, [request], {
      bakeSize: 32,
      padding: 4,
      maxAtlasSize: 64,
    })

    expect(atlas.width % 4).toBe(0)
    expect(atlas.height % 4).toBe(0)
    expect(atlas.width).toBeLessThanOrEqual(64)
    expect(atlas.pxRange).toBe(4)
    expect(atlas.glyphs.get(request.key)?.character).toBe('A')

    // The sampled window must cover exactly the plane box, in texels: if the UVs
    // span the padded shelf slot instead, every glyph renders a few percent small.
    const slot = atlas.glyphs.get(request.key)
    if (!slot) throw new Error('Expected the glyph slot')
    expect((slot.u1 - slot.u0) * atlas.width).toBeCloseTo(slot.planeX1 - slot.planeX0, 6)
    expect((slot.v1 - slot.v0) * atlas.height).toBeCloseTo(slot.planeY1 - slot.planeY0, 6)
    expect(context.fontStretch).toBe('normal')
    expect(context.fontVariantCaps).toBe('normal')
    expect(fillText).toHaveBeenCalledOnce()

    await rasterizeGlyphAtlas(
      document,
      [
        {
          ...request,
          key: 'caps\u0000A',
          font: { ...request.font, key: 'caps', variant: 'tabular-nums all-small-caps' },
        },
      ],
      { bakeSize: 32, padding: 4, maxAtlasSize: 64 },
    )
    expect(context.fontVariantCaps).toBe('all-small-caps')
  })

  it('bakes text as its exact outline in mid grey, and colour glyphs and shapes as before', async () => {
    vi.stubGlobal(
      'Path2D',
      class {
        constructor(readonly d?: string) {}
      },
    )
    const fills: string[] = []
    Object.assign(context, {
      textRendering: 'auto',
      canvas: document.createElement('canvas'),
      // Ink that ignores the fill: the candidate is a colour glyph.
      getImageData: vi.fn((_x, _y, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
          data.set([40, 120, 220, 255], (row * width + 2) * 4)
        }
        return { data }
      }),
      save: vi.fn(),
      restore: vi.fn(),
      setTransform: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      transform: vi.fn(),
      fill: vi.fn(() => fills.push(context.fillStyle as string)),
    })
    const measured: string[] = []
    measureText.mockImplementation(() => {
      measured.push(context.textRendering)
      return {
        width: 10,
        actualBoundingBoxLeft: 1,
        actualBoundingBoxRight: 10,
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 9,
        fontBoundingBoxDescent: 3,
      }
    })
    const draws: { text: string; fill: string; rendering: string }[] = []
    fillText.mockImplementation((text: string) =>
      draws.push({ text, fill: context.fillStyle as string, rendering: context.textRendering }),
    )
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    const shape: GlyphRequest = {
      ...request,
      key: 'shape',
      character: '',
      shape: {
        paths: [{ d: 'M0 0h10v10z', transform: [1, 0, 0, 1, 0, 0] }],
        box: [1000, 500],
        bounds: [100, 50, 600, 400],
      },
    }
    await rasterizeGlyphAtlas(document, [request, emoji, shape], { padding: 4 })

    // Metrics are read before any draw changes the rendering mode: slots and advances are
    // those of the default mode.
    expect(measured).toEqual(['auto', 'auto'])
    // The outline itself, in the neutral middle of a rasterizer's contrast table.
    expect(draws.filter((draw) => draw.text === 'A')).toEqual([
      { text: 'A', fill: '#606060', rendering: 'geometricPrecision' },
    ])
    // The classification compares a black and a white draw of the default rendering: once on
    // a pack of the candidates alone, once in the band.
    expect(draws.filter((draw) => draw.text === emoji.character)).toEqual([
      { text: emoji.character, fill: '#000', rendering: 'auto' },
      { text: emoji.character, fill: '#fff', rendering: 'auto' },
      { text: emoji.character, fill: '#000', rendering: 'auto' },
      { text: emoji.character, fill: '#fff', rendering: 'auto' },
    ])
    expect(fills).toEqual(['#fff'])
  })

  it('packs monochrome shapes in rows of their own, below the text and above the colour band', async () => {
    vi.stubGlobal(
      'Path2D',
      class {
        constructor(readonly d?: string) {}
      },
    )
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      getImageData: vi.fn((_x, _y, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
          data.set([40, 120, 220, 255], (row * width + 2) * 4)
        }
        return { data }
      }),
      save: vi.fn(),
      restore: vi.fn(),
      setTransform: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      transform: vi.fn(),
      fill: vi.fn(),
    })
    const shape = (key: string, height: number): GlyphRequest => ({
      ...request,
      key,
      character: '',
      shape: {
        paths: [{ d: 'M0 0h10v10z', transform: [1, 0, 0, 1, 0, 0] }],
        box: [1000, 1000],
        bounds: [0, 0, 300, height],
      },
    })
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    const letters = ['B', 'C', 'D', 'E', 'F'].map((character) => ({
      ...request,
      key: `face\u0000${character}`,
      character,
    }))
    // The shapes are the tallest and the shortest slots: sorted by size alone they would
    // surround the text.
    const requests = [shape('tall', 900), request, ...letters, emoji, shape('short', 40)]
    // The declared result is the public raster; the shape rows ride on it as an internal extra.
    expectTypeOf(rasterizeGlyphAtlas).returns.toEqualTypeOf<Promise<RasterAtlas>>()
    const atlas: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(document, requests, {
      padding: 4,
    })
    const rows = (key: string): [number, number] => {
      const slot = atlas.glyphs.get(key)!
      return [slot.v0 * atlas.height, slot.v1 * atlas.height]
    }
    const top = atlas.shapeTop!
    expect(top).toBeGreaterThan(0)
    expect(top % 4).toBe(0)
    for (const text of [request, ...letters]) expect(rows(text.key)[1]).toBeLessThan(top)
    for (const key of ['tall', 'short']) {
      expect(rows(key)[0]).toBeGreaterThan(top)
      expect(rows(key)[1]).toBeLessThan(atlas.colorBand!.top)
    }
    expect(rows('emoji')[0]).toBeGreaterThan(atlas.colorBand!.top)

    // Shapes alone start at the first row; without shapes there is nothing to name.
    const only: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(
      document,
      [shape('only', 500)],
      {
        padding: 4,
      },
    )
    expect(only.shapeTop).toBe(0)
    const plain = await rasterizeGlyphAtlas(document, [request, ...letters, emoji], { padding: 4 })
    expect('shapeTop' in plain).toBe(false)
  })

  it('draws every slot from a whole-pixel origin, where a canvas puts its text anyway', async () => {
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
    })
    const WIDTH = 40.3
    measureText.mockImplementation(() => ({
      width: WIDTH,
      // Ink starts left of the origin by a fraction of a pixel.
      actualBoundingBoxLeft: 0.4,
      actualBoundingBoxRight: 40.1,
      // Stacked marks rise above the font box by a fraction of a pixel.
      actualBoundingBoxAscent: 12.3625,
      actualBoundingBoxDescent: 3.2,
      fontBoundingBoxAscent: 9,
      fontBoundingBoxDescent: 3,
    }))
    const shaping = { direction: 'ltr', language: 'th', letterSpacing: 0, wordSpacing: 0 } as const
    const run: GlyphRequest = { ...request, key: 'run', character: 'กี่ปี้', shaping }
    // Three tiles of one run: each draws the whole run, moved left by its start.
    const tiles = [
      [0, 0.3],
      [0.3, 0.7],
      [0.7, 1],
    ].map(([from, to], index): GlyphRequest => ({
      ...request,
      key: `tile${String(index)}`,
      character: 'กี่ปี้ กี่ปี้',
      shaping: { ...shaping, slice: [from!, to!] },
    }))
    const requests = [run, request, ...tiles]
    for (const padding of [4, 4.3]) {
      fillText.mockClear()
      const atlas = await rasterizeGlyphAtlas(document, requests, { padding })
      const calls = fillText.mock.calls as [string, number, number][]
      expect(calls).toHaveLength(requests.length)
      // Draws follow the slot order, which sorts by size and then by key.
      const order = [...atlas.glyphs.keys()]
      for (const [index, [text, x, baseline]] of calls.entries()) {
        const where = `${text} at padding ${String(padding)}`
        const slot = atlas.glyphs.get(order[index]!)!
        const start = slot.key.startsWith('tile')
          ? WIDTH * tiles[Number(slot.key.slice(4))]!.shaping!.slice![0]
          : 0
        // The canvas is asked for a whole pixel both ways, so it has nothing to round.
        expect(Math.abs(x - Math.round(x)), where).toBeLessThan(1e-9)
        expect(Number.isInteger(baseline), where).toBe(true)
        // The slot says where the origin of its own glyph space then lies: a tile's start.
        expect(slot.u0 * atlas.width - slot.planeX0).toBeCloseTo(x + start, 9)
        expect(slot.v0 * atlas.height + slot.planeY1).toBeCloseTo(baseline, 9)
      }
      // The box still holds all the ink and the padding around it, within a pixel.
      const whole = atlas.glyphs.get('run')!
      expect(whole.planeY1 + 0.5).toBeGreaterThanOrEqual(12.3625 + padding)
      expect(whole.planeY1 + 0.5).toBeLessThan(12.3625 + padding + 1)
      expect(-(whole.planeX0 - 0.5)).toBeGreaterThanOrEqual(0.4 + padding)
      expect(-(whole.planeX0 - 0.5)).toBeLessThan(0.4 + padding + 1)
      // Tiles still join at their exact boundaries: an inner edge is the tile's own start or end.
      const [first, middle, last] = ['tile0', 'tile1', 'tile2'].map((id) => atlas.glyphs.get(id)!)
      expect(first!.planeX1).toBeCloseTo(first!.advance, 9)
      expect(middle!.planeX0).toBeCloseTo(0, 9)
      expect(middle!.planeX1).toBeCloseTo(middle!.advance, 9)
      expect(last!.planeX0).toBeCloseTo(0, 9)
    }
  })

  it('bounds the non-empty field of each text slot by its ink, the range and filtering', async () => {
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
    })
    // A small mark high in a tall font box: a quote sign's ink, far from the baseline.
    measureText.mockImplementation(() => ({
      width: 30,
      actualBoundingBoxLeft: -8.25,
      actualBoundingBoxRight: 14.5,
      actualBoundingBoxAscent: 70,
      actualBoundingBoxDescent: -50.5,
      fontBoundingBoxAscent: 76,
      fontBoundingBoxDescent: 20,
    }))
    const padding = 12
    const tile: GlyphRequest = {
      ...request,
      key: 'tile',
      character: 'quoted',
      shaping: {
        direction: 'ltr',
        language: 'en',
        letterSpacing: 0,
        wordSpacing: 0,
        slice: [0, 0.5],
      },
    }
    const emoji: GlyphRequest = { ...request, key: 'emoji', character: '😀' }
    const requests = [request, tile, emoji]
    const options = { bakeSize: 96, padding, colorGlyphs: 'none' } as const
    const untrimmed = await rasterizeGlyphAtlas(document, requests, options)
    const fullSlot = untrimmed.glyphs.get(request.key)!
    expect(fullSlot.planeX0).toBe(-padding + 0.5)
    expect(fullSlot.planeX1).toBe(30 + padding - 0.5)
    const atlas = await rasterizeGlyphAtlas(document, requests, {
      ...options,
      trimSideBearings: true,
    })
    const slot = atlas.glyphs.get(request.key)!
    const support = slot.support!
    expect(support).toBeDefined()
    // Plane units from atlas UV, through the slot's own mapping.
    const x = (u: number) => slot.planeX0 + (u - slot.u0) * atlas.width
    const y = (v: number) => slot.planeY1 - (v - slot.v0) * atlas.height
    // The ink box (8.25 .. 14.5 across, 50.5 .. 70 up) and pxRange / 2 + 0.5 texels around it,
    // clamped directly to the sampled window: the field is empty beyond the range's half,
    // plus half a texel for bilinear filtering; and the macOS rise, 0.006 em.
    const reach = padding / 2 + 0.75 + 0.006 * 96
    expect(x(support.u0)).toBeCloseTo(8.25 - reach, 9)
    expect(x(support.u1)).toBeCloseTo(14.5 + reach, 9)
    expect(y(support.v1)).toBeCloseTo(50.5 - reach, 9)
    expect(y(support.v0)).toBeCloseTo(70 + reach, 9)
    // Inside the sampled window, and the slot itself is vertically trimmed to the tight ink bounds
    // (rather than the 96px font box), while keeping slot.descent for baseline placement.
    expect(support.u0).toBeGreaterThanOrEqual(slot.u0)
    expect(support.u1).toBeLessThanOrEqual(slot.u1)
    expect(support.v0).toBeGreaterThanOrEqual(slot.v0)
    expect(support.v1).toBeLessThanOrEqual(slot.v1)
    expect(slot.planeY1 - slot.planeY0).toBeLessThan(76 + 20)
    expect(slot.descent).toBe(20)
    expect(slot.advance).toBe(30)
    expect(slot.planeX0).toBe(Math.floor(8.25 - padding) + 0.5)
    expect(slot.planeX1).toBe(14.5 + padding - 0.5)
    // Tiles of a shaped line and colour candidates (even drawn as text) keep whole slots.
    expect(atlas.glyphs.get('tile')!.support).toBeUndefined()
    expect(atlas.glyphs.get('emoji')!.support).toBeUndefined()
    expect(atlas.glyphs.get('emoji')!.planeX0).toBe(-padding + 0.5)
    expect(atlas.glyphs.get('emoji')!.planeX1).toBe(30 + padding - 0.5)

    // A jsdom/mock without finite actualBoundingBox* falls back safely to the font box bounds.
    measureText.mockImplementation(() => ({
      width: 30,
      fontBoundingBoxAscent: 76,
      fontBoundingBoxDescent: 20,
    }))
    const fallback = await rasterizeGlyphAtlas(document, [request], {
      ...options,
      trimSideBearings: true,
    })
    const fbSlot = fallback.glyphs.get(request.key)!
    expect(fbSlot.planeX0).toBe(-padding + 0.5)
    expect(fbSlot.planeX1).toBe(30 + padding - 0.5)
    expect(fbSlot.planeY0).toBe(-20 - padding + 0.5)
    expect(fbSlot.planeY1).toBe(76 + padding - 0.5)

    // Where the range's half and filtering reach past a narrow padding, the slot bounds it.
    measureText.mockImplementation(() => ({
      width: 30,
      actualBoundingBoxLeft: 2,
      actualBoundingBoxRight: 31,
      actualBoundingBoxAscent: 76,
      actualBoundingBoxDescent: 20,
      fontBoundingBoxAscent: 76,
      fontBoundingBoxDescent: 20,
    }))
    const full = await rasterizeGlyphAtlas(document, [request], { bakeSize: 96, padding: 2 })
    const whole = full.glyphs.get(request.key)!
    expect(whole.support).toEqual({ u0: whole.u0, v0: whole.v0, u1: whole.u1, v1: whole.v1 })
  })

  it('bakes without a rendering mode where the canvas has none', async () => {
    const fills: string[] = []
    fillText.mockImplementation(() => fills.push(context.fillStyle as string))
    await rasterizeGlyphAtlas(document, [request], { padding: 4 })
    expect(fills).toEqual(['#606060'])
    expect('textRendering' in context).toBe(false)
  })

  it.each([false, true])(
    'measures and paints CJK font locales with context.lang = %s',
    async (native) => {
      Object.assign(context, { canvas: document.createElement('canvas') })
      if (native) Object.assign(context, { lang: 'inherit' })
      const local = (language: string): GlyphRequest => ({
        key: language,
        character: '骨',
        font: { ...request.font, key: language, language },
      })
      // WebKit takes the language of the canvas's element, and only for a font it has to look up.
      let font = context.font
      let drawn = ''
      Object.defineProperty(context, 'font', {
        configurable: true,
        get: () => font,
        set(value: string) {
          if (value !== font) drawn = context.canvas.lang
          font = value
        },
      })
      const read = () => ('lang' in context ? String(context.lang) : drawn)
      const measured: string[] = []
      const painted: string[] = []
      const metrics = context.measureText('骨')
      measureText.mockImplementation(() => {
        measured.push(read())
        return metrics
      })
      fillText.mockImplementation(() => painted.push(read()))
      await rasterizeGlyphAtlas(document, [local('ja'), local('zh-Hant'), request], {
        bakeSize: 32,
      })
      // No language is none, not the page's, which an offscreen canvas would inherit.
      expect(measured).toEqual(['ja', 'zh-Hant', native ? 'und' : ''])
      expect(painted.toSorted()).toEqual(measured.toSorted())
    },
  )

  it('applies run direction, language, and bake-scaled spacing without leaking state', async () => {
    Object.assign(context, {
      direction: 'inherit',
      letterSpacing: '0px',
      wordSpacing: '0px',
      lang: 'inherit',
      canvas: document.createElement('canvas'),
    })
    const draws: {
      text: string
      direction: string
      language: string
      letter: string
      word: string
    }[] = []
    fillText.mockImplementation((text: string) =>
      draws.push({
        text,
        direction: context.direction,
        language: context.canvas.lang,
        letter: context.letterSpacing,
        word: context.wordSpacing,
      }),
    )
    const shaped: GlyphRequest = {
      ...request,
      key: 'a-run',
      character: 'سلام',
      shaping: { direction: 'rtl', language: 'ar', letterSpacing: 0.125, wordSpacing: 0.25 },
    }
    const writeLanguage = vi.spyOn(context.canvas, 'lang', 'set')
    await rasterizeGlyphAtlas(
      document,
      [shaped, { ...shaped, key: 'b-run', character: 'دار' }, { ...request, key: 'z-plain' }],
      { bakeSize: 32 },
    )
    expect(writeLanguage.mock.calls).toEqual([['ar'], ['und'], ['ar'], ['und']])
    expect(draws).toEqual([
      { text: 'سلام', direction: 'rtl', language: 'ar', letter: '4px', word: '8px' },
      { text: 'دار', direction: 'rtl', language: 'ar', letter: '4px', word: '8px' },
      { text: 'A', direction: 'inherit', language: 'und', letter: '0px', word: '0px' },
    ])
  })

  it('crops internal tile quads while preserving padded raster context', async () => {
    const clip = vi.fn()
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip,
    })
    const requests: GlyphRequest[] = [0, 1].map((tile) => ({
      ...request,
      key: `tile-${tile}`,
      character: 'joined text',
      shaping: {
        direction: 'rtl',
        language: 'ar',
        letterSpacing: 0,
        wordSpacing: 0,
        slice: [tile / 2, (tile + 1) / 2],
      },
    }))
    const atlas = await rasterizeGlyphAtlas(document, requests, { bakeSize: 32, padding: 4 })
    const left = atlas.glyphs.get('tile-0')!
    const right = atlas.glyphs.get('tile-1')!
    expect(left.planeX0).toBeLessThan(0)
    expect(left.planeX1).toBe(left.advance)
    expect(right.planeX0).toBe(0)
    expect(right.planeX1).toBeGreaterThan(right.advance)
    for (const slot of [left, right])
      expect((slot.u1 - slot.u0) * atlas.width).toBeCloseTo(slot.planeX1 - slot.planeX0)
    expect(clip).toHaveBeenCalledTimes(2)
    expect(fillText.mock.calls.map((call) => String(call[0]))).toEqual([
      'joined text',
      'joined text',
    ])
  })

  it('keeps first-row skyline ties and fills the unused tail after wrapping', async () => {
    const { requests, sizes } = mockSlotSizes([
      ['A', [32, 32]],
      ['B', [16, 32]],
      ['C', [24, 24]],
      ['D', [16, 24]],
      ['E', [40, 16]],
      ['F', [16, 16]],
      ['G', [12, 12]],
    ])
    const atlas = await rasterizeGlyphAtlas(document, requests, {
      bakeSize: 32,
      padding: 2,
      maxAtlasSize: 64,
    })
    expect([atlas.width, atlas.height]).toEqual([64, 64])
    expect(slotRects(atlas, sizes).map(({ x, y }) => [x, y])).toEqual([
      [0, 0],
      [32, 0],
      [0, 32],
      [48, 0],
      [24, 32],
      [24, 48],
      [40, 48],
    ])
  })

  it('fills vertical skyline gaps that fixed-height shelves cannot use', async () => {
    const { requests, sizes } = mockSlotSizes([
      ['A', [40, 44]],
      ['B', [20, 36]],
      ['C', [8, 28]],
    ])

    const atlas = await rasterizeGlyphAtlas(document, requests, {
      bakeSize: 32,
      padding: 2,
      maxAtlasSize: 64,
    })

    // A shelf needs 72px of height. Skyline packing puts C above the shorter B.
    expect([atlas.width, atlas.height]).toEqual([60, 64])
    expect(fillText).toHaveBeenCalledTimes(requests.length)

    const rectangles = requests.map(({ key, character }) => {
      const slot = atlas.glyphs.get(key)!
      const [width, height] = sizes.get(character)!
      return {
        x: Math.round(slot.u0 * atlas.width - 1.5),
        y: Math.round(slot.v0 * atlas.height - 1.5),
        width,
        height,
      }
    })
    for (const rectangle of rectangles) {
      expect(rectangle.x).toBeGreaterThanOrEqual(0)
      expect(rectangle.y).toBeGreaterThanOrEqual(0)
      expect(rectangle.x + rectangle.width).toBeLessThanOrEqual(atlas.width)
      expect(rectangle.y + rectangle.height).toBeLessThanOrEqual(atlas.height)
    }
    for (let left = 0; left < rectangles.length; left++) {
      for (let right = left + 1; right < rectangles.length; right++) {
        const a = rectangles[left]!
        const b = rectangles[right]!
        expect(
          a.x + a.width <= b.x ||
            b.x + b.width <= a.x ||
            a.y + a.height <= b.y ||
            b.y + b.height <= a.y,
        ).toBe(true)
      }
    }
  })

  it('searches aligned widths and retains the smallest packed texel area', async () => {
    const { requests } = mockSlotSizes([
      ['A', [36, 40]],
      ['B', [28, 20]],
    ])

    const atlas = await rasterizeGlyphAtlas(document, requests, {
      bakeSize: 32,
      padding: 2,
      maxAtlasSize: 64,
    })

    // The old first-success 64px shelf was 64x40; stacking is 15.6% smaller.
    expect([atlas.width, atlas.height]).toEqual([36, 60])
  })

  it.each([
    { widths: [13, 13, 13], rows: [9, 9, 9, 9], atlasWidth: 120 },
    { widths: [17, 13, 9], rows: [7, 8, 9, 12], atlasWidth: 124 },
  ])(
    'retains every shelf slot for repeated widths $widths',
    async ({ widths, rows, atlasWidth }) => {
      const { requests, sizes } = mockSlotSizes(
        Array.from({ length: 36 }, (_, i) => [
          String.fromCharCode(65 + i),
          [widths[Math.floor(i / 12)]!, 15],
        ]),
      )
      const atlas = await rasterizeGlyphAtlas(document, requests, { padding: 2, maxAtlasSize: 128 })
      expect([atlas.width, atlas.height]).toEqual([atlasWidth, 60])
      const slots = slotRects(atlas, sizes)
      let i = 0
      for (const [row, length] of rows.entries()) {
        let x = 0
        for (let column = 0; column < length; column++) {
          expect(slots[i]).toMatchObject({ key: requests[i]!.key, x, y: row * 15 })
          x += slots[i++]!.w
        }
      }
    },
  )

  it('validates options, aborts, and reports masks that exceed the atlas', async () => {
    await expect(rasterizeGlyphAtlas(document, [request], { bakeSize: 8 })).rejects.toThrow(
      'bakeSize must be at least 16',
    )
    await expect(rasterizeGlyphAtlas(document, [request], { padding: 1 })).rejects.toThrow(
      'padding must be at least 2',
    )
    await expect(rasterizeGlyphAtlas(document, [request], { maxAtlasSize: 63 })).rejects.toThrow(
      'maxAtlasSize must be an integer of at least 64',
    )

    const controller = new AbortController()
    controller.abort(new DOMException('cancelled', 'AbortError'))
    await expect(
      rasterizeGlyphAtlas(document, [request], { signal: controller.signal }),
    ).rejects.toThrow('cancelled')

    measureText.mockReturnValue({
      width: 58,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 58,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 9,
      fontBoundingBoxDescent: 3,
    })
    const aligned = await rasterizeGlyphAtlas(document, [request], {
      padding: 2,
      maxAtlasSize: 65,
    })
    expect(aligned.width).toBe(64)

    measureText.mockReturnValue({
      width: 59,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 59,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 9,
      fontBoundingBoxDescent: 3,
    })
    await expect(
      rasterizeGlyphAtlas(document, [request], { padding: 2, maxAtlasSize: 65 }),
    ).rejects.toThrow('exceed the 65×65 atlas limit')

    measureText.mockReturnValue({
      width: 100,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 100,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 9,
      fontBoundingBoxDescent: 3,
    })
    await expect(
      rasterizeGlyphAtlas(document, [request], { padding: 4, maxAtlasSize: 64 }),
    ).rejects.toThrow('exceed the 64×64 atlas limit')
  })

  it('reduces only overflowing atlases, and none when adaptive baking is turned off', async () => {
    const requests: GlyphRequest[] = Array.from({ length: 150 }, (_, i) => ({
      ...request,
      font: { ...request.font, canvasFont: '600 96px sans-serif' },
      key: `face\u0000${String.fromCharCode(0x4e00 + i)}`,
      character: String.fromCharCode(0x4e00 + i),
    }))

    measureText.mockImplementation(() => {
      const size = Number.parseFloat(/([\d.]+)px/.exec(context.font)![1]!)
      return {
        width: size * 0.5,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: size * 0.5,
        actualBoundingBoxAscent: size * 0.8,
        actualBoundingBoxDescent: size * 0.2,
        fontBoundingBoxAscent: size * 0.8,
        fontBoundingBoxDescent: size * 0.2,
      }
    })
    await expect(
      rasterizeGlyphAtlas(document, requests, { adaptiveBakeSize: false, maxAtlasSize: 512 }),
    ).rejects.toThrow('atlas limit')
    const atlas = await rasterizeGlyphAtlas(document, requests, { maxAtlasSize: 512 })
    const asked = await rasterizeGlyphAtlas(document, requests, {
      maxAtlasSize: 512,
      adaptiveBakeSize: true,
      bakeSize: 96,
    })
    expect(asked.bakeSize).toBe(atlas.bakeSize)
    expect(asked.glyphs).toEqual(atlas.glyphs)

    expect(atlas.bakeSize).toBeLessThan(96)
    expect(atlas.bakeSize).toBeGreaterThanOrEqual(16)
    expect(atlas.width).toBeLessThanOrEqual(512)
    expect(atlas.height).toBeLessThanOrEqual(512)
    expect(requests[0]!.font.canvasFont).toBe('600 96px sans-serif')
    const fitting = await rasterizeGlyphAtlas(document, requests)
    const fixed = await rasterizeGlyphAtlas(document, requests, { adaptiveBakeSize: false })
    expect(fitting.bakeSize).toBe(96)
    expect([fitting.width, fitting.height]).toEqual([fixed.width, fixed.height])
    expect(fitting.glyphs).toEqual(fixed.glyphs)
    // Shaped clusters, whose slots are wider than glyphs, do the same.
    Object.assign(context, { canvas: document.createElement('canvas'), direction: 'inherit' })
    const shaping = { direction: 'ltr', language: '', letterSpacing: 0, wordSpacing: 0 } as const
    const shaped = requests.map((r) => ({ ...r, key: `${r.key}\u0001`, shaping }))
    expect(
      (await rasterizeGlyphAtlas(document, shaped, { maxAtlasSize: 512 })).bakeSize,
    ).toBeLessThan(96)
    await expect(
      rasterizeGlyphAtlas(document, shaped, { maxAtlasSize: 512, adaptiveBakeSize: false }),
    ).rejects.toThrow('atlas limit')
  })

  it('reuses only the colour classifications of a matching previousAtlas', async () => {
    const sign = { ...request, key: 'sign', character: '©' }
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    const read = vi.fn((_x: number, _y: number, width: number, height: number) => {
      const data = new Uint8ClampedArray(width * height * 4)
      const ink = context.fillStyle === '#000' ? 0 : 255
      for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
        data.set([40, 120, 220, 255], (row * width + 2) * 4)
        data.set([ink, ink, ink, 255], (row * width + 23) * 4)
      }
      return { data }
    })
    Object.assign(context, { getImageData: read })
    const cold = await rasterizeGlyphAtlas(document, [glyph('A'), sign, emoji], { padding: 4 })
    // Two reads classify the candidates on a pack of their own, two encode the band.
    expect(read).toHaveBeenCalledTimes(4)
    read.mockClear()
    measureText.mockClear()
    const warm = await rasterizeGlyphAtlas(document, [glyph('A'), glyph('B'), sign, emoji], {
      padding: 4,
      previousAtlas: cold,
    })
    // The scratch pair is skipped; the band is still drawn and read, every glyph measured.
    expect(read).toHaveBeenCalledTimes(2)
    expect(measureText).toHaveBeenCalledTimes(4)
    expect(warm.glyphs.get(sign.key)!.color).toBe(false)
    expect(warm.glyphs.get(emoji.key)!.color).toBe(true)
    // Plain values: a copy of the glyph map serves as well as the atlas itself.
    read.mockClear()
    await rasterizeGlyphAtlas(document, [glyph('A'), sign, emoji], {
      padding: 4,
      previousAtlas: { ...cold, glyphs: new Map(cold.glyphs) },
    })
    expect(read).toHaveBeenCalledTimes(2)
    // Text-presentation symbols and color-emoji atlases alike keep the main canvas GPU-backed
    // when gpuUpload is true; only scratch/band canvases use willReadFrequently: true.
    const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext')
    getContext.mockClear()
    await rasterizeGlyphAtlas(document, [glyph('A'), sign], {
      padding: 4,
      gpuUpload: true,
    })
    expect(getContext).toHaveBeenCalledWith('2d', { willReadFrequently: false })
    getContext.mockClear()
    await rasterizeGlyphAtlas(document, [glyph('A'), emoji], {
      padding: 4,
      gpuUpload: true,
    })
    expect(getContext.mock.calls[0]).toEqual(['2d', { willReadFrequently: false }])
    expect(getContext).toHaveBeenCalledWith('2d', { willReadFrequently: true })
    getContext.mockClear()
    await rasterizeGlyphAtlas(document, [glyph('A'), emoji], {
      padding: 4,
      gpuUpload: true,
      previousAtlas: {
        ...cold,
        glyphs: new Map([[emoji.key, { ...cold.glyphs.get(emoji.key)!, color: false }]]),
      },
    })
    expect(getContext).toHaveBeenCalledWith('2d', { willReadFrequently: false })
    // Another padding or bake size classifies again.
    for (const options of [{ padding: 6 }, { padding: 4, bakeSize: 64 }]) {
      read.mockClear()
      await rasterizeGlyphAtlas(document, [glyph('A'), sign, emoji], {
        ...options,
        previousAtlas: cold,
      })
      expect(read).toHaveBeenCalledTimes(4)
    }
  })

  it('keeps a bitmap shape in the colour band whatever a previous atlas says', async () => {
    vi.stubGlobal(
      'Path2D',
      class {
        constructor(readonly d?: string) {}
      },
    )
    // Every pixel follows the fill, so the shape's ink classifies as monochrome.
    let reads = 0
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        const ink = reads++ % 2 === 0 ? 0 : 255
        for (let i = 0; i < width * height; i++) data.set([ink, ink, ink, 255], i * 4)
        return { data }
      }),
      save: vi.fn(),
      restore: vi.fn(),
      setTransform: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      transform: vi.fn(),
      fill: vi.fn(),
    })
    const icon: GlyphRequest = {
      ...request,
      key: 'icon',
      character: '',
      shape: {
        paths: [{ d: 'M0 0h10v10z', transform: [1, 0, 0, 1, 0, 0] }],
        box: [1000, 1000],
        bounds: [0, 0, 300, 300],
        bitmap: true,
      },
    }
    const cold: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(document, [glyph('A'), icon], {
      padding: 4,
    })
    expect(cold.glyphs.get('icon')!.color).toBe(false)
    expect(cold.shapeTop).toBeUndefined()
    // A warm rebuild used to move it to the shape rows, where it lost the text tone.
    const warm: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(
      document,
      [glyph('A'), glyph('B'), icon],
      { padding: 4, previousAtlas: cold },
    )
    expect(warm.shapeTop).toBeUndefined()
    expect(warm.glyphs.get('icon')!.color).toBe(false)
  })

  it.each([
    ['alone', []],
    ['beside an emoji', [{ ...request, key: 'emoji', character: '👨‍👩‍👧' }]],
  ])('draws a bitmap shape %s on the canvas of the colour band', async (_name, beside) => {
    vi.stubGlobal(
      'Path2D',
      class {
        constructor(readonly d?: string) {}
      },
    )
    let fills: { readable: boolean; x: number; y: number }[] = []
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
      _type: string,
      options?: CanvasRenderingContext2DSettings,
    ) {
      let place = { x: 0, y: 0 }
      return {
        canvas: this,
        // Ink that ignores the fill: the shape and the emoji have colours of their own.
        getImageData: (_x: number, _y: number, width: number, height: number) => {
          const data = new Uint8ClampedArray(width * height * 4)
          for (let i = 0; i < data.length; i += 4) data.set([40, 120, 220, 255], i)
          return { data }
        },
        clearRect: vi.fn(),
        drawImage: vi.fn(),
        fillText,
        measureText,
        save: vi.fn(),
        restore: vi.fn(),
        setTransform: (...matrix: number[]) => {
          place = { x: matrix[4]!, y: matrix[5]! }
        },
        beginPath: vi.fn(),
        rect: vi.fn(),
        clip: vi.fn(),
        transform: vi.fn(),
        fill: () => fills.push({ readable: options?.willReadFrequently === true, ...place }),
      }
    } as never)
    const icon: GlyphRequest = {
      ...request,
      key: 'icon',
      character: '',
      shape: {
        paths: [{ d: 'M0 0h10v10z', transform: [1, 0, 0, 1, 0, 0], color: [1, 0, 0, 1] }],
        box: [1000, 1000],
        bounds: [0, 0, 300, 300],
        bitmap: true,
      },
    }
    const bake = async (gpuUpload: boolean) => {
      fills = []
      const requests = [glyph('A'), ...beside, icon]
      const atlas = await rasterizeGlyphAtlas(document, requests, { padding: 4, gpuUpload })
      expect(atlas.glyphs.get('icon')!.color).toBe(true)
      return { top: atlas.colorBand!.top, fills }
    }
    const cpu = await bake(false)
    const gpu = await bake(true)
    expect(gpu.top).toBe(cpu.top)
    expect(gpu.top).toBeGreaterThan(0)
    // Once in black and once in white. The canvas for the GPU is never read, so its colour band is
    // drawn on another one, which starts at the first row of the band.
    expect(cpu.fills).toHaveLength(2)
    expect(gpu.fills).toEqual(cpu.fills.map((at) => ({ ...at, y: at.y - gpu.top })))
  })

  it('probes non-emoji candidates like © on a dedicated zeroed CPU scratch canvas when gpuUpload is true', async () => {
    const sign = { ...request, key: 'sign', character: '©' }
    const created: {
      canvas: HTMLCanvasElement
      willReadFrequently: boolean
      getImageData: ReturnType<typeof vi.fn>
    }[] = []
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
      _type: string,
      options?: CanvasRenderingContext2DSettings,
    ) {
      let currentFill = ''
      const getImageData = vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        const ink = currentFill === '#000' ? 0 : 255
        data.set([ink, ink, ink, 255], (2 * width + 2) * 4)
        return { data }
      })
      const ctx = {
        font: context.font,
        fontKerning: context.fontKerning,
        fontStretch: context.fontStretch,
        fontVariantCaps: context.fontVariantCaps,
        textAlign: context.textAlign,
        textBaseline: context.textBaseline,
        clearRect: vi.fn(),
        fillText,
        measureText,
        get fillStyle() {
          return currentFill
        },
        set fillStyle(value: string) {
          currentFill = value
        },
        getImageData,
      } as unknown as CanvasRenderingContext2D
      created.push({
        canvas: this,
        willReadFrequently: options?.willReadFrequently === true,
        getImageData,
      })
      return ctx
    } as never)

    const atlas = await rasterizeGlyphAtlas(document, [glyph('A'), sign], {
      padding: 4,
      gpuUpload: true,
    })
    expect(created).toHaveLength(2)
    const [main, scratch] = created
    expect(main!.willReadFrequently).toBe(false)
    expect(main!.getImageData).not.toHaveBeenCalled()
    expect(scratch!.willReadFrequently).toBe(true)
    expect(scratch!.getImageData).toHaveBeenCalledTimes(2)
    expect(scratch!.canvas.width).toBe(0)
    expect(scratch!.canvas.height).toBe(0)
    expect(scratch!.canvas.isConnected).toBe(false)
    expect(atlas.canvas).toBe(main!.canvas)
    expect(atlas.glyphs.get('sign')!.color).toBe(false)
    expect(atlas.colorBand).toBeUndefined()
  })

  it('keeps main canvas GPU-backed when gpuUpload is true with color band and blits bandCanvas', async () => {
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    const created: {
      canvas: HTMLCanvasElement
      willReadFrequently: boolean
      getImageData: ReturnType<typeof vi.fn>
      drawImage: ReturnType<typeof vi.fn>
      fillText: ReturnType<typeof vi.fn>
    }[] = []
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
      _type: string,
      options?: CanvasRenderingContext2DSettings,
    ) {
      let currentFill = ''
      const getImageData = vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
          data.set([40, 120, 220, 255], (row * width + 2) * 4)
        }
        return { data }
      })
      const drawImage = vi.fn()
      const ctxFillText = vi.fn()
      const ctx = {
        font: context.font,
        fontKerning: context.fontKerning,
        fontStretch: context.fontStretch,
        fontVariantCaps: context.fontVariantCaps,
        textAlign: context.textAlign,
        textBaseline: context.textBaseline,
        clearRect: vi.fn(),
        drawImage,
        fillText: ctxFillText,
        measureText,
        get fillStyle() {
          return currentFill
        },
        set fillStyle(value: string) {
          currentFill = value
        },
        getImageData,
      } as unknown as CanvasRenderingContext2D
      created.push({
        canvas: this,
        willReadFrequently: options?.willReadFrequently === true,
        getImageData,
        drawImage,
        fillText: ctxFillText,
      })
      return ctx
    } as never)

    const atlas = await rasterizeGlyphAtlas(document, [glyph('A'), emoji], {
      padding: 4,
      gpuUpload: true,
    })
    expect(created).toHaveLength(2)
    const [main, band] = created
    expect(main!.willReadFrequently).toBe(false)
    expect(main!.getImageData).not.toHaveBeenCalled()
    expect(main!.fillText.mock.calls.map(([ch]) => String(ch))).toEqual(['A'])
    expect(main!.drawImage).toHaveBeenCalledExactlyOnceWith(band!.canvas, 0, atlas.colorBand!.top)
    expect(band!.willReadFrequently).toBe(true)
    expect(band!.getImageData).toHaveBeenCalledTimes(4)
    expect(band!.canvas.width).toBe(0)
    expect(band!.canvas.height).toBe(0)
    expect(band!.canvas.isConnected).toBe(false)
    expect(atlas.canvas).toBe(main!.canvas)
    expect(atlas.glyphs.get('emoji')!.color).toBe(true)
    expect(atlas.colorBand).toBeDefined()
  })

  it('bakes GPU uploads on a software canvas in WebKit on iPhone and iPad only', async () => {
    const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext')
    const view = window as Window & { GestureEvent?: unknown }
    const touchPoints = (count: number): void => {
      Object.defineProperty(navigator, 'maxTouchPoints', { configurable: true, get: () => count })
    }
    const mainCanvasOptions = async (): Promise<unknown> => {
      getContext.mockClear()
      await rasterizeGlyphAtlas(document, [glyph('A'), glyph('B')], { padding: 4, gpuUpload: true })
      return getContext.mock.calls[0]?.[1]
    }
    try {
      view.GestureEvent = (): void => undefined
      touchPoints(5)
      expect(await mainCanvasOptions()).toEqual({ willReadFrequently: true })
      // WebKit on a Mac (no touch) and other engines keep the GPU-backed canvas.
      touchPoints(0)
      expect(await mainCanvasOptions()).toEqual({ willReadFrequently: false })
      delete view.GestureEvent
      touchPoints(5)
      expect(await mainCanvasOptions()).toEqual({ willReadFrequently: false })
    } finally {
      delete view.GestureEvent
      delete (navigator as { maxTouchPoints?: number }).maxTouchPoints
    }
  })

  it('groups measured glyph draws by font key to avoid redundant context.font switches', async () => {
    const fontA = request.font
    const fontB = { ...request.font, key: 'face-bold', canvasFont: '700 32px serif', weight: '700' }
    const req = (font: typeof fontA, character: string): GlyphRequest => ({
      ...request,
      key: `${font.key}\u0000${character}`,
      character,
      font,
    })
    const requests = [
      req(fontA, 'A'), // tallest
      req(fontB, 'B'), // 2nd tallest
      req(fontA, 'a'), // 3rd
      req(fontB, 'b'), // shortest -> size-sorted measured interleaves A, B, a, b!
    ]
    const heights = new Map([
      ['A', 40],
      ['B', 32],
      ['a', 24],
      ['b', 16],
    ])
    measureText.mockImplementation((character: string) => {
      const h = heights.get(character) ?? 20
      return {
        width: 10,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 10,
        actualBoundingBoxAscent: h - 4,
        actualBoundingBoxDescent: 4,
        fontBoundingBoxAscent: h - 4,
        fontBoundingBoxDescent: 4,
      }
    })
    let fontValue = ''
    const fontOrder: string[] = []
    fillText.mockImplementation((text: string) => {
      fontOrder.push(`${text}:${fontValue}`)
    })
    // Track all font writes across measure + draw (2 distinct fonts: measure receives interleaved
    // requests so writes 4 times, then draw grouped by font key writes only 2 times = 6 total
    // instead of 8 if draw remained interleaved).
    const allFontWrites: string[] = []
    Object.defineProperty(context, 'font', {
      configurable: true,
      get: () => fontValue,
      set: (value: string) => {
        fontValue = value
        allFontWrites.push(value)
      },
    })
    const atlas = await rasterizeGlyphAtlas(document, requests, { padding: 4 })
    expect(fontOrder.map((entry) => entry.split(':')[0])).toEqual(['A', 'a', 'B', 'b'])
    expect(allFontWrites).toHaveLength(6)
    expect(atlas.glyphs.size).toBe(4)
  })

  it('reuses scratch pass for color-only atlases with identical colorBand, glyphs, and SdfAtlas pixels', async () => {
    const emojiA: GlyphRequest = { ...request, key: 'emoji\u0000😀', character: '😀' }
    const emojiB: GlyphRequest = { ...request, key: 'emoji\u0000🚀', character: '🚀' }
    measureText.mockImplementation(() => ({
      width: 10,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 10,
      actualBoundingBoxAscent: 30,
      actualBoundingBoxDescent: 4,
      fontBoundingBoxAscent: 30,
      fontBoundingBoxDescent: 4,
    }))

    const createBacking = () => {
      let canvasEl: HTMLCanvasElement | undefined
      let buf = new Uint8ClampedArray(0)
      const ensureSize = (w: number, h: number) => {
        if (buf.length !== w * h * 4) buf = new Uint8ClampedArray(w * h * 4)
      }
      const ctx = {
        font: '',
        fontKerning: 'auto',
        fontStretch: 'normal',
        fontVariantCaps: 'normal',
        textAlign: 'start',
        textBaseline: 'alphabetic',
        fillStyle: '#fff',
        textRendering: 'auto',
        measureText,
        clearRect: vi.fn((x: number, y: number, w: number, h: number) => {
          ensureSize(canvasEl!.width, canvasEl!.height)
          for (let py = y; py < y + h; py++) {
            for (let px = x; px < x + w; px++) {
              const i = (py * canvasEl!.width + px) * 4
              buf[i] = buf[i + 1] = buf[i + 2] = buf[i + 3] = 0
            }
          }
        }),
        fillText: vi.fn((char: string, ox: number, by: number) => {
          ensureSize(canvasEl!.width, canvasEl!.height)
          const px = Math.max(0, Math.min(canvasEl!.width - 1, Math.round(ox)))
          const py = Math.max(0, Math.min(canvasEl!.height - 1, Math.round(by - 10)))
          const rgb: [number, number, number] = char === '😀' ? [240, 180, 40] : [60, 140, 250]
          const i = (py * canvasEl!.width + px) * 4
          buf[i] = rgb[0]
          buf[i + 1] = rgb[1]
          buf[i + 2] = rgb[2]
          buf[i + 3] = 255
        }),
        getImageData: vi.fn((x: number, y: number, w: number, h: number) => {
          ensureSize(canvasEl!.width, canvasEl!.height)
          const out = new Uint8ClampedArray(w * h * 4)
          for (let py = 0; py < h; py++) {
            const srcStart = ((y + py) * canvasEl!.width + x) * 4
            out.set(buf.subarray(srcStart, srcStart + w * 4), py * w * 4)
          }
          return { data: out }
        }),
      } as unknown as CanvasRenderingContext2D
      return {
        bind(target: HTMLCanvasElement) {
          canvasEl = target
          return ctx
        },
        ctx,
        getBuffer: () => buf.slice(),
      }
    }

    const run = async (appendable?: 'headroom') => {
      const backing = createBacking()
      const ctxSpy = vi
        .spyOn(HTMLCanvasElement.prototype, 'getContext')
        .mockImplementation(function (this: HTMLCanvasElement) {
          return backing.bind(this)
        } as never)
      try {
        const raster = await rasterizeGlyphAtlas(document, [emojiA, emojiB], {
          padding: 4,
          ...(appendable ? { appendable } : {}),
        })
        const readCountAfterRaster = (backing.ctx.getImageData as ReturnType<typeof vi.fn>).mock
          .calls.length
        const sdf = await buildCpuSdfAtlas(raster, { cpuWorker: false })
        const readCountAfterSdf = (backing.ctx.getImageData as ReturnType<typeof vi.fn>).mock.calls
          .length
        const sdfPixels = new Uint8Array((sdf.texture as DataTexture).image.data as Uint8Array)
        sdf.dispose()
        return {
          raster,
          sdfPixels,
          canvasPixels: backing.getBuffer(),
          readCountAfterRaster,
          readCountAfterSdf,
          fillCount: (backing.ctx.fillText as ReturnType<typeof vi.fn>).mock.calls.length,
        }
      } finally {
        ctxSpy.mockRestore()
      }
    }

    // `appendable: 'headroom'` skips scratch reuse without changing color-only layout.
    const baseline = await run('headroom')
    const reused = await run()

    expect(baseline.readCountAfterRaster).toBe(4)
    expect(baseline.readCountAfterSdf).toBe(4)
    expect(baseline.fillCount).toBe(8)

    expect(reused.readCountAfterRaster).toBe(2)
    expect(reused.readCountAfterSdf).toBe(2)
    expect(reused.fillCount).toBe(4)

    expect(reused.raster.width).toBe(baseline.raster.width)
    expect(reused.raster.height).toBe(baseline.raster.height)
    expect(reused.raster.colorBand).toEqual(baseline.raster.colorBand)
    expect([...reused.raster.glyphs.entries()]).toEqual([...baseline.raster.glyphs.entries()])
    expect(reused.canvasPixels).toEqual(baseline.canvasPixels)
    expect(reused.sdfPixels).toEqual(baseline.sdfPixels)
  })

  it('records an append cursor on request, with headroom above the shapes and colour band', async () => {
    vi.stubGlobal(
      'Path2D',
      class {
        constructor(readonly d?: string) {}
      },
    )
    Object.assign(context, {
      canvas: document.createElement('canvas'),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
          data.set([40, 120, 220, 255], (row * width + 2) * 4)
        }
        return { data }
      }),
      save: vi.fn(),
      restore: vi.fn(),
      setTransform: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      transform: vi.fn(),
      fill: vi.fn(),
    })
    const shape: GlyphRequest = {
      ...request,
      key: 'shape',
      character: '',
      shape: {
        paths: [{ d: 'M0 0h10v10z', transform: [1, 0, 0, 1, 0, 0] }],
        box: [1000, 500],
        bounds: [100, 50, 600, 400],
      },
    }
    const emoji = { ...request, key: 'emoji', character: '👨‍👩‍👧' }
    const requests = [glyph('A'), glyph('B'), shape, emoji]
    const tight: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(document, requests, {
      padding: 4,
    })
    expect(appendCursors.get(tight.glyphs)).toBeUndefined()
    const cursorOnly: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(document, requests, {
      padding: 4,
      appendable: true,
    })
    expect(cursorOnly.height).toBe(tight.height)
    expect(appendCursors.get(cursorOnly.glyphs)).toMatchObject({
      width: tight.width,
      height: tight.height,
      bakeSize: 96,
      pxRange: 4,
      colorGlyphs: 'emoji',
      bottom: tight.shapeTop,
    })
    const roomy: RasterAtlas & ShapeRows = await rasterizeGlyphAtlas(document, requests, {
      padding: 4,
      appendable: 'headroom',
    })
    const room = roomy.height - tight.height
    // A tallest text slot or a quarter of the text rows, whichever is more.
    expect(room).toBeGreaterThan(0)
    expect(room % 4).toBe(0)
    // At least two of the widest text slot (21 texels here) wide, aligned to 4, whatever the
    // shapes' width.
    expect(roomy.width).toBe(Math.max(tight.width, 44))
    expect(roomy.shapeTop).toBe(tight.shapeTop! + room)
    expect(roomy.colorBand!.top).toBe(tight.colorBand!.top + room)
    expect(appendCursors.get(roomy.glyphs)!.bottom).toBe(roomy.shapeTop)
    for (const key of [glyph('A').key, glyph('B').key]) {
      expect(roomy.glyphs.get(key)!.u0 * roomy.width).toBeCloseTo(
        tight.glyphs.get(key)!.u0 * tight.width,
        9,
      )
      expect(roomy.glyphs.get(key)!.v0 * roomy.height).toBeCloseTo(
        tight.glyphs.get(key)!.v0 * tight.height,
        9,
      )
    }
    expect(roomy.glyphs.get('shape')!.v0 * roomy.height).toBeCloseTo(
      tight.glyphs.get('shape')!.v0 * tight.height + room,
      9,
    )
  })

  it('appends into the free text rows of shelf and skyline packings without overlap or loss', async () => {
    readsBlank()
    const sizes = new Map<string, readonly [number, number]>()
    useSlotSizes(sizes)
    const [renderer] = copyingRenderer()
    let appends = 0
    let rebuilds = 0
    let wrapped = 0
    let skyline = 0
    const problems: string[] = []
    for (let trial = 0; trial < 120; trial++) {
      const random = mulberry32(1000 + trial)
      sizes.clear()
      let next = 0
      const make = (): string => {
        const character = String.fromCodePoint(0x4e00 + next++)
        // Mixed heights favour skyline packings.
        sizes.set(character, [8 + Math.floor(random() * 50), 8 + Math.floor(random() * 50)])
        return character
      }
      let characters = Array.from({ length: 5 + Math.floor(random() * 40) }, make)
      let atlas = cpuAtlas(
        await rasterizeGlyphAtlas(document, characters.map(glyph), {
          padding: 2,
          maxAtlasSize: 512,
          appendable: true,
        }),
      )
      for (let round = 0; round < 8; round++) {
        // A capture holds its current text only: some glyphs go, new ones come.
        if (random() < 0.3) characters = characters.filter(() => random() < 0.8)
        characters = [...characters, ...Array.from({ length: 1 + Math.floor(random() * 4) }, make)]
        const where = `trial ${trial} round ${round}`
        const patched = await appendGlyphs(
          renderer,
          document,
          atlas,
          characters.map(glyph),
          {},
          new AbortController().signal,
        )
        if (patched) {
          appends++
          if (patched.texture !== atlas.texture || patched.dispose !== atlas.dispose)
            problems.push(`${where}: a new texture`)
          if (patched.width !== atlas.width || patched.height !== atlas.height)
            problems.push(`${where}: resized`)
          for (const [key, slot] of atlas.glyphs)
            if (patched.glyphs.get(key) !== slot) problems.push(`${where}: moved ${key}`)
          if (slotRects(patched, sizes).some((rect) => !atlas.glyphs.has(rect.key) && rect.x === 0))
            wrapped++
          atlas = patched as typeof atlas
        } else {
          rebuilds++
          atlas = cpuAtlas(
            await rasterizeGlyphAtlas(document, characters.map(glyph), {
              padding: 2,
              maxAtlasSize: 512,
              appendable: 'headroom',
            }),
          )
          if (isSkylineLayout(atlas, sizes)) skyline++
        }
        for (const issue of layoutProblems(atlas, sizes)) problems.push(`${where}: ${issue}`)
        for (const character of characters)
          if (!atlas.glyphs.has(glyph(character).key)) problems.push(`${where}: lost ${character}`)
      }
    }
    expect(problems).toEqual([])
    expect(appends).toBeGreaterThan(100)
    expect(wrapped).toBeGreaterThan(0)
    expect(rebuilds).toBeGreaterThan(0)
    expect(skyline).toBeGreaterThan(0)
  })

  it.each([false, true])(
    'retains the side-bearing policy on append (trim %s)',
    async (trimSideBearings) => {
      readsBlank()
      measureText.mockImplementation(() => ({
        width: 26,
        actualBoundingBoxLeft: -4,
        actualBoundingBoxRight: 16,
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 10,
        fontBoundingBoxDescent: 2,
      }))
      const raster = await rasterizeGlyphAtlas(document, [glyph('A')], {
        appendable: 'headroom',
        trimSideBearings,
        padding: 4,
      })
      const base = cpuAtlas(raster)
      const [renderer] = copyingRenderer()
      const patched = await appendGlyphs(
        renderer,
        document,
        base,
        [glyph('B')],
        {},
        new AbortController().signal,
      )
      for (const [character, atlas] of [
        ['A', base],
        ['B', patched],
      ] as const) {
        const slot = atlas!.glyphs.get(glyph(character).key)!
        expect(slot.advance).toBe(26)
        expect(slot.planeX0).toBe(trimSideBearings ? 0.5 : -3.5)
        expect(slot.planeX1).toBe(trimSideBearings ? 19.5 : 29.5)
      }
    },
  )

  it('gives a patched glyph the slot formulas of a full build, at the cursor', async () => {
    readsBlank()
    const { requests } = mockSlotSizes([
      ['A', [30, 40]],
      ['B', [26, 40]],
      ['C', [22, 38]],
    ])
    const [renderer, copy] = copyingRenderer()
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 2), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    const cursor = appendCursors.get(base.glyphs)!
    fillText.mockClear()
    const patched = (await appendGlyphs(
      renderer,
      document,
      base,
      requests,
      {},
      new AbortController().signal,
    ))!
    const drawn = [...fillText.mock.calls]
    const fill = context.fillStyle
    const cold = await rasterizeGlyphAtlas(document, requests, { padding: 2 })
    const fresh = patched.glyphs.get(glyph('C').key)!
    const reference = cold.glyphs.get(glyph('C').key)!
    const placed = (slot: GlyphSlot, width: number, height: number) => ({
      ...slot,
      u0: 0,
      v0: 0,
      // In texels from the slot's sampled origin.
      u1: (slot.u1 - slot.u0) * width,
      v1: (slot.v1 - slot.v0) * height,
      support: slot.support && {
        u0: (slot.support.u0 - slot.u0) * width,
        v0: (slot.support.v0 - slot.v0) * height,
        u1: (slot.support.u1 - slot.u0) * width,
        v1: (slot.support.v1 - slot.v0) * height,
      },
    })
    expect(fresh.support).toBeDefined()
    const expected = placed(reference, cold.width, cold.height)
    const actual = placed(fresh, patched.width, patched.height)
    const texels = (slot: typeof actual): number[] => [
      slot.u1,
      slot.v1,
      slot.support!.u0,
      slot.support!.v0,
      slot.support!.u1,
      slot.support!.v1,
    ]
    texels(actual).forEach((value, index) => {
      expect(value).toBeCloseTo(texels(expected)[index]!, 9)
    })
    expect({ ...actual, u1: 0, v1: 0, support: null }).toEqual({
      ...expected,
      u1: 0,
      v1: 0,
      support: null,
    })
    // At the cursor (wrapped to the headroom when the last row is full), drawn once by the
    // text rules on the patch canvas, and copied there.
    const x = Math.round(fresh.u0 * patched.width - 1.5)
    const y = Math.round(fresh.v0 * patched.height - 1.5)
    expect([x, y]).toEqual(
      cursor.x + 22 <= cursor.width ? [cursor.x, cursor.y] : [0, cursor.y + cursor.rowHeight],
    )
    expect(drawn).toEqual([['C', 3, 34]])
    expect(fill).toBe('#606060')
    expect(copy).toHaveBeenCalledOnce()
    const [source, target, box, position] = copy.mock.calls[0]!
    expect(target).toBe(base.texture)
    expect(source).not.toBe(base.texture)
    expect([box!.min.x, box!.min.y, box!.max.x, box!.max.y]).toEqual([0, 0, 22, 38])
    expect([position!.x, position!.y]).toEqual([x, y])
    expect(appendCursors.get(patched.glyphs)).toMatchObject({ x: x + 22, y })
    expect(appendCursors.get(base.glyphs)).toBe(cursor)
  })

  it('aborts a patch before it reaches the texture and leaves the atlas appendable', async () => {
    readsBlank()
    const { requests } = mockSlotSizes([
      ['A', [30, 40]],
      ['B', [26, 40]],
      ['C', [22, 38]],
      ['D', [21, 38]],
    ])
    const [renderer, copy] = copyingRenderer()
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 2), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    const cursor = appendCursors.get(base.glyphs)
    const controller = new AbortController()
    fillText.mockImplementationOnce(() => {
      controller.abort(new DOMException('superseded', 'AbortError'))
    })
    await expect(
      appendGlyphs(renderer, document, base, requests, {}, controller.signal),
    ).rejects.toThrow('superseded')
    expect(copy).not.toHaveBeenCalled()
    expect(appendCursors.get(base.glyphs)).toBe(cursor)
    expect(base.dispose).not.toHaveBeenCalled()
    expect(document.querySelector('canvas')).toBeNull()
    const retry = await appendGlyphs(
      renderer,
      document,
      base,
      requests,
      {},
      new AbortController().signal,
    )
    expect(retry!.glyphs.size).toBe(4)
    expect(copy).toHaveBeenCalled()
  })

  it('keeps the glyphs a capture drops until a full build compacts the atlas', async () => {
    readsBlank()
    const { requests } = mockSlotSizes([
      ['A', [30, 40]],
      ['B', [26, 40]],
      ['C', [22, 38]],
    ])
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 2), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    const patched = await appendGlyphs(
      copyingRenderer()[0],
      document,
      base,
      [requests[2]!],
      {},
      new AbortController().signal,
    )
    expect([...patched!.glyphs.values()].map((slot) => slot.character).sort()).toEqual([
      'A',
      'B',
      'C',
    ])
  })

  it('leaves shapes, colour glyphs, other bake sizes and what does not fit to a full build', async () => {
    let colour = true
    Object.assign(context, {
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        const ink = context.fillStyle === '#000' ? 0 : 255
        data.set(colour ? [40, 120, 220, 255] : [ink, ink, ink, 255], (2 * width + 2) * 4)
        return { data }
      }),
    })
    const [renderer, copy] = copyingRenderer()
    const signal = new AbortController().signal
    const raster = await rasterizeGlyphAtlas(document, [glyph('A')], {
      padding: 4,
      appendable: 'headroom',
    })
    const base = cpuAtlas(raster)
    const emoji = { ...request, key: 'emoji', character: '😀' }
    const shape: GlyphRequest = {
      ...request,
      key: 'shape',
      character: '',
      shape: { paths: [], box: [1000, 1000], bounds: [0, 0, 100, 100] },
    }
    const refused = [
      // No cursor: an atlas that DomSdf did not build for appends.
      () =>
        rasterizeGlyphAtlas(document, [glyph('A')], { padding: 4 }).then((plain) =>
          appendGlyphs(renderer, document, cpuAtlas(plain), [glyph('B')], {}, signal),
        ),
      () => appendGlyphs(renderer, document, base, [glyph('B'), shape], {}, signal),
      () => appendGlyphs(renderer, document, base, [emoji], {}, signal),
      // A cursor baked at another size, as an adaptive bake lowers it.
      () => appendGlyphs(renderer, document, base, [glyph('B')], { bakeSize: 64 }, signal),
      () => appendGlyphs(renderer, document, base, [glyph('B')], { colorGlyphs: 'all' }, signal),
      // Nothing new.
      () => appendGlyphs(renderer, document, base, [glyph('A')], {}, signal),
    ]
    for (const attempt of refused) expect(await attempt()).toBeNull()
    expect(copy).not.toHaveBeenCalled()

    // A candidate the font draws in the fill alone is text, and takes the text rows.
    colour = false
    fillText.mockClear()
    const patched = await appendGlyphs(renderer, document, base, [emoji], {}, signal)
    expect(patched!.glyphs.get('emoji')!.color).toBe(false)
    expect(fillText.mock.calls.map(([text]) => String(text))).toEqual(['😀', '😀', '😀'])
    expect(context.fillStyle).toBe('#606060')

    // Too wide for the atlas, too tall for the free rows, and past the texel budget.
    measureText.mockImplementation((character: string) => {
      const [width, height] =
        character === 'W' ? [400, 10] : character === 'T' ? [10, 400] : [60, 30]
      return {
        width,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: width,
        actualBoundingBoxAscent: height,
        actualBoundingBoxDescent: 0,
        fontBoundingBoxAscent: height,
        fontBoundingBoxDescent: 0,
      }
    })
    for (const character of ['W', 'T'])
      expect(
        await appendGlyphs(renderer, document, base, [glyph(character)], {}, signal),
      ).toBeNull()
    const wide = mockSlotSizes([
      ['X', [800, 600]],
      ['Y', [600, 500]],
    ])
    const large = cpuAtlas(
      await rasterizeGlyphAtlas(document, wide.requests.slice(0, 1), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    const room = appendCursors.get(large.glyphs)!
    expect(room.bottom - room.y - room.rowHeight).toBeGreaterThanOrEqual(500)
    copy.mockClear()
    expect(await appendGlyphs(renderer, document, large, wide.requests, {}, signal)).toBeNull()
    expect(copy).not.toHaveBeenCalled()
  })

  it('refuses a patch past its texel budget before reading back its colour candidates', async () => {
    const read = vi.fn((_x: number, _y: number, width: number, height: number) => ({
      data: new Uint8ClampedArray(width * height * 4),
    }))
    Object.assign(context, { getImageData: read })
    const { requests } = mockSlotSizes([
      ['A', [600, 400]],
      ['😀', [580, 380]],
      ['😁', [580, 380]],
    ])
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 1), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    // Both emoji fit the free rows, but together they pass the 2^18-texel budget.
    const cursor = appendCursors.get(base.glyphs)!
    expect(cursor.bottom - cursor.y - cursor.rowHeight).toBeGreaterThanOrEqual(380)
    read.mockClear()
    const [renderer, copy] = copyingRenderer()
    expect(
      await appendGlyphs(renderer, document, base, requests, {}, new AbortController().signal),
    ).toBeNull()
    // The full build that follows classifies them anyway: the declined patch reads nothing.
    expect(read).not.toHaveBeenCalled()
    expect(copy).not.toHaveBeenCalled()
  })

  it('patches a CPU atlas’s bytes row by row, and uploads them whole when it cannot copy', async () => {
    // Ink everywhere: each patched texel is inside a glyph.
    Object.assign(context, {
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4).fill(255),
      })),
    })
    const { requests } = mockSlotSizes([
      ['A', [40, 40]],
      ['D', [40, 20]],
      ['E', [40, 20]],
    ])
    const raster = await rasterizeGlyphAtlas(document, requests.slice(0, 1), {
      padding: 2,
      appendable: 'headroom',
    })
    // A's 40×40, widened to two of it, with 40 rows of headroom: D ends A's row, E wraps.
    expect([raster.width, raster.height]).toEqual([80, 80])
    const base = cpuAtlas(raster)
    base.texture.generateMipmaps = true
    const target = base.texture as DataTexture & { mipmapsAutoUpdate: boolean }
    const mipmapsDuringCopies: boolean[] = []
    const [renderer, copy] = copyingRenderer()
    copy.mockImplementation(() => {
      mipmapsDuringCopies.push(target.mipmapsAutoUpdate)
    })
    const signal = new AbortController().signal
    const patched = await appendGlyphs(renderer, document, base, requests, {}, signal)
    const calls = copy.mock.calls
    expect(
      calls.map(([, , box, position]) => [
        box!.min.x,
        box!.min.y,
        box!.max.x,
        box!.max.y,
        position!.x,
        position!.y,
      ]),
    ).toEqual([
      [0, 0, 40, 20, 40, 0],
      [0, 20, 40, 40, 0, 40],
    ])
    // Only the last copy regenerates the mipmaps.
    expect(mipmapsDuringCopies).toEqual([false, true])
    expect(target.mipmapsAutoUpdate).toBe(true)
    const bytes = target.image.data as Uint8Array
    const patchedTexel = (index: number): boolean => {
      const x = index % 80
      const y = Math.floor(index / 80)
      return (x >= 40 && y < 20) || (x < 40 && y >= 40 && y < 60)
    }
    expect(bytes.every((byte, index) => byte === (patchedTexel(index) ? 255 : 0))).toBe(true)
    expect(appendCursors.get(patched!.glyphs)).toMatchObject({ x: 40, y: 40, rowHeight: 20 })

    // No copy: the patched bytes go up whole. A render target's texture has no bytes to send.
    const version = target.version
    bytes.fill(0)
    const stale = { copyTextureToTexture: undefined } as unknown as WebGPURenderer
    expect(await appendGlyphs(stale, document, base, requests, {}, signal)).not.toBeNull()
    expect(target.version).toBe(version + 1)
    expect(bytes.every((byte, index) => byte === (patchedTexel(index) ? 255 : 0))).toBe(true)
    const gpu = { ...base, texture: new Texture() }
    appendCursors.set(gpu.glyphs, appendCursors.get(base.glyphs)!)
    expect(await appendGlyphs(stale, document, gpu, requests, {}, signal)).toBeNull()

    // Direct WebGPU queue.writeTexture fast path avoids DataTexture copy roundtrips when available.
    bytes.fill(0)
    const copyDirect = vi.fn()
    const writeTexture = vi.fn()
    const generateMipmaps = vi.fn()
    const gpuTexture = {}
    const directRenderer = {
      copyTextureToTexture: copyDirect,
      backend: {
        get: (tex: unknown) => (tex === target ? { texture: gpuTexture } : undefined),
        generateMipmaps: (tex: Texture) => {
          generateMipmaps(tex)
        },
        device: { queue: { writeTexture } },
      },
    } as unknown as WebGPURenderer
    const directPatched = await appendGlyphs(directRenderer, document, base, requests, {}, signal)
    expect(directPatched).not.toBeNull()
    expect(copyDirect).not.toHaveBeenCalled()
    expect(writeTexture).toHaveBeenCalledTimes(2)
    expect(generateMipmaps).toHaveBeenCalledExactlyOnceWith(target)
    expect(bytes.every((byte, index) => byte === (patchedTexel(index) ? 255 : 0))).toBe(true)
  })

  /** What `DomSdf` passes for a layout, whose `large` text shows far over 2.5 times its bake. */
  const layout = (large: GlyphRequest[], small: GlyphRequest[] = []): LargeText => {
    const sized = (requests: GlyphRequest[], fontSize: number) =>
      requests.map((each) => ({ glyphKey: each.key, fontSize }) as GlyphLayout)
    return { glyphs: [...sized(large, 1000), ...sized(small, 16)], over: 2.5 }
  }

  /** One recording context per canvas, in the order the canvases were made. */
  function recordCanvases() {
    const recorded: {
      canvas: HTMLCanvasElement
      readBack: boolean | undefined
      /** The canvas size at its last text. */
      size: number[]
      text: string[]
      log: string[]
    }[] = []
    const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext')
    getContext.mockImplementation(function (
      this: HTMLCanvasElement,
      _kind: string,
      settings?: CanvasRenderingContext2DSettings,
    ) {
      const entry: (typeof recorded)[number] = {
        canvas: this,
        readBack: settings?.willReadFrequently,
        size: [],
        text: [],
        log: [],
      }
      recorded.push(entry)
      let matrix = [1, 0, 0, 1, 0, 0]
      const own = {
        ...(context as object),
        canvas: this,
        globalCompositeOperation: 'source-over',
        setTransform: (...values: number[]) => {
          matrix = values
        },
        fillText: (character: string, x: number, y: number) => {
          entry.size = [this.width, this.height]
          entry.text.push(character)
          entry.log.push(
            `${character} at ${matrix[0]! * x + matrix[4]!},${matrix[3]! * y + matrix[5]!}`,
          )
          context.fillText(character, x, y)
        },
        clearRect: (_x: number, _y: number, width: number, height: number) => {
          entry.log.push(`clear ${width}x${height}`)
        },
        // The scratch halved, or a part of it drawn into a slot.
        drawImage: (source: HTMLCanvasElement, ...box: number[]) => {
          const [x, y, w, h, toX, toY, toW, toH] = box
          const from = `canvas ${recorded.findIndex((each) => each.canvas === source)}`
          const copy = own.globalCompositeOperation === 'copy' ? 'copy of ' : ''
          entry.log.push(`${copy}${from}: ${w}x${h} at ${x},${y} to ${toW}x${toH} at ${toX},${toY}`)
        },
        getImageData: (_x: number, _y: number, width: number, height: number) => {
          entry.log.push(`read ${width}x${height}`)
          return { data: readPixels(width, height) }
        },
      }
      return own
    } as never)
    let readPixels = (width: number, height: number) => new Uint8ClampedArray(width * height * 4)
    return {
      recorded,
      getContext,
      read: (pixels: typeof readPixels) => {
        readPixels = pixels
      },
    }
  }

  it('draws magnified text larger on a scratch canvas and averages it into its slot', async () => {
    const { recorded } = recordCanvases()
    const { requests, sizes } = mockSlotSizes([
      ['A', [40, 48]],
      ['B', [30, 40]],
    ])
    const plain = await rasterizeGlyphAtlas(document, requests, {
      padding: 2,
      gpuUpload: true,
      large: layout([], requests),
    })
    const [main] = recorded.splice(0)
    // Text at normal sizes takes one canvas and no copies.
    expect(recorded).toHaveLength(0)
    expect(main!.log).toHaveLength(2)

    const atlas: RasterAtlas & MagnifiedRaster = await rasterizeGlyphAtlas(document, requests, {
      padding: 2,
      gpuUpload: true,
      large: layout([requests[0]!], [requests[1]!]),
    })
    const [bake, scratch, half, ...rest] = recorded
    expect(rest).toHaveLength(0)
    expect(bake!.text).toEqual(['B'])
    expect(bake!.log[1]).toBe(main!.log[1])
    // The same pen position in its slot, four times larger, then halved once and copied at half
    // its size.
    const slot = slotRects(atlas, sizes).find((each) => each.w === 40)!
    const [x, y] = main!.log[0]!.slice('A at '.length).split(',').map(Number)
    expect(scratch!.log).toEqual([`A at ${(x! - slot.x) * 4},${(y! - slot.y) * 4}`])
    expect(scratch!.size).toEqual([160, 192])
    expect(half!.log).toEqual(['copy of canvas 1: 160x192 at 0,0 to 80x96 at 0,0'])
    expect(bake!.log[0]).toBe(`canvas 2: 80x96 at 0,0 to 40x48 at ${slot.x},${slot.y}`)
    for (const { canvas, readBack } of [scratch!, half!]) {
      expect(readBack).toBe(bake!.readBack)
      expect([canvas.width, canvas.isConnected]).toEqual([0, false])
    }
    // Slots are those of the plain bake, and the CPU encoders learn which ones to refine.
    expect(atlas.glyphs).toEqual(plain.glyphs)
    expect(atlas.magnified!.glyphs.map((each) => each.request.character)).toEqual(['A'])
    expect('magnified' in plain).toBe(false)
  })

  it.each([
    [96, 4],
    [64, 8],
    [160, 4],
    [192, 2],
    // The sizes that a crowded atlas comes down to.
    [38, 16],
    [16, 32],
  ])(
    'draws magnified text of a %i px bake %i times larger, past 324 px',
    async (bakeSize, scale) => {
      const { requests } = mockSlotSizes([['A', [20, 20]]])
      expect(bakeSize * scale).toBeGreaterThan(324)
      for (const gpuUpload of [true, false]) {
        const { recorded } = recordCanvases()
        await rasterizeGlyphAtlas(document, requests, {
          padding: 2,
          bakeSize,
          gpuUpload,
          large: layout(requests),
        })
        const [bake, scratch, half] = recorded
        expect(scratch!.readBack).toBe(!gpuUpload)
        expect(scratch!.size).toEqual([20 * scale, 20 * scale])
        // Halved until the copy into the atlas is the last exact half.
        const halvings = Math.log2(scale) - 1
        expect(half!.log).toEqual(
          Array.from({ length: halvings }, (_, index) => {
            const from = 20 * (scale >> index)
            const to = from / 2
            return `copy of canvas ${index ? 2 : 1}: ${from}x${from} at 0,0 to ${to}x${to} at 0,0`
          }),
        )
        const from = halvings ? 2 : 1
        expect(bake!.log[0]).toBe(`canvas ${from}: 40x40 at 0,0 to 20x20 at 0,0`)
      }
    },
  )

  it('takes only the ink of magnified text onto the scratch canvas, side by side', async () => {
    const { recorded } = recordCanvases()
    // 40 by 34 and 20 by 24 texels of ink, 11 from the edges of their slots.
    const { requests } = mockSlotSizes([
      ['A', [46, 40]],
      ['B', [26, 30]],
    ])
    const atlas: RasterAtlas & MagnifiedRaster = await rasterizeGlyphAtlas(document, requests, {
      padding: 12,
      large: layout(requests),
    })
    const [a, b] = atlas.magnified!.glyphs
    expect([a!.width, a!.height, b!.width, b!.height]).toEqual([66, 60, 46, 50])
    const [bake, scratch, half] = recorded
    // Each with four texels around it.
    expect(scratch!.size).toEqual([(48 + 28) * 4, 42 * 4])
    expect(scratch!.log).toEqual([`A at ${4 * 4},${37 * 4}`, `B at ${(48 + 4) * 4},${27 * 4}`])
    // As high as the taller of the two.
    expect(half!.log).toEqual(['copy of canvas 1: 304x168 at 0,0 to 152x84 at 0,0'])
    expect(bake!.log.slice(0, 2)).toEqual([
      `canvas 2: 96x84 at 0,0 to 48x42 at ${a!.x + 9},${a!.y + 9}`,
      `canvas 2: 56x64 at 96,0 to 28x32 at ${b!.x + 9},${b!.y + 9}`,
    ])
  })

  it('magnifies the letters held ready for large text, not those of small text', async () => {
    const { recorded } = recordCanvases()
    const { requests } = mockSlotSizes([
      ['A', [40, 48]],
      ['B', [40, 40]],
      ['7', [40, 32]],
      ['8', [40, 24]],
    ])
    const [large, small, ready, other] = requests
    const body = { ...other!, key: 'body\u00008', font: { ...other!.font, key: 'body' } }
    const atlas: RasterAtlas & MagnifiedRaster = await rasterizeGlyphAtlas(
      document,
      [large!, small!, ready!, body],
      { padding: 2, large: layout([large!], [small!]) },
    )
    expect(recorded[0]!.text).toEqual(['B', '8'])
    expect(recorded[1]!.text).toEqual(['A', '7'])
    expect(atlas.magnified!.glyphs.map((each) => each.request.character)).toEqual(['A', '7'])
  })

  it('leaves small text plain beside SVG shapes, which load the same part', async () => {
    const { recorded } = recordCanvases()
    const { requests } = mockSlotSizes([['A', [40, 48]]])
    for (const method of ['save', 'beginPath', 'rect', 'clip', 'transform', 'restore']) {
      Object.assign(context, { [method]: vi.fn() })
    }
    const shape: GlyphRequest = {
      ...request,
      key: 'shape',
      character: '',
      shape: { paths: [], box: [1000, 1000], bounds: [0, 0, 100, 100] },
    }
    const atlas = await rasterizeGlyphAtlas(document, [...requests, shape], {
      large: layout([], requests),
    })
    expect(atlas.glyphs.has('shape')).toBe(true)
    expect(recorded.map((each) => each.text)).toEqual([['A']])
    expect('magnified' in atlas).toBe(false)
  })

  it.each([1, 2])('draws magnified text plainly when canvas %i is not to be had', async (index) => {
    const { recorded, getContext } = recordCanvases()
    const { requests } = mockSlotSizes([['A', [40, 48]]])
    const record = getContext.getMockImplementation()!
    for (let i = 0; i < index; i++) getContext.mockImplementationOnce(record)
    getContext.mockReturnValueOnce(null)
    const atlas: RasterAtlas & MagnifiedRaster = await rasterizeGlyphAtlas(document, requests, {
      large: layout(requests),
    })
    expect(getContext).toHaveBeenCalledTimes(3)
    expect(recorded.map((each) => each.text)).toEqual([['A'], []])
    expect('magnified' in atlas).toBe(false)
    expect(document.querySelector('canvas')).toBeNull()
  })

  it('loads the part that draws large text only when a bake leaves some text large', async () => {
    const large = layout([glyph('A')])
    expect(loadLargeText(undefined, 96)).toBeUndefined()
    expect(loadLargeText(large, 400)).toBeUndefined()
    expect(await loadLargeText(large, 399)).toHaveProperty('drawMagnified')
  })

  it('judges large text by the bake size that a crowded atlas comes down to', async () => {
    const { recorded } = recordCanvases()
    // Letters as large as their font: a smaller bake takes less room.
    measureText.mockImplementation(function (this: CanvasRenderingContext2D) {
      const size = Number.parseFloat(/[\d.]+px/.exec(this.font)![0])
      return {
        width: size,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: size,
        actualBoundingBoxAscent: size,
        actualBoundingBoxDescent: 0,
        fontBoundingBoxAscent: size,
        fontBoundingBoxDescent: 0,
      }
    })
    const font = { ...request.font, canvasFont: '600 96px sans-serif' }
    const requests = Array.from({ length: 40 }, (_, index) => ({
      ...glyph(String.fromCharCode(65 + index)),
      font,
    }))
    const [title, ...body] = requests
    const sized = (each: GlyphRequest, fontSize: number) =>
      ({ glyphKey: each.key, fontSize }) as GlyphLayout
    // 160 pixels are under 2.5 times a bake of 96, but over 2.5 times one of 38.
    const large = {
      glyphs: [sized(title!, 160), ...body.map((each) => sized(each, 40))],
      over: 2.5,
    }
    const roomy: RasterAtlas & MagnifiedRaster = await rasterizeGlyphAtlas(document, requests, {
      large,
    })
    expect(roomy.bakeSize).toBe(96)
    expect('magnified' in roomy).toBe(false)
    recorded.length = 0
    const crowded: RasterAtlas & MagnifiedRaster = await rasterizeGlyphAtlas(document, requests, {
      large,
      maxAtlasSize: 512,
    })
    expect(crowded.bakeSize).toBe(38)
    expect(crowded.magnified!.glyphs.map((each) => each.request.character)).toEqual(['A'])
    // The scratch, before the canvas of its halves.
    expect(recorded.at(-2)!.text).toEqual(['A'])
  })

  it('draws a lot of magnified text in short strips, on a GPU canvas in long ones', async () => {
    const letters = Array.from('ABCDEFGHIJKLMNOPQR漢字')
    const { requests } = mockSlotSizes(letters.map((letter) => [letter, [60, 40]]))
    const bake = async (gpuUpload: boolean) => {
      const { recorded } = recordCanvases()
      await rasterizeGlyphAtlas(document, requests, {
        padding: 2,
        gpuUpload,
        large: layout(requests),
      })
      const [atlas, scratch, half] = recorded
      return {
        atlas: atlas!.log.map((entry) => entry.split(' to ')[0]),
        size: scratch!.size,
        scratch: scratch!.log,
        halvings: half!.log,
      }
    }
    const software = await bake(false)
    // Two letters fit in 512 pixels.
    expect(software.size).toEqual([480, 160])
    expect(software.scratch.slice(0, 4)).toEqual([
      ...['A at 12,144', 'B at 252,144', 'clear 480x160'],
      'C at 12,144',
    ])
    expect(software.scratch.slice(-2)).toEqual(['字 at 12,144', '漢 at 252,144'])
    expect(software.halvings).toHaveLength(10)
    // The atlas takes its copies before the scratch changes.
    expect(software.atlas.slice(0, 4)).toEqual([
      ...['canvas 2: 120x80 at 0,0', 'canvas 2: 120x80 at 120,0', 'read 1x1'],
      'canvas 2: 120x80 at 0,0',
    ])
    // Seventeen fit in 4096, and nothing is read back from a GPU canvas.
    const gpu = await bake(true)
    expect(gpu.size).toEqual([4080, 160])
    expect(gpu.scratch[17]).toBe('clear 4080x160')
    expect(gpu.scratch).toHaveLength(20 + 1)
    // The last strip is short, and only its part of the canvas is halved.
    expect(gpu.halvings).toEqual([
      'copy of canvas 1: 4080x160 at 0,0 to 2040x80 at 0,0',
      'copy of canvas 1: 720x160 at 0,0 to 360x80 at 0,0',
    ])
    expect(gpu.atlas.filter((entry) => entry!.startsWith('read'))).toEqual([])
  })

  it('fills the width that the widest magnified slot needs', async () => {
    const { recorded } = recordCanvases()
    const letters = Array.from('BCDEFGHIJKLMNOP')
    const { requests } = mockSlotSizes([
      ['A', [900, 40]],
      ...letters.map((letter) => [letter, [60, 40]] as const),
    ])
    await rasterizeGlyphAtlas(document, requests, { padding: 2, large: layout(requests) })
    expect(recorded[1]!.size).toEqual([3600, 160])
    expect(recorded[1]!.log.filter((entry) => entry.startsWith('clear'))).toHaveLength(1)
  })

  const wall = (letters: number) => Array.from({ length: letters }, () => [60, 60] as const)
  it.each([
    // The widest canvas of a GPU, and the largest of an iPhone.
    ['a slot too wide for its bake', 48, [[3000, 40]], 4, 4],
    ['a slot too large for its bake', 96, [[2000, 600]], 2, 2],
    // 2^26 pixels hold 291 letters drawn 8 times larger.
    ['a wall of text in a small bake', 48, wall(400), 4, 8],
    ['less text in a small bake', 48, wall(200), 8, 8],
    ['the same text in a smaller bake', 24, wall(200), 8, 16],
    ['a wall of text in the default bake', 96, wall(1200), 4, 4],
    ['a wall of text in a large bake', 192, wall(4800), 2, 2],
  ] as const)('limits the pixels of %s', async (_, bakeSize, slots, software, gpu) => {
    const { requests } = mockSlotSizes(
      slots.map((size, index) => [String.fromCodePoint(0x4e00 + index), size]),
    )
    for (const gpuUpload of [false, true]) {
      const { recorded } = recordCanvases()
      await rasterizeGlyphAtlas(document, requests, {
        padding: 2,
        bakeSize,
        gpuUpload,
        maxAtlasSize: 8192,
        large: layout(requests),
      })
      const [width, height] = slots[0]
      const scale = gpuUpload ? gpu : software
      expect(recorded[1]!.size[1]).toBe(height * scale)
      expect(recorded[1]!.size[0]! % (width * scale)).toBe(0)
    }
  })

  it('frees the scratch canvas when magnified text fails or is superseded', async () => {
    const { recorded } = recordCanvases()
    const { requests } = mockSlotSizes([['A', [40, 48]]])
    fillText.mockImplementationOnce(() => {
      throw new Error('draw failed')
    })
    await expect(
      rasterizeGlyphAtlas(document, requests, { large: layout(requests) }),
    ).rejects.toThrow('draw failed')
    const two = mockSlotSizes([
      ['A', [40, 48]],
      ['B', [40, 48]],
    ]).requests
    const controller = new AbortController()
    fillText.mockImplementationOnce(() => {
      controller.abort(new Error('superseded'))
    })
    await expect(
      rasterizeGlyphAtlas(document, two, { large: layout(two), signal: controller.signal }),
    ).rejects.toThrow('superseded')
    expect(recorded).toHaveLength(6)
    for (const { canvas } of recorded) {
      expect([canvas.width, canvas.height, canvas.isConnected]).toEqual([0, 0, false])
    }
  })

  it('zeroes temporary raster canvas backing stores right after CPU readback and on error', async () => {
    Object.assign(context, {
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4).fill(255),
      })),
    })
    const { requests } = mockSlotSizes([
      ['A', [40, 40]],
      ['D', [40, 20]],
      ['E', [40, 20]],
    ])
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 1), {
        padding: 2,
        appendable: 'headroom',
      }),
    )

    const created: HTMLCanvasElement[] = []
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      created.push(this)
      return context
    } as never)

    const [renderer, copy] = copyingRenderer()
    let canvasSizeDuringCopy: [number, number] | null = null
    copy.mockImplementation(() => {
      const tempCanvas = created.at(-1)!
      canvasSizeDuringCopy = [tempCanvas.width, tempCanvas.height]
    })

    const signal = new AbortController().signal
    const patched = await appendGlyphs(renderer, document, base, requests.slice(0, 2), {}, signal)
    expect(patched).not.toBeNull()
    expect(created).toHaveLength(1)
    // Zeroed right after CPU readback, before texture copy finishes.
    expect(canvasSizeDuringCopy).toEqual([0, 0])
    expect(created[0]!.width).toBe(0)
    expect(created[0]!.height).toBe(0)
    expect(created[0]!.isConnected).toBe(false)

    // Aborting mid-draw also zeroes the temporary canvas in finally.
    const controller = new AbortController()
    fillText.mockImplementationOnce(() => {
      controller.abort(new DOMException('aborted patch', 'AbortError'))
    })
    await expect(
      appendGlyphs(renderer, document, base, requests, {}, controller.signal),
    ).rejects.toThrow('aborted patch')
    expect(created).toHaveLength(2)
    expect(created[1]!.width).toBe(0)
    expect(created[1]!.height).toBe(0)
    expect(created[1]!.isConnected).toBe(false)
  })

  it('reuses a native scratch canvas backing store across patches without zeroing it', async () => {
    Object.assign(context, {
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4).fill(255),
      })),
    })
    const { requests } = mockSlotSizes([
      ['A', [40, 40]],
      ['D', [40, 20]],
      ['E', [40, 20]],
    ])
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 1), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    const created: HTMLCanvasElement[] = []
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement) {
        created.push(this)
        return context
      },
    })
    const origToStringDesc = Object.getOwnPropertyDescriptor(Function.prototype, 'toString')!
    const origToString = origToStringDesc.value as (this: unknown) => string
    vi.spyOn(Function.prototype, 'toString').mockImplementation(function (this: unknown) {
      if (this === HTMLCanvasElement) return 'function HTMLCanvasElement() { [native code] }'
      return origToString.call(this)
    })

    const [renderer] = copyingRenderer()
    const signal = new AbortController().signal
    try {
      const first = await appendGlyphs(renderer, document, base, requests.slice(0, 2), {}, signal)
      expect(first).not.toBeNull()
      expect(created).toHaveLength(1)
      const scratch = created[0]!
      expect(scratch.width).toBe(64)
      expect(scratch.height).toBe(64)
      expect(scratch.isConnected).toBe(true)

      const second = await appendGlyphs(renderer, document, first!, requests, {}, signal)
      expect(second).not.toBeNull()
      expect(created).toHaveLength(2)
      expect(created[1]).toBe(scratch)
      expect(scratch.width).toBe(64)
      expect(scratch.height).toBe(64)
      scratch.remove()
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
    }
  })

  it.each([
    ['its own size', false],
    ['the larger size it keeps', true],
  ])('appends magnified text like a full bake on a canvas of %s', async (_size, kept) => {
    const { recorded, read, getContext } = recordCanvases()
    const spied = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')!
    if (kept) {
      // Native canvases stay between patches, in multiples of 64 pixels.
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        ...spied,
        value: function (this: HTMLCanvasElement, ...settings: Parameters<typeof getContext>) {
          return getContext.apply(this, settings)
        },
      })
      const described = Object.getOwnPropertyDescriptor(Function.prototype, 'toString')!.value as (
        this: unknown,
      ) => string
      vi.spyOn(Function.prototype, 'toString').mockImplementation(function (this: unknown) {
        return this === HTMLCanvasElement ? '[native code]' : described.call(this)
      })
      // With the fonts ready too, large text is all that the patch waits for.
      const none = () => [][Symbol.iterator]()
      const fonts = { status: 'loaded', load: none, check: none, [Symbol.iterator]: none }
      Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })
    }
    const { requests } = mockSlotSizes([
      ['A', [40, 40]],
      ['D', [40, 20]],
      ['E', [30, 20]],
    ])
    const base = cpuAtlas(
      await rasterizeGlyphAtlas(document, requests.slice(0, 1), {
        padding: 2,
        appendable: 'headroom',
      }),
    )
    recorded.length = 0
    // Half-covered ink with a slanted edge, so the refined field differs from the plain one.
    const ink = (width: number, height: number) => {
      const pixels = new Uint8ClampedArray(width * height * 4)
      for (let y = 4; y < height - 4; y++) {
        for (let x = 4; x < width - 4; x++) {
          pixels[(y * width + x) * 4 + 3] = Math.max(0, Math.min(255, (x - 8 - y / 3) * 200))
        }
      }
      return pixels
    }
    read(ink)
    const [renderer] = copyingRenderer()
    const signal = new AbortController().signal
    const large = layout([requests[1]!], [requests[2]!])
    const patched = await appendGlyphs(renderer, document, base, requests, {}, signal, large)
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', spied)
    if (kept) delete (document as { fonts?: unknown }).fonts
    expect(patched!.glyphs.size).toBe(3)
    const [patch, scratch] = recorded
    expect(patch!.size).toEqual(kept ? [64, 64] : [40, 40])
    expect(patch!.text).toEqual(['E'])
    expect(scratch!.text).toEqual(['D'])
    expect(patch!.log).toContain('canvas 2: 80x40 at 0,0 to 40x20 at 0,0')

    // D ends A's row and E starts the next: rows 0-19 and 20-39 of a 40 texel wide patch.
    const pixels = ink(40, 40)
    const field = encodeSdfFromRgba(pixels, 40, 40, 2)
    const plain = field.slice()
    refineContour(field, pixels, 40, 2, [{ x: 0, y: 0, width: 40, height: 20 }])
    expect(field).not.toEqual(plain)
    const bytes = (base.texture.image as { data: Uint8Array }).data
    for (let y = 0; y < 20; y++) {
      expect(bytes.slice(y * 80 + 40, y * 80 + 80)).toEqual(field.slice(y * 40, y * 40 + 40))
      expect(bytes.slice((y + 40) * 80, (y + 40) * 80 + 30)).toEqual(
        field.slice((y + 20) * 40, (y + 20) * 40 + 30),
      )
    }
    if (kept) patch!.canvas.remove()
    expect(document.querySelector('canvas')).toBeNull()
  })

  it('downscales mixed-atlas colour probes to 32px on non-mocked contexts and keeps full bakeSize for color-only', async () => {
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const draws: { text: string; font: string; fill: string }[] = []
    const clearCalls: [number, number, number, number][] = []
    let currentFont = ''
    let currentFill = ''
    const nativeLikeCtx = {
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      get font() {
        return currentFont
      },
      set font(value: string) {
        currentFont = value
      },
      get fillStyle() {
        return currentFill
      },
      set fillStyle(value: string) {
        currentFill = value
      },
      measureText: vi.fn(() => {
        const size = Number.parseFloat(/([\d.]+)px/.exec(currentFont)?.[1] ?? '96')
        return {
          width: size * 0.5,
          actualBoundingBoxLeft: 0,
          actualBoundingBoxRight: size * 0.5,
          actualBoundingBoxAscent: size * 0.8,
          actualBoundingBoxDescent: size * 0.2,
          fontBoundingBoxAscent: size * 0.8,
          fontBoundingBoxDescent: size * 0.2,
        }
      }),
      clearRect: vi.fn((x: number, y: number, w: number, h: number) => {
        clearCalls.push([x, y, w, h])
      }),
      fillText: vi.fn((text: string) => {
        draws.push({ text, font: currentFont, fill: currentFill })
      }),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        // Emoji (😀) is chromatic; copyright sign (©) follows fill.
        const ink = currentFill === '#000' ? 0 : 255
        const secondCol = Math.min(width - 1, Math.floor(width / 2) + 2)
        for (const row of new Set([Math.min(height - 1, 2), Math.max(0, height - 3)])) {
          if (draws.some((d) => d.text === '😀'))
            data.set([40, 120, 220, 255], (row * width + 2) * 4)
          if (draws.some((d) => d.text === '©'))
            data.set([ink, ink, ink, 255], (row * width + secondCol) * 4)
        }
        return { data }
      }),
    } as unknown as CanvasRenderingContext2D

    // Non-spy wrapper so `'mock' in getContext` is false.
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function () {
        return nativeLikeCtx
      },
    })
    try {
      const baseFont = { ...request.font, canvasFont: '600 96px sans-serif' }
      const textA: GlyphRequest = { ...request, font: baseFont, key: 'face\u0000A', character: 'A' }
      const sign: GlyphRequest = { ...request, font: baseFont, key: 'sign', character: '©' }
      const emoji: GlyphRequest = { ...request, font: baseFont, key: 'emoji', character: '😀' }

      const mixed = await rasterizeGlyphAtlas(document, [textA, sign, emoji], {
        bakeSize: 96,
        padding: 12,
      })
      const probeDraws = draws.filter((d) => d.font === '600 32px sans-serif')
      expect(probeDraws).toHaveLength(4) // 2 candidates x (#000 + #fff)
      expect(draws.filter((d) => d.text === 'A' && d.font === '600 96px sans-serif')).toHaveLength(
        1,
      )
      expect(draws.filter((d) => d.text === '😀' && d.font === '600 96px sans-serif')).toHaveLength(
        2,
      )
      expect(mixed.glyphs.get('sign')!.color).toBe(false)
      expect(mixed.glyphs.get('emoji')!.color).toBe(true)
      // Skipped initial #000 probe clearRect and resized main-canvas clearRect:
      // only #fff probe clearRect + band clearRect run.
      expect(clearCalls).toHaveLength(2)

      // Color-only atlas (`measured.length === tested.length`) stays at 96px and reuses scratch.
      draws.length = 0
      clearCalls.length = 0
      const colorOnly = await rasterizeGlyphAtlas(document, [emoji], {
        bakeSize: 96,
        padding: 12,
      })
      expect(draws.every((d) => d.font === '600 96px sans-serif')).toBe(true)
      expect(draws).toHaveLength(2)
      expect(colorOnly.glyphs.get('emoji')!.color).toBe(true)
      expect(clearCalls).toHaveLength(1)
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
    }
  })

  it('packs > 24 varied-width uniform-height glyphs tightly without overlap', async () => {
    const entries: [string, [number, number]][] = Array.from({ length: 30 }, (_, i) => [
      String.fromCharCode(0x4e00 + i),
      [12 + ((i * 7) % 28), 24],
    ])
    const { requests, sizes } = mockSlotSizes(entries)
    const atlas = await rasterizeGlyphAtlas(document, requests, {
      padding: 2,
      maxAtlasSize: 512,
    })
    expect(layoutProblems(atlas, sizes)).toEqual([])
    expect(atlas.width % 4).toBe(0)
    expect(atlas.height % 4).toBe(0)
    expect(atlas.width * atlas.height).toBeLessThanOrEqual(512 * 512)
  })

  it('finds tight row-targeted skyline widths on mixed-height English glyph sets', async () => {
    readsBlank()
    const entries: [string, [number, number]][] = [
      ['Q', [84, 118]],
      ['j', [48, 122]],
      ['g', [76, 118]],
      ['p', [76, 118]],
      ['q', [76, 118]],
      ['y', [72, 118]],
      ['A', [82, 102]],
      ['B', [76, 102]],
      ['C', [74, 104]],
      ['F', [68, 102]],
      ['G', [82, 104]],
      ['H', [82, 102]],
      ['K', [76, 102]],
      ['M', [98, 102]],
      ['O', [86, 104]],
      ['R', [76, 102]],
      ['S', [68, 104]],
      ['T', [68, 102]],
      ['V', [76, 102]],
      ['W', [106, 102]],
      ['b', [76, 104]],
      ['d', [76, 104]],
      ['f', [56, 104]],
      ['h', [76, 104]],
      ['k', [74, 104]],
      ['l', [48, 104]],
      ['t', [56, 96]],
      ['i', [48, 102]],
      ['0', [74, 102]],
      ['1', [64, 100]],
      ['2', [72, 100]],
      ['3', [72, 102]],
      ['4', [76, 100]],
      ['5', [72, 102]],
      ['6', [74, 102]],
      ['8', [74, 102]],
      ['9', [74, 102]],
      ['a', [72, 82]],
      ['c', [66, 82]],
      ['e', [72, 82]],
      ['m', [104, 80]],
      ['n', [76, 80]],
      ['o', [76, 82]],
      ['r', [60, 80]],
      ['s', [66, 82]],
      ['u', [76, 82]],
      ['v', [70, 80]],
      ['w', [92, 80]],
      ['x', [70, 80]],
      ['z', [66, 80]],
      [',', [44, 54]],
      ['.', [44, 42]],
    ]
    const { requests, sizes } = mockSlotSizes(entries)
    const atlas = await rasterizeGlyphAtlas(document, requests, {
      padding: 2,
      maxAtlasSize: 2048,
    })
    expect(layoutProblems(atlas, sizes)).toEqual([])
    expect(atlas.width * atlas.height).toBeLessThanOrEqual(390_000)
  })

  it('caches full-canvas RGBA on a mixed text+color CPU atlas so buildCpuSdfAtlas skips a second getImageData', async () => {
    const emoji: GlyphRequest = { ...request, key: 'emoji\u0000😀', character: '😀' }
    measureText.mockImplementation(() => ({
      width: 10,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 10,
      actualBoundingBoxAscent: 30,
      actualBoundingBoxDescent: 4,
      fontBoundingBoxAscent: 30,
      fontBoundingBoxDescent: 4,
    }))

    let canvasEl: HTMLCanvasElement | undefined
    let buf = new Uint8ClampedArray(0)
    const ensureSize = (w: number, h: number) => {
      if (buf.length !== w * h * 4) buf = new Uint8ClampedArray(w * h * 4)
    }
    const backingCtx = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '#fff',
      textRendering: 'auto',
      measureText,
      clearRect: vi.fn((x: number, y: number, w: number, h: number) => {
        ensureSize(canvasEl!.width, canvasEl!.height)
        for (let py = y; py < y + h; py++) {
          for (let px = x; px < x + w; px++) {
            const i = (py * canvasEl!.width + px) * 4
            buf[i] = buf[i + 1] = buf[i + 2] = buf[i + 3] = 0
          }
        }
      }),
      fillText: vi.fn((char: string, ox: number, by: number) => {
        ensureSize(canvasEl!.width, canvasEl!.height)
        const px = Math.max(0, Math.min(canvasEl!.width - 1, Math.round(ox)))
        const py = Math.max(0, Math.min(canvasEl!.height - 1, Math.round(by - 10)))
        const i = (py * canvasEl!.width + px) * 4
        if (char === '😀') {
          buf[i] = 240
          buf[i + 1] = 180
          buf[i + 2] = 40
          buf[i + 3] = 255
        } else {
          buf[i] = buf[i + 1] = buf[i + 2] = 96
          buf[i + 3] = 255
        }
      }),
      getImageData: vi.fn((x: number, y: number, w: number, h: number) => {
        ensureSize(canvasEl!.width, canvasEl!.height)
        const out = new Uint8ClampedArray(w * h * 4)
        for (let py = 0; py < h; py++) {
          const srcStart = ((y + py) * canvasEl!.width + x) * 4
          out.set(buf.subarray(srcStart, srcStart + w * 4), py * w * 4)
        }
        return { data: out }
      }),
    } as unknown as CanvasRenderingContext2D

    const bindCanvas = (target: HTMLCanvasElement) => {
      canvasEl = target
      return backingCtx
    }
    const ctxSpy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      return bindCanvas(this)
    } as never)
    try {
      const raster = await rasterizeGlyphAtlas(document, [glyph('A'), emoji], { padding: 4 })
      expect(raster.colorBand).toBeDefined()
      expect(raster.colorBand!.top).toBeGreaterThan(0)
      const calls = (backingCtx.getImageData as ReturnType<typeof vi.fn>).mock.calls
      expect(calls).toHaveLength(4)
      expect(calls.at(-1)).toEqual([0, 0, raster.width, raster.height])

      const sdf = await buildCpuSdfAtlas(raster, { cpuWorker: false })
      expect((backingCtx.getImageData as ReturnType<typeof vi.fn>).mock.calls).toHaveLength(4)
      const sdfData = (sdf.texture as DataTexture).image.data as Uint8Array
      expect(sdfData.some((v) => v > 128)).toBe(true)
      sdf.dispose()
    } finally {
      ctxSpy.mockRestore()
    }
  })

  it('defers GPU color bleed only when the color band has at least 131_072 pixels', async () => {
    const emoji: GlyphRequest = { ...request, key: 'emoji\u0000😀', character: '😀' }
    const runBand = async (slotWidth: number, slotHeight: number) => {
      measureText.mockImplementation(() => ({
        width: slotWidth,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: slotWidth,
        actualBoundingBoxAscent: slotHeight,
        actualBoundingBoxDescent: 0,
        fontBoundingBoxAscent: slotHeight,
        fontBoundingBoxDescent: 0,
      }))
      Object.assign(context, {
        getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => {
          const data = new Uint8ClampedArray(width * height * 4)
          data.set([40, 120, 220, 255], (2 * width + 2) * 4)
          return { data }
        }),
      })
      return rasterizeGlyphAtlas(document, [emoji], { padding: 12, deferColorBleed: true })
    }

    // Below 131,072 px: runs CPU bleed immediately and registers no deferred entry.
    const small = await runBand(380, 128)
    const smallBand = small.colorBand!
    expect(small.width * smallBand.height).toBeLessThan(131_072)
    expect(peekDeferredColorBleed(smallBand.data)).toBeUndefined()
    // Neighbor pixel (2, 3) received dilated RGB from pixel (2, 2).
    expect([...smallBand.data.slice((2 * small.width + 3) * 4, (2 * small.width + 4) * 4)]).toEqual(
      [40, 120, 220, 255],
    )

    // At/above 131,072 px: defers bleed to GPU and leaves neighbor pixels undilated.
    const large = await runBand(500, 260)
    const largeBand = large.colorBand!
    expect(large.width * largeBand.height).toBeGreaterThanOrEqual(131_072)
    const deferred = takeDeferredColorBleed(largeBand.data)
    expect(deferred).toBeDefined()
    expect([...largeBand.data.slice((2 * large.width + 3) * 4, (2 * large.width + 4) * 4)]).toEqual(
      [0, 0, 0, 0],
    )
  })

  it('allocates colour-band headroom and incrementally appends colour glyphs into colorLayer', async () => {
    const emoji1: GlyphRequest = { ...request, key: 'emoji\u0000😀', character: '😀' }
    const emoji2: GlyphRequest = { ...request, key: 'emoji\u0000🔥', character: '🔥' }
    measureText.mockImplementation(() => ({
      width: 24,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 24,
      actualBoundingBoxAscent: 24,
      actualBoundingBoxDescent: 0,
      fontBoundingBoxAscent: 24,
      fontBoundingBoxDescent: 0,
    }))
    let currentFill = ''
    Object.defineProperty(context, 'fillStyle', {
      configurable: true,
      get: () => currentFill,
      set: (value: string) => {
        currentFill = value
      },
    })
    const drawn: { x: number; y: number }[] = []
    Object.assign(context, {
      clearRect: vi.fn(() => {
        drawn.length = 0
      }),
      fillText: vi.fn((_text: string, x: number, y: number) => {
        drawn.push({ x: Math.round(x), y: Math.round(y) - 4 })
      }),
      getImageData: vi.fn((x: number, y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const pt of drawn) {
          const lx = pt.x - x
          const ly = pt.y - y
          if (lx >= 0 && lx < width && ly >= 0 && ly < height) {
            data.set([240, 110, 20, 255], (ly * width + lx) * 4)
          }
        }
        return { data }
      }),
    })
    const raster = await rasterizeGlyphAtlas(document, [glyph('A'), emoji1], {
      padding: 4,
      appendable: 'headroom',
    })
    const cursor = appendCursors.get(raster.glyphs)
    expect(cursor?.band).toBeDefined()
    expect(cursor!.band!.bottom).toBeGreaterThan(cursor!.band!.top)

    const [renderer, copied] = copyingRenderer()
    ;(renderer as unknown as { getMaxAnisotropy: () => number }).getMaxAnisotropy = () => 1
    const base = await buildSdfAtlas(renderer, raster, { mode: 'cpu', cpuWorker: false })
    expect(base.colorLayer).toBeDefined()
    const signal = new AbortController().signal
    const appended = await appendGlyphs(
      renderer,
      document,
      base,
      [glyph('A'), emoji1, emoji2],
      {},
      signal,
    )
    expect(appended).not.toBeNull()
    expect(appended!.texture).toBe(base.texture)
    expect(appended!.colorLayer).toBe(base.colorLayer)
    expect(appended!.glyphs.get(emoji2.key)?.color).toBe(true)
    expect(appendCursors.get(appended!.glyphs)?.band).toBeDefined()
    expect(copied).toHaveBeenCalledTimes(2) // SDF patch + color-band DataTexture patch
    base.dispose()
  })

  it('defaults willReadFrequently to false on unmocked WebGPU canvases unless gpuUpload is false', async () => {
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const navGpuDesc = Object.getOwnPropertyDescriptor(navigator, 'gpu')
    const flags: boolean[] = []
    const nativeCtx = {
      font: context.font,
      fontKerning: context.fontKerning,
      fontStretch: context.fontStretch,
      fontVariantCaps: context.fontVariantCaps,
      textAlign: context.textAlign,
      textBaseline: context.textBaseline,
      measureText,
      clearRect: vi.fn(),
      fillText: vi.fn(),
      getImageData: (_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      }),
    } as unknown as CanvasRenderingContext2D

    Object.defineProperty(navigator, 'gpu', { configurable: true, value: {} })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (_type: string, opts?: CanvasRenderingContext2DSettings) {
        flags.push(opts?.willReadFrequently === true)
        return nativeCtx
      },
    })
    try {
      await rasterizeGlyphAtlas(document, [glyph('A')], { padding: 4 })
      await rasterizeGlyphAtlas(document, [glyph('A')], { padding: 4, gpuUpload: false })
      await rasterizeGlyphAtlas(
        document,
        [glyph('A'), { ...request, key: 'emoji', character: '😀' }],
        {
          padding: 4,
          gpuUpload: false,
        },
      )
      expect(flags).toEqual([false, true, true])
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
      if (navGpuDesc) Object.defineProperty(navigator, 'gpu', navGpuDesc)
      else delete (navigator as unknown as { gpu?: unknown }).gpu
    }
  })

  it('copies full-res emoji probe buffers instead of redrawing the colour band in GPU mode', async () => {
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const navGpuDesc = Object.getOwnPropertyDescriptor(navigator, 'gpu')
    const imageDataDesc = Object.getOwnPropertyDescriptor(globalThis, 'ImageData')
    const draws: string[] = []
    let putCalls = 0
    let getCalls = 0
    let fill = ''
    const mkCtx = () =>
      ({
        font: context.font,
        fontKerning: context.fontKerning,
        fontStretch: context.fontStretch,
        fontVariantCaps: context.fontVariantCaps,
        textAlign: context.textAlign,
        textBaseline: context.textBaseline,
        get fillStyle() {
          return fill
        },
        set fillStyle(v: string) {
          fill = v
        },
        measureText,
        clearRect: vi.fn(),
        drawImage: vi.fn(),
        putImageData: vi.fn(() => {
          putCalls++
        }),
        fillText: function (text: string) {
          draws.push(text)
        },
        getImageData: function (_x: number, _y: number, w: number, h: number) {
          getCalls++
          const data = new Uint8ClampedArray(w * h * 4)
          data.set([40, 120, 220, 255], (Math.min(h - 1, 2) * w + 2) * 4)
          return { data }
        },
      }) as unknown as CanvasRenderingContext2D

    Object.defineProperty(navigator, 'gpu', { configurable: true, value: {} })
    Object.defineProperty(globalThis, 'ImageData', {
      configurable: true,
      writable: true,
      value: class FakeImageData {
        constructor(
          public data: Uint8ClampedArray,
          public width: number,
          public height: number,
        ) {}
      },
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function () {
        return mkCtx()
      },
    })
    try {
      const emoji = { ...request, key: 'emoji', character: '😀' }
      const atlas = await rasterizeGlyphAtlas(document, [glyph('A'), emoji], {
        bakeSize: 96,
        padding: 4,
      })
      expect(atlas.glyphs.get('emoji')!.color).toBe(true)
      expect(draws.filter((t) => t === '😀')).toHaveLength(2)
      expect(getCalls).toBe(2)
      expect(putCalls).toBe(1)
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
      if (navGpuDesc) Object.defineProperty(navigator, 'gpu', navGpuDesc)
      else delete (navigator as unknown as { gpu?: unknown }).gpu
      if (imageDataDesc) Object.defineProperty(globalThis, 'ImageData', imageDataDesc)
      else delete (globalThis as unknown as { ImageData?: unknown }).ImageData
    }
  })

  it('groups measureGlyph calls by font key when requests.length > 4', async () => {
    const fontA = request.font
    const fontB = { ...request.font, key: 'face-bold', canvasFont: '700 32px serif', weight: '700' }
    const requests: GlyphRequest[] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'].map((ch, i) => {
      const font = i % 2 === 0 ? fontA : fontB
      return { ...request, key: `${font.key}\u0000${ch}`, character: ch, font }
    })
    let fontValue = ''
    const fontWrites: string[] = []
    Object.defineProperty(context, 'font', {
      configurable: true,
      get: () => fontValue,
      set: (value: string) => {
        fontValue = value
        fontWrites.push(value)
      },
    })
    const atlas = await rasterizeGlyphAtlas(document, requests, { padding: 4 })
    // 2 font writes during grouped measurement + 2 font writes during grouped drawing = 4 total.
    expect(fontWrites).toHaveLength(4)
    expect(atlas.glyphs.size).toBe(8)
  })

  it('skips color-band putImageData/drawImage and reads only bandTop rows in CPU mode on WebGPU canvases', async () => {
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const navGpuDesc = Object.getOwnPropertyDescriptor(navigator, 'gpu')
    const imageDataDesc = Object.getOwnPropertyDescriptor(globalThis, 'ImageData')
    let putCalls = 0
    let drawCalls = 0
    const wrfFlags: boolean[] = []
    let mainReads: [number, number, number, number][] = []
    let fill = ''
    let drewText = false
    const mkCtx = () =>
      ({
        font: context.font,
        fontKerning: context.fontKerning,
        fontStretch: context.fontStretch,
        fontVariantCaps: context.fontVariantCaps,
        textAlign: context.textAlign,
        textBaseline: context.textBaseline,
        get fillStyle() {
          return fill
        },
        set fillStyle(v: string) {
          fill = v
        },
        measureText,
        clearRect: vi.fn(),
        drawImage: vi.fn(() => {
          drawCalls++
        }),
        putImageData: vi.fn(() => {
          putCalls++
        }),
        fillText: vi.fn((text: string) => {
          if (text === 'A') drewText = true
        }),
        getImageData: function (x: number, y: number, w: number, h: number) {
          const data = new Uint8ClampedArray(w * h * 4)
          if (drewText) {
            mainReads.push([x, y, w, h])
            data[3] = 200
          } else {
            data.set([40, 120, 220, 255], (Math.min(h - 1, 2) * w + 2) * 4)
          }
          return { data }
        },
      }) as unknown as CanvasRenderingContext2D

    Object.defineProperty(navigator, 'gpu', { configurable: true, value: {} })
    Object.defineProperty(globalThis, 'ImageData', {
      configurable: true,
      writable: true,
      value: class FakeImageData {
        constructor(
          public data: Uint8ClampedArray,
          public width: number,
          public height: number,
        ) {}
      },
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (_type: string, opts?: CanvasRenderingContext2DSettings) {
        wrfFlags.push(opts?.willReadFrequently === true)
        return mkCtx()
      },
    })
    try {
      const emoji = { ...request, key: 'emoji', character: '😀' }
      const atlas = await rasterizeGlyphAtlas(document, [glyph('A'), emoji], {
        bakeSize: 96,
        padding: 4,
        gpuUpload: false,
      })
      const bandTop = atlas.colorBand!.top
      expect(bandTop).toBeGreaterThan(0)
      expect(bandTop).toBeLessThan(atlas.height)
      expect(atlas.glyphs.get('emoji')!.color).toBe(true)
      expect(wrfFlags).toEqual([true])
      expect(putCalls).toBe(0)
      expect(drawCalls).toBe(0)
      expect(mainReads).toEqual([[0, 0, atlas.width, bandTop]])

      const slices = takeRasterSlices(atlas.canvas)
      expect(slices).toBeDefined()
      expect(slices!.top.byteLength).toBe(atlas.width * bandTop * 4)
      expect(slices!.bottom.byteLength).toBe(atlas.width * (atlas.height - bandTop) * 4)
      expect(slices!.top[3]).toBe(200)
      const sliceOffset = 2 * atlas.width * 4 + 2 * 4
      expect(slices!.bottom[sliceOffset]).toBe(40)
      expect(slices!.bottom[sliceOffset + 3]).toBe(255)
      expect(takeRasterSlices(atlas.canvas)).toBeUndefined()

      drewText = false
      mainReads = []
      const atlas2 = await rasterizeGlyphAtlas(document, [glyph('A'), emoji], {
        bakeSize: 96,
        padding: 4,
        gpuUpload: false,
      })
      const bandTop2 = atlas2.colorBand!.top
      const cached = takeRasterRgba(atlas2.canvas)
      expect(cached).toBeDefined()
      expect(cached!.byteLength).toBe(atlas2.width * atlas2.height * 4)
      expect(cached![3]).toBe(200)
      const bandPxOffset = (bandTop2 + 2) * atlas2.width * 4 + 2 * 4
      expect(cached![bandPxOffset]).toBe(40)
      expect(cached![bandPxOffset + 3]).toBe(255)
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
      if (navGpuDesc) Object.defineProperty(navigator, 'gpu', navGpuDesc)
      else delete (navigator as unknown as { gpu?: unknown }).gpu
      if (imageDataDesc) Object.defineProperty(globalThis, 'ImageData', imageDataDesc)
      else delete (globalThis as unknown as { ImageData?: unknown }).ImageData
    }
  })

  it('consumes document-remembered confirmed color keys when previousAtlas is omitted', async () => {
    const emoji = { ...request, key: 'face\u0000😀', character: '😀' }
    const drawn: { x: number; y: number }[] = []
    Object.assign(context, {
      clearRect: vi.fn(() => {
        drawn.length = 0
      }),
      fillText: vi.fn((_text: string, x: number, y: number) => {
        drawn.push({ x: Math.round(x), y: Math.round(y) - 4 })
      }),
      getImageData: vi.fn((x: number, y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const pt of drawn) {
          const lx = pt.x - x
          const ly = pt.y - y
          if (lx >= 0 && lx < width && ly >= 0 && ly < height) {
            data.set([240, 110, 20, 255], (ly * width + lx) * 4)
          }
        }
        return { data }
      }),
    })
    rememberConfirmedColorKeys(document, [emoji.key])
    const atlas = await rasterizeGlyphAtlas(document, [emoji], { padding: 4 })
    expect(atlas.glyphs.get(emoji.key)!.color).toBe(true)
    expect(takeConfirmedColorKeys(document)).toBeUndefined()
  })

  it('skips redundant context.font writes when distinct FontStyleSnapshot objects share identical canvasFont', () => {
    const fontWrites: string[] = []
    let fontValue = ''
    let kerningWrites = 0
    let stretchWrites = 0
    let variantWrites = 0
    const ctx = {
      textAlign: 'start',
      get font() {
        return fontValue
      },
      set font(value: string) {
        fontValue = value
        fontWrites.push(value)
      },
      get fontKerning() {
        return 'auto'
      },
      set fontKerning(_value: string) {
        kerningWrites++
      },
      get fontStretch() {
        return 'normal'
      },
      set fontStretch(_value: string) {
        stretchWrites++
      },
      get fontVariantCaps() {
        return 'normal'
      },
      set fontVariantCaps(_value: string) {
        variantWrites++
      },
    } as unknown as CanvasRenderingContext2D

    const base = { ...request.font, stretch: 'normal' }
    const font1 = { ...base, key: 'f1' }
    const font2 = { ...base, key: 'f2' }
    const font3 = { ...base, key: 'f3', canvasFont: '700 32px sans-serif' }

    const prev1 = setFontContext(ctx, { ...request, font: font1 }, undefined, null)
    const prev2 = setFontContext(ctx, { ...request, font: font2 }, undefined, prev1)
    setFontContext(ctx, { ...request, font: font3 }, undefined, prev2)

    expect(fontWrites).toEqual([font1.canvasFont, font3.canvasFont])
    expect(kerningWrites).toBe(0)
    expect(stretchWrites).toBe(0)
    expect(variantWrites).toBe(0)
  })

  it('prewarms the optional colour-glyph module via prewarmColorGlyphs()', async () => {
    await expect(prewarmColorGlyphs()).resolves.toBeUndefined()
  })

  it('packs mixed-height 65-glyph sets tightly without exceeding the atlas width limit', async () => {
    const entries: [string, [number, number]][] = []
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-.:'
    for (const ch of chars) {
      const isUpper = ch >= 'A' && ch <= 'Z'
      const isDesc = 'gjpqy'.includes(ch)
      const isNarrow = 'ijlI1.:-'.includes(ch)
      const isWide = 'mwMW'.includes(ch)
      const w = isNarrow ? 48 : isWide ? 104 : isUpper ? 84 : 74
      const h = isDesc ? 118 : isUpper || 'bdfhklt0123456789'.includes(ch) ? 102 : 82
      entries.push([ch, [w, h]])
    }
    const { requests, sizes } = mockSlotSizes(entries)
    const rawArea = entries.reduce((sum, [, [w, h]]) => sum + w * h, 0)
    const atlas = await rasterizeGlyphAtlas(document, requests, {
      padding: 2,
      maxAtlasSize: 2048,
    })
    expect(layoutProblems(atlas, sizes)).toEqual([])
    expect(atlas.width).toBeLessThanOrEqual(2048)
    expect(atlas.height).toBeLessThanOrEqual(2048)
    expect(atlas.width * atlas.height).toBeLessThanOrEqual(Math.ceil(rawArea * 1.05))
  })

  it('pre-sizes the bake canvas before calling getContext when shared measurement is active', async () => {
    const view = document.defaultView as Window & {
      OffscreenCanvas?: unknown
      CanvasRenderingContext2D?: unknown
    }
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const offscreenDesc = Object.getOwnPropertyDescriptor(view, 'OffscreenCanvas')
    const ctx2dDesc = Object.getOwnPropertyDescriptor(view, 'CanvasRenderingContext2D')
    const fontsDesc = Object.getOwnPropertyDescriptor(document, 'fonts')
    const getContextSizes: [number, number][] = []
    const nativeCtx = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '#fff',
      textRendering: 'auto',
      measureText: vi.fn(() => ({
        width: 40,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 40,
        actualBoundingBoxAscent: 60,
        actualBoundingBoxDescent: 10,
        fontBoundingBoxAscent: 60,
        fontBoundingBoxDescent: 10,
      })),
      clearRect: vi.fn(),
      fillText: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      })),
    }
    class FakeOffscreenCanvas {
      getContext() {
        return nativeCtx
      }
    }
    Object.defineProperty(view, 'CanvasRenderingContext2D', {
      configurable: true,
      writable: true,
      value: true,
    })
    Object.defineProperty(view, 'OffscreenCanvas', {
      configurable: true,
      writable: true,
      value: FakeOffscreenCanvas,
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: {
        status: 'loaded',
        load: () => Promise.resolve([]),
        check: () => true,
        [Symbol.iterator]: () => [][Symbol.iterator](),
      },
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement) {
        getContextSizes.push([this.width, this.height])
        return nativeCtx
      },
    })
    const origToStringDesc = Object.getOwnPropertyDescriptor(Function.prototype, 'toString')!
    const origToString = origToStringDesc.value as (this: unknown) => string
    vi.spyOn(Function.prototype, 'toString').mockImplementation(function (this: unknown) {
      if (this === HTMLCanvasElement) return 'function HTMLCanvasElement() { [native code] }'
      if (this === FakeOffscreenCanvas) return 'function OffscreenCanvas() { [native code] }'
      return origToString.call(this)
    })
    try {
      const atlas = await rasterizeGlyphAtlas(document, [request], { padding: 12 })
      expect(getContextSizes).toEqual([[atlas.width, atlas.height]])
      expect(atlas.width).toBeGreaterThan(1)
      expect(atlas.height).toBeGreaterThan(1)
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
      if (offscreenDesc) Object.defineProperty(view, 'OffscreenCanvas', offscreenDesc)
      else delete view.OffscreenCanvas
      if (ctx2dDesc) Object.defineProperty(view, 'CanvasRenderingContext2D', ctx2dDesc)
      else delete view.CanvasRenderingContext2D
      if (fontsDesc) Object.defineProperty(document, 'fonts', fontsDesc)
      else delete (document as unknown as { fonts?: unknown }).fonts
    }
  })

  it('encodeGustavsonSdfPatch matches jfaWgslCore Scharr/Sobel + Gustavson separable EDT', () => {
    const w = 48
    const h = 56
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let y = 12; y < h - 12; y++) {
      for (let x = 12; x < w - 12; x++) {
        const dRing = Math.abs(Math.hypot(x - 24, (y - 28) / 1.2) - 10) - 2.5
        const dStem = Math.max(Math.abs(x - 16) - 1.1, Math.abs(y - 28) - 14)
        const d = Math.min(dRing, dStem)
        rgba[(y * w + x) * 4 + 3] = Math.max(0, Math.min(255, Math.round((0.5 - d) * 255)))
      }
    }

    // Reference matching `jfaWgslCore.ts` (`mkSeed` + horizontal/vertical scan + `ed`).
    const refEncode = (pxRange: number): Uint8Array => {
      const r = Math.max(1, Math.min(7, Math.ceil(pxRange * 0.5) + 1))
      const NO = 0x7fff
      const ra = (x: number, y: number) =>
        rgba[(Math.max(0, Math.min(h - 1, y)) * w + Math.max(0, Math.min(w - 1, x))) * 4 + 3]!
      const sx = new Int16Array(w * h).fill(NO)
      const sy = new Int16Array(w * h)
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const u = ra(x, y)
          if (!u) continue
          const n0 = ra(x - 1, y - 1)
          const n1 = ra(x, y - 1)
          const n2 = ra(x + 1, y - 1)
          const n3 = ra(x - 1, y)
          const n5 = ra(x + 1, y)
          const n6 = ra(x - 1, y + 1)
          const n7 = ra(x, y + 1)
          const n8 = ra(x + 1, y + 1)
          const ins = u >= 128
          const h0 = (n0 & n1 & n2 & n3 & n5 & n6 & n7 & n8 & 128) === 0
          const h1 = ((n0 | n1 | n2 | n3 | n5 | n6 | n7 | n8) & 128) !== 0
          if (ins ? !h0 : !h1) continue
          const aa =
            (((n0 + 1) |
              (n1 + 1) |
              (n2 + 1) |
              (n3 + 1) |
              (n5 + 1) |
              (n6 + 1) |
              (n7 + 1) |
              (n8 + 1)) &
              0xfe) !==
            0
          const f32 = Math.fround
          const wround = (v: number): number => {
            const n = Math.floor(v)
            const d = v - n
            return d > 0.5 ? n + 1 : d < 0.5 ? n : (n & 1) === 0 ? n : n + 1
          }
          const gx = f32(f32(n2 - n0 + n8 - n6) + f32(f32(1.41421356) * f32(n5 - n3)))
          const gy = f32(f32(n6 - n0 + n8 - n2) + f32(f32(1.41421356) * f32(n7 - n1)))
          const l = f32(Math.sqrt(f32(f32(gx * gx) + f32(gy * gy))))
          if (u === 255) {
            if (aa) continue
            const s = l < f32(1e-6) ? 0 : f32(f32(-64) / l)
            sx[y * w + x] = wround(f32(gx * s))
            sy[y * w + x] = wround(f32(gy * s))
          } else if (l >= f32(102)) {
            let ax = f32(Math.abs(gx) / l)
            let ay = f32(Math.abs(gy) / l)
            if (ax < ay) [ax, ay] = [ay, ax]
            const a = f32(f32(u) / f32(255))
            const a1 = f32(f32(0.5 * ay) / ax)
            const g =
              a < a1
                ? f32(
                    f32(0.5 * f32(ax + ay)) -
                      f32(Math.sqrt(Math.max(0, f32(f32(2 * ax) * f32(ay * a))))),
                  )
                : a < f32(1 - a1)
                  ? f32(f32(0.5 - a) * ax)
                  : f32(
                      f32(-0.5 * f32(ax + ay)) +
                        f32(Math.sqrt(Math.max(0, f32(f32(2 * ax) * f32(ay * f32(1 - a)))))),
                    )
            const s = f32(f32(g * 128) / l)
            sx[y * w + x] = wround(f32(gx * s))
            sy[y * w + x] = wround(f32(gy * s))
          } else if (ins && !aa) {
            sx[y * w + x] = 0
            sy[y * w + x] = 0
          }
        }
      }
      const hx = new Int16Array(w * h).fill(NO)
      const hy = new Int16Array(w * h)
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          let bd = 0x7fffffff
          let bx = NO
          let by = 0
          for (let dx = -r; dx <= r; dx++) {
            const nx = x + dx
            if (nx < 0 || nx >= w || sx[y * w + nx] === NO) continue
            const vx = sx[y * w + nx]! + dx * 128
            const vy = sy[y * w + nx]!
            const d2 = vx * vx + vy * vy
            if (d2 < bd) {
              bd = d2
              bx = vx
              by = vy
            }
          }
          hx[y * w + x] = bx
          hy[y * w + x] = by
        }
      }
      const out = new Uint8Array(w * h)
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const ins = ra(x, y) >= 128
          let bd = 0x7fffffff
          for (let dy = -r; dy <= r; dy++) {
            const ny = y + dy
            if (ny < 0 || ny >= h || hx[ny * w + x] === NO) continue
            const vx = hx[ny * w + x]!
            const vy = hy[ny * w + x]! + dy * 128
            const d2 = vx * vx + vy * vy
            if (d2 < bd) bd = d2
          }
          if (bd === 0x7fffffff) {
            out[y * w + x] = ins ? 255 : 0
          } else {
            const f32 = Math.fround
            const inv = f32(0.0078125 / pxRange)
            const f = Math.max(
              0,
              Math.min(1, f32(f32(f32(Math.sqrt(f32(bd))) * (ins ? inv : -inv)) + 0.5)),
            )
            out[y * w + x] = Math.trunc(f32(f32(f * 255) + 0.5))
          }
        }
      }
      return out
    }

    for (const pxRange of [4, 8, 12]) {
      const ref = refEncode(pxRange)
      const got = encodeGustavsonSdfPatch(rgba, w, h, pxRange)
      expect(got).not.toBeNull()
      let maxDiff = 0
      for (let i = 0; i < ref.length; i++) {
        const d = Math.abs(ref[i]! - got![i]!)
        if (d > maxDiff) maxDiff = d
      }
      expect(maxDiff).toBe(0)
    }

    // All-blank and all-opaque edge cases.
    const blank = encodeGustavsonSdfPatch(new Uint8ClampedArray(16 * 16 * 4), 16, 16, 12)
    expect(blank).not.toBeNull()
    expect(blank!.every((b) => b === 0)).toBe(true)
    const solidRgba = new Uint8ClampedArray(16 * 16 * 4)
    for (let i = 3; i < solidRgba.length; i += 4) solidRgba[i] = 255
    const solid = encodeGustavsonSdfPatch(solidRgba, 16, 16, 12)
    expect(solid).not.toBeNull()
    expect(solid!.every((b) => b === 255)).toBe(true)

    // WebAssembly unavailable or CSP-blocked falls back cleanly by returning null.
    vi.stubGlobal('WebAssembly', undefined)
    try {
      expect(encodeGustavsonSdfPatch(rgba, w, h, 12)).toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('returns null from encodeGustavsonSdfPatch when WebAssembly compilation is CSP-blocked', async () => {
    vi.resetModules()
    const OriginalWebAssembly = globalThis.WebAssembly
    vi.stubGlobal('WebAssembly', {
      ...OriginalWebAssembly,
      Module: vi.fn(function () {
        throw new Error('CompileError: CSP wasm-unsafe-eval blocked')
      }),
    })
    try {
      const mod = await import('../src/atlas/appendAtlas.js')
      const rgba = new Uint8ClampedArray(8 * 8 * 4)
      expect(mod.encodeGustavsonSdfPatch(rgba, 8, 8, 12)).toBeNull()
      // Second call uses cached failure without throwing.
      expect(mod.encodeGustavsonSdfPatch(rgba, 8, 8, 12)).toBeNull()
    } finally {
      vi.unstubAllGlobals()
      vi.resetModules()
    }
  })

  it('routes small monochrome GPU appends through queue.writeTexture and falls back when mipmapped or failing', async () => {
    const view = document.defaultView as Window & {
      OffscreenCanvas?: unknown
      CanvasRenderingContext2D?: unknown
    }
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const offscreenDesc = Object.getOwnPropertyDescriptor(view, 'OffscreenCanvas')
    const ctx2dDesc = Object.getOwnPropertyDescriptor(view, 'CanvasRenderingContext2D')
    const fontsDesc = Object.getOwnPropertyDescriptor(document, 'fonts')
    const glyphA: GlyphRequest = { ...request, key: 'face\u0000A', character: 'A' }
    const glyphB: GlyphRequest = { ...request, key: 'face\u0000B', character: 'B' }
    const glyphC: GlyphRequest = { ...request, key: 'face\u0000C', character: 'C' }
    const createdCanvases: { width: number; height: number; readFreq: boolean }[] = []
    const nativeCtx = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '#fff',
      textRendering: 'auto',
      measureText: vi.fn(() => ({
        width: 24,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 24,
        actualBoundingBoxAscent: 32,
        actualBoundingBoxDescent: 4,
        fontBoundingBoxAscent: 32,
        fontBoundingBoxDescent: 4,
      })),
      clearRect: vi.fn(),
      fillText: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => {
        const data = new Uint8ClampedArray(w * h * 4)
        for (let y = 14; y < h - 14; y++) {
          for (let x = 14; x < w - 14; x++) data[(y * w + x) * 4 + 3] = 255
        }
        return { data }
      }),
    }
    class FakeOffscreenCanvas {
      getContext() {
        return nativeCtx
      }
    }
    Object.defineProperty(view, 'CanvasRenderingContext2D', {
      configurable: true,
      writable: true,
      value: true,
    })
    Object.defineProperty(view, 'OffscreenCanvas', {
      configurable: true,
      writable: true,
      value: FakeOffscreenCanvas,
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: {
        status: 'loaded',
        load: () => Promise.resolve([]),
        check: () => true,
        [Symbol.iterator]: () => [][Symbol.iterator](),
      },
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (
        this: HTMLCanvasElement,
        _type: string,
        opts?: { willReadFrequently?: boolean },
      ) {
        createdCanvases.push({
          width: this.width,
          height: this.height,
          readFreq: opts?.willReadFrequently === true,
        })
        return nativeCtx
      },
    })
    const origToStringDesc = Object.getOwnPropertyDescriptor(Function.prototype, 'toString')!
    const origToString = origToStringDesc.value as (this: unknown) => string
    vi.spyOn(Function.prototype, 'toString').mockImplementation(function (this: unknown) {
      if (this === HTMLCanvasElement) return 'function HTMLCanvasElement() { [native code] }'
      if (this === FakeOffscreenCanvas) return 'function OffscreenCanvas() { [native code] }'
      return origToString.call(this)
    })

    const initial = await rasterizeGlyphAtlas(document, [glyphA], {
      padding: 12,
      appendable: 'headroom',
    })
    createdCanvases.length = 0

    const writeTexture = vi.fn()
    const copyExternalImageToTexture = vi.fn()
    const submit = vi.fn()
    const liveGpuTexture = { mipLevelCount: 1, createView: vi.fn(), destroy: vi.fn() }
    const tex = Object.assign(new Texture(), { sourceTexture: liveGpuTexture })
    const gpuAtlas: SdfAtlas = {
      texture: tex,
      width: initial.width,
      height: initial.height,
      pxRange: initial.pxRange,
      bakeSize: initial.bakeSize,
      glyphs: initial.glyphs,
      mode: 'gpu',
      dispose: vi.fn(),
    }
    const renderer = {
      backend: {
        device: {
          queue: { writeTexture, copyExternalImageToTexture, submit },
        },
      },
    } as unknown as WebGPURenderer

    try {
      const next = await appendGlyphs(
        renderer,
        document,
        gpuAtlas,
        [glyphA, glyphB],
        { bakeSize: initial.bakeSize },
        new AbortController().signal,
      )
      expect(next).not.toBeNull()
      expect(next!.glyphs.has(glyphB.key)).toBe(true)
      expect(writeTexture).toHaveBeenCalledTimes(1)
      expect(copyExternalImageToTexture).not.toHaveBeenCalled()
      expect(submit).not.toHaveBeenCalled()
      const drawCanvasInit = createdCanvases.find((c) => c.readFreq)
      expect(drawCanvasInit).toBeDefined()
      expect(drawCanvasInit!.width).toBeGreaterThanOrEqual(64)
      expect(drawCanvasInit!.height).toBeGreaterThanOrEqual(64)

      // When writeTexture throws, appendGlyphs cleanly returns null so caller rebuilds.
      writeTexture.mockImplementationOnce(() => {
        throw new Error('device lost')
      })
      const failed = await appendGlyphs(
        renderer,
        document,
        next!,
        [glyphA, glyphB, glyphC],
        { bakeSize: initial.bakeSize },
        new AbortController().signal,
      )
      expect(failed).toBeNull()

      // When WebAssembly is unavailable, direct writeTexture shortcut is skipped cleanly.
      vi.stubGlobal('WebAssembly', undefined)
      writeTexture.mockClear()
      try {
        const noWasm = await appendGlyphs(
          renderer,
          document,
          next!,
          [glyphA, glyphB, glyphC],
          { bakeSize: initial.bakeSize },
          new AbortController().signal,
        )
        expect(writeTexture).not.toHaveBeenCalled()
        expect(noWasm).toBeNull()
      } finally {
        vi.unstubAllGlobals()
      }

      // Mipmapped GPU atlases do not take the single-level writeTexture shortcut.
      liveGpuTexture.mipLevelCount = 4
      writeTexture.mockClear()
      const mipAttempt = await appendGlyphs(
        renderer,
        document,
        next!,
        [glyphA, glyphB, glyphC],
        { bakeSize: initial.bakeSize },
        new AbortController().signal,
      )
      expect(writeTexture).not.toHaveBeenCalled()
      expect(mipAttempt).toBeNull()
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
      if (offscreenDesc) Object.defineProperty(view, 'OffscreenCanvas', offscreenDesc)
      else delete view.OffscreenCanvas
      if (ctx2dDesc) Object.defineProperty(view, 'CanvasRenderingContext2D', ctx2dDesc)
      else delete view.CanvasRenderingContext2D
      if (fontsDesc) Object.defineProperty(document, 'fonts', fontsDesc)
      else delete (document as unknown as { fonts?: unknown }).fonts
      for (const el of Array.from(document.documentElement.querySelectorAll('canvas'))) el.remove()
    }
  })
})

describe('compact color probing, reuseScratch, and deferred bleed classification', () => {
  function createPixelDocument(monochromeChars = new Set<string>()) {
    const canvases: {
      width: number
      height: number
      pixels: Uint8ClampedArray
      fillTexts: { text: string; fillStyle: string }[]
    }[] = []
    const noop = (): void => undefined

    const createCanvas = () => {
      let w = 300
      let h = 150
      const rec = {
        width: w,
        height: h,
        pixels: new Uint8ClampedArray(w * h * 4),
        fillTexts: [] as { text: string; fillStyle: string }[],
      }
      const resize = (nw: number, nh: number) => {
        const iw = Math.max(0, nw | 0)
        const ih = Math.max(0, nh | 0)
        if (iw !== w || ih !== h) {
          w = iw
          h = ih
          rec.width = iw
          rec.height = ih
          rec.pixels = new Uint8ClampedArray(iw * ih * 4)
        }
      }
      let fillStyle = '#000000'
      let tx = 0
      let ty = 0
      const stack: { fillStyle: string; tx: number; ty: number }[] = []

      const ctx = {
        get fillStyle() {
          return fillStyle
        },
        set fillStyle(v: string) {
          fillStyle = v
        },
        font: '64px sans-serif',
        textAlign: 'left',
        textBaseline: 'alphabetic',
        globalAlpha: 1,
        globalCompositeOperation: 'source-over',
        save() {
          stack.push({ fillStyle, tx, ty })
        },
        restore() {
          const top = stack.pop()
          if (top) {
            fillStyle = top.fillStyle
            tx = top.tx
            ty = top.ty
          }
        },
        setTransform(a: number, _b: number, _c: number, _d: number, e: number, f: number) {
          if (a === 1 && e === 0 && f === 0) {
            tx = 0
            ty = 0
          } else {
            tx = e
            ty = f
          }
        },
        translate(dx: number, dy: number) {
          tx += dx
          ty += dy
        },
        scale: noop,
        rotate: noop,
        clearRect(rx: number, ry: number, rw: number, rh: number) {
          const x0 = Math.max(0, Math.floor(rx))
          const y0 = Math.max(0, Math.floor(ry))
          const x1 = Math.min(w, Math.ceil(rx + rw))
          const y1 = Math.min(h, Math.ceil(ry + rh))
          for (let y = y0; y < y1; y++) {
            rec.pixels.fill(0, (y * w + x0) * 4, (y * w + x1) * 4)
          }
        },
        fillRect(rx: number, ry: number, rw: number, rh: number) {
          const whiteFill = fillStyle.includes('255') || fillStyle.toLowerCase().includes('#fff')
          const x0 = Math.max(0, Math.floor(rx))
          const y0 = Math.max(0, Math.floor(ry))
          const x1 = Math.min(w, Math.ceil(rx + rw))
          const y1 = Math.min(h, Math.ceil(ry + rh))
          const c = whiteFill ? 255 : 0
          for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
              const i = (y * w + x) * 4
              rec.pixels[i] = c
              rec.pixels[i + 1] = c
              rec.pixels[i + 2] = c
              rec.pixels[i + 3] = 255
            }
          }
        },
        measureText(_text: string) {
          const em = Number.parseFloat(this.font) || 64
          const scale = em / 64
          return {
            width: Math.round(72 * scale),
            actualBoundingBoxLeft: 0,
            actualBoundingBoxRight: Math.round(72 * scale),
            actualBoundingBoxAscent: Math.round(56 * scale),
            actualBoundingBoxDescent: Math.round(16 * scale),
            fontBoundingBoxAscent: Math.round(56 * scale),
            fontBoundingBoxDescent: Math.round(16 * scale),
          }
        },
        fillText(text: string, x: number, y: number) {
          rec.fillTexts.push({ text, fillStyle })
          const em = Number.parseFloat(this.font) || 64
          const box = Math.max(12, Math.round(em * 0.6))
          const x0 = Math.max(0, Math.floor(tx + x + 4))
          const y0 = Math.max(0, Math.floor(ty + y - box * 0.75))
          const x1 = Math.min(w, x0 + box)
          const y1 = Math.min(h, y0 + box)
          const isMono = monochromeChars.has(text)
          const whiteFill = fillStyle.includes('255') || fillStyle.toLowerCase().includes('#fff')
          const r = isMono ? (whiteFill ? 255 : 0) : 240
          const g = isMono ? (whiteFill ? 255 : 0) : 120
          const b = isMono ? (whiteFill ? 255 : 0) : 40
          for (let py = y0; py < y1; py++) {
            for (let px = x0; px < x1; px++) {
              const i = (py * w + px) * 4
              rec.pixels[i] = r
              rec.pixels[i + 1] = g
              rec.pixels[i + 2] = b
              rec.pixels[i + 3] = 255
            }
          }
        },
        getImageData(sx: number, sy: number, sw: number, sh: number) {
          const data = new Uint8ClampedArray(sw * sh * 4)
          for (let row = 0; row < sh; row++) {
            const syClamped = sy + row
            if (syClamped < 0 || syClamped >= h) continue
            const srcStart = (syClamped * w + sx) * 4
            data.set(rec.pixels.subarray(srcStart, srcStart + sw * 4), row * sw * 4)
          }
          return { data, width: sw, height: sh }
        },
        putImageData(
          img: { data: Uint8ClampedArray; width: number; height: number },
          dx: number,
          dy: number,
        ) {
          for (let row = 0; row < img.height; row++) {
            const tyRow = dy + row
            if (tyRow < 0 || tyRow >= h) continue
            const dstOff = (tyRow * w + dx) * 4
            rec.pixels.set(
              img.data.subarray(row * img.width * 4, (row + 1) * img.width * 4),
              dstOff,
            )
          }
        },
        drawImage(
          src: { _rec?: typeof rec },
          a: number,
          b: number,
          c?: number,
          d?: number,
          e?: number,
          f?: number,
          g?: number,
          hh?: number,
        ) {
          const sRec = src._rec
          if (!sRec) return
          const [sx, sy, sw, sh, dx, dy] =
            hh !== undefined ? [a, b, c!, d!, e!, f!] : [0, 0, sRec.width, sRec.height, a, b]
          for (let row = 0; row < sh; row++) {
            const syRow = sy + row
            const dyRow = dy + row
            if (syRow < 0 || syRow >= sRec.height || dyRow < 0 || dyRow >= h) continue
            const copyW = Math.min(sw, sRec.width - sx, w - dx)
            if (copyW <= 0) continue
            rec.pixels.set(
              sRec.pixels.subarray(
                (syRow * sRec.width + sx) * 4,
                (syRow * sRec.width + sx + copyW) * 4,
              ),
              (dyRow * w + dx) * 4,
            )
          }
        },
      }

      const canvas = {
        _rec: rec,
        style: { cssText: '' },
        dir: '',
        lang: '',
        remove: noop,
        get width() {
          return rec.width
        },
        set width(v: number) {
          resize(v, rec.height)
        },
        get height() {
          return rec.height
        },
        set height(v: number) {
          resize(rec.width, v)
        },
        getContext() {
          return ctx
        },
      }
      canvases.push(rec)
      return canvas
    }

    return {
      canvases,
      doc: {
        documentElement: { append: noop },
        createElement(tag: string) {
          if (tag === 'canvas') return createCanvas()
          throw new Error(`unexpected tag ${tag}`)
        },
      } as unknown as Document,
    }
  }

  const makeReq = (key: string, character: string, size = 160): GlyphRequest => ({
    key,
    character,
    font: {
      key: `emoji-font-${size}`,
      canvasFont: `${size}px "Apple Color Emoji"`,
      family: '"Apple Color Emoji"',
      weight: '400',
      style: 'normal',
      stretch: 'normal',
      variant: 'normal',
      kerning: 'auto',
      featureSettings: 'normal',
      variationSettings: 'normal',
      opticalSizing: 'auto',
      size,
    },
  })

  it('packs >4 probe candidates tightly and hits reuseScratch with deferColorBleed skipping eager encode', async () => {
    const { doc, canvases } = createPixelDocument()
    const emojis = ['😀', '🚀', '✨', '🌈', '🔥', '💎', '🎨', '🌊', '🍕', '🦊']
    const reqs = emojis.map((ch, idx) => makeReq(`e-${idx}`, ch, 160))

    const atlas = await rasterizeGlyphAtlas(doc, reqs, {
      bakeSize: 160,
      padding: 12,
      maxAtlasSize: 2048,
      colorGlyphs: 'all',
      deferColorBleed: true,
    })

    // Near-square probe canvas must NOT stretch to 2048px wide when packing 10 color candidates
    expect(atlas.width).toBeLessThan(1024)
    expect(atlas.colorBand).toBeDefined()
    expect(atlas.colorBand!.data.length).toBe(atlas.width * atlas.colorBand!.height * 4)
    expect(atlas.width * atlas.colorBand!.height).toBeGreaterThanOrEqual(131_072)

    // Eager colorBand.data must stay zeroed until CPU fallback runs
    let maxEager = 0
    for (const v of atlas.colorBand!.data) {
      if (v > maxEager) maxEager = v
    }
    expect(maxEager).toBe(0)

    const deferred = peekDeferredColorBleed(atlas.colorBand!.data)
    expect(deferred).toBeDefined()

    // ReuseScratch: scratch canvases drew each emoji only during probe (black+white = 2 calls/glyph), never redrawn on atlas canvas
    const totalFillTexts = canvases.reduce((sum, c) => sum + c.fillTexts.length, 0)
    expect(totalFillTexts).toBe(emojis.length * 2)

    // Applying CPU fallback lazily fills the bled sRGB premultiplied pixels
    const resolved = takeDeferredColorBleed(atlas.colorBand!.data)!
    resolved.applyCpu()
    expect(atlas.colorBand!.data[0]).toBe(240)
    expect(atlas.colorBand!.data[1]).toBe(120)
    expect(atlas.colorBand!.data[2]).toBe(40)
    expect(atlas.colorBand!.data[3]).toBe(255)
  })

  it('does not hit reuseScratch when a confirmed colored glyph shares the band with a false monochrome candidate', async () => {
    const { doc } = createPixelDocument(new Set(['M']))
    const confirmedKey = 'confirmed-😀'
    rememberConfirmedColorKeys(doc, [confirmedKey])
    try {
      const reqs = [makeReq(confirmedKey, '😀', 96), makeReq('mono-M', 'M', 96)]
      const atlas = await rasterizeGlyphAtlas(doc, reqs, {
        bakeSize: 96,
        padding: 8,
        colorGlyphs: 'all',
      })
      expect(atlas.glyphs.get(confirmedKey)?.color).toBe(true)
      expect(atlas.glyphs.get('mono-M')?.color).toBe(false)
      expect(atlas.colorBand).toBeDefined()
      // Confirmed glyph sits in the color band at (240, 120, 40, 255)
      let foundOrange = false
      const data = atlas.colorBand!.data
      for (let i = 0; i < data.length; i += 4) {
        if (data[i] === 240 && data[i + 1] === 120 && data[i + 2] === 40 && data[i + 3] === 255) {
          foundOrange = true
          break
        }
      }
      expect(foundOrange).toBe(true)
    } finally {
      takeConfirmedColorKeys(doc)
    }
  })
})
