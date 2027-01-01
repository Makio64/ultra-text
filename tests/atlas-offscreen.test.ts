import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { rasterizeGlyphAtlas } from '../src/atlas/rasterize.js'
import type { GlyphRequest } from '../src/types.js'

const request: GlyphRequest = {
  key: 'face\u0000A',
  character: 'A',
  font: {
    key: 'face',
    canvasFont: '400 32px sans-serif',
    family: 'sans-serif',
    weight: '400',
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

function glyph(character: string): GlyphRequest {
  return { ...request, key: character, character }
}

const measureText = () => ({
  width: 10,
  actualBoundingBoxLeft: 1,
  actualBoundingBoxRight: 10,
  actualBoundingBoxAscent: 8,
  actualBoundingBoxDescent: 2,
  fontBoundingBoxAscent: 9,
  fontBoundingBoxDescent: 3,
})

describe('internal CPU atlas canvas', () => {
  // Emulate a native browser with loaded fonts and both canvas backings.
  const contexts: { element: boolean; software: boolean; context: Record<string, unknown> }[] = []
  let unsupported = ''
  class Offscreen {
    width = 1
    height = 1
    getContext(_type: string, options?: CanvasRenderingContext2DSettings) {
      if (options?.willReadFrequently && unsupported === 'throw') throw new Error('no backing')
      if (options?.willReadFrequently && unsupported === 'null') return null
      const context = open(this, options)
      if (options?.willReadFrequently && unsupported === 'smoothing')
        Reflect.deleteProperty(context, 'textRendering')
      return context
    }
  }
  const open = (canvas: unknown, options?: CanvasRenderingContext2DSettings) => {
    const context = {
      canvas,
      font: '',
      direction: 'inherit',
      lang: 'inherit',
      textRendering: 'auto',
      letterSpacing: '0px',
      wordSpacing: '0px',
      measureText,
      clearRect: vi.fn(),
      fillText: vi.fn(() => {
        if (unsupported === 'draw') throw new Error('failed draw')
      }),
      fillRect: vi.fn(),
      drawImage: vi.fn(),
      getImageData: (_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      }),
    }
    const software = options?.willReadFrequently === true
    contexts.push({ element: !(canvas instanceof Offscreen), software, context })
    return context
  }
  const kept: [object, string, PropertyDescriptor | undefined][] = []
  const replace = (on: object, name: string, value: unknown) => {
    kept.push([on, name, Object.getOwnPropertyDescriptor(on, name)])
    Object.defineProperty(on, name, { configurable: true, writable: true, value })
  }
  beforeEach(() => {
    contexts.length = 0
    unsupported = ''
    replace(window, 'OffscreenCanvas', Offscreen)
    replace(window, 'CanvasRenderingContext2D', Offscreen)
    replace(navigator, 'gpu', {})
    const loaded = { status: 'loaded', load: () => Promise.resolve([]), check: () => true }
    replace(document, 'fonts', { ...loaded, [Symbol.iterator]: () => [][Symbol.iterator]() })
    replace(
      HTMLCanvasElement.prototype,
      'getContext',
      function (
        this: HTMLCanvasElement,
        _type: string,
        options?: CanvasRenderingContext2DSettings,
      ) {
        return open(this, options)
      },
    )
    const source = Object.getOwnPropertyDescriptor(Function.prototype, 'toString')!.value as (
      this: unknown,
    ) => string
    vi.spyOn(Function.prototype, 'toString').mockImplementation(function (this: unknown) {
      return this === Offscreen ? 'function OffscreenCanvas() { [native code] }' : source.call(this)
    })
  })
  afterEach(() => {
    vi.restoreAllMocks()
    for (const [on, name, value] of kept.splice(0).reverse()) {
      if (value) Object.defineProperty(on, name, value)
      else Reflect.deleteProperty(on, name)
    }
  })
  const inFont = (font: Partial<GlyphRequest['font']>): GlyphRequest => ({
    ...glyph('A'),
    font: { ...request.font, weight: '400', ...font },
  })
  const bake = async (
    requests: GlyphRequest[],
    options: Parameters<typeof rasterizeGlyphAtlas>[2],
  ) => {
    const { canvas } = await rasterizeGlyphAtlas(document, requests, options)
    return contexts.find(({ context }) => context['canvas'] === canvas)!
  }

  it('draws regular Chrome text with exact geometry, an explicit direction and no inherited locale', async () => {
    replace(navigator, 'userAgentData', { platform: 'macOS' })
    const { element, software, context } = await bake([inFont({})], { gpuUpload: false })
    expect({ element, software }).toEqual({ element: false, software: true })
    // The page's direction would mirror brackets.
    expect(context['direction']).toBe('ltr')
    expect(context['lang']).toBe('und')
    expect(context['textRendering']).toBe('geometricPrecision')
    expect(context['fillStyle']).toBe('#606060')
    expect(context['letterSpacing']).toBe('0px')
    const none = await bake([inFont({ variant: 'none' })], { gpuUpload: false })
    expect(none.element).toBe(false)
    expect(Number.parseFloat(String(none.context['letterSpacing']))).toBeGreaterThan(0)
    const mixed = await bake(
      [
        inFont({ variant: 'none' }),
        { ...inFont({ key: 'second', language: 'ja' }), key: 'B', character: 'B' },
      ],
      { gpuUpload: false },
    )
    expect(mixed.context['letterSpacing']).toBe('0px')
    expect(mixed.context['lang']).toBe('ja')
  })

  it('releases a partially drawn mask on failure', async () => {
    unsupported = 'draw'
    replace(navigator, 'userAgentData', { platform: 'macOS' })
    await expect(bake([request], { gpuUpload: false })).rejects.toThrow('failed draw')
    expect(contexts.find(({ software }) => software)?.context['canvas']).toMatchObject({
      width: 0,
      height: 0,
    })
  })

  it('retains the element for a shaped run and applies its direction and spacing', async () => {
    replace(navigator, 'userAgentData', { platform: 'macOS' })
    const shaping = {
      direction: 'rtl',
      language: 'ar',
      letterSpacing: 0.125,
      wordSpacing: 0.25,
    } as const
    const { element, context } = await bake([{ ...request, shaping }], { gpuUpload: false })
    expect(element).toBe(true)
    expect(context).toMatchObject({
      direction: 'rtl',
      lang: 'ar',
      letterSpacing: '4px',
      wordSpacing: '8px',
    })
  })

  it('keeps the element where its style decides how the letters look', async () => {
    const cpu = { gpuUpload: false }
    // Safari, Firefox: font smoothing.
    expect((await bake([inFont({})], cpu)).element).toBe(true)
    replace(navigator, 'userAgentData', { platform: 'macOS' })
    // The bold that Chrome makes from a regular font, and what no canvas has an attribute for.
    for (const font of [
      { weight: '600' },
      { weight: 'bold' },
      { variant: 'none', featureSettings: '"tnum"' },
      { featureSettings: '"tnum"' },
      { variant: 'none small-caps' },
      { variationSettings: '"wght" 410' },
      { stretch: 'condensed' },
    ])
      expect((await bake([inFont({}), inFont(font)], cpu)).element).toBe(true)
    const emoji = { ...glyph('😀'), key: 'emoji' }
    expect((await bake([inFont({}), { ...emoji, font: request.font }], cpu)).element).toBe(true)
    // A caller of the stage API gets the element that its types promise.
    expect((await bake([inFont({})], {})).element).toBe(true)
    expect((await bake([inFont({})], { gpuUpload: true })).element).toBe(true)
    Reflect.deleteProperty(navigator, 'gpu')
    expect((await bake([inFont({})], {})).element).toBe(true)
  })

  it.each(['null', 'throw', 'smoothing'])(
    'falls back to an element on unavailable offscreen rendering (%s)',
    async (reason) => {
      unsupported = reason
      replace(navigator, 'userAgentData', { platform: 'macOS' })
      const { element, software } = await bake([inFont({})], { gpuUpload: false })
      expect({ element, software }).toEqual({ element: true, software: true })
    },
  )
})
