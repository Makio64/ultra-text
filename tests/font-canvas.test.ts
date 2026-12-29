import { afterEach, describe, expect, it, vi } from 'vitest'

import { setShapingContext } from '../src/dom/browserShaping.js'
import {
  createCanvas,
  createSharedMeasureContext,
  measureLetter,
  measureOpticalSize,
  measureWidth,
  setFontContext,
} from '../src/dom/fontCanvas.js'
import { fontParts } from '../src/dom/snapshot.js'
import type { FontStyleSnapshot, GlyphRequest } from '../src/types.js'

const base: FontStyleSnapshot = {
  key: 'plain',
  canvasFont: '400 96px Arial, sans-serif',
  family: 'Arial, sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 16,
}
const request = (font: Partial<FontStyleSnapshot>, more?: Partial<GlyphRequest>): GlyphRequest => ({
  key: JSON.stringify([font, more]),
  character: '直',
  font: { ...base, ...font, key: JSON.stringify(font) },
  ...more,
})

const COMMENT = /\/\*.*\*\//
const SETTINGS = [
  'font-feature-settings',
  'font-variation-settings',
  'font-variant',
  'font-stretch',
]

/**
 * A context that finds its font as browsers do: when another `font` is set, from the element's
 * settings at that moment. Safari takes the element's language too. Chrome keeps what it found
 * for each string and has a language of its own: a new one makes it find the font again, by its
 * string without our comment. With a font, width and capitals go back to normal there.
 */
function browserContext(engine: 'chrome' | 'safari') {
  const canvas = createCanvas(document)
  const kept = new Map<string, string>()
  let font = ''
  let settings = ''
  let language = ''
  let own = 'inherit'
  let style = ''
  let styles = 0
  const calculate = () => {
    const now = canvas.lang + canvas.style.cssText
    if (now !== style) styles++
    style = now
  }
  const find = (value: string) => {
    calculate()
    const now = SETTINGS.map((name) => canvas.style.getPropertyValue(name))
      .filter((setting) => setting && setting !== 'normal')
      .join(' ')
      .replace(/,\s*/g, ', ')
    settings = engine === 'chrome' ? (kept.get(value) ?? now) : now
    kept.set(value, settings)
    language = canvas.lang
    if (engine === 'chrome')
      Object.assign(context, { fontStretch: 'normal', fontVariantCaps: 'normal' })
  }
  const context = {
    canvas,
    direction: 'inherit',
    letterSpacing: '0px',
    wordSpacing: '0px',
    textAlign: 'start',
    get font() {
      return font
    },
    set font(value: string) {
      if (value === font) return
      font = value
      find(value)
    },
  }
  if (engine === 'chrome') {
    Object.defineProperty(context, 'lang', {
      get: () => own,
      set: (value: string) => {
        if (value === own) return
        own = value
        find(font.replace(COMMENT, ''))
      },
    })
    // Setting a spacing reads the style too.
    for (const name of ['letterSpacing', 'wordSpacing']) {
      let spacing = '0px'
      Object.defineProperty(context, name, {
        get: () => spacing,
        set: (value: string) => {
          calculate()
          spacing = value
        },
      })
    }
  }
  return {
    context: context as unknown as CanvasRenderingContext2D,
    /** What a letter drawn now looks like: the family, its settings and its language. */
    drawn: () => ({
      font: font.replace(COMMENT, ''),
      settings,
      language: engine === 'chrome' ? own.replace('und', '') : language,
    }),
    /** How often the element's style was calculated: when it is read after a change. */
    styles: () => styles,
  }
}

afterEach(() => {
  document.documentElement.querySelectorAll('canvas').forEach((canvas) => {
    canvas.remove()
  })
  vi.unstubAllGlobals()
})

describe.each(['chrome', 'safari'] as const)('the bake canvas in %s', (engine) => {
  it('follows the language of each font, also between fonts with one canvas string', () => {
    const { context, drawn } = browserContext(engine)
    let last: FontStyleSnapshot | null = null
    for (const language of ['', 'ja', 'zh-Hans', 'ko', '', 'ja']) {
      last = setFontContext(context, request({ language }), undefined, last)
      expect(drawn().language).toBe(language)
    }
  })

  it('draws with the font settings of each text, and drops them for the next', () => {
    const { context, drawn } = browserContext(engine)
    const fonts: [Partial<FontStyleSnapshot>, string][] = [
      [{}, ''],
      [{ featureSettings: '"tnum"' }, '"tnum"'],
      [{ featureSettings: '"smcp"' }, '"smcp"'],
      [{ variationSettings: '"wght" 780' }, '"wght" 780'],
      [{ variant: 'tabular-nums slashed-zero' }, 'tabular-nums slashed-zero'],
      [{ variant: 'none' }, 'none'],
      [{ variant: 'none tabular-nums' }, 'no-common-ligatures no-contextual tabular-nums'],
      [{ opticalSize: 17 }, '"opsz" 17'],
      [{ opticalSize: 20 }, '"opsz" 20'],
      [{ opticalSize: 17, variationSettings: '"wght" 780' }, '"wght" 780, "opsz" 17'],
      [{ stretch: '75%' }, '75%'],
      [{ stretch: '100%' }, ''],
      [{ featureSettings: '"tnum"' }, '"tnum"'],
    ]
    let last: FontStyleSnapshot | null = null
    for (const [font, settings] of fonts) {
      last = setFontContext(context, request(font), undefined, last)
      expect(drawn()).toEqual({ font: base.canvasFont, settings, language: '' })
    }
  })

  it('draws a text without settings after one that has them, in another language too', () => {
    const { context, drawn } = browserContext(engine)
    const plain = { font: base.canvasFont, settings: '', language: '' }
    let last = setFontContext(
      context,
      request({ featureSettings: '"tnum"', language: 'ja' }),
      undefined,
      null,
    )
    last = setFontContext(context, request({}), undefined, last)
    expect(drawn()).toEqual(plain)
    // One font in two languages.
    for (const language of ['ja', 'ko', '']) {
      last = setFontContext(
        context,
        request({ featureSettings: '"tnum"', language }),
        undefined,
        last,
      )
      expect(drawn()).toEqual({ ...plain, settings: '"tnum"', language })
    }
  })

  it('gives each font its width, capitals and kerning', () => {
    const { context } = browserContext(engine)
    const narrow = { stretch: '75%', variant: 'all-small-caps', kerning: 'none' }
    const last = setFontContext(context, request(narrow), undefined, null)
    setFontContext(context, request({ ...narrow, canvasFont: '700 96px Arial' }), undefined, last)
    expect(context).toMatchObject({
      fontStretch: 'condensed',
      fontVariantCaps: 'all-small-caps',
      fontKerning: 'none',
    })
    // The next text on this canvas starts over.
    setFontContext(context, request({}), undefined, null)
    expect(context).toMatchObject({
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      fontKerning: 'auto',
    })
  })

  it('has the style of a new canvas calculated once', () => {
    const { context, styles } = browserContext(engine)
    setFontContext(context, request({ language: 'ja', opticalSize: 20 }), undefined, null)
    expect(styles()).toBe(1)
  })

  it('writes a setting only when it changes', () => {
    const { context } = browserContext(engine)
    const write = vi.spyOn(context.canvas.style, 'setProperty')
    const written = () => write.mock.calls.splice(0).map(([name, value]) => `${name}: ${value}`)
    const heavy = { variationSettings: '"wght" 780', variant: 'small-caps tabular-nums' }
    // The first font writes them all.
    let last = setFontContext(context, request({ variant: 'small-caps' }), undefined, null)
    expect(written()).toEqual([
      'font-feature-settings: normal',
      'font-variation-settings: normal',
      'font-variant: small-caps',
      'font-stretch: normal',
    ])
    last = setFontContext(context, request(heavy), undefined, last)
    expect(written()).toEqual([
      'font-variation-settings: "wght" 780',
      'font-variant: small-caps tabular-nums',
    ])
    last = setFontContext(context, request({ ...heavy, size: 40 }), undefined, last)
    expect(written()).toEqual([])
    setFontContext(context, request({}), undefined, last)
    expect(written()).toEqual(['font-variation-settings: normal', 'font-variant: normal'])
    // An offscreen canvas has no style.
    const offscreen = { font: '' } as unknown as CanvasRenderingContext2D
    expect(() => setFontContext(offscreen, request(heavy), undefined, null)).not.toThrow()
  })

  it('starts a canvas in use from its own font, not from what the last text left', () => {
    const { context, drawn } = browserContext(engine)
    const heavy = { featureSettings: '"tnum"', variationSettings: '"wght" 780', language: 'ja' }
    setFontContext(context, request(heavy), undefined, null)
    // Painting starts over on the canvas that measured, and appends reuse theirs.
    setFontContext(context, request({}), undefined, null)
    expect(drawn()).toEqual({
      font: base.canvasFont,
      settings: '',
      language: '',
    })
  })

  it('clears direction and spacing when reusing a shaped canvas for plain text', () => {
    const { context } = browserContext(engine)
    const shaped = request(
      {},
      {
        shaping: { direction: 'rtl', language: 'ar', letterSpacing: 0.1, wordSpacing: 0.2 },
      },
    )
    setFontContext(context, shaped, setShapingContext, null)
    expect(context.direction).toBe('rtl')
    expect(context.letterSpacing).not.toBe('0px')
    expect(context.wordSpacing).not.toBe('0px')

    setFontContext(context, request({}, { character: '(' }), undefined, null)
    expect(context.direction).toBe('inherit')
    expect(context.letterSpacing).toBe('0px')
    expect(context.wordSpacing).toBe('0px')
  })

  it('follows the language of shaped runs that share a font', () => {
    const { context, drawn } = browserContext(engine)
    const run = (language: string) =>
      request(
        { featureSettings: '"tnum"' },
        { shaping: { direction: 'rtl', language, letterSpacing: 0, wordSpacing: 0 } },
      )
    const arabic = run('ar')
    let last = setFontContext(context, arabic, setShapingContext, null)
    expect(drawn()).toMatchObject({ language: 'ar', settings: '"tnum"' })
    last = setFontContext(context, { ...run('ur'), font: arabic.font }, setShapingContext, last)
    expect(drawn()).toMatchObject({ language: 'ur', settings: '"tnum"' })
    setFontContext(context, request({}), setShapingContext, last)
    expect(drawn()).toMatchObject({ language: '', settings: '' })
  })
})

describe('the isolated canvas', () => {
  it('keeps its own language in WebKit, where `all` resets it', () => {
    const write = vi.spyOn(CSSStyleDeclaration.prototype, 'cssText', 'set')
    createCanvas(document)
    const css = write.mock.calls[0]![0]
    expect(css).toContain('all:initial!important')
    expect(css.indexOf('-webkit-locale:revert-layer!important')).toBeGreaterThan(
      css.indexOf('all:'),
    )
    write.mockRestore()
  })
})

describe('the shared measuring context', () => {
  const measure = (own: boolean, requests: GlyphRequest[]) => {
    class FakeOffscreenCanvas {
      getContext() {
        return own ? { lang: 'inherit' } : {}
      }
    }
    const source = vi.spyOn(Function.prototype, 'toString')
    source.mockReturnValue('function OffscreenCanvas() { [native code] }')
    vi.stubGlobal('OffscreenCanvas', FakeOffscreenCanvas)
    vi.stubGlobal('CanvasRenderingContext2D', FakeOffscreenCanvas)
    const fonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    Object.defineProperty(document, 'fonts', { configurable: true, value: { status: 'loaded' } })
    try {
      return createSharedMeasureContext(document, true, requests)
    } finally {
      if (fonts) Object.defineProperty(document, 'fonts', fonts)
      else Reflect.deleteProperty(document, 'fonts')
      vi.restoreAllMocks()
    }
  }

  it('takes text without a language for that, not for text in the language of the page', () => {
    // As Firefox takes an empty one, and every browser 'inherit'.
    const context = measure(true, [request({})])!
    expect(context).toMatchObject({ lang: 'inherit' })
    let last: FontStyleSnapshot | null = null
    for (const [font, lang] of [
      [{}, 'und'],
      [{ language: 'ja' }, 'ja'],
      [{ language: '' }, 'und'],
    ] as const) {
      last = setFontContext(context, request(font), undefined, last)
      expect(context).toMatchObject({ lang })
    }
  })

  it('leaves fonts with settings of their own to the bake canvas', () => {
    expect(measure(true, [request({}), request({ language: 'ja' })])).not.toBeNull()
    expect(measure(true, [request({}), request({ featureSettings: '"tnum"' })])).toBeNull()
    expect(measure(true, [request({ variationSettings: '"wght" 780' })])).toBeNull()
    expect(measure(true, [request({ variant: 'tabular-nums' })])).toBeNull()
    expect(measure(true, [request({ opticalSize: 17 })])).toBeNull()
  })
})

describe('fontParts', () => {
  it.each([
    [{ fontVariant: 'small-caps' }, 'small-caps'],
    [{}, 'normal'],
    [{ fontVariantLigatures: 'normal', fontVariantCaps: 'small-caps' }, 'small-caps'],
    // Browsers leave the shorthand empty for `none` beside another value.
    [{ fontVariantLigatures: 'none', fontVariantCaps: 'normal' }, 'none'],
    [
      { fontVariantLigatures: 'none', fontVariantNumeric: 'tabular-nums slashed-zero' },
      'none tabular-nums slashed-zero',
    ],
  ])('reads the font variant of %o', (style, variant) => {
    expect(fontParts(style as CSSStyleDeclaration).variant).toBe(variant)
  })
})

describe('measureWidth', () => {
  it('measures with the settings of a font, on a canvas in the page that it takes out again', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      const half = () => this.style.getPropertyValue('font-feature-settings') === '"halt"'
      return {
        canvas: this,
        lang: 'inherit',
        // A detached canvas knows no settings.
        measureText: () => ({ width: this.isConnected && half() ? 10 : 20 }),
      } as unknown as CanvasRenderingContext2D
    } as never)
    expect(measureWidth(document, { ...base, featureSettings: '"halt"' }, '「')).toBe(10)
    expect(measureWidth(document, base, '「')).toBe(20)
    expect(document.querySelectorAll('canvas')).toHaveLength(0)
    vi.restoreAllMocks()
  })
})

describe('measureOpticalSize', () => {
  /** A font whose letters change with the optical size between `from` and `to`. */
  const withAxis = (from: number, to: number) => {
    const asked: string[] = []
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      const { style } = this
      let opsz = 0
      return {
        canvas: this,
        set font(value: string) {
          const settings = style.getPropertyValue('font-variation-settings')
          asked.push(value)
          // Without a setting of its own, the size of the canvas font.
          opsz = Number(/"opsz" (\d+)/.exec(settings)?.[1] ?? Number.parseFloat(value))
        },
        measureText: () => ({ width: 60 - Math.min(to, Math.max(from, opsz)) / 10 }),
      } as unknown as CanvasRenderingContext2D
    } as never)
    return asked
  }
  afterEach(() => {
    vi.restoreAllMocks()
  })
  const at = (size: number, variationSettings = 'normal') =>
    measureOpticalSize(document, {
      ...base,
      canvasFont: '96px system-ui',
      variationSettings,
      size,
    })

  it('keeps the distinct cuts of the system font between 19 and 28 px', () => {
    withAxis(17, 28)
    expect([9, 12, 14, 16, 17, 18].map((size) => at(size))).toEqual([17, 17, 17, 17, 17, 17])
    expect([19, 20, 21, 22, 23, 24, 26.8].map((size) => at(size))).toEqual([
      19, 20, 21, 22, 23, 24, 27,
    ])
    expect(document.querySelectorAll('canvas')).toHaveLength(0)
  })

  it('leaves out sizes that draw the letters of the bake size', () => {
    withAxis(17, 28)
    expect([28, 32, 64, 96, 200].map((size) => at(size))).toEqual([0, 0, 0, 0, 0])
    withAxis(5, 5)
    expect([12, 24, 48].map((size) => at(size))).toEqual([0, 0, 0])
  })

  it('goes on past the bake size where the font does', () => {
    withAxis(9, 144)
    expect([12, 28, 28.4, 28.5, 30, 32, 47, 48, 49, 96, 130].map((size) => at(size))).toEqual([
      17, 28, 28, 29, 29, 34, 48, 48, 48, 0, 136,
    ])
  })

  it('keeps the settings of the page, and asks Chrome for a new font each time', () => {
    const asked = withAxis(17, 28)
    expect(at(16, '"wght" 640')).toBe(17)
    expect(asked).toEqual([
      '96px system-ui/*"wght" 640*/',
      '96px system-ui/*"wght" 640,"opsz" 17*/',
    ])
  })
})

describe('measureLetter', () => {
  const metrics = {
    width: 50,
    actualBoundingBoxLeft: -4,
    actualBoundingBoxRight: 46,
    actualBoundingBoxAscent: 60,
    actualBoundingBoxDescent: 20,
    fontBoundingBoxAscent: 90,
    fontBoundingBoxDescent: 24,
  }
  /** What is measured for a request in a browser, and the text it asks the canvas for. */
  const measure = (
    engine: 'chrome' | 'safari',
    font: Partial<FontStyleSnapshot>,
    more?: Partial<GlyphRequest>,
  ) => {
    const measureText = vi.fn((_text: string) => metrics)
    const context = { measureText, ...(engine === 'chrome' && { lang: 'inherit' }) }
    const box = measureLetter(
      context as unknown as CanvasRenderingContext2D,
      request(font, { character: 'x', ...more }),
    )
    return [box, measureText.mock.calls[0]![0]] as const
  }

  it('asks Safari for the letter that font features put in place', () => {
    for (const font of [
      { featureSettings: '"smcp"' },
      { variant: 'super' },
      { featureSettings: '"tnum"', variant: 'none' },
    ]) {
      // Beside an invisible mark, Safari measures what it draws.
      expect(measure('safari', font)).toEqual([metrics, 'x\ufe0d'])
      expect(measure('chrome', font)).toEqual([metrics, 'x'])
    }
    expect(measure('safari', {})).toEqual([metrics, 'x'])
    // The spacing of a shaped run would widen the mark.
    const shaping = { direction: 'ltr', language: '', letterSpacing: 0.1, wordSpacing: 0 } as const
    expect(measure('safari', { variant: 'super' }, { shaping })).toEqual([metrics, 'x'])
  })

  it('makes room for the slant that Safari does not measure', () => {
    const slanted = { ...metrics, actualBoundingBoxLeft: 1, actualBoundingBoxRight: 61 }
    for (const style of ['italic', 'oblique', 'oblique 12deg']) {
      expect(measure('safari', { style })[0]).toEqual(slanted)
      expect(measure('chrome', { style })[0]).toEqual(metrics)
    }
    // Turned clockwise, the right side of a letter is at the bottom.
    expect(measure('safari', { style: 'italic' }, { rotation: 90 })[0]).toEqual({
      width: 0,
      actualBoundingBoxLeft: 20,
      actualBoundingBoxRight: 60,
      actualBoundingBoxAscent: 1,
      actualBoundingBoxDescent: 61,
      fontBoundingBoxAscent: 1,
      fontBoundingBoxDescent: 61,
    })
  })
})
