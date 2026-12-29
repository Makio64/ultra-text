import { readFileSync } from 'node:fs'

import { DoubleSide, Mesh, type Texture } from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DomText, Text, type TextOptions } from '../src/mini.js'
import * as mini from '../src/mini.js'

interface Draw {
  readonly text: string
  /** The pen, in texels. */
  readonly x: number
  readonly y: number
  readonly font: string
  /** Texels per CSS pixel. */
  readonly scale: number
  readonly direction: string
  readonly align: string
  readonly spacing: string
  readonly lang: string
}

interface Log {
  readonly canvas: HTMLCanvasElement
  /** The letters drawn since its last resize… */
  draws: Draw[]
  /** …and everything else, in order. */
  steps: string[]
  /** Where the canvas was at each letter. */
  readonly places: Set<string>
}

/** Every canvas that was drawn on. */
const canvases: Log[] = []
const fonts = { ready: Promise.resolve(), load: vi.fn<(font: string, text: string) => unknown>() }
const styles = new Map<Element, Partial<CSSStyleDeclaration>>()
/** Height of the font box above the baseline, in em. */
let ascent = 1

/** Lets Firefox mirror a bracket, and Safari in Arabic fonts; no browser draws it. */
const MARK = '\u061c'

/**
 * A canvas whose letters are half an em wide and reach 0.7 em above and 0.2 em below the
 * baseline, in a font box of `ascent` above and 0.25 em below, in whole pixels as in a browser.
 */
function fakeContext(canvas: HTMLCanvasElement) {
  const log: Log = { canvas, draws: [], steps: [], places: new Set() }
  canvases.push(log)
  const initial = {
    font: '10px sans-serif',
    fillStyle: '#000',
    direction: 'inherit',
    textAlign: 'start',
    letterSpacing: '0px',
    zoom: 1,
  }
  let font = initial.font
  let lang = canvas.lang
  const context = {
    ...initial,
    scale(x: number) {
      context.zoom *= x
    },
    resetTransform() {
      context.zoom = 1
    },
    measureText(text: string) {
      const em = Number(/([\d.]+)px/.exec(context.font)?.[1])
      const width = text.replace(MARK, '').length * em * 0.5
      return {
        width,
        actualBoundingBoxLeft: 0,
        // As in Safari, only the last character counts beyond the width: the hook of an f.
        actualBoundingBoxRight: width + (text.endsWith('f') ? em * 0.2 : 0),
        actualBoundingBoxAscent: em * 0.7,
        actualBoundingBoxDescent: em * 0.2,
        fontBoundingBoxAscent: Math.round(em * ascent),
        fontBoundingBoxDescent: Math.round(em * 0.25),
      }
    },
    fillText(text: string, x: number, y: number) {
      const { direction, textAlign: align, letterSpacing: spacing, zoom: scale } = context
      const pen = { x: x * scale, y: y * scale }
      log.draws.push({ text, ...pen, font, scale, direction, align, spacing, lang })
      log.steps.push(`${context.fillStyle} letters`)
      log.places.add(canvas.isConnected ? `in the page, ${canvas.style.position}` : 'nowhere')
    },
    clearRect: () => log.steps.push('cleared'),
    fillRect: () => log.steps.push(`${context.fillStyle} rectangle`),
    drawImage: (image: unknown, x: number, y: number) =>
      log.steps.push(`${image === canvas ? 'itself' : 'another'} at ${x}, ${y}`),
    getImageData: () => ({
      data: Uint8ClampedArray.from(context.fillStyle.match(/[\d.]+/g) ?? [], Number),
    }),
  }
  // As in a browser, a value that is not a length changes nothing.
  let spacing = initial.letterSpacing
  Object.defineProperty(context, 'letterSpacing', {
    get: () => spacing,
    set: (next: string) => {
      if (/^-?[\d.]+px$/.test(next)) spacing = next
    },
  })
  // As in Safari, a font keeps the language that the canvas had when the font was set. As in every
  // browser, capitals other than small ones are no part of it and make the whole font invalid.
  // As in Chrome, the angle of a slant is missing when the font is read back.
  Object.defineProperty(context, 'font', {
    get: () => font.replace(/oblique \d+deg /, ''),
    set: (next: string) => {
      if (/^(all-|petite|unicase|titling)/.test(next)) return
      font = next
      lang = canvas.lang
    },
  })
  // As in a browser, a new size clears the canvas and resets its settings.
  for (const side of ['width', 'height'] as const) {
    let value = canvas[side]
    Object.defineProperty(canvas, side, {
      get: () => value,
      set: (next: number) => {
        value = Math.trunc(next)
        log.draws = []
        log.steps = []
        Object.assign(context, initial)
      },
    })
  }
  return context
}

const contexts = new WeakMap<HTMLCanvasElement, ReturnType<typeof fakeContext>>()

/** Letters are 10 px wide and stand in one 25 px line, 5 px below the element's top. */
const LETTER = 10
const ROOT = { x: 100, left: 100, top: 50, width: 300, height: 40, right: 400, bottom: 90 }

/** A letter's rectangle in the page, `x` px from the element's left. */
const box = (x: number, width: number, bottom = 80) => ({
  x: ROOT.x + x,
  left: ROOT.x + x,
  bottom,
  top: bottom - 25,
  width,
  height: 25,
})

type Box = ReturnType<typeof box>

/** Lays letters out: `place` gives the rectangle of the letters from `start` to `end`, or several. */
function layOut(place: (start: number, end: number) => Box | Box[]) {
  const boxes = (range: Range) => [place(range.startOffset, range.endOffset)].flat()
  Object.defineProperties(Range.prototype, {
    getClientRects: {
      configurable: true,
      value(this: Range) {
        return boxes(this)
      },
    },
    getBoundingClientRect: {
      configurable: true,
      // As in a browser, around all of them, empty ones too.
      value(this: Range) {
        const all = boxes(this)
        const x = Math.min(...all.map((one) => one.x))
        const top = Math.min(...all.map((one) => one.top))
        const bottom = Math.max(...all.map((one) => one.bottom))
        const width = Math.max(...all.map((one) => one.x + one.width)) - x
        return { x, left: x, top, bottom, width, height: bottom - top }
      },
    },
  })
}

function element(html: string, style: Partial<CSSStyleDeclaration> = {}): HTMLElement {
  const root = document.body.appendChild(document.createElement('div'))
  root.innerHTML = html
  root.getBoundingClientRect = () => ROOT as DOMRect
  styles.set(root, style)
  return root
}

/** Left, right, top and bottom of each letter's rectangle in world units. */
function quads(text: Mesh): { x0: number; x1: number; y0: number; y1: number }[] {
  const position = text.geometry.getAttribute('position')
  return Array.from({ length: position.count / 6 }, (_, i) => {
    const xs = Array.from({ length: 6 }, (_, j) => position.getX(i * 6 + j))
    const ys = Array.from({ length: 6 }, (_, j) => position.getY(i * 6 + j))
    return {
      x0: Math.min(...xs),
      x1: Math.max(...xs),
      y0: Math.min(...ys),
      y1: Math.max(...ys),
    }
  })
}

/** The letters drawn on the mesh's texture, in the order they were drawn. */
const drawn = (): Draw[] =>
  canvases[0]!.draws.map((draw) => ({ ...draw, text: draw.text.replace(MARK, '') }))

beforeEach(() => {
  ascent = 1
  canvases.length = 0
  styles.clear()
  fonts.ready = Promise.resolve()
  fonts.load.mockResolvedValue([])
  vi.stubGlobal('getComputedStyle', (target: Element) =>
    Object.assign(
      {
        fontStyle: 'normal',
        fontVariantCaps: 'normal',
        fontWeight: '400',
        fontSize: '20px',
        fontFamily: 'Test',
        color: 'rgb(0, 0, 0, 255)',
        direction: 'ltr',
        letterSpacing: 'normal',
        textTransform: 'none',
      },
      styles.get(target),
    ),
  )
  Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })
  layOut((start, end) => box(start * LETTER, (end - start) * LETTER))
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
    this: HTMLCanvasElement,
  ) {
    const context = contexts.get(this) ?? fakeContext(this)
    contexts.set(this, context)
    return context as unknown as RenderingContext
  })
})

afterEach(() => {
  document.body.replaceChildren()
  Reflect.deleteProperty(document, 'fonts')
  Reflect.deleteProperty(Range.prototype, 'getBoundingClientRect')
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

describe('ultra-text/mini', () => {
  it('exports both static text classes through one package entry', () => {
    expect(Object.keys(mini).sort()).toEqual(['DomText', 'Text'])
    const pkg = JSON.parse(readFileSync('package.json', 'utf8')) as {
      exports: Record<string, unknown>
    }
    expect(pkg.exports['./mini']).toEqual({ types: './dist/mini.d.ts', import: './dist/mini.js' })
    expect(pkg.exports['./nano']).toBeUndefined()
  })

  it('imports only Three.js', () => {
    const source = readFileSync('src/mini.ts', 'utf8')
    const imports = [...source.matchAll(/\bfrom '([^']+)'/g)].map((match) => match[1])
    expect(imports).toEqual(['three/webgpu'])
  })
})

describe('the letter texture', () => {
  it('keeps the two meshes independent when one is rebuilt or disposed', async () => {
    const root = element('Hi')
    const dom = new DomText(root)
    const text = new Text('Hi', { font: '20px Test' })
    await Promise.all([dom.ready, text.ready])
    const map = textures(dom)[0]!
    const [planeMap] = textures(text)
    expect(planeMap).toBeDefined()
    expect(planeMap).not.toBe(map)
    const freed = vi.fn()
    map.addEventListener('dispose', freed)
    text.text = 'Bye'
    await text.rebuild()
    text.dispose()
    expect(freed).not.toHaveBeenCalled()
    expect(quads(dom)).toHaveLength(2)
    root.textContent = 'Hello'
    await dom.rebuild()
    expect(quads(dom)).toHaveLength(5)
    const release = vi.fn()
    textures(dom)[0]!.addEventListener('dispose', release)
    dom.dispose()
    expect(release).toHaveBeenCalledOnce()
  })

  it('is white on opaque black, softened by two half-texel copies of itself', async () => {
    const text = new Text('Hi', { font: '20px Test' })
    await text.ready
    const dom = new DomText(element('Hi'))
    await dom.ready
    const soft = ['itself at 0.5, 0.5', 'itself at -0.5, -0.5']
    // A transparent canvas would upload every edge as full white in Safari.
    expect(canvases[0]!.steps).toEqual(['#000 rectangle', '#fff letters', ...soft])
    // One pixel of the same canvas shows the colour of the text, and is cleared before and after.
    expect(canvases[1]!.steps).toEqual([
      '#000 rectangle',
      'cleared',
      'rgb(0, 0, 0, 255) rectangle',
      'cleared',
      '#fff letters',
      '#fff letters',
      ...soft,
    ])
    text.dispose()
    dom.dispose()
  })

  it('is drawn in the page, so that letters follow its font smoothing', async () => {
    const text = new Text('Hi', { font: '20px Test' })
    await text.ready
    const dom = new DomText(element('Hi'))
    await dom.ready
    expect([...canvases[0]!.places]).toEqual(['in the page, '])
    // Out of the flow: the page's own CSS for `canvas` must not move the text it reads.
    expect([...canvases[1]!.places]).toEqual(['in the page, fixed'])
    expect(document.querySelector('canvas')).toBeNull()
    text.dispose()
    dom.dispose()
  })
})

describe('ultra-text/mini Text', () => {
  const font = '600 40px Test'

  it('draws the string centred in a plane of the same size as its texture', async () => {
    const text = new Text('Hello', { font })
    expect(fonts.load).toHaveBeenCalledWith(font, 'Hello')
    await text.ready
    // Five letters of 20 px and a 50 px line. Slanted letters and swashes leave that box: half
    // an ascent of room on each side, 32 px above and below.
    expect(text.geometry.parameters).toMatchObject({ width: 140, height: 114 })
    expect(drawn()).toMatchObject([
      { text: 'Hello', x: 70, y: 72, font, direction: 'inherit', align: 'center' },
    ])
    text.dispose()
  })

  it('stacks lines and takes the width of the widest', async () => {
    const text = new Text('Wide line\nab', { font })
    await text.ready
    expect(text.geometry.parameters).toMatchObject({ width: 220, height: 164 })
    expect(drawn().map(({ text: line, x, y }) => [line, x, y])).toEqual([
      ['Wide line', 110, 72],
      ['ab', 110, 122],
    ])
    text.dispose()
  })

  it('draws a changed string on rebuild and frees the earlier plane', async () => {
    const text = new Text('One', { font })
    await text.ready
    const freed = vi.fn()
    text.geometry.addEventListener('dispose', freed)
    text.text = 'Eleven'
    await text.rebuild()
    expect(drawn().map((draw) => draw.text)).toEqual(['Eleven'])
    expect(text.geometry.parameters.width).toBe(160)
    expect(freed).toHaveBeenCalledOnce()
    text.dispose()
  })

  it('shows the fallback font when the font fails to load, and warns', async () => {
    const failure = new Error('A network error occurred.')
    fonts.load.mockRejectedValue(failure)
    const warn = vi.spyOn(console, 'warn').mockReturnValue()
    const text = new Text('Hi', { font })
    // One blocked font must not stop the scene that waits for the text.
    await expect(text.ready).resolves.toBeUndefined()
    expect(drawn().map((draw) => draw.text)).toEqual(['Hi'])
    expect(warn).toHaveBeenCalledExactlyOnceWith(failure)
    text.dispose()
  })

  it('passes other options to the material and stays a transparent mesh', async () => {
    const options: TextOptions = { font, color: '#ff0000', opacity: 0.5, side: DoubleSide }
    const text = new Text('Hi', options)
    await text.ready
    expect(text).toBeInstanceOf(Mesh)
    expect(text.material.color.getHexString()).toBe('ff0000')
    expect(text.material).toMatchObject({
      opacity: 0.5,
      side: DoubleSide,
      transparent: true,
      depthWrite: false,
    })
    text.dispose()
  })

  it('frees the plane and the material', async () => {
    const text = new Text('Hi', { font })
    await text.ready
    const freed = vi.fn()
    text.geometry.addEventListener('dispose', freed)
    text.material.addEventListener('dispose', freed)
    text.dispose()
    expect(freed).toHaveBeenCalledTimes(2)
  })
})

describe('ultra-text/mini DomText', () => {
  it('puts each letter where the page has it, from the bottom-left corner', async () => {
    const text = new DomText(element('ab'))
    await text.ready
    // 20 px text at four texels per pixel: 40 + 18 by 56 + 16 + 18 texels around each letter, and
    // a quarter of the height above the baseline on the right.
    const [a, b] = quads(text)
    expect(a).toEqual({
      x0: -9 / 4,
      x1: (49 + 16) / 4,
      y0: 90 - 55 - 20 - 25 / 4,
      y1: 90 - 55 - 20 + 65 / 4,
    })
    expect(b!.x0 - a!.x0).toBe(LETTER)
    expect(b!.y0).toBe(a!.y0)
    text.dispose()
  })

  it('leaves room for letters that reach beyond their box and for slanted ones', async () => {
    const text = new DomText(element('af'))
    await text.ready
    const [a, f] = quads(text)
    // Browsers slant a font without italics by a quarter of the height, which Safari leaves out.
    expect(a!.x1 - LETTER).toBeGreaterThan((20 * 0.7) / 4 + 2)
    expect(f!.x1 - f!.x0).toBe(a!.x1 - a!.x0 + 20 * 0.2)
    text.dispose()
  })

  it('finds the baseline from the bottom of the box', async () => {
    const text = new DomText(element('a'))
    await text.ready
    const { y0 } = quads(text)[0]!
    // Chrome adds the hyphen of the line before to the box of the letter after it.
    layOut(() => [box(120, 5, 55), box(0, LETTER)])
    await text.rebuild()
    expect(quads(text)[0]!.y0).toBe(y0)
    text.dispose()
  })

  it('leaves out the empty box that Safari adds where the direction changes', async () => {
    // "a של" on an English page: the first Hebrew letter stands on the right of the second.
    const place = (start: number) => box([0, 1, 3, 2][start]! * LETTER, LETTER)
    layOut(place)
    const text = new DomText(element('a של'))
    await text.ready
    const right = quads(text)
    // At the end of the text before it, on the left…
    layOut((start, end) => (start === 2 && end > 2 ? [box(20, 0), place(2)] : place(start)))
    await text.rebuild()
    expect(quads(text)).toEqual(right)
    // …or on the line above.
    layOut((start, end) => (start === 2 && end > 2 ? [box(5, 0, 55), place(2)] : place(start)))
    await text.rebuild()
    expect(quads(text)).toEqual(right)
    // A mark of direction can have nothing else.
    layOut(() => [box(0, 0), box(20, 0)])
    await text.rebuild()
    expect(quads(text)).toEqual([])
    text.dispose()
  })

  it('ignores empty boxes and subpixel caret rounding together', async () => {
    layOut((start, end) =>
      start === end ? box(50, 0) : [box(0, 0), box(40, LETTER, 80.25), box(0, 0)],
    )
    const text = new DomText(element('ש'))
    await text.ready
    expect(quads(text)[0]!.x0).toBe(40 - 9 / 4)
    expect(drawn()[0]!.direction).toBe('rtl')
    text.dispose()
  })

  it('keeps the first visible edge and last baseline when boxes span lines', async () => {
    layOut((start, end) =>
      start === end ? box(50, 0) : [box(0, 0), box(10, LETTER, 55), box(30, LETTER), box(50, 0)],
    )
    const text = new DomText(element('اب'))
    await text.ready
    expect(quads(text)[0]).toMatchObject({ x0: 10 - 9 / 4, y0: 90 - 80 + 5 - 25 / 4 })
    text.dispose()
  })

  it('starts a word at the leftmost of its boxes, in any order', async () => {
    // An Arabic word with digits: they stand on its left. Chrome goes from left to right, Firefox
    // from the first letter on.
    const boxes = [box(30, 20), box(50, 40)]
    layOut(() => box(30, 60))
    const text = new DomText(element('عام٢٥'))
    await text.ready
    const whole = quads(text)
    expect(whole).toHaveLength(1)
    for (const order of [boxes, boxes.toReversed()]) {
      layOut(() => order.map((one) => ({ ...one })))
      await text.rebuild()
      expect(quads(text)).toEqual(whole)
    }
    text.dispose()
  })

  it('draws each letter of a style once and skips spaces', async () => {
    const text = new DomText(element('to  tot'))
    await text.ready
    expect(drawn().map((draw) => draw.text)).toEqual(['t', 'o'])
    expect(quads(text)).toHaveLength(5)
    text.dispose()
  })

  it('reads fonts, sizes and any CSS colour of nested elements', async () => {
    const root = element('a<b>a</b>')
    styles.set(root.querySelector('b')!, {
      fontVariantCaps: 'small-caps',
      fontWeight: '700',
      fontSize: '128px',
      color: 'rgb(255, 128, 0, 51)',
    })
    const text = new DomText(root)
    await text.ready
    // At the size of the page, for fonts whose letters change with it, and enlarged: four times,
    // but within 256 texels per em.
    expect(drawn().map(({ font, scale }) => [font, scale])).toEqual([
      ['normal normal 400 20px Test', 4],
      ['small-caps normal 700 128px Test', 2],
    ])
    const color = text.geometry.getAttribute('color')
    expect([...color.array.slice(0, 4)]).toEqual([0, 0, 0, 255])
    expect([...color.array.slice(-4)]).toEqual([255, 128, 0, 51])
    text.dispose()
  })

  it('keeps the font of text in capitals that a canvas does not know', async () => {
    const text = new DomText(element('a', { fontVariantCaps: 'petite-caps', fontWeight: '700' }))
    await text.ready
    expect(drawn()[0]!.font).toBe('normal 700 20px Test')
    text.dispose()
  })

  it('keeps the angle of slanted letters, and upright ones apart from them', async () => {
    const root = element('<i>a</i>a')
    styles.set(root.querySelector('i')!, { fontStyle: 'oblique 10deg' })
    const text = new DomText(root)
    await text.ready
    expect(drawn().map((draw) => draw.font)).toEqual([
      'normal oblique 10deg 400 20px Test',
      'normal normal 400 20px Test',
    ])
    text.dispose()
  })

  it('draws headlines as sharp as the screen, and a little above', async () => {
    vi.stubGlobal('devicePixelRatio', 2)
    const text = new DomText(element('a', { fontSize: '200px' }))
    await text.ready
    // Browsers draw exact outlines from 256 px on the page but only above that on a canvas.
    expect(drawn()[0]!.scale).toBeCloseTo(2.01)
    text.dispose()
  })

  it.each([
    ['letters with their marks', 'e\u0301x', {}, ['e\u0301', 'x']],
    ['f-ligatures', 'office', {}, ['o', 'ffi', 'c', 'e']],
    ['spaced letters', 'fi', { letterSpacing: '2px' }, ['f', 'i']],
    ['Arabic words', 'نص عربي', {}, ['نص', 'عربي']],
    // Firefox measures text of both directions too narrow.
    ['Arabic before Latin letters', 'الـ5G', {}, ['الـ', '5', 'G']],
    ['Thai words', 'สวนเงียบ', {}, ['สวน', 'เงียบ']],
    ['Japanese characters', '朝の庭', {}, ['朝', 'の', '庭']],
    ['emoji of several characters', 'x👍🏽👨‍👩‍👧🇫🇷🇯🇵', {}, ['x', '👍🏽', '👨‍👩‍👧', '🇫🇷', '🇯🇵']],
    ['capitals', 'aß', { textTransform: 'uppercase' }, ['A', 'SS']],
    ['small letters', 'AB', { textTransform: 'lowercase' }, ['a', 'b']],
    ['capitalized words', 'on the', { textTransform: 'capitalize' }, ['O', 'n', 'T', 'h', 'e']],
    ['a capital in a ligature', 'flat', { textTransform: 'capitalize' }, ['Fl', 'a', 't']],
    ['ligatures at a spacing of zero', 'fi', { letterSpacing: '0px' }, ['fi']],
    ['spaced Vietnamese letters', 'VIỆT', { letterSpacing: '2px' }, ['V', 'I', 'Ệ', 'T']],
  ])('draws %s as the page does', async (_name, html, style, expected) => {
    const text = new DomText(element(html, style))
    await text.ready
    expect(drawn().map((draw) => draw.text)).toEqual(expected)
    // A right-to-left page would otherwise align the letters to the right of the pen.
    expect(new Set(drawn().map((draw) => draw.align))).toEqual(new Set(['left']))
    text.dispose()
  })

  it('turns brackets the way the letters around them read', async () => {
    // An English page with a word of Hebrew: its letters go left, and start on the right.
    layOut((start, end) => {
      if (start < 3) return box(start * LETTER, LETTER)
      return box((8 - start) * LETTER + (end > start ? 0 : LETTER), LETTER)
    })
    const text = new DomText(element('a (של)'))
    await text.ready
    expect(drawn().map(({ text: letter, direction }) => [letter, direction])).toEqual([
      ['a', 'ltr'],
      ['(', 'ltr'],
      ['ש', 'rtl'],
      ['ל', 'rtl'],
      [')', 'rtl'],
    ])
    // Firefox mirrors a bracket only beside a right-to-left character. The others go without:
    // Chrome and Safari would load the Arabic file of a web font for it.
    expect(canvases[0]!.draws.map((draw) => draw.text.endsWith(MARK))).toEqual([
      false,
      false,
      true,
      true,
      true,
    ])
    text.dispose()

    // Safari rounds the box of a letter, but not that of a bracket that stands alone.
    canvases.length = 0
    layOut((start, end) => (end > start ? box(0, LETTER, 79.6) : box(LETTER, 0)))
    const alone = new DomText(element('('))
    await alone.ready
    expect(drawn().map((draw) => draw.direction)).toEqual(['rtl'])
    alone.dispose()

    // Firefox puts the start of a line at the end of the line before: the element decides.
    canvases.length = 0
    layOut((start, end) => box(end > start ? 0 : 50, LETTER, 80 + 25 * end))
    const lines = new DomText(element('(['))
    await lines.ready
    expect(drawn().map((draw) => draw.direction)).toEqual(['ltr', 'ltr'])
    lines.dispose()
  })

  it('spaces letters and picks their shapes as the page does', async () => {
    const root = element('直<b lang="ja">直</b>')
    root.lang = 'zh'
    styles.set(root.querySelector('b')!, { letterSpacing: '2px' })
    const text = new DomText(root)
    await text.ready
    // Two drawings: Chinese and Japanese write this character differently.
    expect(drawn().map(({ lang, spacing }) => [lang, spacing])).toEqual([
      ['zh', '0px'],
      ['ja', '2px'],
    ])
    text.dispose()
  })

  it('reads the language of the page from inside a shadow root', async () => {
    document.documentElement.lang = 'ja'
    const source = element('直')
    document.body
      .appendChild(document.createElement('div'))
      .attachShadow({ mode: 'open' })
      .append(source)
    const text = new DomText(source)
    await text.ready
    expect(drawn()[0]!.lang).toBe('ja')
    document.documentElement.removeAttribute('lang')
    text.dispose()
  })

  it('pulls an opening bracket back by the blank the browser trimmed', async () => {
    const plain = new DomText(element('文'))
    const bracket = new DomText(element('「'))
    await Promise.all([plain.ready, bracket.ready])
    // Both are half an em wide in this font, so a letter of 10 px is not trimmed…
    expect(quads(bracket)[0]!.x0).toBe(quads(plain)[0]!.x0)
    // …nor is one of 9 px, moved closer by kerning…
    layOut(() => box(0, 9))
    await Promise.all([plain.rebuild(), bracket.rebuild()])
    expect(quads(bracket)[0]!.x0).toBe(quads(plain)[0]!.x0)
    // …and one of 6 px lost 4 px on its left.
    layOut(() => box(0, 6))
    await Promise.all([plain.rebuild(), bracket.rebuild()])
    expect(quads(bracket)[0]!.x0).toBe(quads(plain)[0]!.x0 - 4)
    plain.dispose()
    bracket.dispose()
  })

  it('starts a new row in the texture after 2000 texels, and widens for a longer word', async () => {
    const letters = Array.from({ length: 40 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join('')
    const text = new DomText(element(letters))
    await text.ready
    const { canvas } = canvases[0]!
    // 28 cells of 74 texels fit in one row.
    expect(canvas.width).toBe(28 * 74)
    expect(canvas.height).toBe(2 * 90)
    expect(new Set(drawn().map((draw) => draw.y))).toEqual(new Set([65, 155]))
    text.dispose()

    canvases.length = 0
    const word = new DomText(element('ا'.repeat(40), { fontSize: '64px' }))
    await word.ready
    expect(canvases[0]!.canvas.width).toBe(40 * 128 + 18 + 47)
    word.dispose()
  })

  it('draws many different letters coarser rather than past the textures of a GPU', async () => {
    const letters = Array.from({ length: 1500 }, (_, i) => String.fromCodePoint(0x4e00 + i))
    const text = new DomText(element(letters.join(''), { fontSize: '64px' }))
    await text.ready
    const { canvas } = canvases[0]!
    expect(drawn()).toHaveLength(1500)
    expect(drawn()[0]!.scale).toBeLessThan(4)
    expect(canvas.height).toBeGreaterThan(2048)
    expect(canvas.height).toBeLessThanOrEqual(4096)
    // The letters keep their places.
    expect(quads(text)[1]!.x0 - quads(text)[0]!.x0).toBeCloseTo(LETTER, 4)
    text.dispose()
  })

  it('leaves out text for screen readers only, unless the whole element is hidden so', async () => {
    const root = element('Go<b><i>now</i></b>')
    // `.sr-only` and its like are boxes of one pixel, with whatever they hold.
    let height = 1
    Object.defineProperties(root.querySelector('b')!, {
      clientWidth: { value: 1 },
      clientHeight: { get: () => height },
    })
    const text = new DomText(root)
    await text.ready
    expect(drawn().map((draw) => draw.text)).toEqual(['G', 'o'])
    // A column of single letters is 1 px wide too, and taller.
    height = 60
    await text.rebuild()
    expect(drawn().map((draw) => draw.text)).toEqual(['G', 'o', 'n', 'w'])
    text.dispose()

    canvases.length = 0
    const hidden = element('now')
    Object.defineProperties(hidden, { clientWidth: { value: 1 }, clientHeight: { value: 1 } })
    const whole = new DomText(hidden)
    await whole.ready
    expect(drawn().map((draw) => draw.text)).toEqual(['n', 'o', 'w'])
    whole.dispose()
  })

  it('draws nothing for an empty or unrendered element, with a valid texture', async () => {
    layOut(() => box(0, 0))
    const text = new DomText(element('gone'))
    await text.ready
    expect(quads(text)).toEqual([])
    expect(canvases[0]!.canvas).toMatchObject({ width: 1, height: 1 })
    text.dispose()
  })

  it('reads the element again on rebuild and frees the earlier letters', async () => {
    const root = element('one')
    const text = new DomText(root, { opacity: 0.5 })
    await text.ready
    expect(text.material.opacity).toBe(0.5)
    const freed = vi.fn()
    text.geometry.addEventListener('dispose', freed)
    root.textContent = 'eleven'
    await text.rebuild()
    expect(quads(text)).toHaveLength(6)
    expect(freed).toHaveBeenCalledOnce()
    text.dispose()
    expect(root.isConnected).toBe(true)
  })

  it('maps texels to the texture with the first row on top', async () => {
    const text = new DomText(element('ab'))
    await text.ready
    const uv = text.geometry.getAttribute('uv')
    const position = text.geometry.getAttribute('position')
    const { x0, y1 } = quads(text)[0]!
    const corner = [0, 1, 2, 3, 4, 5].find(
      (i) => position.getX(i) === x0 && position.getY(i) === y1,
    )
    expect([uv.getX(corner!), uv.getY(corner!)]).toEqual([0, 0])
    expect(Math.max(...uv.array)).toBe(canvases[0]!.canvas.width)
    const texture = textures(text)[0]!
    expect(texture.flipY).toBe(false)
    expect(texture.repeat.x).toBeCloseTo(1 / canvases[0]!.canvas.width)
    expect(texture.repeat.y).toBeCloseTo(1 / canvases[0]!.canvas.height)
    text.dispose()
  })
})

/** The textures a material's colour graph reads. */
function textures(text: DomText | Text): Texture[] {
  const found = new Set<Texture>()
  ;(
    text.material.colorNode as unknown as { traverse(visit: (node: unknown) => void): void }
  ).traverse((node) => {
    const { value } = node as { value?: Texture }
    if (value?.isTexture) found.add(value)
  })
  return [...found]
}
