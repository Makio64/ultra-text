import { afterEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'

interface Box {
  readonly left: number
  readonly width: number
}

function domRect(left: number, top: number, width: number, height: number): DOMRect {
  return {
    x: left,
    y: top,
    left,
    top,
    width,
    height,
    right: left + width,
    bottom: top + height,
    toJSON: () => ({ left, top, width, height }),
  }
}

/** Range boxes along one line, by the offset of each character in the block's text node. */
function installRangeBoxes(node: Text, boxes: readonly Box[]): void {
  const createRange = document.createRange.bind(document)
  vi.spyOn(document, 'createRange').mockImplementation(() => {
    const range = createRange()
    Object.defineProperty(range, 'getBoundingClientRect', {
      configurable: true,
      value: (): DOMRect => {
        const box = range.startContainer === node ? boxes[range.startOffset] : undefined
        return box ? domRect(box.left, 0, box.width, 340) : domRect(0, 0, 0, 0)
      },
    })
    return range
  })
}

/** Canvas stand-in: lone advances from a table, plus the pair kerning Canvas shapes in. */
function installCanvas(advances: Record<string, number>, kerning: Record<string, number>): void {
  const measure = (text: string) => {
    const characters = Array.from(text)
    let width = 0
    for (const [index, character] of characters.entries()) {
      width += advances[character] ?? 0
      if (index > 0) width += kerning[characters[index - 1]! + character] ?? 0
    }
    return width
  }
  const context = {
    font: '',
    letterSpacing: '0px',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    measureText: vi.fn((text: string) => ({
      width: measure(text),
      actualBoundingBoxAscent: 220,
      actualBoundingBoxDescent: 0,
      fontBoundingBoxAscent: 285,
      fontBoundingBoxDescent: 55,
    })),
  }
  // The capture measures kerning on an OffscreenCanvas, which a browser has and jsdom lacks.
  Object.defineProperty(window, 'OffscreenCanvas', {
    configurable: true,
    value: class {
      getContext() {
        return context
      }
    },
  })
}

function title(): { root: HTMLElement; text: Text } {
  const root = document.body.appendChild(document.createElement('section'))
  root.innerHTML =
    '<h1 data-sdf-block style="margin: 0; font: 700 300px/0.92 KernTest; letter-spacing: -9px; color: #fff">ULTRA</h1>'
  vi.spyOn(root, 'getBoundingClientRect').mockReturnValue(domRect(0, 0, 1750, 340))
  const block = root.firstElementChild!
  vi.spyOn(block, 'getBoundingClientRect').mockReturnValue(domRect(0, 0, 1750, 340))
  return { root, text: block.firstChild as Text }
}

const origins = (root: HTMLElement) =>
  collectDomSnapshot(root, { textSelector: 'h1', bakeSize: 64 }).glyphs.map((glyph) =>
    Number(glyph.originX.toFixed(1)),
  )

/** Lone advances of Helvetica Neue Bold at 300 px, as Chrome measured them. */
const ADVANCES = { U: 222.3, L: 177.9, T: 183.3, R: 216.6, A: 205.5 }

afterEach(() => {
  document.body.replaceChildren()
  Reflect.deleteProperty(window, 'OffscreenCanvas')
  vi.restoreAllMocks()
})

describe('Range capture of kerned pairs', () => {
  it('draws the second glyph of a split legacy kern where the browser draws it', () => {
    // Chrome 153 on macOS, Helvetica Neue Bold 300 px, letter-spacing -9 px: the L-T kerning
    // (-27.6) is split, -13.8 off the L's box and -13.8 off the T's, and the T's outline is
    // drawn a further 13.8 to the left of its box.
    const { root, text } = title()
    installRangeBoxes(text, [
      { left: 0, width: 213.3 },
      { left: 213.3, width: 155.1 },
      { left: 368.4, width: 160.5 },
      { left: 528.9, width: 207.6 },
      { left: 736.5, width: 196.5 },
    ])
    installCanvas(ADVANCES, { LT: -27.6 })
    expect(origins(root)).toEqual([0, 213.3, 354.6, 528.9, 736.5])
  })

  it('leaves a GPOS kern, which the boxes already show whole, where its box is', () => {
    const { root, text } = title()
    installRangeBoxes(text, [
      { left: 0, width: 213.3 },
      { left: 213.3, width: 141.3 },
      { left: 354.6, width: 174.3 },
      { left: 528.9, width: 207.6 },
      { left: 736.5, width: 196.5 },
    ])
    installCanvas(ADVANCES, { LT: -27.6 })
    expect(origins(root)).toEqual([0, 213.3, 354.6, 528.9, 736.5])
  })

  it('leaves text the page sets without kerning on its boxes, whatever Canvas kerns', () => {
    // `font-kerning: none`: the boxes show no kerning at all, while Canvas still kerns L-T.
    const { root, text } = title()
    installRangeBoxes(text, [
      { left: 0, width: 213.3 },
      { left: 213.3, width: 168.9 },
      { left: 382.2, width: 174.3 },
      { left: 556.5, width: 207.6 },
      { left: 764.1, width: 196.5 },
    ])
    installCanvas(ADVANCES, { LT: -27.6 })
    expect(origins(root)).toEqual([0, 213.3, 382.2, 556.5, 764.1])
  })

  it('leaves unkerned text on its boxes', () => {
    const { root, text } = title()
    installRangeBoxes(text, [
      { left: 0, width: 213.3 },
      { left: 213.3, width: 168.9 },
      { left: 382.2, width: 174.3 },
      { left: 556.5, width: 207.6 },
      { left: 764.1, width: 196.5 },
    ])
    installCanvas(ADVANCES, {})
    expect(origins(root)).toEqual([0, 213.3, 382.2, 556.5, 764.1])
  })
})

describe('Range capture of a word', () => {
  /** The place and the width of each letter of a word, whose letters have boxes of these widths. */
  const lettersOf = (word: string, widths: readonly number[]): number[][] => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<h1 data-sdf-block style="font: 40px KernTest">${word}</h1>`
    for (const element of [root, root.firstElementChild!]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(domRect(0, 0, 400, 340))
    }
    let left = 0
    const boxes = widths.map((width) => ({ left: (left += width) - width, width }))
    installRangeBoxes(root.firstElementChild!.firstChild as Text, boxes)
    const { glyphs } = collectDomSnapshot(root, { textSelector: 'h1', bakeSize: 64 })
    return glyphs.map((glyph) => [glyph.originX, glyph.advance].map((x) => Number(x.toFixed(2))))
  }

  it('ends where the page ends it after a split legacy kern', () => {
    installCanvas({ T: 24.44, o: 22.24 }, { To: -4.4 })
    expect(lettersOf('To', [22.24, 20.04])).toEqual([
      [0, 20.04],
      [20.04, 22.24],
    ])
  })

  it.each([
    ['fl', 12.88, [0, 16.04]],
    ['ffi', 13.04, [0, 13.28, 29.18]],
  ])('puts the letters of a ligature that looks like %s where they are', (word, part, places) => {
    // Chrome 153 on macOS, Hiragino Sans 40 px: every letter has the same part of the box.
    installCanvas({ f: 17.36, l: 9.72, i: 9.94 }, { ff: -4.08, fl: -1.32, fi: -1.46 })
    const letters = lettersOf(
      word,
      Array.from(word, () => part),
    )
    expect(letters.map(([left]) => left)).toEqual(places)
    expect(letters.at(-1)![1]).toBeCloseTo(word === 'fl' ? 9.72 : 9.94)
  })

  it.each(['fo', 'fl'])('leaves "%s" in its boxes where the page is zoomed', (word) => {
    // The canvas measures the letters at their size without the zoom of 1.13.
    installCanvas({ f: 24, o: 24, l: 24 }, {})
    expect(lettersOf(word, [27.12, 27.12]).map(([left]) => left)).toEqual([0, 27.12])
  })

  it('leaves a ligature that takes the whole room of its first letter in its boxes', () => {
    installCanvas({ f: 24, i: 24 }, { fi: -24 })
    expect(lettersOf('fi', [12, 12]).map(([left]) => left)).toEqual([0, 12])
  })
})

describe('Range capture of trimmed punctuation', () => {
  /** Captures one line of text of 20 px, whose letters have boxes of these widths. */
  const captureLine = (text: string, css: string, widths: readonly number[]) => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<h1 data-sdf-block style='font: 20px KernTest; ${css}'>${text}</h1>`
    for (const element of [root, root.firstElementChild!]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(domRect(0, 0, 400, 340))
    }
    let left = 0
    const boxes = widths.map((width) => {
      left += width
      return { left: left - width, width }
    })
    installRangeBoxes(root.firstElementChild!.firstChild as Text, boxes)
    return collectDomSnapshot(root, { textSelector: 'h1', bakeSize: 64 }).glyphs
  }

  it.each([
    ['a corner bracket after a full stop', '。「あ」', 20, 0, 0],
    ['a parenthesis with letter spacing', '」（あ）', 20, 2, 0],
    ['a full-width quote', '：“你”', 20, 0, 0],
    // The trimmed box gets its share of the added room.
    ['a bracket in a justified line', '。「あ」', 20, 0, 3],
    ['a bracket in a font with `size-adjust: 85%`', '。「あ」', 17, 0, 0],
  ])('draws %s where its ink is', (_name, characters, em, spacing, added) => {
    installCanvas(Object.fromEntries(Array.from(characters, (c) => [c, em])), {})
    // Chrome trims the empty left half of the bracket: its box starts at its ink.
    const wide = em + spacing + added
    const half = em / 2
    const glyphs = captureLine(characters, `letter-spacing: ${String(spacing)}px`, [
      wide,
      wide - half,
      wide,
      wide,
    ])
    const origins = [0, wide - half, 2 * wide - half, 3 * wide - half]
    expect(glyphs.map((glyph) => glyph.originX)).toEqual(origins)
    // `reflow` pulls the bracket back after its neighbour, and sets it whole at a line's start.
    expect(glyphs[1]).toMatchObject({ breakBefore: 'soft', gapBefore: -half })
    expect(glyphs.map((glyph) => glyph.advance)).toEqual([wide - half, wide, wide, wide])
  })

  it.each([
    [8, 2],
    // In a very wide font.
    [15, 3],
  ])('leaves a quote of %i px, kerned by %i, in its box', (width, kern) => {
    installCanvas({ '“': width, A: 13 }, { '“A': -kern })
    const glyphs = captureLine('“A', '', [width - kern, 13])
    expect(glyphs.map(({ originX }) => originX)).toEqual([0, width - kern])
  })

  it.each(['"halt"', '"palt"'])('leaves a bracket that %s makes narrow in its box', (feature) => {
    // An offscreen canvas lacks the setting that a canvas takes from its element.
    installCanvas({ あ: 20, '「': 20 }, {})
    const measureText = vi.fn((_text: string) => ({ width: 10 }))
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      const set = () => this.style.getPropertyValue('font-feature-settings') === feature
      return {
        canvas: this,
        lang: 'inherit',
        measureText: (text: string) => (set() ? measureText(text) : { width: 20 }),
      } as unknown as CanvasRenderingContext2D
    } as never)
    const glyphs = captureLine('あ「あ「', `font-feature-settings: ${feature}`, [20, 10, 20, 10])
    expect(glyphs.map(({ originX, advance }) => [originX, advance])).toEqual([
      [0, 20],
      [20, 10],
      [30, 20],
      [50, 10],
    ])
    expect(glyphs[1]!.gapBefore).toBe(0)
    // Measured once for all brackets of the font.
    expect(measureText.mock.calls).toEqual([['「']])
  })
})
