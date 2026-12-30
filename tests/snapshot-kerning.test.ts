import { afterEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'

interface Box {
  readonly left: number
  readonly width: number
  readonly top?: number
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
        return box ? domRect(box.left, box.top ?? 0, box.width, 340) : domRect(0, 0, 0, 0)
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
      for (let from = 0; from < index; from++)
        width += kerning[characters.slice(from, index + 1).join('')] ?? 0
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
  /** The place and the width of each letter of a word, whose letters have these boxes. */
  const lettersIn = (word: string, boxes: readonly Box[]): number[][] => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<h1 data-sdf-block style="font: 40px KernTest">${word}</h1>`
    for (const element of [root, root.firstElementChild!]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(domRect(0, 0, 400, 340))
    }
    const { firstChild } = root.firstElementChild!
    installRangeBoxes((firstChild!.firstChild ?? firstChild) as Text, boxes)
    const { glyphs } = collectDomSnapshot(root, { textSelector: 'h1', bakeSize: 64 })
    return glyphs.map((glyph) => [glyph.originX, glyph.advance].map((x) => Number(x.toFixed(2))))
  }
  /** The same with boxes of these widths. */
  const lettersOf = (word: string, widths: readonly number[]): number[][] => {
    let left = 0
    return lettersIn(
      word,
      widths.map((width) => ({ left: (left += width) - width, width })),
    )
  }

  it('ends where the page ends it after a split legacy kern', () => {
    installCanvas({ T: 24.44, o: 22.24 }, { To: -4.4 })
    expect(lettersOf('To', [22.24, 20.04])).toEqual([
      [0, 20.04],
      [20.04, 22.24],
    ])
  })

  /** Boxes as Chrome gives them: from and to a whole 1/64 px, or empty. */
  const boxesOf = (...edges: number[]): Box[] =>
    edges.slice(1).map((right, i) => {
      const left = Math.floor(edges[i]! * 64) / 64
      return { left, width: right > edges[i]! ? Math.ceil(right * 64) / 64 - left : 0 }
    })
  const near = (places: readonly number[]) => places.map((x) => expect.closeTo(x, 1) as number)
  /** The edges of the equal parts that a browser gives to the letters of a ligature. */
  const parts = (width: number, count: number): number[] =>
    Array.from({ length: count + 1 }, (_, i) => (i * width) / count)
  const placesOf = (word: string, boxes: readonly Box[]): number[] =>
    lettersIn(word, boxes).map(([left]) => left!)

  // Chrome 153 on macOS, 40 px.
  const gillSans = { f: 10, i: 8.77, l: 8.77 }
  const helvetica = { f: 11.84, i: 8.88, l: 8.88, T: 22.96, o: 22.96 }
  const hiragino = { f: 17.36, i: 9.94, l: 9.72 }

  it.each([
    // The canvas has 1.23 px more between the letters than they have on their own.
    ['Gill Sans', 'fi', gillSans, { fi: 1.23 }, 20, [0, 11.23]],
    ['Helvetica Neue', 'fi', helvetica, {}, 20.72, [0, 11.84]],
    ['Helvetica Neue', 'ffi', helvetica, { ff: -0.6 }, 31.96, [0, 11.24, 23.08]],
    ['Helvetica Neue', 'ffl', helvetica, { ff: -0.6 }, 31.96, [0, 11.24, 23.08]],
    ['Hiragino Sans', 'fl', hiragino, { fl: -1.32 }, 25.76, [0, 16.04]],
    ['Hiragino Sans', 'ffi', hiragino, { ff: -4.08, fi: -1.46 }, 39.12, [0, 13.28, 29.18]],
  ])(
    'puts the letters of a ligature where they are: %s, "%s"',
    (_, word, advances, kerning, width, places) => {
      installCanvas(advances, kerning)
      const letters = lettersIn(word, boxesOf(...parts(width, word.length)))
      expect(letters.map(([left]) => left)).toEqual(near(places))
      // Each one ends where the next begins, and the last one with the ligature.
      const ends = letters.map(([left, advance]) => left! + advance!)
      expect(ends).toEqual(near([...places.slice(1), width]))
    },
  )

  it('puts the letters of a ligature that is kerned with the letter before where they are', () => {
    // Half of the kerning lies in the box of the ligature, as in "affluent" in Hoefler Text.
    installCanvas({ a: 19, f: 13.4, l: 10.36 }, { af: -0.38, ff: -2.16, fl: -0.36 })
    const edges = parts(34.45, 3).map((x) => 18.81 + x)
    expect(placesOf('affl', boxesOf(0, ...edges))).toEqual(near([0, 18.62, 29.86, 42.9]))
  })

  it.each([
    // Chrome gives the soft hyphen a part, too, and Firefox does not.
    ['a part of the box', 'f\xadi', parts(25.84, 3), [0, 15.9, 15.9]],
    ['no box', 'f\xadi', [0, 12.92, 12.92, 25.84], [0, 15.9]],
    ['a part of three letters', 'f\xadfi', parts(39.12, 4), [0, 13.28, 13.28, 29.18]],
  ])('puts the letters around a soft hyphen with %s where they are', (_, word, edges, places) => {
    installCanvas(hiragino, { ff: -4.08, fi: -1.46 })
    const letters = lettersIn(word, boxesOf(...edges))
    expect(letters.map(([left]) => left)).toEqual(near(places))
    expect(letters.at(-1)![1]).toBeCloseTo(9.94, 1)
  })

  it('draws the second glyph of a pair that is kerned across a soft hyphen in its place', () => {
    installCanvas(helvetica, { To: -4.44 })
    expect(placesOf('T\xado', boxesOf(0, 20.74, 20.74, 41.48))).toEqual(near([0, 18.52]))
  })

  it.each([
    ['two letters that only look like one', 'fl', { f: 24, l: 24 }, [0, 27.12, 54.24], [0, 27.12]],
    ['letters that are as wide by themselves', 'fo', { f: 12, o: 12 }, [0, 12, 24], [0, 12]],
    ['a pair without an "f"', 'xy', { x: 10, y: 14 }, [0, 12, 24], [0, 12]],
    ['a space after an "f"', 'f i', { f: 10, ' ': 6, i: 14 }, [0, 10, 20, 30], [0, 20]],
  ])('leaves %s in its boxes', (_, word, advances, edges, places) => {
    // The page can be zoomed, and then draws its letters wider than the canvas.
    installCanvas(advances, {})
    expect(placesOf(word, boxesOf(...edges))).toEqual(near(places))
  })

  it('leaves the letters of a monospaced font exactly in their boxes', () => {
    installCanvas({ f: 24.08, i: 24.08 }, {})
    expect(placesOf('fi', boxesOf(0, 24.08, 48.16))).toEqual([0, 24.08])
  })

  it.each([
    ['in one element', [0, 13.32, 25.42, 37.52]],
    ['with the "i" in another element', [0, 13.32, 37.52, 37.52]],
  ])('leaves the first "f" of "ffi" alone where only "fi" is a ligature, %s', (_, edges) => {
    // As in Palatino, which joins "ff" too, but not before an "i".
    installCanvas({ f: 13.32, i: 11.64 }, { ff: -0.7, fi: -0.76, ffi: 0.7 })
    expect(placesOf('ffi', boxesOf(...edges))).toEqual(near([0, 13.3, 25.9]))
  })

  it('kerns a pair that is followed by another kerned one', () => {
    // Half of the second kerning lies in the box of the "i", which is not its place.
    installCanvas({ f: 10, i: 10, x: 10 }, { fi: -2, ix: -0.2 })
    expect(placesOf('fix', boxesOf(0, 9, 17.9, 27.8))).toEqual(near([0, 8, 17.8]))
  })

  it('leaves letters of one width in their boxes when they are spaced', () => {
    installCanvas({ f: 20, t: 20 }, {})
    const word = '<span style="letter-spacing: 0.15px">ft</span>'
    expect(placesOf(word, boxesOf(0, 20.15, 40.3))).toEqual([0, 20.14])
  })

  it('leaves the letters of a long word in their boxes where a GPOS kern makes one narrow', () => {
    installCanvas({ f: 12, o: 20, n: 20, m: 30, a: 18, V: 22 }, { aV: -0.6 })
    const edges = [0, 12, 32, 52, 72, 102, 119.4, 141.4]
    expect(placesOf('fonomaV', boxesOf(...edges))).toEqual(near(edges.slice(0, -1)))
  })

  it('leaves an "f" at the end of a line where it is', () => {
    installCanvas(gillSans, { fi: 1.23 })
    const boxes = [
      { left: 0, width: 10 },
      { left: 10, width: 10, top: 340 },
    ]
    expect(placesOf('fi', boxes)).toEqual([0, 10])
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
