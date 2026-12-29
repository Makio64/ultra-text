import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'

const LINE = 20
const WIDTH = 200
const LEFT = 10.4
const HYPHEN = 5.3
const TEXT = 'We find AVA in a wild office field if it is still lit. (11) Tiny mills will fill it'
const SPACED =
  'We  find AVA in a\u00a0wild office  field if it is\u00a0still lit. (11)  Tiny mills will  fill it'
const JAPANESE =
  '小さな庭です、AVA fill朝の声が庭★です。office 庭です朝の庭です。 庭の声 です朝の庭です。'

const rect = (left: number, top: number, right: number, height = LINE): DOMRect =>
  ({
    left,
    top,
    right,
    height,
    width: right - left,
    bottom: top + height,
    x: left,
    y: top,
  }) as DOMRect

/** What a canvas measures: uneven widths, "AV", "A " and "です" kerned, "fi" and "ffi" joined. */
const measure = (text: string): number => {
  const count = (part: string): number => text.split(part).length - 1
  let width = 0 - count('AV') - count('A ') * 0.7 - count('です') * 1.4
  width -= count('fi') * 0.6 + count('ffi') * 0.45
  for (const letter of text) {
    if (letter === '-') width += HYPHEN
    else if (letter > '\u2e80') width += 13.3
    else if (letter !== '\u00ad')
      width += letter === ' ' ? 4.1 : /[il.,]/.test(letter) ? 3.37 : 8.23
  }
  return width
}

type Box = [left: number, right: number, line: number]
type Layout = [letters: (Box | undefined)[], boxes: Box[]]

/** Where Safari paints the letters, and the boxes it gives for whole lines, or words. */
function layOut({ data, parentElement }: Text): Layout {
  const { fontSizeAdjust, letterSpacing, textAlign, whiteSpace, wordSpacing } = parentElement!.style
  const spacing = parseFloat(letterSpacing) || 0
  const wordGap = parseFloat(wordSpacing) || 0
  const keepsSpaces = whiteSpace === 'pre-wrap'
  const tab = 8 * measure(' ')
  const width = (text: string): number =>
    // Spaced letters are not joined.
    measure(spacing ? text.replaceAll('fi', 'f\u00adi') : text) *
    (fontSizeAdjust === '0.6' ? 1.13 : 1)

  /** Spaces that collapse take the room of one. */
  const isAgain = (last: string, letter: string): boolean => !keepsSpaces && last + letter === '  '

  /** The places of the letters of a line, its end, and the number of its gaps. */
  const place = (text: string, spread = 0, painted = false): [number[], number, number] => {
    const lefts: number[] = []
    let part = ''
    let x = LEFT
    let gaps = 0
    let open = true
    for (const letter of text) {
      const last = part.at(-1) ?? ''
      // Nothing is kerned after a tab or over a soft hyphen, nor kana as the line is laid out.
      if (/[\t\u00ad]/.test(last) || (!painted && /[\u3041-\u30ff]{2}/.test(last + letter)))
        part = ''
      const sign = letter > '\u2e80'
      if (sign && !open) {
        x += spread
        gaps++
      }
      if (isAgain(last, letter)) {
        lefts.push(x)
        continue
      }
      const space = letter === ' ' || letter === '\u00a0'
      if (space) x += wordGap
      const kerning = part ? width(part + letter) - width(part) - width(letter) : 0
      lefts.push(x + kerning)
      x += letter === '\t' ? tab - (x % tab) : kerning + width(letter)
      x += letter === '\u00ad' ? 0 : spacing
      part += letter
      open = sign || space
      if (open) {
        x += spread
        gaps++
      }
    }
    return [lefts, open ? x - spread : x, open ? gaps - 1 : gaps]
  }

  const letters: Layout[0] = []
  const boxes: Box[] = []
  const pieces = data.split(
    /(?<=\n)|(?<=[ \u00ad\u3041-\u9fff])(?=[^ \n、。])|(?<=\S)(?=[\u3041-\u9fff])/,
  )
  for (let line = 0; pieces.length; line++) {
    let text = pieces.shift()!
    // A word is as wide as with the space after it, also at the end of a line.
    const natural = (end: string): number => {
      const word = end.trimEnd()
      const kerning = end[word.length] === ' ' ? width(`${word} `) - width(word) - width(' ') : 0
      const hyphen = pieces.length && word.endsWith('\u00ad') ? HYPHEN + spacing : 0
      return place(word)[1] + kerning + hyphen - LEFT
    }
    while (pieces.length && !text.endsWith('\n') && natural(text + pieces[0]!) <= WIDTH)
      text += pieces.shift()!
    const justified = textAlign === 'justify' && pieces.length > 0 && !text.endsWith('\n')
    // Spaces at the end hang over a justified line, and lie inside another, where they are kept.
    const shown = keepsSpaces && !justified ? text.replace('\n', '') : text.trimEnd()
    const hangs = keepsSpaces && justified && shown !== text
    const [, plain, gaps] = place(shown)
    let room = natural(text)
    if (justified) room = WIDTH - (hangs ? wordGap : 0)
    else if (shown.endsWith(' ')) room = plain - LEFT
    const spread = justified ? (room - natural(text)) / gaps : 0
    const [painted, end] = place(shown, spread, true)
    const right = LEFT + room
    let left = LEFT
    let shift = 0
    const from = letters.length
    for (const [i, start] of place(shown, spread)[0].entries()) {
      const again = isAgain(shown[i - 1] ?? '', shown[i]!)
      if (again || (wordGap && shown[i] === ' ' && shown[i - 1] !== ' ')) {
        // The box of a word begins with the space before it, after the spacing. The second of two
        // spaces that collapse begins another box, too.
        if (i) boxes.push([left, start - (again ? 0 : wordGap), line])
        left = start
        shift = start - painted[i]!
      }
      letters.push([painted[i]! + shift, (painted[i + 1] ?? end) + shift, line])
    }
    boxes.push([left, right, line])
    for (const [i, letter] of Array.from(shown).entries()) {
      if (letter !== '\u00ad') continue
      // A soft hyphen has half the box of the letter before, and at the end of a line a hyphen.
      const box = letters[from + i - 1]!
      const next = letters[from + i + 1]?.[0]
      const half = (box[0] + (next ?? end)) / 2
      letters[from + i] = [half, next ?? right, line]
      box[1] = half
    }
    const space: Box = [right + wordGap, right + wordGap + measure(' '), line]
    if (hangs) boxes.push(space)
    if (text.endsWith('\n')) boxes.push([right, right, line])
    for (let i = shown.length; i < text.length; i++) letters.push(hangs ? space : undefined)
  }
  return [letters, boxes]
}

/** The first letter and the length of the ligature that the letter at `index` is part of. */
const ligatureAt = (node: Text, index: number): [first: number, length: number] => {
  if (!node.parentElement!.style.letterSpacing) {
    for (const { 0: letters, index: first } of node.data.matchAll(/f?fi/g)) {
      if (index >= first && index < first + letters.length) return [first, letters.length]
    }
  }
  return [index, 1]
}

describe('Safari, which rounds the boxes of letters to whole pixels', () => {
  const layouts = new Map<Node, Layout>()
  const context = {
    font: '',
    letterSpacing: '0px',
    measureText: (text: string) => ({
      width: measure(text),
      fontBoundingBoxAscent: 15,
      fontBoundingBoxDescent: 5,
    }),
  }
  /** The height of a line of 10.3 px: Safari no longer rounds it. */
  let height = 12.3

  beforeEach(() => {
    vi.stubGlobal('GestureEvent', () => undefined)
    vi.stubGlobal(
      'OffscreenCanvas',
      function () {
        return { getContext: () => context }
      }.bind(null),
    )
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as never)
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const rects = (): DOMRect[] => {
        const { startContainer, startOffset, endOffset } = range
        const node = (startContainer.firstChild ?? startContainer) as Text
        if (node.parentElement!.style.fontSize === '10.3px') return [rect(0, 0, 5, height)]
        const [letters, boxes] = layouts.get(node) ?? layOut(node)
        // Only the box of a whole line or word is exact. That of a letter ends no later.
        if (node !== startContainer || endOffset - startOffset === node.length)
          return boxes.map(([left, right, line]) => rect(left, line * LINE, right))
        // The letters of a ligature share its box, each the same part.
        const [first, length] = ligatureAt(node, startOffset)
        const letter = letters[first]
        if (!letter) return []
        const [start, , line] = letter
        const part = (letters[first + length - 1]![1] - start) / length
        const left = start + (startOffset - first) * part
        const right = left + part
        const box = boxes.findLast((other) => other[2] === line && other[0] <= left + 0.01)!
        return [rect(Math.floor(left), line * LINE, Math.min(Math.ceil(right), box[1]))]
      }
      Object.defineProperties(range, {
        getBoundingClientRect: { value: () => rects()[0] ?? rect(0, 0, 0, 0) },
        getClientRects: { value: rects },
      })
      return range
    })
  })

  afterEach(() => {
    layouts.clear()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    document.body.replaceChildren()
  })

  const page = (style: string, html: string, scale = 1): HTMLElement => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font: 16px Arial; ${style}">${html}</p>`
    for (const element of [root, root.firstElementChild as HTMLElement]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(rect(0, 0, WIDTH, 100))
      Object.defineProperty(element, 'offsetWidth', { value: WIDTH / scale })
    }
    return root
  }

  /** Where the letters stand in a capture, and where a browser would paint them. */
  const places = (style: string, text = TEXT, scale = 1): [found: number[], exact: number[]] => {
    const root = page(style, text, scale)
    const [letters] = layOut(root.firstElementChild!.firstChild as Text)
    const exact: number[] = []
    for (const [i, letter] of Array.from(text).entries()) {
      const box = letters[i]
      const hyphen = letter === '\u00ad' && box && box[2] !== letters[i + 1]?.[2]
      if (!/\s|\u00ad/.test(letter)) exact.push(box![0])
      // Where the letter before it ends.
      else if (hyphen) exact.push(2 * box[0] - letters[i - 1]![0])
    }
    const read = (): number[] => collectDomSnapshot(root).glyphs.map((glyph) => glyph.originX)
    const found = read()
    expect(found).toHaveLength(exact.length)
    // The next capture takes the places that the first one has read.
    expect(read()).toEqual(found)
    return [found, exact]
  }
  const farthest = ([found, exact]: [number[], number[]]): number =>
    Math.max(...found.map((x, i) => Math.abs(x - exact[i]!)))

  it.each([
    ['white-space: pre-wrap', TEXT],
    ['white-space: pre-wrap; letter-spacing: 0.7px', TEXT],
    ['white-space: pre-wrap; word-spacing: 3px', SPACED],
    ['white-space: pre-wrap', TEXT.replaceAll('ll', 'l\u00adl')],
    ['white-space: pre-wrap', '\tfind\tAVA\tin a wild\t\tfield'],
    ['text-transform: lowercase', TEXT.toLowerCase()],
    ['font-feature-settings: "ss01"', TEXT],
    ['text-align: justify', TEXT],
    ['text-align: justify', SPACED],
    ['text-align: justify; word-spacing: -1.3px', SPACED],
    ['text-align: justify; letter-spacing: 0.7px', TEXT.replaceAll('i', 'i\u00ad')],
    ['text-align: justify; white-space: pre-wrap', `${SPACED} \n ${TEXT}`],
    ['text-align: justify; white-space: pre-wrap; word-spacing: 3px', SPACED],
    ['text-align: justify', JAPANESE],
    ['text-align: justify; word-spacing: 3px', JAPANESE],
    ['text-align: justify; white-space: pre-wrap', JAPANESE],
  ])('puts letters where the page paints them with %s', (style, text) => {
    expect(farthest(places(style, text))).toBeLessThan(0.01)
  })

  it('gives a letter its whole width before a soft hyphen, and keeps a hyphen that ends a line', () => {
    const root = page(
      'white-space: pre-wrap; text-align: justify',
      `${'AVA mil\u00adli\u00adfi'.repeat(4)}\u00ad`,
    )
    const { glyphs } = collectDomSnapshot(root)
    const text = glyphs.map((glyph) => glyph.glyphKey.split('\0')[1]).join('')
    expect(text).toBe('AVAmillifiAVAmillifiAVAmilli\u00adfiAVAmillifi')
    expect(glyphs[28]!.advance).toBeCloseTo(HYPHEN)
    expect(glyphs.at(-1)!.advance).toBeCloseTo(measure('i'))
  })

  it('ends a word where the space after it begins', () => {
    const root = page('font-feature-settings: "ss01"', 'AVA wifi will find A fi in AVA (11) hi')
    const text = root.firstElementChild!.firstChild as Text
    const [letters, lines] = layOut(text)
    const { glyphs } = collectDomSnapshot(root)
    let glyph = 0
    for (const [i, letter] of Array.from(text.data).entries()) {
      if (letter === ' ') {
        const { originX, advance, decorationWidth = advance } = glyphs[glyph - 1]!
        // A line ends there, too.
        const end = letters[i]?.[0] ?? lines[letters[i - 1]![2]]![1]
        expect(originX + decorationWidth).toBeCloseTo(end)
      } else glyph++
    }
  })

  it('has the gap before the first letter of an element in the box of that letter', () => {
    const root = page('text-align: justify', 'AV<b>庭の朝</b>')
    const [latin, japanese] = [...root.firstElementChild!.childNodes].map(
      (node) => (node.firstChild ?? node) as Text,
    )
    layouts.set(latin!, [
      [
        [LEFT, LEFT + 7.23, 0],
        [LEFT + 7.23, 25.86, 0],
      ],
      [[LEFT, 25.86, 0]],
    ])
    layouts.set(japanese!, [
      [
        [25.86, 49.16, 0],
        [49.16, 67.46, 0],
        [67.46, 80.76, 0],
      ],
      [[25.86, 80.76, 0]],
    ])
    const { glyphs } = collectDomSnapshot(root)
    expect(glyphs.map((glyph) => Number(glyph.originX.toFixed(2)))).toEqual([
      LEFT,
      17.63,
      25.86,
      49.16,
      67.46,
    ])
  })

  it('measures in the language of the page, with a canvas that leaves it again', () => {
    const languages: (string | undefined)[] = []
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      ...context,
      set font(_: string) {
        languages.push(document.querySelector('canvas')?.lang)
      },
    } as never)
    const root = page('white-space: pre-wrap', 'Yes, ですか')
    root.lang = 'ja'
    collectDomSnapshot(root)
    expect(languages).toContain('ja')
    expect(document.querySelector('canvas')).toBeNull()
  })

  it.each([
    [
      'leaves the baseline to the atlas where lines have the exact heights of fonts',
      12.3,
      undefined,
    ],
    ['takes the baseline of the canvas where the page rounds heights as well', 12, 5],
  ])('%s', async (_, lineHeight, baseline) => {
    height = lineHeight
    vi.stubGlobal('CanvasRenderingContext2D', () => undefined)
    vi.resetModules()
    const fresh = await import('../src/dom/snapshot.js')
    const { glyphs } = fresh.collectDomSnapshot(page('white-space: pre-wrap', 'Yes'))
    expect(glyphs.map((glyph) => glyph.baselineOffset)).toEqual([baseline, baseline, baseline])
    expect(document.documentElement.children).toHaveLength(2)
  })

  it('keeps every letter in its box when the canvas measures another width', () => {
    // The box of a ligature does not tell where its letters stand.
    const text = TEXT.replaceAll('fi', 'f')
    expect(farthest(places('white-space: pre-wrap; font-size-adjust: 0.6', text))).toBeLessThan(1)
  })

  it.each([
    ['a scaled element', 'white-space: pre-wrap', 0.5],
    ['full-width letters', 'text-transform: full-width', 1],
  ])('takes the boxes of %s as other browsers do', (_, style, scale) => {
    const [found] = places(style, TEXT, scale)
    Reflect.deleteProperty(globalThis, 'GestureEvent')
    expect(found).toEqual(places(style)[0])
  })
})
