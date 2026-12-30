import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'

const LINE = 20
const LEFT = 10.4
const HYPHEN = 5.3
const TEXT = 'We find AVA in a wild office field if it is still lit. (11) Tiny mills will fill it'
const SPACED =
  'We  find AVA in a\u00a0wild office  field if it is\u00a0still lit. (11)  Tiny mills will  fill it'
const JAPANESE =
  '小さな庭です、AVA fill朝の声が庭★です。office 庭です朝の庭です。 庭の声 です朝の庭です。'
const MARKED = TEXT.replaceAll('e', 'e\u0301').replaceAll('a', 'a\u0308')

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

const widths = new Map<string, number>()
/** What a canvas measures: uneven widths, "AV", "A " and "です" kerned, "fi" and "ffi" joined. */
const measure = (text: string): number => {
  const known = widths.get(text)
  if (known !== undefined) return known
  const count = (part: string): number => text.split(part).length - 1
  let width = 0 - count('AV') - count('A ') * 0.7 - count('です') * 1.4
  width -= count('fi') * 0.6 + count('ffi') * 0.45
  for (const letter of text.replace(/\p{M}/gu, '')) {
    if (letter === '-') width += HYPHEN
    else if (letter > '\u2e80') width += 13.3
    else if (letter !== '\u00ad')
      width += letter === ' ' ? 4.1 : /[il.,]/.test(letter) ? 3.37 : 8.23
  }
  widths.set(text, width)
  return width
}

/** The room for a line. */
let lineWidth = 200

type Box = [left: number, right: number, line: number]
type Layout = [letters: (Box | undefined)[], boxes: Box[]]

/** Where Safari paints the letters, and the boxes it gives for whole lines, or words. */
function layOut({ data: source, parentElement }: Text): Layout {
  const { fontSizeAdjust, letterSpacing, textAlign, textTransform, whiteSpace, wordSpacing } =
    parentElement!.style
  const data = textTransform === 'uppercase' ? source.toUpperCase() : source
  const spacing = parseFloat(letterSpacing) || 0
  const wordGap = parseFloat(wordSpacing) || 0
  const keepsSpaces = whiteSpace === 'pre-wrap'
  const tab = 8 * measure(' ')
  const width = (text: string): number =>
    // Spaced letters are not joined.
    measure(spacing ? text.replaceAll('fi', 'f\u00adi') : text) * (Number(fontSizeAdjust) || 1)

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
    while (pieces.length && !text.endsWith('\n') && natural(text + pieces[0]!) <= lineWidth)
      text += pieces.shift()!
    const justified = textAlign === 'justify' && pieces.length > 0 && !text.endsWith('\n')
    // Spaces at the end hang over a justified line, and lie inside another, where they are kept.
    const shown = keepsSpaces && !justified ? text.replace('\n', '') : text.trimEnd()
    const hangs = keepsSpaces && justified && shown !== text
    const [, plain, gaps] = place(shown)
    let room = natural(text)
    if (justified) room = lineWidth - (hangs ? wordGap : 0)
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
  const { letterSpacing, textTransform } = node.parentElement!.style
  if (!letterSpacing && textTransform !== 'uppercase') {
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
  let reads = 0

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
        const { style } = node.parentElement!
        // The page has a size of its own for every element that does not insist on another.
        const insists = style.getPropertyPriority('font-size') === 'important'
        if (style.fontSize === '10.3px') return [rect(0, 0, 5, insists ? height : 12)]
        reads++
        const layout = layouts.get(node) ?? layOut(node)
        layouts.set(node, layout)
        const [letters, boxes] = layout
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
    lineWidth = 200
    layouts.clear()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    document.body.replaceChildren()
  })

  const page = (style: string, html: string, scale = 1): HTMLElement => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font: 16px Arial; ${style}">${html}</p>`
    for (const element of [root, root.firstElementChild as HTMLElement]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(rect(0, 0, lineWidth, 100))
      Object.defineProperty(element, 'offsetWidth', { value: lineWidth / scale })
    }
    return root
  }

  /** Where the letters stand in a capture, and where a browser would paint them. */
  const places = (style: string, text = TEXT, scale = 1): [found: number[], exact: number[]] => {
    const root = page(style, text, scale)
    const node = root.firstElementChild!.firstChild as Text
    const layout = layOut(node)
    layouts.set(node, layout)
    const [letters] = layout
    const exact: number[] = []
    for (const [i, letter] of Array.from(text).entries()) {
      const box = letters[i]
      const hyphen = letter === '\u00ad' && box && box[2] !== letters[i + 1]?.[2]
      if (!/[\s\u00ad\p{M}]/u.test(letter)) exact.push(box![0])
      // Where the letter before it ends.
      else if (hyphen) exact.push(2 * box[0] - letters[i - 1]![0])
    }
    const read = (): number[] =>
      collectDomSnapshot(root)
        .glyphs.filter((glyph) => !/\0\p{M}/u.test(glyph.glyphKey))
        .map((glyph) => glyph.originX)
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
    ['text-transform: uppercase', TEXT],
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
    // Two characters each, which the page shows as one letter.
    ['text-align: justify; text-transform: uppercase', MARKED],
  ])('puts letters where the page paints them with %s', (style, text) => {
    expect(farthest(places(style, text))).toBeLessThan(0.01)
  })

  it('puts the letters of a very long justified line where the page paints them', () => {
    lineWidth = 5000
    expect(farthest(places('text-align: justify', `${TEXT} `.repeat(12)))).toBeLessThan(0.01)
  })

  it('reads the boxes of a few letters more for the gaps of a justified line', () => {
    const count = (style: string): number => {
      const root = page(style, SPACED)
      reads = 0
      collectDomSnapshot(root)
      return reads
    }
    const plain = count('')
    expect(count('text-align: justify; word-spacing: 3px')).toBeLessThan(plain * 1.6)
  })

  it('keeps the letters that tight spacing leaves no width of their own', () => {
    const root = page('white-space: pre-wrap; letter-spacing: -3.5px', TEXT)
    const text = root.firstElementChild!.firstChild as Text
    const range = document.createRange()
    const seen = Array.from(TEXT).filter((letter, i) => {
      range.setStart(text, i)
      range.setEnd(text, i + 1)
      return letter !== ' ' && range.getBoundingClientRect().width
    })
    const { glyphs } = collectDomSnapshot(root)
    expect(glyphs.map((glyph) => glyph.glyphKey.split('\0')[1])).toEqual(seen)
  })

  it('gives a sign the gap after it, but none at the end of its line', () => {
    const root = page('text-align: justify', JAPANESE.replaceAll(' ', ''))
    const [, lines] = layOut(root.firstElementChild!.firstChild as Text)
    const { glyphs } = collectDomSnapshot(root)
    for (const [i, { originX, advance, lineBottom }] of glyphs.entries()) {
      const next = glyphs[i + 1]
      const inLine = next?.lineBottom === lineBottom
      const end = inLine
        ? next.originX
        : lines.find(([left, right]) => left <= originX && right)![1]
      expect(originX + advance).toBeLessThan(end + 0.01)
    }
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

  it.each(['font-feature-settings: "ss01"', 'text-decoration-line: underline'])(
    'ends a word where the space after it begins, with %s',
    (style) => {
      const root = page(style, 'AVA wifi will find A fi in AVA (11) hi')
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
    },
  )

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

  it('keeps the gap in the box of the last sign when that is all the room it has', () => {
    const root = page('text-align: justify', '庭の朝<b>AV</b>')
    const [japanese, latin] = [...root.firstElementChild!.childNodes].map(
      (node) => (node.firstChild ?? node) as Text,
    )
    // The last sign begins at a whole pixel, so its box is not rounded: 13.3 px and a gap of 2.5 px.
    layouts.set(japanese!, [
      [
        [LEFT, 26.2, 0],
        [26.2, 42, 0],
        [42, 57.8, 0],
      ],
      [[LEFT, 57.8, 0]],
    ])
    layouts.set(latin!, [
      [
        [57.8, 65.03, 0],
        [65.03, 73.26, 0],
      ],
      [[57.8, 73.26, 0]],
    ])
    const { glyphs } = collectDomSnapshot(root)
    expect(glyphs.map((glyph) => Number(glyph.originX.toFixed(2)))).toEqual([
      LEFT,
      26.2,
      42,
      57.8,
      65.03,
    ])
  })

  it('underlines justified signs without holes, up to the end of each line', () => {
    // Safari kerns kana only after it has laid out the line.
    const text = JAPANESE.replaceAll(' ', '').replaceAll('です', 'だよ')
    const root = page('text-align: justify; text-decoration-line: underline', text)
    const { glyphs } = collectDomSnapshot(root)
    const [, lines] = layouts.get(root.firstElementChild!.firstChild!)!
    let line = 0
    for (const [i, { originX, decorationWidth, lineBottom }] of glyphs.entries()) {
      const next = glyphs[i + 1]
      const inLine = next?.lineBottom === lineBottom
      expect(originX + decorationWidth!).toBeCloseTo(inLine ? next.originX : lines[line++]![1])
    }
  })

  // With the first of these gaps, the last sign begins at a whole pixel.
  it.each([2.5, 1.3])('underlines a gap of %f px after the last sign of an element', (gap) => {
    const root = page('text-align: justify; text-decoration-line: underline', '庭の朝<b>AV</b>')
    const [japanese, latin] = [...root.firstElementChild!.childNodes].map(
      (node) => (node.firstChild ?? node) as Text,
    )
    const lineOf = (...edges: number[]): Layout => [
      edges.slice(1).map((right, i) => [edges[i]!, right, 0]),
      [[edges[0]!, edges.at(-1)!, 0]],
    ]
    const room = Number((13.3 + gap).toFixed(2))
    const end = LEFT + 3 * room
    layouts.set(japanese!, lineOf(LEFT, LEFT + room, LEFT + 2 * room, end))
    layouts.set(latin!, lineOf(end, end + 7.23, end + 15.46))
    const { glyphs } = collectDomSnapshot(root)
    expect(glyphs.map((glyph) => Number(glyph.decorationWidth!.toFixed(2)))).toEqual([
      room,
      room,
      room,
      7.23,
      8.23,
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

  it('asks again for the heights of lines after a capture in a hidden page', async () => {
    vi.stubGlobal('CanvasRenderingContext2D', () => undefined)
    vi.resetModules()
    const fresh = await import('../src/dom/snapshot.js')
    const root = page('white-space: pre-wrap', 'Yes')
    height = 0
    fresh.collectDomSnapshot(root)
    height = 12.3
    const { glyphs } = fresh.collectDomSnapshot(root)
    expect(glyphs.map((glyph) => glyph.baselineOffset)).toEqual([undefined, undefined, undefined])
  })

  it.each([
    // The box of a ligature does not tell where its letters stand.
    ['', TEXT.replaceAll('fi', 'f')],
    // Spaced letters have boxes of their own.
    ['letter-spacing: 0.7px', TEXT],
  ])('keeps every letter in its box when the canvas measures another width (%s)', (style, text) => {
    const found = places(`white-space: pre-wrap; font-size-adjust: 1.13; ${style}`, text)
    expect(farthest(found)).toBeLessThan(1)
  })

  it('gives the last letter the width of its box when the canvas measures another', () => {
    const { glyphs } = collectDomSnapshot(page('font-size-adjust: 1.6', 'A wild office'))
    expect(Math.abs(glyphs.at(-1)!.advance - 1.6 * 8.23)).toBeLessThan(1)
  })

  it('takes the boxes as other browsers do when the page can have no more canvases', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    const [found] = places('white-space: pre-wrap')
    Reflect.deleteProperty(globalThis, 'GestureEvent')
    expect(found).toEqual(places('white-space: pre-wrap')[0])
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
