import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'

const LINE = 20
const WIDTH = 200
const HYPHEN = 5.3
const LEFT = 10.4
const TEXT = 'We find AVA in a wild office field if it is still lit. (11) Tiny mills will fill it'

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

/** What the canvas measures: letters of uneven widths, "AV" kerned, "fi" and "ffi" joined. */
const measure = (text: string): number => {
  const count = (part: string): number => text.split(part).length - 1
  let width = 0 - count('AV') - count('fi') * 0.6 - count('ffi') * 0.45
  for (const letter of text) {
    width += letter === ' ' ? 4.1 : letter === '\u00ad' ? 0 : 'il.,'.includes(letter) ? 3.37 : 8.23
  }
  return width
}

type Box = readonly [left: number, right: number, line: number]

/** The exact places of the letters, where a browser would paint them. */
function layOut({ data, parentElement }: Text): (Box | undefined)[] {
  const { fontSizeAdjust, letterSpacing, textAlign } = parentElement!.style
  const spacing = parseFloat(letterSpacing) || 0
  const width = (text: string): number =>
    // Spaced letters are not joined.
    measure(spacing ? text.replaceAll('fi', 'f\u00adi') : text) * (fontSizeAdjust ? 1.13 : 1) +
    text.length * spacing
  const boxes: (Box | undefined)[] = []
  const words = data.split(' ')
  for (let start = 0, at = 0, line = 0; start < words.length; line++) {
    let end = start + 1
    while (end < words.length && width(words.slice(start, end + 1).join(' ')) <= WIDTH) end++
    const text = words.slice(start, end).join(' ')
    const spread =
      textAlign === 'justify' && end < words.length ? (WIDTH - width(text)) / (end - start - 1) : 0
    for (let i = 0; i < text.length; i++) {
      const gaps = text.slice(0, i + 1).split(' ').length - 1
      const right = LEFT + width(text.slice(0, i + 1)) + gaps * spread
      // A soft hyphen that ends a line shows a hyphen.
      const hyphen = text.slice(i) === '\u00ad' ? HYPHEN : 0
      boxes[at + i] = [right - width(text[i]!), right + hyphen, line]
    }
    at += text.length + 1
    start = end
  }
  return boxes
}

describe('Safari, which rounds the boxes of letters to whole pixels', () => {
  beforeEach(() => {
    const context = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: measure(text) }),
    }
    vi.stubGlobal('GestureEvent', () => undefined)
    vi.stubGlobal(
      'OffscreenCanvas',
      function () {
        return { getContext: () => context }
      }.bind(null),
    )
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const rects = (): DOMRect[] => {
        const { startContainer, startOffset, endOffset } = range
        const node = (startContainer.firstChild ?? startContainer) as Text
        const whole = node !== startContainer || endOffset - startOffset === node.length
        const boxes = layOut(node)
        const lines: Box[] = []
        for (const box of whole ? boxes : boxes.slice(startOffset, endOffset)) {
          if (box) lines[box[2]] = [lines[box[2]]?.[0] ?? box[0], box[1], box[2]]
        }
        if (!whole && lines.length) {
          // A soft hyphen has half the box of the letter before.
          const half = ([left, right]: Box): number => (left + right) / 2
          const [left, right, line] = lines.at(-1)!
          if (node.data[startOffset] === '\u00ad') {
            lines[line] = [half(boxes[startOffset - 1]!), right, line]
          } else if (node.data[endOffset] === '\u00ad')
            lines[line] = [left, half(lines[line]!), line]
        }
        // Only the box of a whole line is exact, and the right edge of its last letter.
        return Object.values(lines).map(([left, right, line]) =>
          whole
            ? rect(left, line * LINE, right)
            : rect(
                Math.floor(left),
                line * LINE,
                boxes[endOffset]?.[2] === line ? Math.ceil(right) : right,
              ),
        )
      }
      Object.defineProperties(range, {
        getBoundingClientRect: { value: () => rects()[0] ?? rect(0, 0, 0, 0) },
        getClientRects: { value: rects },
      })
      return range
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    document.body.replaceChildren()
  })

  /** Where the letters stand in a capture, and where a browser would paint them. */
  const places = (style: string, text = TEXT, scale = 1): [found: number[], exact: number[]] => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font: 16px Arial; ${style}"></p>`
    const block = root.firstElementChild as HTMLElement
    block.textContent = text
    for (const element of [root, block]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(rect(0, 0, WIDTH, 100))
      Object.defineProperty(element, 'offsetWidth', { value: WIDTH / scale })
    }
    const exact = layOut(block.firstChild as Text).filter((_, i) => !/[ \u00ad]/.test(text[i]!))
    const { glyphs } = collectDomSnapshot(root)
    expect(glyphs).toHaveLength(exact.length)
    return [glyphs.map((glyph) => glyph.originX), exact.map((box) => box![0])]
  }
  const farthest = ([found, exact]: [number[], number[]]): number =>
    Math.max(...found.map((x, i) => Math.abs(x - exact[i]!)))

  it.each([
    ['white-space: pre-wrap', TEXT],
    ['white-space: pre-wrap; letter-spacing: 0.7px', TEXT],
    ['white-space: pre-wrap', TEXT.replaceAll('ll', 'l\u00adl')],
    ['text-transform: lowercase', TEXT.toLowerCase()],
    ['font-feature-settings: "ss01"', TEXT],
    ['text-align: justify', TEXT],
    ['text-align: justify; white-space: pre-wrap', TEXT],
  ])('puts letters where a canvas does with %s', (style, text) => {
    expect(farthest(places(style, text))).toBeLessThan(0.01)
  })

  it('gives a letter its whole width before a soft hyphen, and keeps a hyphen that ends a line', () => {
    const root = document.body.appendChild(document.createElement('p'))
    root.style.cssText = 'font: 16px Arial; white-space: pre-wrap'
    root.textContent = 'AVA mil\u00adli\u00ad'
    vi.spyOn(root, 'getBoundingClientRect').mockReturnValue(rect(0, 0, WIDTH, 100))
    Object.defineProperty(root, 'offsetWidth', { value: WIDTH })
    const { glyphs } = collectDomSnapshot(root)
    const text = glyphs.map((glyph) => glyph.glyphKey.split('\0')[1]).join('')
    expect(text).toBe('AVAmilli\u00ad')
    const [i, hyphen] = glyphs.slice(-2)
    expect(i!.advance).toBeCloseTo(measure('i'))
    expect(hyphen!.originX).toBeCloseTo(LEFT + measure('AVA milli'))
    expect(hyphen!.advance).toBeCloseTo(HYPHEN)
  })

  it('keeps every letter in its box when the canvas measures another width', () => {
    expect(farthest(places('white-space: pre-wrap; font-size-adjust: 0.6'))).toBeLessThan(1)
  })

  it('takes the boxes of a scaled element as other browsers do', () => {
    const [found] = places('white-space: pre-wrap', TEXT, 0.5)
    Reflect.deleteProperty(globalThis, 'GestureEvent')
    expect(found).toEqual(places('white-space: pre-wrap')[0])
  })
})
