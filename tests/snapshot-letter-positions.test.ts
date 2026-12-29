import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'
import {
  collectDomSnapshotIncremental,
  hydrateCache,
  isIncrementalSnapshot,
} from '../src/dom/snapshotIncremental.js'
import { reflowSnapshot } from '../src/text/reflow.js'

const CHAR = 10
const LINE = 20
const WIDTH = 200

type Box = readonly [left: number, top: number]

const rect = (left: number, top: number, width: number, height: number): DOMRect =>
  ({
    left,
    top,
    width,
    height,
    x: left,
    y: top,
    right: left + width,
    bottom: top + height,
  }) as DOMRect

/**
 * Lays a paragraph out as a browser would: letters 10 px wide, lines broken at spaces, no box for
 * the space at the end of a line. An element with a width is a spacer, and one with a font setting
 * moves its letters, but for the outer ones.
 */
function layOut(paragraph: HTMLElement): Map<Node, Box[]> {
  const boxes = new Map<Node, Box[]>()
  const letters: [own: Box[], index: number, shift: number][] = []
  const walker = document.createTreeWalker(paragraph)
  let text = ''
  while (walker.nextNode()) {
    const own: Box[] = []
    if (walker.currentNode instanceof HTMLElement) {
      for (let i = parseFloat(walker.currentNode.style.width); i > 0; i -= CHAR) {
        letters.push([own, 0, 0])
        text += ' '
      }
      continue
    }
    const { data, parentElement } = walker.currentNode as Text
    const shift = parentElement!.style.fontFeatureSettings ? 3 : 0
    boxes.set(walker.currentNode, own)
    for (let i = 0; i < data.length; i++)
      letters.push([own, i, i > 0 && i < data.length - 1 ? shift : 0])
    text += data
  }
  for (let start = 0, line = 0; start < text.length; line++) {
    let end = Math.min(text.length, start + WIDTH / CHAR)
    if (end < text.length) end = text.lastIndexOf(' ', end) + 1
    const length = text.slice(start, end).trimEnd().length
    for (let k = start; k < start + length; k++) {
      const [own, i, shift] = letters[k]!
      own[i] = [(k - start) * CHAR + shift, line * LINE]
    }
    start = end
  }
  return boxes
}

/** Where the paragraph's lines start. */
let lineLeft = 0

const union = (of: readonly Box[]): DOMRect =>
  of.length
    ? rect(lineLeft + of[0]![0], of[0]![1], of.at(-1)![0] + CHAR - of[0]![0], LINE)
    : rect(0, 0, 0, 0)

describe('the places of letters', () => {
  beforeEach(() => {
    // The caches are used in a browser whose canvas and range are native: a bound function says so.
    const context = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: text.length * CHAR }),
    }
    vi.stubGlobal(
      'OffscreenCanvas',
      function () {
        return { getContext: () => context }
      }.bind(null),
    )
    vi.stubGlobal(
      'CanvasRenderingContext2D',
      function () {
        return undefined
      }.bind(null),
    )
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: { status: 'loaded', size: 1 },
    })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const boxes = (): Box[] =>
        layOut(range.startContainer.parentElement!.closest('p')!)
          .get(range.startContainer)!
          .slice(range.startOffset, range.endOffset)
          .filter(Boolean)
      Object.defineProperties(range, {
        getBoundingClientRect: { value: () => union(boxes()) },
        getClientRects: {
          value: () => {
            const lines = new Map<number, Box[]>()
            for (const box of boxes()) lines.set(box[1], [...(lines.get(box[1]) ?? []), box])
            return [...lines.values()].map(union)
          },
        },
      })
      return range
    })
  })

  afterEach(() => {
    lineLeft = 0
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    Reflect.deleteProperty(document, 'fonts')
    document.body.replaceChildren()
  })

  const setHeight = (root: HTMLElement, height: number): HTMLElement => {
    for (const element of [root, root.firstElementChild!]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(rect(0, 0, WIDTH, height))
    }
    return root
  }
  const page = (html: string): HTMLElement => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font: 16px Arial">${html}</p>`
    return setHeight(root, 100)
  }
  const capture = (root: HTMLElement) => collectDomSnapshot(root, { includeRootBackground: false })
  const textsOf = (root: HTMLElement): Text[] => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    const texts: Text[] = []
    while (walker.nextNode()) texts.push(walker.currentNode as Text)
    return texts
  }

  it('gives the last letter of a line its own width once no spacer follows it', () => {
    const root = page('ab cd<i style="display: inline-block; width: 30px"></i><b>ef</b>')
    const [, , before, last] = capture(root).glyphs
    expect(last!.advance).toBeCloseTo(before!.advance * 4)
    textsOf(root)[1]!.data = 'too-long-for-that'
    const { glyphs } = capture(root)
    expect(glyphs[3]!.advance).toBe(before!.advance)
    expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML)).glyphs)
  })

  // As `palt` does in a justified line. Text with an emoji is read letter by letter.
  it('reads the letters again when a font setting moves them within the same line', () => {
    const root = page('<b>ab🎉cd</b>')
    expect(capture(root).glyphs[1]!.originX).toBe(10)
    root.querySelector('b')!.style.fontFeatureSettings = '"palt"'
    const { glyphs } = capture(root)
    expect(glyphs[1]!.originX).toBe(13)
    expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML)).glyphs)
  })

  // Chrome takes a line that is up to 1/64 of a layout pixel too wide. It lays out in device
  // pixels where the page's scale is not emulated: a line box then misses the steps of 1/64 CSS px.
  it.each([
    ['CSS pixels', 1, 0, 179.99, 179.98],
    ['units of 10 CSS pixels', 10, 0, 179.99, 179.98],
    ['device pixels, two to a CSS one', 1, 1 / 128, 179.995, 179.99],
    ['CSS pixels, with boxes off both grids as in Safari', 1, 1 / 3, 179.99, 179.98],
  ])('say how wide a line may be, in %s', (_name, pixelsPerUnit, left, fits, breaks) => {
    vi.stubGlobal('devicePixelRatio', 2)
    lineLeft = left
    const options = { includeRootBackground: false, pixelsPerUnit }
    const root = page('<b>one two</b> three four')
    const captured = collectDomSnapshotIncremental(root, options, null)
    textsOf(root)[0]!.data = 'six two'
    const edited = collectDomSnapshotIncremental(root, options, captured)
    expect(isIncrementalSnapshot(edited)).toBe(true)
    // The text is one line, 180 px wide.
    for (const snapshot of [captured, edited]) {
      expect(reflowSnapshot(snapshot, fits / pixelsPerUnit).lineCount).toBe(1)
      expect(reflowSnapshot(snapshot, breaks / pixelsPerUnit).lineCount).toBe(2)
    }
  })

  it('keeps a nowrap span together after an edit and allows breaks after a style change', () => {
    const options = { includeRootBackground: false }
    const root = page('<b>Call </b><span style="white-space: nowrap">555-0199</span>')
    const initial = collectDomSnapshotIncremental(root, options, null)
    expect(reflowSnapshot(initial, 40).lineCount).toBe(2)
    textsOf(root)[1]!.data = '234-5678'
    const edited = collectDomSnapshotIncremental(root, options, initial)
    expect(isIncrementalSnapshot(edited)).toBe(true)
    expect(reflowSnapshot(edited, 40).lineCount).toBe(2)
    root.querySelector('span')!.style.whiteSpace = 'normal'
    expect(reflowSnapshot(capture(root), 40).lineCount).toBe(3)
  })

  // 0.4 + 0.2 is not 0.6: the place of a line must not come from such a sum, or the text after a
  // kept piece seems to start a line, where `reflow` then breaks.
  it('stay on the line of the piece before them when lines are added below', () => {
    const options = { includeRootBackground: false, pixelsPerUnit: 100 }
    const root = setHeight(page('<b>one</b>, two'), 3 * LINE)
    const before = collectDomSnapshot(root, options)
    hydrateCache(before, root, options)
    textsOf(root)[1]!.data = ', two three four five'
    setHeight(root, 4 * LINE)
    const after = collectDomSnapshotIncremental(root, options, before)
    expect(isIncrementalSnapshot(after)).toBe(true)
    const fresh = collectDomSnapshot(
      setHeight(page(root.firstElementChild!.innerHTML), 4 * LINE),
      options,
    )
    const breaks = ({ glyphs }: typeof after) => glyphs.map((g) => [g.breakBefore, g.gapBefore])
    expect(breaks(after)).toEqual(breaks(fresh))
  })
})
