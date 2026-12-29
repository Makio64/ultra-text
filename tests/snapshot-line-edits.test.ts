import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { withImmutableCapture } from '../src/dom/markup.js'
import { cachedFastGlyphs, collectDomSnapshot } from '../src/dom/snapshot.js'
import {
  collectDomSnapshotIncremental,
  hydrateCache,
  isIncrementalSnapshot,
} from '../src/dom/snapshotIncremental.js'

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
 * Lays a paragraph out as a browser would: letters 10 px wide, lines broken at spaces, long words
 * whole, no box for the space at the end of a line. A part with a `position` stands at the bottom
 * of the paragraph, one with a font size of its own reaches higher than its line.
 */
function layOut(paragraph: HTMLElement): Map<Node, Box[]> {
  const boxes = new Map<Node, Box[]>()
  const letters: [own: Box[], index: number, rise: number][] = []
  const walker = document.createTreeWalker(paragraph, NodeFilter.SHOW_TEXT)
  let text = ''
  while (walker.nextNode()) {
    const own: Box[] = []
    const { data, parentElement } = walker.currentNode as Text
    const { position, fontSize } = parentElement!.style
    boxes.set(walker.currentNode, own)
    for (let i = 0; i < data.length; i++) {
      if (position) own.push([i * CHAR, paragraph.getBoundingClientRect().height - LINE])
      else letters.push([own, i, parentElement !== paragraph && fontSize ? 8 : 0])
    }
    if (!position) text += data
  }
  const align = paragraph.style.textAlign
  for (let start = 0, line = 0; start < text.length; line++) {
    let end = Math.min(text.length, start + WIDTH / CHAR)
    if (end < text.length) end = text.lastIndexOf(' ', end) + 1
    if (end <= start) end = text.indexOf(' ', start) + 1 || text.length
    const length = text.slice(start, end).trimEnd().length
    const free = WIDTH - length * CHAR
    const indent = align === 'center' ? free / 2 : align === 'right' ? free : 0
    for (let k = start; k < start + length; k++) {
      const [own, i, rise] = letters[k]!
      own[i] = [indent + (k - start) * CHAR, line * LINE - rise]
    }
    start = end
  }
  return boxes
}

const union = (of: readonly Box[]): DOMRect =>
  of.length ? rect(of[0]![0], of[0]![1], of.at(-1)![0] + CHAR - of[0]![0], LINE) : rect(0, 0, 0, 0)

describe('text moved by an edit elsewhere on its line', () => {
  let reads = 0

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
      const boxes = (): Box[] => {
        reads++
        const paragraph = range.startContainer.parentElement!.closest('p')!
        return layOut(paragraph)
          .get(range.startContainer)!
          .slice(range.startOffset, range.endOffset)
          .filter(Boolean)
      }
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
  const page = (html: string, style = '', family = 'Arial'): HTMLElement => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font: 16px ${family}; ${style}">${html}</p>`
    return setHeight(root, 100)
  }
  const capture = (root: HTMLElement) => collectDomSnapshot(root, { includeRootBackground: false })
  const textsOf = (root: HTMLElement): Text[] => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    const texts: Text[] = []
    while (walker.nextNode()) texts.push(walker.currentNode as Text)
    return texts
  }

  // Text with an emoji is read letter by letter and cached; plain text takes a faster path.
  it.each([
    ['an earlier edit', '', 'ab <b>c🎉</b> <b>🎉d</b>', 0, 'abcde '],
    ['a later edit, centred', 'text-align: center', '<b>c🎉</b> <b>🎉d</b> ef', -1, ' efgh'],
    ['a later edit, right', 'text-align: right', '<b>c🎉</b> <b>🎉d</b> ef', -1, ' efgh'],
    ['a glued word that wraps', '', '<b>one two three fo🎉</b>x end', -1, 'xxxxxx end'],
    [
      'a later edit of the last line',
      'text-align: center',
      '<b>one 🎉 two three four five</b> x',
      -1,
      ' xxxx',
    ],
  ])('follows %s', (_name, style, html, index, data) => {
    const root = page(html, style)
    const before = capture(root).glyphs
    textsOf(root).at(index)!.data = data
    const { glyphs } = capture(root)
    // A new element with the same text has nothing cached.
    expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML, style)).glyphs)
    expect(glyphs).not.toEqual(before)
  })

  // `reflow` breaks lines at these marks.
  it.each([
    ['a piece that ends with a space', '<b>Al</b>, hi <i>you</i> all'],
    ['a piece that starts with one', '<b>Al</b>, hi<i> you</i> all'],
    ['a glued piece', '<b>Al</b>, hi <i>yo</i>u all'],
    ['a piece that wraps', '<b>Al</b> one two three <i>four</i> five'],
  ])('keeps the word breaks after an incremental edit before %s', (_name, html) => {
    const options = { includeRootBackground: false }
    const root = page(html)
    const before = collectDomSnapshotIncremental(root, options, null)
    textsOf(root)[0]!.data = 'Beatrice'
    const { glyphs } = collectDomSnapshotIncremental(root, options, before)
    expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML)).glyphs)
  })

  it.each([
    ['a space before a link', 'ab word<a>c</a>', 0, ['ab word ', 'ab word']],
    ['a word before two links', 'ab mm<a>cd</a><i>ef g</i>', 0, ['ab mm x', 'ab mm']],
    ['the end of a link, centred', 'ab <a>cd </a><i>ef</i>', 1, ['cd', 'cd ']],
  ])('follows an edit that is taken back: %s', (name, html, index, edits) => {
    const options = { includeRootBackground: false }
    const style = name.endsWith('centred') ? 'text-align: center' : ''
    const root = page(html, style)
    let snapshot = capture(root)
    hydrateCache(snapshot, root, options)
    for (const data of edits) {
      textsOf(root)[index]!.data = data
      snapshot = collectDomSnapshotIncremental(root, options, snapshot)
      expect(isIncrementalSnapshot(snapshot)).toBe(true)
      const fresh = capture(page(root.firstElementChild!.innerHTML, style))
      expect(snapshot.glyphs).toEqual(fresh.glyphs)
    }
  })

  const LONG = 'x'.repeat(25)
  it.each([
    [
      'a link that an edit moved',
      `ab<a>${LONG}</a><i> cd</i><b> ef</b>`,
      [
        [0, 'abc'],
        [3, ' efg'],
      ],
    ],
    [
      'a link whose first line moved',
      `ab<a>${LONG} cd</a><i> ef</i>`,
      [
        [0, 'abc'],
        [2, ' efg'],
      ],
    ],
    ['the letter before an edit', 'ab<b> cd</b>', [[1, LONG]]],
  ] as const)('keeps text that hangs over its box whole: %s', (_name, html, edits) => {
    const options = { includeRootBackground: false }
    const root = page(html)
    let snapshot = capture(root)
    hydrateCache(snapshot, root, options)
    for (const [index, data] of edits) {
      textsOf(root)[index]!.data = data
      snapshot = collectDomSnapshotIncremental(root, options, snapshot)
      expect(isIncrementalSnapshot(snapshot)).toBe(true)
    }
    const boxes = ({ glyphs }: typeof snapshot) => glyphs.map((g) => [g.originX, g.clip])
    const fresh = capture(page(root.firstElementChild!.innerHTML))
    expect(fresh.glyphs[0]!.clip[2]).toBeGreaterThan(WIDTH)
    expect(boxes(snapshot)).toEqual(boxes(fresh))
  })

  it.each(['one plain text that wraps', 'one <b>two</b> three <i>four</i> five six'])(
    'draws text once when only the height of its box changes: %s',
    (html) => {
      const options = { includeRootBackground: false }
      const root = page(html)
      let snapshot = capture(root)
      hydrateCache(snapshot, root, options)
      for (const height of [120, 140, 90]) {
        setHeight(root, height)
        snapshot = collectDomSnapshotIncremental(root, options, snapshot)
        expect(isIncrementalSnapshot(snapshot)).toBe(true)
        expect(snapshot.glyphs).toEqual(capture(setHeight(page(html), height)).glyphs)
      }
    },
  )

  const LOW = '<b style="position: absolute; bottom: 0">low</b>'
  it.each([
    ['nothing else changes', `one ${LOW}<i>two</i>`, []],
    ['the text after it is edited', `one ${LOW}<i>two</i> three`, [3, ' thrxx']],
    ['the text before it is edited', `one <i>two</i>${LOW}`, [0, 'onx ']],
  ] as const)('moves a part at the bottom of its box with the height: %s', (_name, html, edit) => {
    const options = { includeRootBackground: false }
    const root = page(html)
    let snapshot = capture(root)
    hydrateCache(snapshot, root, options)
    if (edit.length) textsOf(root)[edit[0]]!.data = edit[1]
    for (const height of [120, 90]) {
      setHeight(root, height)
      snapshot = collectDomSnapshotIncremental(root, options, snapshot)
      expect(isIncrementalSnapshot(snapshot)).toBe(true)
      const fresh = capture(setHeight(page(root.firstElementChild!.innerHTML), height))
      expect(snapshot.glyphs).toEqual(fresh.glyphs)
    }
  })

  it.each([
    ['the text before it', `one ${LOW}two`, 2, 'twoxx'],
    ['the text after it', `one ${LOW}two <i>three</i>`, 0, 'onexx '],
  ] as const)('moves %s when a part between it and the edit stays', (_name, html, index, data) => {
    const options = { includeRootBackground: false }
    const centred = 'text-align: center'
    const root = page(html, centred)
    const before = capture(root)
    hydrateCache(before, root, options)
    textsOf(root)[index]!.data = data
    const after = collectDomSnapshotIncremental(root, options, before)
    expect(isIncrementalSnapshot(after)).toBe(true)
    const fresh = capture(page(root.firstElementChild!.innerHTML, centred))
    expect(after.glyphs).toEqual(fresh.glyphs)
  })

  const BIG = '<b style="font-size: 42px">Two</b>'
  it.each([
    ['after a bigger font on the line', `one ${BIG} three <i>four</i>`, [[2, ' thrxx ']]],
    [
      'before a wide part that went',
      `ab <i>cd</i><b> ${LONG}</b>`,
      [
        [2, ' '],
        [0, 'ax '],
      ],
    ],
    [
      'after a wide part that went',
      `ab<b> ${LONG} </b>cd <i>ef</i>`,
      [
        [1, ' '],
        [3, 'ex'],
      ],
    ],
  ] as const)('counts lines and letters like a new capture: %s', (_name, html, edits) => {
    const options = { includeRootBackground: false }
    const root = page(html)
    let snapshot = capture(root)
    hydrateCache(snapshot, root, options)
    for (const [index, data] of edits) {
      textsOf(root)[index]!.data = data
      snapshot = collectDomSnapshotIncremental(root, options, snapshot)
    }
    expect(isIncrementalSnapshot(snapshot)).toBe(true)
    const fresh = capture(page(root.firstElementChild!.innerHTML))
    expect(snapshot.lineCount).toBe(fresh.lineCount)
    expect(snapshot.glyphs).toEqual(fresh.glyphs)
  })

  it('lays out no more than before once an edit was taken back', () => {
    const options = { includeRootBackground: false }
    const readsOfLast = (...edits: (readonly [index: number, data: string])[]): number => {
      const root = page('ab <b>cd</b> ef <i>gh</i> ij <b>kl</b>')
      let snapshot = withImmutableCapture(() => capture(root))
      hydrateCache(snapshot, root, options)
      for (const [index, data] of edits) {
        textsOf(root).at(index)!.data = data
        reads = 0
        snapshot = withImmutableCapture(() =>
          collectDomSnapshotIncremental(root, options, snapshot),
        )
        expect(isIncrementalSnapshot(snapshot)).toBe(true)
        expect(snapshot.glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML)).glyphs)
      }
      return reads
    }
    expect(readsOfLast([0, 'abx '], [0, 'ab '], [-1, 'klm'])).toBe(readsOfLast([-1, 'klm']))
  })

  it('forgets the letters of an earlier capture once a text is read in another way', () => {
    const root = page('oa<a>ix y</a> z')
    capture(root)
    const text = textsOf(root)[1]!
    expect(cachedFastGlyphs.has(text)).toBe(true)
    // After an f, the browser may draw one glyph for both, so `ix y` is read letter by letter.
    textsOf(root)[0]!.data = 'of'
    capture(root)
    expect(cachedFastGlyphs.has(text)).toBe(false)
  })

  it('keeps an edited text in the font its language picks', () => {
    const options = { includeRootBackground: false }
    const root = page('ab <b style="font: 16px sans-serif">cd</b>', '', 'sans-serif')
    root.lang = 'ja'
    const before = capture(root)
    hydrateCache(before, root, options)
    textsOf(root)[0]!.data = 'abe '
    const after = collectDomSnapshotIncremental(root, options, before)
    expect(isIncrementalSnapshot(after)).toBe(true)
    expect(after.requests.map(({ font }) => font.language)).toEqual(Array(5).fill('ja'))
    expect(after.glyphs).toEqual(capture(root).glyphs)
  })

  it.each(['right', 'center'])('follows its line when the rest of it goes, %s', (align) => {
    const style = `text-align: ${align}`
    const root = page('ab 🎉<b> cde</b>', style)
    capture(root)
    root.querySelector('b')!.remove()
    const fresh = capture(page('ab 🎉', style)).glyphs
    expect(capture(root).glyphs).toEqual(fresh)
    expect(capture(root).glyphs).toEqual(fresh)
  })

  it('reads line boxes once per piece that stayed, and nothing for a text alone in its block', () => {
    const readsAgain = (html: string): number => {
      const root = page(html)
      capture(root)
      reads = 0
      capture(root)
      return reads
    }
    expect(readsAgain('<b>one 🎉</b><b>🎉 two</b>')).toBe(2)
    expect(readsAgain('one 🎉 two')).toBe(0)
  })
})
