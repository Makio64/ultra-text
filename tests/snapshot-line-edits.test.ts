import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { withImmutableCapture } from '../src/dom/markup.js'
import { cachedFastGlyphs, collectDomSnapshot } from '../src/dom/snapshot.js'
import {
  collectDomSnapshotIncremental,
  hydrateCache,
  isIncrementalSnapshot,
} from '../src/dom/snapshotIncremental.js'
import type { DomLayoutSnapshot } from '../src/types.js'

const CHAR = 10
const LINE = 20
const WIDTH = 200

type Box = readonly [left: number, top: number]

/** How far down a float at the right of the text reaches. It takes 60 px of the lines beside it. */
let floatEnd = 0
/** How many lines stand in one CSS column. */
let columnLines = Infinity
/** Whether the lines run down, as in `vertical-lr`. */
let vertical = false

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
  const width = paragraph.style.width === 'max-content' ? text.length * CHAR : WIDTH
  const float = paragraph.querySelector<HTMLElement>('[style*="float"]')
  const floatHeight = float ? parseFloat(float.style.height) : floatEnd
  const floatWidth = parseFloat(float?.style.width ?? '60')
  for (let start = 0, line = 0; start < text.length; line++) {
    const available = line * LINE < floatHeight ? WIDTH - floatWidth : WIDTH
    let end = Math.min(text.length, start + available / CHAR)
    if (end < text.length) end = text.lastIndexOf(' ', end) + 1
    if (end <= start) end = text.indexOf(' ', start) + 1 || text.length
    const length = text.slice(start, end).trimEnd().length
    const free = width - length * CHAR
    const indent = align === 'center' ? free / 2 : align === 'right' ? free : 0
    for (let k = start; k < start + length; k++) {
      const [own, i, rise] = letters[k]!
      const column = Math.floor(line / columnLines) * 2 * WIDTH
      own[i] = [column + indent + (k - start) * CHAR, (line % columnLines) * LINE - rise]
    }
    start = end
  }
  return boxes
}

const union = (of: readonly Box[]): DOMRect => {
  if (!of.length) return rect(0, 0, 0, 0)
  const [left, top] = of[0]!
  const width = of.at(-1)![0] + CHAR - left
  return vertical ? rect(top, left, LINE, width) : rect(left, top, width, LINE)
}

describe('text moved by an edit elsewhere on its line', () => {
  let reads = 0
  /** How much larger the page shows text than a canvas, which knows nothing of the page. */
  let zoom = 1

  beforeEach(() => {
    zoom = 1
    floatEnd = 0
    columnLines = Infinity
    vertical = false
    // The caches are used in a browser whose canvas and range are native: a bound function says so.
    const context = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: (text.length * CHAR) / zoom }),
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
        const { startContainer, startOffset, endOffset } = range
        const paragraph = startContainer.parentElement!.closest('p')!
        const { left, top } = paragraph.getBoundingClientRect()
        const all = layOut(paragraph)
        const own =
          startContainer.nodeType === Node.TEXT_NODE
            ? all.get(startContainer)!.slice(startOffset, endOffset)
            : [...all].flatMap(([text, of]) => (startContainer.contains(text) ? of : []))
        return own.filter(Boolean).map(([x, y]) => [left + x, top + y])
      }
      Object.defineProperties(range, {
        getBoundingClientRect: { value: () => union(boxes()) },
        getClientRects: {
          value: () => {
            const lines = new Map<number, Box[]>()
            for (const box of boxes()) lines.set(box[1], [...(lines.get(box[1]) ?? []), box])
            // An empty block has a box without a size below the text.
            const { startContainer } = range
            const empty =
              startContainer instanceof Element ? startContainer.querySelectorAll('i:empty') : []
            return [
              ...[...lines.values()].map(union),
              ...Array.from(empty, () => rect(0, 1e3, 0, 0)),
            ]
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
  /**
   * Paragraphs under each other in a box as high as they are, or as high as `fixed`. The first one
   * stands where `place` puts it, given the end of all the others and that of the text in the first
   * of them.
   */
  const column = (
    html: string,
    place: (end: number, firstEnd: number) => DOMRect,
    fixed?: number,
    columns = '',
  ): HTMLElement => {
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText = `display: block; ${columns}`
    root.innerHTML = html
    const [placed, ...flow] = Array.from(root.children) as HTMLElement[]
    const textHeight = (block: HTMLElement): number =>
      new Set([...layOut(block).values()].flat().map(([, top]) => top)).size * LINE
    const endOf = (count: number): number =>
      flow
        .slice(0, count)
        .reduce((end, block) => end + (parseFloat(block.style.height) || textHeight(block)), 0)
    vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() =>
      rect(0, 0, WIDTH, fixed ?? endOf(flow.length)),
    )
    vi.spyOn(placed!, 'getBoundingClientRect').mockImplementation(() =>
      place(endOf(flow.length), textHeight(flow[0]!)),
    )
    for (const [i, block] of flow.entries()) {
      vi.spyOn(block, 'getBoundingClientRect').mockImplementation(() =>
        rect(0, endOf(i), WIDTH, endOf(i + 1) - endOf(i)),
      )
    }
    return root
  }
  const capture = (root: HTMLElement) => collectDomSnapshot(root, { includeRootBackground: false })
  const textsOf = (root: HTMLElement): Text[] => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    const texts: Text[] = []
    while (walker.nextNode()) texts.push(walker.currentNode as Text)
    return texts
  }

  it('remeasures later lines when a float grows during an edit on the first line', () => {
    const root = page(
      '<i style="float: right; width: 60px; height: 20px"></i><u style="text-decoration-line: underline">one two three four five six seven eight nine ten</u>',
    )
    capture(root)
    root.querySelector('i')!.style.height = '60px'
    const text = textsOf(root)[0]!
    text.data = 'O' + text.data.slice(1)
    const fresh = capture(page(root.firstElementChild!.innerHTML))
    expect(capture(root).glyphs).toEqual(fresh.glyphs)
  })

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

  // Japanese is read letter by letter, the lines behind an edit only if they changed.
  const japanese =
    '1日 本語 の文 章は 折り 返さ れる の で ある 長い 文章 を 書く と 下の 行も 動く'
  // The line of its last word stays as it is.
  const longWord =
    '1あああ いいいい うううう ええええ おおおお かかかか きききき くくくく けけけけけけけけけけけけけけけけ'
  describe.each(['horizontal-tb', 'vertical-lr'])('in %s', (mode) => {
    it.each([
      ['nothing else changes', [LINE], [LINE], japanese],
      ['a float grows', [LINE], [3 * LINE], japanese],
      ['a float shrinks', [3 * LINE], [LINE], japanese],
      ['a float moves one word', [LINE], [2 * LINE], longWord],
      ['CSS columns grow', [0, 2], [0, 3], japanese],
      ['CSS columns shrink', [0, 3], [0, 2], japanese],
    ])('follows an edit while %s', (what, before, after, text) => {
      vertical = mode === 'vertical-lr'
      const style = `writing-mode: ${mode}`
      ;[floatEnd, columnLines = Infinity] = before as [number, number?]
      const root = page(text, style)
      capture(root)
      ;[floatEnd, columnLines = Infinity] = after as [number, number?]
      textsOf(root)[0]!.data = text.replace('1', '2')
      reads = 0
      const { glyphs } = capture(root)
      if (what.startsWith('nothing')) expect(reads).toBeLessThan(text.length / 2)
      expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML, style)).glyphs)
    })
  })

  it('follows letters that change places in a line that stays as long', () => {
    const root = page(japanese)
    capture(root)
    textsOf(root)[0]!.data = japanese.replace('\u6587 \u7ae0', ' \u6587\u7ae0')
    const { glyphs } = capture(root)
    expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML)).glyphs)
  })

  it('reads none of the lines behind the one that an edit makes longer', () => {
    const text = `${japanese} ${japanese} ${japanese}`
    const root = page(text)
    const lines = new Set(capture(root).glyphs.map(({ lineBottom }) => lineBottom))
    textsOf(root)[0]!.data = text.replace('\u9577\u3044', '\u9577\u3044\u3044')
    reads = 0
    const { glyphs } = capture(root)
    expect(reads).toBeLessThan(text.length / 2)
    expect(new Set(glyphs.map(({ lineBottom }) => lineBottom))).toEqual(lines)
    expect(glyphs).toEqual(capture(page(root.firstElementChild!.innerHTML)).glyphs)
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
    ['wraps', 'one two', ' four', 'eighteen letters on'],
    ['goes away', 'one two', ' four', ' '],
    ['loses its space', 'one two', ' four', 'five'],
    ['moves on', 'one two', ' four', ' \u00a0four'],
    ['comes', 'one two', ' ', ' four'],
    ['is Japanese and goes away', 'one two', '\u65e5\u672c', ' '],
  ])('measures the letter before a text anew once that %s', (_name, first, from, to) => {
    const options = { includeRootBackground: false }
    const { glyphs } = capture(page(`<b>${first}</b><i>${to}</i>`))
    for (const take of [
      capture,
      (root: HTMLElement, before: DomLayoutSnapshot | null = null) =>
        collectDomSnapshotIncremental(root, options, before),
    ]) {
      const root = page(`<b>${first}</b><i>${from}</i>`)
      const before = withImmutableCapture(() => take(root))
      const letters = before.glyphs.map((glyph) => ({ ...glyph }))
      textsOf(root)[1]!.data = to
      expect(withImmutableCapture(() => take(root, before)).glyphs).toEqual(glyphs)
      expect(before.glyphs).toEqual(letters)
    }
  })

  it.each(['<br>', '<i style="display: block"></i>'])(
    'forces a break at each %s, though a space comes before it',
    (mark) => {
      const lines = Array.from('abcd', (letter) => letter.repeat(15))
      const { glyphs } = capture(page(lines.join(` ${mark}`)))
      const first = glyphs.filter((_, index) => index % 15 === 0)
      expect(first.map(({ breakBefore }) => breakBefore)).toEqual(['soft', 'hard', 'hard', 'hard'])
    },
  )

  it('forces no break at a tag that text wraps before, also at the second one', () => {
    const { glyphs, lineCount } = capture(
      page('one two three four <b>five</b> one two three <b>five</b>'),
    )
    expect(lineCount).toBe(3)
    expect(glyphs.filter(({ breakBefore }) => breakBefore === 'hard')).toEqual([])
  })

  it.each(['normal', 'pre-line'])('keeps the forced break before a block in %s text', (space) => {
    const options = { includeRootBackground: false }
    const block = (text: string) =>
      `<span style="display: block; white-space: ${space}">${text}</span>`
    const root = page(block('one two three four ') + block('five six'))
    let snapshot = collectDomSnapshotIncremental(root, options, null)
    for (const data of ['nine six', 'five ten']) {
      textsOf(root)[1]!.data = data
      snapshot = collectDomSnapshotIncremental(root, options, snapshot)
      const fresh = capture(page(root.firstElementChild!.innerHTML))
      expect(snapshot.glyphs).toEqual(fresh.glyphs)
      expect(snapshot.glyphs[15]!.breakBefore).toBe('hard')
    }
    expect(isIncrementalSnapshot(snapshot)).toBe(true)
  })

  it.each(['inline-block', 'inline-flex', 'inline-table'])(
    'ends the line behind an %s with a block in it only while that takes two lines',
    (display) => {
      const options = { includeRootBackground: false }
      const html = (text: string) =>
        `ab <span style="display: ${display}"><i style="display: block">${text}</i><i style="display: block"></i></span> cd <b>ef</b>`
      const root = page(html('one'))
      let snapshot = capture(root)
      hydrateCache(snapshot, root, options)
      // Edits that keep its number of lines need no whole capture.
      for (const [text, breakBefore, cheap] of [
        ['one two three fou', 'soft', true],
        ['one two three four five six sevens', 'hard', false],
        ['six two three four five six sevens', 'hard', true],
        ['one two three', 'soft', false],
      ] as const) {
        textsOf(root)[1]!.data = text
        snapshot = collectDomSnapshotIncremental(root, options, snapshot)
        expect(isIncrementalSnapshot(snapshot)).toBe(cheap)
        expect(snapshot.glyphs).toEqual(capture(page(html(text))).glyphs)
        expect(snapshot.glyphs.at(-4)!.breakBefore).toBe(breakBefore)
      }
    },
  )

  it.each([
    ['pre-line', false],
    ['normal', true],
  ])('keeps the edge of a %s block once the newline before it is gone', (whiteSpace, alike) => {
    const options = { includeRootBackground: false }
    const html = (text: string) =>
      `<span style="display: block; white-space: ${whiteSpace}">${text}</span>gamma <b>delta</b>`
    const root = page(html('one two three four\n'))
    let snapshot = capture(root)
    hydrateCache(snapshot, root, options)
    for (const [text, cheap] of [
      ['six two three four\n', true],
      ['six two three four ', alike],
    ] as const) {
      textsOf(root)[0]!.data = text
      snapshot = collectDomSnapshotIncremental(root, options, snapshot)
      expect(isIncrementalSnapshot(snapshot)).toBe(cheap)
      expect(snapshot.glyphs).toEqual(capture(page(html(text))).glyphs)
    }
    expect(snapshot.glyphs.at(-10)!.breakBefore).toBe('hard')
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

  const ABSOLUTE = 'position: absolute'
  const INLINE = 'display: inline-block'
  const CELL = 'display: table-cell'
  const FIXED = `${INLINE}; height: 100px`
  type Place = (end: number, firstEnd: number) => DOMRect
  it.each([
    ['hangs from the bottom', true, ABSOLUTE, '', (end) => rect(0, end - LINE, 100, LINE)],
    ['stands half way down', true, ABSOLUTE, '', (end) => rect(0, end / 2, 100, LINE)],
    ['hangs from a later one', true, ABSOLUTE, '', (_, at) => rect(0, at, 100, LINE), 200],
    ['hangs from the top', true, ABSOLUTE, '', () => rect(0, 0, 100, LINE)],
    ['reaches from top to bottom', false, ABSOLUTE, '', (end) => rect(0, 0, 100, end)],
    ['sticks to a window', false, 'position: sticky', '', (end) => rect(0, end - LINE, 200, LINE)],
    ['floats at the bottom', false, 'float: right', '', (end) => rect(300, end - LINE, 100, LINE)],
    ['stands on its last line', false, INLINE, INLINE, (_, at) => rect(0, at - LINE, 100, LINE)],
    ['stands on a line in it', false, INLINE, FIXED, (_, at) => rect(0, at - LINE, 100, LINE)],
    ['stands on its first line', true, INLINE, INLINE, () => rect(0, 0, 100, LINE)],
    ['is a cell beside it', false, CELL, CELL, (_, at) => rect(0, at / 2, 100, LINE)],
  ] as [string, boolean, string, string, Place, number?][])(
    'places a block before the edited one that %s, without a whole capture: %s',
    (_name, incremental, style, others, place, fixed) => {
      const options = { includeRootBackground: false }
      const root = column(
        `<p data-sdf-block style="font: 16px Arial; ${style}">note</p>` +
          `<p data-sdf-block style="font: 16px Arial; ${others}">one two</p>`.repeat(3),
        place,
        fixed,
      )
      for (const [index, data] of [
        [1, 'one two one two one two'],
        [2, 'two one two one two one'],
        [1, 'one'],
      ] as const) {
        const before = withImmutableCapture(() =>
          collectDomSnapshotIncremental(root, options, null),
        )
        textsOf(root)[index]!.data = data
        const after = withImmutableCapture(() =>
          collectDomSnapshotIncremental(root, options, before),
        )
        expect(after.glyphs).toEqual(capture(column(root.innerHTML, place, fixed)).glyphs)
        if (incremental) expect(isIncrementalSnapshot(after)).toBe(true)
      }
    },
  )

  it.each([
    ['moved with an edit', false],
    ['moved while it was edited', true],
  ])('draws a label from its cached line where it stands after it %s', (_name, together) => {
    const options = { includeRootBackground: false }
    const place: Place = (end) => rect(0, end / 2, 100, LINE)
    const root = column(
      `<p data-sdf-block style="font: 16px Arial; ${ABSOLUTE}; left: 0; top: 50%; width: 100px; white-space: nowrap">note</p>` +
        '<p data-sdf-block style="font: 16px Arial">one two</p>',
      place,
    )
    const update = (snapshot: ReturnType<typeof capture> | null) =>
      withImmutableCapture(() => collectDomSnapshotIncremental(root, options, snapshot))
    const [label, text] = textsOf(root) as [Text, Text]
    const before = update(null)
    text.data = 'one two one two one two'
    if (together) label.data = 'memo'
    const moved = update(before)
    label.data = 'nota'
    reads = 0
    const after = update(moved)
    expect(reads).toBe(0)
    expect(isIncrementalSnapshot(moved) && isIncrementalSnapshot(after)).toBe(true)
    expect(after.glyphs).toEqual(capture(column(root.innerHTML, place)).glyphs)
  })

  it.each([
    ['in a scaled or zoomed page', 1.25, 'left: 0', () => 0],
    ['centred by a translation', 1, 'left: 50%; translate: -50%', (width) => 100 - width / 2],
    [
      'centred in a box as wide as it',
      1,
      'left: 0; width: max-content; text-align: center',
      () => 0,
    ],
  ] as [string, number, string, (width: number) => number][])(
    'places the letters of an edited label %s',
    (_name, scale, style, left) => {
      zoom = scale
      const options = { includeRootBackground: false }
      const label = document.createTextNode('label')
      const place: Place = () => rect(left(label.length * CHAR), 0, label.length * CHAR, LINE)
      const html =
        `<p data-sdf-block style="font: 16px Arial; ${ABSOLUTE}; top: 0; white-space: nowrap; ${style}">label</p>` +
        '<p data-sdf-block style="font: 16px Arial">one two</p>'
      const root = column(html, place)
      const update = (snapshot: ReturnType<typeof capture> | null) =>
        withImmutableCapture(() => collectDomSnapshotIncremental(root, options, snapshot))
      root.firstElementChild!.replaceChildren(label)
      let snapshot = update(null)
      for (const data of ['a longer label', 'one']) {
        label.data = data
        snapshot = update(snapshot)
        expect(isIncrementalSnapshot(snapshot)).toBe(true)
        expect(snapshot.glyphs).toEqual(capture(column(root.innerHTML, place)).glyphs)
      }
    },
  )

  it.each(['column-count: 2', 'column-width: 100px'])(
    'follows a block above the edited one into another column: %s',
    (columns) => {
      const options = { includeRootBackground: false }
      const place: Place = (end) =>
        end > 2 * LINE ? rect(0, 80, 100, LINE) : rect(100, 0, 100, LINE)
      const blocks = ['above', 'one two'].map(
        (text) => `<p data-sdf-block style="font: 16px Arial">${text}</p>`,
      )
      const root = column(blocks.join(''), place, 100, columns)
      const before = withImmutableCapture(() => collectDomSnapshotIncremental(root, options, null))
      textsOf(root)[1]!.data = 'one two one two one two one two one two one two'
      const after = withImmutableCapture(() => collectDomSnapshotIncremental(root, options, before))
      expect(after.glyphs).toEqual(capture(column(root.innerHTML, place, 100, columns)).glyphs)
    },
  )

  it('requests the glyphs in a block pushed down by an earlier edit', () => {
    const options = { includeRootBackground: false }
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = ['one', 'two', 'six']
      .map((text) => `<p data-sdf-block style="font: 16px Arial">${text}</p>`)
      .join('')
    const stack = (middleLines: number): void => {
      let top = 0
      for (const [i, block] of Array.from(root.children).entries()) {
        const height = (i === 1 ? middleLines : 1) * LINE
        vi.spyOn(block, 'getBoundingClientRect').mockReturnValue(rect(0, top, WIDTH, height))
        top += height
      }
      vi.spyOn(root, 'getBoundingClientRect').mockReturnValue(rect(0, 0, WIDTH, top))
    }
    withImmutableCapture(() => {
      stack(1)
      const before = capture(root)
      hydrateCache(before, root, options)
      textsOf(root)[1]!.data = 'two three four five more'
      stack(2)
      const edited = collectDomSnapshotIncremental(root, options, before)
      expect(isIncrementalSnapshot(edited)).toBe(true)
      for (const { glyphs, requests } of [edited, capture(root)]) {
        const asked = new Set(requests.map(({ key }) => key))
        expect(glyphs.filter(({ glyphKey }) => !asked.has(glyphKey))).toEqual([])
      }
    })
  })

  it('keeps the letters of a block that moved with an edit for the next whole capture', () => {
    const options = { includeRootBackground: false }
    const block = '<p data-sdf-block style="font: 16px Arial">'
    const root = column(`${block}A</p>${block}XYZ</p>${block}one</p>`, () => rect(0, 0, 100, LINE))
    const update = (snapshot: ReturnType<typeof capture> | null, data: string) => {
      textsOf(root)[2]!.data = data
      return withImmutableCapture(() => collectDomSnapshotIncremental(root, options, snapshot))
    }
    const moved = update(update(null, 'one'), 'one two one two one two')
    expect(isIncrementalSnapshot(moved)).toBe(true)
    const { requests } = update(null, 'two one two one two one')
    expect(requests.map(({ character }) => character).join('')).toBe('AXYZenotw')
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
