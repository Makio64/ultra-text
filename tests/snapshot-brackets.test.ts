import { afterEach, describe, expect, it, vi } from 'vitest'
import { createGlyphReveal } from '../src/atlas/glyphReveal.js'
import { withImmutableCapture } from '../src/dom/markup.js'
import { collectDomSnapshot } from '../src/dom/snapshot.js'
import {
  collectDomSnapshotIncremental,
  isIncrementalSnapshot,
} from '../src/dom/snapshotIncremental.js'
import type { DomLayoutSnapshot, DomSdfOptions } from '../src/types.js'

const restore: (() => void)[] = []
afterEach(() => {
  document.body.replaceChildren()
  for (const undo of restore.splice(0)) undo()
  vi.restoreAllMocks()
})

function define(target: object, key: string, value: unknown): void {
  const before = Object.getOwnPropertyDescriptor(target, key)
  Object.defineProperty(target, key, { configurable: true, value })
  restore.push(() => {
    if (before) Object.defineProperty(target, key, before)
    else Reflect.deleteProperty(target, key)
  })
}

/** A canvas the capture trusts: a bound function reads as native code. */
function installNativeCanvas(): void {
  const context = {
    canvas: { lang: '' },
    font: '',
    letterSpacing: '0px',
    measureText: (text: string) => ({
      width: text.length * 10,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 8,
      fontBoundingBoxDescent: 2,
    }),
  }
  define(
    window,
    'OffscreenCanvas',
    function () {
      return { getContext: () => context }
    }.bind(null),
  )
  define(window, 'CanvasRenderingContext2D', vi.fn())
  define(document, 'fonts', { status: 'loaded', size: 1, addEventListener: vi.fn() })
}

const ENGINES = ['chrome', 'webkit', 'firefox']
/** The width of a bracket in a font of 8 px. */
const SMALL = 2.66

/**
 * Lines of letters, `size` px each, with the bidi `levels` a browser gives them, a `/` between two
 * lines: odd ones run from right to left. They stand at the right if the last block is one of
 * right-to-left text. Direction controls have no width. An empty range has a place of the caret:
 * the start of the next letter in WebKit, the end of the one before in Firefox, and both in
 * Chrome, if both are in the text node. Before the first letter Firefox gives the line above.
 * The engine `none` has no carets.
 * WebKit gives whole pixels: a caret is moved to the left, the edges of a letter away from it,
 * but for those at an end of its run. The first letter of a run can also have an empty box there,
 * where the run before it in the text node ends, even on the line above. Here it always has one.
 */
function layOut(
  html: string | HTMLElement,
  levels: string,
  engine = 'chrome',
  size = 10,
): HTMLElement {
  if (typeof html === 'string') document.body.innerHTML = `<section>${html}</section>`
  const root = document.body.firstElementChild as HTMLElement
  const rows = levels.split('/')
  for (const element of [root, ...root.children])
    vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(
      new DOMRect(0, 0, 400, rows.length * 20),
    )
  const starts = new Map<Node, number>()
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  let text = ''
  while (walker.nextNode()) {
    starts.set(walker.currentNode, text.length)
    text += (walker.currentNode as Text).data
  }
  const level = Array.from(rows.join(''), Number)
  expect(level).toHaveLength(text.length)
  const letters: DOMRect[] = []
  for (const [line, row] of rows.entries()) {
    // Reverse every run of a level and those above it, the highest level first.
    let order = Array.from(row, (_, index) => letters.length + index)
    for (let high = 9; high > 0; high--) {
      const next: number[] = []
      for (let i = 0; i < order.length;) {
        let end = i
        while (end < order.length && level[order[end]!]! >= high) end++
        if (end > i) next.push(...order.slice(i, end).reverse())
        else next.push(order[end++]!)
        i = end
      }
      order = next
    }
    const boxes = order.map((index) => {
      const width = /[\u200f\u2066-\u2069]/.test(text[index]!) ? 0 : size
      return new DOMRect(0, line * 20, width, 20)
    })
    let x = 0
    if (root.lastElementChild!.matches('[dir=rtl]'))
      x = boxes.reduce((left, { width }) => left - width, 400)
    for (const [i, box] of boxes.entries()) {
      box.x = x
      x += box.width
      letters[order[i]!] = box
    }
  }
  const caret = (index: number, end: 0 | 1) => {
    const { left, right, top } = letters[index]!
    const x = level[index]! % 2 === end ? left : right
    return new DOMRect(engine === 'webkit' ? Math.floor(x) : x, top, 0, 20)
  }
  const rects = (range: Range): DOMRect[] => {
    const node = range.startContainer.firstChild ?? range.startContainer
    const start = starts.get(node)!
    const from = start + range.startOffset
    if (range.collapsed) {
      if (engine === 'none') return []
      if (engine === 'firefox' && !from) return [new DOMRect(400, -20, 0, 20)]
      const ends = from === start + (node as Text).length || (engine === 'firefox' && from > start)
      const places = ends ? [] : [caret(from, 0)]
      if (ends || (engine === 'chrome' && from > start)) places.push(caret(from - 1, 1))
      return places.sort((a, b) => a.left - b.left)
    }
    const to = from + range.toString().length
    const boxes: DOMRect[] = []
    for (let i = from; i < to;) {
      const { top } = letters[i]!
      const same = (at: number) => level[at] === level[i] && letters[at]!.top === top
      let end = i
      while (end < to && same(end)) end++
      let first = i
      while (first > start && same(first - 1)) first--
      let last = end
      while (last < start + (node as Text).length && same(last)) last++
      const edges = (a: number, b: number) => {
        const run = letters.slice(a, b)
        return [Math.min(...run.map((box) => box.left)), Math.max(...run.map((box) => box.right))]
      }
      let [left, right] = edges(i, end) as [number, number]
      const [runLeft, runRight] = edges(first, last)
      if (engine === 'webkit' && left < right) {
        if (left !== runLeft) left = Math.floor(left)
        if (right !== runRight) right = Math.ceil(right)
      }
      boxes.push(new DOMRect(left, top, right - left, 20))
      i = end
    }
    if (engine === 'webkit' && from > start && level[from] !== level[from - 1])
      boxes.unshift(caret(from - 1, 1))
    return boxes
  }
  define(Range.prototype, 'getClientRects', function (this: Range) {
    return rects(this)
  })
  define(Range.prototype, 'getBoundingClientRect', function (this: Range) {
    const all = rects(this)
    const x = Math.min(...all.map((box) => box.left))
    const y = Math.min(...all.map((box) => box.top))
    const width = Math.max(...all.map((box) => box.right)) - x
    return new DOMRect(x, y, width, Math.max(...all.map((box) => box.bottom)) - y)
  })
  return root
}

/** The characters a capture draws, in the order of the text. */
function drawn(root: HTMLElement, options: DomSdfOptions = {}): string {
  const { glyphs, requests } = collectDomSnapshot(root, options) as DomLayoutSnapshot
  const characters = new Map(requests.map(({ key, character }) => [key, character]))
  return glyphs.map(({ glyphKey }) => characters.get(glyphKey)).join('')
}

describe('brackets in right-to-left text', () => {
  const rtl = '<p data-sdf-block dir=rtl style="direction: rtl">'
  const ltr = '<p data-sdf-block>'

  describe.each([
    ['letter by letter', false],
    ['word by word where possible', true],
  ])('read %s', (_, native) => {
    it.each([
      ['a right-to-left block', `${rtl}א (ב) ג`, '1111111', 'א)ב(ג'],
      ['Latin in brackets', `${rtl}א (ab) ג`, '11122111', 'א)ab(ג'],
      ['a bracket that opens the line', `${rtl}(ab) ג`, '122111', ')ab(ג'],
      ['an element in brackets', `${rtl}א (<b>ב</b>) ג`, '1111111', 'א)ב(ג'],
      ['brackets in elements', `${rtl}א <b>(</b>ב<b>)</b>`, '11111', 'א)ב('],
      ['signs and quotes', `${rtl}א &lt; «ב»`, '1111111', 'א>»ב«'],
      ['a left-to-right block', `${ltr}a ב (ג) b`, '001111100', 'aב)ג(b'],
      ['an element in brackets there', `${ltr}ב (<b>ג</b>)`, '11111', 'ב)ג('],
      ['brackets in elements there', `${ltr}ב 1 <b>(</b>ג<b>)</b> a`, '112111100', 'ב1)ג(a'],
      ['an element with its own direction', `${ltr}א <i dir=rtl>(xy)</i>`, '101221', 'א)xy('],
      ['numbers in one', `${ltr}<b style="direction: rtl">(1) 2</b>`, '12112', ')1(2'],
      ['text after a control', `${ltr}a \u2067(ב) ג\u2069 b`, '00011111000', 'a)ב(גb'],
    ])('mirrors them: %s', (_name, html, levels, expected) => {
      if (native) installNativeCanvas()
      for (const engine of ENGINES) {
        expect(drawn(layOut(html, levels, engine))).toBe(expected)
        expect(drawn(layOut(html, levels, engine), { textShaping: 'none' })).toBe(expected)
        expect(drawn(layOut(html, levels, engine, SMALL))).toBe(expected)
      }
    })

    it.each([
      ['Latin text in a right-to-left block', `${rtl}a (b) ג`, '2222211', 'a(b)ג'],
      ['a left-to-right element there', `${rtl}א <i dir=ltr>(1) 2</i>`, '1122222', 'א(1)2'],
      ['a bracket alone in one', `${rtl}א<i dir=ltr>}</i> ב`, '1211', 'א}ב'],
      ['Hebrew in brackets of Latin text', `${ltr}a (ב) <b>ג</b>) b`, '0001001000', 'a(ב)ג)b'],
      ['Latin text', `${ltr}(a) <b>b</b>) &gt; «c»`, '000000000000', '(a)b)>«c»'],
      ['text after a control', `${rtl}א \u2066(1) 2\u2069 ב`, '11122222111', 'א(1)2ב'],
    ])('keeps them: %s', (_name, html, levels, expected) => {
      if (native) installNativeCanvas()
      for (const engine of ENGINES) {
        expect(drawn(layOut(html, levels, engine))).toBe(expected)
        expect(drawn(layOut(html, levels, engine, SMALL))).toBe(expected)
      }
    })
  })

  it('goes by the direction of the element where no caret tells', () => {
    const seen = (html: string, levels: string) => drawn(layOut(html, levels, 'none'))
    expect(seen(`${ltr}a <b style="direction: rtl">1) ב</b>`, '002111')).toBe('a1(ב')
    expect(seen(`${rtl}ב <i style="direction: ltr">(ב) b</i>`, '1123222')).toBe('ב(ב)b')
  })

  it('reads an element behind it letter by letter only if that starts with a sign', () => {
    installNativeCanvas()
    const reads = (html: string, levels: string) => {
      const root = layOut(`${ltr}א <b>${html}</b>`, `11${levels}`)
      const spy = vi.spyOn(Range.prototype, 'getClientRects')
      collectDomSnapshot(root)
      return spy.mock.calls.length
    }
    expect(reads('abcd (efgh)', '00000000000')).toBeLessThan(5)
    // Eight letters, and the lines of their text node. One letter keeps no boxes.
    expect(reads(' - 12 abcd', '1112200000')).toBe(9)
  })

  it('takes no emoji for right-to-left text', () => {
    const collapse = vi.spyOn(Range.prototype, 'collapse')
    expect(drawn(layOut(`${ltr}a❤\ufe0f (b)`, '0000000'))).toBe('a❤\ufe0f(b)')
    expect(collapse).not.toHaveBeenCalled()
    expect(drawn(layOut(`${ltr}aב (b)`, '010000'))).toBe('aב(b)')
    expect(collapse).toHaveBeenCalled()
  })

  it.each([
    // The word gets longer and ends where it did, at the left.
    ['word gets longer', ltr, 'אב1גד (x)', '112110000', 'אהב1גד (x)', '1112110000'],
    // The first number stays where it is, and the second one goes from the left to the right.
    ['word turns into Chinese', ltr, 'א) 12 34', '11122122', '中) 12 34', '00000000'],
    // The second word stands at the left of its line, before as after.
    ['word goes up a line', ltr, 'aa אב גד x', '000/1111100', 'a אב גד x', '00110/1100'],
    // Its line ends at the right, and the sign after it stands at the left.
    ['word goes up one', rtl, 'aa b c d-', '221/222221', 'a b c d-', '2221/2221'],
  ])('reads all text behind an edit again: a %s', (_, block, was, wasLevels, data, levels) => {
    installNativeCanvas()
    const options = { includeRootBackground: false }
    const root = layOut(`${ltr}x</p>${block}${was}`, `0/${wasLevels}`)
    const before = withImmutableCapture(() => collectDomSnapshotIncremental(root, options, null))
    ;(root.lastElementChild!.firstChild as Text).data = data
    layOut(root, `0/${levels}`)
    const after = withImmutableCapture(() => collectDomSnapshotIncremental(root, options, before))
    expect(isIncrementalSnapshot(after)).toBe(true)
    const fresh = collectDomSnapshot(layOut(root.innerHTML, `0/${levels}`), options)
    expect(after.glyphs).toEqual(fresh.glyphs)
  })

  it('leaves them in the order of the source for a caption that reveals its text', () => {
    const { glyphs, requests } = collectDomSnapshot(layOut(`${rtl}א (ב) &lt;»`, '11111111'))
    const lookup = { glyphs: new Map(requests.map((request) => [request.key, request])) }
    expect(Array.from(lookup.glyphs.values(), (request) => request.character)).toContain(')')
    expect([...createGlyphReveal('א (ב) <»', { glyphs }, lookup)]).toEqual([1, 3, 4, 5, 7, 8])
    expect(() => createGlyphReveal('א (ב] <»', { glyphs }, lookup)).toThrow(/differ at offset 4/)
    expect(() => createGlyphReveal('א (ב) <', { glyphs }, lookup)).toThrow(/differ at offset 7/)
  })

  it('leaves the text of a custom reshape alone', () => {
    const reshape = (text: string) => text
    expect(drawn(layOut(`${rtl}א (ב)`, '11111'), { reshape })).toBe('א(ב)')
  })
})

describe('text of both directions', () => {
  const ltr = '<p data-sdf-block>'
  const options = { includeRootBackground: false }
  const placed = (root: HTMLElement, before: DomLayoutSnapshot | null = null) =>
    withImmutableCapture(() => collectDomSnapshotIncremental(root, options, before))
  const lefts = ({ glyphs }: DomLayoutSnapshot) => glyphs.map(({ originX }) => originX)

  it.each([
    // The number stands at the left of the word before it.
    ['a word before a number', `${ltr}a בג 12`, '0011122', [0, 60, 50, 20, 30]],
    [
      'one in an element of its own',
      `${ltr}a <b style="direction: rtl">ב 12</b> ג`,
      '00112211',
      [0, 70, 40, 50, 20],
    ],
    // The first three letters are one joined piece.
    ['joined Arabic letters', `${ltr}a سلام 12`, '001111122', [0, 60, 50, 20, 30]],
    ['a control before a word', `${ltr}a \u200fב 12`, '0011122', [0, 50, 20, 30]],
    ['a word that starts a line', `${ltr}aa בג 12`, '000/11122', [0, 10, 40, 30, 0, 10]],
    [
      'Latin text in a right-to-left block',
      '<p data-sdf-block dir=rtl style="direction: rtl">« ab',
      '1122',
      [390, 360, 370],
    ],
  ])('stands where the browser has it: %s', (_, html, levels, places) => {
    for (const native of [false, true]) {
      if (native) installNativeCanvas()
      for (const engine of ENGINES)
        expect(lefts(placed(layOut(html, levels, engine)))).toEqual(places)
    }
  })

  it('stands there after an edit too', () => {
    installNativeCanvas()
    const root = layOut(`${ltr}x</p>${ltr}a ב 12`, '0/001122', 'webkit')
    const before = placed(root)
    ;(root.lastElementChild!.firstChild as Text).data = 'a בג 12'
    const after = placed(layOut(root, '0/0011122', 'webkit'), before)
    expect(isIncrementalSnapshot(after)).toBe(true)
    expect(lefts(after)).toEqual([0, 0, 60, 50, 20, 30])
  })

  it('stands on the last line of a joined piece that a browser breaks', () => {
    const { glyphs } = placed(layOut(`${ltr}سلام`, '11/11'))
    expect(glyphs.map(({ lineBottom }) => lineBottom)).toEqual([0, 0])
  })
})
