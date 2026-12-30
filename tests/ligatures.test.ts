import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  collectDomSnapshot,
  getSharedReqEntry,
  MAX_SHARED_FONT_CACHES,
  sharedReqCaches,
} from '../src/dom/snapshot.js'

afterEach(() => {
  document.body.replaceChildren()
  vi.restoreAllMocks()
})

function capture(
  tail: string,
  rect = new DOMRect(30, 40, 0, 20),
  style = '',
  blockStyle = '',
  lead = 'f',
) {
  const root = document.body.appendChild(document.createElement('section'))
  root.innerHTML = `<div data-sdf-block style="font: 20px/1 Arial; ${blockStyle}"><span style="color:red">${lead}</span><span style="color:blue;${style}">${tail}</span></div>`
  const block = root.firstElementChild!
  for (const el of [root, block]) {
    vi.spyOn(el, 'getBoundingClientRect').mockReturnValue(new DOMRect(10, 20, 100, 80))
  }
  const createRange = document.createRange.bind(document)
  vi.spyOn(document, 'createRange').mockImplementation(() => {
    const range = createRange()
    Object.defineProperty(range, 'getBoundingClientRect', {
      value: () =>
        range.startContainer === block.firstElementChild!.firstChild
          ? new DOMRect(20, 40, 10, 20)
          : rect,
    })
    return range
  })
  return collectDomSnapshot(root, { pixelsPerUnit: 2, cjkLineBreaking: false })
}

describe('ligatures across inline boundaries', () => {
  it.each(['i', 'f', 'l'])('keeps both letters and the shared advance of f%s', (tail) => {
    const { glyphs, requests } = capture(tail)
    expect(glyphs.map((g) => requests.find((r) => r.key === g.glyphKey)?.character)).toEqual([
      'f',
      tail,
    ])
    expect(glyphs.map((g) => [g.originX, g.advance])).toEqual([
      [5, 2.5],
      [7.5, 2.5],
    ])
    expect(glyphs[1]!.color).not.toEqual(glyphs[0]!.color)
  })

  it.each([
    ['i', new DOMRect(30, 40, 0, 0), '', '', 'f'],
    ['i', new DOMRect(31, 40, 0, 20), '', '', 'f'],
    ['i', new DOMRect(30, 60, 0, 20), '', '', 'f'],
    ['i', undefined, 'font-size: 12px', '', 'f'],
    ['i', undefined, 'visibility:hidden', '', 'f'],
    ['i', undefined, '', 'direction:rtl', 'f'],
    ['i', undefined, '', 'writing-mode:vertical-rl', 'f'],
    ['i', undefined, '', '', 't'],
    ['\u200b', undefined, '', '', 'f'],
  ] as const)(
    'skips unrelated zero-width ranges (%s, %o, %s, %s, %s)',
    (tail, box, style, blockStyle, lead) => {
      expect(capture(tail, box, style, blockStyle, lead).glyphs).toHaveLength(1)
    },
  )
})

/**
 * One line of text in a browser that draws ligatures. As Chromium does, it gives the width of a
 * ligature to its letters in the first element, and an empty box after it to the other letters.
 * Letters with `transform: scaleX(0)` have an empty box where they stand. With a `language`, only
 * the font of that language has ligatures on the canvas. The page draws the letters `zoom` times as
 * large as a canvas, as with `font-size-adjust` or `font-variant-caps`.
 */
function installBrowser(ligatures: Record<string, number>, language?: string, zoom = 1) {
  const runs = Object.keys(ligatures).sort((a, b) => b.length - a.length)
  const measureText = (text: string) => {
    let width = 0
    for (let i = 0; i < text.length;) {
      const known = context.lang === language ? runs : []
      const run = known.find((letters) => text.startsWith(letters, i)) ?? text[i]!
      width += ligatures[run] ?? 10
      i += run.length
    }
    return {
      width,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 8,
      fontBoundingBoxDescent: 2,
    }
  }
  const context: { lang?: string; [key: string]: unknown } = {
    canvas: { lang: '' },
    font: '',
    letterSpacing: '0px',
    measureText,
    ...(language !== undefined && { lang: 'inherit' }),
  }
  const size = (node: Node) => getComputedStyle(node.parentElement!).fontSize
  const hidden = (node: Node) => !!node.parentElement!.style.transform
  /** Left and right of every letter of `target`. */
  const boxes = (target: Node): [left: number, right: number][] => {
    const letters: { node: Node; ch: string; box: [number, number] }[] = []
    const walker = document.createTreeWalker(document.querySelector('[data-sdf-block]')!, 4)
    while (walker.nextNode())
      for (const ch of (walker.currentNode as Text).data)
        letters.push({ node: walker.currentNode, ch, box: [0, 0] })
    let pen = 0
    for (let i = 0; i < letters.length;) {
      const text = letters.map(({ ch }) => ch).join('')
      const run = runs.find(
        (r) =>
          text.startsWith(r, i) &&
          letters
            .slice(i, i + r.length)
            .every(({ node }) => !hidden(node) && size(node) === size(letters[i]!.node)),
      )
      const cluster = letters.slice(i, i + (run?.length ?? 1))
      const first = cluster.filter(({ node }) => node === cluster[0]!.node)
      const width = (zoom * (run ? ligatures[run]! : 10)) / first.length
      for (const [k, letter] of cluster.entries()) {
        const left = pen + Math.min(k, first.length) * width
        letter.box = [left, k < first.length ? left + width : left]
      }
      pen += width * first.length
      i += cluster.length
    }
    const found = letters.filter(({ node }) => node === target).map(({ box }) => box)
    if (!hidden(target)) return found
    const middle = (found[0]![0] + found.at(-1)![1]) / 2
    return found.map(() => [middle, middle])
  }
  const rect = (range: Range) => {
    const all = boxes(range.startContainer).slice(range.startOffset, range.endOffset)
    return new DOMRect(all[0]![0], 0, all.at(-1)![1] - all[0]![0], 20)
  }
  const define = (target: object, key: string, value: unknown) => {
    const before = Object.getOwnPropertyDescriptor(target, key)
    Object.defineProperty(target, key, { configurable: true, value })
    restore.push(() => {
      if (before) Object.defineProperty(target, key, before)
      else Reflect.deleteProperty(target, key)
    })
  }
  // A bound function reads as native code, which lets the capture trust its canvas widths.
  define(
    window,
    'OffscreenCanvas',
    function () {
      return { getContext: () => context }
    }.bind(null),
  )
  define(window, 'CanvasRenderingContext2D', vi.fn())
  define(document, 'fonts', { status: 'loaded', size: 1, addEventListener: vi.fn() })
  define(Range.prototype, 'getBoundingClientRect', function (this: Range) {
    return rect(this)
  })
  define(Range.prototype, 'getClientRects', function (this: Range) {
    const { firstChild } = this.startContainer
    if (firstChild) this.selectNodeContents(firstChild)
    return [rect(this)]
  })
}

const restore: (() => void)[] = []
afterEach(() => {
  for (const undo of restore.splice(0)) undo()
})

/** Puts one line of `html` in the page and reads its letters. */
function read(html: string, family = 'Lig', lang = '') {
  document.body.innerHTML = `<section><div data-sdf-block lang="${lang}" style="font: 20px/1 ${family}">${html}</div></section>`
  for (const el of document.body.querySelectorAll('section, div'))
    vi.spyOn(el, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 400, 20))
  return readAgain()
}

/** Every letter of the page with its left edge. */
function readAgain() {
  const root = document.body.firstElementChild as HTMLElement
  const { glyphs, requests } = collectDomSnapshot(root, { cjkLineBreaking: false })
  const characters = new Map(requests.map((r) => [r.key, r.character]))
  return glyphs.map((g) => `${characters.get(g.glyphKey)!}@${Number(g.originX.toFixed(2))}`)
}

describe('letters of a ligature shared by elements', () => {
  const ligatures = { ffi: 24, ffl: 24, ff: 18, fi: 17, fl: 17, fj: 17 }

  it.each([
    ['one letter, then two', '<a>f</a><span>fi</span>x', ['f@0', 'f@7', 'i@14', 'x@24']],
    ['two letters, then one', '<a>ff</a><span>i</span>x', ['f@0', 'f@7', 'i@14', 'x@24']],
    ['three elements', '<a>f</a><span>f</span><u>l</u>x', ['f@0', 'f@7', 'l@14', 'x@24']],
    [
      'a word cut in its middle',
      'of<span>fice</span>',
      ['o@0', 'f@10', 'f@17', 'i@24', 'c@34', 'e@44'],
    ],
    [
      'a word cut after two',
      'off<span>ice</span>',
      ['o@0', 'f@10', 'f@17', 'i@24', 'c@34', 'e@44'],
    ],
    ['words around it', 'a <a>f</a>ine day', 'a@0 f@20 i@27 n@37 e@47 d@67 a@77 y@87'.split(' ')],
    ['a rarer pair', '<a>f</a>jord', ['f@0', 'j@7', 'o@17', 'r@27', 'd@37']],
  ])('puts every letter where a canvas has it: %s', (_, html, letters) => {
    installBrowser(ligatures)
    expect(read(html)).toEqual(letters)
    // The second read takes what it can from the caches of the first.
    expect(readAgain()).toEqual(letters)
  })

  it.each([
    // Two parts of the ligature are as wide as its first two letters, which it moves first.
    [{ fft: 27, ff: 18 }, ['fft', '<b>ff</b>t'], ['f@0', 'f@7', 't@17']],
    // The last two letters look like a kerned pair then.
    [{ ffi: 27, ff: 19, fi: 16 }, ['ffi', '<b>ff</b>i', 'f<b>fi</b>'], ['f@0', 'f@11', 'i@17']],
  ])(
    'puts every letter in its place, once, where the parts look like others: %o',
    (widths, texts, letters) => {
      installBrowser(widths)
      for (const html of texts) {
        expect(read(html)).toEqual(letters)
        expect(readAgain()).toEqual(letters)
      }
    },
  )

  it.each([
    // Four letters and spaces are as wide as three letters of a canvas.
    ['of fly', 3 / 4, ['o@0', 'f@7.5', 'f@22.5', 'l@30', 'y@37.5']],
    // Three letters are as wide as four of a canvas.
    ['afflux', 4 / 3, ['a@0', 'f@13.33', 'f@26.67', 'l@40', 'u@53.33', 'x@66.67']],
  ])(
    'keeps the boxes of letters that a setting makes smaller or larger: %s',
    (text, zoom, letters) => {
      installBrowser({}, undefined, zoom)
      expect(read(text)).toEqual(letters)
      expect(read(`<a>${text.slice(0, 2)}</a>${text.slice(2)}`)).toEqual(letters)
    },
  )

  it('reads a font with ligatures of one cell letter by letter before a space', () => {
    installBrowser({ ff: 10, fi: 10, fl: 10 })
    const letters = ['o@0', 'f@10', 'f@15', 'i@20', 'c@30', 'e@40', 'x@60']
    expect(read('office <a>x</a>')).toEqual(letters)
    expect(readAgain()).toEqual(letters)
    expect(read('of<a>fice </a>x')).toEqual(letters)
  })

  it('follows an edit that joins or frees a letter and leaves the line where it was', () => {
    installBrowser({ ff: 10, fi: 10, fl: 10 })
    const joined = ['o@0', 'f@10', 'f@15', 'i@20', 'c@30', 'e@40']
    expect(read('<a>of</a>fice')).toEqual(joined)
    const text = document.querySelector('a')!.firstChild as Text
    text.data = 'o '
    expect(readAgain()).toEqual(['o@0', 'f@20', 'i@25', 'c@30', 'e@40'])
    text.data = 'of'
    expect(readAgain()).toEqual(joined)
  })

  it.each([
    ['of', [10, 5, 5]],
    ['off', [10, 3.33, 3.33]],
  ])('keeps nothing of a ligature that an edit after "%s" takes apart', (start, first) => {
    installBrowser({ fi: 10, ff: 10, ffi: 10 })
    const widths = () =>
      collectDomSnapshot(document.body.firstElementChild as HTMLElement).glyphs.map((g) => [
        g.originX,
        g.advance,
        g.decorationWidth,
      ])
    read(`<a>${start}</a>it`)
    expect(widths()[1]!.map((x) => Number(x!.toFixed(2)))).toEqual(first)
    const text = document.querySelector('a')!.nextSibling as Text
    text.data = ' it'
    const edited = widths()
    document.body.replaceChildren()
    read(`<a>${start}</a> it`)
    expect(edited).toEqual(widths())
  })

  it('gives the same letters whether or not the font was read before', () => {
    installBrowser(ligatures)
    const html = 'f<a style="font-size: 30px">first </a>x'
    const letters = read(html)
    read('<a style="font-size: 30px">fine</a>')
    expect(read(html)).toEqual(letters)
  })

  it('keeps every letter after a page has used many fonts', () => {
    installBrowser(ligatures)
    read('x')
    const { font } = collectDomSnapshot(document.body.firstElementChild as HTMLElement).requests[0]!
    // Han text with a language takes two places for each font here. A full table is emptied.
    for (let i = 0; i < MAX_SHARED_FONT_CACHES; i++)
      getSharedReqEntry(sharedReqCaches, { ...font, size: 100 + i }, undefined)
    expect(read('<a>f</a>ix')).toEqual(['f@0', 'i@7', 'x@17'])
  })

  it.each([0, 1, 2, 3])(
    'keeps every letter when its fonts fill the table, %i places left',
    (left) => {
      installBrowser(ligatures)
      read('x')
      const { font } = collectDomSnapshot(document.body.firstElementChild as HTMLElement)
        .requests[0]!
      for (let i = 0; sharedReqCaches.size < MAX_SHARED_FONT_CACHES - left; i++)
        getSharedReqEntry(sharedReqCaches, { ...font, size: 100 + i }, undefined)
      const html = '<b style="font-size: 30px">o</b><a>f</a>ix'
      expect(read(html, `Lig${left}`)).toEqual(['o@0', 'f@10', 'i@17', 'x@27'])
    },
  )

  it.each([
    ['en', 'und'],
    ['ja', 'ja'],
  ])('measures a generic family in the language of the text: %s', (lang, measured) => {
    installBrowser(ligatures, measured)
    const letters = ['f@0', 'i@7', 'x@17']
    const html = '<a style="font: 20px/1 sans-serif">f</a><b style="font: 20px/1 sans-serif">i</b>x'
    expect(read(html, 'sans-serif', lang)).toEqual(letters)
    expect(readAgain()).toEqual(letters)
  })

  it('measures one that only the font settings of the text draw', () => {
    // An offscreen canvas has no such settings, and measures `fi` as two letters.
    installBrowser({ fi: 17 }, 'none')
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      const set = () => this.style.getPropertyValue('font-feature-settings') === '"dlig"'
      return {
        canvas: this,
        lang: 'inherit',
        measureText: (text: string) => ({ width: text === 'fi' && set() ? 17 : text.length * 10 }),
      } as unknown as CanvasRenderingContext2D
    } as never)
    const html = (settings: string) => {
      const style = `style='font-feature-settings: ${settings}'`
      return `<a ${style}>f</a><span ${style}>i</span>x`
    }
    const letters = ['f@0', 'i@7', 'x@17']
    expect(read(html('"dlig"'))).toEqual(letters)
    expect(readAgain()).toEqual(letters)
    // Other settings of the same font are measured on their own.
    expect(read(html('"tnum"'))).toEqual(['f@0', 'x@17'])
  })

  it.each([
    [
      'a word right after a letter',
      'of<b style="transform: scaleX(0)">fice</b> x',
      'o@0 f@10 x@70',
    ],
    ['one letter that would join', 'f<b style="transform: scaleX(0)">i</b> x', 'f@0 x@30'],
    ['two letters', 'f<b style="transform: scaleX(0)">fi</b>x', 'f@0 x@30'],
  ])('leaves out what the page hides: %s', (_, html, letters) => {
    installBrowser(ligatures)
    expect(read(html).join(' ')).toBe(letters)
    expect(readAgain().join(' ')).toBe(letters)
  })

  it('underlines each letter over its own width', () => {
    installBrowser(ligatures)
    const line = 'style="text-decoration-line: underline"'
    read(`<a ${line}>f</a><span ${line}>i</span>x`)
    const { glyphs } = collectDomSnapshot(document.body.firstElementChild as HTMLElement)
    expect(glyphs.map((g) => [g.originX, g.decorationWidth])).toEqual([
      [0, 7],
      [7, 10],
      [17, undefined],
    ])
  })
})
