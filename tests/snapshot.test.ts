import { afterEach, describe, expect, it, vi } from 'vitest'

import { glyphClusters, isEmojiCandidate, isEmojiGrapheme } from '../src/dom/clusters.js'
import { layoutSignatureOf } from '../src/dom/layoutSignature.js'
import { isUnclippedSnapshot } from '../src/text/geometryUtils.js'
import { withImmutableCapture } from '../src/dom/markup.js'
import {
  collectDomSnapshot,
  fastCharW,
  fastWEnd,
  fastWStart,
  fastWWidth,
  fastXs,
  fontsReadyState,
  kernFastWords,
  physicalAlign,
  scanFastWords,
} from '../src/dom/snapshot.js'
import {
  collectDomSnapshotIncremental,
  getIncrementalPatch,
  hasIncrementalCache,
  isIncrementalSnapshot,
  patchMatchesPrevSnapshot,
} from '../src/dom/snapshotIncremental.js'
import { snapshotsEqual } from '../src/dom/snapshotsEqual.js'
import { DomSdf } from '../src/dom/DomSdf.js'
import * as glyphGeometryModule from '../src/text/glyphUpdates.js'
import { createGlyphGeometry } from '../src/text/glyphGeometry.js'
import { updateGlyphContent } from '../src/text/glyphUpdates.js'
import { reflowSnapshot } from '../src/text/reflow.js'
import {
  Mesh,
  Texture,
  WebGPUBackend,
  type InstancedBufferGeometry,
  type WebGPURenderer,
} from 'three/webgpu'
import type { DomLayoutSnapshot, GlyphSlot, SdfAtlas } from '../src/types.js'

interface Box {
  readonly left: number
  readonly top: number
  readonly width: number
  readonly height: number
}

function domRect({ left, top, width, height }: Box): DOMRect {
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

function setBox(element: Element, box: Box): void {
  vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(domRect(box))
}

function installRangeLayout(layout: ReadonlyMap<Text, Box>): void {
  const createRange = document.createRange.bind(document)
  vi.spyOn(document, 'createRange').mockImplementation(() => {
    const range = createRange()
    Object.defineProperty(range, 'getBoundingClientRect', {
      configurable: true,
      value: (): DOMRect => {
        const node = range.startContainer
        if (!(node instanceof Text)) return domRect({ left: 0, top: 0, width: 0, height: 0 })
        const box = layout.get(node)
        if (!box) return domRect({ left: 0, top: 0, width: 0, height: 0 })
        const characterWidth = box.width / Math.max(1, node.data.length)
        return domRect({
          left: box.left + range.startOffset * characterWidth,
          top: box.top,
          width: (range.endOffset - range.startOffset) * characterWidth,
          height: box.height,
        })
      },
    })
    return range
  })
}

function textNode(selector: string): Text {
  const node = document.querySelector(selector)?.firstChild
  if (!(node instanceof Text)) throw new Error(`Expected a text node at ${selector}`)
  return node
}

/** Like installRangeLayout, but with an explicit box (or null) per character offset. */
function installPerCharacterLayout(boxes: ReadonlyMap<Text, readonly (Box | null)[]>): void {
  const createRange = document.createRange.bind(document)
  vi.spyOn(document, 'createRange').mockImplementation(() => {
    const range = createRange()
    Object.defineProperty(range, 'getBoundingClientRect', {
      configurable: true,
      value: (): DOMRect => {
        const node = range.startContainer
        const box = node instanceof Text ? boxes.get(node)?.[range.startOffset] : null
        return domRect(box ?? { left: 0, top: 0, width: 0, height: 0 })
      },
    })
    Object.defineProperty(range, 'getClientRects', {
      configurable: true,
      value: (): DOMRect[] =>
        [...boxes].flatMap(([node, row]) =>
          range.intersectsNode(node) ? row.flatMap((box) => (box ? [domRect(box)] : [])) : [],
        ),
    })
    return range
  })
}

function pretextContext(): CanvasRenderingContext2D {
  return {
    canvas: { lang: '' },
    lang: 'inherit',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    measureText: (text: string) => ({
      width: Array.from(text).length * 10,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 8,
      fontBoundingBoxDescent: 2,
    }),
  } as unknown as CanvasRenderingContext2D
}

afterEach(() => {
  document.body.replaceChildren()
  vi.restoreAllMocks()
})

describe('collectDomSnapshot', () => {
  it.each(['', 'overflow: visible'])(
    'keeps tight-line descenders inside the finite glyph clip (%s)',
    (overflow) => {
      const root = document.body.appendChild(document.createElement('section'))
      root.innerHTML = `<h1 data-sdf-block style="font: 28px/18px Arial; ${overflow}">pgyjq</h1>`
      const block = root.firstElementChild!
      setBox(root, { left: 10, top: 20, width: 200, height: 100 })
      setBox(block, { left: 30, top: 40, width: 80, height: 18 })
      installRangeLayout(
        new Map([[block.firstChild as Text, { left: 28, top: 36, width: 84, height: 28 }]]),
      )

      const snapshot = collectDomSnapshot(root, { includeRootBackground: false, pixelsPerUnit: 2 })

      expect(snapshot.blocks[0]).toMatchObject({ left: 10, width: 40, clip: [10, 31, 50, 40] })
      expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual([
        'p',
        'g',
        'y',
        'j',
        'q',
      ])
      expect(snapshot.glyphs[0]).toMatchObject({ originX: 9, lineBottom: 28, fontSize: 14 })
      for (const glyph of snapshot.glyphs) {
        expect(glyph.clip).toEqual([9, 28, 51, 42])
        expect(glyph.clip).toBe(snapshot.glyphs[0]!.clip)
        expect(glyph.clip.every(Number.isFinite)).toBe(true)
        expect(glyph.lineBottom).toBe(28)
        expect(glyph.advance).toBeCloseTo(8.4)
      }
    },
  )

  it('unions every line text box without changing tight multiline block metrics', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<h1 data-sdf-block style="font: 28px/18px Arial"><span>pgy</span><br><span>jq</span></h1>'
    const block = root.firstElementChild!
    const spans = block.querySelectorAll('span')
    setBox(root, { left: 10, top: 20, width: 200, height: 100 })
    setBox(block, { left: 30, top: 40, width: 80, height: 36 })
    installRangeLayout(
      new Map([
        [spans[0]!.firstChild as Text, { left: 28, top: 36, width: 60, height: 28 }],
        [spans[1]!.firstChild as Text, { left: 32, top: 54, width: 84, height: 28 }],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false, pixelsPerUnit: 2 })

    expect(snapshot.lineCount).toBe(2)
    expect(snapshot.blocks[0]).toMatchObject({
      left: 10,
      width: 40,
      firstBaseline: 28,
      linePitch: 9,
      clip: [10, 22, 50, 40],
    })
    expect(snapshot.glyphs[0]).toMatchObject({ originX: 9, lineBottom: 28 })
    expect(snapshot.glyphs[3]).toMatchObject({ originX: 11, lineBottom: 19 })
    for (const glyph of snapshot.glyphs) {
      expect(glyph.clip).toEqual([9, 19, 53, 42])
      expect(glyph.clip).toBe(snapshot.glyphs[0]!.clip)
    }
  })

  it.each([
    ['overflow: hidden', [10, 31, 50, 40]],
    ['overflow: clip', [10, 31, 50, 40]],
    ['overflow: scroll', [10, 31, 50, 40]],
    ['overflow: auto', [10, 31, 50, 40]],
    ['overflow-x: clip; overflow-y: visible', [10, 28, 50, 42]],
    ['overflow-x: visible; overflow-y: clip', [9, 31, 51, 40]],
  ])('preserves explicit block overflow clipping (%s)', (overflow, expected) => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<h1 data-sdf-block style="font: 28px/18px Arial; ${overflow}">pgyjq</h1>`
    const block = root.firstElementChild! as HTMLElement
    // jsdom does not expand the overflow shorthand into the browser's computed longhands.
    if (block.style.overflow) {
      block.style.overflowX = block.style.overflow
      block.style.overflowY = block.style.overflow
    }
    setBox(root, { left: 10, top: 20, width: 200, height: 100 })
    setBox(block, { left: 30, top: 40, width: 80, height: 18 })
    installRangeLayout(
      new Map([[block.firstChild as Text, { left: 28, top: 36, width: 84, height: 28 }]]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false, pixelsPerUnit: 2 })

    expect(snapshot.blocks[0]!.clip).toEqual([10, 31, 50, 40])
    expect(snapshot.glyphs[0]).toMatchObject({ originX: 9, lineBottom: 28, clip: expected })
  })

  it('includes browser-shaped text boxes outside a tight line without moving its baseline', async () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<h1 data-sdf-block style="font: 28px/18px Arial">pgyjq</h1>'
    const block = root.firstElementChild!
    setBox(root, { left: 10, top: 20, width: 200, height: 100 })
    setBox(block, { left: 30, top: 40, width: 80, height: 18 })
    installRangeLayout(
      new Map([[block.firstChild as Text, { left: 28, top: 36, width: 84, height: 28 }]]),
    )

    const snapshot = await collectDomSnapshot(root, {
      textShaping: 'browser',
      includeRootBackground: false,
      pixelsPerUnit: 2,
    })

    expect(snapshot.glyphs).toHaveLength(1)
    expect(snapshot.glyphs[0]).toMatchObject({
      originX: 9,
      lineBottom: 28,
      baselineOffset: 1,
      clip: [9, 28, 51, 42],
    })
    expect(snapshot.blocks[0]).toMatchObject({ left: 10, width: 40, clip: [10, 31, 50, 40] })
  })

  it('includes Pretext font boxes outside a tight line without changing layout bounds', async () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<h1 data-sdf-block style="border: 0; padding: 0; font: 10px/6px PretextDescenderTest">pgyjq</h1>'
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 100, height: 60 })
    setBox(block, { left: 10, top: 10, width: 50, height: 6 })

    const snapshot = await collectDomSnapshot(root, {
      layoutEngine: 'pretext',
      includeRootBackground: false,
      pixelsPerUnit: 2,
    })

    expect(snapshot.lineCount).toBe(1)
    expect(snapshot.blocks[0]).toMatchObject({ left: 5, width: 25, clip: [5, 22, 30, 25] })
    expect(snapshot.glyphs[0]).toMatchObject({
      originX: 5,
      lineBottom: 21,
      baselineOffset: 1,
      clip: [5, 21, 30, 26],
    })
  })

  it('keeps revisited line sequences and combining marks independent between overlapping blocks', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<p data-sdf-block>AB́C</p><p data-sdf-block>AB́C</p>'
    setBox(root, { left: 0, top: 0, width: 100, height: 60 })
    const boxes = new Map<Text, readonly (Box | null)[]>()
    for (const block of root.children) {
      setBox(block, { left: 0, top: 0, width: 100, height: 60 })
      boxes.set(block.firstChild as Text, [
        { left: 0, top: 0, width: 10, height: 20 },
        { left: 0, top: 24, width: 10, height: 20 },
        null,
        { left: 10, top: 0, width: 10, height: 20 },
      ])
    }
    installPerCharacterLayout(boxes)
    // Per code point, the mark is a glyph of its own that keeps its base's line.
    const capture = collectDomSnapshot(root, { includeRootBackground: false, textShaping: 'none' })
    expect(capture.lineCount).toBe(4)
    expect(capture.glyphs.map(({ sequence }) => sequence)).toEqual([0, 0, 1, 1, 0, 0, 1, 1])
    expect(capture.glyphs.map(({ block }) => block)).toEqual([0, 0, 0, 0, 1, 1, 1, 1])
    expect(capture.glyphs[2]).toMatchObject({ advance: 0, originX: 10, lineBottom: 16 })
  })

  it('skips whitespace Range writes without losing UTF-16 positions or soft breaks', () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    root.textContent = ' \tA\n😀\u00a0B '
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    installRangeLayout(
      new Map([[root.firstChild as Text, { left: 0, top: 0, width: 90, height: 20 }]]),
    )
    const setStart = vi.spyOn(Range.prototype, 'setStart')
    const setEnd = vi.spyOn(Range.prototype, 'setEnd')
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([20, 40, 70])
    // The no-break space before 'B' draws nothing either, but joins it to the emoji.
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual(['soft', 'soft', 'none'])
    expect(setStart.mock.calls.map(([, offset]) => offset)).toEqual([2, 4, 7])
    expect(setEnd.mock.calls.map(([, offset]) => offset)).toEqual([3, 6, 8])
  })

  it('does not measure descendants of display:none and reads them again after revealing', () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    root.innerHTML = '<span style="display: none"><b>Hidden</b></span><i>V</i>'
    const hidden = root.querySelector('span')!
    const hiddenText = root.querySelector('b')!.firstChild as Text
    const visibleText = root.querySelector('i')!.firstChild as Text
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    installRangeLayout(
      new Map([
        [hiddenText, { left: 0, top: 0, width: 60, height: 20 }],
        [visibleText, { left: 60, top: 0, width: 10, height: 20 }],
      ]),
    )
    const setStart = vi.spyOn(Range.prototype, 'setStart')
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.glyphs).toHaveLength(1)
    expect(setStart.mock.calls.map(([node]) => node)).toEqual([visibleText])
    hidden.style.display = 'inline'
    expect(collectDomSnapshot(root, { includeRootBackground: false }).glyphs).toHaveLength(7)
  })

  // Chrome lays a closed <details>' insides out (content-visibility) and reports their rects.
  it('draws a closed <details> by its first <summary> alone, and all of it once open', () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    root.innerHTML = '<details><summary>S</summary>Tx<p>Body</p><summary>Q</summary></details>'
    const details = root.querySelector('details')!
    const [first, second] = root.querySelectorAll('summary')
    setBox(root, { left: 0, top: 0, width: 200, height: 100 })
    installRangeLayout(
      new Map([
        [first!.firstChild as Text, { left: 0, top: 0, width: 10, height: 20 }],
        [first!.nextSibling as Text, { left: 0, top: 20, width: 20, height: 20 }],
        [root.querySelector('p')!.firstChild as Text, { left: 0, top: 40, width: 40, height: 20 }],
        [second!.firstChild as Text, { left: 20, top: 0, width: 10, height: 20 }],
      ]),
    )
    const drawn = (): string =>
      collectDomSnapshot(root, { includeRootBackground: false })
        .glyphs.map(({ glyphKey }) => glyphKey.at(-1))
        .join('')
    expect(drawn()).toBe('S')
    details.open = true
    expect(drawn()).toBe('STxBodyQ')
  })

  // A folded panel, or words for screen readers.
  it('draws no text of a box in a block that clips it and has no room for it', () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    const clip = 'style="display: inline-block; overflow: hidden"'
    root.innerHTML =
      `<b ${clip}></b><b ${clip}>A</b><p style="overflow: hidden">B<i>C</i></p>` +
      '<u style="overflow: hidden">D</u>'
    const [empty, filled] = root.querySelectorAll('b')
    const panel = root.querySelector('p')!
    const size = (element: Element, clientWidth: number, clientHeight: number): void => {
      Object.defineProperties(element, {
        clientWidth: { value: clientWidth, configurable: true },
        clientHeight: { value: clientHeight, configurable: true },
      })
    }
    setBox(root, { left: 0, top: 0, width: 200, height: 100 })
    const at = (left: number) => ({ left, top: 0, width: 10, height: 20 })
    installRangeLayout(
      new Map([
        [filled!.firstChild as Text, at(0)],
        [panel.firstChild as Text, at(10)],
        [panel.querySelector('i')!.firstChild as Text, at(20)],
        [root.querySelector('u')!.firstChild as Text, at(30)],
      ]),
    )
    const drawn = (): string =>
      collectDomSnapshot(root, { includeRootBackground: false })
        .glyphs.map(({ glyphKey }) => glyphKey.at(-1))
        .join('')
    size(empty!, 0, 20)
    size(filled!, 10, 20)
    size(panel, 200, 0)
    // `overflow` does nothing to an inline box, whose client size is always 0.
    expect(drawn()).toBe('AD')
    size(panel, 1, 1)
    expect(drawn()).toBe('AD')
    size(panel, 200, 20)
    expect(drawn()).toBe('ABCD')
    // The source of a scene may be hidden this way: it draws.
    root.style.overflow = 'hidden'
    size(root, 1, 1)
    expect(drawn()).toBe('ABCD')
  })

  it('draws none of the contents of an element with content-visibility: hidden', () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    root.innerHTML =
      '<div style="content-visibility: hidden">A<b>B</b></div><i>V</i>' +
      '<div data-sdf-rect style="content-visibility: hidden; background: red">' +
      '<div data-sdf-rect style="background: blue"></div></div>'
    const [shut, outer] = root.querySelectorAll('div')
    setBox(root, { left: 0, top: 0, width: 200, height: 100 })
    setBox(outer!, { left: 0, top: 60, width: 40, height: 20 })
    setBox(outer!.firstElementChild!, { left: 0, top: 60, width: 20, height: 20 })
    installRangeLayout(
      new Map([
        [shut!.firstChild as Text, { left: 0, top: 0, width: 10, height: 20 }],
        [shut!.querySelector('b')!.firstChild as Text, { left: 10, top: 0, width: 10, height: 20 }],
        [root.querySelector('i')!.firstChild as Text, { left: 0, top: 20, width: 10, height: 20 }],
      ]),
    )
    const capture = () =>
      collectDomSnapshot(root, { includeRootBackground: false, rectSelector: '[data-sdf-rect]' })
    const snapshot = capture()
    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1)).join('')).toBe('V')
    // The element's own box shows; what is inside it does not.
    expect(snapshot.rects).toHaveLength(1)
    shut!.style.contentVisibility = 'visible'
    expect(
      capture()
        .glyphs.map(({ glyphKey }) => glyphKey.at(-1))
        .join(''),
    ).toBe('ABV')
  })

  it('shares font metrics within a capture and refreshes them after fonts or CSS change', () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    root.style.cssText = 'font: 20px/24px Arial; text-decoration-line: overline; opacity: .5'
    root.innerHTML = '<span>A</span><span>B</span><b style="font-size: 40px">C</b>'
    setBox(root, { left: 0, top: 0, width: 200, height: 50 })
    installRangeLayout(
      new Map(
        Array.from(root.children, (element, index) => [
          element.firstChild as Text,
          { left: index * 20, top: 0, width: 20, height: 40 },
        ]),
      ),
    )
    const context = pretextContext()
    let metricScale = 1
    const measure = vi.fn(() => {
      const size = context.font.includes('40px') ? 40 : 20
      return {
        width: size,
        fontBoundingBoxAscent: size * 0.8 * metricScale,
        fontBoundingBoxDescent: size * 0.2 * metricScale,
      } as TextMetrics
    })
    context.measureText = measure
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)
    const first = collectDomSnapshot(root, { includeRootBackground: false })
    expect(measure).toHaveBeenCalledTimes(2)
    expect(first.glyphs.map((glyph) => glyph.decorations?.[0]?.offset)).toEqual([20, 20, 40])
    expect(first.glyphs.map((glyph) => glyph.color[3])).toEqual([0.5, 0.5, 0.5])
    metricScale = 2
    root.style.opacity = '1'
    root.style.textDecorationColor = 'rgb(255, 0, 0)'
    const second = collectDomSnapshot(root, { includeRootBackground: false })
    expect(measure).toHaveBeenCalledTimes(4)
    expect(second.glyphs.map((glyph) => glyph.decorations?.[0]?.offset)).toEqual([40, 40, 80])
    expect(second.glyphs.map((glyph) => glyph.decorations?.[0]?.color)).toEqual([
      [1, 0, 0, 1],
      [1, 0, 0, 1],
      [1, 0, 0, 1],
    ])
    expect(first.glyphs[0]!.decorations?.[0]?.offset).toBe(20)
  })

  it('does not allocate browser shaping helpers when there are no text blocks', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    const createRange = vi.spyOn(document, 'createRange')
    const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext')
    const snapshot = await collectDomSnapshot(root, {
      textShaping: 'browser',
      includeRootBackground: false,
    })
    expect(snapshot.glyphs).toEqual([])
    expect(createRange).not.toHaveBeenCalled()
    expect(getContext).not.toHaveBeenCalled()
  })

  it('locates wrapped browser runs at grapheme boundaries without repeatedly reading the paragraph', async () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.style.cssText = 'font: 16px sans-serif; color: white'
    const words = ['骨園日月花。', '森のがっこう', 'เช้านี้ดอกไม้', '🎋あい𠮷ก้ก']
    const rows = Array.from({ length: 24 }, (_, i) => words[i % words.length]!)
    const text = rows.join('')
    root.textContent = text
    setBox(root, { left: 0, top: 0, width: 160, height: 24 * rows.length })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())

    const offsets = Array.from(new Intl.Segmenter().segment(text), (part) => part.index)
    offsets.push(text.length)
    const ends: number[] = []
    for (const row of rows) ends.push((ends.at(-1) ?? 0) + row.length)
    let boxesRead = 0
    let shifted = false
    const create = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = create()
      Object.defineProperty(range, 'getClientRects', {
        value: () => {
          const { startOffset: from, endOffset: to } = range
          if (!offsets.includes(from) || !offsets.includes(to)) throw new Error('split a grapheme')
          const boxes: DOMRect[] = []
          for (let i = 0; i < rows.length; i++) {
            const start = Math.max(from, ends[i - 1] ?? 0)
            const end = Math.min(to, ends[i]!)
            if (start >= end) continue
            const width = (offsets.indexOf(end) - offsets.indexOf(start)) * 10
            const shift = shifted && from === 0 && to === text.length && i === 2 ? 1 : 0
            boxes.push(domRect({ left: 0, top: 24 * i + shift, width, height: 18 }))
          }
          boxesRead += boxes.length
          return boxes
        },
      })
      return range
    })
    const capture = () =>
      collectDomSnapshot(root, { textShaping: 'browser', includeRootBackground: false })
    const snapshot = await capture()
    const requests = new Map(snapshot.requests.map((r) => [r.key, r.character]))
    expect(snapshot.glyphs.map((g) => requests.get(g.glyphKey))).toEqual(rows)
    expect(snapshot.lineCount).toBe(rows.length)
    // Even one read of each unconsumed suffix would return 300 rectangles.
    expect(boxesRead).toBeLessThan(rows.length * 8)

    // If a hinted box does not match a single grapheme, retry from the live suffix.
    shifted = true
    expect(await capture()).toEqual(snapshot)

    // An ancestor transform can change the height of a partial Range.
    shifted = false
    boxesRead = 0
    root.style.transform = 'skewY(5deg)'
    expect(await capture()).toEqual(snapshot)
    expect(boxesRead).toBeGreaterThanOrEqual(300)
  })

  it('shares browser shaping helpers and keys descent measurements by size and text per capture', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText = 'font: 16px Arial; color: rgb(0, 0, 0)'
    root.innerHTML =
      '<p data-sdf-block>A</p><p data-sdf-block>A</p>' +
      '<p data-sdf-block style="font-size: 32px">A</p><p data-sdf-block>漢</p>'
    setBox(root, { left: 10, top: 20, width: 200, height: 160 })
    const boxes = new Map<Text, Box>()
    for (const [index, block] of Array.from(root.children).entries()) {
      const box = { left: 10, top: 20 + index * 40, width: 100, height: 40 }
      setBox(block, box)
      boxes.set(block.firstChild as Text, box)
    }
    installRangeLayout(boxes)
    const createRange = vi.spyOn(document, 'createRange')
    const canvas = pretextContext()
    let metricScale = 1
    const measure = vi.fn((text: string) => ({
      fontBoundingBoxDescent:
        (text === '漢' ? 5 : canvas.font.includes('32px') ? 4 : 2) * metricScale,
    }))
    canvas.measureText = measure as unknown as typeof canvas.measureText
    const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(canvas)
    const first = await collectDomSnapshot(root, {
      textShaping: 'browser',
      includeRootBackground: false,
      pixelsPerUnit: 2,
    })
    expect(first.glyphs.map(({ baselineOffset }) => baselineOffset)).toEqual([1, 1, 2, 2.5])
    expect(measure).toHaveBeenCalledTimes(3)
    expect(getContext).toHaveBeenCalledTimes(1)
    expect(createRange).toHaveBeenCalledTimes(1)

    metricScale = 2 // A newly loaded fallback font must invalidate all measured descents.
    const second = await collectDomSnapshot(root, {
      textShaping: 'browser',
      includeRootBackground: false,
      pixelsPerUnit: 2,
    })
    expect(second.glyphs.map(({ baselineOffset }) => baselineOffset)).toEqual([2, 2, 4, 5])
    expect(first.glyphs.map(({ baselineOffset }) => baselineOffset)).toEqual([1, 1, 2, 2.5])
    expect(measure).toHaveBeenCalledTimes(6)
    expect(getContext).toHaveBeenCalledTimes(2)
    expect(createRange).toHaveBeenCalledTimes(2)
  })

  it('keeps browser shaping opt-in and includes shaping state in retained keys', async () => {
    const canvas = pretextContext()
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(canvas)
    const root = document.body.appendChild(document.createElement('div'))
    root.setAttribute('data-sdf-block', '')
    root.style.cssText = 'font: 16px Arial; color: white; direction: rtl; letter-spacing: 2px'
    root.lang = 'ar'
    root.textContent = 'سلام'
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    installRangeLayout(
      new Map([[root.firstChild as Text, { left: 40, top: 0, width: 40, height: 20 }]]),
    )
    const plain = collectDomSnapshot(root)
    expect(plain).not.toBeInstanceOf(Promise)
    // By default the word comes in its connected pieces: 'سلا' (alef joins no further) and 'م'.
    expect(plain.requests.map(({ character }) => character)).toEqual(['سلا', 'م'])
    expect(plain.requests[0]).toMatchObject({
      shaping: { direction: 'rtl', language: 'ar', letterSpacing: 0.125, wordSpacing: 0 },
    })
    expect(plain.requests[1]!.shaping).toBeUndefined()
    expect(plain.textShaping).toBeUndefined()
    expect(collectDomSnapshot(root, { textShaping: 'auto' })).toEqual(plain)
    const legacy = collectDomSnapshot(root, { textShaping: 'none' })
    expect(legacy.glyphs).toHaveLength(4)
    expect(legacy.requests.every(({ shaping }) => shaping === undefined)).toBe(true)
    const pending = collectDomSnapshot(root, { textShaping: 'browser' })
    expect(pending).toBeInstanceOf(Promise)
    const shaped = await pending
    expect(shaped.glyphs).toHaveLength(1)
    expect(shaped.glyphs[0]!.baselineOffset).toBe(2)
    expect(canvas.font).toContain('16px')
    expect(shaped.requests[0]).toMatchObject({
      character: 'سلام',
      shaping: { direction: 'rtl', language: 'ar', letterSpacing: 0.125, wordSpacing: 0 },
    })
    root.lang = 'fa'
    const persian = await collectDomSnapshot(root, { textShaping: 'browser' })
    expect(persian.atlasSignature).not.toBe(shaped.atlasSignature)
    root.style.direction = 'ltr'
    const ltr = await collectDomSnapshot(root, { textShaping: 'browser' })
    expect(ltr.atlasSignature).not.toBe(persian.atlasSignature)
  })

  it('rejects incompatible browser shaping options and propagates cancellation', async () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.setAttribute('data-sdf-block', '')
    root.textContent = 'text'
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    for (const options of [
      { layoutEngine: 'pretext' as const },
      { reshape: (text: string) => text },
    ]) {
      await expect(
        collectDomSnapshot(root, { ...options, textShaping: 'browser' }),
      ).rejects.toThrow('requires Range')
    }
    await expect(
      collectDomSnapshot(root, { textShaping: 'browser', textBackend: 'windfoil' }),
    ).rejects.toThrow('requires SDF')
    const controller = new AbortController()
    const reason = new Error('capture cancelled')
    controller.abort(reason)
    await expect(
      collectDomSnapshot(root, { textShaping: 'browser', signal: controller.signal }),
    ).rejects.toBe(reason)
  })

  it('captures inherited solid decorations with CSS color, thickness, and underline offset', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block style="font: 20px/24px serif; text-decoration-line: underline overline line-through; text-decoration-style: solid; text-decoration-color: rgb(255, 0, 0); text-decoration-thickness: 2px; text-underline-offset: 3px"><span style="font: 20px/24px serif; text-decoration-line: none">AB</span></p>'
    document.body.append(root)
    const block = root.querySelector('p')!
    const span = root.querySelector('span')!
    setBox(root, { left: 0, top: 0, width: 100, height: 60 })
    setBox(block, { left: 0, top: 0, width: 100, height: 40 })
    installRangeLayout(
      new Map([[span.firstChild as Text, { left: 0, top: 10, width: 40, height: 20 }]]),
    )
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const snapshot = collectDomSnapshot(root, { pixelsPerUnit: 2, includeRootBackground: false })
    expect(snapshot.glyphs[0]!.decorationWidth).toBe(10)
    expect(snapshot.glyphs[0]!.decorations).toEqual([
      { line: 'underline', color: [1, 0, 0, 1], thickness: 1, offset: -0.5 },
      { line: 'overline', color: [1, 0, 0, 1], thickness: 1, offset: 5 },
      { line: 'line-through', color: [1, 0, 0, 1], thickness: 1, offset: 4 },
    ])
    expect(snapshot.glyphs[1]!.decorations).toBe(snapshot.glyphs[0]!.decorations)
    block.setAttribute('style', 'text-decoration-line: underline; text-decoration-style: wavy')
    expect(collectDomSnapshot(root).glyphs[0]!.decorations).toBeUndefined()
  })

  it('uses Pretext without creating a DOM Range when requested', async () => {
    const root = document.createElement('section')
    // Keep the mocked content box explicit: jsdom 30 reports nonzero default border widths.
    root.innerHTML =
      '<p data-sdf-block style="border: 0; font: 10px/12px PretextTest; color: rgb(255, 255, 255); text-decoration-line: underline">AB CD</p>'
    document.body.append(root)
    const block = root.querySelector('p')!
    setBox(root, { left: 0, top: 0, width: 100, height: 60 })
    setBox(block, { left: 10, top: 10, width: 25, height: 30 })

    const context = {
      font: '',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      measureText: (text: string) => ({
        width: Array.from(text).length * 10,
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 8,
        fontBoundingBoxDescent: 2,
      }),
    } as unknown as CanvasRenderingContext2D
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)
    const createRange = vi.spyOn(document, 'createRange')

    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })

    expect(createRange).not.toHaveBeenCalled()
    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual(['A', 'B', 'C', 'D'])
    expect(snapshot.glyphs.map(({ sequence }) => sequence)).toEqual([0, 1, 0, 1])
    expect(snapshot.glyphs[0]!.decorations?.[0]).toMatchObject({ line: 'underline', offset: 1 })
    expect(snapshot.glyphs[0]!.decorationWidth).toBe(10)
    expect(snapshot.lineCount).toBe(2)
    expect(new Set(snapshot.glyphs.map(({ lineBottom }) => lineBottom)).size).toBe(2)
  })

  it('assigns nested text to its nearest block exactly once and scales captured layout', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<div data-sdf-block id="outer" style="color: rgb(255, 0, 0); font-size: 20px; line-height: 24px">' +
      '<span id="a" data-sdf-depth="3">A</span>' +
      '<div data-sdf-block id="inner"><span id="b">B</span></div>' +
      '<span data-sdf-ignore><span id="ignored">C</span></span>' +
      '</div>'
    document.body.append(root)

    const outer = document.querySelector('#outer')!
    const inner = document.querySelector('#inner')!
    setBox(root, { left: 10, top: 20, width: 200, height: 100 })
    setBox(outer, { left: 20, top: 30, width: 180, height: 50 })
    setBox(inner, { left: 30, top: 45, width: 80, height: 20 })

    installRangeLayout(
      new Map([
        [textNode('#a'), { left: 25, top: 35, width: 12, height: 20 }],
        [textNode('#b'), { left: 35, top: 47, width: 12, height: 20 }],
        [textNode('#ignored'), { left: 50, top: 55, width: 12, height: 20 }],
      ]),
    )

    const snapshot = collectDomSnapshot(root, {
      includeRootBackground: false,
      pixelsPerUnit: 2,
      textDepth: 7,
    })

    expect(snapshot.width).toBe(100)
    expect(snapshot.height).toBe(50)
    expect(snapshot.glyphs).toHaveLength(2)
    expect(snapshot.requests.map(({ character }) => character)).toEqual(['A', 'B'])
    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual(['A', 'B'])
    expect(snapshot.glyphs[0]).toMatchObject({
      originX: 7.5,
      lineBottom: 32.5,
      clip: [5, 20, 95, 45],
      sequence: 0,
      z: 3,
    })
    expect(snapshot.glyphs[1]).toMatchObject({
      originX: 12.5,
      clip: [10, 26.5, 50, 37.5],
      sequence: 0,
      z: 7,
    })
    expect(snapshot.lineCount).toBe(2)
    expect(snapshot.atlasSignature).toContain('\u0000A')
    expect(snapshot.atlasSignature).toContain('\u0000B')
    expect(snapshot.atlasSignature).not.toContain('\u0000C')
  })

  it('omits hidden, transparent, ignored, and zero-area content while preserving effective alpha', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<div data-sdf-block id="visible-text" style="opacity: .5; color: rgba(255, 255, 255, .4)">V</div>' +
      '<div data-sdf-block id="display-none" style="display: none">D</div>' +
      '<div data-sdf-block id="visibility-hidden" style="visibility: hidden">H</div>' +
      '<div data-sdf-block><span id="transparent-text" style="opacity: 0">O</span></div>' +
      '<div data-sdf-block><span id="zero-text">Z</span></div>' +
      '<div data-sdf-ignore><div data-sdf-block id="ignored-text">I</div></div>' +
      '<div data-sdf-rect id="visible-rect" data-sdf-depth="4" data-sdf-receive-shadow ' +
      'style="background-color: rgb(10 20 30 / 50%); opacity: .5; border-top-left-radius: 25%"></div>' +
      '<div data-sdf-rect id="hidden-rect" style="display: none; background: red"></div>' +
      '<div data-sdf-rect id="transparent-rect" style="background: transparent"></div>' +
      '<div data-sdf-rect id="zero-rect" style="background: red"></div>' +
      '<div data-sdf-ignore><div data-sdf-rect id="ignored-rect" style="background: red"></div></div>'
    document.body.append(root)

    setBox(root, { left: 0, top: 0, width: 160, height: 100 })
    for (const element of root.querySelectorAll('[data-sdf-block]')) {
      setBox(element, { left: 10, top: 10, width: 100, height: 20 })
    }
    setBox(document.querySelector('#visible-rect')!, {
      left: 20,
      top: 40,
      width: 40,
      height: 20,
    })
    setBox(document.querySelector('#hidden-rect')!, {
      left: 20,
      top: 65,
      width: 40,
      height: 20,
    })
    setBox(document.querySelector('#transparent-rect')!, {
      left: 65,
      top: 40,
      width: 40,
      height: 20,
    })
    setBox(document.querySelector('#zero-rect')!, {
      left: 0,
      top: 0,
      width: 0,
      height: 0,
    })
    setBox(document.querySelector('#ignored-rect')!, {
      left: 110,
      top: 40,
      width: 40,
      height: 20,
    })

    const rangeLayout = new Map<Text, Box>()
    for (const character of ['V', 'D', 'H', 'O', 'I']) {
      rangeLayout.set(
        textNode(
          `#${character === 'V' ? 'visible-text' : character === 'D' ? 'display-none' : character === 'H' ? 'visibility-hidden' : character === 'O' ? 'transparent-text' : 'ignored-text'}`,
        ),
        {
          left: 10,
          top: 10,
          width: 10,
          height: 16,
        },
      )
    }
    rangeLayout.set(textNode('#zero-text'), { left: 10, top: 10, width: 0, height: 0 })
    installRangeLayout(rangeLayout)

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    expect(snapshot.requests.map(({ character }) => character)).toEqual(['V'])
    expect(snapshot.glyphs).toHaveLength(1)
    expect(snapshot.glyphs[0]!.color[3]).toBeCloseTo(0.2)
    expect(snapshot.rects).toEqual([
      expect.objectContaining({
        rect: [20, 40, 60, 60],
        radius: 5,
        z: 4,
        receiveShadow: true,
      }),
    ])
    expect(snapshot.rects[0]!.color[3]).toBeCloseTo(0.25)
  })

  it('reads the data-text-* markup names as it reads the data-sdf-* ones', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<div data-text-block id="text-block" style="color: rgb(255, 0, 0)">' +
      '<span id="deep" data-text-depth="3">A</span>' +
      '<span data-text-ignore><span id="text-ignored">C</span></span>' +
      '</div>' +
      '<div data-text-rect id="text-rect" data-text-depth="4" data-text-receive-shadow ' +
      'style="background-color: rgb(10 20 30)"></div>' +
      // Both names on one element: the data-text-* value wins.
      '<div data-text-rect id="both-rect" data-text-depth="6" data-sdf-depth="2" ' +
      'style="background-color: rgb(10 20 30)"></div>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 100 })
    setBox(document.querySelector('#text-block')!, { left: 10, top: 10, width: 100, height: 20 })
    setBox(document.querySelector('#text-rect')!, { left: 20, top: 40, width: 40, height: 20 })
    setBox(document.querySelector('#both-rect')!, { left: 80, top: 40, width: 40, height: 20 })
    installRangeLayout(
      new Map([
        [textNode('#deep'), { left: 10, top: 10, width: 10, height: 16 }],
        [textNode('#text-ignored'), { left: 30, top: 10, width: 10, height: 16 }],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    expect(snapshot.requests.map(({ character }) => character)).toEqual(['A'])
    expect(snapshot.glyphs).toEqual([expect.objectContaining({ z: 3 })])
    expect(snapshot.rects).toEqual([
      expect.objectContaining({ rect: [20, 40, 60, 60], z: 4, receiveShadow: true }),
      expect.objectContaining({ rect: [80, 40, 120, 60], z: 6, receiveShadow: false }),
    ])
  })

  it('validates browser attachment, source bounds, and pixels-per-unit before capture', () => {
    const detached = document.createElement('div')
    setBox(detached, { left: 0, top: 0, width: 100, height: 50 })
    expect(() => collectDomSnapshot(detached)).toThrow('must be connected')

    document.body.append(detached)
    setBox(detached, { left: 0, top: 0, width: 0, height: 50 })
    expect(() => collectDomSnapshot(detached)).toThrow('has no layout box')

    setBox(detached, { left: 0, top: 0, width: 100, height: 50 })
    for (const pixelsPerUnit of [0, -1, Number.POSITIVE_INFINITY, Number.NaN]) {
      expect(() => collectDomSnapshot(detached, { pixelsPerUnit })).toThrow(
        'pixelsPerUnit must be a positive finite number',
      )
    }
  })

  it.each([undefined, '.badge'])(
    'measures each text badge once per capture (%s)',
    (rectSelector) => {
      const root = document.body.appendChild(document.createElement('section'))
      const rectAttribute = rectSelector ? '' : 'data-text-rect'
      const badge = `<span class="badge" data-text-block ${rectAttribute} style="background:red">A</span>`
      root.innerHTML = badge + badge
      setBox(root, { left: 5, top: 10, width: 120, height: 40 })
      const badges = [...root.children]
      const boxes = badges.map((_, i) => ({ left: 10 + i * 40, top: 15, width: 20, height: 10 }))
      const reads = badges.map((el, i) =>
        vi.spyOn(el, 'getBoundingClientRect').mockImplementation(() => domRect(boxes[i]!)),
      )
      installRangeLayout(new Map(badges.map((el, i) => [el.firstChild as Text, boxes[i]!])))
      const options = { includeRootBackground: false, ...(rectSelector && { rectSelector }) }
      for (const shift of [0, 12]) {
        boxes[0]!.left = 10 + shift
        const snapshot = collectDomSnapshot(root, options)
        expect(snapshot.rects.map((rect) => rect.rect)).toEqual([
          [5 + shift, 25, 25 + shift, 35],
          [45, 25, 65, 35],
        ])
        expect(snapshot.glyphs.map((glyph) => glyph.originX)).toEqual([5 + shift, 45])
      }
      for (const read of reads) expect(read).toHaveBeenCalledTimes(2)
    },
  )

  it('captures the root itself as text and a rounded background when it opts in', () => {
    const root = document.createElement('section')
    root.setAttribute('data-sdf-block', '')
    root.setAttribute('data-sdf-rect', '')
    root.setAttribute('data-sdf-receive-shadow', '')
    root.style.cssText =
      'background: rgb(20, 40, 60); border-top-left-radius: 10px; color: #fff; font-size: 16px'
    root.textContent = 'R'
    document.body.append(root)
    const read = vi
      .spyOn(root, 'getBoundingClientRect')
      .mockReturnValue(domRect({ left: 5, top: 10, width: 120, height: 40 }))
    installRangeLayout(
      new Map([[root.firstChild as Text, { left: 10, top: 20, width: 10, height: 16 }]]),
    )

    const snapshot = collectDomSnapshot(root)
    expect(read).toHaveBeenCalledTimes(1)

    expect(snapshot.requests.map(({ character }) => character)).toEqual(['R'])
    expect(snapshot.rects).toHaveLength(1)
    expect(snapshot.rects[0]).toMatchObject({
      rect: [0, 0, 120, 40],
      radius: 10,
      z: -1,
      receiveShadow: true,
    })
  })

  it('honors custom selectors and deduplicates repeated glyph requests on one line', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p class="copy" style="font-family: serif; font-style: italic; font-variant: small-caps; font-weight: 700">AA</p>' +
      '<div class="skip"><p class="copy" id="custom-ignored">X</p></div>' +
      '<div class="panel" style="background: rgb(20, 30, 40)"></div>'
    document.body.append(root)
    const copy = root.querySelector('.copy')!
    const panel = root.querySelector('.panel')!
    setBox(root, { left: 0, top: 0, width: 200, height: 80 })
    setBox(copy, { left: 10, top: 10, width: 100, height: 20 })
    setBox(panel, { left: 10, top: 40, width: 100, height: 20 })
    setBox(root.querySelector('#custom-ignored')!, {
      left: 10,
      top: 10,
      width: 100,
      height: 20,
    })
    installRangeLayout(
      new Map([
        [copy.firstChild as Text, { left: 10, top: 10, width: 20, height: 16 }],
        [textNode('#custom-ignored'), { left: 10, top: 10, width: 10, height: 16 }],
      ]),
    )

    const snapshot = collectDomSnapshot(root, {
      textSelector: '.copy',
      rectSelector: '.panel',
      ignoreSelector: '.skip',
      includeRootBackground: false,
      bakeSize: 128,
    })

    expect(snapshot.glyphs.map(({ sequence }) => sequence)).toEqual([0, 1])
    expect(snapshot.requests).toHaveLength(1)
    expect(snapshot.requests[0]!.character).toBe('A')
    expect(snapshot.requests[0]!.font.canvasFont).toContain('italic small-caps 700 128px serif')
    expect(snapshot.rects).toHaveLength(1)
    expect(snapshot.rects[0]!.rect).toEqual([10, 20, 110, 40])
  })

  it.each([
    ['oblique 10deg', 'oblique 10deg'],
    // Safari's canvas draws a bare one upright.
    ['oblique', 'oblique 14deg'],
    ['italic', 'italic'],
  ])('draws letters with the slant of the page: %s', (style, slant) => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font-family: serif; font-weight: 400; font-size: 20px; font-style: ${style}">A</p>`
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 200, height: 80 })
    setBox(block, { left: 0, top: 0, width: 200, height: 20 })
    installRangeLayout(
      new Map([[block.firstChild as Text, { left: 0, top: 0, width: 10, height: 20 }]]),
    )
    const [request] = collectDomSnapshot(root, { bakeSize: 64 }).requests
    expect(request!.font).toMatchObject({ canvasFont: `${slant} 400 64px serif`, style })
  })

  it('reserves extraGlyphs for every captured font without emitting instances', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block style="font-family: serif; font-weight: 400">A</p>' +
      '<p data-sdf-block style="font-family: serif; font-weight: 700">A</p>'
    document.body.append(root)
    const [light, bold] = Array.from(root.querySelectorAll('p'))
    setBox(root, { left: 0, top: 0, width: 200, height: 80 })
    setBox(light!, { left: 0, top: 0, width: 100, height: 20 })
    setBox(bold!, { left: 0, top: 20, width: 100, height: 20 })
    installRangeLayout(
      new Map([
        [light!.firstChild as Text, { left: 0, top: 0, width: 10, height: 16 }],
        [bold!.firstChild as Text, { left: 0, top: 20, width: 10, height: 16 }],
      ]),
    )

    const baseline = collectDomSnapshot(root, { includeRootBackground: false })
    const snapshot = collectDomSnapshot(root, {
      includeRootBackground: false,
      // Whitespace is skipped, and 'A' is already present, so neither duplicates.
      extraGlyphs: '01A ',
    })

    // Two weights x {A, 0, 1}: the extras are baked once per captured font.
    expect(baseline.requests).toHaveLength(2)
    expect(snapshot.requests).toHaveLength(6)
    expect(snapshot.requests.filter((request) => request.character === '0')).toHaveLength(2)
    // Reserved slots are atlas-only; nothing extra is drawn.
    expect(snapshot.glyphs).toHaveLength(baseline.glyphs.length)
    expect(snapshot.atlasSignature).not.toBe(baseline.atlasSignature)
  })

  it('reserves data-text-extra-glyphs and data-sdf-extra-glyphs only for each element font and coexists with extraGlyphs', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block style="font-family: serif; font-weight: 400">A</p>' +
      '<p data-sdf-block style="font-family: serif; font-weight: 700" data-sdf-extra-glyphs="01A ">A</p>' +
      '<p data-sdf-block style="font-family: monospace; font-weight: 400" data-text-extra-glyphs="xy" data-sdf-extra-glyphs="zz">B</p>' +
      '<p data-sdf-block style="font-family: \'Apple Color Emoji\'" data-sdf-extra-glyphs="9 🚀">🎨</p>'
    document.body.append(root)
    const paragraphs = Array.from(root.querySelectorAll('p'))
    setBox(root, { left: 0, top: 0, width: 200, height: 100 })
    paragraphs.forEach((p, index) =>
      setBox(p, { left: 0, top: index * 20, width: 100, height: 20 }),
    )
    installRangeLayout(
      new Map(
        paragraphs.map((p, index) => [
          p.firstChild as Text,
          { left: 0, top: index * 20, width: 10, height: 16 },
        ]),
      ),
    )

    const snapshot = collectDomSnapshot(root, {
      includeRootBackground: false,
      extraGlyphs: '!',
    })

    // Only the 4 DOM glyphs emit instances.
    expect(snapshot.glyphs).toHaveLength(4)
    expect(
      snapshot.requests
        .filter((r) => r.character === '0')
        .map((r) => `${r.font.family}:${r.font.weight}`),
    ).toEqual(['serif:700'])
    expect(
      snapshot.requests
        .filter((r) => r.character === '1')
        .map((r) => `${r.font.family}:${r.font.weight}`),
    ).toEqual(['serif:700'])
    expect(
      snapshot.requests
        .filter((r) => r.character === 'x' || r.character === 'y')
        .map((r) => r.font.family),
    ).toEqual(['monospace', 'monospace'])
    expect(snapshot.requests.some((r) => r.character === 'z')).toBe(false)
    // Emoji-only font skips non-emoji '9' and reserves '🚀', while global extraGlyphs '!' hits all 3 non-emoji fonts.
    const emojiReqs = snapshot.requests.filter((r) => /emoji/i.test(r.font.family))
    expect(emojiReqs.map((r) => r.character).sort()).toEqual(['🎨', '🚀'])
    expect(snapshot.requests.filter((r) => r.character === '!')).toHaveLength(3)
  })

  it('does not double-count or leak parent/child fonts for per-element extra glyphs', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<div data-sdf-block style="font-family: serif; font-weight: 400" data-sdf-extra-glyphs="01">' +
      'A<span style="font-weight: 700">B</span>' +
      '<strong data-sdf-block style="font-weight: 700" data-text-extra-glyphs="23">C</strong>' +
      '<em data-sdf-ignore style="font-weight: 900" data-sdf-extra-glyphs="4">D</em>' +
      '</div>'
    document.body.append(root)
    const div = root.querySelector('div')!
    const span = root.querySelector('span')!
    const strong = root.querySelector('strong')!
    const em = root.querySelector('em')!
    for (const el of [root, div, span, strong, em]) {
      setBox(el, { left: 0, top: 0, width: 200, height: 40 })
    }
    installRangeLayout(
      new Map([
        [div.firstChild as Text, { left: 0, top: 0, width: 10, height: 16 }],
        [span.firstChild as Text, { left: 10, top: 0, width: 10, height: 16 }],
        [strong.firstChild as Text, { left: 20, top: 0, width: 10, height: 16 }],
        [em.firstChild as Text, { left: 30, top: 0, width: 10, height: 16 }],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.glyphs).toHaveLength(3)
    expect(
      snapshot.requests
        .filter((r) => r.character === '0' || r.character === '1')
        .map((r) => r.font.weight),
    ).toEqual(['400', '400'])
    expect(
      snapshot.requests
        .filter((r) => r.character === '2' || r.character === '3')
        .map((r) => r.font.weight),
    ).toEqual(['700', '700'])
    expect(snapshot.requests.some((r) => r.character === '4')).toBe(false)
  })

  it('captures colours as DOM-exact sRGB values instead of linear light', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block id="dark-text" style="color: rgb(17, 17, 17)">A</p>' +
      '<div data-sdf-rect id="dark-rect" style="background-color: rgb(20, 40, 60)"></div>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 100, height: 60 })
    setBox(document.querySelector('#dark-text')!, { left: 0, top: 0, width: 100, height: 20 })
    setBox(document.querySelector('#dark-rect')!, { left: 0, top: 30, width: 100, height: 20 })
    installRangeLayout(
      new Map([[textNode('#dark-text'), { left: 2, top: 2, width: 10, height: 16 }]]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    // #111111 must survive the Uint8 instance attribute exactly as the DOM
    // shows it; the old linear conversion quantized it back as ~#0d0d0d.
    expect(snapshot.glyphs[0]!.color.slice(0, 3)).toEqual([17 / 255, 17 / 255, 17 / 255])
    expect(snapshot.rects[0]!.color.slice(0, 3)).toEqual([20 / 255, 40 / 255, 60 / 255])
  })

  it('anchors combining marks to the caret after their base glyph', () => {
    const root = document.createElement('section')
    root.innerHTML = '<p data-sdf-block id="marked">éx</p>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(document.querySelector('#marked')!, { left: 0, top: 0, width: 100, height: 20 })
    installPerCharacterLayout(
      new Map([
        [
          textNode('#marked'),
          [
            { left: 10, top: 4, width: 10, height: 16 },
            // U+0301 advances the pen by nothing: its Range collapses.
            null,
            { left: 20, top: 4, width: 10, height: 16 },
          ],
        ],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false, textShaping: 'none' })

    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual(['e', '́', 'x'])
    const [base, mark] = snapshot.glyphs
    // The caret after 'e' sits at its origin plus its ink width.
    expect(mark!.originX).toBeCloseTo(base!.originX + 10, 6)
    expect(mark!.lineBottom).toBe(base!.lineBottom)
    expect(mark!.breakBefore).toBe('none')
    // The following glyph back-fills the mark's advance, keeping word width.
    expect(mark!.advance).toBeCloseTo(0, 6)
    expect(snapshot.glyphs.map(({ sequence }) => sequence)).toEqual([0, 1, 2])
    expect(snapshot.requests.some(({ character }) => character === '́')).toBe(true)
  })

  it('draws a combining mark with its base as one shaped glyph by default', () => {
    const root = document.createElement('section')
    root.innerHTML = '<p data-sdf-block id="marked" lang="fr">e\u0301x</p>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(document.querySelector('#marked')!, { left: 0, top: 0, width: 100, height: 20 })
    installPerCharacterLayout(
      new Map([
        [
          textNode('#marked'),
          [
            { left: 10, top: 4, width: 10, height: 16 },
            null,
            { left: 20, top: 4, width: 10, height: 16 },
          ],
        ],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    expect(snapshot.requests.map(({ character }) => character)).toEqual(['e\u0301', 'x'])
    expect(snapshot.requests[0]).toMatchObject({
      shaping: { direction: 'ltr', language: 'fr', letterSpacing: 0, wordSpacing: 0 },
    })
    expect(snapshot.requests[1]!.shaping).toBeUndefined()
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([10, 20])
    expect(snapshot.glyphs.map(({ sequence }) => sequence)).toEqual([0, 1])
  })

  it('keeps repeated shaped clusters scoped to their own inline language', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.setAttribute('data-text-block', '')
    root.innerHTML =
      '<span id="fr" lang="fr">e\u0301e\u0301</span><span id="en" lang="en">e\u0301e\u0301</span>'
    setBox(root, { left: 0, top: 0, width: 100, height: 20 })
    installRangeLayout(
      new Map([
        [textNode('#fr'), { left: 0, top: 0, width: 20, height: 20 }],
        [textNode('#en'), { left: 20, top: 0, width: 20, height: 20 }],
      ]),
    )
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    const keys = snapshot.glyphs.map((g) => g.glyphKey)
    expect(keys).toEqual([keys[0], keys[0], keys[2], keys[2]])
    expect(keys[0]).not.toBe(keys[2])
    expect(snapshot.requests.map((r) => r.shaping?.language).toSorted()).toEqual(['en', 'fr'])
  })

  it('preserves shaping after a long run of distinct clusters', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.setAttribute('data-text-block', '')
    root.lang = 'fr'
    const distinct = Array.from({ length: 70 }, (_, i) =>
      String.fromCharCode(65 + (i % 26), 0x300 + (i % 5)),
    )
    root.textContent = distinct.join('') + distinct[0]! + '!'
    setBox(root, { left: 0, top: 0, width: 2000, height: 20 })
    installRangeLayout(
      new Map([[root.firstChild as Text, { left: 0, top: 0, width: 1430, height: 20 }]]),
    )
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.glyphs).toHaveLength(72)
    expect(snapshot.glyphs[70]!.glyphKey).toBe(snapshot.glyphs[0]!.glyphKey)
    expect(snapshot.requests.filter((r) => r.shaping?.language === 'fr')).toHaveLength(70)
    expect(snapshot.requests.find((r) => r.character === '!')?.shaping).toBeUndefined()
  })

  it('still drops a combining mark that has no base glyph to anchor to', () => {
    const root = document.createElement('section')
    root.innerHTML = '<p data-sdf-block id="orphan">́a</p>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(document.querySelector('#orphan')!, { left: 0, top: 0, width: 100, height: 20 })
    installPerCharacterLayout(
      new Map([[textNode('#orphan'), [null, { left: 10, top: 4, width: 10, height: 16 }]]]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual(['a'])
  })

  it('forces hard breaks at <br> and between nested block children in pretext mode', async () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block id="br-block" style="font: 10px PretextTest; line-height: 12px; color: #fff">AB<br>CD</p>' +
      '<div data-sdf-block id="nested-block" style="font: 10px PretextTest; line-height: 12px; color: #fff">' +
      '<div>EF</div><div>GH</div></div>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 120 })
    setBox(document.querySelector('#br-block')!, { left: 0, top: 0, width: 100, height: 30 })
    setBox(document.querySelector('#nested-block')!, { left: 0, top: 40, width: 100, height: 30 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())

    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })

    const byCharacter = (character: string) =>
      snapshot.glyphs.find(({ glyphKey }) => glyphKey.endsWith(character))!
    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual([
      'A',
      'B',
      'C',
      'D',
      'E',
      'F',
      'G',
      'H',
    ])
    // <br> pushes CD onto its own line and records a break reflow must keep.
    expect(byCharacter('C').breakBefore).toBe('hard')
    expect(byCharacter('C').lineBottom).toBeLessThan(byCharacter('A').lineBottom)
    // Nested block-level children each start their own paragraph.
    expect(byCharacter('G').breakBefore).toBe('hard')
    expect(byCharacter('G').lineBottom).toBeLessThan(byCharacter('E').lineBottom)
  })

  it('keeps automatic optical-size outlines distinct only for Windfoil', () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block><span id="small" style="font-size: 12px">A</span>' +
      '<span id="large" style="font-size: 72px">A</span></p>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 90 })
    setBox(root.querySelector('p')!, { left: 0, top: 0, width: 200, height: 90 })
    installRangeLayout(
      new Map([
        [textNode('#small'), { left: 0, top: 60, width: 8, height: 12 }],
        [textNode('#large'), { left: 20, top: 0, width: 48, height: 72 }],
      ]),
    )

    const sdf = collectDomSnapshot(root, { includeRootBackground: false })
    const windfoil = collectDomSnapshot(root, {
      includeRootBackground: false,
      textBackend: 'windfoil',
    })

    // SDF draws both instances from one scalable slot. Windfoil's provider
    // must see both CSS sizes because `font-optical-sizing: auto` may select
    // different outlines for them.
    expect(sdf.requests).toHaveLength(1)
    expect(windfoil.requests.map(({ font }) => font.size).sort((a, b) => a - b)).toEqual([12, 72])
    expect(new Set(windfoil.glyphs.map(({ glyphKey }) => glyphKey))).toHaveProperty('size', 2)
  })

  it('keeps pairwise measurements separate per font size', async () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block style="font: 32px PretextTest; line-height: 40px; color: #fff">AB ' +
      '<span style="font-size: 16px">AB</span></p>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 400, height: 60 })
    setBox(root.querySelector('p')!, { left: 0, top: 0, width: 400, height: 40 })
    // Width scales with the context's font size, like a real canvas.
    const context = pretextContext()
    let currentFont = ''
    Object.defineProperty(context, 'font', {
      get: () => currentFont,
      set: (value: string) => {
        currentFont = value
      },
    })
    context.measureText = (text: string) =>
      ({
        width: Array.from(text).length * (currentFont.includes('16px') ? 8 : 16),
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 8,
        fontBoundingBoxDescent: 2,
      }) as TextMetrics
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)

    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })

    // The pair cache must not collide across sizes of the same face: the
    // font-style key is deliberately size-less, but advances are not. The B
    // before the space reaches the next word's origin, as every advance does.
    const { glyphs } = snapshot
    const advances = glyphs.map(({ advance }) => advance)
    expect(advances[0]).toBe(16)
    expect(advances[1]).toBe(glyphs[2]!.originX - glyphs[1]!.originX)
    expect(advances.slice(2)).toEqual([8, 8])
  })

  it('breaks pretext lines around skipped block-level children', async () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<div data-sdf-block id="fused" style="font: 10px PretextTest; line-height: 12px; color: #fff">' +
      'one<div data-sdf-ignore>ad</div>two</div>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 120 })
    setBox(document.querySelector('#fused')!, { left: 0, top: 0, width: 100, height: 40 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())

    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })

    // The ignored div is block-level and still occupies a line in the DOM, so
    // 'one' and 'two' must not fuse into one continuous run.
    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.at(-1))).toEqual([
      'o',
      'n',
      'e',
      't',
      'w',
      'o',
    ])
    const one = snapshot.glyphs[0]!
    const two = snapshot.glyphs[3]!
    expect(two.breakBefore).toBe('hard')
    expect(two.lineBottom).toBeLessThan(one.lineBottom)
  })

  it('measures pretext text pairwise instead of per growing prefix', async () => {
    const root = document.createElement('section')
    root.innerHTML =
      '<p data-sdf-block style="font: 10px PretextTest; line-height: 12px; color: #fff">' +
      'mississippi mississippi mississippi</p>'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 400, height: 60 })
    setBox(root.querySelector('p')!, { left: 0, top: 0, width: 400, height: 40 })
    const context = pretextContext()
    const measure = vi.spyOn(context, 'measureText')
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)

    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })

    expect(snapshot.glyphs).toHaveLength(33)
    // The old loop measured every growing prefix — for this block, strings up
    // to the full 35 characters. Pairwise measurement (plus Pretext's own
    // word-segment measurements) never exceeds one word.
    const longest = Math.max(...measure.mock.calls.map(([text]) => Array.from(text).length))
    expect(longest).toBeLessThanOrEqual('mississippi'.length)
  })

  it('identifies soft breaks on CJK ideograms while respecting Kinsoku Shori punctuation', () => {
    const root = document.createElement('div')
    root.setAttribute('data-sdf-block', '')
    root.style.cssText = 'color: #fff; font-size: 16px'
    root.textContent = '東京、日本'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    installRangeLayout(
      new Map([[root.firstChild as Text, { left: 0, top: 0, width: 80, height: 16 }]]),
    )

    const snapshot = collectDomSnapshot(root)
    const breaks = snapshot.glyphs.map((g) => g.breakBefore)
    expect(breaks).toEqual(['soft', 'soft', 'none', 'soft', 'soft'])
    expect(collectDomSnapshot(root, { cjkLineBreaking: true }).glyphs).toEqual(snapshot.glyphs)
    expect(
      collectDomSnapshot(root, { cjkLineBreaking: false }).glyphs.map((g) => g.breakBefore),
    ).toEqual(['soft', 'none', 'none', 'none', 'none'])
  })

  function captureSentence(lang: string, text: string) {
    const root = document.body.appendChild(document.createElement('p'))
    root.setAttribute('data-text-block', '')
    root.lang = lang
    root.textContent = text
    const box = { left: 0, top: 0, width: text.length * 16, height: 20 }
    setBox(root, box)
    installRangeLayout(new Map([[root.firstChild as Text, box]]))
    const { glyphs, requests } = collectDomSnapshot(root)
    const byKey = new Map(requests.map((r) => [r.key, r.character]))
    return { glyphs, requests, characters: glyphs.map((g) => byKey.get(g.glyphKey)) }
  }

  it.each([
    ['zh-Hans', '清晨，花园里的花开了。'],
    ['zh-Hant', '清晨，花園裡的花開了。'],
    ['ja', '朝の庭に花が咲きました。'],
  ])('preserves %s text and allows space-free breaks except before punctuation', (lang, text) => {
    const { glyphs, characters } = captureSentence(lang, text)
    expect(characters).toEqual(Array.from(text))
    expect(glyphs.map((g) => g.breakBefore)).toEqual(
      Array.from(text, (c) => ('，。'.includes(c) ? 'none' : 'soft')),
    )
    for (const g of glyphs.slice(1)) {
      if (g.breakBefore === 'soft') expect(g.gapBefore).toBe(0)
    }
  })

  it.each([
    ['th', 'คำทำ', ['คำ', 'ทำ']],
    ['ja', 'ｶﾞﾊﾟ', ['ｶﾞ', 'ﾊﾟ']],
  ])('captures %s spacing marks in one request per grapheme', (lang, text, units) => {
    const { characters, requests } = captureSentence(lang, text)
    expect(characters).toEqual(units)
    expect(requests.map((r) => r.shaping?.language)).toEqual([lang, lang])
  })

  it('shapes Thai vowels and tone marks with their bases by default', () => {
    const text = 'เช้านี้ดอกไม้บานในสวน'
    const { characters, requests } = captureSentence('th', text)
    expect(characters.join('')).toBe(text)
    expect(requests.filter((r) => r.shaping?.language === 'th').map((r) => r.character)).toEqual([
      'ช้',
      'นี้',
      'ม้',
    ])
  })

  it('applies options.reshape to text nodes and captures RTL direction', () => {
    const root = document.createElement('div')
    root.setAttribute('data-sdf-block', '')
    root.style.cssText = 'color: #fff; font-size: 16px; direction: rtl'
    root.textContent = 'abc'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    installRangeLayout(
      new Map([[root.firstChild as Text, { left: 0, top: 0, width: 30, height: 16 }]]),
    )

    const snapshot = collectDomSnapshot(root, {
      reshape: (text) => text.toUpperCase(),
      rtlReflow: true,
    })

    expect(snapshot.blocks[0]?.direction).toBe('rtl')
    expect(snapshot.requests.map((r) => r.character)).toEqual(['A', 'B', 'C'])
    const plain = collectDomSnapshot(root)
    expect(plain.blocks[0]?.direction).toBe('rtl')
    expect(plain.requests.map((r) => r.character)).toEqual(['a', 'b', 'c'])
    const fromLeft = collectDomSnapshot(root, { rtlReflow: false })
    expect(fromLeft.blocks[0]?.direction).toBeUndefined()
    expect(fromLeft.glyphs[0]?.decorationWidth).toBeUndefined()
  })

  it('keeps opt-in CJK breaks across inline markup and preserves explicit breaks', () => {
    const root = document.createElement('div')
    root.setAttribute('data-sdf-block', '')
    root.style.cssText = 'font: 16px sans-serif; color: #fff'
    root.innerHTML = '東<span>京</span>日本<br>語'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    installRangeLayout(
      new Map([
        [root.childNodes[0] as Text, { left: 0, top: 0, width: 16, height: 16 }],
        [
          root.querySelector('span')!.firstChild as Text,
          { left: 16, top: 0, width: 16, height: 16 },
        ],
        [root.childNodes[2] as Text, { left: 32, top: 0, width: 32, height: 16 }],
        [root.lastChild as Text, { left: 0, top: 20, width: 16, height: 16 }],
      ]),
    )
    const snapshot = collectDomSnapshot(root, { cjkLineBreaking: true })
    expect(snapshot.glyphs.map((g) => g.breakBefore)).toEqual([
      'soft',
      'soft',
      'soft',
      'soft',
      'hard',
    ])
    expect(snapshot.glyphs.slice(1, 4).map((g) => g.gapBefore)).toEqual([0, 0, 0])
  })

  describe('where reflow() may or must end a line', () => {
    /** Captures one block; every text node lists its lines as [text from, left, top, height]. */
    const capture = (
      html: string,
      css: string,
      layout: readonly (readonly (readonly [
        text: string,
        left: number,
        top: number,
        height?: number,
      ])[])[],
    ): DomLayoutSnapshot => {
      const root = document.createElement('div')
      root.setAttribute('data-sdf-block', '')
      root.style.cssText = `font: 16px/20px sans-serif; color: #fff; ${css}`
      root.innerHTML = html
      document.body.append(root)
      setBox(root, { left: 0, top: 0, width: 200, height: 200 })
      const boxes = new Map<Text, (Box | null)[]>()
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
      for (const lines of layout) {
        const node = walker.nextNode() as Text
        const row: (Box | null)[] = Array.from(node.data, () => null)
        let from = 0
        for (const [text, left, top, height = 16] of lines) {
          from = node.data.indexOf(text, from)
          for (let i = 0; i < text.length; i++) {
            const shown = !/[\s\u200b]/.test(text[i]!)
            row[from + i] = { left: left + i * 10, top, width: shown ? 10 : 0, height }
          }
          from += text.length
        }
        boxes.set(node, row)
      }
      installPerCharacterLayout(boxes)
      return collectDomSnapshot(root, { includeRootBackground: false })
    }
    /** `/` before a glyph that may start a line, `!` before one that must; `0` where no space is. */
    const marks = (snapshot: DomLayoutSnapshot): string =>
      snapshot.glyphs
        .map((g) => {
          const mark = { none: '', soft: '/', hard: '!' }[g.breakBefore]
          return `${mark}${g.gapBefore === 0 ? '0' : ''}${g.glyphKey.at(-1)!}`
        })
        .join('')

    it('records a wrap without a space, as after a hyphen', () => {
      expect(
        marks(
          capture('to-day', '', [
            [
              ['to-', 0, 0],
              ['day', 0, 20],
            ],
          ]),
        ),
      ).toBe('/to-/0day')
    })

    it.each(['-', '‐'])('keeps a nowrap phone number whole at its %s', (dash) => {
      const number = `555${dash}0199`
      const layout = [[[number, 0, 0]]] as const
      const kept = capture(number, 'white-space: nowrap', layout)
      expect(reflowSnapshot(kept, 40).lineCount).toBe(1)
    })

    it('does not take a smaller font on the same line for a wrap', () => {
      const snapshot = capture('ab<small>cd</small>', '', [[['ab', 0, 0]], [['cd', 20, 3, 12]]])
      expect(marks(snapshot)).toBe('/abcd')
      expect(snapshot.blocks[0]!.linePitch).toBe(20)
    })

    it.each([
      ['sup', '', [0, 20, 30]],
      ['i', '', [0, 20, 30]],
      ['sup', 'direction: rtl', [30, 20, 0]],
    ] as const)('takes no line pitch from a highly raised <%s>, %s', (tag, style, at) => {
      const [ab, mark, cd] = at
      const snapshot = capture(`ab<${tag}>2</${tag}>cd ef`, style, [
        [['ab', ab, 14]],
        [['2', mark, 0]],
        [
          ['cd', cd, 14],
          ['ef', 0, 34],
        ],
      ])
      expect(snapshot.blocks[0]!.linePitch).toBe(20)
    })

    it('takes no line pitch from larger text beside a raised mark', () => {
      const { blocks } = capture('<sup style="font-size: 8px">1</sup>ab cd', '', [
        [['1', 0, 0]],
        [
          ['ab', 10, 14],
          ['cd', 0, 34],
        ],
      ])
      expect(blocks[0]!.linePitch).toBe(20)
    })

    it.each([
      ['left-to-right text in a right-to-left block', 'direction: rtl', 16],
      ['larger text on the next line', '', 8],
    ])('takes the line pitch of %s', (_name, style, size) => {
      const { blocks } = capture(`<b style="font-size: ${size}px">ab</b> cd`, style, [
        [['ab', 180, 0]],
        [['cd', 170, 30]],
      ])
      expect(blocks[0]!.linePitch).toBe(30)
    })

    it.each(['pre-wrap', 'pre-line', 'break-spaces'])('keeps the newlines of %s', (space) => {
      const snapshot = capture('ab\ncd\n\nef', `white-space: ${space}`, [
        [
          ['ab', 0, 0],
          ['cd', 0, 20],
          ['ef', 0, 60],
        ],
      ])
      expect(marks(snapshot)).toBe('/ab!cd!ef')
      expect(snapshot.blocks[0]!.linePitch).toBe(20)
    })

    it('takes other newlines for spaces', () => {
      expect(
        marks(
          capture('ab\ncd', '', [
            [
              ['ab', 0, 0],
              ['cd', 0, 20],
            ],
          ]),
        ),
      ).toBe('/ab/cd')
    })

    it('starts a line at the edges of a block inside the text', () => {
      const snapshot = capture('ab<h3 style="display: block">cd</h3>ef gh', '', [
        [['ab', 0, 0]],
        [['cd', 0, 36]],
        [
          ['ef', 0, 72],
          ['gh', 0, 92],
        ],
      ])
      expect(marks(snapshot)).toBe('/ab!cd!ef/gh')
      // Margins around the heading are no pitch.
      expect(snapshot.blocks[0]!.linePitch).toBe(20)
    })

    it.each([
      ['<wbr>', 'ab<wbr>cd', [[['ab', 0, 0]], [['cd', 20, 0]]]],
      [
        'a zero-width space',
        'ab\u200bcd',
        [
          [
            ['ab', 0, 0],
            ['cd', 20, 0],
          ],
        ],
      ],
    ] as const)('may end a line at %s', (_, html, layout) => {
      expect(marks(capture(html, '', layout))).toBe('/ab/0cd')
    })

    it.each([
      ['normal', '/정/0원/0에/꽃/0이'],
      ['keep-all', '/정원에/꽃이'],
    ])('parts Korean words as word-break: %s asks', (value, expected) => {
      const snapshot = capture('정원에 꽃이', `word-break: ${value}`, [
        [
          ['정원에', 0, 0],
          ['꽃이', 40, 0],
        ],
      ])
      expect(marks(snapshot)).toBe(expected)
    })

    const two = [[['ab', 0, 0]], [['cd', 0, 20]]] as const
    const three = [[['ab', 0, 0]], [['cd', 0, 20]], [['ef', 0, 40]]] as const
    const mark = (css: string) => `<i style="display: block; ${css}"></i>`
    it.each([
      ['a positioned mark', `ab ${mark('position: absolute')}cd`, two, '/ab/cd'],
      ['a floating mark', `ab ${mark('float: right')}cd`, two, '/ab/cd'],
      ['a mark before two texts', `${mark('position: fixed')}ab <!-- -->cd`, two, '/ab/cd'],
      ['a space before <wbr>', 'ab <wbr>cd', two, '/ab/cd'],
      ['a space before a zero-width space', 'ab \u200bcd', [[...two[0], ['cd', 25, 0]]], '/ab/cd'],
    ] as const)('leaves a line whole around %s', (_, html, layout, expected) => {
      expect(marks(capture(html, '', layout))).toBe(expected)
    })

    it.each([
      ['<br>', 'ab<br>cd<!-- --> ef', three, '/ab!cd/ef'],
      ['a block', '<h3 style="display: block">ab</h3>cd<!-- --> ef', three, '/ab!cd/ef'],
      [
        '<br> with Chinese',
        'ab<br>東<!-- -->京',
        [two[0], [['東', 0, 20]], [['京', 10, 20]]],
        '/ab!東/0京',
      ],
      ['a block, inside a link', '<h3 style="display: block">ab</h3><a>cd</a>', two, '/ab!cd'],
      [
        'a block with a text of its own',
        'ab<h3 data-sdf-block style="display: block">ef</h3><a>cd</a>',
        [two[0], [['ef', 0, 40]], two[1]],
        '/ab!cd',
      ],
      [
        'a block in an inline element',
        '<b>ab<h3 style="display: block">cd</h3></b>ef',
        three,
        '/ab!cd!ef',
      ],
      ['<hr>', 'ab<hr style="display: block; overflow: hidden">cd', two, '/ab!cd'],
    ] as const)('starts one line after %s', (_, html, layout, expected) => {
      expect(marks(capture(html, '', layout))).toBe(expected)
    })

    const block = (text: string) => `<div style="display: block">${text}</div>`
    const inline = (html: string) => `<b style="display: inline-block">${html}</b>`
    it.each([
      ['before a space', `${inline(block('ab'))} cd`, two, '/ab/cd'],
      ['before a letter', `${inline(block('ab'))}cd`, two, '/ab/0cd'],
      ['behind a text', `ab ${inline(block('cd'))}`, two, '/ab/cd'],
      ['between two', `ab ${inline(block('cd'))} ef`, three, '/ab/cd/ef'],
    ] as const)('may join an inline block of one line %s', (_, html, layout, expected) => {
      expect(marks(capture(html, '', layout))).toBe(expected)
    })

    it('ends the line at an inline block of two lines', () => {
      const html = `ef ${inline(block('ab') + block('cd'))}`
      const layout = [[['ef', 0, 20]], [['ab', 30, 0]], [['cd', 30, 20]]] as const
      expect(marks(capture(html, '', layout))).toBe('/ef!ab!cd')
    })

    it('captures the background of a line one pixel high in a block', () => {
      const line = 'display: block; overflow: hidden; background: #c00'
      capture(`ab<hr data-sdf-rect style="${line}">cd`, '', two)
      const root = document.body.lastElementChild as HTMLElement
      setBox(root.querySelector('hr')!, { left: 0, top: 18, width: 200, height: 1 })
      expect(collectDomSnapshot(root, { includeRootBackground: false }).rects).toHaveLength(1)
    })

    it('reads the text again once word-break changes', () => {
      const layout = [
        [
          ['정원에', 0, 0],
          ['꽃이', 40, 0],
        ],
      ] as const
      expect(marks(capture('정원에 꽃이', '', layout))).toBe('/정/0원/0에/꽃/0이')
      const root = document.body.lastElementChild as HTMLElement
      root.style.wordBreak = 'keep-all'
      const again = collectDomSnapshot(root, { includeRootBackground: false })
      expect(marks(again)).toBe('/정원에/꽃이')
    })

    it.each([
      ['a wrap after a hyphen', 'to-day', '', '/to-/0day'],
      ['a wrap at a space', 'to day', '', '/to/day'],
      ['newlines that count', 'to\nday\n\nis', 'white-space: pre-wrap', '/to!day!is'],
      ['newlines that do not', 'to\nday', '', '/to/day'],
      ['a wrap inside inline tags', 'to-<b>day</b> <i>is</i>', '', '/to-/0day/is'],
      ['Korean', '정원에 꽃이', '', '/정/0원/0에/꽃/0이'],
      ['Korean kept whole', '정원에 꽃이', 'word-break: keep-all', '/정원에/꽃이'],
    ])('records %s with the Pretext engine', async (_, html, css, expected) => {
      const root = document.createElement('div')
      root.setAttribute('data-sdf-block', '')
      root.style.cssText = `font: 16px/20px sans-serif; color: #fff; ${css}`
      root.innerHTML = html
      document.body.append(root)
      setBox(root, { left: 0, top: 0, width: 35, height: 80 })
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
      expect(marks(await collectDomSnapshot(root, { layoutEngine: 'pretext' }))).toBe(expected)
    })
  })

  it('rejects reshape callbacks that change Range offsets or whitespace', () => {
    const root = document.createElement('div')
    root.setAttribute('data-sdf-block', '')
    root.style.cssText = 'font: 16px sans-serif; color: #fff'
    root.textContent = 'لا ب'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    for (const reshape of [
      (text: string) => text.replace('لا', '\ufefb'),
      (text: string) => text + 'ب',
      (text: string) => text.replace(' ', 'ب'),
    ]) {
      expect(() => collectDomSnapshot(root, { reshape })).toThrow(
        'preserve code point boundaries and whitespace',
      )
    }
  })

  it('does not claim RTL reflow support for the Pretext engine', async () => {
    const root = document.createElement('div')
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    await expect(
      collectDomSnapshot(root, { layoutEngine: 'pretext', rtlReflow: true }),
    ).rejects.toThrow('rtlReflow requires the Range')
  })

  it('adds CJK soft breaks to Pretext unless disabled', async () => {
    const root = document.createElement('div')
    root.dataset['sdfBlock'] = ''
    root.style.cssText = 'font: 16px PretextTest; line-height: 20px; color: #fff'
    root.innerHTML = '東<span>京</span>日本'
    document.body.append(root)
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const disabled = await collectDomSnapshot(root, {
      layoutEngine: 'pretext',
      cjkLineBreaking: false,
    })
    const enabled = await collectDomSnapshot(root, { layoutEngine: 'pretext' })
    expect(disabled.glyphs.map((glyph) => glyph.gapBefore)).toEqual([
      undefined,
      undefined,
      undefined,
      undefined,
    ])
    expect(enabled.glyphs.map((glyph) => glyph.breakBefore)).toEqual([
      'soft',
      'soft',
      'soft',
      'soft',
    ])
    expect(enabled.glyphs.slice(1).map((glyph) => glyph.gapBefore)).toEqual([0, 0, 0])
  })
})

describe('alignment and word metrics capture', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'OffscreenCanvas')
  })

  /** One 'AB CD' line, captured with `style` on its block. */
  function alignedBlock(
    style: string,
    { left = 0, ...options }: { readonly left?: number; readonly rtlReflow?: boolean } = {},
  ) {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style="font: 10px/12px Arial; ${style}">AB CD</p>`
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(block, { left: 0, top: 0, width: 100, height: 12 })
    installRangeLayout(
      new Map([[block.firstChild as Text, { left, top: 0, width: 50, height: 12 }]]),
    )
    return collectDomSnapshot(root, { includeRootBackground: false, ...options })
  }

  /** Canvas stand-in on OffscreenCanvas, which a browser has and jsdom lacks. */
  function installOffscreenCanvas(width: (text: string) => number): void {
    const context = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: width(text) }),
    }
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: class {
        getContext() {
          return context
        }
      },
    })
  }

  /** Ten units a character, six a space, as the fixtures' Range boxes lay them out. */
  const tenAndSix = (text: string) =>
    Array.from(text).reduce((sum, character) => sum + (character === ' ' ? 6 : 10), 0)

  it.each([
    ['center', 'center'],
    ['right', 'right'],
    ['justify', 'justify'],
    ['end', 'right'],
    ['left', undefined],
    ['start', undefined],
  ])('records text-align: %s as %s', (value, expected) => {
    const { blocks } = alignedBlock(`text-align: ${value}`)
    expect(blocks[0]!.textAlign).toBe(expected)
    expect(blocks[0]!.textAlignLast).toBeUndefined()
  })

  it.each([
    ['start', 'right', undefined],
    ['end', undefined, 'left'],
    ['left', undefined, 'left'],
    ['right', 'right', undefined],
    ['center', 'center', 'center'],
  ])(
    'resolves text-align: %s in an RTL block by its direction, then by the reflow edge',
    (value, plain, rtlReflow) => {
      // With rtlReflow off lines reflow from the left, so the start of an RTL block is right.
      const captured = alignedBlock(`direction: rtl; text-align: ${value}`, { rtlReflow: false })
      expect(captured.blocks[0]).not.toHaveProperty('direction')
      expect(captured.blocks[0]!.textAlign).toBe(plain)
      document.body.replaceChildren()
      vi.restoreAllMocks()
      const reflowable = alignedBlock(`direction: rtl; text-align: ${value}`)
      expect(reflowable.blocks[0]!.direction).toBe('rtl')
      expect(reflowable.blocks[0]!.textAlign).toBe(rtlReflow)
    },
  )

  it('resolves the -webkit- sides and start and end by direction', () => {
    expect(physicalAlign('-webkit-center', false)).toBe('center')
    expect(physicalAlign('-webkit-right', false)).toBe('right')
    expect(physicalAlign('-webkit-left', true)).toBe('left')
    expect(physicalAlign('start', true)).toBe('right')
    expect(physicalAlign('end', true)).toBe('left')
    expect(physicalAlign('end', false)).toBe('right')
    for (const value of ['', 'start', 'auto', 'match-parent']) {
      expect(physicalAlign(value, false)).toBe('left')
    }
    expect(physicalAlign('justify', true)).toBe('justify')
  })

  it.each([
    ['text-align: justify; text-align-last: justify', 'justify', 'justify'],
    ['text-align: left; text-align-last: center', 'left', 'center'],
    ['text-align: center; text-align-last: left', 'center', 'left'],
    ['text-align: justify; text-align-last: end', 'justify', 'right'],
    ['text-align: justify; direction: rtl', 'justify', undefined],
    ['text-align: center; text-align-last: center', 'center', undefined],
    ['text-align: justify; text-align-last: start', 'justify', undefined],
    ['text-align: justify', 'justify', undefined],
  ])('records %s as %s, then %s for the last line', (style, align, last) => {
    const { blocks } = alignedBlock(style)
    expect(blocks[0]!.textAlign).toBe(align)
    expect(blocks[0]!.textAlignLast).toBe(last)
  })

  it('ends a justified RTL block on the right when its lines reflow from the left', () => {
    const { blocks } = alignedBlock('text-align: justify; direction: rtl', { rtlReflow: false })
    expect(blocks[0]!.textAlign).toBe('justify')
    expect(blocks[0]!.textAlignLast).toBe('right')
  })

  it('keeps an aligned line apart from an aligned last line in the layout signature', () => {
    // One line looks the same either way, but a narrower reflow does not.
    const centred = alignedBlock('text-align: center', { left: 25 })
    document.body.replaceChildren()
    vi.restoreAllMocks()
    const centredLast = alignedBlock('text-align: left; text-align-last: center', { left: 25 })
    expect(centredLast.glyphs).toEqual(centred.glyphs)
    expect(layoutSignatureOf(centredLast)).not.toBe(layoutSignatureOf(centred))
    expect(reflowSnapshot(centred, 30).glyphs[0]!.originX).toBe(5)
    expect(reflowSnapshot(centredLast, 30).glyphs[0]!.originX).toBe(0)
  })

  it('wraps and aligns Range lines in the content box, inside borders and padding', () => {
    const root = document.body.appendChild(document.createElement('section'))
    // jsdom reports a medium width for the borders this block has no style for.
    root.innerHTML =
      '<p data-sdf-block style="font: 10px/12px Arial; padding: 0 8px 0 24px; border-left: 6px solid">AB</p>'
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    setBox(block, { left: 10, top: 0, width: 100, height: 12 })
    installRangeLayout(
      new Map([[block.firstChild as Text, { left: 40, top: 0, width: 20, height: 12 }]]),
    )
    const scaled = collectDomSnapshot(root, { includeRootBackground: false, pixelsPerUnit: 2 })
    expect(scaled.blocks[0]).toMatchObject({ left: 20, width: 31, clip: [5, 14, 55, 20] })
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.blocks[0]).toMatchObject({ left: 40, width: 62, clip: [10, 28, 110, 40] })
    // At the captured width the glyphs stay put, and the clip spans the border box.
    const same = reflowSnapshot(snapshot, 200)
    expect(same.glyphs.map(({ originX }) => originX)).toEqual([40, 50])
    const clip = same.glyphs[0]!.clip
    expect([clip[0], clip[2]]).toEqual([10, 110])
  })

  it("keeps a word's own width when its advance reaches across the space after it", () => {
    const { glyphs } = alignedBlock('')
    expect(glyphs.map(({ advance }) => advance)).toEqual([10, 20, 10, 10])
    expect(glyphs.map(({ decorationWidth }) => decorationWidth)).toEqual([
      undefined,
      10,
      undefined,
      undefined,
    ])
  })

  it('records natural word spaces where a captured line starts and in justified blocks', () => {
    installOffscreenCanvas(tenAndSix)
    const capture = (style: string, text = 'AB CD EF') => {
      document.body.replaceChildren()
      vi.restoreAllMocks()
      const root = document.body.appendChild(document.createElement('section'))
      root.innerHTML = `<p data-sdf-block style="font: 10px/12px Arial; ${style}">${text}</p>`
      const block = root.firstElementChild!
      setBox(root, { left: 0, top: 0, width: 100, height: 40 })
      setBox(block, { left: 0, top: 0, width: 100, height: 24 })
      // Two lines: the words up to the last on the first, the last one alone on the second.
      const node = block.firstChild as Text
      const last = node.data.lastIndexOf(' ')
      const boxes = Array.from(node.data, (character, index) => {
        if (index > last) return { left: (index - last - 1) * 10, top: 12, width: 10, height: 12 }
        const left = tenAndSix(node.data.slice(0, index))
        return character === ' ' ? null : { left, top: 0, width: 10, height: 12 }
      })
      installPerCharacterLayout(new Map([[node, boxes]]))
      return collectDomSnapshot(root, { includeRootBackground: false }).glyphs.map(
        ({ gapBefore }) => gapBefore,
      )
    }
    // The first word of the second line; the words of a justified block too.
    expect(capture('')).toEqual([undefined, undefined, undefined, undefined, 6, undefined])
    expect(capture('text-align: justify')).toEqual([
      undefined,
      undefined,
      6,
      undefined,
      6,
      undefined,
    ])
    expect(capture('text-align: left; text-align-last: justify')[2]).toBe(6)
    // A space takes its letter and word spacing; a run collapses to one unless it is kept.
    expect(capture('letter-spacing: 1px; word-spacing: 2px')[4]).toBe(9)
    expect(capture('text-align: justify', 'AB   CD EF')[2]).toBe(6)
    expect(capture('text-align: justify; white-space: pre-wrap', 'AB   CD EF')[2]).toBe(18)
    // Without a Canvas to measure them (jsdom), there are none to record.
    Reflect.deleteProperty(window, 'OffscreenCanvas')
    expect(capture('text-align: justify')).toEqual(Array(6).fill(undefined))
  })

  it('breaks no line at a no-break space, and still at an ideographic one', () => {
    // U+00A0, U+2007, U+202F, U+FEFF and the word joiner U+2060 join their words; U+0020 and
    // U+3000 are where a line may break.
    const text = 'A\u00a0B\u2007C\u202fD\ufeffE\u2060F G\u3000H'
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<p data-sdf-block style="font: 10px/12px Arial"></p>'
    const block = root.firstElementChild!
    block.textContent = text
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    setBox(block, { left: 0, top: 0, width: 200, height: 12 })
    // A 10-unit box a character, and none for the word joiner, which has no width.
    const boxes = Array.from(text, (character, index) =>
      character === '\u2060' ? null : { left: index * 10, top: 0, width: 10, height: 12 },
    )
    installPerCharacterLayout(new Map([[block.firstChild as Text, boxes]]))
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.glyphs.map(({ glyphKey }) => glyphKey.slice(-1)).join('')).toBe('ABCDEFGH')
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'none',
      'none',
      'none',
      'none',
      'soft',
      'soft',
    ])
    // Re-wrapped narrower, the joined words keep one line: 'G' and 'H' each take one of their own.
    const narrow = reflowSnapshot(snapshot, 25)
    expect(narrow.lineCount).toBe(3)
    expect(new Set(narrow.glyphs.slice(0, 6).map(({ lineBottom }) => lineBottom)).size).toBe(1)
  })

  it('justifies a no-break space where CSS does, with no break: U+00A0, not U+202F', () => {
    installOffscreenCanvas(tenAndSix)
    const text = 'AB\u00a0CD EF\u202fGH IJ'
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<p data-sdf-block style="font: 10px/12px Arial; text-align: justify"></p>'
    const block = root.firstElementChild!
    block.textContent = text
    setBox(root, { left: 0, top: 0, width: 200, height: 40 })
    setBox(block, { left: 0, top: 0, width: 200, height: 12 })
    // One last line at natural spacing: six units a space and U+00A0, two for U+202F.
    const lefts = [0, 10, -1, 26, 36, -1, 52, 62, -1, 74, 84, -1, 100, 110]
    installPerCharacterLayout(
      new Map([
        [
          block.firstChild as Text,
          lefts.map((left) => (left < 0 ? null : { left, top: 0, width: 10, height: 12 })),
        ],
      ]),
    )
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'none',
      'none',
      'soft',
      'none',
      'none',
      'none',
      'soft',
      'none',
    ])
    // U+00A0 records its natural width before 'C', and 'B' its own width; U+202F stays in its word.
    expect(snapshot.glyphs.map(({ gapBefore }) => gapBefore)).toEqual([
      undefined,
      undefined,
      6,
      undefined,
      6,
      undefined,
      undefined,
      undefined,
      6,
      undefined,
    ])
    expect(snapshot.glyphs[1]).toMatchObject({ advance: 16, decorationWidth: 10 })
    expect(snapshot.glyphs[5]).toMatchObject({ advance: 12 })
    expect(snapshot.glyphs[5]!.decorationWidth).toBeUndefined()
    expect(reflowSnapshot(snapshot, 200).glyphs.map(({ originX }) => originX)).toEqual(
      lefts.filter((left) => left >= 0),
    )
    // At 55 'AB CD' spreads 9 into its no-break space; 'EF GH' has no space to spread.
    expect(reflowSnapshot(snapshot, 55).glyphs.map(({ originX }) => originX)).toEqual([
      0, 10, 35, 45, 0, 10, 22, 32, 0, 10,
    ])
  })

  it('keeps the advance a glyph lays out by, where Canvas measures it within its box', () => {
    // The Range box spans whole 64ths of a pixel, past the advance the layout spaces by.
    installOffscreenCanvas((text) => Array.from(text).length * 9.98)
    const { glyphs } = alignedBlock('')
    expect(glyphs.map(({ advance }) => +advance.toFixed(4))).toEqual([10, 20, 10, 9.98])
    expect(glyphs[1]!.decorationWidth).toBeCloseTo(9.98)
    // A width that Canvas shapes otherwise (a feature it cannot set) keeps the box.
    installOffscreenCanvas((text) => Array.from(text).length * 9.5)
    document.body.replaceChildren()
    vi.restoreAllMocks()
    expect(alignedBlock('').glyphs[3]!.advance).toBe(10)
  })

  it('records a forced break after <br> even with whitespace around it', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<p data-sdf-block style="font: 10px/12px Arial">AB <br>\nCD EF</p>'
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(block, { left: 0, top: 0, width: 100, height: 36 })
    const box = (left: number, top: number) => ({ left, top, width: 10, height: 12 })
    installPerCharacterLayout(
      new Map([
        [block.firstChild as Text, [box(0, 0), box(10, 0), null]],
        // 'EF' wraps softly to a third line.
        [block.lastChild as Text, [null, box(0, 12), box(10, 12), null, box(0, 24), box(10, 24)]],
      ]),
    )
    const { glyphs } = collectDomSnapshot(root, { includeRootBackground: false })
    expect(glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'hard',
      'none',
      'soft',
      'none',
    ])
  })

  it('takes no forced break from a <br> the layout hides where the line wraps anyway', () => {
    // A responsive `<br>` under display: none, at the space where the line wraps softly.
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block style="font: 10px/12px Arial">AB <br style="display: none">CD EF</p>'
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(block, { left: 0, top: 0, width: 100, height: 24 })
    const box = (left: number, top: number) => ({ left, top, width: 10, height: 12 })
    installPerCharacterLayout(
      new Map([
        [block.firstChild as Text, [box(0, 0), box(10, 0), null]],
        [block.lastChild as Text, [box(0, 12), box(10, 12), null, box(26, 12), box(36, 12)]],
      ]),
    )
    const { glyphs } = collectDomSnapshot(root, { includeRootBackground: false })
    expect(glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'soft',
      'none',
      'soft',
      'none',
    ])
  })

  /** Lets the SVG capture read an inline SVG in jsdom: its box, transforms and paint. */
  function mockInlineSvgs(boxes: ReadonlyMap<Element, Box>): void {
    for (const [svg, box] of boxes) {
      setBox(svg, box)
      for (const element of [svg, ...svg.querySelectorAll('*')]) {
        Object.defineProperty(element, 'getScreenCTM', {
          configurable: true,
          value: () => ({ a: 1, b: 0, c: 0, d: 1, e: box.left, f: box.top }),
        })
        Object.defineProperty(element, 'getBBox', {
          configurable: true,
          value: () => ({ x: 0, y: 0, width: box.width, height: box.height }),
        })
      }
    }
    const computed = window.getComputedStyle.bind(window)
    vi.spyOn(window, 'getComputedStyle').mockImplementation((element) => {
      if (element.namespaceURI !== 'http://www.w3.org/2000/svg') return computed(element)
      const style = document.createElement('span').style
      style.cssText =
        'display:inline;visibility:visible;overflow:hidden;fill:rgb(0,0,0);stroke:none;fill-opacity:1;stroke-opacity:1;stroke-width:1;stroke-miterlimit:4;opacity:1;' +
        (element.getAttribute('style') ?? '')
      return style
    })
  }

  const SQUARE =
    '<svg width="10" height="10" viewBox="0 0 10 10"><rect width="10" height="10"/></svg>'

  it('keeps the measured gap after an icon that starts a line', async () => {
    installOffscreenCanvas(tenAndSix)
    const root = document.body.appendChild(document.createElement('section'))
    // The icon's margin and the space put 'DO' 12 past it; a space alone is 6.
    root.innerHTML = `<p data-sdf-block style="font: 10px/12px Arial">${SQUARE} DO</p>`
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(block, { left: 0, top: 0, width: 100, height: 12 })
    mockInlineSvgs(
      new Map([[block.firstElementChild!, { left: 0, top: 1, width: 10, height: 10 }]]),
    )
    const box = (left: number) => ({ left, top: 0, width: 10, height: 12 })
    installPerCharacterLayout(new Map([[block.lastChild as Text, [null, box(22), box(32)]]]))
    const snapshot = await collectDomSnapshot(root, { includeRootBackground: false, svg: true })
    expect(snapshot.glyphs.map(({ shapeGroup }) => shapeGroup)).toEqual([0, undefined, undefined])
    expect(snapshot.glyphs[1]!.gapBefore).toBeUndefined()
    expect(reflowSnapshot(snapshot, 100).glyphs.map(({ originX }) => originX)).toEqual([0, 22, 32])
  })

  it('captures a justified line whose skipped SVG follows a shape and a space', async () => {
    installOffscreenCanvas(tenAndSix)
    const root = document.body.appendChild(document.createElement('section'))
    // The second SVG is hidden, so the capture appends nothing for it.
    root.innerHTML =
      '<p data-sdf-block style="font: 10px/12px Arial; text-align: justify">' +
      `AB ${SQUARE} ${SQUARE.replace('<svg', '<svg style="display: none"')} CD</p>`
    const block = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(block, { left: 0, top: 0, width: 100, height: 12 })
    const [shown, hidden] = block.querySelectorAll('svg')
    mockInlineSvgs(
      new Map([
        [shown!, { left: 26, top: 1, width: 10, height: 10 }],
        [hidden!, { left: 0, top: 0, width: 0, height: 0 }],
      ]),
    )
    const box = (left: number) => ({ left, top: 0, width: 10, height: 12 })
    installPerCharacterLayout(
      new Map([
        [block.firstChild as Text, [box(0), box(10), null]],
        [block.lastChild as Text, [null, box(42), box(52)]],
      ]),
    )
    const snapshot = await collectDomSnapshot(root, { includeRootBackground: false, svg: true })
    expect(snapshot.glyphs.map(({ shapeGroup }) => shapeGroup)).toEqual([
      undefined,
      undefined,
      0,
      undefined,
      undefined,
    ])
    // The shown icon and 'CD' each take the natural space before them.
    expect(snapshot.glyphs.map(({ gapBefore }) => gapBefore)).toEqual([
      undefined,
      undefined,
      6,
      6,
      undefined,
    ])
  })

  it('reserves the same CJK keys as Pretext renders under an inherited language', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.lang = 'ja'
    root.innerHTML =
      '<p data-text-block style="font: 10px/12px PretextTest" data-text-extra-glyphs="花">A</p>'
    const block = root.firstElementChild!
    for (const el of [root, block]) setBox(el, { left: 0, top: 0, width: 200, height: 32 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const opts = { layoutEngine: 'pretext', includeRootBackground: false } as const
    const reserved = await collectDomSnapshot(root, { ...opts, extraGlyphs: '骨' })
    block.removeAttribute('data-text-extra-glyphs')
    block.textContent = '骨花'
    const live = await collectDomSnapshot(root, opts)
    expect(live.requests).toHaveLength(2)
    for (const r of live.requests) expect(reserved.requests).toContainEqual(r)
  })

  it('justifies Pretext lines over their word spaces and reflows them in place', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block style="border: 0; font: 10px/12px PretextTest; text-align: justify">AB <b>CD</b> EF GH</p>'
    setBox(root, { left: 0, top: 0, width: 200, height: 60 })
    setBox(root.firstElementChild!, { left: 0, top: 0, width: 65, height: 24 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })
    // 'AB CD' spreads 15 of slack into its space; the last line keeps its natural spaces.
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([0, 10, 45, 55, 0, 10, 30, 40])
    // The space between the inline items is a word break, recorded at its natural width.
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'soft',
      'none',
      'soft',
      'none',
      'soft',
      'none',
    ])
    expect(snapshot.glyphs.map(({ gapBefore }) => gapBefore)).toEqual([
      undefined,
      undefined,
      10,
      undefined,
      10,
      undefined,
      10,
      undefined,
    ])
    expect(snapshot.glyphs[1]).toMatchObject({ advance: 35, decorationWidth: 10 })
    expect(snapshot.blocks[0]!.textAlign).toBe('justify')
    // Reflow widths are the root's: 200 keeps the block's 65, and 255 widens it to 120.
    expect(reflowSnapshot(snapshot, 200).glyphs.map(({ originX }) => originX)).toEqual(
      snapshot.glyphs.map(({ originX }) => originX),
    )
    expect(reflowSnapshot(snapshot, 255).glyphs.map(({ originX }) => originX)).toEqual([
      0, 10, 30, 40, 60, 70, 90, 100,
    ])
  })

  it('justifies Pretext no-break spaces as CSS does, unbroken: U+00A0, not U+202F', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block style="border: 0; font: 10px/12px PretextTest; text-align: justify"></p>'
    root.firstElementChild!.textContent = 'AB\u00a0CD EF\u202fGH IJ'
    setBox(root, { left: 0, top: 0, width: 200, height: 60 })
    setBox(root.firstElementChild!, { left: 0, top: 0, width: 65, height: 36 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })
    // 'AB CD' spreads 15 into its U+00A0; 'EF GH' has no space to spread.
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([
      0, 10, 45, 55, 0, 10, 30, 40, 0, 10,
    ])
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'none',
      'none',
      'soft',
      'none',
      'none',
      'none',
      'soft',
      'none',
    ])
    expect(snapshot.glyphs.map(({ gapBefore }) => gapBefore)).toEqual([
      undefined,
      undefined,
      10,
      undefined,
      10,
      undefined,
      undefined,
      undefined,
      10,
      undefined,
    ])
    expect(reflowSnapshot(snapshot, 200).glyphs.map(({ originX }) => originX)).toEqual(
      snapshot.glyphs.map(({ originX }) => originX),
    )
  })

  it('aligns each Pretext paragraph by text-align-last on its last line', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block style="border: 0; font: 10px/12px PretextTest; text-align: right; text-align-last: center">AB CD EF<br>GH</p>'
    setBox(root, { left: 0, top: 0, width: 200, height: 60 })
    setBox(root.firstElementChild!, { left: 0, top: 0, width: 65, height: 36 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())
    const snapshot = await collectDomSnapshot(root, {
      includeRootBackground: false,
      layoutEngine: 'pretext',
    })
    // 'AB CD' ends on the right; 'EF' and 'GH' end their paragraphs, centred.
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([
      15, 25, 45, 55, 22.5, 32.5, 22.5, 32.5,
    ])
    expect(snapshot.blocks[0]).toMatchObject({ textAlign: 'right', textAlignLast: 'center' })
  })
})

describe('emoji cluster capture', () => {
  function fixture(text: string, boxes?: readonly (Box | null)[]) {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<p data-sdf-block></p>'
    root.firstElementChild!.textContent = text
    const node = root.firstElementChild!.firstChild as Text
    for (const element of [root, root.firstElementChild!])
      setBox(element, { left: 0, top: 0, width: 400, height: 40 })
    if (boxes) installPerCharacterLayout(new Map([[node, boxes]]))
    else
      installRangeLayout(
        new Map([[node, { left: 0, top: 0, width: text.length * 10, height: 20 }]]),
      )
    return root
  }

  it('emits whole ZWJ, modifier, flag, keycap, tag and presentation sequences', () => {
    const samples = [
      '👨‍👩‍👧',
      '👍🏽',
      '🇯🇵',
      '1\uFE0F\u20E3',
      '🏴\u{E0067}\u{E0062}\u{E007F}',
      '❤\uFE0F',
      '❤\uFE0E',
    ]
    const snapshot = collectDomSnapshot(fixture(samples.join(' ')))
    expect(snapshot.glyphs).toHaveLength(samples.length)
    expect(new Set(snapshot.requests.map((request) => request.character))).toEqual(new Set(samples))
    expect(new Set(snapshot.glyphs.map((glyph) => glyph.originX)).size).toBe(samples.length)
  })

  it('does not anchor a collapsed emoji sequence as a combining mark', () => {
    const root = fixture('A❤\uFE0F', [{ left: 0, top: 0, width: 10, height: 20 }, null, null])
    const snapshot = collectDomSnapshot(root)
    expect(snapshot.requests.map((request) => request.character)).toEqual(['A'])
  })

  it('keeps taller emoji and its following neighbour on their text line', () => {
    const root = fixture('A👍🏽B', [
      { left: 0, top: 3, width: 10, height: 20 },
      { left: 10, top: 0, width: 15, height: 26 },
      null,
      null,
      null,
      { left: 25, top: 3, width: 10, height: 20 },
    ])
    const snapshot = collectDomSnapshot(root)
    expect(snapshot.lineCount).toBe(1)
    expect(snapshot.glyphs.map((glyph) => glyph.breakBefore)).toEqual(['soft', 'none', 'none'])
    expect(snapshot.glyphs.map((glyph) => glyph.advance)).toEqual([10, 15, 10])
  })

  it('keeps the word behind an emoji in one piece', () => {
    const root = fixture('👍 AB', [
      { left: 0, top: 0, width: 15, height: 26 },
      null,
      { left: 15, top: 3, width: 5, height: 20 },
      { left: 20, top: 3, width: 10, height: 20 },
      { left: 30, top: 3, width: 10, height: 20 },
    ])
    const { glyphs } = collectDomSnapshot(root, { includeRootBackground: false })
    expect(glyphs.map(({ lineBottom }) => lineBottom)).toEqual([14, 17, 17])
  })

  // A 20-unit line-height under 22-unit text boxes: each line's boxes reach 2 into the next's.
  // The block is 40 wide, so the last word wraps.
  const tight = (left: number, line: number, width = 10) => ({
    left,
    top: line * 20,
    width,
    height: 22,
  })
  function tightFixture(text: string, boxes: readonly (Box | null)[]) {
    const root = fixture(text, boxes)
    setBox(root.firstElementChild!, { left: 0, top: 0, width: 40, height: 40 })
    return root
  }

  it('starts the next line after an emoji that ends one, under a tight line-height', () => {
    const root = tightFixture('A👍 B', [
      tight(0, 0),
      tight(10, 0, 20),
      null,
      tight(30, 0, 4),
      tight(0, 1),
    ])
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.lineCount).toBe(2)
    expect(snapshot.glyphs.map(({ lineBottom }) => lineBottom)).toEqual([18, 18, -2])
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual(['soft', 'none', 'soft'])
    // The emoji ends its line with its own width, and reflow keeps 'B' at the next line's start.
    expect(snapshot.glyphs[1]!.advance).toBe(20)
    expect(reflowSnapshot(snapshot, 400).glyphs.map(({ originX }) => originX)).toEqual([0, 10, 0])
  })

  it('keeps an emoji that starts a line off the line before it, under a tight line-height', () => {
    const root = tightFixture('A 👍B', [
      tight(0, 0),
      tight(10, 0, 4),
      tight(0, 1, 20),
      null,
      tight(20, 1),
    ])
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })
    expect(snapshot.lineCount).toBe(2)
    expect(snapshot.glyphs.map(({ lineBottom }) => lineBottom)).toEqual([18, -2, -2])
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual(['soft', 'soft', 'none'])
    expect(snapshot.glyphs[0]!.advance).toBe(10)
    // 30 is too narrow for 'A' and the emoji, and holds the emoji with 'B'.
    expect(reflowSnapshot(snapshot, 390).glyphs.map(({ originX }) => originX)).toEqual([0, 0, 20])
  })

  it.each([
    ['in a block of its own', '<b style="display: block">A</b><b style="display: block">👍</b>', 8],
    ['above smaller text', '<b style="display: block">👍</b><small>A</small>', 8],
    ['behind smaller text', '<small style="font-size: 8px">A</small>👍', 3],
  ])('keeps an emoji on its own line %s', (_, html, top) => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block>${html}</p>`
    for (const element of [root, root.firstElementChild!])
      setBox(element, { left: 0, top: 0, width: 100, height: 40 })
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    const boxes = [
      [{ left: 0, top: 0, width: 10, height: 22 }, null],
      [{ left: 10, top, width: 10, height: 22 }, null],
    ]
    installPerCharacterLayout(new Map(boxes.map((row) => [walker.nextNode() as Text, row])))
    const { glyphs } = collectDomSnapshot(root, { includeRootBackground: false })
    expect(glyphs.map(({ lineBottom }) => lineBottom)).toEqual([18, 18 - top])
  })

  it('reserves whole extra emoji sequences and preserves reshape and CJK breaks', () => {
    const snapshot = collectDomSnapshot(fixture('日👍🏽本'), {
      cjkLineBreaking: true,
      reshape: (text) => text,
      extraGlyphs: '❤\uFE0F x',
    })
    expect(snapshot.glyphs).toHaveLength(3)
    expect(snapshot.glyphs.map((glyph) => glyph.breakBefore)).toEqual(['soft', 'soft', 'soft'])
    expect(snapshot.requests.map((request) => request.character)).toEqual(
      expect.arrayContaining(['👍🏽', '❤\uFE0F', 'x']),
    )
    expect(snapshot.requests.some((request) => request.character === '🏽')).toBe(false)
  })

  it('does not expand non-emoji extraGlyphs into pure emoji font families', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block>' +
      '<span id="t" style="font-family: Inter, sans-serif">12</span>' +
      '<span id="e" style="font-family: \'Apple Color Emoji\', \'Noto Color Emoji\'">🎨</span>' +
      '</p>'
    const p = root.firstElementChild!
    const textSpan = root.querySelector('#t')!
    const emojiSpan = root.querySelector('#e')!
    for (const element of [root, p, textSpan, emojiSpan])
      setBox(element, { left: 0, top: 0, width: 200, height: 40 })
    installRangeLayout(
      new Map([
        [textSpan.firstChild as Text, { left: 0, top: 0, width: 20, height: 20 }],
        [emojiSpan.firstChild as Text, { left: 20, top: 0, width: 20, height: 20 }],
      ]),
    )
    const snapshot = collectDomSnapshot(root, { extraGlyphs: '0123456789.ms 🚀' })
    const emojiFontRequests = snapshot.requests.filter((r) => /emoji/i.test(r.font.family))
    expect(emojiFontRequests.map((r) => r.character)).toEqual(['🎨', '🚀'])
    const textFontRequests = snapshot.requests.filter((r) => !/emoji/i.test(r.font.family))
    expect(textFontRequests.map((r) => r.character)).toEqual(
      expect.arrayContaining(['0', '1', '2', '9', '.', 'm', 's', '🚀']),
    )
  })

  it('supports visibility:collapse, visible children of hidden blocks, font-variant-caps, border:hidden, and relative em/unitless lengths', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText = 'background: #112233; font-size: 20px; border-top-left-radius: 0.5em'
    root.innerHTML =
      '<p data-sdf-block style="visibility: hidden; font-size: 20px; line-height: 1.5; border: 10px hidden red; padding-left: 4px">' +
      'hidden' +
      '<span id="vis" style="visibility: visible; font-variant-caps: all-small-caps">OK</span>' +
      '<span id="col" style="visibility: collapse">no</span>' +
      '</p>'
    const p = root.firstElementChild!
    const vis = root.querySelector('#vis')!
    const col = root.querySelector('#col')!
    for (const element of [root, p, vis, col])
      setBox(element, { left: 0, top: 0, width: 100, height: 40 })
    installRangeLayout(
      new Map([
        [p.firstChild as Text, { left: 0, top: 0, width: 40, height: 20 }],
        [vis.firstChild as Text, { left: 4, top: 0, width: 20, height: 20 }],
        [col.firstChild as Text, { left: 24, top: 0, width: 20, height: 20 }],
      ]),
    )
    const snapshot = collectDomSnapshot(root)
    expect(snapshot.glyphs.map((g) => g.glyphKey.split('\u0000')[1])).toEqual(['O', 'K'])
    expect(snapshot.requests[0]!.font.variant).toBe('all-small-caps')
    expect(snapshot.blocks[0]).toMatchObject({ left: 4, width: 96, linePitch: 30 })
    expect(snapshot.rects[0]!.radius).toBe(10)
  })

  it('breaks CJK supplementary ideographs, compatibility ideographs, halfwidth kana, Hangul, and Kinsoku marks', async () => {
    // 𠮷 (U+20BB7 Extension B), 﨑 (U+FA11 Compatibility Ideograph), prolonged sound mark ー,
    // iteration mark 々, smart quotes “”, halfwidth katakana ｶﾀ, and Korean Hangul 한글.
    const text = '𠮷野“﨑々”ーｶﾀ 한글!'
    const root = fixture(text)
    const snapshot = collectDomSnapshot(root, { cjkLineBreaking: true })
    expect(snapshot.glyphs.map((g) => g.glyphKey.split('\u0000')[1])).toEqual([
      '𠮷',
      '野',
      '“',
      '﨑',
      '々',
      '”',
      'ー',
      'ｶ',
      'ﾀ',
      '한',
      '글',
      '!',
    ])
    // Breaks before 野, “, ｶ, ﾀ, 한, 글; forbidden before 﨑 (after opening “), 々, ”, ー, and !.
    expect(snapshot.glyphs.map((g) => g.breakBefore)).toEqual([
      'soft',
      'soft',
      'soft',
      'none',
      'none',
      'none',
      'none',
      'soft',
      'soft',
      'soft',
      'soft',
      'none',
    ])

    // Without cjkLineBreaking, Korean space-delimited words keep syllables together (keep-all).
    const keepAll = collectDomSnapshot(root, { cjkLineBreaking: false })
    expect(keepAll.glyphs.slice(-3).map((g) => g.breakBefore)).toEqual(['soft', 'none', 'none'])

    // Pretext shares the same CJK and Kinsoku rules.
    const canvas = pretextContext()
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(canvas)
    const pretextSnap = await collectDomSnapshot(root, {
      layoutEngine: 'pretext',
      cjkLineBreaking: true,
    })
    expect(pretextSnap.glyphs.map((g) => g.breakBefore)).toEqual(
      snapshot.glyphs.map((g) => g.breakBefore),
    )
  })

  it('keeps the katakana middle dot and prolonged sound mark off the start of a line', () => {
    const { glyphs } = collectDomSnapshot(fixture('漢かア・トー한'))
    expect(glyphs.map((g) => g.breakBefore)).toEqual([
      'soft',
      'soft',
      'soft',
      'none',
      'soft',
      'none',
      'soft',
    ])
  })

  it('keeps CJK font variants distinct while sharing Latin requests across languages', () => {
    const root = fixture('A骨、𠀀🙂☀️')
    const collect = () => collectDomSnapshot(root, { cjkLineBreaking: false }).requests
    root.lang = 'ja'
    const ja = collect()
    ;(root.firstElementChild as HTMLElement).lang = 'zh-Hant'
    const zh = collect()
    for (const character of ['骨', '、', '𠀀']) {
      const first = ja.find((r) => r.character === character)!
      const second = zh.find((r) => r.character === character)!
      expect(first.font.language).toBe('ja')
      expect(second.font.language).toBe('zh-Hant')
      expect(second.key).not.toBe(first.key)
      expect(first.shaping).toBeUndefined()
    }
    for (const character of ['A', '🙂', '☀️']) {
      const first = ja.find((r) => r.character === character)!
      expect(first.font.language).toBeUndefined()
      expect(zh.find((r) => r.character === character)).toEqual(first)
    }
    ;(root.firstElementChild as HTMLElement).lang = ''
    expect(collect().every((r) => r.font.language === undefined)).toBe(true)
  })

  it('draws Latin text of a generic family with the font its language picks', () => {
    const root = fixture('Ab')
    const block = root.firstElementChild as HTMLElement
    const fonts = (family: string, lang: string) => {
      block.style.fontFamily = family
      block.lang = lang
      const { glyphs, requests } = collectDomSnapshot(root)
      expect(requests.map((r) => r.key)).toEqual(glyphs.map((g) => g.glyphKey))
      return requests.map((r) => [r.key, r.font.language])
    }
    const page = document.documentElement.lang
    try {
      document.documentElement.lang = 'en'
      const plain = fonts('sans-serif', 'en')
      expect(plain.map(([, language]) => language)).toEqual([undefined, undefined])
      // Behind a font that is not installed, the generic one draws the text.
      const families = ['sans-serif', 'serif', 'monospace', 'cursive', 'Missing, serif']
      // Safari's name for the font of text without one.
      for (const family of [...families, '-webkit-standard']) {
        expect(fonts(family, 'ja').map(([, language]) => language)).toEqual(['ja', 'ja'])
      }
      const [[ja], [ko]] = [fonts('sans-serif', 'ja'), fonts('sans-serif', 'ko')] as const
      expect(new Set([ja![0], ko![0], plain[0]![0]]).size).toBe(3)
      // A named font is the same in every language, and Western languages share the default.
      expect(fonts('Arial, "Noto Serif"', 'ja')).toEqual(fonts('Arial, "Noto Serif"', 'en'))
      for (const lang of ['', 'fr', 'de-AT', 'es-419', 'pt-BR', 'IT', 'nl']) {
        expect(fonts('sans-serif', lang)).toEqual(plain)
      }
      expect(fonts('monospace', 'ru').map(([, language]) => language)).toEqual(['ru', 'ru'])
      // But Safari has another monospace font for them than for no language.
      const mono = fonts('monospace', 'fr-CA')
      expect(mono.map(([, language]) => language)).toEqual(['en', 'en'])
      expect(fonts('Missing, monospace', '')[0]![1]).toBeUndefined()
      expect(fonts('monospace', 'en')).toEqual(mono)
      // The bake canvas knows no page: the page's own language is passed on too.
      document.documentElement.lang = 'ja'
      expect(fonts('sans-serif', 'ja')[0]).toEqual(ja)
      expect(fonts('sans-serif', 'en')).toEqual(plain)
    } finally {
      document.documentElement.lang = page
    }
  })

  it('reserves CJK glyphs with the same keys that a later edit will use', () => {
    const root = fixture('A')
    root.lang = 'zh-Hant'
    const block = root.firstElementChild as HTMLElement
    block.lang = 'ja'
    block.setAttribute('data-text-extra-glyphs', '花')
    const reserved = collectDomSnapshot(root, { extraGlyphs: '1骨' }).requests
    expect(
      reserved
        .filter((r) => r.font.language)
        .map((r) => r.character)
        .sort(),
    ).toEqual(['花', '骨'])
    block.removeAttribute('data-text-extra-glyphs')
    ;(block.firstChild as Text).data = '骨花1'
    for (const r of collectDomSnapshot(root).requests) {
      expect(reserved).toContainEqual(r)
    }
  })

  it('captures and reflows vocalized Arabic RTL words with harakat combining marks', () => {
    // 'بَ جَ' in RTL: 'ب' (left 90, width 10), fatha U+064E (collapsed), space, 'ج' (left 74, width 10), fatha U+064E (collapsed)
    const root = fixture('ب\u064e ج\u064e', [
      { left: 90, top: 0, width: 10, height: 20 },
      null,
      null,
      { left: 74, top: 0, width: 10, height: 20 },
      null,
    ])
    const block = root.firstElementChild as HTMLElement
    block.style.direction = 'rtl'
    setBox(root, { left: 0, top: 0, width: 100, height: 40 })
    setBox(block, { left: 0, top: 0, width: 100, height: 20 })

    // Per code point, each fatha is a zero-width glyph of its own.
    const snapshot = collectDomSnapshot(root, { includeRootBackground: false, textShaping: 'none' })
    expect(snapshot.blocks[0]?.direction).toBe('rtl')
    expect(snapshot.glyphs.map((g) => g.decorationWidth)).toEqual([10, 0, 10, 0])
    expect(snapshot.glyphs.map((g) => g.originX)).toEqual([90, 100, 74, 84])

    // Reflowing at the captured width preserves exact positions and inter-word gap (6).
    const same = reflowSnapshot(snapshot, 100)
    expect(same.glyphs.map((g) => g.originX)).toEqual([90, 100, 74, 84])

    // Reflowing narrower wraps the second vocalized Arabic word onto line 2 flush right.
    const narrow = reflowSnapshot(snapshot, 20)
    expect(narrow.lineCount).toBe(2)
    expect(narrow.glyphs.map((g) => g.originX)).toEqual([10, 20, 10, 20])

    // By default each letter keeps its fatha in one shaped glyph, and reflows the same way.
    const shaped = collectDomSnapshot(root, { includeRootBackground: false })
    expect(shaped.requests.map(({ character }) => character)).toEqual(['ب\u064e', 'ج\u064e'])
    expect(shaped.glyphs.map((g) => g.originX)).toEqual([90, 74])
    expect(reflowSnapshot(shaped, 100).glyphs.map((g) => g.originX)).toEqual([90, 74])
    const shapedNarrow = reflowSnapshot(shaped, 20)
    expect(shapedNarrow.lineCount).toBe(2)
    expect(shapedNarrow.glyphs.map((g) => g.originX)).toEqual([10, 10])
  })

  it('retains collapsed combining marks and keys CJK/Arabic descents by language in browser shaping', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText = 'font: 16px sans-serif; color: #fff'
    root.innerHTML =
      '<p data-sdf-block lang="ar" style="direction: rtl">ب\u061c\u064e\u200cت</p>' +
      '<p data-sdf-block lang="zh-Hans">直</p>' +
      '<p data-sdf-block lang="ja">直</p>'
    setBox(root, { left: 0, top: 0, width: 200, height: 120 })
    const [ar, zh, ja] = Array.from(root.children) as HTMLElement[]
    setBox(ar!, { left: 0, top: 0, width: 100, height: 20 })
    setBox(zh!, { left: 0, top: 40, width: 100, height: 20 })
    setBox(ja!, { left: 0, top: 80, width: 100, height: 20 })
    installPerCharacterLayout(
      new Map([
        // Simulate a collapsed ALM (U+061C) and combining mark/joiner (U+064E U+200C) inside an Arabic run.
        [
          ar!.firstChild as Text,
          [
            { left: 80, top: 0, width: 10, height: 20 },
            null,
            null,
            null,
            { left: 70, top: 0, width: 10, height: 20 },
          ],
        ],
        [zh!.firstChild as Text, [{ left: 0, top: 40, width: 16, height: 20 }]],
        [ja!.firstChild as Text, [{ left: 0, top: 80, width: 16, height: 20 }]],
      ]),
    )
    const canvas = pretextContext()
    canvas.measureText = vi.fn(() => ({
      width: 16,
      fontBoundingBoxAscent: 12,
      fontBoundingBoxDescent: (canvas as unknown as { lang: string }).lang === 'ja' ? 6 : 4,
    })) as unknown as typeof canvas.measureText
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(canvas)

    const snapshot = await collectDomSnapshot(root, {
      textShaping: 'browser',
      includeRootBackground: false,
    })
    expect(snapshot.requests.find((r) => r.shaping?.language === 'ar')?.character).toBe(
      'ب\u061c\u064e\u200cت',
    )
    expect(snapshot.glyphs[1]!.baselineOffset).toBe(4)
    expect(snapshot.glyphs[2]!.baselineOffset).toBe(6)
  })

  it('forwards word-break: keep-all and white-space: pre-wrap to Pretext 1.0.0 rich inline layout', async () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText = 'font: 16px sans-serif; color: #fff'
    root.innerHTML =
      '<p data-sdf-block style="word-break: normal">일 이삼 오</p>' +
      '<p data-sdf-block style="word-break: keep-all">일 이삼 오</p>' +
      '<p data-sdf-block style="white-space: pre-wrap">A\nB   C</p>'
    setBox(root, { left: 0, top: 0, width: 200, height: 120 })
    const [normalBlock, keepAllBlock, preWrapBlock] = Array.from(root.children) as HTMLElement[]
    setBox(normalBlock!, { left: 0, top: 0, width: 35, height: 60 })
    setBox(keepAllBlock!, { left: 0, top: 60, width: 35, height: 60 })
    setBox(preWrapBlock!, { left: 0, top: 120, width: 200, height: 40 })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(pretextContext())

    const snapshot = await collectDomSnapshot(root, {
      layoutEngine: 'pretext',
      includeRootBackground: false,
    })
    const blockLines = (block: number) =>
      new Set(snapshot.glyphs.filter((g) => g.block === block).map((g) => g.lineBottom)).size
    // At width 35px (10px per glyph/space), word-break: normal fits '일 이' + '삼 오' on 2 lines,
    // whereas word-break: keep-all keeps '이삼' unbroken across lines ('일' / '이삼' / '오' = 3 lines).
    expect(blockLines(0)).toBe(2)
    expect(blockLines(1)).toBe(3)
    // white-space: pre-wrap preserves both the newline and the 3 spaces between B and C.
    expect(blockLines(2)).toBe(2)
    expect(snapshot.lineCount).toBe(7)
    const preGlyphs = snapshot.glyphs.filter((g) => g.block === 2)
    expect(preGlyphs.map((g) => g.glyphKey.slice(-1))).toEqual(['A', 'B', 'C'])
    expect(preGlyphs[2]!.originX - preGlyphs[1]!.originX).toBeGreaterThan(25)
  })

  it('shares computed styles across siblings with normal stylesheet colons and disables sharing for pseudo/sibling/style selectors', () => {
    const styleEl = document.head.appendChild(document.createElement('style'))
    styleEl.textContent = 'body { margin: 0; color: #fff } @media all { div { padding: 4px } }'
    const realGetComputedStyle = window.getComputedStyle.bind(window)
    let styleCalls = 0
    Object.defineProperty(window, 'getComputedStyle', {
      configurable: true,
      writable: true,
      value: (elt: Element, pseudoElt?: string | null) => {
        styleCalls++
        return realGetComputedStyle(elt, pseudoElt)
      },
    })
    try {
      const makeSiblings = () => {
        const root = document.body.appendChild(document.createElement('section'))
        root.style.cssText = 'font: 16px sans-serif; color: #fff'
        root.innerHTML =
          '<div data-sdf-block style="x: 1">A</div>' +
          '<div data-sdf-block style="x: 1">B</div>' +
          '<div data-sdf-block style="x: 1">C</div>'
        setBox(root, { left: 0, top: 0, width: 200, height: 120 })
        const map = new Map<Text, Box>()
        Array.from(root.children).forEach((child, index) => {
          const box = { left: 0, top: index * 30, width: 100, height: 20 }
          setBox(child, box)
          map.set(child.firstChild as Text, { left: 4, top: index * 30, width: 12, height: 20 })
        })
        installRangeLayout(map)
        return root
      }

      const rootShared = makeSiblings()
      collectDomSnapshot(rootShared, { includeRootBackground: false })
      const sharedCalls = styleCalls
      // Root + first <div> block = 2 computed style reads; 2nd and 3rd <div> reuse the shared style.
      expect(sharedCalls).toBe(2)

      for (const selectorRule of [
        'div:nth-child(2) { color: red }',
        'div + div { color: green }',
        'div[style*="x"] { color: blue }',
      ]) {
        document.body.replaceChildren()
        vi.restoreAllMocks()
        styleEl.textContent = selectorRule
        styleCalls = 0
        const rootUnshared = makeSiblings()
        collectDomSnapshot(rootUnshared, { includeRootBackground: false })
        expect(styleCalls).toBeGreaterThanOrEqual(4)
      }
    } finally {
      styleEl.remove()
      Object.defineProperty(window, 'getComputedStyle', {
        configurable: true,
        writable: true,
        value: realGetComputedStyle,
      })
    }
  })

  it('matches a fresh capture after a partial text-node edit in an LTR non-justified block', () => {
    const buildRoot = (text: string) => {
      const root = document.body.appendChild(document.createElement('section'))
      root.style.cssText = 'font: 16px sans-serif; color: #fff; text-align: left'
      root.innerHTML = `<p data-sdf-block>${text}</p>`
      setBox(root, { left: 0, top: 0, width: 300, height: 40 })
      const block = root.firstElementChild!
      setBox(block, { left: 0, top: 0, width: 280, height: 24 })
      return { root, textNode: block.firstChild as Text }
    }

    const updated = buildRoot('alpha beta gamma')
    const layoutMap = new Map<Text, Box>([
      [updated.textNode, { left: 0, top: 0, width: 160, height: 20 }],
    ])
    installRangeLayout(layoutMap)
    collectDomSnapshot(updated.root, { includeRootBackground: false })

    updated.textNode.data = 'alpha BETA gamma'
    const fresh = buildRoot('alpha BETA gamma')
    layoutMap.set(updated.textNode, { left: 0, top: 0, width: 164, height: 20 })
    layoutMap.set(fresh.textNode, { left: 0, top: 0, width: 164, height: 20 })
    const afterUpdate = collectDomSnapshot(updated.root, { includeRootBackground: false })
    const cleanFresh = collectDomSnapshot(fresh.root, { includeRootBackground: false })
    expect(afterUpdate).toEqual(cleanFresh)
  })

  it('normalizes inset/offset style attributes cleanly regardless of case and preserves non-inset styles', () => {
    const realGetComputedStyle = window.getComputedStyle.bind(window)
    const layoutMap = new Map<Text, Box>()
    installRangeLayout(layoutMap)
    let styleCalls = 0
    Object.defineProperty(window, 'getComputedStyle', {
      configurable: true,
      writable: true,
      value: (elt: Element, pseudoElt?: string | null) => {
        styleCalls++
        return realGetComputedStyle(elt, pseudoElt)
      },
    })
    try {
      const runWithStyles = (styles: readonly string[]) => {
        document.body.replaceChildren()
        layoutMap.clear()
        styleCalls = 0
        const root = document.body.appendChild(document.createElement('section'))
        root.style.cssText = 'font: 16px sans-serif; color: #fff'
        root.innerHTML = styles
          .map((style) => `<div data-sdf-block style="${style}">A</div>`)
          .join('')
        setBox(root, { left: 0, top: 0, width: 200, height: 120 })
        Array.from(root.children).forEach((child, index) => {
          setBox(child, { left: 0, top: index * 30, width: 100, height: 20 })
          layoutMap.set(child.firstChild as Text, {
            left: 4,
            top: index * 30,
            width: 12,
            height: 20,
          })
        })
        collectDomSnapshot(root, { includeRootBackground: false })
        return styleCalls
      }

      // Mixed-case left/top/inset differences still share one computed style read across blocks.
      expect(
        runWithStyles([
          'position: absolute; LEFT: 10px; Top: 20px; INSET: 0px; white-space: nowrap',
          'position: absolute; left: 90px; top: 140px; inset: 4px; white-space: nowrap',
        ]),
      ).toBe(2)

      // Plain style without left/top/right/bottom/inset shares across siblings cleanly.
      expect(runWithStyles(['color: rgb(255, 255, 255)', 'color: rgb(255, 255, 255)'])).toBe(2)

      // Substring property names (margin-left, border-top) must NOT be stripped or falsely shared.
      expect(
        runWithStyles([
          'margin-left: 0px; white-space: nowrap',
          'margin-left: 24px; white-space: nowrap',
        ]),
      ).toBeGreaterThanOrEqual(3)
      expect(
        runWithStyles([
          'border-top: 1px solid rgb(255, 255, 255)',
          'border-top: 4px solid rgb(255, 255, 255)',
        ]),
      ).toBeGreaterThanOrEqual(3)
    } finally {
      Object.defineProperty(window, 'getComputedStyle', {
        configurable: true,
        writable: true,
        value: realGetComputedStyle,
      })
    }
  })

  it('reuses cachedTextRuns across scroll offsets without mutating cached coordinates', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    // Native OffscreenCanvas check inspects Function.prototype.toString; a bound function
    // reports `[native code]` in V8 while constructing MockOffscreenCanvas cleanly.
    const NativeLikeOffscreen = function () {
      return new MockOffscreenCanvas()
    }.bind(null)
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: vi.fn(),
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: NativeLikeOffscreen,
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: { status: 'loaded', size: 1 },
    })
    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.innerHTML =
        '<p data-sdf-block style="font: 16px Arial; text-align: justify">Scrollable</p>'
      const block = root.firstElementChild!
      const node = block.firstChild as Text

      let rangeReads = 0
      let scrollX = 0
      let scrollY = 0
      let shift = 0
      const updateBoxes = () => {
        setBox(root, { left: 20 - scrollX, top: 100 - scrollY, width: 300, height: 200 })
        setBox(block, { left: 40 - scrollX, top: 120 - scrollY, width: 200, height: 40 })
      }
      updateBoxes()
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: (): DOMRect => {
            rangeReads++
            const width = node.data.length * 10
            const unit = width / Math.max(1, node.data.length)
            return domRect({
              left: 44 - scrollX + range.startOffset * unit,
              top: 124 - scrollY + shift,
              width: (range.endOffset - range.startOffset) * unit,
              height: 20,
            })
          },
        })
        // The line box, which tells whether the cached letter boxes still hold.
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => [
            domRect({
              left: 44 - scrollX,
              top: 124 - scrollY + shift,
              width: node.data.length * 10,
              height: 20,
            }),
          ],
        })
        return range
      })

      const first = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(10)

      // Scroll down & right: root and block move together, so root-relative coords stay identical.
      scrollX = 35
      scrollY = 260
      updateBoxes()
      rangeReads = 0
      const scrolled = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(0)
      expect(scrolled).toEqual(first)

      // Scroll a second time in the opposite direction: cached entries were never mutated.
      scrollX = -15
      scrollY = -80
      updateBoxes()
      rangeReads = 0
      const scrolledBack = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(0)
      expect(scrolledBack).toEqual(first)

      // Shifting the block inside root misses the cache and re-reads the updated layout.
      shift = 20
      setBox(block, { left: 40 - scrollX, top: 140 - scrollY, width: 200, height: 40 })
      const moved = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(10)
      expect(moved.blocks[0]!.clip).not.toEqual(first.blocks[0]!.clip)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('skips nested textSelector subtrees when walking outer blocks', () => {
    const root = document.body.appendChild(document.createElement('main'))
    root.innerHTML =
      '<p id="lead">Hi</p>' +
      '<pre id="code"><span><span>inner1</span></span><span>inner2</span></pre>' +
      '<p id="tail">Bye</p>'
    const pre = root.querySelector('#code')!
    const innerSpans = Array.from(pre.querySelectorAll('span'))
    setBox(root, { left: 0, top: 0, width: 400, height: 200 })
    setBox(pre, { left: 10, top: 40, width: 300, height: 80 })
    const leadText = root.querySelector('#lead')!.firstChild as Text
    const inner1Text = innerSpans[1]!.firstChild as Text
    const inner2Text = innerSpans[2]!.firstChild as Text
    const tailText = root.querySelector('#tail')!.firstChild as Text
    installRangeLayout(
      new Map([
        [leadText, { left: 10, top: 10, width: 20, height: 20 }],
        [inner1Text, { left: 20, top: 50, width: 60, height: 20 }],
        [inner2Text, { left: 80, top: 50, width: 60, height: 20 }],
        [tailText, { left: 10, top: 140, width: 30, height: 20 }],
      ]),
    )
    const visitedByRoot = new Map<Node, Node[]>()
    const origCreateTreeWalker = document.createTreeWalker.bind(document)
    vi.spyOn(document, 'createTreeWalker').mockImplementation(
      (walkRoot: Node, whatToShow?: number, filter?: NodeFilter | null) => {
        const list: Node[] = []
        visitedByRoot.set(walkRoot, list)
        const walker = origCreateTreeWalker(walkRoot, whatToShow, filter)
        const origNext = walker.nextNode.bind(walker)
        walker.nextNode = () => {
          const next = origNext()
          if (next) list.push(next)
          return next
        }
        return walker
      },
    )

    const snapshot = collectDomSnapshot(root, {
      textSelector: 'main, pre',
      includeRootBackground: false,
    })

    // <pre>'s subtree (innerSpans + inner text nodes) was never visited when walking <main>,
    // only once when walking <pre> itself.
    const mainVisited = visitedByRoot.get(root)!
    const preVisited = visitedByRoot.get(pre)!
    expect(mainVisited.map((node) => node.nodeName)).toEqual(['P', '#text', 'P', '#text'])
    for (const span of innerSpans) {
      expect(mainVisited).not.toContain(span)
      expect(preVisited.filter((node) => node === span)).toHaveLength(1)
    }
    expect(mainVisited).not.toContain(inner1Text)
    expect(mainVisited).not.toContain(inner2Text)
    expect(preVisited.filter((node) => node === inner1Text)).toHaveLength(1)
    expect(preVisited.filter((node) => node === inner2Text)).toHaveLength(1)
    expect(snapshot.glyphs.map((g) => g.block)).toEqual([
      0,
      0, // Hi
      0,
      0,
      0, // Bye
      1,
      1,
      1,
      1,
      1,
      1, // inner1
      1,
      1,
      1,
      1,
      1,
      1, // inner2
    ])
  })

  it('reuses plain block templates only when capture mode, coordinates, style and text allow it', async () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    const NativeLikeOffscreen = function () {
      return new MockOffscreenCanvas()
    }.bind(null)
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: NativeLikeOffscreen,
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: { status: 'loaded', size: 1 },
    })
    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.innerHTML =
        '<p id="a" data-sdf-block style="font: 16px Arial; color: rgb(255, 0, 0)">Alpha</p>' +
        '<p id="b" data-sdf-block style="font: 16px Arial; color: rgb(0, 255, 0)">Beta</p>'
      const blockA = root.querySelector<HTMLElement>('#a')!
      const blockB = root.querySelector<HTMLElement>('#b')!
      let rootHeight = 200
      let aTop = 20
      const aLeft = 40
      const updateBoxes = () => {
        setBox(root, { left: 10, top: 10, width: 300, height: rootHeight })
        setBox(blockA, { left: aLeft, top: aTop, width: 200, height: 30 })
        setBox(blockB, { left: 40, top: 80, width: 200, height: 30 })
      }
      updateBoxes()

      let rangeReads = 0
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: (): DOMRect => {
            rangeReads++
            const container = range.startContainer as Text
            const block = container.parentElement!.closest<HTMLElement>('[data-sdf-block]')!
            const box = block.getBoundingClientRect()
            return domRect({
              left:
                box.left +
                4 +
                (Number.parseFloat(block.style.paddingLeft) || 0) +
                (Number.parseFloat(block.style.textIndent) || 0) +
                range.startOffset * 10,
              top: box.top + 4 + (Number.parseFloat(block.style.paddingTop) || 0),
              width: (range.endOffset - range.startOffset) * 10,
              height: 20,
            })
          },
        })
        return range
      })

      const snap1 = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(9) // 5 (Alpha) + 4 (Beta)

      const shaped = { includeRootBackground: false, textShaping: 'browser' } as const
      for (let i = 0; i < 2; i++) {
        const runs = await collectDomSnapshot(root, shaped)
        expect(runs.requests.map((r) => r.character)).toEqual(['Alpha', 'Beta'])
        expect(runs.requests.every((r) => r.shaping?.direction === 'ltr')).toBe(true)
      }
      rangeReads = 0
      expect(collectDomSnapshot(root, { includeRootBackground: false })).toEqual(snap1)
      expect(rangeReads).toBe(0)

      // Update only blockB text: blockA uses cached template (0 reads), blockB reads 5 chars.
      blockB.firstChild!.nodeValue = 'Gamma'
      rangeReads = 0
      const snap2 = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(5)
      expect(snap2.glyphs.slice(0, 5)).toEqual(snap1.glyphs.slice(0, 5))

      // Mutation of returned snapshot never corrupts cached template.
      ;(snap2.glyphs[0] as { originX: number }).originX = -999
      ;(snap2.glyphs[0]!.clip as unknown as number[])[0] = -999
      rangeReads = 0
      const snap3 = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(0)
      expect(snap3.glyphs[0]!.originX).toBe(snap1.glyphs[0]!.originX)
      expect(snap3.glyphs[0]!.clip[0]).toBe(snap1.glyphs[0]!.clip[0])

      // 1. Coordinate shift on blockA invalidates blockA.
      aTop = 36
      updateBoxes()
      rangeReads = 0
      const movedA = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(5)
      expect(movedA.glyphs[0]!.lineBottom).not.toBe(snap1.glyphs[0]!.lineBottom)

      // 2. Root height change invalidates block template y-up coordinates and matches fresh capture.
      rootHeight = 240
      updateBoxes()
      const taller = collectDomSnapshot(root, { includeRootBackground: false })
      expect(taller.glyphs[0]!.lineBottom).toBe(movedA.glyphs[0]!.lineBottom + 40)
      expect(taller.blocks[0]!.firstBaseline).toBe(movedA.blocks[0]!.firstBaseline + 40)
      expect(taller.glyphs[0]!.clip[1]).toBe(movedA.glyphs[0]!.clip[1] + 40)

      // 3. Style/color change invalidates blockA color while leaving blockB intact.
      blockA.style.color = 'rgb(0, 0, 255)'
      const recolored = collectDomSnapshot(root, { includeRootBackground: false })
      expect(recolored.glyphs[0]!.color[2]).toBe(1)
      expect(recolored.glyphs[5]!.color[1]).toBe(1)

      // 4. Text content change invalidates blockA.
      blockA.firstChild!.nodeValue = 'Alphas'
      rangeReads = 0
      const retexted = collectDomSnapshot(root, { includeRootBackground: false })
      expect(rangeReads).toBe(6)
      expect(retexted.glyphs.length).toBe(11)

      // Nested text uses the Range run cache, even when the block's border box stays fixed.
      blockA.innerHTML = '<span>Alpha</span>'
      const beforeInset = collectDomSnapshot(root, { includeRootBackground: false })
      blockA.style.paddingLeft = '13px'
      const afterInset = collectDomSnapshot(root, { includeRootBackground: false })
      expect(afterInset.glyphs[0]!.originX).toBe(beforeInset.glyphs[0]!.originX + 13)

      blockA.style.paddingTop = '8px'
      const afterTop = collectDomSnapshot(root, { includeRootBackground: false })
      expect(afterTop.glyphs[0]!.lineBottom).toBe(afterInset.glyphs[0]!.lineBottom - 8)
      blockA.style.textIndent = '9px'
      const indented = collectDomSnapshot(root, { includeRootBackground: false })
      expect(indented.glyphs[0]!.originX).toBe(afterTop.glyphs[0]!.originX + 9)

      // 6. The shaping mode keys templates: shaped clusters and lone code points never stand in
      // for each other.
      blockB.firstChild!.nodeValue = 'cafe\u0301'
      const marks = collectDomSnapshot(root, { includeRootBackground: false })
      const alone = collectDomSnapshot(root, { includeRootBackground: false, textShaping: 'none' })
      expect(marks.requests.map((r) => r.character)).toContain('e\u0301')
      expect(alone.requests.map((r) => r.character)).not.toContain('e\u0301')
      expect(alone.requests.map((r) => r.character)).toContain('\u0301')
      expect(collectDomSnapshot(root, { includeRootBackground: false })).toEqual(marks)

      // Shaped requests use the closest language even when the text and layout stay fixed.
      const language = () =>
        collectDomSnapshot(root, { includeRootBackground: false }).requests.find((r) => r.shaping)
          ?.shaping?.language
      root.lang = 'fr'
      expect(language()).toBe('fr')
      blockB.lang = 'pt'
      expect(language()).toBe('pt')
      blockB.lang = 'en'
      expect(language()).toBe('en')
      blockB.removeAttribute('lang')
      expect(language()).toBe('fr')
      root.removeAttribute('lang')
      expect(collectDomSnapshot(root, { includeRootBackground: false })).toEqual(marks)

      // 5. pixelSnap toggle invalidates cached non-snapped template and snaps glyphs.
      const snapped = collectDomSnapshot(root, { includeRootBackground: false, pixelSnap: true })
      expect(snapped.snapGrid).toBeDefined()
      expect(snapped.glyphs[0]!.snap).toBeDefined()

      // Snapped text uses cached Range runs even when the whole block cannot be reused.
      const segment = vi.spyOn(Intl.Segmenter.prototype, 'segment')
      const options = { includeRootBackground: false, pixelSnap: true }
      expect(collectDomSnapshot(root, options)).toEqual(snapped)
      expect(segment).not.toHaveBeenCalled()
      blockB.firstChild!.nodeValue = 're\u0301sume\u0301'
      const changed = collectDomSnapshot(root, options)
      expect(segment).toHaveBeenCalled()
      expect(changed.requests.map((r) => r.character)).toContain('e\u0301')
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('does not reuse plain cached block templates when textShaping is "browser"', async () => {
    const root = document.body.appendChild(document.createElement('div'))
    root.dataset['sdfBlock'] = ''
    root.lang = 'ar'
    root.dir = 'rtl'
    root.style.cssText = 'width: 400px; font: 24px Arial; color: rgb(255, 255, 255)'
    root.textContent = 'مرحبا'
    setBox(root, { left: 0, top: 0, width: 400, height: 40 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: (): DOMRect =>
          domRect({
            left: range.startOffset * 10,
            top: 4,
            width: Math.max(8, (range.endOffset - range.startOffset) * 10),
            height: 24,
          }),
      })
      return range
    })
    const plain = collectDomSnapshot(root, { textShaping: 'none' })
    expect(plain.glyphs.length).toBeGreaterThan(1)
    expect(plain.requests[0]!.shaping).toBeUndefined()
    // The default draws the word in its two connected pieces, each shaped by the browser.
    const pieces = collectDomSnapshot(root)
    expect(pieces.textShaping).toBeUndefined()
    expect(pieces.glyphs.map(({ glyphKey }) => glyphKey.split('\u0001').at(-1))).toEqual([
      'مر',
      'حبا',
    ])
    for (const { shaping } of pieces.requests) {
      expect(shaping).toMatchObject({ direction: 'rtl', language: 'ar' })
    }

    const shaped = await collectDomSnapshot(root, { textShaping: 'browser' })
    expect(shaped.textShaping).toBe('browser')
    expect(shaped.glyphs).toHaveLength(1)
    expect(shaped.requests).toHaveLength(1)
    expect(shaped.requests[0]!.shaping).toMatchObject({ direction: 'rtl', language: 'ar' })
  })

  it('caches per-Text-node word layouts and immutable glyph slices across mixed-inline rebuilds', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    const NativeLikeOffscreen = function () {
      return new MockOffscreenCanvas()
    }.bind(null)
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: NativeLikeOffscreen,
    })
    let fontSetSize = 2
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: fontSetSize }),
    })
    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.innerHTML =
        '<p id="mix" data-sdf-block style="font: 17px TestMixFont; color: rgb(10, 20, 30)">HEAD <span id="val">10</span> TAIL</p>'
      const block = root.querySelector<HTMLElement>('#mix')!
      const span = root.querySelector<HTMLElement>('#val')!
      const headNode = block.firstChild as Text
      const spanNode = span.firstChild as Text
      const tailNode = block.lastChild as Text

      let blockWidth = 300
      let spanWidth = 20
      let spanLeft = 60
      let multiLineTail = false
      let slowRangeReads = 0
      const updateBoxes = () => {
        setBox(root, { left: 0, top: 0, width: 400, height: 200 })
        setBox(block, { left: 10, top: 10, width: blockWidth, height: 60 })
      }
      updateBoxes()

      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            slowRangeReads++
            return domRect({ left: 0, top: 0, width: 0, height: 0 })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const node = range.startContainer
            if (node === headNode) {
              return [domRect({ left: 10, top: 10, width: headNode.data.length * 10, height: 20 })]
            }
            if (node === spanNode) {
              return [domRect({ left: spanLeft, top: 10, width: spanWidth, height: 20 })]
            }
            if (node === tailNode) {
              if (multiLineTail) {
                return [
                  domRect({ left: spanLeft + spanWidth, top: 10, width: 20, height: 20 }),
                  domRect({ left: 10, top: 32, width: 20, height: 20 }),
                ]
              }
              return [
                domRect({
                  left: spanLeft + spanWidth,
                  top: 10,
                  width: tailNode.data.length * 10,
                  height: 20,
                }),
              ]
            }
            return []
          },
        })
        return range
      })

      const snap1 = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(0)
      expect(snap1.glyphs.map((g) => g.glyphKey.split('\u0000')[1]).join('')).toBe('HEAD10TAIL')

      // Build InstancedBufferGeometry to verify prevBatchCache pointer hits in glyphGeometry.ts.
      const atlasGlyphs = new Map<string, GlyphSlot>()
      const addSlot = (key: string, character: string, fontKey: string, u0 = 0, planeX1 = 8) => {
        atlasGlyphs.set(key, {
          key,
          character,
          fontKey,
          u0,
          v0: 0,
          u1: 0.5,
          v1: 0.5,
          planeX0: 0,
          planeY0: 0,
          planeX1,
          planeY1: 16,
          descent: 0,
          advance: 10,
        })
      }
      for (const req of snap1.requests) addSlot(req.key, req.character, req.font.key)
      const digitFont = snap1.requests[0]!.font.key
      addSlot(`${digitFont}\u00002`, '2', digitFont, 0.25, 12)
      const mockAtlas: SdfAtlas = {
        texture: new Texture(),
        width: 16,
        height: 16,
        pxRange: 4,
        bakeSize: 16,
        glyphs: atlasGlyphs,
        mode: 'gpu',
        dispose: () => undefined,
      }
      const { geometry } = createGlyphGeometry(snap1, mockAtlas, 18)

      // 1. Edit only <span> with same width ('10' -> '21'): HEAD (0..3) and TAIL (6..9) keep exact identity.
      spanNode.nodeValue = '21'
      const snap2 = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(0)
      for (const idx of [0, 1, 2, 3, 6, 7, 8, 9]) {
        expect(snap2.glyphs[idx]).toBe(snap1.glyphs[idx])
      }
      expect(snap2.glyphs[4]).not.toBe(snap1.glyphs[4])
      expect(snap2.glyphs[5]).not.toBe(snap1.glyphs[5])

      const rectAttr = geometry.getAttribute('sdfRect') as {
        clearUpdateRanges: () => void
        updateRanges: { start: number; count: number }[]
      }
      const uvAttr = geometry.getAttribute('sdfUvRect') as {
        clearUpdateRanges: () => void
        updateRanges: { start: number; count: number }[]
      }
      rectAttr.clearUpdateRanges()
      uvAttr.clearUpdateRanges()
      updateGlyphContent(geometry, snap2, mockAtlas, 18, undefined, true)
      // Index 4 ('1' -> '2') updates sdfRect & sdfUvRect; 0..3 HEAD and 6..9 TAIL are skipped!
      expect(rectAttr.updateRanges).toEqual([{ start: 16, count: 4 }])
      expect(uvAttr.updateRanges).toEqual([{ start: 16, count: 4 }])

      // 2. Next-glyph advance protection + overflow:visible clip expansion when <span> shifts & widens.
      const prevHeadLastAdvance = snap1.glyphs[3]!.advance
      const prevHeadClipRight = snap1.glyphs[0]!.clip[2]
      spanLeft = 75
      spanWidth = 280
      spanNode.nodeValue = '1234567890123456789012345678'
      multiLineTail = true
      tailNode.nodeValue = 'AA BB'
      const snapWrap1 = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      // snap1.glyphs[3] must NOT be mutated by span shifting right, and HEAD clip expands for overflow:visible!
      expect(snap1.glyphs[3]!.advance).toBe(prevHeadLastAdvance)
      expect(snap1.glyphs[0]!.clip[2]).toBe(prevHeadClipRight)
      expect(snapWrap1.glyphs[3]!.advance).toBe(75 - snapWrap1.glyphs[3]!.originX)
      expect(snapWrap1.glyphs[0]!.clip[2]).toBeGreaterThan(prevHeadClipRight)

      // 3. Width-only CSS resize on TAIL misses GlyphLayout cache, hits CachedFastWordLayout, and matches uncached capture.
      blockWidth = 240
      updateBoxes()
      spanLeft = 65
      spanWidth = 20
      spanNode.nodeValue = '21'
      const snapWrap2 = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(0)
      expect(snapWrap2.glyphs[6]!.originX).toBe(65 + 20)
      fontSetSize++
      const snapWrapFresh = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(snapWrap2).toEqual(snapWrapFresh)

      // 4. Text or style change invalidates HEAD cache.
      headNode.nodeValue = 'FOOT '
      const snapRetexted = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(snapRetexted.glyphs[0]!.glyphKey.endsWith('\u0000F')).toBe(true)
      block.style.color = 'rgb(200, 10, 10)'
      const snapRecolored = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(snapRecolored.glyphs[0]!.color[0]).toBeCloseTo(200 / 255, 4)

      // 5. Non-immutable capture clones returned glyphs so caller mutation never corrupts cache.
      const mutable1 = collectDomSnapshot(root, { includeRootBackground: false })
      ;(mutable1.glyphs[0] as { originX: number }).originX = -999
      ;(mutable1.glyphs[0]!.clip as unknown as number[])[0] = -999
      const mutable2 = collectDomSnapshot(root, { includeRootBackground: false })
      expect(mutable2.glyphs[0]!.originX).not.toBe(-999)
      expect(mutable2.glyphs[0]!.clip[0]).not.toBe(-999)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it.each([false, true])(
    'keeps the overflow:visible glyph clip when a capture reuses cached text nodes (immutable %s)',
    (immutable) => {
      const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
      const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
      const offscreenContext = {
        font: '',
        letterSpacing: '0px',
        measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
      }
      Object.defineProperty(window, 'CanvasRenderingContext2D', {
        configurable: true,
        value: function CanvasRenderingContext2D() {
          return undefined
        },
      })
      Object.defineProperty(window, 'OffscreenCanvas', {
        configurable: true,
        value: function () {
          return { getContext: () => offscreenContext }
        }.bind(null),
      })
      Object.defineProperty(document, 'fonts', {
        configurable: true,
        get: () => ({ status: 'loaded', size: 2 }),
      })
      try {
        // Two text nodes, so the block takes the per-node cache rather than a block template;
        // the second line runs past the block's right edge and below its bottom.
        const root = document.body.appendChild(document.createElement('section'))
        root.innerHTML =
          '<h1 id="wide" data-sdf-block style="font: 17px TestWideFont">ULTRA<br>AAAAAAAA</h1>'
        const block = root.querySelector<HTMLElement>('#wide')!
        const first = block.firstChild as Text
        const second = block.lastChild as Text
        setBox(root, { left: 0, top: 0, width: 400, height: 200 })
        setBox(block, { left: 10, top: 10, width: 60, height: 30 })
        const createRange = document.createRange.bind(document)
        vi.spyOn(document, 'createRange').mockImplementation(() => {
          const range = createRange()
          Object.defineProperty(range, 'getBoundingClientRect', {
            configurable: true,
            value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
          })
          Object.defineProperty(range, 'getClientRects', {
            configurable: true,
            value: () => {
              const node = range.startContainer
              if (node === first) return [domRect({ left: 10, top: 10, width: 50, height: 20 })]
              if (node === second) return [domRect({ left: 10, top: 30, width: 80, height: 20 })]
              return []
            },
          })
          return range
        })
        const capture = () => collectDomSnapshot(root, { includeRootBackground: false })
        const take = () => (immutable ? withImmutableCapture(capture) : capture())

        const fresh = take()
        // Widened past the 10..70 × 10..40 border box to the ink: right 90, bottom 50.
        expect(fresh.glyphs[0]!.clip).toEqual([10, 150, 90, 190])
        const reused = take()
        expect(reused.glyphs.map((glyph) => glyph.glyphKey)).toEqual(
          fresh.glyphs.map((glyph) => glyph.glyphKey),
        )
        for (const glyph of reused.glyphs) expect(glyph.clip).toEqual([10, 150, 90, 190])
      } finally {
        Reflect.deleteProperty(window, 'OffscreenCanvas')
        if (originalCanvas2D)
          Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
        else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
        if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
        else Reflect.deleteProperty(document, 'fonts')
      }
    },
  )

  it('computes fast-path word kerning without String.slice and skips querySelectorAll for childless single blocks', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const measureWidths: Record<string, number> = {
      A: 10,
      V: 10,
      T: 10,
      o: 8,
      ' ': 4,
      AV: 17, // -3 kerning pair
      Va: 19, // -1 kerning pair
      To: 16, // -2 kerning pair
      a: 10,
    }
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width:
          measureWidths[text] ??
          Array.from(text).reduce((sum, ch) => sum + (measureWidths[ch] ?? 10), 0),
      }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      const label = document.body.appendChild(document.createElement('div'))
      label.setAttribute('data-sdf-block', '')
      label.style.font = '16px TestKernFont'
      label.style.color = 'rgb(20, 30, 40)'
      label.textContent = 'AVa To'
      const textNode = label.firstChild as Text

      setBox(label, { left: 0, top: 0, width: 120, height: 24 })
      const createRange = document.createRange.bind(document)
      const createRangeSpy = vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 46, height: 24 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () =>
            range.startContainer === textNode
              ? [domRect({ left: 0, top: 0, width: 46, height: 24 })]
              : [],
        })
        return range
      })

      const qsa = vi.spyOn(label, 'querySelectorAll')
      const snap1 = withImmutableCapture(() =>
        collectDomSnapshot(label, { includeRootBackground: false }),
      )
      expect(qsa).not.toHaveBeenCalled()
      // AV(17): A at 0, V at 7 (AV(17) - V(10) = 7);
      // Va(19): a at 16 (7 + Va(19) - a(10) = 16); space at 26;
      // To(16): T at 30, o at 38 (30 + To(16) - o(8) = 38).
      expect(snap1.glyphs.map((g) => g.originX)).toEqual([0, 7, 16, 30, 38])

      const snap2 = withImmutableCapture(() =>
        collectDomSnapshot(label, { includeRootBackground: false }),
      )
      expect(snap2.glyphs.map((g) => g.originX)).toEqual([0, 7, 16, 30, 38])
      expect(qsa).not.toHaveBeenCalled()

      // Latin-Extended, Greek, and Cyrillic stay on runFastTextNode (no per-char Range.getBoundingClientRect);
      // combining marks, soft-hyphen, RTL, and complex scripts fall back to runSlowRangeTextNode.
      let rangeBboxCalls = 0
      createRangeSpy.mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            rangeBboxCalls++
            return domRect({ left: range.startOffset * 10, top: 0, width: 10, height: 20 })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const container = range.startContainer as Text
            // Right-to-left letters are read from the list of their boxes.
            if (range.toString().length < container.data.length) rangeBboxCalls++
            return [domRect({ left: 0, top: 0, width: container.data.length * 10, height: 20 })]
          },
        })
        return range
      })
      for (const fastText of ['Café', 'Γεια', 'Привет']) {
        label.textContent = fastText
        rangeBboxCalls = 0
        const snap = withImmutableCapture(() =>
          collectDomSnapshot(label, { includeRootBackground: false }),
        )
        expect(rangeBboxCalls, fastText).toBe(0)
        expect(snap.glyphs).toHaveLength(fastText.length)
      }
      for (const slowText of ['e\u0301', 'а\u0483', 'a\u00adb', 'שלום', 'مرحبا', 'สวัสดี', '東京']) {
        label.textContent = slowText
        rangeBboxCalls = 0
        withImmutableCapture(() => collectDomSnapshot(label, { includeRootBackground: false }))
        expect(rangeBboxCalls, slowText).toBeGreaterThan(0)
      }
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('marks overflow:visible snapshots unclipped even across cached templates, and skips when clipped', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<div id="a" data-sdf-block style="font: 16px sans-serif">alpha</div>' +
      '<div id="b" data-sdf-block style="font: 16px sans-serif; overflow-x: hidden; overflow-y: hidden">beta</div>'
    const a = root.querySelector<HTMLElement>('#a')!
    const b = root.querySelector<HTMLElement>('#b')!
    setBox(root, { left: 0, top: 0, width: 200, height: 100 })
    setBox(a, { left: 0, top: 0, width: 100, height: 20 })
    setBox(b, { left: 0, top: 24, width: 100, height: 20 })
    installRangeLayout(
      new Map<Text, Box>([
        [a.firstChild as Text, { left: 0, top: 0, width: 50, height: 20 }],
        [b.firstChild as Text, { left: 0, top: 24, width: 40, height: 20 }],
      ]),
    )

    const clipped1 = withImmutableCapture(() =>
      collectDomSnapshot(root, { includeRootBackground: false }),
    )
    expect(isUnclippedSnapshot(clipped1)).toBe(false)

    b.style.overflowX = 'visible'
    b.style.overflowY = 'visible'
    const visible1 = withImmutableCapture(() =>
      collectDomSnapshot(root, { includeRootBackground: false }),
    )
    const visible2 = withImmutableCapture(() =>
      collectDomSnapshot(root, { includeRootBackground: false }),
    )
    expect(isUnclippedSnapshot(visible1)).toBe(true)
    expect(isUnclippedSnapshot(visible2)).toBe(true)
  })

  it('captures multi-block incremental edits with exact DOM parity, pointer reuse, and complete fallback invalidation', async () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    const fontSetSize = 1
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: fontSetSize, load: () => Promise.resolve([]) }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.hud-label { font: 16px TestHudFont; color: rgb(240, 240, 240); }'
      const blockCount = 16
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) =>
          `<div class="hud-label" data-sdf-block style="position: absolute; left: ${(i % 4) * 80}px; top: ${Math.floor(i / 4) * 30}px">LBL_${String(i).padStart(2, '0')}_AB</div>`,
      ).join('')

      let rootBox: Box = { left: 0, top: 0, width: 400, height: 200 }
      const rectCalls = new Array<number>(blockCount).fill(0)
      const blocks = Array.from(root.children) as HTMLElement[]
      vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() => domRect(rootBox))
      blocks.forEach((b, i) => {
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() => {
          rectCalls[i]!++
          return domRect({
            left: (i % 4) * 80,
            top: Math.floor(i / 4) * 30,
            width: 120,
            height: 20,
          })
        })
      })

      let rangeReads = 0
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            rangeReads++
            const container = range.startContainer as Text
            const block = container.parentElement!
            const idx = blocks.indexOf(block)
            return domRect({
              left: (idx % 4) * 80 + range.startOffset * 10,
              top: Math.floor(idx / 4) * 30,
              width: (range.endOffset - range.startOffset) * 10,
              height: 20,
            })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            rangeReads++
            const container = range.startContainer as Text
            const block = container.parentElement!
            const idx = blocks.indexOf(block)
            return [
              domRect({
                left: (idx % 4) * 80,
                top: Math.floor(idx / 4) * 30,
                width: container.data.length * 10,
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap1 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      expect(isIncrementalSnapshot(snap1)).toBe(false)

      // 1. Edit 1 out-of-flow block using existing atlas glyphs ('A' -> 'B'): fast incremental path.
      const dirtyIdx = 7
      const dirtyText = blocks[dirtyIdx]!.firstChild as Text
      dirtyText.data = 'LBL_07_BA'
      rectCalls.fill(0)
      rangeReads = 0
      const snap2 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap1))
      expect(isIncrementalSnapshot(snap2)).toBe(true)
      expect(rectCalls[dirtyIdx]).toBe(1)
      expect(rectCalls.filter((c, i) => i !== dirtyIdx && c > 0)).toEqual([])
      expect(rangeReads).toBe(1)
      expect(snap2.requests).toBe(snap1.requests)
      expect(snap2.atlasSignature).toBe(snap1.atlasSignature)

      // Exact parity against fresh capture & preserved object identity for untouched blocks.
      const fresh2 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snap2).toEqual(fresh2)
      const dirtyStart = snap1.glyphs.findIndex((g) => g.block === dirtyIdx)
      const dirtyEnd = snap1.glyphs.findLastIndex((g) => g.block === dirtyIdx) + 1
      for (let i = 0; i < dirtyStart; i++) expect(snap2.glyphs[i]).toBe(snap1.glyphs[i])
      for (let i = dirtyEnd; i < snap1.glyphs.length; i++) {
        expect(snap2.glyphs[i]).toBe(snap1.glyphs[i])
      }

      // 2. Consecutive length grow & shrink stay on the incremental path with exact parity.
      dirtyText.data = 'LBL_07_LONG_BA'
      const snapGrow = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap2))
      expect(isIncrementalSnapshot(snapGrow)).toBe(true)
      expect(snapGrow).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      const growSuffixStart = snapGrow.glyphs.findIndex((g) => g.block === dirtyIdx + 1)
      const prevSuffixStart = snap2.glyphs.findIndex((g) => g.block === dirtyIdx + 1)
      expect(snapGrow.glyphs[growSuffixStart]).toBe(snap2.glyphs[prevSuffixStart])

      dirtyText.data = '07'
      const snapShrink = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapGrow),
      )
      expect(isIncrementalSnapshot(snapShrink)).toBe(true)
      // All glyphs in '07' were already in snapGrow.requests, so requests/atlasSignature reuse directly.
      expect(snapShrink.requests).toBe(snapGrow.requests)
      expect(snapShrink.atlasSignature).toBe(snapGrow.atlasSignature)
      const freshShrink = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapShrink.glyphs).toEqual(freshShrink.glyphs)
      expect(snapShrink.blocks).toEqual(freshShrink.blocks)
      expect(snapShrink.lineCount).toBe(freshShrink.lineCount)
      expect(snapShrink.width).toBe(freshShrink.width)
      expect(snapShrink.height).toBe(freshShrink.height)
      expect(snapShrink.rects).toEqual(freshShrink.rects)

      // Subsequent collectDomSnapshot hits cachedBlockTemplates updated by incremental capture!
      rangeReads = 0
      const templateHit = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(rangeReads).toBe(0)
      expect(templateHit).toEqual(freshShrink)

      // 3. New glyph request ('Z' -> 'Y' -> 'Z') rebuilds sorted requests cleanly.
      dirtyText.data = 'LBL_07_Z'
      const snapZ = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapShrink),
      )
      expect(isIncrementalSnapshot(snapZ)).toBe(true)
      expect(snapZ.requests.some((r) => r.character === 'Z')).toBe(true)
      expect(snapZ).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      dirtyText.data = 'LBL_07_Y'
      const snapY = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snapZ))
      expect(isIncrementalSnapshot(snapY)).toBe(true)
      expect(snapY.requests.some((r) => r.character === 'Z')).toBe(false)
      expect(snapY.requests.some((r) => r.character === 'Y')).toBe(true)

      dirtyText.data = 'LBL_07_Z'
      const snapZAgain = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapY),
      )
      expect(isIncrementalSnapshot(snapZAgain)).toBe(true)
      expect(snapZAgain.requests.some((r) => r.character === 'Z')).toBe(true)

      // 4. Fallback invalidation checks:
      // (a) Empty-dirty rebuild (no text changed) falls back.
      const noEdit = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapZAgain),
      )
      expect(isIncrementalSnapshot(noEdit)).toBe(false)
      expect(noEdit).toEqual(snapZAgain)

      // (b) Root resize falls back.
      dirtyText.data = 'LBL_07_A'
      rootBox = { left: 0, top: 0, width: 420, height: 200 }
      const resized = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, noEdit))
      expect(isIncrementalSnapshot(resized)).toBe(false)

      // (c) Block inline style / className / DOM child / stylesheet / fontSetSize change falls back.
      dirtyText.data = 'LBL_07_B'
      blocks[dirtyIdx]!.className = 'hud-label modified'
      expect(
        isIncrementalSnapshot(
          withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, resized)),
        ),
      ).toBe(false)
      blocks[dirtyIdx]!.className = 'hud-label'
      const baseAfterClass = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )

      dirtyText.data = 'LBL_07_A'
      styleEl.textContent = '.hud-label { font: 16px TestHudFont; color: rgb(200, 200, 200); }'
      expect(
        isIncrementalSnapshot(
          withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, baseAfterClass)),
        ),
      ).toBe(false)
      let hovered = false
      const realGetComputedStyle = window.getComputedStyle.bind(window)
      const styleSpy = vi.spyOn(window, 'getComputedStyle').mockImplementation((target) => {
        const s = realGetComputedStyle(target)
        if (target === blocks[dirtyIdx]) {
          return new Proxy(s, {
            get(obj, prop) {
              if (prop === 'color' && hovered) return 'rgb(255, 0, 0)'
              const raw = Reflect.get(obj, prop, obj) as unknown
              return typeof raw === 'function'
                ? (raw as (...args: unknown[]) => unknown).bind(obj)
                : raw
            },
          })
        }
        return s
      })
      const baseAfterSheet = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )

      // (d) Live computed style change on dirty block (simulating :hover) falls back.
      dirtyText.data = 'LBL_07_B'
      hovered = true
      const hoverFallback = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, baseAfterSheet),
      )
      expect(isIncrementalSnapshot(hoverFallback)).toBe(false)
      expect(hoverFallback.glyphs.find((g) => g.block === dirtyIdx)!.color[0]).toBe(1)
      styleSpy.mockRestore()

      // (e) In-flow block edit (position: static) stays incremental when box layout stays rigid.
      blocks[2]!.style.position = 'static'
      const baseInFlow = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      ;(blocks[2]!.firstChild as Text).data = 'IN_FLOW_EDIT'
      const inFlowSame = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, baseInFlow),
      )
      expect(isIncrementalSnapshot(inFlowSame)).toBe(true)
      expect(inFlowSame).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      blocks[2]!.style.position = 'absolute'

      // (e2) Text the browser must shape comes in the same shaped clusters incrementally.
      root.lang = 'en'
      const baseShaped = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      ;(blocks[5]!.firstChild as Text).data = 'नमस्ते'
      const shapedEdit = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, baseShaped),
      )
      expect(isIncrementalSnapshot(shapedEdit)).toBe(true)
      expect(shapedEdit).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      expect(shapedEdit.requests.find((r) => r.character === 'स्ते')?.shaping).toMatchObject({
        direction: 'ltr',
      })
      // A simultaneous edit to another label must not retain the old language.
      root.lang = 'hi'
      dirtyText.data = 'LBL_07_AB'
      const relabeled = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, shapedEdit),
      )
      expect(relabeled.requests.find((r) => r.character === 'स्ते')?.shaping?.language).toBe('hi')
      expect(relabeled).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      root.removeAttribute('lang')
      ;(blocks[5]!.firstChild as Text).data = 'LBL_05_AB'

      // (f) Too many dirty blocks (> max(8, n >> 3)) falls back.
      const baseMany = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      for (let i = 0; i < 10; i++) (blocks[i]!.firstChild as Text).data = `MANY_${i}`
      expect(
        isIncrementalSnapshot(
          withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, baseMany)),
        ),
      ).toBe(false)

      // (g) End-to-end DomSdf.rebuild() uses incremental path, reuses tone, and appends new glyphs.
      vi.stubGlobal(
        'ResizeObserver',
        class {
          observe = vi.fn()
          unobserve = vi.fn()
          disconnect = vi.fn()
        },
      )
      const ctx2d = {
        clearRect: vi.fn(),
        fillRect: vi.fn(),
        fillText: vi.fn(),
        measureText: (t: string) => ({
          width: t.length * 10,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }),
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        }),
        font: '',
        fillStyle: '',
        textBaseline: 'alphabetic',
      } as unknown as CanvasRenderingContext2D
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        value: () => ctx2d,
      })

      const domSdf = await DomSdf.create({} as WebGPURenderer, root, {
        observe: false,
        atlasMode: 'cpu',
        cpuWorker: false,
        includeRootBackground: false,
      })
      expect(domSdf.children[0]).toBeInstanceOf(Mesh)
      expect(domSdf.stats.draws).toBe(1)

      const bodyStyleSpy = vi.spyOn(window, 'getComputedStyle')
      ;(blocks[dirtyIdx]!.firstChild as Text).data = 'MANY_7_AB'
      await domSdf.rebuild()
      // Tone was reused without walking ancestor body/html styles!
      expect(bodyStyleSpy.mock.calls.some(([el]) => el === document.body)).toBe(false)
      expect(domSdf.children[0]).toBeInstanceOf(Mesh)

      // Adding an unseen glyph ('Q') triggers atlas append cleanly.
      ;(blocks[dirtyIdx]!.firstChild as Text).data = 'MANY_7_Q'
      await domSdf.rebuild()
      expect(domSdf.stats.glyphs).toBeGreaterThan(0)
      domSdf.dispose()
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('keeps incremental multi-block capture active across block.textContent replacements and DomSdf in-place updates', async () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.hud-label { font: 16px TestHudFont; color: rgb(240, 240, 240); }'
      const blockCount = 16
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) =>
          `<div class="hud-label" data-sdf-block style="position: absolute; left: ${(i % 4) * 80}px; top: ${Math.floor(i / 4) * 30}px">LBL_${String(i).padStart(2, '0')}_AB</div>`,
      ).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() =>
        domRect({ left: 0, top: 0, width: 400, height: 200 }),
      )
      const rectCalls = new Array<number>(blockCount).fill(0)
      blocks.forEach((b, i) => {
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() => {
          rectCalls[i]!++
          return domRect({
            left: (i % 4) * 80,
            top: Math.floor(i / 4) * 30,
            width: 120,
            height: 20,
          })
        })
      })

      let rangeReads = 0
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            rangeReads++
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return domRect({
              left: (idx % 4) * 80 + range.startOffset * 10,
              top: Math.floor(idx / 4) * 30,
              width: (range.endOffset - range.startOffset) * 10,
              height: 20,
            })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            rangeReads++
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return [
              domRect({
                left: (idx % 4) * 80,
                top: Math.floor(idx / 4) * 30,
                width: container.data.length * 10,
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const assertExactParity = (
        snap: DomLayoutSnapshot,
        fresh: DomLayoutSnapshot,
        compareRequests = true,
      ) => {
        expect(snap.width).toBe(fresh.width)
        expect(snap.height).toBe(fresh.height)
        expect(snap.lineCount).toBe(fresh.lineCount)
        if (compareRequests) {
          expect(snap.atlasSignature).toBe(fresh.atlasSignature)
          expect(snap.requests).toEqual(fresh.requests)
        }
        expect(snap.blocks).toEqual(fresh.blocks)
        expect(snap.rects).toEqual(fresh.rects)
        expect(snap.glyphs).toEqual(fresh.glyphs)
      }

      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      const dirtyIdx = 7
      const otherIdx = 3
      const dirtyBlock = blocks[dirtyIdx]!
      const otherBlock = blocks[otherIdx]!

      // 1. Same-length textContent replacement replaces the Text node and hits incremental path.
      dirtyBlock.textContent = 'LBL_07_BA'
      rectCalls.fill(0)
      rangeReads = 0
      const snapSame = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap0))
      expect(isIncrementalSnapshot(snapSame)).toBe(true)
      expect(rectCalls[dirtyIdx]).toBe(1)
      expect(rectCalls.filter((c, i) => i !== dirtyIdx && c > 0)).toEqual([])
      expect(rangeReads).toBe(1)
      assertExactParity(
        snapSame,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
      )

      // 2. Shrink via textContent stays incremental with exact parity.
      dirtyBlock.textContent = 'LBL_07_A'
      const snapShrink = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapSame),
      )
      expect(isIncrementalSnapshot(snapShrink)).toBe(true)
      assertExactParity(
        snapShrink,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
      )

      // 3. Grow via textContent stays incremental with exact parity.
      dirtyBlock.textContent = 'LBL_07_LONGER_BA'
      const snapGrow = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapShrink),
      )
      expect(isIncrementalSnapshot(snapGrow)).toBe(true)
      assertExactParity(
        snapGrow,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
      )

      // 4. New glyph character via textContent stays incremental and rebuilds requests cleanly.
      dirtyBlock.textContent = 'LBL_07_Z'
      const snapNewGlyph = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapGrow),
      )
      expect(isIncrementalSnapshot(snapNewGlyph)).toBe(true)
      expect(snapNewGlyph.requests.some((r) => r.character === 'Z')).toBe(true)
      assertExactParity(
        snapNewGlyph,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
      )

      // 5. Replacing a non-dirty block's Text node with the same string refreshes cached refs.
      const prevOtherText = otherBlock.firstChild
      otherBlock.textContent = 'LBL_03_AB'
      expect(otherBlock.firstChild).not.toBe(prevOtherText)
      dirtyBlock.textContent = 'LBL_07_AB'
      const snapRebound = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapNewGlyph),
      )
      expect(isIncrementalSnapshot(snapRebound)).toBe(true)
      expect(snapRebound.requests).toBe(snapNewGlyph.requests)
      expect(snapRebound.atlasSignature).toBe(snapNewGlyph.atlasSignature)
      assertExactParity(
        snapRebound,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
        false,
      )

      // cachedBlockTemplates must hold the rebound live Text node for zero-read template hits.
      rangeReads = 0
      withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(rangeReads).toBe(0)

      // A subsequent textContent edit on the rebound block must still hit incremental.
      otherBlock.textContent = 'LBL_03_BA'
      const snapAfterRebound = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapRebound),
      )
      expect(isIncrementalSnapshot(snapAfterRebound)).toBe(true)
      assertExactParity(
        snapAfterRebound,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
        false,
      )

      // 6. Setting textContent to the exact same string alone falls back cleanly (0 dirty blocks).
      otherBlock.textContent = 'LBL_03_BA'
      const snapSameStringOnly = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapAfterRebound),
      )
      expect(isIncrementalSnapshot(snapSameStringOnly)).toBe(false)
      assertExactParity(
        snapSameStringOnly,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
      )

      // 7. Empty textContent removes the Text child and falls back cleanly without errors.
      dirtyBlock.textContent = ''
      const snapEmpty = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapSameStringOnly),
      )
      expect(isIncrementalSnapshot(snapEmpty)).toBe(false)
      assertExactParity(
        snapEmpty,
        withImmutableCapture(() => collectDomSnapshot(root, opts)),
      )

      // Restore non-empty baseline for DomSdf end-to-end U3 shrink/same/grow in-place check.
      dirtyBlock.textContent = 'LBL_07_AB'
      otherBlock.textContent = 'LBL_03_AB'

      vi.stubGlobal(
        'ResizeObserver',
        class {
          observe = vi.fn()
          unobserve = vi.fn()
          disconnect = vi.fn()
        },
      )
      const ctx2d = {
        clearRect: vi.fn(),
        fillRect: vi.fn(),
        fillText: vi.fn(),
        measureText: (t: string) => ({
          width: t.length * 10,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }),
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        }),
        font: '',
        fillStyle: '',
        textBaseline: 'alphabetic',
      } as unknown as CanvasRenderingContext2D
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        value: () => ctx2d,
      })

      const domSdf = await DomSdf.create({} as WebGPURenderer, root, {
        observe: false,
        atlasMode: 'cpu',
        cpuWorker: false,
        includeRootBackground: false,
      })
      const textMesh = domSdf.children[0] as Mesh
      const initialGeometry = textMesh.geometry as InstancedBufferGeometry
      const initialGlyphs = domSdf.stats.glyphs
      expect(initialGeometry.instanceCount).toBe(initialGlyphs)

      // Shrink by 1 glyph via textContent -> updates geometry in-place (no createGlyphGeometry).
      dirtyBlock.textContent = 'LBL_07_A'
      await domSdf.rebuild()
      expect(textMesh.geometry).toBe(initialGeometry)
      expect(initialGeometry.instanceCount).toBe(initialGlyphs - 1)

      // Same-length edit via textContent -> updates geometry in-place.
      dirtyBlock.textContent = 'LBL_07_B'
      await domSdf.rebuild()
      expect(textMesh.geometry).toBe(initialGeometry)
      expect(initialGeometry.instanceCount).toBe(initialGlyphs - 1)

      // Grow back to initial capacity via textContent -> updates geometry in-place.
      dirtyBlock.textContent = 'LBL_07_BA'
      await domSdf.rebuild()
      expect(textMesh.geometry).toBe(initialGeometry)
      expect(initialGeometry.instanceCount).toBe(initialGlyphs)

      domSdf.dispose()
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('handles incremental multi-paragraph in-flow edits across same-height, Y-shifted (+1 line), auto-height, and fallback cases', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.para { font: 16px TestParaFont; color: rgb(220, 230, 240); }'
      const blockCount = 8
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) => `<p class="para" data-sdf-block>PARA_${i}_TEXT</p>`,
      ).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      let rootBox: Box = { left: 0, top: 0, width: 300, height: 400 }
      const boxes: Box[] = Array.from({ length: blockCount }, (_, i) => ({
        left: 0,
        top: i * 32,
        width: 240,
        height: 24,
      }))
      vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() => domRect(rootBox))
      const rectSpies = blocks.map((b, i) =>
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() => domRect(boxes[i]!)),
      )

      const rangeReadBlocks: number[] = []
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            rangeReadBlocks.push(idx)
            const box = boxes[idx]!
            if (box.height > 24 && container.data.includes(' ')) {
              const parts = container.data.split(' ')
              return [
                domRect({ left: box.left, top: box.top, width: parts[0]!.length * 10, height: 24 }),
                domRect({
                  left: box.left,
                  top: box.top + 24,
                  width: parts[1]!.length * 10,
                  height: 24,
                }),
              ]
            }
            return [
              domRect({
                left: box.left,
                top: box.top,
                width: container.data.length * 10,
                height: 24,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))

      // 1. Same-height edit in paragraph 1: rigid, 0 range reads for unchanged paragraphs, pointer reuse.
      ;(blocks[1]!.firstChild as Text).data = 'PARA_1_EDIT'
      rangeReadBlocks.length = 0
      const snapSame = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap0))
      expect(isIncrementalSnapshot(snapSame)).toBe(true)
      expect(rangeReadBlocks).toEqual([1])
      expect(snapSame).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      const p2Start0 = snap0.glyphs.findIndex((g) => g.block === 2)
      const p2StartSame = snapSame.glyphs.findIndex((g) => g.block === 2)
      expect(snapSame.glyphs[p2StartSame]).toBe(snap0.glyphs[p2Start0])

      // 2. +1 line edit (+24px) in paragraph 1 with fixed-height root: paragraphs 2..7 shift down rigidly.
      ;(blocks[1]!.firstChild as Text).data = 'PARA_1_LINE1 PARA_1_LINE2'
      boxes[1] = { left: 0, top: 32, width: 240, height: 48 }
      for (let i = 2; i < blockCount; i++) {
        boxes[i] = { left: 0, top: i * 32 + 24, width: 240, height: 24 }
      }
      rangeReadBlocks.length = 0
      const snapGrow = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapSame),
      )
      expect(isIncrementalSnapshot(snapGrow)).toBe(true)
      expect(rangeReadBlocks).toEqual([1])
      expect(snapGrow).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      // Paragraph 0 above dirty paragraph keeps exact glyph object identity.
      for (let k = 0; k < snapSame.glyphs.findIndex((g) => g.block === 1); k++) {
        expect(snapGrow.glyphs[k]).toBe(snapSame.glyphs[k])
      }
      // Subsequent full collectDomSnapshot hits cachedBlockTemplates updated for shifted blocks!
      rangeReadBlocks.length = 0
      expect(withImmutableCapture(() => collectDomSnapshot(root, opts))).toEqual(snapGrow)
      expect(rangeReadBlocks).toEqual([])

      // 3. Auto-height root growth (+24px on root and +24px on subsequent siblings).
      ;(blocks[1]!.firstChild as Text).data = 'PARA_1_SHORT'
      rootBox = { left: 0, top: 0, width: 300, height: 376 }
      boxes[1] = { left: 0, top: 32, width: 240, height: 24 }
      for (let i = 2; i < blockCount; i++) {
        boxes[i] = { left: 0, top: i * 32, width: 240, height: 24 }
      }
      rangeReadBlocks.length = 0
      const snapShrinkAuto = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapGrow),
      )
      expect(isIncrementalSnapshot(snapShrinkAuto)).toBe(true)
      expect(rangeReadBlocks).toEqual([1])
      expect(snapShrinkAuto).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      // 4. Margin-collapse mismatch (sibling shifts by 12px instead of 24px) falls back cleanly.
      ;(blocks[1]!.firstChild as Text).data = 'PARA_1_LINE1 PARA_1_LINE2'
      boxes[1] = { left: 0, top: 32, width: 240, height: 48 }
      for (let i = 2; i < blockCount; i++) {
        boxes[i] = { left: 0, top: i * 32 + 12, width: 240, height: 24 }
      }
      const snapMarginFallback = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapShrinkAuto),
      )
      expect(isIncrementalSnapshot(snapMarginFallback)).toBe(false)
      expect(snapMarginFallback).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      // 5. Horizontal display: block skips clean-sibling getBoundingClientRect when dRootH === 0
      // and dirty boxes keep their size; non-block flex layout measures clean siblings and falls back.
      root.style.display = 'block'
      const base5Block = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      const sibRectSpy = rectSpies[3]!
      sibRectSpy.mockClear()
      ;(blocks[1]!.firstChild as Text).data = 'PARA_1_SAME'
      const snapSkipCleanSib = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, base5Block),
      )
      expect(isIncrementalSnapshot(snapSkipCleanSib)).toBe(true)
      expect(sibRectSpy).not.toHaveBeenCalled()
      expect(snapSkipCleanSib).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      root.style.display = 'flex'
      const base5 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      ;(blocks[1]!.firstChild as Text).data = 'PARA_1_WRAP'
      boxes[3] = { left: 0, top: boxes[3]!.top, width: 180, height: 24 }
      const snapWrapFallback = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, base5),
      )
      expect(isIncrementalSnapshot(snapWrapFallback)).toBe(false)
      expect(snapWrapFallback).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('handles white-space: pre-line 0-width newline clientRects in runFastTextNode with exact slow-path parity', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      const root = document.body.appendChild(document.createElement('div'))
      root.dataset['sdfBlock'] = ''
      root.style.cssText =
        'font: 16px TestPreLineFont; color: rgb(255, 255, 255); white-space: pre-line; width: 400px;'
      root.innerHTML = 'Hey you\n\nHi all!'
      const textNode = root.firstChild as Text
      setBox(root, { left: 0, top: 0, width: 400, height: 100 })

      let slowRangeReads = 0
      let useClientRects = true
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            slowRangeReads++
            const container = range.startContainer as Text
            const block = container.parentElement!.closest<HTMLElement>('[data-sdf-block]')!
            if (block.children.length === 0) {
              const s = container.data
              const before = s.slice(0, range.startOffset)
              const nlCount = (before.match(/\n/g) ?? []).length
              const lastNl = before.lastIndexOf('\n')
              const col = lastNl === -1 ? range.startOffset : range.startOffset - lastNl - 1
              return domRect({
                left: col * 10,
                top: nlCount * 24,
                width: (range.endOffset - range.startOffset) * 10,
                height: 20,
              })
            }
            const span = container.parentElement!
            const idx = Array.from(block.children).indexOf(span)
            const before = container.data.slice(0, range.startOffset)
            const hasNl = before.includes('\n')
            const col = hasNl ? range.startOffset - before.lastIndexOf('\n') - 1 : range.startOffset
            return domRect({
              left: idx === 0 ? col * 10 : hasNl ? col * 10 : 10 + col * 10,
              top: idx === 0 ? 0 : hasNl ? 24 : 0,
              width: (range.endOffset - range.startOffset) * 10,
              height: 20,
            })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          get() {
            if (!useClientRects) return undefined
            return () => {
              const container = range.startContainer as Text
              const block = container.parentElement!.closest<HTMLElement>('[data-sdf-block]')!
              if (block.children.length === 0) {
                if (container.data === 'Hey you\n\nHi all!') {
                  return [
                    domRect({ left: 0, top: 0, width: 70, height: 20 }),
                    domRect({ left: 70, top: 0, width: 0, height: 20 }),
                    domRect({ left: 0, top: 24, width: 0, height: 20 }),
                    domRect({ left: 0, top: 48, width: 70, height: 20 }),
                  ]
                }
                return [
                  domRect({ left: 0, top: 0, width: 0, height: 20 }),
                  domRect({ left: 0, top: 24, width: 50, height: 20 }),
                  domRect({ left: 50, top: 24, width: 0, height: 20 }),
                ]
              }
              const span = container.parentElement!
              const idx = Array.from(block.children).indexOf(span)
              if (idx === 0) return [domRect({ left: 0, top: 0, width: 10, height: 20 })]
              return [
                domRect({ left: 10, top: 0, width: 0, height: 20 }),
                domRect({ left: 0, top: 24, width: 10, height: 20 }),
              ]
            }
          },
        })
        return range
      })

      const slowRoot = document.body.appendChild(document.createElement('div'))
      slowRoot.dataset['sdfBlock'] = ''
      slowRoot.style.cssText = root.style.cssText
      setBox(slowRoot, { left: 0, top: 0, width: 400, height: 100 })

      // 1. Multi-newline pre-line ('Hey you\n\nHi all!'): runs fast path (0 slow range reads) and matches slow path.
      slowRangeReads = 0
      useClientRects = true
      const fastSnap = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(0)

      slowRoot.innerHTML = 'Hey you\n\nHi all!'
      useClientRects = false
      const slowSnap = withImmutableCapture(() =>
        collectDomSnapshot(slowRoot, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(12)
      expect(fastSnap.glyphs).toEqual(slowSnap.glyphs)
      expect(fastSnap.blocks).toEqual(slowSnap.blocks)
      expect(fastSnap.lineCount).toBe(slowSnap.lineCount)

      // 2. Leading + trailing newline in pre-line ('\nAlpha\n').
      textNode.data = '\nAlpha\n'
      slowRangeReads = 0
      useClientRects = true
      const fastLeadTrail = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(0)
      slowRoot.innerHTML = '\nAlpha\n'
      useClientRects = false
      const slowLeadTrail = withImmutableCapture(() =>
        collectDomSnapshot(slowRoot, { includeRootBackground: false }),
      )
      expect(fastLeadTrail.glyphs).toEqual(slowLeadTrail.glyphs)
      expect(fastLeadTrail.blocks).toEqual(slowLeadTrail.blocks)

      // 3. Inline <span>A</span><span>\nB</span> under pre-line: no phantom leading space on 'B'.
      root.innerHTML =
        '<span style="white-space: pre-line">A</span><span style="white-space: pre-line">\nB</span>'
      slowRangeReads = 0
      useClientRects = true
      const fastInline = withImmutableCapture(() =>
        collectDomSnapshot(root, { includeRootBackground: false }),
      )
      expect(slowRangeReads).toBe(0)
      slowRoot.innerHTML =
        '<span style="white-space: pre-line">A</span><span style="white-space: pre-line">\nB</span>'
      useClientRects = false
      const slowInline = withImmutableCapture(() =>
        collectDomSnapshot(slowRoot, { includeRootBackground: false }),
      )
      expect(fastInline.glyphs).toEqual(slowInline.glyphs)
      expect(fastInline.blocks).toEqual(slowInline.blocks)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('keeps long lines on runFastTextNode when layout sizes the text one common factor off the canvas', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      // The canvas measures 10 px a character. The layout below sets every line `lineFactor`
      // times as wide and every glyph at `glyphFactor` times its canvas position.
      let layout: {
        readonly lines: readonly string[]
        readonly lineFactor: number
        readonly glyphFactor: number
        readonly clientRects: boolean
      }
      let rangeReads = 0
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            rangeReads++
            let line = 0
            let column = range.startOffset
            while (line < layout.lines.length - 1 && column > layout.lines[line]!.length) {
              column -= layout.lines[line++]!.length + 1
            }
            return domRect({
              left: column * 10 * layout.glyphFactor,
              top: line * 20,
              width: (range.endOffset - range.startOffset) * 10 * layout.glyphFactor,
              height: 16,
            })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          get() {
            if (!layout.clientRects) return undefined
            return () =>
              layout.lines.map((text, line) =>
                domRect({
                  left: 0,
                  top: line * 20,
                  width: text.length * 10 * layout.lineFactor,
                  height: 16,
                }),
              )
          },
        })
        return range
      })
      const capture = (
        lines: readonly string[],
        lineFactor: number,
        glyphFactor = lineFactor,
        clientRects = true,
      ) => {
        const root = document.body.appendChild(document.createElement('div'))
        root.dataset['sdfBlock'] = ''
        root.style.cssText = 'font: 11px TestWidthScaleFont; color: rgb(255, 255, 255);'
        root.textContent = lines.join(' ')
        setBox(root, { left: 0, top: 0, width: 1400, height: 100 })
        layout = { lines, lineFactor, glyphFactor, clientRects }
        rangeReads = 0
        const snap = collectDomSnapshot(root, { includeRootBackground: false })
        return { glyphs: snap.glyphs, reads: rangeReads }
      }
      /** `count` words of two to nine letters. */
      const words = (count: number, seed: number): string =>
        Array.from({ length: count }, (_, i) =>
          'abcdefghi'.slice(0, 2 + ((i * 7 + seed) % 8)),
        ).join(' ')
      const paragraph = [words(20, 1), words(20, 3), words(5, 5)]
      const glyphCount = paragraph.join('').replaceAll(' ', '').length
      const firstLineEnd = (paragraph[0]!.length - 1) * 10
      expect(firstLineEnd).toBeGreaterThan(1000)
      // A word's last advance, and the decoration width kept from it, is the scaled canvas one
      // on the fast path and the canvas one on the Range path: 0.005 px apart here.
      const placement = (glyphs: readonly DomLayoutSnapshot['glyphs'][number][]) =>
        glyphs.map((glyph) => ({
          ...glyph,
          originX: 0,
          advance: 0,
          ...(glyph.decorationWidth === undefined ? {} : { decorationWidth: 0 }),
        }))
      const expectSamePlaces = (
        fast: ReturnType<typeof capture>,
        slow: ReturnType<typeof capture>,
      ): void => {
        expect(fast.glyphs).toHaveLength(glyphCount)
        expect(placement(fast.glyphs)).toEqual(placement(slow.glyphs))
        for (let i = 0; i < glyphCount; i++) {
          expect(fast.glyphs[i]!.originX).toBeCloseTo(slow.glyphs[i]!.originX, 6)
          expect(fast.glyphs[i]!.advance).toBeCloseTo(slow.glyphs[i]!.advance, 1)
        }
      }

      // 11 px text laid out 0.05 % narrower (one 26.6 unit of a 30.9 px device size): 0.6 px a
      // line, over the 0.25 px a line may miss by. One glyph is read to confirm the factor.
      const narrow = capture(paragraph, 0.9995)
      expect(narrow.reads).toBe(1)
      const narrowRange = capture(paragraph, 0.9995, 0.9995, false)
      expect(narrowRange.reads).toBe(glyphCount)
      expectSamePlaces(narrow, narrowRange)
      const lastOfFirstLine = paragraph[0]!.replaceAll(' ', '').length - 1
      expect(narrow.glyphs[lastOfFirstLine]!.originX).toBeCloseTo(firstLineEnd * 0.9995, 6)

      // Wider than the canvas, as a fractional size the canvas rounds down gives.
      const wide = capture(paragraph, 1.0005)
      expect(wide.reads).toBe(1)
      expectSamePlaces(wide, capture(paragraph, 1.0005, 1.0005, false))

      // One long line is enough: the glyph read stands for the lines that would agree.
      const single = capture([paragraph[0]!], 0.9995)
      expect(single.reads).toBe(1)
      expect(single.glyphs[lastOfFirstLine]!.originX).toBeCloseTo(firstLineEnd * 0.9995, 6)

      // Where layout and canvas agree nothing is read and nothing is scaled.
      const exact = capture(paragraph, 1)
      expect(exact.reads).toBe(0)
      expect(exact.glyphs[lastOfFirstLine]!.originX).toBe(firstLineEnd)

      // Narrower lines whose glyphs are not scaled are not a common factor: the Range path.
      const offset = capture(paragraph, 0.9995, 1)
      expect(offset.reads).toBeGreaterThanOrEqual(glyphCount)
      expect(offset.glyphs[lastOfFirstLine]!.originX).toBe(firstLineEnd)

      // 0.3 % is more than a font-size step explains at 11 px: the Range path.
      const far = capture(paragraph, 0.997)
      expect(far.reads).toBeGreaterThanOrEqual(glyphCount)
      expect(far.glyphs[lastOfFirstLine]!.originX).toBeCloseTo(firstLineEnd * 0.997, 6)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('emits exact incremental patch metadata, wires DomSdf updateIncrementalGlyphContent, and accelerates MO dirty-hint fast paths safely', async () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.style.cssText = 'position: fixed; left: 0px; top: 0px; width: 400px; height: 200px;'
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.hud { font: 16px TestPatchFont; color: rgb(240, 240, 240); }'
      const blockCount = 12
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) =>
          `<div class="hud" data-sdf-block style="position: absolute; left: ${(i % 4) * 80}px; top: ${Math.floor(i / 4) * 30}px">LBL_${String(i).padStart(2, '0')}_AB</div>`,
      ).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      const rootRectSpy = vi
        .spyOn(root, 'getBoundingClientRect')
        .mockImplementation(() => domRect({ left: 0, top: 0, width: 400, height: 200 }))
      const blockRectCalls = new Array<number>(blockCount).fill(0)
      blocks.forEach((b, i) => {
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() => {
          blockRectCalls[i]!++
          return domRect({
            left: (i % 4) * 80,
            top: Math.floor(i / 4) * 30,
            width: b.style.position === 'static' ? 200 : Math.max(20, b.textContent.length * 10),
            height: 20,
          })
        })
      })
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const container = range.startContainer as Text
            const block = container.parentElement!
            const idx = blocks.indexOf(block)
            return [
              domRect({
                left: (idx % 4) * 80,
                top: Math.floor(idx / 4) * 30,
                width: container.data.length * 10,
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      expect(getIncrementalPatch(snap0)).toBeNull()

      // 1. Dirty-hint fast path on fixed invariant root: skips root.getBoundingClientRect() AND clean blocks!
      const dirtyIdx = 5
      const dirtyText = blocks[dirtyIdx]!.firstChild as Text
      const cleanAttrSpy = vi.spyOn(blocks[0]!, 'getAttribute')
      dirtyText.data = 'LBL_05_BA'
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      cleanAttrSpy.mockClear()

      const snapHintSame = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap0, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapHintSame)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(cleanAttrSpy).not.toHaveBeenCalled()
      expect(blockRectCalls[dirtyIdx]).toBe(1)
      expect(blockRectCalls.filter((c, i) => i !== dirtyIdx && c > 0)).toEqual([])
      expect(snapHintSame).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      const patchSame = getIncrementalPatch(snapHintSame)!
      expect(patchSame).not.toBeNull()
      expect(patchMatchesPrevSnapshot(patchSame, snap0)).toBe(true)
      expect(patchMatchesPrevSnapshot(patchSame, snapHintSame)).toBe(false)
      expect(patchSame.dirtyOldEnd - patchSame.dirtyStart).toBe('LBL_05_AB'.length)
      expect(patchSame.dirtyNewEnd - patchSame.dirtyStart).toBe('LBL_05_BA'.length)
      expect(patchSame.prevCount).toBe(snap0.glyphs.length)
      expect(patchSame.newCount).toBe(snapHintSame.glyphs.length)
      expect(patchSame.constZ).toBe(1)
      expect(patchSame.minZ).toBe(1)
      expect(patchSame.maxZ).toBe(1)
      expect(patchSame.maxSequence).toBe(8)
      expect(patchSame.needsRequestRebuild).toBe(false)
      cleanAttrSpy.mockRestore()

      // Distant changes have an unchanged middle. Hints can arrive out of order.
      const head = blocks[0]!
      const second = blocks[1]!
      const tail = blocks[11]!
      // Supersede a Windfoil edit after it writes colors but before its snapshot commits.
      // The following sparse edit must restore the gap from the committed snapshot.
      const analytic = await DomSdf.create(
        {
          init: () => Promise.resolve(),
          backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
            has: () => false,
            destroyAttribute: vi.fn(),
          }),
          info: { destroyAttribute: vi.fn() },
        } as unknown as WebGPURenderer,
        root,
        {
          ...opts,
          observe: false,
          tone: false,
          textBackend: 'windfoil',
          windfoil: {
            outlineProvider: () => ({
              unitsPerEm: 32,
              ascent: 32,
              descent: 0,
              bbox: [0, 0, 16, 32] as const,
              quadratics: [
                0, 0, 8, 0, 16, 0, 16, 0, 16, 16, 16, 32, 16, 32, 8, 32, 0, 32, 0, 32, 0, 16, 0, 0,
              ],
            }),
          },
        },
      )
      const paints = [head, blocks[dirtyIdx]!, tail]
      const styles = paints.map((el) => el.getAttribute('style')!)
      try {
        const green = () =>
          (analytic.getObjectByName('ultra-text text') as Mesh).geometry.getAttribute('sdfColor')
            .array[patchSame.dirtyStart * 4 + 1]
        const original = green()
        for (const changeEnds of [true, false]) {
          paints[1]!.style.color = 'red'
          const firstPaint = analytic.rebuild()
          for (let i = 0; i < 100 && green() === original; i++) await Promise.resolve()
          expect(green()).toBe(0)
          paints[1]!.setAttribute('style', styles[1]!)
          if (changeEnds) {
            head.style.color = 'green'
            tail.style.color = 'green'
          }
          const nextPaint = analytic.rebuild()
          await expect(firstPaint).rejects.toMatchObject({ name: 'AbortError' })
          await nextPaint
          expect(green()).toBe(original)
        }
      } finally {
        analytic.dispose()
        paints.forEach((el, i) => el.setAttribute('style', styles[i]!))
      }

      const hints = new Set([tail, head, second])
      const capture = (prev: DomLayoutSnapshot) =>
        withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, prev, hints))
      head.textContent = 'LBL_00_BA'
      second.textContent = 'LBL_01_BA'
      tail.textContent = 'LBL_11_BA'
      const sparse = capture(snapHintSame)
      expect(getIncrementalPatch(sparse)?.dirtyRanges).toEqual([0, 18, 99, 108])
      expect(sparse.glyphs[40]).toBe(snapHintSame.glyphs[40])
      expect(sparse.glyphs).toEqual(
        withImmutableCapture(() => collectDomSnapshot(root, opts)).glyphs,
      )

      const oldStyles = [head.getAttribute('style')!, tail.getAttribute('style')!]
      head.style.color = 'red'
      tail.style.color = 'green'
      const paint = capture(sparse)
      expect(getIncrementalPatch(paint)).toMatchObject({
        colorOnly: true,
        dirtyRanges: [0, 9, 99, 108],
      })
      expect(paint.glyphs).toEqual(
        withImmutableCapture(() => collectDomSnapshot(root, opts)).glyphs,
      )

      // Opposing length changes retain total count, but still move the middle glyphs.
      head.textContent = 'LBL_00_B'
      tail.textContent = 'LBL_11_BAA'
      const shifted = capture(paint)
      expect(getIncrementalPatch(shifted)).toMatchObject({
        dirtyStart: 0,
        dirtyOldEnd: 108,
        dirtyNewEnd: 108,
      })
      expect(getIncrementalPatch(shifted)?.dirtyRanges).toBeUndefined()
      expect(shifted.glyphs).toEqual(
        withImmutableCapture(() => collectDomSnapshot(root, opts)).glyphs,
      )
      head.setAttribute('style', oldStyles[0]!)
      tail.setAttribute('style', oldStyles[1]!)
      head.textContent = 'LBL_00_AB'
      second.textContent = 'LBL_01_AB'
      tail.textContent = 'LBL_11_AB'

      // 2. Shrink (delta < 0) and grow (delta > 0) emit exact patch bounds and maxSequence.
      dirtyText.data = '05'
      const snapShrink = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapHintSame, new Set([dirtyText])),
      )
      const patchShrink = getIncrementalPatch(snapShrink)!
      expect(patchShrink.dirtyNewEnd - patchShrink.dirtyOldEnd).toBe(-7)
      expect(patchShrink.newCount).toBe(snapHintSame.glyphs.length - 7)
      expect(patchShrink.maxSequence).toBe(8)
      expect(patchShrink.needsRequestRebuild).toBe(false)

      dirtyText.data = 'LBL_05_LONGER_Q'
      const snapGrowNew = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapShrink, new Set([dirtyText])),
      )
      const patchGrowNew = getIncrementalPatch(snapGrowNew)!
      expect(patchGrowNew.dirtyNewEnd - patchGrowNew.dirtyOldEnd).toBe(13)
      expect(patchGrowNew.maxSequence).toBe(14)
      expect(patchGrowNew.needsRequestRebuild).toBe(true)

      // 3. Valid block Element hints skip root.getBoundingClientRect(), while unknown nodes fall back cleanly.
      dirtyText.data = 'LBL_05_BK'
      rootRectSpy.mockClear()
      const snapBlockHint = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapGrowNew, new Set([blocks[dirtyIdx]!])),
      )
      expect(isIncrementalSnapshot(snapBlockHint)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(snapBlockHint).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      dirtyText.data = 'LBL_05_AB'
      rootRectSpy.mockClear()
      const unknownHint = document.createElement('div')
      const snapInvalidHint = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapBlockHint, new Set([unknownHint])),
      )
      expect(isIncrementalSnapshot(snapInvalidHint)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)
      const freshAfterInvalid = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapInvalidHint.glyphs).toEqual(freshAfterInvalid.glyphs)
      expect(snapInvalidHint.blocks).toEqual(freshAfterInvalid.blocks)
      expect(snapInvalidHint.lineCount).toBe(freshAfterInvalid.lineCount)

      // 4. Non-invariant root (position: static) MUST still call root.getBoundingClientRect() even with dirtyHints.
      root.style.position = 'static'
      const baseStatic = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      dirtyText.data = 'LBL_05_BA'
      rootRectSpy.mockClear()
      const snapStaticHint = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, baseStatic, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapStaticHint)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)
      root.style.position = 'fixed'

      // 5. In-flow dirty block with dirtyHints checks root & siblings and stays exact.
      blocks[2]!.style.position = 'static'
      const baseInFlow = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      ;(blocks[2]!.firstChild as Text).data = 'IN_FLOW_HINT'
      rootRectSpy.mockClear()
      const snapInFlowHint = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, baseInFlow, new Set([blocks[2]!.firstChild!])),
      )
      expect(isIncrementalSnapshot(snapInFlowHint)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)
      expect(snapInFlowHint).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      blocks[2]!.style.position = 'absolute'

      // 6. Single-Text <style> length change (same cssRules.length) invalidates stylesheetSignature cleanly.
      const baseBeforeStyle = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )
      dirtyText.data = 'LBL_05_AB'
      styleEl.textContent = '.hud { font: 16px TestPatchFont; color: rgb(240, 240, 240); /*x*/ }'
      const snapStyleInvalidated = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, baseBeforeStyle, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapStyleInvalidated)).toBe(false)

      // The page's language can change the glyphs of blocks that no hint names: read them all again.
      const baseLanguage = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )
      const captureHinted = () =>
        withImmutableCapture(() =>
          collectDomSnapshotIncremental(root, opts, baseLanguage, new Set([dirtyText])),
        )
      dirtyText.data = 'LBL_05_BA'
      document.documentElement.lang = 'ja'
      expect(isIncrementalSnapshot(captureHinted())).toBe(false)
      document.documentElement.removeAttribute('lang')
      expect(isIncrementalSnapshot(captureHinted())).toBe(true)
      dirtyText.data = 'LBL_05_AB'

      // 7. End-to-end DomSdf with observe: true wires #mo dirty hints, updateIncrementalGlyphContent, and atlas reuse.
      let moCallback: MutationCallback | undefined
      let roCallback: ResizeObserverCallback | undefined
      class MockMutationObserver {
        observe = vi.fn()
        disconnect = vi.fn()
        takeRecords = vi.fn(() => [] as MutationRecord[])
        constructor(cb: MutationCallback) {
          moCallback = cb
        }
      }
      class MockResizeObserver {
        observe = vi.fn()
        unobserve = vi.fn()
        disconnect = vi.fn()
        constructor(cb: ResizeObserverCallback) {
          roCallback = cb
        }
      }
      vi.stubGlobal('MutationObserver', MockMutationObserver)
      vi.stubGlobal('ResizeObserver', MockResizeObserver)

      const ctx2d = {
        clearRect: vi.fn(),
        fillRect: vi.fn(),
        fillText: vi.fn(),
        measureText: (t: string) => ({
          width: t.length * 10,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }),
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        }),
        font: '',
        fillStyle: '',
        textBaseline: 'alphabetic',
      } as unknown as CanvasRenderingContext2D
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        value: () => ctx2d,
      })

      const incSpy = vi.spyOn(glyphGeometryModule, 'updateIncrementalGlyphContent')
      const domSdf = await DomSdf.create({} as WebGPURenderer, root, {
        observe: true,
        atlasMode: 'cpu',
        cpuWorker: false,
        includeRootBackground: false,
      })
      const initialAtlasTex = domSdf.atlasTexture
      const textMesh = domSdf.children[0] as Mesh
      const geom = textMesh.geometry as InstancedBufferGeometry

      // characterData MO hint -> skips root.getBoundingClientRect() & uses updateIncrementalGlyphContent (delta < 0, then delta === 0)!
      dirtyText.data = '05_A'
      rootRectSpy.mockClear()
      incSpy.mockClear()
      moCallback?.(
        [{ type: 'characterData', target: dirtyText } as unknown as MutationRecord],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(incSpy).toHaveBeenCalledTimes(1)
      expect(domSdf.atlasTexture).toBe(initialAtlasTex)

      dirtyText.data = '05_B'
      rootRectSpy.mockClear()
      incSpy.mockClear()
      moCallback?.(
        [{ type: 'characterData', target: dirtyText } as unknown as MutationRecord],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(incSpy).toHaveBeenCalledTimes(1)
      expect(domSdf.atlasTexture).toBe(initialAtlasTex)

      // Exact buffer parity against a fresh DomSdf.create() after incremental shrink + same-length edits.
      const freshSdf = await DomSdf.create({} as WebGPURenderer, root, {
        observe: false,
        atlasMode: 'cpu',
        cpuWorker: false,
        includeRootBackground: false,
      })
      const freshGeom = (freshSdf.children[0] as Mesh).geometry as InstancedBufferGeometry
      expect(geom.instanceCount).toBe(freshGeom.instanceCount)
      const count = geom.instanceCount
      expect(
        Array.from(geom.getAttribute('sdfRect').array as Float32Array).slice(0, count * 4),
      ).toEqual(
        Array.from(freshGeom.getAttribute('sdfRect').array as Float32Array).slice(0, count * 4),
      )
      expect(
        Array.from(geom.getAttribute('sdfColor').array as Uint8Array).slice(0, count * 4),
      ).toEqual(
        Array.from(freshGeom.getAttribute('sdfColor').array as Uint8Array).slice(0, count * 4),
      )
      freshSdf.dispose()

      // childList / ResizeObserver invalidates dirty hints -> falls back to calling root.getBoundingClientRect().
      dirtyText.data = '05_A'
      rootRectSpy.mockClear()
      moCallback?.(
        [{ type: 'characterData', target: dirtyText } as unknown as MutationRecord],
        {} as MutationObserver,
      )
      roCallback?.([], {} as ResizeObserver)
      await domSdf.rebuild()
      expect(rootRectSpy).toHaveBeenCalled()

      // New unseen glyph ('Z') triggers atlas rebuild/append cleanly.
      dirtyText.data = '05_Z'
      await domSdf.rebuild()
      expect(domSdf.stats.glyphs).toBe(geom.instanceCount)

      incSpy.mockRestore()
      domSdf.dispose()
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('skips root.getBoundingClientRect on invariant fixed/absolute roots without hints and enforces rootParentMeta, transform, dpr, and forceRootRect guards', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })
    let dpr = 1
    Object.defineProperty(window, 'devicePixelRatio', {
      configurable: true,
      get: () => dpr,
    })

    try {
      const parent = document.body.appendChild(document.createElement('div'))
      parent.style.cssText = 'position: fixed; left: 0px; top: 0px; width: 500px; height: 300px;'
      const root = parent.appendChild(document.createElement('section'))
      root.style.cssText = 'position: absolute; left: 10px; top: 20px; width: 400px; height: 200px;'
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.hud-inv { font: 16px TestInvFont; color: rgb(240, 240, 240); }'
      const blockCount = 10
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) =>
          `<div class="hud-inv" data-sdf-block style="position: absolute; left: ${(i % 4) * 80}px; top: ${Math.floor(i / 4) * 30}px">INV_${String(i).padStart(2, '0')}_AB</div>`,
      ).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      const rootRectSpy = vi
        .spyOn(root, 'getBoundingClientRect')
        .mockImplementation(() => domRect({ left: 10, top: 20, width: 400, height: 200 }))
      blocks.forEach((b, i) => {
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() =>
          domRect({
            left: 10 + (i % 4) * 80,
            top: 20 + Math.floor(i / 4) * 30,
            width: b.textContent.length * 10,
            height: 20,
          }),
        )
      })
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return [
              domRect({
                left: 10 + (idx % 4) * 80,
                top: 20 + Math.floor(idx / 4) * 30,
                width: container.data.length * 10,
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      const dirtyText = blocks[4]!.firstChild as Text

      // 1. observe: false (dirtyHints == null) on invariant absolute root inside fixed parent skips root.getBoundingClientRect().
      dirtyText.data = 'INV_04_BA'
      rootRectSpy.mockClear()
      const snapNoHint = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap0, null),
      )
      expect(isIncrementalSnapshot(snapNoHint)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(snapNoHint).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      // 2. Parent class/style/attr change forces root.getBoundingClientRect() via rootParentInvariant = false.
      dirtyText.data = 'INV_04_CD'
      parent.className = 'moved'
      rootRectSpy.mockClear()
      const snapParentClass = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapNoHint, null),
      )
      expect(isIncrementalSnapshot(snapParentClass)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)
      parent.className = ''

      // Re-baseline after parent class restored; forceRootRect: true forces root.getBoundingClientRect().
      const snapCleanParent = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )
      dirtyText.data = 'INV_04_EF'
      rootRectSpy.mockClear()
      const snapForceRect = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapCleanParent, new Set([dirtyText]), true),
      )
      expect(isIncrementalSnapshot(snapForceRect)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)

      // 3. Root transform !== 'none' makes root non-invariant -> calls root.getBoundingClientRect().
      root.style.transform = 'translateX(5px)'
      const snapTransformedRoot = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )
      dirtyText.data = 'INV_04_GH'
      rootRectSpy.mockClear()
      const snapAfterTransformed = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapTransformedRoot, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapAfterTransformed)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)
      root.style.transform = ''

      // 4. Parent transform !== 'none' makes absolute root non-invariant -> calls root.getBoundingClientRect().
      parent.style.transform = 'scale(1)'
      const snapTransformedParent = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )
      dirtyText.data = 'INV_04_IJ'
      rootRectSpy.mockClear()
      const snapAfterTransformedParent = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapTransformedParent, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapAfterTransformedParent)).toBe(true)
      expect(rootRectSpy).toHaveBeenCalledTimes(1)
      parent.style.transform = ''

      // 5. devicePixelRatio change invalidates incremental capture cleanly.
      const snapBeforeDpr = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, null),
      )
      dpr = 2
      dirtyText.data = 'INV_04_KL'
      const snapDprChanged = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapBeforeDpr, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapDprChanged)).toBe(false)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
      if (originalDpr) Object.defineProperty(window, 'devicePixelRatio', originalDpr)
      else Reflect.deleteProperty(window, 'devicePixelRatio')
    }
  })

  it('runs zero-layout white-space: nowrap fast path with bit-exact parity, non-zero-delta fast copy, and clean fallbacks', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const measureText = (text: string) => {
      if (text === 'AV') return { width: 18 } // -2px kerning pair
      return { width: Array.from(text).length * 10 }
    }
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText,
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.style.cssText = 'position: fixed; left: 0px; top: 0px; width: 400px; height: 200px;'
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.nw { font: 16px TestNowrapFont; color: rgb(240, 240, 240); }'
      const blockCount = 10
      root.innerHTML = Array.from({ length: blockCount }, (_, i) => {
        const wStyle = i === 6 ? 'width: 150px; ' : ''
        return `<div class="nw" data-sdf-block style="position: absolute; ${wStyle}left: ${(i % 4) * 80}px; top: ${Math.floor(i / 4) * 30}px; white-space: nowrap;">NW_${String(i).padStart(2, '0')} AB</div>`
      }).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      const rootRectSpy = vi
        .spyOn(root, 'getBoundingClientRect')
        .mockImplementation(() => domRect({ left: 0, top: 0, width: 400, height: 200 }))

      const textLineWidth = (text: string): number => {
        let w = text.length * 10
        if (text.includes('AV')) {
          let idx = -1
          while ((idx = text.indexOf('AV', idx + 1)) !== -1) w -= 2
        }
        return w
      }
      const blockRectCalls = new Array<number>(blockCount).fill(0)
      blocks.forEach((b, i) => {
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() => {
          blockRectCalls[i]!++
          const fixedW = i === 6 ? 150 : Math.max(10, textLineWidth(b.textContent))
          return domRect({
            left: (i % 4) * 80,
            top: Math.floor(i / 4) * 30,
            width: fixedW,
            height: 20,
          })
        })
      })

      let rangeReads = 0
      const createRange = document.createRange.bind(document)
      const createRangeSpy = vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => {
            rangeReads++
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return domRect({
              left: (idx % 4) * 80 + range.startOffset * 10,
              top: Math.floor(idx / 4) * 30,
              width: Math.max(10, (range.endOffset - range.startOffset) * 10),
              height: 20,
            })
          },
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            rangeReads++
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return [
              domRect({
                left: (idx % 4) * 80,
                top: Math.floor(idx / 4) * 30,
                width: textLineWidth(container.data),
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      let hovered = false
      const realGetComputedStyle = window.getComputedStyle.bind(window)
      const computedStyleSpy = vi.spyOn(window, 'getComputedStyle').mockImplementation((target) => {
        const s = realGetComputedStyle(target)
        if (target === blocks[3]) {
          return new Proxy(s, {
            get(obj, prop) {
              if (prop === 'color' && hovered) return 'rgb(255, 0, 0)'
              const raw = Reflect.get(obj, prop, obj) as unknown
              return typeof raw === 'function'
                ? (raw as (...args: unknown[]) => unknown).bind(obj)
                : raw
            },
          })
        }
        return s
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))

      const dirtyAuto = blocks[3]!
      const dirtyFixed = blocks[6]!

      // 1. Same-length edit (delta === 0) with kerning pair ('AV') skips root/block/range/getComputedStyle!
      ;(dirtyAuto.firstChild as Text).data = 'AV_03 CD'
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      createRangeSpy.mockClear()
      rangeReads = 0
      computedStyleSpy.mockClear()
      const snapSame = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap0, new Set([dirtyAuto.firstChild!])),
      )
      expect(isIncrementalSnapshot(snapSame)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(blockRectCalls.every((c) => c === 0)).toBe(true)
      expect(createRangeSpy).not.toHaveBeenCalled()
      expect(rangeReads).toBe(0)
      expect(computedStyleSpy).not.toHaveBeenCalled()
      expect(snapSame).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      // 2. Shrink (delta < 0) on auto-width nowrap block: zero layout reads & untouched glyph identity preserved!
      ;(dirtyAuto.firstChild as Text).data = 'NW3'
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      createRangeSpy.mockClear()
      rangeReads = 0
      computedStyleSpy.mockClear()
      const snapShrink = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapSame, null),
      )
      expect(isIncrementalSnapshot(snapShrink)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(blockRectCalls.every((c) => c === 0)).toBe(true)
      expect(createRangeSpy).not.toHaveBeenCalled()
      expect(rangeReads).toBe(0)
      expect(computedStyleSpy).not.toHaveBeenCalled()
      const freshShrink = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapShrink.glyphs).toEqual(freshShrink.glyphs)
      expect(snapShrink.blocks).toEqual(freshShrink.blocks)
      expect(snapShrink.lineCount).toBe(freshShrink.lineCount)
      expect(snapShrink.width).toBe(freshShrink.width)
      expect(snapShrink.height).toBe(freshShrink.height)
      expect(snapShrink.rects).toEqual(freshShrink.rects)
      expect(snapShrink.requests).toBe(snapSame.requests)
      expect(snapShrink.atlasSignature).toBe(snapSame.atlasSignature)
      const shrinkDelta = snapShrink.glyphs.length - snapSame.glyphs.length
      expect(shrinkDelta).toBeLessThan(0)
      const b2End = snapSame.glyphs.findLastIndex((g) => g.block === 2) + 1
      expect(snapShrink.glyphs[0]).toBe(snapSame.glyphs[0])
      expect(snapShrink.glyphs[b2End - 1]).toBe(snapSame.glyphs[b2End - 1])
      const b4OldStart = snapSame.glyphs.findIndex((g) => g.block === 4)
      const b4ShrinkStart = snapShrink.glyphs.findIndex((g) => g.block === 4)
      expect(b4ShrinkStart).toBe(b4OldStart + shrinkDelta)
      expect(snapShrink.glyphs[b4ShrinkStart]).toBe(snapSame.glyphs[b4OldStart])

      // 3. Grow (delta > 0) on auto-width & fixed-width nowrap blocks: zero layout reads & exact parity!
      ;(dirtyAuto.firstChild as Text).data = 'NW_03_LONGER AV WORD'
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      createRangeSpy.mockClear()
      rangeReads = 0
      computedStyleSpy.mockClear()
      const snapGrow = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapShrink, new Set([dirtyAuto.firstChild!])),
      )
      expect(isIncrementalSnapshot(snapGrow)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(blockRectCalls.every((c) => c === 0)).toBe(true)
      expect(createRangeSpy).not.toHaveBeenCalled()
      expect(rangeReads).toBe(0)
      expect(computedStyleSpy).not.toHaveBeenCalled()
      expect(snapGrow).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))
      const b4GrowStart = snapGrow.glyphs.findIndex((g) => g.block === 4)
      expect(snapGrow.glyphs[b4GrowStart]).toBe(snapShrink.glyphs[b4ShrinkStart])

      // Fixed-width nowrap block grow keeps blockRelWidth (150px) while skipping layout reads.
      ;(dirtyFixed.firstChild as Text).data = 'FIXED_WIDTH_LONG_LABEL'
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      rangeReads = 0
      const snapFixedGrow = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapGrow, new Set([dirtyFixed.firstChild!])),
      )
      expect(isIncrementalSnapshot(snapFixedGrow)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(blockRectCalls.every((c) => c === 0)).toBe(true)
      expect(rangeReads).toBe(0)
      expect(snapFixedGrow).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      // 4. Clean fallbacks (empty, leading/trailing space, double space, non-ASCII, live style change):
      let prevSnap = snapFixedGrow
      for (const fallbackText of ['', ' LEAD', 'TRAIL ', 'A  B', 'hi🚀']) {
        ;(dirtyAuto.firstChild as Text).data = fallbackText
        blockRectCalls.fill(0)
        rangeReads = 0
        const nextSnap = withImmutableCapture(() =>
          collectDomSnapshotIncremental(root, opts, prevSnap, new Set([dirtyAuto.firstChild!])),
        )
        expect(isIncrementalSnapshot(nextSnap)).toBe(true)
        expect(blockRectCalls[3]).toBe(1)
        if (fallbackText.length > 0) expect(rangeReads).toBeGreaterThan(0)
        const freshFallback = withImmutableCapture(() => collectDomSnapshot(root, opts))
        expect(nextSnap.glyphs).toEqual(freshFallback.glyphs)
        expect(nextSnap.blocks).toEqual(freshFallback.blocks)
        expect(nextSnap.lineCount).toBe(freshFallback.lineCount)
        expect(nextSnap.width).toBe(freshFallback.width)
        expect(nextSnap.height).toBe(freshFallback.height)
        expect(nextSnap.rects).toEqual(freshFallback.rects)
        prevSnap = nextSnap
      }

      // Live style change on entry[20] falls back to full capture cleanly.
      ;(dirtyAuto.firstChild as Text).data = 'BACK_OK'
      hovered = true
      const snapHoverFallback = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, prevSnap, new Set([dirtyAuto.firstChild!])),
      )
      expect(isIncrementalSnapshot(snapHoverFallback)).toBe(false)
      expect(snapHoverFallback.glyphs.find((g) => g.block === 3)!.color[0]).toBe(1)
      computedStyleSpy.mockRestore()
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('accepts single-Text childList MO hints in DomSdf, rejects unsafe childList records, and restores #roDirty and the changed rows of an aborted rebuild', async () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalGetContext = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.style.cssText = 'position: fixed; left: 0px; top: 0px; width: 400px; height: 200px;'
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.mo-nw { font: 16px TestMoFont; color: rgb(240, 240, 240); }'
      const blockCount = 8
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) =>
          `<div class="mo-nw" data-sdf-block style="position: absolute; left: ${(i % 4) * 80}px; top: ${Math.floor(i / 4) * 30}px; white-space: nowrap;">MO_${String(i).padStart(2, '0')}_AB</div>`,
      ).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      const rootRectSpy = vi
        .spyOn(root, 'getBoundingClientRect')
        .mockImplementation(() => domRect({ left: 0, top: 0, width: 400, height: 200 }))
      const blockRectCalls = new Array<number>(blockCount).fill(0)
      blocks.forEach((b, i) => {
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() => {
          blockRectCalls[i]!++
          return domRect({
            left: (i % 4) * 80,
            top: Math.floor(i / 4) * 30,
            width: Math.max(10, b.textContent.length * 10),
            height: 20,
          })
        })
      })
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return [
              domRect({
                left: (idx % 4) * 80,
                top: Math.floor(idx / 4) * 30,
                width: container.data.length * 10,
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      let moCallback: MutationCallback | undefined
      let roCallback: ResizeObserverCallback | undefined
      class MockMutationObserver {
        observe = vi.fn()
        disconnect = vi.fn()
        takeRecords = vi.fn(() => [] as MutationRecord[])
        constructor(cb: MutationCallback) {
          moCallback = cb
        }
      }
      class MockResizeObserver {
        observe = vi.fn()
        unobserve = vi.fn()
        disconnect = vi.fn()
        constructor(cb: ResizeObserverCallback) {
          roCallback = cb
        }
      }
      vi.stubGlobal('MutationObserver', MockMutationObserver)
      vi.stubGlobal('ResizeObserver', MockResizeObserver)

      const ctx2d = {
        clearRect: vi.fn(),
        fillRect: vi.fn(),
        fillText: vi.fn(),
        measureText: (t: string) => ({
          width: t.length * 10,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }),
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        }),
        font: '',
        fillStyle: '',
        textBaseline: 'alphabetic',
      } as unknown as CanvasRenderingContext2D
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        value: () => ctx2d,
      })

      const domSdf = await DomSdf.create({} as WebGPURenderer, root, {
        observe: true,
        atlasMode: 'cpu',
        cpuWorker: false,
        includeRootBackground: false,
      })
      await new Promise((resolve) => setTimeout(resolve, 115))
      const targetBlock = blocks[2]!
      const cleanAttrSpy = vi.spyOn(blocks[0]!, 'getAttribute')

      // 1. Single-Text childList replacement (el.textContent = ...) skips root, block layout reads, and clean block scan.
      const prevText1 = targetBlock.firstChild as Text
      targetBlock.textContent = '02_A'
      const newText1 = targetBlock.firstChild as Text
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      cleanAttrSpy.mockClear()
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [newText1],
            removedNodes: [prevText1],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(blockRectCalls.every((c) => c === 0)).toBe(true)
      expect(cleanAttrSpy).not.toHaveBeenCalled()

      // 2. Double textContent write in one tick: first addedNode is detached, fc is latest Text -> still valid!
      const staleRemoved = targetBlock.firstChild as Text
      const detachedAdded = document.createTextNode('02_X')
      targetBlock.textContent = '02_B'
      const latestText = targetBlock.firstChild as Text
      rootRectSpy.mockClear()
      blockRectCalls.fill(0)
      cleanAttrSpy.mockClear()
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [detachedAdded],
            removedNodes: [staleRemoved],
          } as unknown as MutationRecord,
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [latestText],
            removedNodes: [detachedAdded],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(rootRectSpy).not.toHaveBeenCalled()
      expect(blockRectCalls.every((c) => c === 0)).toBe(true)
      expect(cleanAttrSpy).not.toHaveBeenCalled()
      expect(domSdf.stats.glyphs).toBe(blocks.reduce((sum, b) => sum + b.textContent.length, 0))

      // 3. Element addition / empty text / multi-node childList invalidate hints -> falls back to scanning clean blocks.
      targetBlock.textContent = '02_A'
      cleanAttrSpy.mockClear()
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [document.createElement('span')],
            removedNodes: [],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(cleanAttrSpy).toHaveBeenCalled()

      // Empty textContent (addedNodes empty) invalidates hints -> falls back to scanning clean blocks.
      targetBlock.textContent = '02_B'
      cleanAttrSpy.mockClear()
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [],
            removedNodes: [document.createTextNode('old')],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(cleanAttrSpy).toHaveBeenCalled()

      // Multi-node removal invalidates hints -> falls back to scanning clean blocks.
      targetBlock.textContent = '02_A'
      cleanAttrSpy.mockClear()
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [targetBlock.firstChild!],
            removedNodes: [document.createTextNode('a'), document.createTextNode('b')],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(cleanAttrSpy).toHaveBeenCalled()
      cleanAttrSpy.mockRestore()

      // 4. Aborting a rebuild that consumed #roDirty restores #roDirty so the next rebuild still reads root rect.
      roCallback?.([], {} as ResizeObserver)
      let failOnce = true
      rootRectSpy.mockImplementationOnce(() => {
        if (failOnce) {
          failOnce = false
          throw new Error('transient rect error')
        }
        return domRect({ left: 0, top: 0, width: 400, height: 200 })
      })
      targetBlock.textContent = '02_B'
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [targetBlock.firstChild!],
            removedNodes: [document.createTextNode('old')],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await expect(domSdf.rebuild()).rejects.toThrow('transient rect error')
      rootRectSpy.mockClear()
      // Even with a valid single-Text hint on the retry, restored #roDirty forces root.getBoundingClientRect()!
      targetBlock.textContent = '02_A'
      moCallback?.(
        [
          {
            type: 'childList',
            target: targetBlock,
            addedNodes: [targetBlock.firstChild!],
            removedNodes: [document.createTextNode('old')],
          } as unknown as MutationRecord,
        ],
        {} as MutationObserver,
      )
      await domSdf.rebuild()
      expect(rootRectSpy).toHaveBeenCalledTimes(1)

      // 5. A rebuild that supersedes one still waiting for new letters draws the rows of both, and
      // reads the root rect that the first one was asked to read.
      const edit = (block: HTMLElement, text: string): void => {
        block.textContent = text
        moCallback?.(
          [
            {
              type: 'childList',
              target: block,
              addedNodes: [block.firstChild!],
              removedNodes: [document.createTextNode('old')],
            } as unknown as MutationRecord,
          ],
          {} as MutationObserver,
        )
      }
      roCallback?.([], {} as ResizeObserver)
      rootRectSpy.mockClear()
      edit(blocks[2]!, 'QWERTY')
      const superseded = domSdf.rebuild()
      while (rootRectSpy.mock.calls.length === 0) await Promise.resolve()
      edit(blocks[5]!, '05')
      const newer = domSdf.rebuild()
      await expect(superseded).rejects.toMatchObject({ name: 'AbortError' })
      await newer
      expect(domSdf.stats.glyphs).toBe(blocks.reduce((sum, b) => sum + b.textContent.length, 0))
      expect(rootRectSpy).toHaveBeenCalledTimes(2)

      domSdf.dispose()
    } finally {
      if (originalGetContext)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalGetContext)
      else Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('activates resolveRootInvariant and runZeroLayoutNowrapBlock under Chromium CSSOM resolved right/bottom/width via computedStyleMap()', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * 10 }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const parent = document.body.appendChild(document.createElement('div'))
      parent.style.cssText = 'position: fixed; left: 0px; top: 0px; width: 500px; height: 300px;'
      const root = parent.appendChild(document.createElement('section'))
      // Omit inline width/height on root to also verify computedStyleMap() explicit dimensions.
      root.style.cssText = 'position: absolute; left: 10px; top: 20px;'
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent =
        'section { width: 400px; height: 200px; } .cr-nw { font: 16px TestCrFont; color: rgb(240, 240, 240); }'
      const blockCount = 6
      root.innerHTML = Array.from(
        { length: blockCount },
        (_, i) =>
          `<div class="cr-nw" data-sdf-block style="position: absolute; left: ${(i % 3) * 80}px; top: ${Math.floor(i / 3) * 30}px; white-space: nowrap;">CR_${String(i).padStart(2, '0')}</div>`,
      ).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      const makeStyleMap = (entries: Record<string, string>) => ({
        get: (prop: string) => {
          const v = entries[prop]
          return v === undefined ? undefined : { toString: () => v }
        },
      })
      Object.defineProperty(parent, 'computedStyleMap', {
        configurable: true,
        value: () =>
          makeStyleMap({
            left: '0px',
            top: '0px',
            right: 'auto',
            bottom: 'auto',
          }),
      })
      Object.defineProperty(root, 'computedStyleMap', {
        configurable: true,
        value: () =>
          makeStyleMap({
            width: '400px',
            height: '200px',
            left: '10px',
            top: '20px',
            right: 'auto',
            bottom: 'auto',
          }),
      })
      blocks.forEach((b, i) => {
        Object.defineProperty(b, 'computedStyleMap', {
          configurable: true,
          value: () =>
            makeStyleMap({
              left: `${(i % 3) * 80}px`,
              top: `${Math.floor(i / 3) * 30}px`,
              right: 'auto',
              bottom: 'auto',
              width: 'auto',
              'min-width': 'auto',
              'max-width': 'none',
            }),
        })
      })

      let resolvedInsetReads = 0
      const realGetComputedStyle = window.getComputedStyle.bind(window)
      vi.spyOn(window, 'getComputedStyle').mockImplementation((target) => {
        const s = realGetComputedStyle(target)
        if (target === parent || target === root || blocks.includes(target as HTMLElement)) {
          return new Proxy(s, {
            get(obj, prop) {
              if (prop === 'right' || prop === 'bottom') resolvedInsetReads++
              if (prop === 'right') return '-1600px'
              if (prop === 'bottom') return '1423.5px'
              if (prop === 'width' && target !== parent && target !== root) return '51.7188px'
              const raw = Reflect.get(obj, prop, obj) as unknown
              return typeof raw === 'function'
                ? (raw as (...args: unknown[]) => unknown).bind(obj)
                : raw
            },
          })
        }
        return s
      })

      const rootRectSpy = vi
        .spyOn(root, 'getBoundingClientRect')
        .mockImplementation(() => domRect({ left: 10, top: 20, width: 400, height: 200 }))
      const blockRectSpies = blocks.map((b, i) =>
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() =>
          domRect({
            left: 10 + (i % 3) * 80,
            top: 20 + Math.floor(i / 3) * 30,
            width: Math.max(10, b.textContent.length * 10),
            height: 20,
          }),
        ),
      )
      let clientRectsReads = 0
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            clientRectsReads++
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return [
              domRect({
                left: 10 + (idx % 3) * 80,
                top: 20 + Math.floor(idx / 3) * 30,
                width: container.data.length * 10,
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      expect(resolvedInsetReads).toBe(0)
      const dirtyBlock = blocks[2]!
      const dirtyText = dirtyBlock.firstChild as Text

      // 1. Hinted edit (delta > 0): zero root/block/range layout reads and exact parity.
      dirtyText.data = 'CR_02_LONGER'
      rootRectSpy.mockClear()
      blockRectSpies.forEach((spy) => spy.mockClear())
      clientRectsReads = 0
      const snapGrow = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap0, new Set([dirtyText])),
      )
      expect(isIncrementalSnapshot(snapGrow)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      for (const spy of blockRectSpies) expect(spy).not.toHaveBeenCalled()
      expect(clientRectsReads).toBe(0)
      expect(snapGrow).toEqual(withImmutableCapture(() => collectDomSnapshot(root, opts)))

      // 2. Unhinted edit (dirtyHints === null): resolveRootInvariant skips root.getBoundingClientRect()
      // and runZeroLayoutNowrapBlock skips block.getBoundingClientRect() & range.getClientRects().
      dirtyText.data = 'CR2'
      rootRectSpy.mockClear()
      blockRectSpies.forEach((spy) => spy.mockClear())
      clientRectsReads = 0
      const snapShrink = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapGrow, null),
      )
      expect(isIncrementalSnapshot(snapShrink)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      for (const spy of blockRectSpies) expect(spy).not.toHaveBeenCalled()
      expect(clientRectsReads).toBe(0)
      const freshShrink = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapShrink.glyphs).toEqual(freshShrink.glyphs)
      expect(snapShrink.blocks).toEqual(freshShrink.blocks)
      expect(snapShrink.lineCount).toBe(freshShrink.lineCount)
      expect(snapShrink.width).toBe(freshShrink.width)
      expect(snapShrink.height).toBe(freshShrink.height)
      expect(snapShrink.rects).toEqual(freshShrink.rects)
      expect(snapShrink.requests).toBe(snapGrow.requests)
      expect(snapShrink.atlasSignature).toBe(snapGrow.atlasSignature)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('preserves offCssGrid/offDevGrid in runZeroLayoutNowrapBlock on high-DPR (2.8125) with Blink-snapped Range rects and fractional Canvas2D widths', () => {
    const originalDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio')
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const dpr = 2.8125
    const charW = 10.123456
    const snapBlink = (w: number): number => Math.round(w * 64 * dpr) / (64 * dpr)
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({ width: Array.from(text).length * charW }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'devicePixelRatio', {
      configurable: true,
      value: dpr,
    })
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    try {
      const root = document.body.appendChild(document.createElement('section'))
      root.style.cssText = 'position: fixed; left: 0px; top: 0px; width: 400px; height: 200px;'
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '.hd-nw { font: 16px TestHighDprFont; color: rgb(240, 240, 240); }'
      const blockCount = 6
      root.innerHTML = Array.from({ length: blockCount }, (_, i) => {
        const wStyle = i === 4 ? 'width: 180px; ' : ''
        return `<div class="hd-nw" data-sdf-block style="position: absolute; ${wStyle}left: ${(i % 3) * 80}px; top: ${Math.floor(i / 3) * 30}px; white-space: nowrap;">HD_${String(i).padStart(2, '0')}</div>`
      }).join('')

      const blocks = Array.from(root.children) as HTMLElement[]
      const rootRectSpy = vi
        .spyOn(root, 'getBoundingClientRect')
        .mockImplementation(() => domRect({ left: 0, top: 0, width: 400, height: 200 }))
      const blockRectSpies = blocks.map((b, i) =>
        vi.spyOn(b, 'getBoundingClientRect').mockImplementation(() =>
          domRect({
            left: (i % 3) * 80,
            top: Math.floor(i / 3) * 30,
            width: i === 4 ? 180 : Math.max(10, snapBlink(b.textContent.length * charW)),
            height: 20,
          }),
        ),
      )
      let clientRectsReads = 0
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getBoundingClientRect', {
          configurable: true,
          value: () => domRect({ left: 0, top: 0, width: 0, height: 0 }),
        })
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            clientRectsReads++
            const container = range.startContainer as Text
            const idx = blocks.indexOf(container.parentElement!)
            return [
              domRect({
                left: (idx % 3) * 80,
                top: Math.floor(idx / 3) * 30,
                width: snapBlink(container.data.length * charW),
                height: 20,
              }),
            ]
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))

      const dirtyAuto = blocks[1]!
      const dirtyAutoText = dirtyAuto.firstChild as Text
      dirtyAutoText.data = 'HD_01_UPDATED'
      rootRectSpy.mockClear()
      blockRectSpies.forEach((spy) => spy.mockClear())
      clientRectsReads = 0

      const snapAuto = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap0, new Set([dirtyAutoText])),
      )
      expect(isIncrementalSnapshot(snapAuto)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      for (const spy of blockRectSpies) expect(spy).not.toHaveBeenCalled()
      expect(clientRectsReads).toBe(0)

      const freshAuto = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapAuto.glyphs).toHaveLength(freshAuto.glyphs.length)
      for (let i = 0; i < snapAuto.glyphs.length; i++) {
        const g = snapAuto.glyphs[i]!
        const fg = freshAuto.glyphs[i]!
        expect({ ...g, clip: undefined }).toEqual({ ...fg, clip: undefined })
        expect(g.clip[0]).toBe(fg.clip[0])
        expect(g.clip[1]).toBe(fg.clip[1])
        expect(g.clip[3]).toBe(fg.clip[3])
        expect(Math.abs(g.clip[2] - fg.clip[2])).toBeLessThanOrEqual(1 / (64 * dpr) + 1e-12)
      }

      const dirtyFixed = blocks[4]!
      const dirtyFixedText = dirtyFixed.firstChild as Text
      dirtyFixedText.data = 'HD_04_FIXED'
      rootRectSpy.mockClear()
      blockRectSpies.forEach((spy) => spy.mockClear())
      clientRectsReads = 0

      const snapFixed = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapAuto, new Set([dirtyFixedText])),
      )
      expect(isIncrementalSnapshot(snapFixed)).toBe(true)
      expect(rootRectSpy).not.toHaveBeenCalled()
      for (const spy of blockRectSpies) expect(spy).not.toHaveBeenCalled()
      expect(clientRectsReads).toBe(0)
      const freshFixed = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapFixed.glyphs.filter((g) => g.block === 4)).toEqual(
        freshFixed.glyphs.filter((g) => g.block === 4),
      )
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
      if (originalDpr) Object.defineProperty(window, 'devicePixelRatio', originalDpr)
      else Reflect.deleteProperty(window, 'devicePixelRatio')
    }
  })

  it('throws when Canvas 2D is unavailable for non-rgb CSS colors', async () => {
    vi.resetModules()
    const { collectDomSnapshot: collectFresh } = await import('../src/dom/snapshot.js')
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)

    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = '<p data-sdf-block>Hi</p>'
    const p = root.firstElementChild!
    setBox(root, { left: 0, top: 0, width: 200, height: 60 })
    setBox(p, { left: 0, top: 0, width: 100, height: 24 })
    installRangeLayout(
      new Map([[p.firstChild as Text, { left: 0, top: 0, width: 20, height: 20 }]]),
    )

    const realGetComputedStyle = window.getComputedStyle.bind(window)
    vi.spyOn(window, 'getComputedStyle').mockImplementation((elt, pseudoElt) => {
      const style = realGetComputedStyle(elt, pseudoElt)
      return new Proxy(style, {
        get(target, prop) {
          if (prop === 'color') return 'oklch(0.7 0.1 120)'
          const raw = (target as unknown as Record<PropertyKey, unknown>)[prop]
          return typeof raw === 'function'
            ? (raw as (...args: unknown[]) => unknown).bind(target)
            : raw
        },
      })
    })

    expect(() => collectFresh(root, { includeRootBackground: false })).toThrow(
      'collectDomSnapshot: Canvas 2D is unavailable',
    )
  })

  it('keeps GlyphRequest.font.canvasFont isolated per bakeSize across sequential native captures', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalOffscreen = Object.getOwnPropertyDescriptor(window, 'OffscreenCanvas')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const charW = 12
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width: Array.from(text).length * charW,
        fontBoundingBoxAscent: 16,
        fontBoundingBoxDescent: 4,
      }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        *[Symbol.iterator]() {
          yield { status: 'loaded' } as FontFace
        },
      }),
    })

    try {
      const bodyRoot = document.body.appendChild(document.createElement('section'))
      bodyRoot.innerHTML =
        '<p data-sdf-block style="font: 700 24px/24px sans-serif; white-space: nowrap;">One atlas. vr—</p>'
      const bodyP = bodyRoot.firstElementChild!
      setBox(bodyRoot, { left: 0, top: 0, width: 600, height: 60 })
      setBox(bodyP, { left: 0, top: 0, width: 300, height: 24 })

      const displayRoot = document.body.appendChild(document.createElement('section'))
      displayRoot.innerHTML =
        '<h2 data-sdf-block style="font: 700 24px/24px sans-serif; white-space: nowrap;">One atlas. Every surface. é—</h2>'
      const displayH = displayRoot.firstElementChild!
      setBox(displayRoot, { left: 0, top: 0, width: 900, height: 80 })
      setBox(displayH, { left: 0, top: 0, width: 600, height: 24 })

      installRangeLayout(
        new Map([
          [bodyP.firstChild as Text, { left: 0, top: 0, width: 200, height: 24 }],
          [displayH.firstChild as Text, { left: 0, top: 0, width: 400, height: 24 }],
        ]),
      )

      const bodySnap = collectDomSnapshot(bodyRoot, {
        includeRootBackground: false,
        bakeSize: 96,
      })
      const displaySnap = collectDomSnapshot(displayRoot, {
        includeRootBackground: false,
        bakeSize: 288,
      })

      expect(bodySnap.requests.every((r) => r.font.canvasFont.includes('96px'))).toBe(true)
      expect(displaySnap.requests.length).toBeGreaterThan(0)
      expect(displaySnap.requests.every((r) => r.font.canvasFont.includes('288px'))).toBe(true)
    } finally {
      if (originalOffscreen) Object.defineProperty(window, 'OffscreenCanvas', originalOffscreen)
      else Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('tracks unloaded -> loading -> loaded FontFace transitions in fontsReadyState', () => {
    const face: { status: FontFaceLoadStatus } = { status: 'unloaded' }
    const fakeFonts = {
      status: 'loaded',
      size: 1,
      *[Symbol.iterator]() {
        yield face as FontFace
      },
    } as unknown as FontFaceSet
    const initial = fontsReadyState(fakeFonts)
    face.status = 'loading'
    expect(fontsReadyState(fakeFonts)).toBe(-1)
    face.status = 'loaded'
    const afterLoad = fontsReadyState(fakeFonts)
    expect(afterLoad).toBeGreaterThan(initial)

    // Chromium C1 immediately after `await face.load()`: face.status is already 'loaded' while
    // document.fonts.status can still report 'loading' for a microtask. Must stay >= 0 (native fast path).
    const c1RaceFonts = {
      status: 'loading',
      size: 1,
      *[Symbol.iterator]() {
        yield { status: 'loaded' } as FontFace
      },
    } as unknown as FontFaceSet
    expect(fontsReadyState(c1RaceFonts)).toBe(65537)
  })
})

describe('glyphClusters fast path and Intl.Segmenter parity', () => {
  const EMOJI_SEQUENCE = /\p{Extended_Pictographic}|\p{Regional_Indicator}|^[#*0-9]\uFE0F?\u20E3$/u
  const refSeg = new Intl.Segmenter(undefined, { granularity: 'grapheme' })
  function referenceClusters(text: string): string[] {
    const out: string[] = []
    for (const { segment } of refSeg.segment(text)) {
      if (segment.length > 1 && EMOJI_SEQUENCE.test(segment)) out.push(segment)
      else for (const point of segment) out.push(point)
    }
    return out
  }

  it('skips Intl.Segmenter on simple Fitzpatrick/VS emoji and matches reference segmentation', async () => {
    vi.resetModules()
    const segSpy = vi.spyOn(Intl, 'Segmenter')
    try {
      const { glyphClusters: freshGlyphClusters } = await import('../src/dom/clusters.js')
      const simpleSamples = [
        '👋🏽',
        '❤️',
        '❤︎',
        '©️',
        'Hello 👋🏽 world ❤️ 日本語 👋🏻 and ☕️!',
        '👋🏽👍🏿❤️✨©️',
        'plain ascii and 日本語 without emoji',
      ]
      for (const sample of simpleSamples) {
        expect([...freshGlyphClusters(sample)]).toEqual(referenceClusters(sample))
      }
      expect(segSpy).not.toHaveBeenCalled()
    } finally {
      segSpy.mockRestore()
    }
  })

  it('matches Intl.Segmenter across ZWJ, keycaps, regional flags, tags, combining marks, prepend, and spacing marks', () => {
    const trickySamples = [
      'a\uFE0F',
      'a\u{1F3FB}',
      'x\uFE0E',
      '👋🏽🏼',
      '👋🏽\uFE0F',
      '👨‍👩‍👧',
      '👩🏽‍💻',
      '1️⃣',
      '#️⃣',
      '*️⃣',
      '🇯🇵🇺🇸🇫',
      '🏴󠁧󠁢󠁥󠁮󠁧󠁿',
      '👋🏽\u0301',
      'e\u0301',
      '👋🏽\u093E',
      '👋🏽\u0E33',
      '👋🏽\u0EB3',
      '👋🏽\uFF9E',
      '\u0600👋🏽',
      '\u{111C2}👋🏽',
      'Hi 👋🏽 a\uFE0F 👨‍👩‍👧 1️⃣ 🇯🇵 🏴󠁧󠁢󠁥󠁮󠁧󠁿 👋🏽\u0301!',
    ]
    for (const sample of trickySamples) {
      expect([...glyphClusters(sample)]).toEqual(referenceClusters(sample))
    }
  })
})

describe('Wave 1 dom-fast optimizations', () => {
  it('short-circuits zero-kern words and caches kerned word widths in kernFastWords', () => {
    const widths = new Map<string, number>()
    const asciiWidths = new Float64Array(128).fill(-1)
    const pairWidths = new Map<number, number>()
    const charWMap: Record<string, number> = { a: 10, b: 8, c: 8, A: 10, V: 10, o: 8, ' ': 4 }
    const pairWMap: Record<string, number> = { AV: 17, Va: 19 }
    const canvasWidth = (
      _font: string,
      _w: Map<string, number>,
      aw: Float64Array,
      ch: string,
    ): number => {
      const w = charWMap[ch] ?? 8
      if (ch.length === 1 && ch.charCodeAt(0) < 128) aw[ch.charCodeAt(0)] = w
      return w
    }
    const pairSpy = vi.fn(
      (
        _font: string,
        _w: Map<string, number>,
        pw: Map<number, number>,
        text: string,
        i: number,
      ): number => {
        const pair = text.slice(i - 1, i + 1)
        const c0 = text.charCodeAt(i - 1)
        const c1 = text.charCodeAt(i)
        const w = pairWMap[pair] ?? (charWMap[text[i - 1]!] ?? 8) + (charWMap[text[i]!] ?? 8)
        if (c0 < 128 && c1 < 128) pw.set((c0 << 7) | c1, w)
        return w
      },
    )
    const wordSpy = vi.fn((_font: string, word: string): number =>
      word === 'AVa' ? 26 : Array.from(word).reduce((s, ch) => s + (charWMap[ch] ?? 8), 0),
    )

    const text = 'abc AVa abc AVa'
    const wc1 = scanFastWords(text, '16px sans-serif', 0, widths, asciiWidths, canvasWidth)
    expect(wc1).toBe(4)
    kernFastWords(
      wc1,
      fastWStart,
      fastWEnd,
      fastWWidth,
      fastXs,
      fastCharW,
      '16px sans-serif',
      0,
      widths,
      pairWidths,
      text,
      pairSpy,
      wordSpy,
    )
    // 'abc' zero-kern short-circuits and caches word width -> 1 wordSpy call, 0 pairSpy calls;
    // 'AVa' checks word width once, caches pairs ('AV', 'Va') -> 2nd 'AVa' hits pairWidths directly!
    expect(wordSpy).toHaveBeenCalledTimes(2)
    expect(pairSpy).toHaveBeenCalledTimes(2)
    expect([fastXs[4], fastXs[5], fastXs[6]]).toEqual([0, 7, 16])
    expect([fastXs[12], fastXs[13], fastXs[14]]).toEqual([0, 7, 16])

    // Re-running with non-zero letterSpacing reuses cached pairWidths and word widths with zero extra calls.
    wordSpy.mockClear()
    pairSpy.mockClear()
    const wc2 = scanFastWords(text, '16px sans-serif', 2, widths, asciiWidths, canvasWidth)
    kernFastWords(
      wc2,
      fastWStart,
      fastWEnd,
      fastWWidth,
      fastXs,
      fastCharW,
      '16px sans-serif',
      2,
      widths,
      pairWidths,
      text,
      pairSpy,
      wordSpy,
    )
    expect(wordSpy).not.toHaveBeenCalled()
    expect(pairSpy).not.toHaveBeenCalled()
    expect([fastXs[4], fastXs[5], fastXs[6]]).toEqual([0, 9, 20])

    // Rollback safety: an unkerned word sharing a cached kerned prefix pair ('AV') must restore
    // unkerned xs positions when wordSpy reports unkerned total width.
    const rollbackWordSpy = vi.fn((_font: string, word: string): number =>
      Array.from(word).reduce((s, ch) => s + (charWMap[ch] ?? 8), 0),
    )
    const rollbackText = 'AVx'
    const wc3 = scanFastWords(rollbackText, '16px sans-serif', 0, widths, asciiWidths, canvasWidth)
    kernFastWords(
      wc3,
      fastWStart,
      fastWEnd,
      fastWWidth,
      fastXs,
      fastCharW,
      '16px sans-serif',
      0,
      widths,
      pairWidths,
      rollbackText,
      pairSpy,
      rollbackWordSpy,
    )
    expect(rollbackWordSpy).toHaveBeenCalledTimes(1)
    expect([fastXs[0], fastXs[1], fastXs[2]]).toEqual([0, 10, 20])
    expect(fastWWidth[0]).toBe(28)
    // Repeating 'AVx' hits the cached unkerned word width with zero wordSpy / pairSpy calls.
    rollbackWordSpy.mockClear()
    pairSpy.mockClear()
    const wc4 = scanFastWords(rollbackText, '16px sans-serif', 0, widths, asciiWidths, canvasWidth)
    kernFastWords(
      wc4,
      fastWStart,
      fastWEnd,
      fastWWidth,
      fastXs,
      fastCharW,
      '16px sans-serif',
      0,
      widths,
      pairWidths,
      rollbackText,
      pairSpy,
      rollbackWordSpy,
    )
    expect(rollbackWordSpy).not.toHaveBeenCalled()
    expect(pairSpy).not.toHaveBeenCalled()
    expect([fastXs[0], fastXs[1], fastXs[2]]).toEqual([0, 10, 20])
  })

  it('supports single-block incremental capture for U1, U2, and R1 width relayout with exact parity', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => {
        let w = text.length * 10
        if (text.includes('AV')) w -= 4
        return {
          width: w,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }
      },
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      const root = document.body.appendChild(document.createElement('div'))
      root.style.position = 'absolute'
      root.style.left = '0px'
      root.style.top = '0px'
      root.style.width = '200px'
      root.style.font = '16px/24px TestSingleIncFont'
      const p = root.appendChild(document.createElement('p'))
      p.setAttribute('data-sdf-block', '')
      p.style.margin = '0'

      const head = 'alpha beta gamma '
      const span = document.createElement('span')
      span.textContent = 'VAabcdefgh'
      const tail = ' delta epsilon zeta eta theta iota'
      p.append(head, span, tail)
      const headNode = p.firstChild as Text
      const tailNode = p.lastChild as Text

      let currentWidth = 220
      vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() =>
        domRect({ left: 0, top: 0, width: currentWidth, height: 96 }),
      )
      vi.spyOn(p, 'getBoundingClientRect').mockImplementation(() =>
        domRect({ left: 0, top: 0, width: currentWidth, height: 96 }),
      )

      const headLines = [
        domRect({ left: 0, top: 0, width: 100, height: 20 }),
        domRect({ left: 0, top: 24, width: 50, height: 20 }),
      ]
      const tailLines = [
        domRect({ left: 150, top: 24, width: 60, height: 20 }),
        domRect({ left: 0, top: 48, width: 160, height: 20 }),
        domRect({ left: 0, top: 72, width: 100, height: 20 }),
      ]

      let spanWidth = 100
      let tailLine0Left = 150
      let tailRelayoutShift = 0
      const spanRect = () => domRect({ left: 50, top: 24, width: spanWidth, height: 20 })
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            if (range.startContainer === headNode) return headLines
            if (range.startContainer === span.firstChild) return [spanRect()]
            if (range.startContainer === tailNode) {
              return [
                domRect({ left: tailLine0Left, top: 24, width: 60, height: 20 }),
                ...tailLines.slice(1).map((r) =>
                  tailRelayoutShift
                    ? domRect({
                        left: r.left,
                        top: r.top + tailRelayoutShift,
                        width: r.width,
                        height: r.height,
                      })
                    : r,
                ),
              ]
            }
            return []
          },
        })
        return range
      })

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
      expect(snap0.blocks).toHaveLength(1)

      // 1a. U1-style localized span permutation that shifts TAIL line 0 left (-4px via AV kerning):
      spanWidth = 96
      tailLine0Left = 146
      span.textContent = 'AVabcdefgh'
      const snapU1 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap0))
      expect(isIncrementalSnapshot(snapU1)).toBe(true)
      const patchU1 = getIncrementalPatch(snapU1)!
      expect(patchMatchesPrevSnapshot(patchU1, snap0)).toBe(true)
      expect(patchU1.dirtyStart).toBe(14)
      expect(patchU1.dirtyOldEnd).toBeLessThan(snap0.glyphs.length)
      expect(patchU1.needsRequestRebuild).toBe(false)
      expect(snapU1.requests).toBe(snap0.requests)
      expect(snapU1.atlasSignature).toBe(snap0.atlasSignature)
      const freshU1 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapU1.glyphs).toEqual(freshU1.glyphs)
      expect(snapU1.blocks).toEqual(freshU1.blocks)
      expect(snapU1.lineCount).toBe(freshU1.lineCount)

      // 1b. U1 rep 1 toggling back to original span width: TAIL line 0 must NOT reuse stale C2 lineRects!
      spanWidth = 100
      tailLine0Left = 150
      span.textContent = 'VAabcdefgh'
      const snapU1Back = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapU1),
      )
      expect(isIncrementalSnapshot(snapU1Back)).toBe(true)
      const freshU1Back = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapU1Back.glyphs).toEqual(freshU1Back.glyphs)
      expect(snapU1Back.blocks).toEqual(freshU1Back.blocks)
      expect(snapU1Back.lineCount).toBe(freshU1Back.lineCount)

      // 2. U2-style unseen glyph in span: needsRequestRebuild === true with exact parity.
      span.textContent = 'VAabcdefgZ'
      const snapU2 = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapU1Back),
      )
      expect(isIncrementalSnapshot(snapU2)).toBe(true)
      const patchU2 = getIncrementalPatch(snapU2)!
      expect(patchU2.needsRequestRebuild).toBe(true)
      expect(snapU2.requests.some((r) => r.character === 'Z')).toBe(true)
      const freshU2 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapU2.glyphs).toEqual(freshU2.glyphs)
      expect(snapU2.requests).toEqual(freshU2.requests)
      expect(snapU2.atlasSignature).toBe(freshU2.atlasSignature)

      // 2b. A second rebuild supersedes that one before it is shown (`el.textContent = …; await
      // text.rebuild()` with observers), and reads the edit again from the same snapshot.
      const snapU2Again = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapU1Back),
      )
      expect(isIncrementalSnapshot(snapU2Again)).toBe(true)
      expect(getIncrementalPatch(snapU2Again)?.needsRequestRebuild).toBe(true)
      expect(snapU2Again.glyphs).toEqual(freshU2.glyphs)
      expect(snapU2Again.requests).toEqual(freshU2.requests)
      expect(snapU2Again.atlasSignature).toBe(freshU2.atlasSignature)

      // 3. R1-style root width change: geometryOnly === true, needsRequestRebuild === false, exact parity.
      currentWidth = 180
      root.style.width = '180px'
      const snapR1 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snapU2))
      expect(isIncrementalSnapshot(snapR1)).toBe(true)
      const patchR1 = getIncrementalPatch(snapR1)!
      expect(patchR1.geometryOnly).toBe(true)
      expect(patchR1.needsRequestRebuild).toBe(false)
      expect(snapR1.requests).toBe(snapU2.requests)
      expect(hasIncrementalCache(snapR1)).toBe(true)
      const freshR1 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapR1.glyphs).toEqual(freshR1.glyphs)
      expect(snapR1.blocks).toEqual(freshR1.blocks)

      // 3b. Consecutive R1 width change with shifted tail lines directly reuses SingleBlockCache without re-hydrating styles.
      const gcsSpy = vi.spyOn(window, 'getComputedStyle')
      currentWidth = 240
      tailRelayoutShift = 2
      root.style.width = '240px'
      const snapR1b = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snapR1))
      expect(isIncrementalSnapshot(snapR1b)).toBe(true)
      expect(getIncrementalPatch(snapR1b)?.geometryOnly).toBe(true)
      expect(hasIncrementalCache(snapR1b)).toBe(true)
      expect(gcsSpy).not.toHaveBeenCalled()
      gcsSpy.mockRestore()
      const freshR1b = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapR1b.glyphs).toEqual(freshR1b.glyphs)
      expect(snapR1b.blocks).toEqual(freshR1b.blocks)

      // 3c. Localized U1 edit immediately after R1 lazily rebuilds suffix tables and stays incremental.
      spanWidth = 96
      tailLine0Left = 146
      span.textContent = 'AVabcdefgZ'
      const snapU1AfterR1 = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snapR1b),
      )
      expect(isIncrementalSnapshot(snapU1AfterR1)).toBe(true)
      const patchAfterR1 = getIncrementalPatch(snapU1AfterR1)!
      expect(patchAfterR1.dirtyOldEnd).toBeLessThan(snapR1b.glyphs.length)
      const freshAfterR1 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snapU1AfterR1.glyphs).toEqual(freshAfterR1.glyphs)
      expect(snapU1AfterR1.blocks).toEqual(freshAfterR1.blocks)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('keeps L-3d repeated flat-text-node fast path and L-hud multi-block nowrap parity', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => {
        let w = text.length * 10
        if (text.includes('AV')) w -= 4
        return {
          width: w,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }
      },
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })
    try {
      const container = document.body.appendChild(document.createElement('div'))
      container.style.position = 'relative'
      container.style.width = '400px'
      container.style.height = '200px'
      container.getBoundingClientRect = () => domRect({ left: 0, top: 0, width: 400, height: 200 })

      const labels: HTMLSpanElement[] = []
      const labelRectMap = new Map<Node, DOMRect[]>()
      for (let i = 0; i < 4; i++) {
        const lbl = container.appendChild(document.createElement('span'))
        lbl.setAttribute('data-sdf-block', '')
        lbl.style.display = 'inline-block'
        lbl.style.whiteSpace = 'nowrap'
        lbl.style.fontFamily = 'sans-serif'
        lbl.style.fontSize = '16px'
        lbl.style.lineHeight = '20px'
        lbl.textContent = `Label ${i}`
        const r = domRect({ left: i * 80, top: i * 24, width: 70, height: 20 })
        lbl.getBoundingClientRect = () => r
        labelRectMap.set(lbl.firstChild!, [r])
        labels.push(lbl)
      }
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => labelRectMap.get(range.startContainer) ?? [],
        })
        return range
      })

      const l3dOpts = { includeRootBackground: false } as const
      const l3dSnaps = labels.map((lbl) =>
        withImmutableCapture(() => collectDomSnapshot(lbl, l3dOpts)),
      )
      expect(l3dSnaps[0]!.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe('Label0')
      expect(l3dSnaps[3]!.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe('Label3')
      for (const snap of l3dSnaps) {
        expect(snap.lineCount).toBe(1)
        expect(snap.blocks).toHaveLength(1)
        expect(snap.glyphs).toHaveLength(6)
      }

      const lhudSnap = withImmutableCapture(() =>
        collectDomSnapshot(container, { includeRootBackground: false }),
      )
      expect(lhudSnap.blocks).toHaveLength(4)
      expect(lhudSnap.lineCount).toBe(4)
      expect(lhudSnap.glyphs).toHaveLength(24)
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('skips getComputedStyle and Range allocation on consecutive flat-root captures and handles multi-block same-length U3 edits', async () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const origGetComputedStyle = window.getComputedStyle.bind(window)
    const origCreateRange = document.createRange.bind(document)
    const removedStyles = Array.from(document.querySelectorAll('style'))
    for (const s of removedStyles) s.remove()

    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width: text.length * 10,
        actualBoundingBoxAscent: 12,
        actualBoundingBoxDescent: 4,
        fontBoundingBoxAscent: 12,
        fontBoundingBoxDescent: 4,
      }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      let computedCalls = 0
      let rangeCalls = 0
      window.getComputedStyle = function (el: Element, pseudo?: string | null) {
        computedCalls++
        return origGetComputedStyle(el, pseudo)
      }
      document.createRange = function () {
        rangeCalls++
        const range = origCreateRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const node = range.startContainer as Text
            const p = node.parentElement!
            const b = p.getBoundingClientRect()
            return [domRect({ left: b.left, top: b.top + 2, width: b.width, height: 16 })]
          },
        })
        range.getBoundingClientRect = () => range.getClientRects()[0]!
        return range
      }

      const container = document.body.appendChild(document.createElement('div'))
      const labels: HTMLDivElement[] = []
      for (let i = 0; i < 4; i++) {
        const lbl = container.appendChild(document.createElement('div'))
        lbl.setAttribute('data-text-block', '')
        lbl.style.display = 'block'
        lbl.style.whiteSpace = 'nowrap'
        lbl.style.fontFamily = 'sans-serif'
        lbl.style.fontSize = '16px'
        lbl.style.lineHeight = '20px'
        lbl.textContent = `Item ${i}`
        const w = 60
        lbl.getBoundingClientRect = () => domRect({ left: 10, top: i * 30, width: w, height: 20 })
        labels.push(lbl)
      }

      const opts = { includeRootBackground: false } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshot(labels[0]!, opts))
      expect(snap0.glyphs).toHaveLength(5)
      computedCalls = 0
      rangeCalls = 0

      for (let i = 1; i < labels.length; i++) {
        const snapI = withImmutableCapture(() => collectDomSnapshot(labels[i]!, opts))
        expect(snapI.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe(`Item${i}`)
        expect(snapI.blocks).toEqual([
          { left: 0, firstBaseline: 2, linePitch: 20, width: 60, clip: [0, 0, 60, 20] },
        ])
      }
      expect(computedCalls).toBe(0)
      expect(rangeCalls).toBe(0)

      // Multi-block U3 capture with multiple equal-length dirty blocks (same-length fast merge).
      container.getBoundingClientRect = () => domRect({ left: 0, top: 0, width: 200, height: 150 })
      const hud0 = withImmutableCapture(() => collectDomSnapshot(container, opts))
      labels[1]!.textContent = 'Item A'
      labels[3]!.textContent = 'Item C'
      const hud1 = withImmutableCapture(() => collectDomSnapshotIncremental(container, opts, hud0))
      const freshHud1 = withImmutableCapture(() => collectDomSnapshot(container, opts))
      expect(hud1.glyphs).toEqual(freshHud1.glyphs)
      expect(hud1.blocks).toEqual(freshHud1.blocks)
      const patch = getIncrementalPatch(hud1)!
      expect(patch.dirtyStart).toBe(5)
      expect(patch.dirtyOldEnd).toBe(20)
      expect(patch.dirtyNewEnd).toBe(20)

      // Multi-block U3 capture with 1-attr className change invalidates incremental reuse cleanly.
      labels[1]!.removeAttribute('style')
      labels[1]!.className = 'a'
      const hudCls0 = withImmutableCapture(() => collectDomSnapshot(container, opts))
      labels[1]!.removeAttribute('class')
      labels[1]!.id = 'b'
      const hudCls1 = withImmutableCapture(() =>
        collectDomSnapshotIncremental(container, opts, hudCls0),
      )
      expect(getIncrementalPatch(hudCls1)).toBeNull()

      // Verify snapshot shares a single OffscreenCanvas across calls and resets .font after external mutation.
      let offscreenCount = 0
      const boundOffscreen = function () {
        offscreenCount++
        return new MockOffscreenCanvas()
      }.bind(null) as unknown as { prototype: object }
      boundOffscreen.prototype = MockOffscreenCanvas.prototype
      const origHtmlCtxDesc = Object.getOwnPropertyDescriptor(
        HTMLCanvasElement.prototype,
        'getContext',
      )
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        value: function () {
          return null
        }.bind(null),
      })
      Object.defineProperty(window, 'OffscreenCanvas', {
        configurable: true,
        value: boundOffscreen,
      })
      withImmutableCapture(() => collectDomSnapshot(labels[0]!, opts))
      expect(offscreenCount).toBe(1)
      offscreenContext.font = '99px monospace'
      withImmutableCapture(() => collectDomSnapshot(labels[1]!, opts))
      expect(offscreenCount).toBe(1)
      expect(offscreenContext.font).not.toBe('99px monospace')
      if (origHtmlCtxDesc) {
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', origHtmlCtxDesc)
      } else {
        Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
      }

      // Also verify DomSdf defers post-commit hydration via setTimeout(100) and clears it on dispose.
      const setTimerSpy = vi.spyOn(window, 'setTimeout')
      const clearTimerSpy = vi.spyOn(window, 'clearTimeout')
      const mockCtx = {
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        }),
        putImageData: () => undefined,
        createImageData: () => ({ data: new Uint8ClampedArray(4 * 4 * 4) }),
        clearRect: () => undefined,
        fillText: () => undefined,
        measureText: (text: string) => ({
          width: text.length * 10,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }),
        font: '',
        textAlign: 'left',
        textBaseline: 'alphabetic',
        fillStyle: '',
      }
      const origCtxDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        value: () => mockCtx,
      })
      try {
        const fakeRenderer = {
          backend: { device: undefined },
          hasInitialized: () => false,
          getPixelRatio: () => 1,
          dispose: () => undefined,
        } as unknown as Parameters<typeof DomSdf.create>[0]
        const domSdf = await DomSdf.create(fakeRenderer, labels[0]!, {
          observe: false,
          includeRootBackground: false,
          atlasMode: 'cpu',
          padding: 4,
        })
        expect(setTimerSpy.mock.calls.some((call) => call[1] === 100)).toBe(true)
        domSdf.dispose()
        expect(clearTimerSpy).toHaveBeenCalled()

        // Neither capture supports incremental layout. Don't load its chunk after the first draw.
        for (const options of [{ pixelSnap: true }, { reshape: (text: string) => text }]) {
          setTimerSpy.mockClear()
          const fullCapture = await DomSdf.create(fakeRenderer, labels[0]!, {
            ...domSdf.options,
            ...options,
          })
          fullCapture.dispose()
          expect(setTimerSpy.mock.calls.some((call) => call[1] === 100)).toBe(false)
        }
      } finally {
        if (origCtxDesc)
          Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', origCtxDesc)
        else Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
        setTimerSpy.mockRestore()
        clearTimerSpy.mockRestore()
      }
    } finally {
      window.getComputedStyle = origGetComputedStyle
      document.createRange = origCreateRange
      for (const s of removedStyles) document.head.appendChild(s)
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('uses computedStyleMap for transform checks during incremental updates without reading style.transform', () => {
    const origGetComputedStyle = window.getComputedStyle.bind(window)
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width: text.length * 10,
        actualBoundingBoxAscent: 12,
        actualBoundingBoxDescent: 4,
        fontBoundingBoxAscent: 12,
        fontBoundingBoxDescent: 4,
      }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      const outer = document.createElement('div')
      outer.style.cssText = 'position: fixed; left: 0px; top: 0px;'
      const root = outer.appendChild(document.createElement('div'))
      root.style.cssText = 'position: absolute; left: 0px; top: 0px; width: 120px; height: 40px;'
      const b0 = root.appendChild(document.createElement('div'))
      const b1 = root.appendChild(document.createElement('div'))
      b0.setAttribute('data-text-block', '')
      b1.setAttribute('data-text-block', '')
      b0.style.cssText =
        'position: absolute; left: 0px; top: 0px; display: block; white-space: nowrap; font: 16px sans-serif; width: 60px;'
      b1.style.cssText =
        'position: absolute; left: 0px; top: 20px; display: block; white-space: nowrap; font: 16px sans-serif; width: 60px;'
      b0.textContent = 'alpha'
      b1.textContent = 'beta'
      document.body.appendChild(outer)

      let rootRectCalls = 0
      vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() => {
        rootRectCalls++
        return domRect({ left: 0, top: 0, width: 120, height: 40 })
      })
      setBox(b0, { left: 0, top: 0, width: 60, height: 20 })
      setBox(b1, { left: 0, top: 20, width: 60, height: 20 })
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const node = range.startContainer as Text
            const p = node.parentElement!
            const b = p.getBoundingClientRect()
            return [
              domRect({ left: b.left, top: b.top + 2, width: node.data.length * 10, height: 16 }),
            ]
          },
        })
        return range
      })

      let outerTransform = 'none'
      let blockTransform = 'none'
      const attachStyleMap = (el: Element, read: () => string) => {
        Object.defineProperty(el, 'computedStyleMap', {
          configurable: true,
          value: () => ({
            get: (prop: string) => (prop === 'transform' ? { toString: () => read() } : undefined),
          }),
        })
      }
      attachStyleMap(outer, () => outerTransform)
      attachStyleMap(root, () => 'none')
      attachStyleMap(b0, () => 'none')
      attachStyleMap(b1, () => blockTransform)

      let trackTransformReads = false
      let transformReads = 0
      const proto = Object.getPrototypeOf(origGetComputedStyle(root)) as object
      const origTransformDesc = Object.getOwnPropertyDescriptor(proto, 'transform')
      Object.defineProperty(proto, 'transform', {
        configurable: true,
        get(this: CSSStyleDeclaration) {
          if (trackTransformReads) transformReads++
          return (origTransformDesc?.get ? origTransformDesc.get.call(this) : 'none') as string
        },
      })

      try {
        const opts = { includeRootBackground: false } as const
        const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
        trackTransformReads = true
        rootRectCalls = 0
        b1.textContent = 'gamma'
        const snap1 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap0))
        expect(isIncrementalSnapshot(snap1)).toBe(true)
        expect(rootRectCalls).toBe(0)
        expect(transformReads).toBe(0)

        // Changing parent computedStyleMap transform forces rootRect re-check without reading style.transform.
        outerTransform = 'translateX(4px)'
        b1.textContent = 'delta'
        const snap2 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap1))
        expect(isIncrementalSnapshot(snap2)).toBe(true)
        expect(rootRectCalls).toBe(1)
        expect(transformReads).toBe(0)

        // Changing block computedStyleMap transform invalidates incremental reuse into full capture.
        outerTransform = 'none'
        const snap3 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))
        blockTransform = 'scale(1.1)'
        b1.textContent = 'epsilon'
        const snap4 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap3))
        expect(getIncrementalPatch(snap4)).toBeNull()
      } finally {
        if (origTransformDesc) Object.defineProperty(proto, 'transform', origTransformDesc)
      }
    } finally {
      window.getComputedStyle = origGetComputedStyle
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('keeps options.extraGlyphs on the incremental path and preserves them on request rebuilds', () => {
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width: text.length * 10,
        actualBoundingBoxAscent: 12,
        actualBoundingBoxDescent: 4,
        fontBoundingBoxAscent: 12,
        fontBoundingBoxDescent: 4,
      }),
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      const root = document.createElement('div')
      root.setAttribute('data-text-block', '')
      root.style.cssText =
        'display: block; white-space: nowrap; font: 16px sans-serif; width: 40px;'
      root.textContent = 'ab'
      document.body.appendChild(root)

      setBox(root, { left: 0, top: 0, width: 40, height: 20 })
      const createRange = document.createRange.bind(document)
      vi.spyOn(document, 'createRange').mockImplementation(() => {
        const range = createRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => [
            domRect({
              left: 0,
              top: 2,
              width: (range.startContainer as Text).data.length * 10,
              height: 16,
            }),
          ],
        })
        return range
      })

      const opts = { includeRootBackground: false, extraGlyphs: 'XYZ' } as const
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))

      // Editing to a glyph already reserved via extraGlyphs keeps incremental reuse without request rebuild.
      root.textContent = 'aX'
      const snap1 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap0))
      expect(isIncrementalSnapshot(snap1)).toBe(true)
      expect(getIncrementalPatch(snap1)?.needsRequestRebuild).toBe(false)
      expect(snap1.requests).toBe(snap0.requests)

      // Editing to an unseen glyph triggers request rebuild while keeping reserved extraGlyphs.
      root.textContent = 'aQ'
      const snap2 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap1))
      expect(isIncrementalSnapshot(snap2)).toBe(true)
      expect(getIncrementalPatch(snap2)?.needsRequestRebuild).toBe(true)
      const chars2 = snap2.requests.map((r) => r.character)
      expect(chars2).toEqual(expect.arrayContaining(['a', 'Q', 'X', 'Y', 'Z']))
      const fresh2 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(chars2).toEqual(fresh2.requests.map((r) => r.character))
    } finally {
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('preserves unclipped status across JSON serialization for capture, incremental, and reflow', () => {
    const root = document.createElement('div')
    root.setAttribute('data-text-block', '')
    root.textContent = 'hello world'
    document.body.appendChild(root)

    setBox(root, { left: 0, top: 0, width: 100, height: 20 })
    installRangeLayout(
      new Map<Text, Box>([[root.firstChild as Text, { left: 0, top: 0, width: 100, height: 20 }]]),
    )

    const opts = { includeRootBackground: false } as const
    const snap0 = withImmutableCapture(() => collectDomSnapshot(root, opts))
    root.textContent = 'hello three'
    const snap1 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, snap0))
    const reflowed = reflowSnapshot(snap0, 200)

    expect(isUnclippedSnapshot(JSON.parse(JSON.stringify(snap0)) as DomLayoutSnapshot)).toBe(true)
    expect(isUnclippedSnapshot(JSON.parse(JSON.stringify(snap1)) as DomLayoutSnapshot)).toBe(true)
    expect(isUnclippedSnapshot(JSON.parse(JSON.stringify(reflowed)) as DomLayoutSnapshot)).toBe(
      true,
    )

    root.style.overflowX = 'hidden'
    root.style.overflowY = 'hidden'
    const clipped = withImmutableCapture(() => collectDomSnapshot(root, opts))
    expect(isUnclippedSnapshot(clipped)).toBe(false)
    expect(isUnclippedSnapshot(JSON.parse(JSON.stringify(clipped)) as DomLayoutSnapshot)).toBe(
      false,
    )
  })

  it('keeps hitting lastFlatCache across alternating CSS grid parity at devicePixelRatio 2', () => {
    const origGetComputedStyle = window.getComputedStyle.bind(window)
    const origCreateRange = document.createRange.bind(document)
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio')
    const origCtxDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const removedStyles: Element[] = []
    for (const s of [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]) {
      removedStyles.push(s)
      s.remove()
    }
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      fillStyle: '',
      getImageData: (_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      }),
      putImageData: () => undefined,
      createImageData: () => ({ data: new Uint8ClampedArray(4 * 4 * 4) }),
      clearRect: () => undefined,
      fillText: () => undefined,
      save: () => undefined,
      restore: () => undefined,
      translate: () => undefined,
      scale: () => undefined,
      measureText(text: string) {
        const px = Number.parseFloat(/([\d.]+)px/.exec(this.font)?.[1] ?? '16')
        const scale = px / 16
        return {
          width: text.length * 10,
          actualBoundingBoxAscent: 12 * scale,
          actualBoundingBoxDescent: 4 * scale,
          fontBoundingBoxAscent: 12 * scale,
          fontBoundingBoxDescent: 4 * scale,
        }
      },
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: 2 })
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      value: function () {
        return offscreenContext
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    try {
      let computedCalls = 0
      let rangeCalls = 0
      window.getComputedStyle = function (el: Element, pseudo?: string | null) {
        computedCalls++
        return origGetComputedStyle(el, pseudo)
      }
      document.createRange = function () {
        rangeCalls++
        const range = origCreateRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const p = (range.startContainer as Text).parentElement!
            const b = p.getBoundingClientRect()
            return [domRect({ left: b.left, top: b.top + 2, width: b.width, height: 16 })]
          },
        })
        return range
      }

      const container = document.body.appendChild(document.createElement('div'))
      const widths = [50, 50.0078125, 50, 50.0078125]
      const labels = widths.map((w, i) => {
        const lbl = container.appendChild(document.createElement('div'))
        lbl.setAttribute('data-text-block', '')
        lbl.style.display = 'block'
        lbl.style.whiteSpace = 'nowrap'
        lbl.style.fontFamily = 'sans-serif'
        lbl.style.fontSize = '16px'
        lbl.style.lineHeight = '20px'
        lbl.textContent = `Item${i}`
        lbl.getBoundingClientRect = () => domRect({ left: 0, top: i * 30, width: w, height: 20 })
        return lbl
      })

      const opts = { includeRootBackground: false } as const
      withImmutableCapture(() => collectDomSnapshot(labels[0]!, opts))
      computedCalls = 0
      rangeCalls = 0
      for (let i = 1; i < labels.length; i++) {
        const snapI = withImmutableCapture(() => collectDomSnapshot(labels[i]!, opts))
        expect(snapI.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe(`Item${i}`)
        expect(snapI.glyphs[0]?.baselineOffset).toBe(4)
      }
      expect(computedCalls).toBe(0)
      expect(rangeCalls).toBe(0)
    } finally {
      window.getComputedStyle = origGetComputedStyle
      document.createRange = origCreateRange
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr)
      else Reflect.deleteProperty(window, 'devicePixelRatio')
      if (origCtxDesc) Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', origCtxDesc)
      else Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
      for (const s of removedStyles) document.head.appendChild(s)
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('hits lastFlatCache with benign stylesheets and invalidates on sheet, ancestor, attribute, or non-shareable changes', () => {
    const origGetComputedStyle = window.getComputedStyle.bind(window)
    const origCreateRange = document.createRange.bind(document)
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio')
    const origCtxDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const removedStyles: Element[] = []
    for (const s of [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]) {
      removedStyles.push(s)
      s.remove()
    }
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      fillStyle: '',
      getImageData: (_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      }),
      putImageData: () => undefined,
      createImageData: () => ({ data: new Uint8ClampedArray(4 * 4 * 4) }),
      clearRect: () => undefined,
      fillText: () => undefined,
      save: () => undefined,
      restore: () => undefined,
      translate: () => undefined,
      scale: () => undefined,
      measureText(text: string) {
        return {
          width: text.length * 10,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }
      },
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: 1 })
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      value: function () {
        return offscreenContext
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    const benignStyle = document.head.appendChild(document.createElement('style'))
    benignStyle.textContent = 'html, body { margin: 0; background: #fff; }'
    let badStyle: HTMLStyleElement | null = null
    try {
      let computedCalls = 0
      let rangeCalls = 0
      window.getComputedStyle = function (el: Element, pseudo?: string | null) {
        computedCalls++
        return origGetComputedStyle(el, pseudo)
      }
      document.createRange = function () {
        rangeCalls++
        const range = origCreateRange()
        Object.defineProperty(range, 'getClientRects', {
          configurable: true,
          value: () => {
            const p = (range.startContainer as Text).parentElement!
            const b = p.getBoundingClientRect()
            return [domRect({ left: b.left, top: b.top + 2, width: b.width, height: 16 })]
          },
        })
        return range
      }

      const container = document.body.appendChild(document.createElement('div'))
      const makeLabel = (i: number, attr = 'data-text-block') => {
        const lbl = container.appendChild(document.createElement('div'))
        lbl.setAttribute(attr, '')
        lbl.style.display = 'block'
        lbl.style.whiteSpace = 'nowrap'
        lbl.style.fontFamily = 'sans-serif'
        lbl.style.fontSize = '16px'
        lbl.style.lineHeight = '20px'
        lbl.textContent = `Lbl${i}`
        lbl.getBoundingClientRect = () => domRect({ left: 0, top: i * 30, width: 40, height: 20 })
        return lbl
      }
      const labels = Array.from({ length: 8 }, (_, i) => makeLabel(i))
      const legacyLabel = makeLabel(8, 'data-sdf-block')
      const opts = { includeRootBackground: false } as const

      withImmutableCapture(() => collectDomSnapshot(labels[0]!, opts))
      computedCalls = 0
      rangeCalls = 0
      for (const idx of [1, 2]) {
        const snap = withImmutableCapture(() => collectDomSnapshot(labels[idx]!, opts))
        expect(snap.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe(`Lbl${idx}`)
      }
      expect(computedCalls).toBe(0)
      expect(rangeCalls).toBe(0)

      // Switching between data-text-block and data-sdf-block invalidates the spec.
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(legacyLabel, opts))
      expect(computedCalls).toBeGreaterThan(0)

      // Re-prime with labels[2], then mutate benign stylesheet textContent.
      withImmutableCapture(() => collectDomSnapshot(labels[2]!, opts))
      benignStyle.textContent = 'html, body { margin: 8px; background: #fff; }'
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(labels[3]!, opts))
      expect(computedCalls).toBeGreaterThan(0)

      // Subsequent label hits the updated benign sheet signature.
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(labels[4]!, opts))
      expect(computedCalls).toBe(0)

      // Ancestor class change invalidates lastFlatCache.
      container.className = 'themed'
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(labels[5]!, opts))
      expect(computedCalls).toBeGreaterThan(0)

      // Non-shareable rule (:nth-child) disables lastFlatCache hits.
      badStyle = document.head.appendChild(document.createElement('style'))
      badStyle.textContent = 'div:nth-child(2) { color: red; }'
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(labels[6]!, opts))
      expect(computedCalls).toBeGreaterThan(0)
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(labels[7]!, opts))
      expect(computedCalls).toBeGreaterThan(0)
    } finally {
      benignStyle.remove()
      badStyle?.remove()
      window.getComputedStyle = origGetComputedStyle
      document.createRange = origCreateRange
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr)
      else Reflect.deleteProperty(window, 'devicePixelRatio')
      if (origCtxDesc) Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', origCtxDesc)
      else Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
      for (const s of removedStyles) document.head.appendChild(s)
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('keeps consecutive P-flat span edits incremental when trailing wrapping shifts (!suffixSynced) and hydrates rebuilds immediately', async () => {
    const origCreateRange = document.createRange.bind(document)
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio')
    const origCtxDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      fillStyle: '',
      getImageData: (_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      }),
      putImageData: () => undefined,
      createImageData: () => ({ data: new Uint8ClampedArray(4 * 4 * 4) }),
      clearRect: () => undefined,
      fillText: () => undefined,
      save: () => undefined,
      restore: () => undefined,
      translate: () => undefined,
      scale: () => undefined,
      measureText(text: string) {
        let w = 0
        for (const ch of text) w += ch === 'Ж' || ch === 'Д' ? 14 : 10
        return {
          width: w,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }
      },
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: 1 })
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      value: function () {
        return offscreenContext
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    const root = document.body.appendChild(document.createElement('div'))
    root.setAttribute('data-text-block', '')
    root.style.display = 'block'
    root.style.fontFamily = 'sans-serif'
    root.style.fontSize = '16px'
    root.style.lineHeight = '20px'
    root.style.width = '180px'
    const headNode = document.createTextNode('HEAD ')
    const span = document.createElement('span')
    span.textContent = 'aaaa'
    const tailNode = document.createTextNode('TAIL1 TAIL2 TAIL3')
    root.append(headNode, span, tailNode)
    root.getBoundingClientRect = () => domRect({ left: 0, top: 0, width: 180, height: 60 })

    document.createRange = function () {
      const range = origCreateRange()
      let target: Node | null = null
      range.selectNodeContents = (node: Node) => {
        target = node
      }
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => {
          if (target === headNode) {
            return [domRect({ left: 0, top: 2, width: 40, height: 16 })]
          }
          if (target === span.firstChild) {
            const w = offscreenContext.measureText((span.firstChild as Text).data).width
            return [domRect({ left: 50, top: 2, width: w, height: 16 })]
          }
          if (target === tailNode) {
            const hasWide = /[ЖД]/.test((span.firstChild as Text).data)
            const shift = hasWide ? 4 : 0
            return [
              domRect({ left: 90 + shift, top: 2, width: 50, height: 16 }),
              domRect({ left: shift, top: 22, width: 50, height: 16 }),
              domRect({ left: shift, top: 42, width: 50, height: 16 }),
            ]
          }
          return []
        },
      })
      return range
    }

    const opts = {
      includeRootBackground: false,
      observe: false,
      atlasMode: 'cpu' as const,
      padding: 4,
      extraGlyphs: 'ЖД',
    }
    try {
      const snap0 = withImmutableCapture(() => collectDomSnapshotIncremental(root, opts, null))

      // Edit 1: same glyph count (totalDelta === 0) shifts all trailing lines so suffixSynced is false.
      span.textContent = 'aaaЖ'
      const snap1 = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap0, new Set([span.firstChild!])),
      )
      expect(isIncrementalSnapshot(snap1)).toBe(true)
      const ref1 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snap1.glyphs.map((g) => g.originX)).toEqual(ref1.glyphs.map((g) => g.originX))

      // Edit 2 immediately after Edit 1 must stay on the incremental path too.
      span.textContent = 'aaaД'
      const snap2 = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, opts, snap1, new Set([span.firstChild!])),
      )
      expect(isIncrementalSnapshot(snap2)).toBe(true)
      const ref2 = withImmutableCapture(() => collectDomSnapshot(root, opts))
      expect(snap2.glyphs.map((g) => g.originX)).toEqual(ref2.glyphs.map((g) => g.originX))

      // DomSdf.rebuild() hydrates immediately without waiting 100ms when create() timer did not run yet.
      span.textContent = 'aaaa'
      const setTimerSpy = vi.spyOn(window, 'setTimeout')
      const fakeRenderer = {
        backend: { device: undefined },
        hasInitialized: () => false,
        getPixelRatio: () => 1,
        dispose: () => undefined,
      } as unknown as Parameters<typeof DomSdf.create>[0]
      const domSdf = await DomSdf.create(fakeRenderer, root, opts)
      setTimerSpy.mockClear()
      span.textContent = 'aaaЖ'
      await domSdf.rebuild()
      expect(setTimerSpy.mock.calls.some((call) => call[1] === 100)).toBe(false)
      domSdf.dispose()
    } finally {
      vi.restoreAllMocks()
      root.remove()
      document.createRange = origCreateRange
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr)
      else Reflect.deleteProperty(window, 'devicePixelRatio')
      if (origCtxDesc) Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', origCtxDesc)
      else Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('skips Range.getClientRects on identical-style nowrap siblings and falls back cleanly on mismatch', () => {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const origCreateRange = document.createRange.bind(document)
    const removedStyles = Array.from(document.querySelectorAll('style'))
    for (const s of removedStyles) s.remove()
    const offscreenContext = {
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => {
        let w = text.length * 10
        if (text.includes('AV')) w -= 4
        return {
          width: w,
          actualBoundingBoxAscent: 12,
          actualBoundingBoxDescent: 4,
          fontBoundingBoxAscent: 12,
          fontBoundingBoxDescent: 4,
        }
      },
    }
    class MockOffscreenCanvas {
      getContext() {
        return offscreenContext
      }
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return new MockOffscreenCanvas()
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({ status: 'loaded', size: 1, load: () => Promise.resolve([]) }),
    })

    const buildContainer = () => {
      const c = document.body.appendChild(document.createElement('div'))
      c.style.cssText =
        'position:absolute;left:0px;top:0px;width:400px;height:200px;font-family:sans-serif;font-size:16px;line-height:20px'
      c.getBoundingClientRect = () => domRect({ left: 0, top: 0, width: 400, height: 200 })
      for (let i = 0; i < texts.length; i++) {
        const lbl = c.appendChild(document.createElement('div'))
        lbl.setAttribute('data-sdf-block', '')
        lbl.style.cssText = `position:absolute;left:${i * 12}px;top:${i * 24}px;white-space:nowrap`
        lbl.textContent = texts[i]!
        const w = offscreenContext.measureText(texts[i]!).width
        const box = domRect({ left: i * 12, top: i * 24, width: w, height: 20 })
        lbl.getBoundingClientRect = () => box
        rectByNode.set(
          lbl.firstChild!,
          domRect({ left: box.left, top: box.top + 2, width: w, height: 16 }),
        )
      }
      return c
    }

    const texts = ['Alpha 1', 'AVoid 2', 'Gamma 3', 'Delta 4', 'Omega 5']
    const rectByNode = new Map<Node, DOMRect>()
    const container = buildContainer()
    const refContainer = buildContainer()

    let getClientRectsCalls = 0
    document.createRange = function () {
      const range = origCreateRange()
      let target: Node | null = null
      range.selectNodeContents = (node: Node) => {
        target = node
      }
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => {
          getClientRectsCalls++
          const r = target ? rectByNode.get(target) : undefined
          return r ? [r] : []
        },
      })
      return range
    }

    try {
      const opts = { includeRootBackground: false } as const
      const qsaSpy = vi.spyOn(container, 'querySelectorAll')
      const fastSnap = withImmutableCapture(() => collectDomSnapshot(container, opts))
      // Only sibling 0 should query Range.getClientRects; siblings 1..4 use the sibling nowrap path.
      expect(getClientRectsCalls).toBe(1)
      // Flat multi-block root without rect/extra-glyphs attributes skips the 2 extra querySelectorAll scans.
      expect(qsaSpy).toHaveBeenCalledTimes(1)
      qsaSpy.mockRestore()

      // Compare against a fresh uncached capture with style sharing disabled via a pseudo-class stylesheet.
      const blockerStyle = document.createElement('style')
      blockerStyle.textContent = 'div:nth-child(1) { opacity: 1; }'
      document.head.append(blockerStyle)
      getClientRectsCalls = 0
      const refSnap = withImmutableCapture(() => collectDomSnapshot(refContainer, opts))
      blockerStyle.remove()
      expect(getClientRectsCalls).toBe(texts.length)
      expect(fastSnap.glyphs).toEqual(refSnap.glyphs)
      expect(fastSnap.blocks).toEqual(refSnap.blocks)
      expect(fastSnap.lineCount).toBe(refSnap.lineCount)

      // Fallback check: non-ASCII sibling and mismatched-width sibling must fall back to Range cleanly.
      const nonAscii = container.appendChild(document.createElement('div'))
      nonAscii.setAttribute('data-sdf-block', '')
      nonAscii.style.cssText = 'position:absolute;left:10px;top:120px;white-space:nowrap'
      nonAscii.textContent = 'Café'
      const nonAsciiBox = domRect({ left: 10, top: 120, width: 40, height: 20 })
      nonAscii.getBoundingClientRect = () => nonAsciiBox
      rectByNode.set(nonAscii.firstChild!, domRect({ left: 10, top: 122, width: 40, height: 16 }))

      const mismatch = container.appendChild(document.createElement('div'))
      mismatch.setAttribute('data-sdf-block', '')
      mismatch.style.cssText = 'position:absolute;left:10px;top:144px;white-space:nowrap'
      mismatch.textContent = 'Wide'
      const mismatchBox = domRect({ left: 10, top: 144, width: 90, height: 20 })
      mismatch.getBoundingClientRect = () => mismatchBox
      rectByNode.set(mismatch.firstChild!, domRect({ left: 10, top: 146, width: 40, height: 16 }))

      getClientRectsCalls = 0
      const mixedSnap = withImmutableCapture(() => collectDomSnapshot(container, opts))
      // Siblings 0..4 hit block templates or sibling nowrap; nonAscii + mismatch call Range.
      expect(getClientRectsCalls).toBeGreaterThanOrEqual(2)
      const blocker2 = document.createElement('style')
      blocker2.textContent = 'div:nth-child(1) { opacity: 1; }'
      document.head.append(blocker2)
      const mixedRef = withImmutableCapture(() => collectDomSnapshot(container, opts))
      blocker2.remove()
      expect(mixedSnap.glyphs).toEqual(mixedRef.glyphs)
      expect(mixedSnap.blocks).toEqual(mixedRef.blocks)
    } finally {
      container.remove()
      refContainer.remove()
      for (const s of removedStyles) document.head.append(s)
      document.createRange = origCreateRange
      Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
    }
  })
})

describe('dom-reader capture optimizations', () => {
  function installNativeEnv(
    measureText = (text: string) => ({ width: Array.from(text).length * 10 }),
  ) {
    const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const originalOffscreen = Object.getOwnPropertyDescriptor(window, 'OffscreenCanvas')
    const ctx = {
      canvas: { lang: '' },
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 8,
        fontBoundingBoxDescent: 2,
        ...measureText(text),
      }),
    }
    Object.defineProperty(window, 'CanvasRenderingContext2D', {
      configurable: true,
      value: function CanvasRenderingContext2D() {
        return undefined
      },
    })
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return { getContext: () => ctx }
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      get: () => ({
        status: 'loaded',
        size: 1,
        load: () => Promise.resolve([]),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })
    return {
      ctx,
      restore: () => {
        if (originalOffscreen) Object.defineProperty(window, 'OffscreenCanvas', originalOffscreen)
        else Reflect.deleteProperty(window, 'OffscreenCanvas')
        if (originalCanvas2D)
          Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
        else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
        if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
        else Reflect.deleteProperty(document, 'fonts')
      },
    }
  }

  it('Contract A: populates pendingMultiRoots on rootBgOnly (1 root rect) and skips when child [data-text-rect] exists', () => {
    const env = installNativeEnv()
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText = 'background-color: rgb(10, 20, 30); font: 16px TestContractA; color: #fff;'
    root.innerHTML = '<p data-text-block>Alpha</p><p data-text-block>Beta</p>'
    const blocks = Array.from(root.querySelectorAll('p')) as HTMLElement[]
    setBox(root, { left: 0, top: 0, width: 300, height: 100 })
    setBox(blocks[0]!, { left: 0, top: 0, width: 200, height: 24 })
    setBox(blocks[1]!, { left: 0, top: 32, width: 200, height: 24 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => {
          const t = range.startContainer as Text
          const p = t.parentElement!
          const top = p === blocks[0] ? 0 : 32
          return [domRect({ left: 0, top, width: t.data.length * 10, height: 24 })]
        },
      })
      return range
    })
    try {
      const base = withImmutableCapture(() => collectDomSnapshotIncremental(root, {}, null))
      expect(base.rects).toHaveLength(1)
      ;(blocks[0]!.firstChild as Text).data = 'Gamma'
      const inc = withImmutableCapture(() => collectDomSnapshotIncremental(root, {}, base))
      expect(isIncrementalSnapshot(inc)).toBe(true)
      expect(inc).toEqual(withImmutableCapture(() => collectDomSnapshot(root, {})))

      root.style.backgroundColor = 'transparent'
      blocks[0]!.setAttribute('data-text-rect', '')
      blocks[0]!.style.backgroundColor = 'rgb(20, 30, 40)'
      const baseChild = withImmutableCapture(() => collectDomSnapshotIncremental(root, {}, null))
      expect(baseChild.rects).toHaveLength(1)
      ;(blocks[0]!.firstChild as Text).data = 'Delta'
      const noMulti = withImmutableCapture(() => collectDomSnapshotIncremental(root, {}, baseChild))
      expect(isIncrementalSnapshot(noMulti)).toBe(false)
    } finally {
      env.restore()
      root.remove()
    }
  })

  it('Contract B & C: propagates withImmutableCapture across async Pretext/browser captures and refreshes snapEpoch', async () => {
    const env = installNativeEnv()
    const origGetCtxDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      value: () => env.ctx,
    })
    const root = document.body.appendChild(document.createElement('div'))
    root.setAttribute('data-text-block', '')
    root.style.cssText =
      'font: 16px PretextContractFont; line-height: 20px; color: #fff; width: 300px;'
    root.innerHTML = '<span>Hello </span><span>world</span>'
    setBox(root, { left: 0, top: 0, width: 300, height: 40 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => [
          domRect({
            left: 0,
            top: 0,
            width: ((range.startContainer as Text).data.length || 1) * 10,
            height: 20,
          }),
        ],
      })
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: () => domRect({ left: 0, top: 0, width: 60, height: 20 }),
      })
      return range
    })
    try {
      const p1 = await withImmutableCapture(() =>
        collectDomSnapshot(root, { layoutEngine: 'pretext', includeRootBackground: false }),
      )
      const p2 = await withImmutableCapture(() =>
        collectDomSnapshot(root, { layoutEngine: 'pretext', includeRootBackground: false }),
      )
      expect(p1.requests.length).toBeGreaterThan(0)
      expect(p2.requests.length).toBe(p1.requests.length)
      expect(snapshotsEqual(p1, p2)).toBe(true)

      const b = await withImmutableCapture(() =>
        collectDomSnapshot(root, { textShaping: 'browser', includeRootBackground: false }),
      )
      expect(b.textShaping).toBe('browser')
      expect(b.glyphs.length).toBeGreaterThan(0)
      expect(snapshotsEqual(b, b)).toBe(true)
    } finally {
      if (origGetCtxDesc) {
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', origGetCtxDesc)
      } else {
        Reflect.deleteProperty(HTMLCanvasElement.prototype, 'getContext')
      }
      env.restore()
      root.remove()
    }
  })

  it('hasOnlyStaticRules allows static nested rules while blocking colon/dynamic selectors and inherits closed <details> state', () => {
    const style = document.head.appendChild(document.createElement('style'))
    style.textContent = '@media all { p.c { color: rgb(250, 250, 250); } }'
    const root = document.body.appendChild(document.createElement('div'))
    root.innerHTML =
      '<p class="c" data-text-block>One</p><p class="c" data-text-block>One</p>' +
      '<details data-text-block><summary>Open</summary><p>Secret</p></details>' +
      '<details data-text-block><summary>Open</summary><p>Secret</p></details>'
    setBox(root, { left: 0, top: 0, width: 300, height: 120 })
    for (const el of Array.from(root.querySelectorAll('[data-text-block], summary, p'))) {
      setBox(el, { left: 0, top: 0, width: 100, height: 20 })
    }
    const textBoxes = new Map<Text, Box>()
    for (const el of Array.from(root.querySelectorAll('p, summary'))) {
      if (el.firstChild instanceof Text) {
        textBoxes.set(el.firstChild, { left: 0, top: 0, width: 40, height: 20 })
      }
    }
    installRangeLayout(textBoxes)
    const realGetCs = window.getComputedStyle.bind(window)
    const origGetCsDesc = Object.getOwnPropertyDescriptor(window, 'getComputedStyle')
    try {
      const csTargets: Element[] = []
      Object.defineProperty(window, 'getComputedStyle', {
        configurable: true,
        value: function (el: Element, pseudo?: string | null) {
          csTargets.push(el)
          return realGetCs(el, pseudo)
        },
      })
      const snapStatic = collectDomSnapshot(root, { includeRootBackground: false })
      const pCallsStatic = csTargets.filter((el) => el.classList.contains('c')).length
      expect(pCallsStatic).toBe(1)
      expect(snapStatic.requests.map((r) => r.character).join('')).not.toContain('S')

      for (const badRule of [
        '.c:hover { color: red; }',
        '.c::first-line { color: red; }',
        '.c::first-letter { color: red; }',
      ]) {
        style.textContent = badRule
        csTargets.length = 0
        collectDomSnapshot(root, { includeRootBackground: false })
        const pCallsBad = csTargets.filter((el) => el.classList.contains('c')).length
        expect(pCallsBad).toBe(2)
      }
    } finally {
      if (origGetCsDesc) Object.defineProperty(window, 'getComputedStyle', origGetCsDesc)
      else Reflect.deleteProperty(window, 'getComputedStyle')
      style.remove()
      root.remove()
    }
  })

  it('kernFastWords uses pairWidths cache without calling measureWordWidth on hits and skips single-line unkerned words', () => {
    // 1. Pair-cache-first skips pairCb and measureWordWidth when all adjacent pairs hit pairWidths.
    const widths = new Map<string, number>()
    const asciiWidths = new Float64Array(128).fill(-1)
    const pw = new Map<number, number>([[(65 << 7) | 86, 15]])
    const pairCb = vi.fn(() => 99)
    const wordCb = vi.fn(() => 99)
    asciiWidths[65] = 10
    asciiWidths[86] = 10
    const wc = scanFastWords('AV', '16px sans-serif', 0, widths, asciiWidths, () => 10)
    kernFastWords(
      wc,
      fastWStart,
      fastWEnd,
      fastWWidth,
      fastXs,
      fastCharW,
      '16px sans-serif',
      0,
      widths,
      pw,
      'AV',
      pairCb,
      wordCb,
    )
    expect(fastXs[1]).toBe(5)
    expect(fastWWidth[0]).toBe(15)
    expect(pairCb).not.toHaveBeenCalled()
    expect(wordCb).not.toHaveBeenCalled()

    // 2. Single-line fast text node skips kernFastWords when line matches unkerned width within 0.04.
    const measured: string[] = []
    const env = installNativeEnv((text) => {
      measured.push(text)
      return { width: Array.from(text).length * 10 }
    })
    const root = document.body.appendChild(document.createElement('div'))
    root.setAttribute('data-text-block', '')
    root.style.cssText = 'font: 16px SingleLineUnkernFont; color: #fff; width: 120px;'
    root.textContent = 'one two'
    setBox(root, { left: 0, top: 0, width: 120, height: 24 })
    let slowReads = 0
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: () => {
          slowReads++
          return domRect({ left: 0, top: 0, width: 10, height: 24 })
        },
      })
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => [domRect({ left: 0, top: 0, width: 70, height: 24 })],
      })
      return range
    })
    try {
      const snap = collectDomSnapshot(root, { includeRootBackground: false })
      expect(slowReads).toBe(0)
      expect(snap.glyphs).toHaveLength(6)
      expect(measured.some((m) => m.length === 2 && m !== 'Mg')).toBe(false)
    } finally {
      env.restore()
      root.remove()
    }
  })

  it('unlocks wordSpacing and fontKerning none fast path, falls back on expanding text-transform, and preserves visibility:visible inside hidden', () => {
    const measured: string[] = []
    const env = installNativeEnv((text) => {
      measured.push(text)
      return { width: Array.from(text).length * 10 }
    })
    let slowReads = 0
    let useClientRects = true
    const root = document.body.appendChild(document.createElement('div'))
    setBox(root, { left: 0, top: 0, width: 400, height: 200 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: () => {
          slowReads++
          const text = (range.startContainer as Text).data
          const ws =
            (range.startContainer as Text).parentElement?.style.wordSpacing === '4px' ? 4 : 0
          const spacesBefore = (text.slice(0, range.startOffset).match(/ /g) ?? []).length
          return domRect({
            left: range.startOffset * 10 + spacesBefore * ws,
            top: 0.25,
            width: Math.max(0, range.endOffset - range.startOffset) * 10,
            height: 20,
          })
        },
      })
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        get() {
          if (!useClientRects) return undefined
          return () => {
            const container = range.startContainer as Text
            const ws = container.parentElement?.style.wordSpacing === '4px' ? 4 : 0
            const data = container.data
            const spaces = (data.match(/ /g) ?? []).length
            return [
              domRect({
                left: 0,
                top: 0.25,
                width: Array.from(data).length * 10 + spaces * ws,
                height: 20,
              }),
            ]
          }
        },
      })
      return range
    })

    try {
      // wordSpacing and kerning: none unlock fast path
      const blk = root.appendChild(document.createElement('p'))
      blk.setAttribute('data-text-block', '')
      blk.style.cssText =
        'font: 16px UnlockFastFont; font-kerning: none; word-spacing: 4px; color: rgb(255, 255, 255);'
      blk.textContent = 'ab'
      setBox(blk, { left: 0, top: 0, width: 200, height: 20 })
      const fastSnap = collectDomSnapshot(root, { includeRootBackground: false })
      expect(slowReads).toBe(0)
      expect(fastSnap.glyphs.map((g) => g.glyphKey.split('\u0000')[1])).toEqual(['a', 'b'])
      expect(measured.some((m) => m === 'ab')).toBe(false)

      // wordSpacing parity with slow path (clone into a fresh block to bypass cachedBlockTemplates)
      blk.textContent = 'hi there'
      const fastWs = collectDomSnapshot(root, { includeRootBackground: false })
      expect(slowReads).toBe(0)
      useClientRects = false
      const slowBlk = blk.cloneNode(true) as HTMLElement
      blk.replaceWith(slowBlk)
      setBox(slowBlk, { left: 0, top: 0, width: 200, height: 20 })
      const slowWs = collectDomSnapshot(root, { includeRootBackground: false })
      expect(slowReads).toBeGreaterThan(0)
      expect(fastWs.glyphs.map((g) => g.originX)).toEqual(slowWs.glyphs.map((g) => g.originX))

      // ß -> SS expands length, so it falls back to slow path cleanly
      useClientRects = true
      slowReads = 0
      slowBlk.style.textTransform = 'uppercase'
      slowBlk.textContent = 'straße'
      const eszett = collectDomSnapshot(root, { includeRootBackground: false })
      expect(slowReads).toBeGreaterThan(0)
      expect(eszett.glyphs.map((g) => g.glyphKey.split('\u0000')[1]).join('')).toBe('STRASSE')

      // Hidden subtrees are skipped while visibility:hidden -> visibility:visible descendants still capture
      slowBlk.style.textTransform = 'none'
      slowBlk.innerHTML =
        '<script>s</script><style>.x{}</style>' +
        '<div style="display:none"><span class="skip-disp">d</span></div>' +
        '<div data-text-ignore><span class="skip-ig">i</span></div>' +
        '<div style="visibility:hidden"><span class="keep-vis" style="visibility:visible">v</span></div>'
      const pruned = collectDomSnapshot(root, { includeRootBackground: false })
      expect(pruned.glyphs.map((g) => g.glyphKey.split('\u0000')[1])).toEqual(['v'])

      // clusters.ts nonAscii / shaping range & snapshotsEqual custom key fallback
      expect(Array.from(glyphClusters('\u00e9\u0105\u0259'))).toEqual([
        '\u00e9',
        '\u0105',
        '\u0259',
      ])
      expect(isEmojiCandidate('©')).toBe(true)
      expect(isEmojiGrapheme('©')).toBe(false)
      expect(isEmojiCandidate('\u00e9')).toBe(false)
      expect(isEmojiCandidate('A')).toBe(false)
      expect(isEmojiGrapheme('A')).toBe(false)
      expect(isEmojiGrapheme('🚀')).toBe(true)
      expect(snapshotsEqual(pruned, pruned)).toBe(true)
      expect(snapshotsEqual({ ...pruned, customTag: 1 } as DomLayoutSnapshot, pruned)).toBe(false)
    } finally {
      env.restore()
      root.remove()
    }
  })

  it('captures plain HTML roots without data-text-block unless custom textSelector or ignoreSelector matches', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.style.cssText =
      'font: 10px/12px Arial; color: rgb(1, 2, 3); background-color: rgb(10, 20, 30)'
    root.innerHTML =
      '<h1>Hi</h1>' +
      '<p data-text-ignore>Skip</p>' +
      '<div data-text-rect style="background-color: rgb(40, 50, 60)"></div>'
    const h1 = root.querySelector('h1')!
    const rectEl = root.querySelector('[data-text-rect]')!
    setBox(root, { left: 0, top: 0, width: 120, height: 60 })
    setBox(h1, { left: 0, top: 0, width: 20, height: 12 })
    setBox(rectEl, { left: 0, top: 20, width: 40, height: 10 })
    const rangeBoxes = new Map<Text, Box>([
      [h1.firstChild as Text, { left: 0, top: 0, width: 20, height: 12 }],
    ])
    installRangeLayout(rangeBoxes)

    try {
      const plain = collectDomSnapshot(root)
      expect(plain.blocks).toHaveLength(1)
      expect(plain.glyphs.map((g) => g.glyphKey.split('\u0000')[1])).toEqual(['H', 'i'])
      expect(plain.rects).toHaveLength(2)

      // includeRootBackground: false keeps only explicit data-text-rect.
      const noRootBg = collectDomSnapshot(root, { includeRootBackground: false })
      expect(noRootBg.rects).toHaveLength(1)

      // Custom textSelector matching nothing does NOT fall back to root.
      const customNone = collectDomSnapshot(root, { textSelector: '[data-custom-block]' })
      expect(customNone.blocks).toEqual([])
      expect(customNone.glyphs).toEqual([])

      // Adding an explicit data-text-block disables implicit root fallback.
      const explicitP = document.createElement('p')
      explicitP.setAttribute('data-text-block', '')
      explicitP.textContent = 'Go'
      root.appendChild(explicitP)
      setBox(explicitP, { left: 0, top: 32, width: 20, height: 12 })
      rangeBoxes.set(explicitP.firstChild as Text, { left: 0, top: 32, width: 20, height: 12 })
      const explicitOnly = collectDomSnapshot(root, { includeRootBackground: false })
      expect(explicitOnly.blocks).toHaveLength(1)
      expect(explicitOnly.glyphs.map((g) => g.glyphKey.split('\u0000')[1])).toEqual(['G', 'o'])
      explicitP.remove()

      // Ignored root and whitespace-only root yield 0 glyphs.
      root.setAttribute('data-text-ignore', '')
      const ignoredRoot = collectDomSnapshot(root, { includeRootBackground: false })
      expect(ignoredRoot.blocks).toEqual([])
      expect(ignoredRoot.glyphs).toEqual([])
      root.removeAttribute('data-text-ignore')

      const wsRoot = document.body.appendChild(document.createElement('div'))
      wsRoot.textContent = '   \n\t  '
      setBox(wsRoot, { left: 0, top: 0, width: 80, height: 20 })
      const wsSnap = collectDomSnapshot(wsRoot, { includeRootBackground: false })
      expect(wsSnap.glyphs).toEqual([])
      wsRoot.remove()
    } finally {
      root.remove()
    }
  })

  it('supports incremental updates on plain HTML fallback roots and invalidates when data-text-block is added', () => {
    const env = installNativeEnv((text) => ({ width: Array.from(text).length * 10 }))
    const root = document.body.appendChild(document.createElement('div'))
    root.style.cssText = 'font: 16px IncPlainFont; color: rgb(255, 255, 255); width: 200px;'
    root.innerHTML = '<p>Alpha</p>'
    const p = root.firstElementChild as HTMLElement
    const t = p.firstChild as Text
    setBox(root, { left: 0, top: 0, width: 200, height: 24 })
    setBox(p, { left: 0, top: 0, width: 200, height: 24 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: () => domRect({ left: 0, top: 0, width: 10, height: 24 }),
      })
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => {
          const n = range.startContainer
          const len = n instanceof Text ? n.data.length : 0
          return [domRect({ left: 0, top: 0, width: len * 10, height: 24 })]
        },
      })
      return range
    })
    try {
      const first = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, { includeRootBackground: false }, null),
      )
      expect(first.blocks).toHaveLength(1)
      expect(hasIncrementalCache(first)).toBe(true)

      t.data = 'Bravo'
      const inc = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, { includeRootBackground: false }, first, new Set([t])),
      )
      expect(inc).not.toBeNull()
      expect(isIncrementalSnapshot(inc)).toBe(true)
      expect(inc.glyphs.map((g) => g.glyphKey.split('\u0000')[1]).join('')).toBe('Bravo')

      // Adding an explicit data-text-block attribute invalidates incremental cache to full capture.
      p.setAttribute('data-text-block', '')
      const full = withImmutableCapture(() =>
        collectDomSnapshotIncremental(root, { includeRootBackground: false }, inc, new Set([p])),
      )
      expect(isIncrementalSnapshot(full)).toBe(false)
      expect(full.blocks).toHaveLength(1)
    } finally {
      env.restore()
      root.remove()
    }
  })

  it('keeps collapsed space after inline closing tag across newline+indent in both fast and slow Range paths (</span>\\n  up)', () => {
    const env = installNativeEnv((text) => ({ width: Array.from(text).length * 10 }))
    let slowReads = 0
    const root = document.body.appendChild(document.createElement('div'))
    root.style.cssText = 'font: 16px CollapseNlFont; color: rgb(255, 255, 255); width: 600px;'
    root.innerHTML = '<p>plus <span>free cancellation</span>\n    up to 48 hours</p>'
    const p = root.firstElementChild as HTMLElement
    const firstNode = p.childNodes[0] as Text // "plus "
    const spanNode = p.querySelector('span')!.firstChild as Text // "free cancellation"
    const afterNode = p.childNodes[2] as Text // "\n    up to 48 hours"
    const afterOffset = firstNode.data.length * 10 + spanNode.data.length * 10 // 50 + 170 = 220

    setBox(root, { left: 0, top: 0, width: 600, height: 24 })
    setBox(p, { left: 0, top: 0, width: 600, height: 24 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: () => {
          slowReads++
          const n = range.startContainer
          if (n === firstNode) {
            return domRect({ left: range.startOffset * 10, top: 0, width: 10, height: 24 })
          }
          if (n === spanNode) {
            return domRect({ left: 50 + range.startOffset * 10, top: 0, width: 10, height: 24 })
          }
          if (n === afterNode) {
            // In Chrome, "\n    up to 48 hours" after <span> starts after the 10px collapsed space.
            return domRect({
              left: afterOffset + 10 + (range.startOffset - 5) * 10,
              top: 0,
              width: 10,
              height: 24,
            })
          }
          return domRect({ left: 0, top: 0, width: 0, height: 0 })
        },
      })
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => {
          const n = range.startContainer
          if (n === firstNode) return [domRect({ left: 0, top: 0, width: 50, height: 24 })]
          if (n === spanNode) return [domRect({ left: 50, top: 0, width: 170, height: 24 })]
          if (n === afterNode) {
            // Collapsed leading space (10px) + "up to 48 hours" (14 chars = 140px) = 150px.
            return [domRect({ left: afterOffset, top: 0, width: 150, height: 24 })]
          }
          return []
        },
      })
      return range
    })

    try {
      const snap = withImmutableCapture(() =>
        collectDomSnapshotIncremental(
          root,
          { includeRootBackground: false, textShaping: 'none' },
          null,
        ),
      )
      expect(slowReads).toBe(0)
      const chars = snap.glyphs.map((g) => g.glyphKey.split('\u0000')[1])
      const uIndex = chars.indexOf('u') // 'p','l','u','s' has 'u' earlier, find last 'u' in "hours" vs 'up':
      expect(chars.slice(0, 4).join('')).toBe('plus')
      const nGlyph = snap.glyphs[chars.lastIndexOf('n')]! // trailing 'n' of "cancellation"
      const uGlyph = snap.glyphs[chars.lastIndexOf('n') + 1]! // leading 'u' of "up"
      expect(uGlyph.glyphKey.split('\u0000')[1]).toBe('u')
      expect(uGlyph.originX - nGlyph.originX).toBe(20)
      expect(nGlyph.advance).toBe(20)
      expect(uGlyph.breakBefore).toBe('soft')
      expect(uIndex).toBe(2)

      // Reflow across a narrow container and back retains the collapsed word space.
      const narrow = reflowSnapshot(snap, 260)
      const wide = reflowSnapshot(narrow, 600)
      expect(wide.glyphs[chars.lastIndexOf('n') + 1]!.originX).toBe(uGlyph.originX)

      // Cached fast glyph path + incremental suffix fast path keep the exact same gap.
      firstNode.data = 'only '
      const inc = withImmutableCapture(() =>
        collectDomSnapshotIncremental(
          root,
          { includeRootBackground: false, textShaping: 'none' },
          snap,
          new Set([firstNode]),
        ),
      )
      expect(isIncrementalSnapshot(inc)).toBe(true)
      const incN = inc.glyphs[chars.lastIndexOf('n')]!
      const incU = inc.glyphs[chars.lastIndexOf('n') + 1]!
      expect(incU.originX - incN.originX).toBe(20)
      expect(incN.advance).toBe(20)
      expect(incU.breakBefore).toBe('soft')

      // Slow Range fallback path (forced via font-kerning: none with custom-font non-fast characters / text-transform fallback):
      p.style.textTransform = 'uppercase'
      const slowSnap = collectDomSnapshot(root, {
        includeRootBackground: false,
        textShaping: 'none',
      })
      expect(slowReads).toBeGreaterThan(0)
      const slowChars = slowSnap.glyphs.map((g) => g.glyphKey.split('\u0000')[1])
      const slowN = slowSnap.glyphs[slowChars.lastIndexOf('N')]!
      const slowU = slowSnap.glyphs[slowChars.lastIndexOf('N') + 1]!
      expect(slowU.glyphKey.split('\u0000')[1]).toBe('U')
      expect(slowU.originX - slowN.originX).toBe(20)
      expect(slowN.advance).toBe(20)
      expect(slowU.breakBefore).toBe('soft')
    } finally {
      env.restore()
      root.remove()
    }
  })

  it.each([
    ['takes room behind an icon', '<i style="display: inline-block"></i>\n  Save all\n', 30],
    [
      'takes none beside a float',
      '<i style="float: left; display: block">1</i> Save all <b>now</b>',
      20,
    ],
    // `::before { content: ''; display: inline-block; height: 100% }` centres text vertically.
    ['takes room behind generated content', '\n  Save all\n', 30],
    ['takes room there before a line break', '\n  Save all\n<br>now', 30],
    ['takes room there if the next word wraps', '\n  Save all <b>now</b>', 30, 24],
    ['takes none at the start of a paragraph', '\n  Save all <b>now</b>', 20],
  ])('asks the layout whether a space in front of a text %s', (_name, html, left, nextTop = 0) => {
    const env = installNativeEnv()
    const root = document.body.appendChild(document.createElement('div'))
    root.style.cssText = 'font: 16px LeadSpaceFont; color: rgb(255, 255, 255)'
    root.innerHTML = `<p data-sdf-block style="padding-left: 20px">${html}</p>`
    const text = Array.from(root.firstElementChild!.childNodes).find(
      (node) => node instanceof Text && node.data.includes('Save'),
    ) as Text
    for (const element of [root, root.firstElementChild!])
      setBox(element, { left: 0, top: 0, width: 600, height: 24 })
    const next = text.nextElementSibling
    if (next) setBox(next, { left: nextTop ? 0 : 110, top: nextTop, width: 30, height: 24 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const read = (at: number, width: number) => ({
        value: () => {
          const node = range.startContainer as Text
          const own = node === text
          const x = own ? at + (range.startOffset - text.data.search(/\S/)) * 10 : 0
          const bold = node.parentElement!.localName === 'b'
          const box = { left: bold && !nextTop ? 110 : 0, top: bold ? nextTop : 0 }
          return own
            ? domRect({ left: x, top: 0, width, height: 24 })
            : domRect({ ...box, width: node.data.length * 10, height: 24 })
        },
      })
      // The line of the text starts at 20 and is one space wider than its words.
      Object.defineProperties(range, {
        getBoundingClientRect: read(left, 10),
        getClientRects: {
          value: () =>
            range.startContainer === text
              ? [domRect({ left: 20, top: 0, width: 90, height: 24 })]
              : [read(left, 10).value()],
        },
      })
      return range
    })
    try {
      const options = { includeRootBackground: false }
      let snapshot = withImmutableCapture(() => collectDomSnapshotIncremental(root, options, null))
      const at = () => snapshot.glyphs.find(({ glyphKey }) => glyphKey.endsWith('S'))!.originX
      expect(at()).toBe(left)
      text.data = text.data.replace('all', 'one')
      snapshot = withImmutableCapture(() => collectDomSnapshotIncremental(root, options, snapshot))
      expect(isIncrementalSnapshot(snapshot)).toBe(!html.includes('<br>'))
      expect(at()).toBe(left)
    } finally {
      env.restore()
      root.remove()
    }
  })

  it.each([
    ['behind it', 'AVA now <b>more</b>', [0, 5, 10, 30, 40, 50]],
    ['in front of it', '<i style="display: inline-block"></i> AVA now', [10, 15, 20, 40, 50, 60]],
  ])('kerns a text whose kerning is as wide as the space %s', (_name, html, places) => {
    const width = (text: string) =>
      text.length * 10 - 5 * (text.match(/A(?=V)|V(?=A)/g)?.length ?? 0)
    const env = installNativeEnv((text) => ({ width: width(text) }))
    const root = document.body.appendChild(document.createElement('div'))
    root.style.cssText = 'font: 16px WideKerningFont'
    root.innerHTML = `<p data-sdf-block>${html}</p>`
    setBox(root, { left: 0, top: 0, width: 600, height: 24 })
    setBox(root.firstElementChild!, { left: 0, top: 0, width: 600, height: 24 })
    const createRange = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const box = (letter: boolean) => () => {
        const { data } = range.startContainer as Text
        const before = letter ? width(data.slice(0, range.startOffset + 1)) - 10 : 0
        const left = (data === 'more' ? 70 : 0) + before
        return domRect({ left, top: 0, width: letter ? 10 : width(data), height: 24 })
      }
      return Object.defineProperties(range, {
        getBoundingClientRect: { value: box(true) },
        getClientRects: { value: () => [box(false)()] },
      })
    })
    try {
      const options = { includeRootBackground: false }
      const { glyphs } = collectDomSnapshotIncremental(root, options, null)
      expect(glyphs.slice(0, 6).map(({ originX }) => originX)).toEqual(places)
    } finally {
      env.restore()
      root.remove()
    }
  })

  it('measures preformatted monospace lines in runs while retaining fractional Range positions', () => {
    const advance = 7.82666015625
    const env = installNativeEnv((text) => ({ width: text.length * advance }))
    const root = document.body.appendChild(document.createElement('pre'))
    const start = -345528
    const offset = 70.4375 + 1 / 64
    root.style.cssText = 'font: 13px/20px monospace; white-space: pre; direction: ltr'
    root.textContent = 'WebGPU  bindings\n  function render()'
    setBox(root, { left: start, top: 0, width: 768, height: 40 })
    const createRange = document.createRange.bind(document)
    const split = root.textContent.indexOf('\n')
    let reads = 0
    let fragmented = false
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const read = () => {
        reads++
        const row = range.startOffset > split ? 1 : 0
        const first = row ? split + 1 : 0
        const x = start + (row ? 0 : offset)
        const left = Math.fround(x + Math.floor((range.startOffset - first) * advance * 64) / 64)
        const right = Math.fround(x + Math.ceil((range.endOffset - first) * advance * 64) / 64)
        return domRect({ left, top: row * 20, width: right - left, height: 16 })
      }
      Object.defineProperties(range, {
        getClientRects: { value: () => (fragmented ? [read(), read()] : [read()]) },
        getBoundingClientRect: { value: read },
      })
      return range
    })
    try {
      const capture = (ws: string) => {
        const copy = root.cloneNode(true) as HTMLElement
        root.after(copy)
        copy.style.whiteSpace = ws
        setBox(copy, { left: start, top: 0, width: 768, height: 40 })
        reads = 0
        return collectDomSnapshot(copy, { includeRootBackground: false })
      }
      const reference = capture('pre-wrap')
      // Each letter, and the box of their line for the next capture.
      expect(reads).toBe(reference.glyphs.length + 1)
      expect(reference.glyphs.length).toBeGreaterThan(25)
      expect(capture('pre')).toEqual(reference)
      expect(reads).toBeLessThanOrEqual(4)
      fragmented = true
      expect(capture('pre')).toEqual(reference)
      expect(reads).toBeGreaterThanOrEqual(reference.glyphs.length)
    } finally {
      env.restore()
    }
  })

  it('hits runFastTextNode, lastFlatCache, and protoNw for white-space: normal single-line text while rejecting edge cases and preserving pre-wrap parity', () => {
    const env = installNativeEnv()
    const origGetCS = window.getComputedStyle.bind(window)
    const origCreateRange = document.createRange.bind(document)
    const removedStyles = [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]
    for (const s of removedStyles) s.remove()

    let computedCalls = 0
    let rangeCalls = 0
    let rangeBoxCalls = 0
    let clientRectLines = 1
    window.getComputedStyle = function (el: Element, pseudo?: string | null) {
      computedCalls++
      return origGetCS(el, pseudo)
    }
    document.createRange = function () {
      rangeCalls++
      const range = origCreateRange()
      Object.defineProperty(range, 'getClientRects', {
        configurable: true,
        value: () => {
          const p = (range.startContainer as Text).parentElement!
          const b = p.getBoundingClientRect()
          return Array.from({ length: clientRectLines }, (_, i) =>
            domRect({ left: b.left, top: b.top + 2 + i * 20, width: b.width, height: 16 }),
          )
        },
      })
      Object.defineProperty(range, 'getBoundingClientRect', {
        configurable: true,
        value: () => {
          rangeBoxCalls++
          const p = (range.startContainer as Text).parentElement!
          const b = p.getBoundingClientRect()
          return domRect({
            left: b.left + range.startOffset * 10,
            top: b.top + 2,
            width: 10,
            height: 16,
          })
        },
      })
      return range
    }

    const host = document.body.appendChild(document.createElement('div'))
    try {
      const opts = { includeRootBackground: false } as const
      const makeLabel = (text: string, width = text.length * 10, height = 20, ws = 'normal') => {
        const el = host.appendChild(document.createElement('div'))
        el.setAttribute('data-text-block', '')
        el.style.display = 'block'
        el.style.whiteSpace = ws
        el.style.fontFamily = 'sans-serif'
        el.style.fontSize = '16px'
        el.style.lineHeight = '20px'
        el.textContent = text
        setBox(el, { left: 0, top: 0, width, height })
        Object.defineProperty(el, 'scrollHeight', { configurable: true, value: height })
        return el
      }

      const l0 = makeLabel('00123')
      const l1 = makeLabel('45678')
      const l2 = makeLabel('12 34')
      withImmutableCapture(() => collectDomSnapshot(l0, opts))
      computedCalls = 0
      rangeCalls = 0
      const snap1 = withImmutableCapture(() => collectDomSnapshot(l1, opts))
      const snap2 = withImmutableCapture(() => collectDomSnapshot(l2, opts))
      expect(snap1.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe('45678')
      expect(snap2.glyphs.map((g) => g.glyphKey.at(-1)).join('')).toBe('1234')
      expect(computedCalls).toBe(0)
      expect(rangeCalls).toBe(0)

      // Edge cases that must miss lastFlatCache / runFastTextNode rather than corrupt layout:
      const overflowEl = makeLabel('ab cd', 50, 20)
      Object.defineProperty(overflowEl, 'scrollHeight', { configurable: true, value: 40 })
      computedCalls = 0
      withImmutableCapture(() => collectDomSnapshot(overflowEl, opts))
      expect(computedCalls).toBeGreaterThan(0)

      const scaled = makeLabel('99999')
      scaled.style.scale = '0.9'
      rangeCalls = 0
      withImmutableCapture(() => collectDomSnapshot(scaled, opts))
      expect(rangeCalls).toBeGreaterThan(0)

      const breakAll = makeLabel('88888', 50, 20)
      breakAll.style.wordBreak = 'break-all'
      Object.defineProperty(breakAll, 'scrollHeight', { configurable: true, value: 40 })
      computedCalls = 0
      rangeCalls = 0
      clientRectLines = 2
      withImmutableCapture(() => collectDomSnapshot(breakAll, opts))
      expect(computedCalls).toBeGreaterThan(0)
      expect(rangeCalls).toBeGreaterThan(0)

      const wrapWord = makeLabel('77777', 50, 40)
      wrapWord.style.overflowWrap = 'break-word'
      Object.defineProperty(wrapWord, 'scrollHeight', { configurable: true, value: 40 })
      computedCalls = 0
      rangeCalls = 0
      withImmutableCapture(() => collectDomSnapshot(wrapWord, opts))
      expect(computedCalls).toBeGreaterThan(0)
      expect(rangeCalls).toBeGreaterThan(0)

      const wrapped = makeLabel('wrap line', 90, 40)
      Object.defineProperty(wrapped, 'scrollHeight', { configurable: true, value: 40 })
      rangeCalls = 0
      withImmutableCapture(() => collectDomSnapshot(wrapped, opts))
      expect(rangeCalls).toBeGreaterThan(0)
      clientRectLines = 1

      // white-space: pre-wrap keeps Range quantization on the slow path for 1.5.0 parity.
      const preWrap = makeLabel('12345', 50, 20, 'pre-wrap')
      rangeBoxCalls = 0
      withImmutableCapture(() => collectDomSnapshot(preWrap, opts))
      expect(rangeBoxCalls).toBeGreaterThan(0)

      // Multi-block protoNw under default white-space: normal skips Range calls on siblings 1..3.
      const hud = document.body.appendChild(document.createElement('section'))
      hud.style.cssText = 'position:fixed;inset:0;font:16px sans-serif;line-height:20px;color:#111'
      setBox(hud, { left: 0, top: 0, width: 400, height: 200 })
      for (let i = 0; i < 4; i++) {
        const tag = hud.appendChild(document.createElement('div'))
        tag.setAttribute('data-text-block', '')
        tag.style.cssText = `position:absolute;left:${i * 80}px;top:0px`
        tag.textContent = `0001${i}`
        setBox(tag, { left: i * 80, top: 0, width: 50, height: 20 })
        Object.defineProperty(tag, 'scrollHeight', { configurable: true, value: 20 })
      }
      rangeCalls = 0
      const hudSnap = withImmutableCapture(() => collectDomSnapshot(hud, opts))
      expect(hudSnap.blocks).toHaveLength(4)
      expect(rangeCalls).toBe(1) // Only sibling 0 touches Range; siblings 1..3 use protoNw.
      hud.remove()
    } finally {
      window.getComputedStyle = origGetCS
      document.createRange = origCreateRange
      host.remove()
      env.restore()
      for (const s of removedStyles) document.head.appendChild(s)
    }
  })

  it('accelerates multi-span preformatted monospace chunks across lines, indent gaps, and non-ASCII runes', () => {
    const adv = 7.82666015625
    const adv64 = adv * 64
    const env = installNativeEnv((text) => ({ width: Array.from(text).length * adv }))
    const createRange = document.createRange.bind(document)
    const startX = -345528
    const startX64 = Math.round((startX + 1 / 64) * 64)
    let activePre: HTMLElement | null = null
    let reads = 0

    const posOf = (container: Node, offset: number) => {
      const walker = document.createTreeWalker(activePre!, NodeFilter.SHOW_TEXT)
      let row = 0
      let fragX64 = 0
      let cur = walker.nextNode() as Text | null
      while (cur) {
        const text = cur.data
        let segStart = 0
        while (segStart <= text.length) {
          let nl = text.indexOf('\n', segStart)
          if (nl < 0) nl = text.length
          const segLen = nl - segStart
          if (cur === container && offset <= nl) {
            return { row, fragX64, k: offset - segStart }
          }
          if (segLen > 0) fragX64 += Math.ceil(adv64 * segLen)
          if (nl === text.length) break
          row++
          fragX64 = 0
          segStart = nl + 1
        }
        cur = walker.nextNode() as Text | null
      }
      return { row, fragX64, k: 0 }
    }

    const rangeSpy = vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const read = () => {
        reads++
        const a = posOf(range.startContainer, range.startOffset)
        const b = posOf(range.endContainer, range.endOffset)
        const left = Math.fround((startX64 + a.fragX64 + Math.floor(adv64 * a.k)) / 64)
        const right = Math.fround((startX64 + b.fragX64 + Math.ceil(adv64 * b.k)) / 64)
        return domRect({ left, top: a.row * 20, width: right - left, height: 16 })
      }
      Object.defineProperties(range, {
        getClientRects: {
          value: () => {
            const a = posOf(range.startContainer, range.startOffset)
            const b = posOf(range.endContainer, range.endOffset)
            if (a.row !== b.row) {
              reads++
              return [read(), read()]
            }
            return [read()]
          },
        },
        getBoundingClientRect: { value: read },
      })
      return range
    })

    const host = document.body.appendChild(document.createElement('div'))
    try {
      const buildPre = (withNonAscii: boolean, whiteSpace: string) => {
        const pre = host.appendChild(document.createElement('pre'))
        pre.style.cssText = `font-family: monospace; font-size: 13px; line-height: 20px; white-space: ${whiteSpace}; direction: ltr`
        const s0 = pre.appendChild(document.createElement('span'))
        s0.className = 'k'
        s0.style.whiteSpace = whiteSpace
        s0.textContent = 'export'
        pre.appendChild(document.createTextNode(' const alpha = '))
        const s1 = pre.appendChild(document.createElement('span'))
        s1.className = 'n'
        s1.style.whiteSpace = whiteSpace
        s1.textContent = '1024'
        pre.appendChild(document.createTextNode(';\n  '))
        const s2 = pre.appendChild(document.createElement('span'))
        s2.className = 'k'
        s2.style.whiteSpace = whiteSpace
        s2.textContent = withNonAscii ? '▎ return ·' : 'return'
        pre.appendChild(document.createTextNode(' alpha '))
        const s3 = pre.appendChild(document.createElement('span'))
        s3.className = 's'
        s3.style.whiteSpace = whiteSpace
        s3.textContent = withNonAscii ? "'ok · bar ▎';" : "'ok';"
        pre.appendChild(
          document.createTextNode('\n  // next line\n  const beta = alpha + 1;\n  return beta;'),
        )
        setBox(pre, { left: startX, top: 0, width: 900, height: 100 })
        return pre
      }

      const asciiPreWrap = buildPre(false, 'pre-wrap')
      activePre = asciiPreWrap
      reads = 0
      const asciiRef = collectDomSnapshot(asciiPreWrap, { includeRootBackground: false })
      expect(reads).toBeGreaterThan(50)

      const asciiPre = buildPre(false, 'pre')
      activePre = asciiPre
      reads = 0
      const asciiFast = collectDomSnapshot(asciiPre, { includeRootBackground: false })
      expect(asciiFast).toEqual(asciiRef)
      expect(reads).toBeLessThanOrEqual(6)

      const unicodePreWrap = buildPre(true, 'pre-wrap')
      activePre = unicodePreWrap
      reads = 0
      const unicodeRef = collectDomSnapshot(unicodePreWrap, { includeRootBackground: false })

      const unicodePre = buildPre(true, 'pre')
      activePre = unicodePre
      reads = 0
      const unicodeFast = collectDomSnapshot(unicodePre, { includeRootBackground: false })
      expect(unicodeFast).toEqual(unicodeRef)
      // Calibration + end/widest probes plus 1 verify read per distinct non-ASCII rune (▎, ·).
      expect(reads).toBeLessThanOrEqual(8)
      expect(reads).toBeLessThan(unicodeRef.glyphs.length / 4)
    } finally {
      rangeSpy.mockRestore()
      host.remove()
      env.restore()
    }
  })

  it('falls back cleanly from preformatted monospace paths on layout/style edge cases', () => {
    const adv = 7.82666015625
    let wideW = false
    const env = installNativeEnv((text) => ({
      width: wideW && text.includes('W') ? text.length * adv + 3 : Array.from(text).length * adv,
    }))
    const origCreateRange = document.createRange.bind(document)
    let activePre: HTMLElement | null = null
    let reads = 0
    let jitter = 0

    const posOf = (container: Node, offset: number) => {
      const walker = document.createTreeWalker(activePre!, NodeFilter.SHOW_TEXT)
      let row = 0
      let col = 0
      let cur = walker.nextNode() as Text | null
      while (cur) {
        const text = cur.data
        const limit = cur === container ? offset : text.length
        for (let i = 0; i < limit; i++) {
          if (text.charCodeAt(i) === 10) {
            row++
            col = 0
          } else {
            col++
          }
        }
        if (cur === container) return { row, col }
        cur = walker.nextNode() as Text | null
      }
      return { row, col }
    }

    const rangeSpy = vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = origCreateRange()
      const read = () => {
        reads++
        const a = posOf(range.startContainer, range.startOffset)
        const b = posOf(range.endContainer, range.endOffset)
        const left = Math.fround(Math.floor(a.col * adv * 64) / 64) + jitter
        const right = Math.fround(Math.ceil(b.col * adv * 64) / 64) + jitter
        return domRect({ left, top: a.row * 20, width: right - left, height: 16 })
      }
      Object.defineProperties(range, {
        getClientRects: { value: () => [read()] },
        getBoundingClientRect: { value: read },
      })
      return range
    })

    const host = document.body.appendChild(document.createElement('div'))
    try {
      const makePre = (ws: string, extraCss = '') => {
        const pre = host.appendChild(document.createElement('pre'))
        pre.style.cssText = `font-family: monospace; font-size: 13px; line-height: 20px; white-space: ${ws}; direction: ltr; ${extraCss}`
        setBox(pre, { left: 0, top: 0, width: 700, height: 100 })
        return pre
      }

      const assertSlowFallback = (populate: (pre: HTMLElement) => void, extraCss = '') => {
        const preWrap = makePre('pre-wrap', extraCss)
        populate(preWrap)
        activePre = preWrap
        reads = 0
        const ref = collectDomSnapshot(preWrap, { includeRootBackground: false })

        const pre = makePre('pre', extraCss)
        populate(pre)
        activePre = pre
        reads = 0
        const got = collectDomSnapshot(pre, { includeRootBackground: false })
        expect(got).toEqual(ref)
        expect(reads).toBeGreaterThanOrEqual(ref.glyphs.length)
      }

      // 1. column-count: 2
      assertSlowFallback((pre) => {
        pre.textContent = 'line one aaaa\nline two bbbb\nline three cc'
      }, 'column-count: 2')

      // 2. Tab character inside lines
      assertSlowFallback((pre) => {
        pre.textContent = 'let\ta = 1;\nlet\tb = 2;\nreturn a + b;'
      })

      // 3. Non-monospace fallback glyph width (distinct font size avoids sharedMonoAdvances cache hit)
      wideW = true
      assertSlowFallback((pre) => {
        pre.style.fontSize = '15px'
        pre.textContent = 'Word one\nLine two\nLine three\nLine four'
      })
      wideW = false

      // 4. Inline padding with small spans (< 4 chars per span so tryPreMonoTextNode also skips)
      assertSlowFallback((pre) => {
        for (let r = 0; r < 4; r++) {
          const sp = pre.appendChild(document.createElement('span'))
          sp.style.whiteSpace = pre.style.whiteSpace
          sp.style.paddingLeft = '8px'
          sp.textContent = `a${r}`
          pre.appendChild(document.createTextNode('\n'))
        }
      })

      // 5. CSS float inside block
      assertSlowFallback((pre) => {
        const fl = pre.appendChild(document.createElement('span'))
        fl.style.whiteSpace = pre.style.whiteSpace
        fl.style.float = 'left'
        fl.textContent = 'flt'
        pre.appendChild(document.createTextNode('\nline two\nline three\nline four'))
      })

      // 6. Non-Blink rounding (sub-1/64 px shift)
      jitter = 0.005
      assertSlowFallback((pre) => {
        pre.textContent = 'const x = 1;\nconst y = 2;\nconst z = 3;'
      })
      jitter = 0

      // 7. ::before content: "x" via spied getComputedStyle
      const origGetCS = window.getComputedStyle.bind(window)
      const csSpy = vi.spyOn(window, 'getComputedStyle').mockImplementation((el, pseudo) => {
        const base = origGetCS(el)
        if (pseudo === '::before' || pseudo === '::after') {
          const content =
            pseudo === '::before' && el.classList.contains('has-before') ? '"x"' : 'none'
          return new Proxy(base, {
            get: (t, k) => {
              if (k === 'content') return content
              const v = Reflect.get(t, k, t) as unknown
              return typeof v === 'function' ? (v as (...a: unknown[]) => unknown).bind(t) : v
            },
          })
        }
        return base
      })
      try {
        assertSlowFallback((pre) => {
          pre.classList.add('has-before')
          pre.textContent = 'first line\nsecond line\nthird line'
        })
      } finally {
        csSpy.mockRestore()
      }
    } finally {
      rangeSpy.mockRestore()
      host.remove()
      env.restore()
    }
  })

  it('guards complex stylesheet selectors selectively in StyleGuard before falling back', () => {
    const env = installNativeEnv()
    const origGetCS = window.getComputedStyle.bind(window)
    const origCreateRange = document.createRange.bind(document)
    const removedStyles = [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]
    for (const s of removedStyles) s.remove()

    let csCalls = 0
    window.getComputedStyle = (el: Element, pseudo?: string | null) => {
      csCalls++
      return origGetCS(el, pseudo)
    }
    const rangeSpy = vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = origCreateRange()
      const read = () => domRect({ left: 0, top: 0, width: 10, height: 16 })
      Object.defineProperties(range, {
        getClientRects: { value: () => [read()] },
        getBoundingClientRect: { value: read },
      })
      return range
    })

    const host = document.body.appendChild(document.createElement('div'))
    const styleEl = document.head.appendChild(document.createElement('style'))
    try {
      const renderSample = (safeCount: number, btnCount: number) => {
        host.textContent = ''
        const root = host.appendChild(document.createElement('div'))
        root.style.cssText = 'font: 16px/20px sans-serif'
        setBox(root, { left: 0, top: 0, width: 600, height: 200 })
        for (let i = 0; i < safeCount; i++) {
          const safe = root.appendChild(document.createElement('span'))
          safe.className = 'safe'
          safe.textContent = `s${i}`
          setBox(safe, { left: i * 40, top: 0, width: 30, height: 20 })
        }
        for (let i = 0; i < btnCount; i++) {
          const btn = root.appendChild(document.createElement('span'))
          btn.className = 'btn'
          btn.textContent = `b${i}`
          setBox(btn, { left: i * 40, top: 20, width: 30, height: 20 })
        }
        for (const cls of ['card', 'row', 'a', 'b']) {
          for (let i = 0; i < 2; i++) {
            const el = root.appendChild(document.createElement('span'))
            el.className = cls
            el.textContent = cls
            setBox(el, { left: i * 40, top: 40, width: 30, height: 20 })
          }
        }
        return collectDomSnapshot(root, { includeRootBackground: false })
      }

      // Guardable selectors: :root (subtree != documentElement), :hover, ::before, :has(~), :first-child, +
      host.className = 'host'
      styleEl.textContent = [
        ':root { --k: 1; }',
        '.btn:hover { color: red; }',
        '.safe::before { content: "x"; }',
        '.card:has(~ .other) { color: blue; }',
        '.row:first-child { color: purple; }',
        '.a + .b { color: orange; }',
        '.outside + .host > .btn:hover { color: teal; }',
        '.outside + .miss > .safe:hover { color: pink; }',
      ].join('\n')
      csCalls = 0
      const baseSnap = renderSample(6, 2)
      expect(baseSnap.glyphs.length).toBeGreaterThan(20)
      const baseCalls = csCalls

      // Adding 4 more unblocked .safe spans shares style (0 extra getComputedStyle calls).
      csCalls = 0
      renderSample(10, 2)
      const moreSafeCalls = csCalls
      expect(moreSafeCalls).toBe(baseCalls)

      // Adding 4 more blocked .btn spans does NOT share style (increases getComputedStyle calls).
      csCalls = 0
      renderSample(6, 6)
      const moreBtnCalls = csCalls
      expect(moreBtnCalls).toBeGreaterThan(baseCalls)

      // Compare against completely unguarded (:is(...)) stylesheet — forces per-element getComputedStyle.
      styleEl.textContent = ':is(.a, .b) { color: green; }'
      csCalls = 0
      renderSample(6, 2)
      const unguardedIsCalls = csCalls
      expect(baseCalls).toBeLessThan(unguardedIsCalls)

      // Nested CSS rules also return null from buildStyleGuard cleanly.
      const prevSheetsDesc = Object.getOwnPropertyDescriptor(document, 'styleSheets')
      Object.defineProperty(document, 'styleSheets', {
        configurable: true,
        value: [
          {
            disabled: false,
            cssRules: [{ selectorText: '.safe', cssRules: [{ selectorText: '.inner:hover' }] }],
          },
        ],
      })
      try {
        csCalls = 0
        renderSample(6, 2)
        expect(baseCalls).toBeLessThan(csCalls)
      } finally {
        if (prevSheetsDesc) Object.defineProperty(document, 'styleSheets', prevSheetsDesc)
        else Reflect.deleteProperty(document, 'styleSheets')
      }
    } finally {
      rangeSpy.mockRestore()
      window.getComputedStyle = origGetCS
      styleEl.remove()
      host.remove()
      env.restore()
      for (const s of removedStyles) document.head.appendChild(s)
    }
  })

  it('preserves line counts and buffer parity across preformatted chunk, fast multi-line, and single-node fallback', () => {
    const adv = 8
    const env = installNativeEnv((text) => ({ width: text.length * adv }))
    const host = document.body.appendChild(document.createElement('div'))
    host.style.cssText = 'font: 16px/20px sans-serif'
    setBox(host, { left: 0, top: 0, width: 600, height: 300 })

    const makeBlocks = (ws: string) => {
      host.textContent = ''
      const preMulti = host.appendChild(document.createElement('pre'))
      preMulti.setAttribute('data-text-block', '')
      preMulti.style.cssText = `font: 13px/20px monospace; white-space: ${ws}; direction: ltr`
      preMulti.textContent = '\n  abc   \ndef  \n   \nxyz1'
      setBox(preMulti, { left: 10, top: 0, width: 400, height: 100 })

      const fastMulti = host.appendChild(document.createElement('div'))
      fastMulti.setAttribute('data-text-block', '')
      fastMulti.style.cssText = `font: 16px/20px sans-serif; white-space: ${ws}; direction: ltr`
      fastMulti.textContent = 'alpha\nbeta'
      setBox(fastMulti, { left: 10, top: 110, width: 400, height: 40 })

      const preSingle = host.appendChild(document.createElement('pre'))
      preSingle.setAttribute('data-text-block', '')
      preSingle.style.cssText = `font: 13px/20px monospace; white-space: ${ws}; direction: ltr`
      preSingle.textContent = 'mono  line'
      setBox(preSingle, { left: 10, top: 160, width: 400, height: 20 })
    }

    const createRange = document.createRange.bind(document)
    let reads = 0
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = createRange()
      const read = () => {
        reads++
        const tn = range.startContainer as Text
        const el = tn.parentElement!
        const box = el.getBoundingClientRect()
        const text = tn.data
        const prefix = text.slice(0, range.startOffset)
        const linesBefore = prefix.split('\n')
        const row = linesBefore.length - 1
        const startCol = linesBefore[row]!.length
        const segLines = text.slice(range.startOffset, range.endOffset).split('\n')
        const makeRect = (r: number, sc: number, len: number) =>
          domRect({
            left: Math.fround(box.left + (sc * adv * 64) / 64),
            top: box.top + r * 20,
            width: Math.fround((len * adv * 64) / 64),
            height: 16,
          })
        if (segLines.length > 1) {
          const out: DOMRect[] = []
          for (let li = 0; li < segLines.length; li++) {
            const lineStr = segLines[li]!
            const sc = li === 0 ? startCol : 0
            if (lineStr.length > 0) out.push(makeRect(row + li, sc, lineStr.length))
          }
          return out.length ? out : [makeRect(row, startCol, 0)]
        }
        return [makeRect(row, startCol, Math.max(0, range.endOffset - range.startOffset))]
      }
      Object.defineProperties(range, {
        getClientRects: { value: read },
        getBoundingClientRect: { value: () => read()[0]! },
      })
      return range
    })

    try {
      makeBlocks('pre-wrap')
      const reference = collectDomSnapshot(host, { includeRootBackground: false })
      expect(reference.lineCount).toBe(6)

      makeBlocks('pre')
      reads = 0
      const optimized = collectDomSnapshot(host, { includeRootBackground: false })
      expect(optimized.lineCount).toBe(reference.lineCount)
      expect(optimized.glyphs).toEqual(reference.glyphs)
      expect(reads).toBeLessThan(reference.glyphs.length)
    } finally {
      host.remove()
      env.restore()
    }
  })
})
