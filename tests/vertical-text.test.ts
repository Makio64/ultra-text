import { afterEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'
import { verticalForm, verticalMode, verticalTurn } from '../src/dom/vertical.js'
import { reflowSnapshot } from '../src/text/reflow.js'

interface Box {
  readonly left: number
  readonly top: number
  readonly width: number
  readonly height: number
}

const domRect = ({ left, top, width, height }: Box): DOMRect => ({
  x: left,
  y: top,
  left,
  top,
  width,
  height,
  right: left + width,
  bottom: top + height,
  toJSON: () => ({ left, top, width, height }),
})

/** A Range box per UTF-16 offset of each text node. */
function installLayout(boxes: ReadonlyMap<Text, readonly (Box | null)[]>): void {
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
    return range
  })
}

/** A canvas whose ideographs advance 20 px and the rest 12, with a 16 px ascent and 4 px descent. */
function installCanvas(): void {
  const context = {
    canvas: { lang: '' },
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    measureText: (text: string) => ({
      width: Array.from(text).reduce(
        (sum, c) => sum + (/[\u3000-\u9FFF\uFE10-\uFE1F]/.test(c) ? 20 : 12),
        0,
      ),
      actualBoundingBoxAscent: 14,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 16,
      fontBoundingBoxDescent: 4,
    }),
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
    context as unknown as CanvasRenderingContext2D,
  )
}

afterEach(() => {
  document.body.replaceChildren()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('vertical writing', () => {
  it('reads writing-mode and text-orientation', () => {
    expect(verticalMode('horizontal-tb', 'mixed')).toBe(0)
    expect(verticalMode('', '')).toBe(0)
    expect(verticalMode('vertical-rl', 'mixed')).toBe(1)
    expect(verticalMode('tb-rl', '')).toBe(1)
    expect(verticalMode('vertical-lr', 'upright')).toBe(2)
    expect(verticalMode('vertical-rl', 'sideways')).toBe(3)
    expect(verticalMode('sideways-rl', 'mixed')).toBe(3)
    expect(verticalMode('sideways-lr', 'mixed')).toBe(4)
  })

  it.each([
    ['漢', 0],
    ['か', 0],
    ['한', 0],
    ['😀', 0],
    ['。', 0],
    ['！', 0],
    ['A', 90],
    ['7', 90],
    ['ー', 90],
    ['「', 90],
    ['（', 90],
    ['…', 90],
    ['مر', 90],
  ])('stands %s %i degrees in mixed vertical text', (cluster, turn) => {
    expect(verticalTurn(1, cluster)).toBe(turn)
    expect(verticalTurn(2, cluster)).toBe(0)
    expect(verticalTurn(3, cluster)).toBe(90)
    expect(verticalTurn(4, cluster)).toBe(-90)
  })

  it('draws the vertical forms of the corner commas and full stop', () => {
    expect(['、', '。', '，', '漢'].map(verticalForm)).toEqual(['︑', '︒', '︐', '漢'])
  })

  it('captures upright and sideways glyphs in their columns, which reflow leaves alone', () => {
    installCanvas()
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block style="writing-mode: vertical-rl; font: 20px Test; color: #fff">日本AB、</p>'
    const block = root.firstElementChild as HTMLElement
    vi.spyOn(root, 'getBoundingClientRect').mockReturnValue(
      domRect({ left: 0, top: 0, width: 100, height: 200 }),
    )
    vi.spyOn(block, 'getBoundingClientRect').mockReturnValue(
      domRect({ left: 40, top: 0, width: 60, height: 200 }),
    )
    // One column 24 px wide at x 76: two ideographs, two letters turned, then the comma.
    installLayout(
      new Map([
        [
          block.firstChild as Text,
          [
            { left: 76, top: 0, width: 24, height: 20 },
            { left: 76, top: 20, width: 24, height: 20 },
            { left: 76, top: 40, width: 24, height: 12 },
            { left: 76, top: 52, width: 24, height: 12 },
            { left: 76, top: 64, width: 24, height: 20 },
          ],
        ],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    expect(snapshot.blocks[0]).toMatchObject({ vertical: true, linePitch: 0 })
    expect(
      snapshot.glyphs.map(({ glyphKey }) => snapshot.requests.find((r) => r.key === glyphKey)),
    ).toMatchObject([
      { character: '日' },
      { character: '本' },
      { character: 'A', rotation: 90 },
      { character: 'B', rotation: 90 },
      { character: '︑' },
    ])
    expect(snapshot.requests.find((r) => r.character === '日')).not.toHaveProperty('rotation')
    // Upright: centred across the column (88), the em box centred in the advance:
    // baseline (20 + 16 - 4) / 2 = 16 below the top. Turned: the pen 6 left of the centre
    // ((16 - 4) / 2) at the top of the advance.
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([78, 78, 82, 82, 78])
    expect(snapshot.glyphs.map(({ lineBottom }) => lineBottom)).toEqual([184, 164, 160, 148, 120])
    expect(snapshot.glyphs.every(({ baselineOffset }) => baselineOffset === 0)).toBe(true)
    expect(snapshot.glyphs.map(({ breakBefore }) => breakBefore)).toEqual([
      'soft',
      'none',
      'none',
      'none',
      'none',
    ])
    expect(snapshot.lineCount).toBe(1)
    const narrow = reflowSnapshot(snapshot, 30)
    expect(narrow.glyphs.map(({ originX }) => originX)).toEqual([78, 78, 82, 82, 78])
    expect(narrow.glyphs.map(({ lineBottom }) => lineBottom)).toEqual([184, 164, 160, 148, 120])
  })

  /** Captures a column of text whose letters have boxes of these heights. */
  const captureColumn = (text: string, css: string, heights: readonly number[]) => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = `<p data-sdf-block style='writing-mode: vertical-rl; font: 20px Test; ${css}'>${text}</p>`
    const block = root.firstElementChild!
    for (const element of [root, block]) {
      vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(
        domRect({ left: 0, top: 0, width: 100, height: 200 }),
      )
    }
    let top = 0
    const boxes = heights.map((height) => {
      top += height
      return { left: 76, top: top - height, width: 24, height }
    })
    installLayout(new Map([[block.firstChild as Text, boxes]]))
    return collectDomSnapshot(root, { includeRootBackground: false })
  }

  it.each([
    // The bracket is turned, so its pen is the top of its em: 10 above the box.
    ['a bracket whose empty half is trimmed', '。「あ', [20, 10, 20], '', [16, 10, 46]],
    // Their boxes end with the ink.
    ['a comma and a full stop cut in half', '、。」あ', [10, 10, 10, 20], '', [16, 26, 20, 46]],
    ['spacing after a letter', 'あ、「', [24, 24, 24], 'letter-spacing: 4px', [16, 40, 48]],
    // `palt` trims the bracket of a canvas, and not its box in vertical text.
    [
      'a bracket that a font setting makes narrow',
      'あ「あ',
      [20, 20, 20],
      'font-feature-settings: "palt"',
      [16, 30, 56],
    ],
    // Here a font of Latin text has the quote.
    ['a quote with room below it', '“あ', [20, 20], '', [0, 36]],
    // Both widths have the setting.
    [
      'a quote that a font setting makes wider',
      '“あ',
      [14, 20],
      'font-variation-settings: "wght" 900',
      [0, 30],
    ],
  ])('places %s', (_, text, heights, css, pens) => {
    installCanvas()
    const context = document.createElement('canvas').getContext('2d')!
    vi.stubGlobal(
      'OffscreenCanvas',
      class {
        getContext() {
          return context
        }
      },
    )
    // A canvas takes such settings from its element.
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
      this: HTMLCanvasElement,
    ) {
      const setting = (name: string) => this.style.getPropertyValue(`font-${name}-settings`)
      return {
        canvas: this,
        lang: 'inherit',
        measureText: (text: string) => {
          const metrics = context.measureText(text)
          let { width } = metrics
          if (setting('feature') === '"palt"') width /= 2
          if (setting('variation') === '"wght" 900') width += 2
          return Object.assign(metrics, { width })
        },
      } as unknown as CanvasRenderingContext2D
    } as never)
    const { glyphs } = captureColumn(text, css, heights)
    // From the top: the baseline of an upright letter is 16 below the start of its em, and the
    // pen of a turned one where its advance starts.
    expect(glyphs.map(({ lineBottom }) => 200 - lineBottom)).toEqual(pens)
  })

  it.each([
    ['"vert"', 'vertical-rl', 'normal'],
    // "vkna" draws another letter.
    ['"palt", "vpal", "vkrn" 0, "vkna"', 'vertical-rl', '"palt","vkna"'],
    // In a line of text Chrome moves the letters with them, as its canvas does.
    ['"palt", "vpal"', 'horizontal-tb', '"palt","vpal"'],
  ])('draws the letters of %s in %s with %s', (features, mode, drawn) => {
    installCanvas()
    const css = `font-feature-settings: ${features}; writing-mode: ${mode}`
    const { requests } = captureColumn('日', css, [20])
    expect(requests[0]!.font.featureSettings.replaceAll(', ', ',')).toBe(drawn)
  })

  it('turns every glyph of sideways-lr text counter-clockwise from the foot of its advance', () => {
    installCanvas()
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML =
      '<p data-sdf-block style="writing-mode: sideways-lr; font: 20px Test; color: #fff">日A</p>'
    const block = root.firstElementChild as HTMLElement
    vi.spyOn(root, 'getBoundingClientRect').mockReturnValue(
      domRect({ left: 0, top: 0, width: 100, height: 200 }),
    )
    vi.spyOn(block, 'getBoundingClientRect').mockReturnValue(
      domRect({ left: 0, top: 0, width: 24, height: 200 }),
    )
    installLayout(
      new Map([
        [
          block.firstChild as Text,
          [
            { left: 0, top: 180, width: 24, height: 20 },
            { left: 0, top: 168, width: 24, height: 12 },
          ],
        ],
      ]),
    )

    const snapshot = collectDomSnapshot(root, { includeRootBackground: false })

    expect(snapshot.requests.map(({ character, rotation }) => [character, rotation])).toEqual(
      expect.arrayContaining([
        ['日', -90],
        ['A', -90],
      ]),
    )
    // The pen 6 right of the column centre (12), at the foot of each advance.
    expect(snapshot.glyphs.map(({ originX }) => originX)).toEqual([18, 18])
    expect(snapshot.glyphs.map(({ lineBottom }) => lineBottom)).toEqual([0, 20])
  })
})
