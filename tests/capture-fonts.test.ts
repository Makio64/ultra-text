import type { WebGPURenderer } from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as rasterize from '../src/atlas/rasterize.js'
import { TextBatch } from '../src/dom/TextBatch.js'
import { collectDomSnapshot } from '../src/dom/snapshot.js'

/** Every font a canvas was given. */
const fonts: string[] = []
const getContext = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')!

/** Letters are half an em wide; those of `Optical` are wider the smaller their optical size is. */
const contextOf = (canvas: { style?: CSSStyleDeclaration }) => {
  let font = ''
  const measureText = (text: string) => {
    const size = Number.parseFloat(/[\d.]+px/.exec(font)![0])
    const settings = canvas.style?.getPropertyValue('font-variation-settings') ?? ''
    const cut = Number(/"opsz" (\d+)/.exec(settings)?.[1] ?? size)
    return { width: text.length * size * (font.includes('Optical') ? 0.5 + 1 / cut : 0.5) }
  }
  return {
    canvas,
    lang: 'inherit',
    letterSpacing: '0px',
    get font() {
      return font
    },
    set font(value: string) {
      fonts.push((font = value))
    },
    measureText: measureText.bind(null),
  }
}

beforeEach(() => {
  // Captures share their fonts in a browser whose canvas is native: a bound function says so.
  const native = (value: unknown) =>
    function () {
      return value
    }.bind(null)
  vi.stubGlobal('OffscreenCanvas', native({ getContext: () => contextOf({}) }))
  vi.stubGlobal('CanvasRenderingContext2D', native(undefined))
  Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
    configurable: true,
    value(this: HTMLCanvasElement) {
      return contextOf(this)
    },
  })
  Object.defineProperty(document, 'fonts', {
    configurable: true,
    value: { status: 'loaded', size: 1 },
  })
  const box = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect')
  box.mockReturnValue(new DOMRect(0, 0, 200, 20))
  const createRange = document.createRange.bind(document)
  vi.spyOn(document, 'createRange').mockImplementation(() => {
    const range = createRange()
    const read = () =>
      new DOMRect(range.startOffset * 10, 0, (range.endOffset - range.startOffset) * 10, 20)
    return Object.defineProperties(range, {
      getBoundingClientRect: { value: read },
      getClientRects: { value: () => [read()] },
    })
  })
})

afterEach(() => {
  fonts.length = 0
  Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContext)
  Reflect.deleteProperty(document, 'fonts')
  document.body.replaceChildren()
})

const page = (font: string, lang = ''): HTMLElement => {
  const root = document.body.appendChild(document.createElement('section'))
  root.innerHTML = `<p data-sdf-block lang="${lang}" style="font: ${font}">Ab</p>`
  return root
}

describe('fonts that captures share', () => {
  it.each([
    ['of the page', ''],
    ['of its own', 'ja'],
  ])('gives Pretext a font it can set, after text measured in the language %s', async (_, lang) => {
    const root = page('16px sans-serif', lang)
    const { requests } = collectDomSnapshot(root)
    fonts.length = 0
    const pretext = await collectDomSnapshot(root, { layoutEngine: 'pretext' })
    expect(pretext.glyphs).toHaveLength(2)
    expect(fonts).toContain('normal 16px sans-serif')
    // A canvas ignores a font with the language behind it, or takes it for another family.
    expect(fonts.filter((font) => font.includes('\u0000'))).toEqual([])
    // And the other way around, the letters keep the font of their language.
    expect(collectDomSnapshot(root).requests).toEqual(requests)
  })

  it('keeps the letters of a font with optical sizes apart, and shares those of near sizes', () => {
    const letter = (font: string) => collectDomSnapshot(page(font)).requests[0]!
    const [small, near, large] = ['13px Optical', '16px Optical', '40px Optical'].map(letter)
    expect([small, near, large].map((request) => request?.font.opticalSize)).toEqual([17, 17, 40])
    expect(near?.key).toBe(small?.key)
    expect(large?.key).not.toBe(small?.key)
    // Any other font has the same letters at every size.
    expect(letter('16px Arial').font.opticalSize).toBeUndefined()
    expect(letter('16px Arial').key).toBe(letter('40px Arial').key)
  })

  it.each(['range', 'pretext'] as const)(
    'shares fallback glyphs across optical sizes while keeping Latin cuts distinct (%s)',
    async (layoutEngine) => {
      const root = document.body.appendChild(document.createElement('section'))
      root.lang = 'zh-Hans'
      root.innerHTML = [13, 20, 40]
        .map(
          (size) =>
            `<p data-sdf-block style="font: 200 ${size}px Optical">A\u5ead\u{1f33f}\u09151\ufe0f\u20e3</p>`,
        )
        .join('')
      const { requests } = await collectDomSnapshot(root, {
        // The first of them again as an extra letter.
        extraGlyphs: '\u77f3\u{1f344}\u5ead',
        layoutEngine,
      })
      const count = (letter: string) => requests.filter((r) => r.character === letter).length
      const letters = ['A', '\u5ead', '\u{1f33f}', '\u0915', '\u77f3', '\u{1f344}']
      expect(letters.map(count)).toEqual([3, 1, 1, 1, 1, 1])
      // A keycap starts with a digit, which alone has a drawing for each size.
      expect(count('1\ufe0f\u20e3')).toBe(1)
    },
  )

  it.each(['range', 'pretext'] as const)(
    'makes one font for all the letters that share it (%s)',
    async (layoutEngine) => {
      const root = document.body.appendChild(document.createElement('section'))
      root.innerHTML = '<p data-sdf-block style="font: 200 16px Optical">\u5ead\u82d4\u77f3</p>'
      const { requests } = await collectDomSnapshot(root, { layoutEngine })
      expect(requests).toHaveLength(3)
      expect(new Set(requests.map(({ font }) => font)).size).toBe(1)
    },
  )

  it('keeps distinct weights and languages when sharing a fallback glyph', () => {
    const root = document.body.appendChild(document.createElement('section'))
    root.innerHTML = ['ja', 'zh-Hans']
      .flatMap((lang) =>
        [200, 400].flatMap((weight) =>
          [20, 40].map(
            (size) =>
              `<p data-sdf-block lang="${lang}" style="font: ${weight} ${size}px Optical, serif">庭</p>`,
          ),
        ),
      )
      .join('')
    const { requests } = collectDomSnapshot(root)
    expect(requests.map(({ font }) => [font.weight, font.language])).toEqual([
      ['200', 'ja'],
      ['200', 'zh-Hans'],
      ['400', 'ja'],
      ['400', 'zh-Hans'],
    ])
  })

  it('reserves Latin cuts in a batch that starts with only fallback glyphs', async () => {
    const stop = new Error('stop before drawing')
    const draw = vi.spyOn(rasterize, 'rasterizeGlyphAtlas').mockRejectedValueOnce(stop)
    const items = [20, 40].map((size) => ({ text: '庭', css: `font: ${size}px Optical` }))
    await expect(
      TextBatch.create({} as WebGPURenderer, items, { extraGlyphs: 'A石' }),
    ).rejects.toBe(stop)
    const reserved = draw.mock.calls[0]![1]
    const root = page('20px Optical')
    root.innerHTML = items.map(({ css }) => `<p data-sdf-block style="${css}">庭A石</p>`).join('')
    expect(reserved.map((r) => r.key).sort()).toEqual(
      collectDomSnapshot(root).requests.map((r) => r.key),
    )
  })

  it('reserves extra letters in the fonts of its own text, not in those of others', () => {
    collectDomSnapshot(page('16px Arial'))
    const { requests } = collectDomSnapshot(page('16px Georgia'), { extraGlyphs: '1' })
    expect(requests.map(({ character, font }) => [character, font.family])).toEqual([
      ['1', 'Georgia'],
      ['A', 'Georgia'],
      ['b', 'Georgia'],
    ])
  })
})
