import { afterEach, describe, expect, it, vi } from 'vitest'
import { collectDomSnapshot } from '../src/dom/snapshot.js'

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
