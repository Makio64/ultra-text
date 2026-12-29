import { describe, expect, it, vi } from 'vitest'

import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_UNCLIPPED,
  hasDecorations,
  isDomSnapshot,
  isUnclippedSnapshot,
  snapshotFlags,
} from '../src/dom/markup.js'
import { computeBlockLayout } from '../src/dom/snapshot.js'
import { reflowGlyphGeometryDirect } from '../src/text/directReflow.js'
import { UNIFORM_DEPTH } from '../src/text/geometryUtils.js'
import { createGlyphGeometry } from '../src/text/glyphGeometry.js'
import { updateGlyphGeometry } from '../src/text/glyphUpdates.js'
import {
  createReflowState,
  ensureReflowRuns,
  reflowSnapshot,
  reflowSnapshotWithState,
} from '../src/text/reflow.js'
import type { DomLayoutSnapshot, GlyphLayout, GlyphSlot, SdfAtlas } from '../src/types.js'

const ADVANCE = 10
const SPACE = 6
const PITCH = 20

/**
 * Lays out words the way a browser would at `width`, so the fixture itself is a
 * captured snapshot rather than hand-written numbers.
 */
function capture(words: readonly string[], width: number, blockLeft = 0): DomLayoutSnapshot {
  const glyphs: GlyphLayout[] = []
  const firstBaseline = 100
  let line = 0
  let penX = 0
  let lineHasWord = false

  for (const word of words) {
    const hard = word.startsWith('\n')
    const text = hard ? word.slice(1) : word
    const wordWidth = text.length * ADVANCE
    if (lineHasWord && (hard || penX + SPACE + wordWidth > width)) {
      line++
      penX = 0
      lineHasWord = false
    }
    const x = lineHasWord ? penX + SPACE : 0
    for (const [index, character] of Array.from(text).entries()) {
      glyphs.push({
        glyphKey: `face\u0000${character}`,
        fontSize: 16,
        originX: blockLeft + x + index * ADVANCE,
        lineBottom: firstBaseline - line * PITCH,
        advance: ADVANCE,
        block: 0,
        breakBefore: index === 0 ? (hard ? 'hard' : 'soft') : 'none',
        clip: [blockLeft, 0, blockLeft + width, 120],
        color: [1, 1, 1, 1],
        sequence: index,
        z: 0,
      })
    }
    penX = x + wordWidth
    lineHasWord = true
  }

  return {
    width,
    height: 120,
    glyphs,
    rects: [],
    blocks: [
      {
        left: blockLeft,
        firstBaseline,
        linePitch: PITCH,
        width,
        clip: [blockLeft, 0, blockLeft + width, 120],
      },
    ],
    requests: [],
    atlasSignature: 'face',
    lineCount: line + 1,
  }
}

function lines(snapshot: DomLayoutSnapshot): string[] {
  const byLine = new Map<number, GlyphLayout[]>()
  for (const glyph of snapshot.glyphs) {
    const bucket = byLine.get(glyph.lineBottom)
    if (bucket) bucket.push(glyph)
    else byLine.set(glyph.lineBottom, [glyph])
  }
  return [...byLine.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([, glyphs]) =>
      glyphs
        .slice()
        .sort((a, b) => a.originX - b.originX)
        .map((glyph) => glyph.glyphKey.slice(-1))
        .join(''),
    )
}

describe('reflowSnapshot', () => {
  it('preserves shaped runs at the captured width and requests a rebuild for other widths', () => {
    const snapshot = { ...capture(['hello'], 200), textShaping: 'browser' as const }
    expect(reflowSnapshot(snapshot, 200)).toBe(snapshot)
    expect(() => reflowSnapshot(snapshot, 100)).toThrow('requires a DOM rebuild')
  })
  it('reproduces the captured layout exactly when reflowed to the captured width', () => {
    const words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']
    const captured = capture(words, 200)
    const reflowed = reflowSnapshot(captured, 200)

    expect(lines(reflowed)).toEqual(lines(captured))
    expect(reflowed.height).toBe(captured.height)
    expect(reflowed.glyphs).toHaveLength(captured.glyphs.length)
    for (const [index, glyph] of reflowed.glyphs.entries()) {
      const original = captured.glyphs[index]!
      expect(glyph.originX).toBeCloseTo(original.originX, 6)
      expect(glyph.lineBottom).toBeCloseTo(original.lineBottom, 6)
    }
  })

  it('counts the captured lines by their pitch, however small the units are', () => {
    // Text of 12px/16px at 100 CSS pixels a unit: its lines are less than a quarter unit apart.
    const captured = capture(['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta'], 100)
    const small = (value: number): number => (value * 0.16) / PITCH
    const clip = captured.blocks[0]!.clip.map(small) as [number, number, number, number]
    const scaled: DomLayoutSnapshot = {
      ...captured,
      width: small(captured.width),
      height: small(captured.height),
      glyphs: captured.glyphs.map((glyph) => ({
        ...glyph,
        fontSize: 0.12,
        originX: small(glyph.originX),
        lineBottom: small(glyph.lineBottom),
        advance: small(glyph.advance),
        clip,
      })),
      blocks: [
        {
          ...captured.blocks[0]!,
          firstBaseline: small(100),
          linePitch: 0.16,
          width: small(100),
          clip,
        },
      ],
    }
    const reflowed = reflowSnapshot(scaled, scaled.width)
    expect(lines(reflowed)).toEqual(lines(captured))
    expect(reflowed.height).toBeCloseTo(scaled.height, 6)
  })

  it('measures the line pitch between lines, not between two fonts on one line', () => {
    const { glyphs, blocks, ...captured } = capture(['alpha', 'beta', 'gamma', 'delta'], 100)
    // `beta` is a smaller word: its box ends a pixel higher than the line's other letters.
    const mixed = glyphs.map((glyph, index) =>
      index >= 5 && index < 9
        ? { ...glyph, fontSize: 13, lineBottom: glyph.lineBottom + 1 }
        : glyph,
    )
    const { clip, width } = blocks[0]!
    const block = computeBlockLayout(
      mixed,
      0,
      0,
      width,
      clip,
      '20px',
      1,
      1,
      false,
      'left',
      'left',
      false,
    )
    expect(block.linePitch).toBe(PITCH)
    const snapshot = { ...captured, glyphs: mixed, blocks: [block] }
    expect(reflowSnapshot(snapshot, width).height).toBe(snapshot.height)
    expect(lines(reflowSnapshot(snapshot, 60))).toEqual(['alpha', 'beta', 'gamma', 'delta'])
  })

  it.each([115, 111])('keeps letters that sit lower than a later piece, at %i', (lineBottom) => {
    // As a price in two sizes, a drop cap, or a badge above its line.
    const captured = capture(['alpha', '\nbeta'], 200)
    const glyphs = captured.glyphs.map((glyph, index) =>
      index < 5 ? glyph : { ...glyph, originX: glyph.originX + 60, lineBottom },
    )
    const snapshot = {
      ...captured,
      glyphs,
      blocks: [{ ...captured.blocks[0]!, firstBaseline: lineBottom }],
    }
    const place = ({ originX, lineBottom }: GlyphLayout) => [originX, lineBottom]
    for (const width of [200, 80]) {
      expect(reflowSnapshot(snapshot, width).glyphs.map(place)).toEqual(glyphs.map(place))
    }
  })

  it.each([
    ['ltr', 'title2'],
    ['rtl', 'title2'],
    ['ltr', 'title 2'],
    ['rtl', 'title 2'],
  ] as const)(
    'keeps text raised in a heading much larger than the text around it, %s: %s',
    (direction, title) => {
      const captured = capture([...title.split(' '), '\nbeta'], 200)
      const glyphs = captured.glyphs.map((glyph, index) => ({
        ...glyph,
        ...(direction === 'rtl' && { originX: 200 - glyph.originX - glyph.advance }),
        ...(index < 5 && { fontSize: 48 }),
        ...(index === 5 && { fontSize: 40, lineBottom: 119 }),
      }))
      const snapshot = { ...captured, glyphs, blocks: [{ ...captured.blocks[0]!, direction }] }
      const place = ({ originX, lineBottom }: GlyphLayout) => [originX, lineBottom]
      for (const width of [200, 400]) {
        const left = direction === 'rtl' ? width - 200 : 0
        expect(reflowSnapshot(snapshot, width).glyphs.map(place)).toEqual(
          glyphs.map(({ originX, lineBottom }) => [originX + left, lineBottom]),
        )
      }
    },
  )

  it.each([
    ['a line close under large letters', 50, 0, 80, 23, 0],
    ['a narrow letter centred under a wide one', 10, 98, 80, 98, -20],
    ['the next column', 10, 100, 120, 12.6, 0],
  ])('starts a line with %s', (_, fontSize, originX, lineBottom, left, below) => {
    const centred = originX === 98
    const captured = capture(['n', centred ? '\ni' : 'i'], 200)
    const first = centred ? 95 : 0
    const snapshot: DomLayoutSnapshot = {
      ...captured,
      glyphs: [
        { ...captured.glyphs[0]!, fontSize, originX: first },
        { ...captured.glyphs[1]!, fontSize, originX, lineBottom, advance: 4 },
      ],
      blocks: [{ ...captured.blocks[0]!, textAlign: centred ? 'center' : 'left' }],
    }
    const { glyphs } = reflowSnapshot(snapshot, 300)
    const across = centred ? 50 : 0
    expect(glyphs[0]!.originX).toBe(first + across)
    expect(glyphs[1]!.originX).toBeCloseTo(left + across, 6)
    expect(glyphs[1]!.lineBottom - glyphs[0]!.lineBottom).toBe(below)
  })

  // Both letters are 20 px large. The second touches the first, or stands behind a space. The next
  // column joins the line where there is room for both.
  it.each([
    ['a lowered unit', 16, -14, -14],
    ['raised text', 10, 22, 22],
    ['the next column', 16, 22, 0],
    ['the next line, which ends where this one starts,', -10, -20, 0],
    ['raised text that runs the other way', -10, 12, 12],
  ] as const)('tells %s by its height', (_, originX, rise, below) => {
    const captured = capture(['n', 'i'], 200)
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      fontSize: 20,
      ...(index && { originX, lineBottom: 100 + rise }),
    }))
    const [first, second] = reflowSnapshot({ ...captured, glyphs }, 300).glyphs
    expect(second!.lineBottom - first!.lineBottom).toBe(below)
  })

  // As Chrome lays out "$49.99/mo", "72 kg lost", "$49/mo" and "$19.00 per month".
  it.each([
    ['raised cents', [24, 48, 48, 24, 24, 16, 16], [125, 100, 100, 125, 125, 107, 107]],
    ['a small unit', [96, 96, 96, 14, 14, 16, 16], [100, 100, 100, 97, 97, 117, 117]],
    ['a "$" at the top', [20, 72, 72, 72, 72, 16, 16], [155, 100, 100, 100, 100, 112, 112]],
    ['a raised "$" and cents', [16, 64, 64, 16, 16, 16, 16], [148, 100, 100, 148, 148, 110, 110]],
  ] as const)('keeps a price on its line with %s', (_, sizes, bottoms) => {
    const captured = capture(['price', 'mo'], 200)
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      fontSize: sizes[index]!,
      lineBottom: bottoms[index]!,
    }))
    for (const width of [200, 400]) {
      const placed = reflowSnapshot({ ...captured, glyphs }, width).glyphs
      expect(placed.map(({ lineBottom }) => lineBottom)).toEqual(bottoms)
    }
  })

  it.each(['ltr', 'rtl'] as const)('keeps raised cents beside a price in %s text', (direction) => {
    const captured = capture(['4990', '\nxi'], 200)
    // The digits run from left to right in both, and the cents end at the top of the price.
    const glyphs = captured.glyphs.map((glyph, index): GlyphLayout => {
      if (index > 3) return glyph
      if (index < 2) return { ...glyph, originX: 74 + index * 20, advance: 20, fontSize: 48 }
      const cents = {
        ...glyph,
        originX: 102 + index * 6,
        advance: 6,
        fontSize: 10,
        lineBottom: 142,
      }
      // Right-to-left text could break there.
      return direction === 'rtl' && index === 2
        ? { ...cents, breakBefore: 'soft', gapBefore: 0 }
        : cents
    })
    const blocks = [{ ...captured.blocks[0]!, direction, textAlign: 'center' as const }]
    const price = reflowSnapshot({ ...captured, glyphs, blocks }, 300).glyphs.slice(0, 4)
    expect(price.map(({ originX }) => originX)).toEqual([124, 144, 164, 170])
    expect(price.map(({ lineBottom }) => lineBottom)).toEqual([100, 100, 142, 142])
  })

  // A large number's box ends below its line, so the label under it stands little lower.
  it.each([
    ['centred', 'ltr', 'center', [87], [90, 100]],
    ['on the right', 'ltr', 'right', [148, 174], [190]],
    ['centred, right to left', 'rtl', 'center', [61, 87, 113], [100, 90]],
    ['centred, in a left-to-right language', 'rtl', 'center', [87], [80, 90, 100, 110]],
  ] as const)('keeps a label under its number, %s', (_, direction, textAlign, number, label) => {
    const captured = capture(['n'.repeat(number.length), `\n${'l'.repeat(label.length)}`], 200)
    const glyphs = captured.glyphs.map((glyph, index) =>
      index < number.length
        ? { ...glyph, originX: number[index]!, advance: 26, fontSize: 48 }
        : { ...glyph, originX: label[index - number.length]!, lineBottom: 92 },
    )
    const snapshot = {
      ...captured,
      glyphs,
      blocks: [{ ...captured.blocks[0]!, direction, textAlign }],
    }
    const place = ({ originX, lineBottom }: GlyphLayout) => [originX, lineBottom]
    expect(reflowSnapshot(snapshot, 200).glyphs.map(place)).toEqual(glyphs.map(place))
    const wider = textAlign === 'center' ? 50 : 100
    expect(reflowSnapshot(snapshot, 300).glyphs.map(place)).toEqual(
      glyphs.map(({ originX, lineBottom }) => [originX + wider, lineBottom]),
    )
  })

  // Padding, the other boxes of a row or a corner of its own hold text off its aligned place.
  it.each([
    ['a padded button', 'ltr', 'right', 'xi', [164]],
    ['a button with an icon', 'ltr', 'center', 'xi', [96]],
    ['a row of boxes', 'ltr', 'center', 'xi rho n', [62, 88, 124]],
    ['a row at the far edge', 'ltr', 'right', 'xi rho', [144, 170]],
    ['a row, right to left', 'rtl', 'center', 'ix ohr', [118, 72]],
    ['a row at the left edge, right to left', 'rtl', 'left', 'ix ohr', [36, 0]],
    ['a word and the badge in its corner', 'ltr', 'center', 'xi n', [90, 190]],
  ] as const)('keeps %s in its place', (_, direction, textAlign, text, lefts) => {
    const boxes = text.split(' ')
    const xs = boxes.flatMap((box, at) => Array.from(box, (_, i) => lefts[at]! + i * ADVANCE))
    const captured = capture(
      boxes.map((box) => `\n${box}`),
      200,
    )
    const snapshot = {
      ...captured,
      glyphs: captured.glyphs.map((glyph, i) => ({ ...glyph, originX: xs[i]!, lineBottom: 100 })),
      blocks: [{ ...captured.blocks[0]!, direction, textAlign }],
    }
    const across = textAlign === 'center' ? 50 : textAlign === 'right' ? 100 : 0
    for (const width of [200, 300]) {
      const by = width === 300 ? across : 0
      const placed = reflowSnapshot(snapshot, width).glyphs
      expect(placed.map(({ originX }) => originX)).toEqual(xs.map((x) => x + by))
      expect(placed.every(({ lineBottom }) => lineBottom === 100)).toBe(true)
    }
  })

  it.each([
    ['a padded button', 'ltr', 'right', 164, [100, 30], [64, 0]],
    ['the first box of a row', 'ltr', 'center', 16, [190, 100], [11, 0]],
    ['a badge in the corner', 'ltr', 'center', 190, [150, 80], [140, 70]],
    ['a badge over the corner', 'ltr', 'center', 198, [150, 80], [148, 78]],
    ['a badge in the left corner', 'rtl', undefined, 4, [198, 100], [2, 0]],
    ['a column that hangs out', 'rtl', undefined, -5, [200, 150], [-5, -5]],
  ] as const)('keeps %s in a narrower block', (_, direction, textAlign, left, widths, places) => {
    const captured = capture(['n', '\no'], 200)
    const [glyph, below] = captured.glyphs
    const block = { ...captured.blocks[0]!, direction, ...(textAlign && { textAlign }) }
    const snapshot = {
      ...captured,
      glyphs: [{ ...glyph!, originX: left }, below!],
      blocks: [block],
    }
    expect(widths.map((width) => reflowSnapshot(snapshot, width).glyphs[0]!.originX)).toEqual(
      places,
    )
  })

  // Lines of 80, 70 and 60 px. The first two or the last two make one of 156 or 136 px.
  it.each([
    ['an icon before the first line', 'ltr', [8, 0, 0], 180, [20, 60]],
    ['an icon before the first line', 'rtl', [-8, 0, 0], 180, [4, 60]],
    ['an icon that has no room beside the first line', 'ltr', [8, 0, 0], 160, [2, 50]],
    ['an icon behind the last line', 'ltr', [0, 0, -8], 155, [37.5, 1.5]],
    ['an icon behind the last line', 'rtl', [0, 0, 8], 155, [37.5, 17.5]],
    ['padding around all lines', 'ltr', [8, 8, 8], 180, [20, 68]],
    ['padding, and an icon behind the last line', 'ltr', [-4, -4, -12], 180, [8, 48]],
  ] as const)('moves only the line beside it for %s, %s', (_, direction, off, width, lefts) => {
    const rtl = direction === 'rtl'
    const captured = rangeCapture(['abcdefgh', 'ijklmno', 'pqrstu'], 100, 'center', { rtl })
    const glyphs = captured.glyphs.map((glyph) => ({
      ...glyph,
      originX: glyph.originX + off[(100 - glyph.lineBottom) / PITCH]!,
    }))
    const edges = lineEdges(reflowSnapshot({ ...captured, glyphs }, width))
    expect(edges.map(({ left }) => left)).toEqual(lefts)
  })

  it('centres the lines between an icon before the first and one behind the last', () => {
    const captured = rangeCapture(['abcdefgh', 'ijklmno', 'pqrst', 'uvwxyzab'], 100, 'center')
    const off = [8, 0, 0, -8]
    const glyphs = captured.glyphs.map((glyph) => ({
      ...glyph,
      originX: glyph.originX + off[(100 - glyph.lineBottom) / PITCH]!,
    }))
    const edges = lineEdges(reflowSnapshot({ ...captured, glyphs }, 140))
    expect(edges.map(({ left }) => left)).toEqual([38, 7, 22])
  })

  it('centres a word that was too wide for its block', () => {
    const captured = capture(['headline'], 60)
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'center' as const }]
    const placed = reflowSnapshot({ ...captured, blocks }, 300).glyphs
    expect(placed[0]!.originX).toBe(110)
  })

  it('keeps moved text in place whose widest line hangs out of its block', () => {
    const captured = rangeCapture(['abcdefghi', 'jklmn'], 100, 'center')
    const glyphs = captured.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 8 }))
    const placed = reflowSnapshot({ ...captured, glyphs }, 100).glyphs
    expect(placed.map(({ originX }) => originX)).toEqual(glyphs.map(({ originX }) => originX))
  })

  it('keeps the padding of a last line that has an alignment of its own', () => {
    const captured = capture(['xi'], 200)
    const glyphs = captured.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 172 }))
    const alignment = { textAlign: 'center', textAlignLast: 'right' } as const
    const blocks = [{ ...captured.blocks[0]!, ...alignment }]
    for (const width of [200, 300]) {
      const placed = reflowSnapshot({ ...captured, glyphs, blocks }, width).glyphs
      expect(placed[0]!.originX).toBe(width - 28)
    }
  })

  it.each([
    ['ltr', undefined, 0],
    ['ltr', 'center', 50],
    ['ltr', 'right', 100],
    ['rtl', undefined, 100],
    ['rtl', 'center', 50],
  ] as const)('keeps the padding of boxes in a line, %s and %s', (direction, textAlign, across) => {
    // "xi" stands in a box with 8 px of padding on both sides, behind a space and before "n".
    const captured = capture(['an', 'xin', 'ok'], 200)
    const glyphs = captured.glyphs.map((glyph, index) => {
      const x = glyph.originX + (index < 2 ? 0 : index < 4 ? 8 : 16)
      return {
        ...glyph,
        originX: direction === 'rtl' ? 190 - x : x,
        ...((index === 2 || index === 5) && { gapBefore: SPACE }),
      }
    })
    const blocks = [{ ...captured.blocks[0]!, direction, ...(textAlign && { textAlign }) }]
    // The same behind a no-break space.
    const joined = glyphs.map((glyph) => ({ ...glyph, breakBefore: 'none' as const }))
    for (const [width, by] of [
      [200, 0],
      [300, across],
    ] as const) {
      for (const letters of [glyphs, joined]) {
        const placed = reflowSnapshot({ ...captured, glyphs: letters, blocks }, width).glyphs
        expect(placed.map(({ originX }) => originX)).toEqual(
          glyphs.map(({ originX }) => originX + by),
        )
      }
    }
  })

  it.each([
    ['ltr', 'left', [20, 30, 0, 10], 0],
    ['rtl', 'right', [30, 20, 30, 20], 290],
  ] as const)('starts a last line at the edge of its block, %s', (direction, last, xs, edge) => {
    // The first line is centred and stands 10 px off its place.
    const captured = capture(['ab', 'cd'], 40)
    const glyphs = captured.glyphs.map((glyph, index) => ({ ...glyph, originX: xs[index]! }))
    const alignment = { direction, textAlign: 'center', textAlignLast: last } as const
    const blocks = [{ ...captured.blocks[0]!, ...alignment }]
    expect(reflowSnapshot({ ...captured, glyphs, blocks }, 300).glyphs[0]!.originX).toBe(edge)
  })

  it('keeps a letter in place that lies over the start of its word', () => {
    const captured = capture(['abc'], 28)
    const xs = [6.5, 16.5, 1.5]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: xs[index]!,
      advance: index === 1 ? -15 : ADVANCE,
    }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'center' as const }]
    for (const width of [28, 100]) {
      const [a, b, c] = reflowSnapshot({ ...captured, glyphs, blocks }, width).glyphs
      expect([b!.originX - a!.originX, c!.originX - a!.originX]).toEqual([10, -5])
    }
  })

  it('keeps a centred phrase of the other direction inside its block', () => {
    const captured = capture(['abc', 'de'], 200)
    const glyphs = captured.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 70 }))
    const blocks = [
      { ...captured.blocks[0]!, direction: 'rtl' as const, textAlign: 'center' as const },
    ]
    for (const width of [200, 100]) {
      const xs = reflowSnapshot({ ...captured, glyphs, blocks }, width).glyphs.map(
        ({ originX }) => originX,
      )
      expect(Math.min(...xs)).toBeGreaterThanOrEqual(width / 2 - 30)
      expect(Math.max(...xs)).toBeLessThan(width / 2 + 30)
    }
  })

  it('keeps a centred line in place whose words stand low and high', () => {
    const captured = rangeCapture(['2bn', 'c', 'd'], 200, 'center')
    const sizes = [8, 16, 8, 12, 16]
    const rises = [-2, 0, -2, 9, 0]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      fontSize: sizes[index]!,
      lineBottom: glyph.lineBottom + rises[index]!,
      ...(index === 3 && { gapBefore: SPACE }),
    }))
    for (const [width, by] of [
      [200, 0],
      [300, 50],
    ] as const) {
      const { glyphs: placed } = reflowSnapshot({ ...captured, glyphs }, width)
      for (const [index, { originX, lineBottom }] of placed.entries()) {
        expect(originX).toBeCloseTo(glyphs[index]!.originX + by)
        expect(lineBottom).toBeCloseTo(glyphs[index]!.lineBottom)
      }
    }
  })

  it('gives the captured letters back at the captured width, wherever they stand', () => {
    const captured = capture(['alpha', 'beta', 'gamma', '\ndelta'], 100)
    // As a script may move them: no line break explains these places.
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: ((index * 37) % 90) + 0.3,
      lineBottom: glyph.lineBottom + ((index * 7) % 5),
    }))
    const placed = reflowSnapshot({ ...captured, glyphs }, 100)
    const place = ({ originX, lineBottom }: GlyphLayout) => [originX, lineBottom]
    expect(placed.glyphs.map(place)).toEqual(glyphs.map(place))
    expect([placed.height, placed.lineCount]).toEqual([captured.height, captured.lineCount])
  })

  // The largest letters of a line stand on it, however few they are and wherever they come. The
  // rest has the size of the next line.
  it.each([
    ['cents', ['49', '99', 'per'], [48, 16, 16], [0, 17, 0]],
    ['more letters than the price has', ['49', 'per', 'user'], [48, 16, 16], [0, 17, 17]],
    ['text in front of the price', ['from', '49', 'per'], [16, 48, 16], [17, 0, 0]],
  ] as const)('stands the next line at its height behind raised %s', (_, words, sizes, rises) => {
    const captured = capture([...words, '\nbilled'].join(' ').replace('\n', '').split(' '), 110)
    const wordOf = captured.glyphs.map((glyph, index) =>
      captured.glyphs.slice(0, index + 1).reduce((n, g) => n + +(g.breakBefore === 'soft'), -1),
    )
    const glyphs = captured.glyphs.map((glyph, index) => {
      const word = wordOf[index]!
      const rise = rises[word] ?? 0
      return {
        ...glyph,
        fontSize: sizes[word] ?? 16,
        lineBottom: (word < 3 ? 100 : 80) + rise,
        baselineOffset: 3,
        // Raised text is glued to what stands before it.
        ...(rise && word && { breakBefore: 'none' as const }),
      }
    })
    const downs = (width: number): number[] => {
      const { height, glyphs: placed } = reflowSnapshot({ ...captured, glyphs }, width)
      return placed.map(({ lineBottom }) => height - lineBottom)
    }
    const line = glyphs.filter((_, index) => wordOf[index]! < 3).map((g) => 120 - g.lineBottom)
    expect(downs(120)).toEqual([...line, ...Array<number>(6).fill(40)])
    expect(downs(300)).toEqual([...line, ...Array<number>(6).fill(20)])
  })

  // Firefox and Safari captures hold no baselines, only how low each font reaches.
  it.each([
    ['with', [3, 5]],
    ['without', []],
  ] as const)('stands two fonts of one size on the same baseline, %s baselines', (_, offsets) => {
    // The second font reaches 2 px lower. Most letters of the last line are in it.
    const captured = capture(['aaa', 'b', 'bbb'], 60)
    const glyphs = captured.glyphs.map((glyph, index) => {
      const second = +(index > 2)
      const baselineOffset = offsets[second]
      return {
        ...glyph,
        glyphKey: `face${second}\u0000${glyph.glyphKey.slice(-1)}`,
        lineBottom: glyph.lineBottom - 2 * second,
        ...(baselineOffset !== undefined && { baselineOffset }),
      }
    })
    const placed = reflowSnapshot({ ...captured, glyphs }, 200).glyphs
    expect(placed.map(({ lineBottom }) => lineBottom)).toEqual([80, 80, 80, 78, 78, 78, 78])
  })

  it('stands the lines below a large first letter as its own letters do, without baselines', () => {
    // The large letter reaches 4 px lower than those beside it.
    const captured = capture(['Tab', 'cd', 'ef', 'gh'], 60)
    const glyphs = captured.glyphs.map((glyph, index) =>
      index ? glyph : { ...glyph, fontSize: 32, lineBottom: 96 },
    )
    const { height, glyphs: placed } = reflowSnapshot({ ...captured, glyphs }, 90)
    expect(placed.map(({ lineBottom }) => height - lineBottom)).toEqual([
      24, 20, 20, 20, 20, 20, 20, 40, 40,
    ])
  })

  it.each([
    ['with', { baselineOffset: 3 }],
    ['without', {}],
  ])('keeps a raised note raised that wraps on lines of its own, %s baselines', (_, offset) => {
    // Its lines are 6 px taller than the others, by as much as it is raised.
    const captured = capture(['ab', 'cd', 'efgh', 'ijkl', 'mn', 'op'], 50)
    const bottoms = [100, 80, 54, 28]
    const glyphs = captured.glyphs.map((glyph, index) => {
      const note = index > 1 && index < 12
      const line = (100 - glyph.lineBottom) / PITCH
      return {
        ...glyph,
        ...offset,
        ...(note && { fontSize: 12 }),
        lineBottom: bottoms[line]! + (note && line === 0 ? 6 : 0),
      }
    })
    const { glyphs: placed, height } = reflowSnapshot({ ...captured, glyphs }, 500)
    expect(placed.map(({ lineBottom }) => height - lineBottom)).toEqual([
      20,
      20,
      ...Array<number>(10).fill(14),
      ...Array<number>(4).fill(20),
    ])
  })

  // Words with their size, their height above the baseline, and a 1 for those of a second font, which
  // reach 2 px lower than others. Large letters reach 4 px lower. A slash ends a line.
  it.each([
    ['a raised note', 'ab c:12:6 / de:12 / fg:12', [100, 80, 59]],
    ['a lowered one', 'ab c:12:-4 / de:12 / fg:12', [100, 80, 60]],
    ['one raised a little', 'ab c:12:3 / de:12 / fg:12', [100, 80, 60]],
    ['a tiny raised one', 'ab c:8:6 / de:8 / fg:8', [100, 80, 60]],
    ['a note above a tall line', 'ab c:12:6 / de / fg', [100, 80, 50]],
    ['a large letter and another font', 'T:32 ab / cdef:16:0:1 g / hi', [100, 80, 60]],
    ['small text before a large word', 'ab:12 / cd:12 X:32 / ef:12', [100, 70, 50]],
  ] as const)('keeps the height of every letter after %s, without baselines', (_, text, bases) => {
    const { glyphs: like, ...captured } = capture(['a', 'b'], 60)
    const heights: number[] = []
    const glyphs = text.split(' / ').flatMap((words, line) => {
      let x = 0
      return words.split(' ').flatMap((word) => {
        const [letters, ...numbers] = word.split(':')
        const [fontSize = 16, up = 0, font = 0] = numbers.map(Number)
        x += SPACE
        return Array.from(letters!, (character, index): GlyphLayout => {
          x += ADVANCE
          heights.push(up - 4 - 2 * font - (fontSize > 16 ? 4 : 0))
          return {
            ...like[+(index > 0)]!,
            glyphKey: `face${font}\u0000${character}`,
            fontSize,
            originX: x - ADVANCE - SPACE,
            lineBottom: bases[line]! + heights.at(-1)!,
            breakBefore: index ? 'none' : 'soft',
          }
        })
      })
    })
    const placed = reflowSnapshot({ ...captured, glyphs }, 1000).glyphs
    const below = placed.map(({ lineBottom }) => lineBottom - placed[0]!.lineBottom + heights[0]!)
    expect(below).toEqual(heights)
  })

  it.each([
    ['a forced break', 0, 'hard'],
    ['the end of a block', 1, 'soft'],
  ] as const)('raises no text behind %s as high as the note before it', (_, block, breakBefore) => {
    const captured = capture(['ab', 'c', '\nde', 'fg'], 40)
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      ...(index > 2 && { block }),
      ...(index === 3 && { breakBefore }),
      fontSize: index > 1 && index < 5 ? 12 : 16,
      lineBottom: glyph.lineBottom + [0, 0, 6, 0, 0, -6, -5][index]!,
    }))
    const blocks = [captured.blocks[0]!, { ...captured.blocks[0]!, firstBaseline: 80 }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 200).glyphs
    expect(placed[3]!.lineBottom).toBe(placed[5]!.lineBottom)
  })

  // Text of the other direction in a line: its first word stands at the far end. A number and a
  // word that follows it are two such pieces.
  it.each([
    [
      'ltr',
      ['a', 'bcd', 'ef', 'g'],
      4,
      [0, 62, 52, 42, 26, 16, 78],
      60,
      [0, 36, 26, 16, 10, 0, 26],
    ],
    [
      'ltr',
      ['a', 'bcd', 'e', 'fg'],
      4,
      [0, 78, 68, 58, 42, 26, 16],
      60,
      [0, 36, 26, 16, 26, 10, 0],
    ],
    ['rtl', ['ab', 'xy'], 2, [64, 74, 90, 100], 40, [20, 30, 20, 30]],
    ['rtl', ['49', 'xy'], 2, [90, 100, 64, 74], 40, [20, 30, 20, 30]],
  ] as const)('wraps and joins words that run the other way, %s: %s', (...row) => {
    const [direction, words, breakAt, wideXs, narrowWidth, narrowXs] = row
    const captured = capture(words, 110)
    const place = (xs: readonly number[], width: number, wrapped: boolean): DomLayoutSnapshot => ({
      ...captured,
      width,
      blocks: [{ ...captured.blocks[0]!, width, direction }],
      glyphs: captured.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: xs[index]!,
        // An advance leads to the next letter of a word, on whichever side it is.
        ...(captured.glyphs[index + 1]?.breakBefore === 'none' && {
          advance: xs[index + 1]! - xs[index]!,
        }),
        lineBottom: wrapped && index >= breakAt ? 80 : 100,
        ...(index === breakAt && { gapBefore: SPACE }),
      })),
    })
    const xs = (snapshot: DomLayoutSnapshot): number[] => snapshot.glyphs.map((g) => g.originX)
    const wide = place(wideXs, 110, false)
    const narrow = place(narrowXs, narrowWidth, true)
    expect(xs(reflowSnapshot(wide, narrowWidth))).toEqual(narrowXs)
    expect(xs(reflowSnapshot(narrow, 110))).toEqual(wideXs)
  })

  it('keeps a word close that a negative margin pulls to the one before it, in justified text', () => {
    const captured = capture(['a', 'b', 'c', 'd'], 200)
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: glyph.originX - (index > 1 ? 4 : 0),
      ...(index && { gapBefore: SPACE }),
    }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'justify' as const }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 44).glyphs
    // Spaces of 6 and 2 px, and 3 px more for each.
    expect(placed.map(({ originX }) => originX)).toEqual([0, 19, 34, 0])
  })

  it.each([
    [
      'on a line that it widens',
      [['ab', 'cd', 'ef', 'gh', 'ijk'], 117, 92],
      [0, 10, 35, 45, 66, 76, 97, 107, 0, 10, 20],
      [0, 10, 38, 48, 72, 82, 0, 10, 26, 36, 46],
    ],
    [
      'on the last line',
      [['abcdefgh', 'ij', 'kl'], 90, 200],
      [0, 10, 20, 30, 40, 50, 60, 70, 0, 10, 30, 40],
      [0, 10, 20, 30, 40, 50, 60, 70, 86, 96, 116, 126],
    ],
    [
      'behind words that run the other way',
      [['a', 'bc', 'de', 'fg', 'hijklmn'], 107, 300],
      [0, 62, 52, 31, 21, 87, 97, 0, 10, 20, 30, 40, 50, 60],
      [0, 52, 42, 26, 16, 72, 82, 98, 108, 118, 128, 138, 148, 158],
    ],
    [
      'and takes a word under a label for none',
      [['n', 'ab', 'cd', 'ef', 'ghi'], 100, 200],
      [0, 0, 10, 40, 50, 80, 90, 0, 10, 20],
      [0, 0, 10, 26, 36, 52, 62, 78, 88, 98],
    ],
  ] as const)(
    'keeps the padding of a box in justified text %s',
    (_, [words, width, to], xs, expected) => {
      const captured = capture(words, width)
      const glyphs = captured.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: xs[index]!,
        ...(index && glyph.breakBefore === 'soft' && { gapBefore: SPACE }),
      }))
      const blocks = [{ ...captured.blocks[0]!, textAlign: 'justify' as const }]
      const placed = reflowSnapshot({ ...captured, glyphs, blocks }, to).glyphs
      expect(placed.map(({ originX }) => originX)).toEqual(expected)
    },
  )

  it('takes no widening for padding beside a mark in the corner of Chinese text', () => {
    const captured = capture(Array.from('印一二三四五六七'), 70)
    const xs = [60, 0, 15, 30, 45, 60, 0, 10]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: xs[index]!,
      lineBottom: index < 6 ? 100 : 100 - PITCH,
      ...(index && { gapBefore: 0 }),
    }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'justify' as const }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 200).glyphs
    expect(placed.map(({ originX }) => originX)).toEqual([60, 0, 10, 20, 30, 40, 50, 60])
  })

  // A line of text, what justified text adds to its places, and how far it reaches. A bar is a place
  // to break that has no space, an underscore a space that never breaks.
  const widenedLine = (
    text: string,
    added: readonly number[],
  ): { glyphs: GlyphLayout[]; end: number } => {
    const [first] = capture(['a'], 1000).glyphs
    const glyphs: GlyphLayout[] = []
    let x = 0
    let place = 0
    for (const [, before, characters] of text.matchAll(/([ |_]*)([^ |_]+)/g)) {
      const gapBefore = before!.length * SPACE * +(before !== '|')
      for (const [index, character] of Array.from(characters!).entries()) {
        const starts = index === 0 && glyphs.length > 0
        if (starts) x += gapBefore + (added[place++] ?? 0)
        glyphs.push({
          ...first!,
          glyphKey: `face\u0000${character}`,
          originX: x,
          breakBefore: index || before === '_' ? 'none' : 'soft',
          ...(starts && { gapBefore }),
        })
        x += ADVANCE
      }
    }
    return { glyphs, end: x }
  }
  const justified = (glyphs: GlyphLayout[], width: number): DomLayoutSnapshot => {
    const captured = capture(['a'], width)
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'justify' as const }]
    return { ...captured, glyphs, blocks }
  }
  /** What the places of a line have beyond their spaces. */
  const beyondSpaces = (glyphs: readonly GlyphLayout[]): number[] =>
    glyphs.flatMap(({ originX, gapBefore }, index) =>
      index && gapBefore !== undefined
        ? [Math.round((originX - glyphs[index - 1]!.originX - ADVANCE - gapBefore) * 100) / 100]
        : [],
    )

  // What the places of a captured line have beyond their spaces, and what is left of it when a wider
  // block holds the text in one line.
  it.each([
    ['of a line that it hardly widens', 'ab cd ef gh', [0.2, 8.2, 0.2], [0, 8, 0]],
    ['of Korean text', '가|나 다|라 마|바', [0, 5, 0, 5, 0], [0, 0, 0, 0, 0]],
    ['of Korean text with padding', '가|나 다|라 마 바', [0, 5, 6, 13, 5], [0, 0, 6, 8, 0]],
    ['at a <wbr>', 'ab|cd ef gh', [0, 5, 5], [0, 0, 0]],
    ['of an inline box with three words', 'ab cd ef gh', [0, 0, 5], [0, 0, 0]],
    ['of an emoji, which takes twice as much', 'ab 😀 cd ef gh', [5, 10, 5, 5], [0, 0, 0, 0]],
    ['of two spaces', 'ab  cd  ef gh ij', [10, 18, 5, 5], [0, 8, 0, 0]],
    ['behind an inline element in Firefox', 'ab cd ef gh', [10, 15, 10], [0, 0, 0]],
    ['with a negative margin', 'ab cd ef gh', [5, 2, 5], [0, 0, 0]],
    ['beside a plus sign', 'ab + cd ef', [5, 13, 5], [0, 8, 0]],
    ['behind a per mille sign, which takes twice as much', 'a‰ cd ef gh', [10, 5, 5], [0, 0, 0]],
    ['of spaces that differ a little', 'ab cd ef gh', [1, 2, 1], [0, 0, 0]],
    ['of a space that never breaks', 'ab_cd ef gh', [40, 40, 40], [0, 0, 0]],
  ] as const)('tells padding from the widening %s', (_, text, captured, expected) => {
    const { glyphs, end } = widenedLine(text, captured)
    // The last line holds one more word.
    const more = { ...glyphs[0]!, lineBottom: 100 - PITCH, gapBefore: SPACE }
    const placed = reflowSnapshot(justified([...glyphs, more], end), 1000).glyphs
    expect(beyondSpaces(placed.slice(0, -1))).toEqual(expected)
  })

  it.each([
    ['fills its block, for an icon goes on below it', {}, 0, [0, 8, 0]],
    ['fills its block from the right', { direction: 'rtl' }, 0, [0, 8, 0]],
    ['ends before the edge', {}, 5, [5, 13, 5]],
  ] as const)(
    'tells padding in a last line of justified text that %s',
    (_, style, free, beyond) => {
      const { glyphs, end } = widenedLine('ab cd ef gh', [5, 13, 5])
      const mirror = (glyph: GlyphLayout, width: number): GlyphLayout =>
        'direction' in style ? { ...glyph, originX: width - glyph.originX - ADVANCE } : glyph
      const captured = justified(
        glyphs.map((glyph) => mirror(glyph, end + free)),
        end + free,
      )
      const blocks = [{ ...captured.blocks[0]!, ...style }]
      const placed = reflowSnapshot({ ...captured, blocks }, 1000).glyphs
      expect(beyondSpaces(placed.map((glyph) => mirror(glyph, 1000)))).toEqual(beyond)
    },
  )

  it('wraps a justified last line by its natural width where rounded letters end before the edge', () => {
    const { glyphs, end } = widenedLine('ab cd ef gh', [5, 13, 5])
    const captured = justified(glyphs, end + 2)
    const blocks = [{ ...captured.blocks[0]!, textAlignLast: 'justify' as const }]
    // Its letters, spaces and padding take 106 px.
    expect(reflowSnapshot({ ...captured, blocks }, 107).lineCount).toBe(1)
    expect(reflowSnapshot({ ...captured, blocks }, 105).lineCount).toBe(2)
  })

  it('widens the places on both sides of a Chinese letter, and no others without a space', () => {
    const { glyphs } = widenedLine('中|ab|中 cd|ef gh', [])
    const placed = reflowSnapshot(justified(glyphs, 200), 92).glyphs
    expect(beyondSpaces(placed.slice(0, -2))).toEqual([2, 2, 2, 0])
  })

  it('keeps every distance of left-aligned text', () => {
    const captured = capture(['ab', 'cd', 'ef', 'gh'], 80)
    const xs = [0, 10, 27, 37, 0, 10, 25, 35]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: xs[index]!,
      lineBottom: index < 4 ? 100 : 100 - PITCH,
      ...(index && glyph.breakBefore === 'soft' && { gapBefore: SPACE }),
    }))
    const placed = reflowSnapshot({ ...captured, glyphs }, 200).glyphs
    expect(placed.map(({ originX }) => originX)).toEqual([0, 10, 27, 37, 53, 63, 78, 88])
  })

  it('justifies a line with words that run the other way', () => {
    const captured = capture(['a', 'bcd', 'ef', 'ghijkl'], 200)
    const xs = [0, 62, 52, 42, 26, 16, 78, 88, 98, 108, 118, 128]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: xs[index]!,
      ...(index && glyph.breakBefore === 'soft' && { gapBefore: SPACE }),
    }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'justify' as const }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 100).glyphs
    // Both spaces of the line take 14 px more.
    expect(placed.map(({ originX }) => originX)).toEqual([
      0, 90, 80, 70, 40, 30, 0, 10, 20, 30, 40, 50,
    ])
  })

  it('leaves a mark in a corner out of the width of the word it is glued to', () => {
    const captured = capture(['ab', 'cdn'], 200)
    const glyphs = captured.glyphs.map((glyph, index) =>
      index === 4 ? { ...glyph, originX: 190 } : glyph,
    )
    const placed = reflowSnapshot({ ...captured, glyphs }, 120)
    expect(placed.lineCount).toBe(1)
    expect(placed.glyphs.slice(0, 4).map(({ originX }) => originX)).toEqual([0, 10, 26, 36])
  })

  // The mark comes behind the text in the source, and stands before it or far behind it. It keeps
  // its distance: a page would leave it in its corner.
  it.each([
    ['ltr', 'left', 60, 0, [0, 0]],
    ['ltr', 'center', 90, 4, [50, -70]],
    ['ltr', 'right', 174, 4, [100, -140]],
    ['ltr', 'center', 90, 190, [50, -75]],
    ['rtl', 'left', 0, 190, [0, 0]],
    ['rtl', 'center', 90, 190, [50, -70]],
  ] as const)('keeps text and a mark apart from it, %s and %s', (...row) => {
    const [direction, textAlign, x, mark, [wider, narrower]] = row
    const captured = capture(['ab', 'n'], 200)
    const xs = direction === 'rtl' ? [x + 10, x, mark] : [x, x + 10, mark]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: xs[index]!,
      advance: index === 1 && mark < x ? mark - xs[1]! : ADVANCE,
    }))
    const blocks = [{ ...captured.blocks[0]!, direction, textAlign }]
    // Beside a mark behind the text there is room for both, or it makes a line of its own.
    const lefts = (width: number): number[] =>
      reflowSnapshot({ ...captured, glyphs, blocks }, width).glyphs.map(({ originX }) => originX)
    expect(lefts(200)).toEqual(xs)
    expect(lefts(300)).toEqual(xs.map((left) => left + wider))
    const small = lefts(textAlign === 'center' && mark > x && direction === 'ltr' ? 50 : 60)
    expect(small.slice(0, 2)).toEqual(xs.slice(0, 2).map((left) => left + narrower))
  })

  it('keeps text centred in a narrower block with a mark in its corner', () => {
    const captured = capture(['ab', 'n'], 200)
    const xs = [90, 100, 190]
    const glyphs = captured.glyphs.map((glyph, index) => ({ ...glyph, originX: xs[index]! }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'center' as const }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 130).glyphs
    expect(placed.slice(0, 2).map(({ originX }) => originX)).toEqual([55, 65])
  })

  it('takes no distance from a line with a mark before its text', () => {
    // The mark belongs to the first line. All lines stand 4 px to the right of the middle.
    const captured = capture(['abcdefgh', 'i', 'jklmnopq', 'rstuvwxy', 'zabcdefg', 'hijklmno'], 160)
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: index === 8 ? 0 : glyph.originX + 44,
      ...(index > 8 && index % 8 === 1 && { gapBefore: SPACE }),
    }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'center' as const }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 180).glyphs
    expect(placed[17]!.originX).toBe(11)
  })

  it('keeps the order of words where a wide letter lies under the one before it', () => {
    // As an emoji in a tight line over the end of a right-aligned paragraph.
    const captured = capture(['ab', 'cx', 'd'], 50)
    const xs = [4, 14, 30, 0, 40]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      originX: xs[index]!,
      ...(index === 3 && { advance: 50, fontSize: 50 }),
      ...(index === 4 && { gapBefore: SPACE }),
    }))
    const blocks = [{ ...captured.blocks[0]!, textAlign: 'right' as const }]
    const placed = reflowSnapshot({ ...captured, glyphs, blocks }, 100).glyphs
    expect(placed.map(({ originX }) => originX)).toEqual([38, 48, 64, 34, 90])
  })

  // "xi" has 8 px of padding on both sides. Behind other words only the right one shows.
  it.each([
    ['center', 39, [49, 143], [10, 40]],
    ['right', 78, [98, 192], [20, 72]],
  ] as const)(
    'keeps the padding of a badge alone on the last line, %s',
    (textAlign, x, one, two) => {
      const captured = capture(['abcdefgh', 'xi'], 200)
      const glyphs = captured.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: glyph.originX + x + (index < 8 ? 0 : 8),
      }))
      const blocks = [{ ...captured.blocks[0]!, textAlign }]
      const starts = (width: number): number[] => {
        const placed = reflowSnapshot({ ...captured, glyphs, blocks }, width).glyphs
        return [placed[0]!.originX, placed[8]!.originX]
      }
      expect(starts(220)).toEqual(one)
      expect(starts(100)).toEqual(two)
    },
  )

  it('keeps the distance of a line that raised text makes taller while it holds the same words', () => {
    const captured = capture(['abcdefgh', 'ijkl', 'mnop', 'qrs'], 100)
    const bottoms = [100, 72, 52]
    const glyphs = captured.glyphs.map((glyph, index) => ({
      ...glyph,
      lineBottom: bottoms[(100 - glyph.lineBottom) / PITCH]! + (index === 15 ? 9 : 0),
    }))
    const downs = (width: number): number[] => {
      const { height, glyphs: placed } = reflowSnapshot({ ...captured, glyphs }, width)
      return [height, ...[0, 8, 12, 16].map((index) => height - placed[index]!.lineBottom)]
    }
    expect(downs(110)).toEqual([120, 20, 48, 48, 68])
    // Between lines with other words, the mean distance.
    expect(downs(85)).toEqual([124, 20, 48, 72, 72])
  })

  it.each(['left', 'center', 'right'] as const)(
    'starts text too wide for its block at the edge, %s',
    (side) => {
      // Its captured line held the next word too, or not.
      for (const from of [120, 100]) {
        const captured = rangeCapture(['abcdefgh', 'no'], from, side)
        expect(reflowSnapshot(captured, 60).glyphs[0]!.originX).toBe(0)
      }
    },
  )

  it.each(['left', 'center', 'right'] as const)(
    'lets right-to-left text too wide for its block overflow to the left, %s',
    (side) => {
      const captured = rangeCapture(['abcdefgh', 'no'], 120, side, { rtl: true })
      for (const width of [60, 45]) {
        const word = reflowSnapshot(captured, width).glyphs.slice(0, 8)
        expect(word.map(({ originX }) => originX)).toEqual(
          word.map((_, index) => width - (index + 1) * ADVANCE),
        )
      }
    },
  )

  it.each([
    [100, [8, 75, 114, 120], 2],
    [60, [8, 75, 74, 140], 3],
    [200, [8, 75, 214, 100], 1],
  ])(
    'preserves visible text clip margins when reflowing to %s units',
    (width, expected, lineCount) => {
      const initial = capture(['alpha', 'beta', 'gamma'], 100, 10)
      const glyphClip = [8, 75, 114, 120] as const
      const captured: DomLayoutSnapshot = {
        ...initial,
        blocks: [{ ...initial.blocks[0]!, clip: [10, 77, 110, 116] }],
        glyphs: initial.glyphs.map((glyph) => ({ ...glyph, clip: glyphClip })),
      }
      const before = structuredClone(captured)

      const reflowed = reflowSnapshot(captured, width)

      expect(reflowed.lineCount).toBe(lineCount)
      expect(reflowed.glyphs[0]!.clip).toEqual(expected)
      for (const glyph of reflowed.glyphs) {
        expect(glyph.clip).toBe(reflowed.glyphs[0]!.clip)
        expect(glyph.clip.every(Number.isFinite)).toBe(true)
        expect(glyph.lineBottom).toBeGreaterThanOrEqual(glyph.clip[1])
      }
      expect(captured).toEqual(before)
    },
  )

  it('re-wraps to a narrower measure and grows the reported height', () => {
    const words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']
    const captured = capture(words, 200)
    const narrow = reflowSnapshot(captured, 110)

    expect(lines(captured).length).toBeLessThan(lines(narrow).length)
    expect(narrow.lineCount).toBe(lines(narrow).length)
    expect(narrow.height).toBeGreaterThan(captured.height)
    // Nothing is dropped and nothing overflows the new measure.
    expect(narrow.glyphs).toHaveLength(captured.glyphs.length)
    for (const glyph of narrow.glyphs) {
      expect(glyph.originX + glyph.advance).toBeLessThanOrEqual(110 + 1e-6)
    }
    // The same words, in the same order, just broken differently.
    expect(lines(narrow).join('')).toBe(lines(captured).join(''))
  })

  it('re-wraps to a wider measure and keeps the words in order', () => {
    const captured = capture(['alpha', 'beta', 'gamma', 'delta'], 110)
    const wide = reflowSnapshot(captured, 400)

    expect(lines(wide)).toEqual(['alphabetagammadelta'])
    expect(lines(wide).join('')).toBe(lines(captured).join(''))
  })

  it('keeps a forced break across re-wrapping', () => {
    const captured = capture(['alpha', '\nbeta'], 400)
    expect(lines(captured)).toEqual(['alpha', 'beta'])

    const wide = reflowSnapshot(captured, 4000)
    expect(lines(wide)).toEqual(['alpha', 'beta'])
  })

  it('keeps an oversized word intact and places a final single glyph after its measured gap', () => {
    const captured = capture(['oversized', 'x'], 400)
    const narrow = reflowSnapshot(captured, 20)
    expect(lines(narrow)).toEqual(['oversized', 'x'])
    expect(narrow.glyphs.at(-1)).toMatchObject({ originX: 0, sequence: 0 })
    const wide = reflowSnapshot(captured, 300)
    expect(wide.glyphs.at(-1)).toMatchObject({ originX: 96, sequence: 9 })
  })

  it('renumbers the stagger sequence per re-wrapped line', () => {
    const captured = capture(['alpha', 'beta', 'gamma', 'delta'], 200)
    const narrow = reflowSnapshot(captured, 110)

    // Slide staggering reads the per-line index; after moving glyphs to new
    // lines, every line must count 0..n-1 again instead of keeping the
    // captured order.
    const byLine = new Map<number, number[]>()
    for (const glyph of narrow.glyphs) {
      const bucket = byLine.get(glyph.lineBottom)
      if (bucket) bucket.push(glyph.sequence)
      else byLine.set(glyph.lineBottom, [glyph.sequence])
    }
    expect(byLine.size).toBeGreaterThan(1)
    for (const sequences of byLine.values()) {
      expect(sequences).toEqual(sequences.map((_, index) => index))
    }
  })

  it('honours each block inset instead of snapping every block to one measure', () => {
    const captured = capture(['alpha', 'beta'], 120, 40)
    const reflowed = reflowSnapshot(captured, 220)

    // The block keeps its 40-unit inset and widens by the same delta as the root.
    expect(reflowed.glyphs[0]!.originX).toBe(40)
    expect(reflowed.blocks[0]!.left).toBe(40)
  })

  it('rejects a non-positive width and still updates an empty capture width', () => {
    const captured = capture(['alpha'], 200)
    expect(() => reflowSnapshot(captured, 0)).toThrow('positive finite')
    expect(() => reflowSnapshot(captured, Number.NaN)).toThrow('positive finite')

    const empty: DomLayoutSnapshot = { ...captured, glyphs: [] }
    expect(reflowSnapshot(empty, 999)).toMatchObject({ width: 999, glyphs: [], lineCount: 0 })
  })

  it('shares one clip per block and shifts it once without mutating the capture', () => {
    const first = capture(['alpha', 'beta'], 200)
    const second = capture(['gamma', 'delta'], 200, 10)
    const captured: DomLayoutSnapshot = {
      ...first,
      glyphs: [
        ...first.glyphs,
        ...second.glyphs.map((glyph) => ({ ...glyph, block: 1, lineBottom: 60 })),
      ],
      blocks: [first.blocks[0]!, { ...second.blocks[0]!, firstBaseline: 60 }],
      lineCount: 2,
    }
    const before = structuredClone(captured)
    const narrow = reflowSnapshot(captured, 60)

    expect(narrow.lineCount).toBe(4)
    expect(narrow.height).toBe(160)
    const firstClip = narrow.glyphs[0]!.clip
    const secondClip = narrow.glyphs[first.glyphs.length]!.clip
    expect(firstClip).toEqual([0, 100, 60, 160])
    expect(secondClip).toEqual([10, 40, 70, 140])
    expect(firstClip).not.toBe(secondClip)
    for (const glyph of narrow.glyphs) {
      expect(glyph.clip).toBe(glyph.block === 0 ? firstClip : secondClip)
    }
    expect(captured).toEqual(before)
    expect(reflowSnapshot(captured, 60)).toEqual(narrow)
  })

  it('drives directReflow on default animated geometry with sdfClip and sdfMeta and skips unchanged clip/meta uploads', async () => {
    const { SNAPSHOT_FLAG_UNCLIPPED, markUnclippedSnapshot, snapshotFlags } =
      await import('../src/dom/markup.js')
    const { getDirectReflowTarget } = await import('../src/text/glyphUpdates.js')
    const { ensureReflowRuns, reflowGlyphGeometryDirect } =
      await import('../src/text/directReflow.js')
    const captured = capture(['alpha', 'beta', 'gamma', 'delta'], 200)
    markUnclippedSnapshot(captured)
    const glyphs = new Map(
      captured.glyphs.map((g) => [
        g.glyphKey,
        {
          character: g.glyphKey.slice(g.glyphKey.lastIndexOf('\u0000') + 1),
          fontKey: 'f',
          u0: 0,
          v0: 0,
          u1: 0.25,
          v1: 0.25,
          planeX0: 0,
          planeY0: -2,
          planeX1: 10,
          planeY1: 14,
          descent: 2,
          advance: 10,
        },
      ]),
    )
    const atlas = {
      texture: {} as never,
      width: 256,
      height: 256,
      bakeSize: 32,
      pxRange: 4,
      shapeTop: 0,
      mode: 'cpu' as const,
      glyphs,
      dispose: vi.fn(),
    } as unknown as Parameters<typeof createGlyphGeometry>[1]
    // Default animated DomSdf geometry includes sdfClip & sdfMeta.
    const { geometry } = createGlyphGeometry(captured, atlas, 18)
    expect(geometry.hasAttribute('sdfClip')).toBe(true)
    expect(geometry.hasAttribute('sdfMeta')).toBe(true)
    expect(geometry.instanceCount).toBe(captured.glyphs.length)
    expect(getDirectReflowTarget(geometry, captured, atlas)).not.toBeNull()

    const state = createReflowState(captured)
    const runs = ensureReflowRuns(captured, state)

    const clipAttr = geometry.getAttribute('sdfClip') as {
      clearUpdateRanges: () => void
      updateRanges: unknown[]
      array: Float32Array
    }
    const metaAttr = geometry.getAttribute('sdfMeta') as {
      clearUpdateRanges: () => void
      updateRanges: unknown[]
      array: Float32Array
      itemSize: number
    }

    // 1st direct reflow: widens sdfClip once and updates positions + line sequences in sdfMeta.
    clipAttr.clearUpdateRanges()
    metaAttr.clearUpdateRanges()
    const firstDirect = reflowGlyphGeometryDirect(geometry, captured, atlas, 80, 18, runs)
    expect(firstDirect).not.toBeNull()
    const expectedFirst = reflowSnapshot(captured, 80)
    expect(firstDirect!.width).toBeCloseTo(expectedFirst.width, 4)
    expect(firstDirect!.lines).toBe(expectedFirst.lineCount)
    expect(clipAttr.updateRanges.length).toBeGreaterThan(0)
    for (let i = 0; i < expectedFirst.glyphs.length; i++) {
      expect(metaAttr.array[i * metaAttr.itemSize]).toBeCloseTo(
        expectedFirst.glyphs[i]!.sequence,
        5,
      )
    }

    // 2nd direct reflow at slightly different width where no line breaks change: 0 sdfClip and 0 sdfMeta uploads!
    clipAttr.clearUpdateRanges()
    metaAttr.clearUpdateRanges()
    const secondDirect = reflowGlyphGeometryDirect(geometry, captured, atlas, 79, 18, runs)
    expect(secondDirect).not.toBeNull()
    expect(clipAttr.updateRanges).toHaveLength(0)
    expect(metaAttr.updateRanges).toHaveLength(0)

    // 3rd direct reflow at very wide width where everything fits on 1 line: updates sdfMeta, 0 sdfClip upload.
    clipAttr.clearUpdateRanges()
    metaAttr.clearUpdateRanges()
    const thirdDirect = reflowGlyphGeometryDirect(geometry, captured, atlas, 300, 18, runs)
    expect(thirdDirect).not.toBeNull()
    expect(clipAttr.updateRanges).toHaveLength(0)
    expect(metaAttr.updateRanges.length).toBeGreaterThan(0)
    const expectedThird = reflowSnapshot(captured, 300)
    for (let i = 0; i < expectedThird.glyphs.length; i++) {
      expect(metaAttr.array[i * metaAttr.itemSize]).toBeCloseTo(
        expectedThird.glyphs[i]!.sequence,
        5,
      )
    }
    expect((snapshotFlags.get(captured) ?? 0) & SNAPSHOT_FLAG_UNCLIPPED).toBe(
      SNAPSHOT_FLAG_UNCLIPPED,
    )
    geometry.dispose()
  })

  it('reuses ReflowGeomCache on DOM snapshots when sameGlyphMetrics holds across resizes', async () => {
    const { SNAPSHOT_FLAG_IMMUTABLE_DOM, snapshotFlags } = await import('../src/dom/markup.js')
    const base = capture(['alpha', 'beta', 'gamma'], 200)
    const domBase: DomLayoutSnapshot = {
      ...base,
      blocks: [
        {
          left: 0,
          firstBaseline: base.blocks[0]!.firstBaseline,
          linePitch: 20,
          width: 200,
          clip: [0, 0, 200, 140],
        },
      ],
    }
    snapshotFlags.set(domBase, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    const glyphs = new Map(
      domBase.glyphs.map((g) => [
        g.glyphKey,
        {
          character: g.glyphKey.slice(g.glyphKey.lastIndexOf('\u0000') + 1),
          fontKey: 'f',
          u0: 0,
          v0: 0,
          u1: 0.25,
          v1: 0.25,
          planeX0: 0,
          planeY0: -2,
          planeX1: 10,
          planeY1: 14,
          descent: 2,
          advance: 10,
        },
      ]),
    )
    const atlas = {
      texture: {} as never,
      width: 256,
      height: 256,
      bakeSize: 32,
      pxRange: 4,
      shapeTop: 0,
      mode: 'cpu' as const,
      glyphs,
      dispose: vi.fn(),
    } as unknown as Parameters<typeof createGlyphGeometry>[1]
    const { geometry } = createGlyphGeometry(domBase, atlas, 18)
    expect(geometry.instanceCount).toBe(domBase.glyphs.length)
    const rectAttr = geometry.getAttribute('sdfRect') as {
      clearUpdateRanges: () => void
      updateRanges: { start: number; count: number }[]
      array: Float32Array
    }

    // Simulated DOM resize: new clip tuple object, only trailing word shifts to line 2.
    const resizedClip: readonly [number, number, number, number] = [0, 0, 120, 160]
    const resizedSnap: DomLayoutSnapshot = {
      ...domBase,
      width: 120,
      glyphs: domBase.glyphs.map((g, i) =>
        i >= 10
          ? {
              ...g,
              originX: g.originX - 100,
              lineBottom: g.lineBottom + 20,
              sequence: i - 10,
              clip: resizedClip,
            }
          : { ...g, clip: resizedClip },
      ),
    }
    snapshotFlags.set(resizedSnap, SNAPSHOT_FLAG_IMMUTABLE_DOM)

    const firstSeq = updateGlyphGeometry(geometry, resizedSnap, atlas, 18, undefined, true)
    expect(firstSeq).not.toBeNull()

    // Second resize (same prefix 0..10 untouched, trailing glyphs moved): must skip prefix in sdfRect updateRanges!
    const movedAgain: DomLayoutSnapshot = {
      ...resizedSnap,
      glyphs: resizedSnap.glyphs.map((g, i) => (i >= 10 ? { ...g, originX: g.originX + 12 } : g)),
    }
    snapshotFlags.set(movedAgain, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    rectAttr.clearUpdateRanges()
    const secondSeq = updateGlyphGeometry(geometry, movedAgain, atlas, 18, undefined, true)
    expect(secondSeq).not.toBeNull()
    expect(rectAttr.updateRanges.length).toBeGreaterThan(0)
    expect(rectAttr.updateRanges[0]!.start).toBeGreaterThanOrEqual(10 * 4)

    geometry.dispose()
  })

  it('shifts fallback clips independently when a preceding block grows', () => {
    const first = capture(['alpha', 'beta'], 200)
    const captured: DomLayoutSnapshot = {
      ...first,
      glyphs: [
        ...first.glyphs,
        ...first.glyphs.slice(0, 2).map((glyph) => ({ ...glyph, block: 1, lineBottom: 40 })),
      ],
    }
    const before = structuredClone(captured)
    const narrow = reflowSnapshot(captured, 60)
    for (const glyph of narrow.glyphs.slice(first.glyphs.length)) {
      expect(glyph.lineBottom).toBe(60)
      expect(glyph.clip).toEqual([0, 20, 200, 140])
    }
    expect(captured).toEqual(before)
  })

  it('reuses captured block boundaries across retained width changes', () => {
    const base = capture(['alpha', 'beta', 'gamma'], 100)
    let blockReads = 0
    const captured: DomLayoutSnapshot = {
      ...base,
      glyphs: base.glyphs.map((glyph, i) => ({
        ...glyph,
        get block() {
          blockReads++
          return i < 9 ? 0 : 1
        },
      })),
      blocks: [base.blocks[0]!, { ...base.blocks[0]!, linePitch: 0 }],
    }
    const state = createReflowState(captured)
    reflowSnapshotWithState(captured, 70, state)
    for (const width of [50, 100, 200]) {
      const expected = reflowSnapshot(captured, width)
      blockReads = 0
      const next = reflowSnapshotWithState(captured, width, state)
      expect(blockReads).toBeLessThanOrEqual(captured.blocks.length)
      expect(next).toEqual(expected)
    }
  })

  it('wraps CJK characters across lines without artificial space gaps', () => {
    const glyphs: GlyphLayout[] = ['東', '京', '日', '本'].map((c, i) => ({
      glyphKey: `face\u0000${c}`,
      fontSize: 16,
      originX: i * 16,
      lineBottom: 100,
      advance: 16,
      block: 0,
      breakBefore: i === 0 ? 'none' : 'soft',
      clip: [0, 0, 100, 100],
      color: [1, 1, 1, 1],
      sequence: i,
      z: 0,
    }))
    const snapshot: DomLayoutSnapshot = {
      width: 100,
      height: 100,
      glyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 100,
          clip: [0, 0, 100, 100],
        },
      ],
      requests: [],
      atlasSignature: 'face',
      lineCount: 1,
    }

    const reflowed = reflowSnapshot(snapshot, 35)
    expect(reflowed.glyphs[0]?.originX).toBe(0)
    expect(reflowed.glyphs[1]?.originX).toBe(16)
    expect(reflowed.glyphs[2]?.originX).toBe(0)
    expect(reflowed.glyphs[3]?.originX).toBe(16)
  })

  it('lays out right-to-left blocks with inverted originX alignment', () => {
    const words = ['hello']
    const captured = capture(words, 200)
    const rtlSnapshot: DomLayoutSnapshot = {
      ...captured,
      // The browser starts the line at the right edge.
      glyphs: captured.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 150 })),
      blocks: [
        {
          ...captured.blocks[0]!,
          direction: 'rtl',
        },
      ],
    }

    expect(reflowSnapshot(rtlSnapshot, 200).glyphs[0]?.originX).toBe(150)
    expect(reflowSnapshot(rtlSnapshot, 100).glyphs[0]?.originX).toBe(50)
  })

  it('reflows captured RTL advances within the block and keeps word spacing', () => {
    const captured = capture(['اب', 'جد'], 100)
    const rtl: DomLayoutSnapshot = {
      ...captured,
      blocks: captured.blocks.map((block) => ({ ...block, direction: 'rtl' })),
      glyphs: captured.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: 90 - glyph.originX,
        decorationWidth: 10,
        advance: [-10, -16, -10, 10][index]!,
      })),
    }
    expect(reflowSnapshot(rtl, 100).glyphs.map((g) => g.originX)).toEqual([90, 80, 64, 54])
    expect(reflowSnapshot(rtl, 25).glyphs.map((g) => g.originX)).toEqual([15, 5, 15, 5])
    expect(reflowSnapshot(rtl, 25).lineCount).toBe(2)
  })

  it('removes cross-line gaps only when capture explicitly recorded a CJK break', () => {
    const captured = capture(['東', '京'], 10)
    const plain = reflowSnapshot(captured, 100)
    expect(plain.glyphs[1]!.originX).toBeCloseTo(10 + 16 * 0.26)
    const cjk: DomLayoutSnapshot = {
      ...captured,
      glyphs: captured.glyphs.map((g) => ({ ...g, gapBefore: 0 })),
    }
    expect(reflowSnapshot(cjk, 100).glyphs[1]!.originX).toBe(10)
  })

  it('reflows center, right, and justify aligned blocks without DOM re-reads', () => {
    // 'alpha' (50) + space (6) + 'beta' (40) = 96 on line 0 when width is 120; 'gamma' (50) on line 1.
    const centered = reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200, 'center'), 120)
    // Line 0 slack = 120 - 96 = 24 -> shift = +12. Line 1 slack = 120 - 50 = 70 -> shift = +35.
    expect(centered.glyphs[0]!.originX).toBeCloseTo(12)
    expect(centered.glyphs[5]!.originX).toBeCloseTo(12 + 56)
    expect(centered.glyphs[9]!.originX).toBeCloseTo(35)

    const rightAligned = reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200, 'right'), 120)
    expect(rightAligned.glyphs[0]!.originX).toBeCloseTo(24)
    expect(rightAligned.glyphs[5]!.originX).toBeCloseTo(24 + 56)
    expect(rightAligned.glyphs[9]!.originX).toBeCloseTo(70)

    // Captured on one line, which a justified block leaves at its natural spacing.
    const justified = reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200, 'justify'), 120)
    // Line 0 has 2 words ('alpha', 'beta'), slack = 24, so 'alpha' starts at 0 and 'beta' shifts by +24 -> 56 + 24 = 80 (ends at 120).
    // Line 1 is the final line ('gamma'), so it stays at 0.
    expect(justified.glyphs[0]!.originX).toBeCloseTo(0)
    expect(justified.glyphs[5]!.originX).toBeCloseTo(80)
    expect(justified.glyphs[9]!.originX).toBeCloseTo(0)
  })
})

type Side = NonNullable<DomLayoutSnapshot['blocks'][number]['textAlign']>

/**
 * Lays words out as a browser would at `width` under CSS `text-align` (`align`, a physical
 * side) and `text-align-last`, and records them as a Range capture does: each advance reaches
 * the next glyph's origin on its line, across a space and a justified line's expansion too; a
 * word's last glyph keeps its own width; and the natural space is recorded before the first
 * word of each captured line, and before every word of a justified block. A word written with
 * a leading '\n' follows a forced break. `rtl` lays the lines from the right as `rtlReflow`
 * captures them: in logical order, with every glyph's own width. `limit` is the widest line that
 * still fits.
 */
function rangeCapture(
  words: readonly string[],
  width: number,
  align: Side = 'left',
  {
    alignLast,
    rtl = false,
    limit = width,
  }: { readonly alignLast?: Side; readonly rtl?: boolean; readonly limit?: number } = {},
): DomLayoutSnapshot {
  const start: Side = rtl ? 'right' : 'left'
  const lines: { text: string; hard: boolean }[][] = [[]]
  let pen = 0
  for (const word of words) {
    const hard = word.startsWith('\n')
    const text = hard ? word.slice(1) : word
    const line = lines.at(-1)!
    if (line.length && (hard || pen + SPACE + text.length * ADVANCE > limit)) {
      lines.push([{ text, hard }])
      pen = text.length * ADVANCE
    } else {
      pen = line.length ? pen + SPACE + text.length * ADVANCE : text.length * ADVANCE
      line.push({ text, hard })
    }
  }
  const justified = align === 'justify' || alignLast === 'justify'
  const glyphs: { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] }[] = []
  for (const [lineIndex, line] of lines.entries()) {
    const final = lineIndex === lines.length - 1 || lines[lineIndex + 1]![0]!.hard
    const side = final ? (alignLast ?? (align === 'justify' ? start : align)) : align
    const natural = line.reduce((sum, { text }) => sum + text.length * ADVANCE, 0)
    const slack = width - natural - (line.length - 1) * SPACE
    const gap = side === 'justify' && line.length > 1 ? SPACE + slack / (line.length - 1) : SPACE
    // Distance from the line's start edge: the left, or the right of an RTL line.
    let along = side === 'center' ? slack / 2 : side !== start && side !== 'justify' ? slack : 0
    const lineBottom = 100 - lineIndex * PITCH
    for (const [wordIndex, { text, hard }] of line.entries()) {
      for (let index = 0; index < text.length; index++) {
        const previous = glyphs.at(-1)
        const originX = rtl ? width - along - (index + 1) * ADVANCE : along + index * ADVANCE
        if (previous?.lineBottom === lineBottom) {
          if (index === 0 && !rtl) previous.decorationWidth = ADVANCE
          previous.advance = originX - previous.originX
        }
        glyphs.push({
          glyphKey: `face\u0000${text[index]}`,
          fontSize: 16,
          originX,
          lineBottom,
          advance: ADVANCE,
          block: 0,
          breakBefore: index > 0 ? 'none' : hard ? 'hard' : 'soft',
          clip: [0, 0, width, 120],
          color: [1, 1, 1, 1],
          sequence: glyphs.length,
          z: 0,
          ...(index === 0 && !hard && glyphs.length && (justified || wordIndex === 0)
            ? { gapBefore: SPACE }
            : {}),
          ...(rtl ? { decorationWidth: ADVANCE } : {}),
        })
      }
      along += text.length * ADVANCE + gap
    }
  }
  const lastSide = alignLast ?? (align === 'justify' ? start : align)
  const derived = align === 'justify' ? start : align
  return {
    width,
    height: 120,
    glyphs,
    rects: [],
    blocks: [
      {
        left: 0,
        firstBaseline: 100,
        linePitch: PITCH,
        width,
        clip: [0, 0, width, 120],
        ...(rtl ? { direction: 'rtl' as const } : {}),
        ...(lastSide !== derived
          ? { textAlign: align, textAlignLast: lastSide }
          : align !== start
            ? { textAlign: align }
            : {}),
      },
    ],
    requests: [],
    atlasSignature: 'face',
    lineCount: lines.length,
  }
}

/** The ink edges of each output line, top to bottom: every fixture glyph is ADVANCE wide. */
function lineEdges(snapshot: DomLayoutSnapshot): { left: number; right: number }[] {
  const byLine = new Map<number, number[]>()
  for (const glyph of snapshot.glyphs) {
    byLine.set(glyph.lineBottom, [...(byLine.get(glyph.lineBottom) ?? []), glyph.originX])
  }
  return [...byLine.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([, xs]) => ({ left: Math.min(...xs), right: Math.max(...xs) + ADVANCE }))
}

function expectEdges(edge: { left: number; right: number }, left: number, right: number): void {
  expect(edge.left).toBeCloseTo(left, 6)
  expect(edge.right).toBeCloseTo(right, 6)
}

/** An atlas with a slot of the same size for every letter, to draw a fixture. */
function letterAtlas(): SdfAtlas {
  const glyphs = new Map<string, GlyphSlot>()
  for (const ch of 'abcdefghijklmnopqrstuvwxyz ') {
    glyphs.set(`face\u0000${ch}`, {
      key: `face\u0000${ch}`,
      character: ch,
      fontKey: 'face',
      u0: 0,
      v0: 0,
      u1: 0.5,
      v1: 0.5,
      planeX0: 0.5,
      planeY0: -2,
      planeX1: 8.5,
      planeY1: 12,
      descent: 3,
      advance: 10,
    })
  }
  return {
    mode: 'cpu',
    bakeSize: 96,
    pxRange: 4,
    width: 64,
    height: 64,
    glyphs,
    texture: {} as SdfAtlas['texture'],
    dispose: vi.fn(),
  }
}

const PROSE = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'iota']

describe('reflowSnapshot alignment', () => {
  // At the level of the text such a mark is one word with the text after it.
  it.each(['ltr', 'rtl'] as const)(
    'keeps a centred line behind a mark in the far corner, %s',
    (direction) => {
      const rtl = direction === 'rtl'
      const captured = rangeCapture(['ab', 'cd'], 200, 'center', { rtl })
      const [first, ...others] = captured.glyphs
      const corner = rtl ? 0 : 190
      const mark = { ...first!, originX: corner, advance: first!.originX - corner }
      const glyphs = [mark, { ...first!, breakBefore: 'none' as const }, ...others]
      const xs = glyphs.map(({ originX }) => originX)
      const at = (width: number) =>
        reflowSnapshot({ ...captured, glyphs }, width).glyphs.map(({ originX }) => originX)
      expect(at(200)).toEqual(xs)
      expect(at(300).slice(1)).toEqual(xs.slice(1).map((x) => x + 50))
    },
  )

  it.each([
    ['left', false],
    ['center', false],
    ['right', false],
    ['justify', false],
    ['left', true],
    ['center', true],
    ['right', true],
    ['justify', true],
  ] as const)(
    'reflows %s-aligned text (rtl: %s) where a capture at the new width puts it',
    (align, rtl) => {
      const captured = rangeCapture(PROSE, 200, align, { rtl })
      for (const width of [200, 130, 170, 260, 410, 90]) {
        const reflowed = reflowSnapshot(captured, width)
        const truth = rangeCapture(PROSE, width, align, { rtl })
        expect(reflowed.lineCount).toBe(truth.lineCount)
        for (const [index, glyph] of truth.glyphs.entries()) {
          // Reflow keeps the top edge where it was and lets new lines extend the bottom.
          const placed = reflowed.glyphs[index]!
          expect(reflowed.height - placed.lineBottom).toBe(truth.height - glyph.lineBottom)
          expect(placed.originX).toBeCloseTo(glyph.originX, 6)
        }
      }
    },
  )

  // Arabic and Hebrew text holds numbers and units that run left to right, such as '25m²'.
  it.each(['justify', 'left', 'center', 'right'] as const)(
    'keeps a unit with a raised digit whole in right-to-left text, %s',
    (align) => {
      const words = ['alpha', 'beta', '5m2', 'gamma', 'delta', 'epsilon']
      const page = (width: number): DomLayoutSnapshot => {
        const captured = rangeCapture(words, width, align, { rtl: true })
        const unit = captured.glyphs.findIndex(({ glyphKey }) => glyphKey.endsWith('5'))
        const glyphs = captured.glyphs.map((glyph, index) => {
          const place = index - unit
          if (place < 0 || place > 2) return glyph
          const { originX } = captured.glyphs[unit + 2 - place]!
          const raised = { lineBottom: glyph.lineBottom + 12, breakBefore: 'soft', gapBefore: 0 }
          return { ...glyph, originX, ...(place === 2 && raised) } as GlyphLayout
        })
        return { ...captured, glyphs }
      }
      const captured = page(150)
      for (const width of [150, 100, 260]) {
        const reflowed = reflowSnapshot(captured, width)
        const truth = page(width)
        for (const [index, { originX, lineBottom }] of truth.glyphs.entries()) {
          const placed = reflowed.glyphs[index]!
          expect(placed.originX).toBeCloseTo(originX, 6)
          expect(reflowed.height - placed.lineBottom).toBeCloseTo(truth.height - lineBottom, 6)
        }
      }
    },
  )

  it('wraps by natural spaces where only the last line is justified', () => {
    const captured = rangeCapture(['ab', 'cd', 'ef'], 200, 'left', { alignLast: 'justify' })
    expect(lineEdges(reflowSnapshot(captured, 75))).toEqual([{ left: 0, right: 75 }])
  })

  it('ends right-aligned lines flush and centres lines by their ink after a re-wrap', () => {
    // Most of these lines end on a word the capture had followed by a space on its line.
    for (const edge of lineEdges(reflowSnapshot(rangeCapture(PROSE, 200, 'right'), 130))) {
      expect(edge.right).toBeCloseTo(130)
    }
    const centred = lineEdges(reflowSnapshot(rangeCapture(PROSE, 200, 'center'), 130))
    expect(centred.length).toBeGreaterThan(2)
    for (const edge of centred) expect(edge.left).toBeCloseTo(130 - edge.right)
  })

  it('wraps by ink, so the space after a line-ending word hangs past the measure', () => {
    // 'alpha' (50) + space (6) + 'beta' (40) is exactly 96; the space after 'beta' is not.
    expect(lines(reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200), 96))).toEqual([
      'alphabeta',
      'gamma',
    ])
  })

  it('justifies every line edge to edge but the last, a line before a forced break and a lone word', () => {
    const words = ['alpha', 'beta', 'gamma', 'delta', '\nepsilon', 'zeta', 'longestword', 'eta']
    const reflowed = reflowSnapshot(rangeCapture(words, 200, 'justify'), 130)
    expect(lines(reflowed)).toEqual([
      'alphabeta',
      'gammadelta',
      'epsilonzeta',
      'longestword',
      'eta',
    ])
    const edges = lineEdges(reflowed)
    expectEdges(edges[0]!, 0, 130)
    expectEdges(edges[2]!, 0, 130)
    // The line before the forced break, the word alone on its line and the last line keep
    // their natural spacing on the start edge.
    expectEdges(edges[1]!, 0, 106)
    expectEdges(edges[3]!, 0, 110)
    expectEdges(edges[4]!, 0, 30)
  })

  it('aligns the last line by text-align-last', () => {
    const justifiedLast = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'justify', { alignLast: 'justify' }), 140),
    )
    expect(justifiedLast).toHaveLength(4)
    for (const edge of justifiedLast) expectEdges(edge, 0, 140)
    const centredLast = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'left', { alignLast: 'center' }), 130),
    )
    for (const edge of centredLast.slice(0, -1)) expect(edge.left).toBe(0)
    expectEdges(centredLast.at(-1)!, 45, 85)
  })

  it('aligns RTL lines to the end and the centre, and justifies them from the right', () => {
    const end = lineEdges(reflowSnapshot(rangeCapture(PROSE, 200, 'left', { rtl: true }), 130))
    for (const edge of end) expect(edge.left).toBeCloseTo(0)
    const centred = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'center', { rtl: true }), 130),
    )
    for (const edge of centred) expect(edge.left).toBeCloseTo(130 - edge.right)
    const justified = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'justify', { rtl: true }), 130),
    )
    for (const edge of justified.slice(0, -1)) expectEdges(edge, 0, 130)
    // The last line starts on the right.
    expectEdges(justified.at(-1)!, 90, 130)
  })

  it('keeps a shape glued to its words when it justifies a line', () => {
    // 'ab<svg/>cd ef' justified at 100 over 'gh': the shape's first layer and the word after it
    // are soft breaks with no space, so only the space before 'ef' takes the 18 of slack.
    const base = {
      fontSize: 16,
      block: 0,
      clip: [0, 0, 100, 120] as const,
      color: [1, 1, 1, 1] as const,
      z: 0,
      lineBottom: 100,
    }
    const glyphs: GlyphLayout[] = [
      { ...base, glyphKey: 'f\u0000a', originX: 0, advance: 10, breakBefore: 'soft', sequence: 0 },
      { ...base, glyphKey: 'f\u0000b', originX: 10, advance: 10, breakBefore: 'none', sequence: 1 },
      {
        ...base,
        glyphKey: 'svg:0',
        shapeGroup: 0,
        originX: 20,
        advance: 16,
        breakBefore: 'soft',
        sequence: 2,
      },
      { ...base, glyphKey: 'f\u0000c', originX: 36, advance: 10, breakBefore: 'soft', sequence: 3 },
      {
        ...base,
        glyphKey: 'f\u0000d',
        originX: 46,
        advance: 34,
        decorationWidth: 10,
        breakBefore: 'none',
        sequence: 4,
      },
      {
        ...base,
        glyphKey: 'f\u0000e',
        originX: 80,
        advance: 10,
        breakBefore: 'soft',
        gapBefore: SPACE,
        sequence: 5,
      },
      { ...base, glyphKey: 'f\u0000f', originX: 90, advance: 10, breakBefore: 'none', sequence: 6 },
      {
        ...base,
        glyphKey: 'f\u0000g',
        originX: 0,
        lineBottom: 80,
        advance: 10,
        breakBefore: 'soft',
        gapBefore: SPACE,
        sequence: 0,
      },
      {
        ...base,
        glyphKey: 'f\u0000h',
        originX: 10,
        lineBottom: 80,
        advance: 10,
        breakBefore: 'none',
        sequence: 1,
      },
    ]
    const snapshot: DomLayoutSnapshot = {
      width: 100,
      height: 120,
      glyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 100,
          clip: [0, 0, 100, 120],
          textAlign: 'justify',
        },
      ],
      requests: [],
      atlasSignature: 'f',
      lineCount: 2,
    }
    const at = (width: number) => reflowSnapshot(snapshot, width).glyphs.map((g) => g.originX)
    expect(at(100)).toEqual([0, 10, 20, 36, 46, 80, 90, 0, 10])
    // One line at 150: the last, at natural spacing; the measured 0 gaps stay 0.
    expect(at(150)).toEqual([0, 10, 20, 36, 46, 62, 72, 88, 98])
  })

  it.each([
    ['left to right', false, [0, 10, 26, 36, 52, 62], [0, 10, 30, 40, 0, 10]],
    ['right to left', true, [90, 80, 64, 54, 38, 28], [40, 30, 10, 0, 40, 30]],
  ])(
    'justifies a no-break space inside a word, %s, and never breaks there',
    (_, rtl, wide, narrow) => {
      // 'ab cd' over 'ef', justified at 60 with a no-break space between 'b' and 'c': a 6-unit
      // space the line widened to 20. Each glyph is 10 wide.
      const lines = [
        ['a', 'b', 'c', 'd'],
        ['e', 'f'],
      ]
      const x = rtl ? [50, 40, 10, 0, 50, 40] : [0, 10, 40, 50, 0, 10]
      const glyphs: GlyphLayout[] = lines.flat().map((character, index) => {
        const next = x[index + 1]
        const lineEnd = index === 3 || index === 5
        return {
          glyphKey: `f\u0000${character}`,
          fontSize: 16,
          originX: x[index]!,
          lineBottom: index < 4 ? 100 : 80,
          advance: lineEnd ? 10 : next! - x[index]!,
          ...(rtl || index === 1 ? { decorationWidth: 10 } : {}),
          block: 0,
          breakBefore: index === 0 || index === 4 ? 'soft' : 'none',
          ...(index === 2 || index === 4 ? { gapBefore: 6 } : {}),
          clip: [0, 0, 60, 120],
          color: [1, 1, 1, 1],
          sequence: index < 4 ? index : index - 4,
          z: 0,
        }
      })
      const snapshot: DomLayoutSnapshot = {
        width: 60,
        height: 120,
        glyphs,
        rects: [],
        blocks: [
          {
            left: 0,
            firstBaseline: 100,
            linePitch: 20,
            width: 60,
            clip: [0, 0, 60, 120],
            textAlign: 'justify',
            ...(rtl ? { direction: 'rtl' as const } : {}),
          },
        ],
        requests: [],
        atlasSignature: 'f',
        lineCount: 2,
      }
      const at = (width: number) => reflowSnapshot(snapshot, width).glyphs.map((g) => g.originX)
      expect(at(60)).toEqual(x)
      // One last line at 100, at natural spacing; at 50 'ab cd' spreads 4 into its space.
      expect(at(100)).toEqual(wide)
      expect(at(50)).toEqual(narrow)
      expect(reflowSnapshot(snapshot, 30).lineCount).toBe(2)
    },
  )

  it('justifies opt-in CJK breaks, which have no space', () => {
    const glyphs: GlyphLayout[] = Array.from('東京日本語文字漢', (character, index) => {
      const line = Math.floor(index / 6)
      const column = index % 6
      // Six 16-unit characters fill 96 of 100: the first line spreads 4 over its 5 breaks.
      const step = line === 0 ? 16.8 : 16
      return {
        glyphKey: `face\u0000${character}`,
        fontSize: 16,
        originX: column * step,
        lineBottom: 100 - line * 20,
        advance: column < 5 && line === 0 ? step : 16,
        ...(column < 5 && line === 0 ? { decorationWidth: 16 } : {}),
        block: 0,
        breakBefore: 'soft' as const,
        gapBefore: 0,
        clip: [0, 0, 100, 120] as const,
        color: [1, 1, 1, 1] as const,
        sequence: column,
        z: 0,
      }
    })
    const snapshot: DomLayoutSnapshot = {
      width: 100,
      height: 120,
      glyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 100,
          clip: [0, 0, 100, 120],
          textAlign: 'justify',
        },
      ],
      requests: [],
      atlasSignature: 'face',
      lineCount: 2,
    }
    const same = reflowSnapshot(snapshot, 100).glyphs.map((g) => g.originX)
    same.forEach((x, index) => expect(x).toBeCloseTo(glyphs[index]!.originX))
    // Four characters (64) on each line at 70: 6 over 3 breaks; the last line keeps 16.
    const narrow = reflowSnapshot(snapshot, 70).glyphs.map((g) => g.originX)
    expect(narrow.slice(0, 4).map((x) => +x.toFixed(6))).toEqual([0, 18, 36, 54])
    expect(narrow.slice(4).map((x) => +x.toFixed(6))).toEqual([0, 16, 32, 48])
  })

  it('leaves a justified capture without natural spaces at its measured spacing', () => {
    // A capture taken where Canvas cannot measure (jsdom) records no word spaces to widen.
    const plain = capture(['alpha', 'beta', 'gamma'], 200)
    const justified = { ...plain, blocks: [{ ...plain.blocks[0]!, textAlign: 'justify' as const }] }
    expect(reflowSnapshot(justified, 120).glyphs.map((g) => g.originX)).toEqual(
      reflowSnapshot(plain, 120).glyphs.map((g) => g.originX),
    )
  })

  it('reflowSnapshotWithState matches reflowSnapshot across consecutive width changes without mutating input', () => {
    const base = capture(['alpha', 'beta', 'gamma', 'delta'], 200)
    const withMotionAndSnap: DomLayoutSnapshot = {
      ...base,
      snapGrid: [2, 2],
      glyphs: base.glyphs.map((g, i) => ({
        ...g,
        snap: [0.25, -0.25] as const,
        motionOrigin: [g.originX + 5, g.lineBottom + 5, i] as const,
        ...(i === 0 ? { shapeGroup: 1 } : {}),
      })),
    }
    const frozenOrigins = withMotionAndSnap.glyphs.map((g) => g.originX)
    const state = createReflowState(withMotionAndSnap)

    for (const width of [95, 160, 75, 200]) {
      const expected = reflowSnapshot(withMotionAndSnap, width)
      const actual = reflowSnapshotWithState(withMotionAndSnap, width, state)
      expect(actual.width).toBe(expected.width)
      expect(actual.height).toBeCloseTo(expected.height, 9)
      expect(actual.lineCount).toBe(expected.lineCount)
      expect(actual.glyphs.map((g) => g.originX)).toEqual(expected.glyphs.map((g) => g.originX))
      expect(actual.glyphs.map((g) => g.lineBottom)).toEqual(
        expected.glyphs.map((g) => g.lineBottom),
      )
      expect(actual.glyphs.map((g) => g.sequence)).toEqual(expected.glyphs.map((g) => g.sequence))
      expect(actual.glyphs.map((g) => [...g.clip])).toEqual(expected.glyphs.map((g) => [...g.clip]))
      expect(actual.glyphs.map((g) => [...(g.motionOrigin ?? [])])).toEqual(
        expected.glyphs.map((g) => [...(g.motionOrigin ?? [])]),
      )
      expect(actual.glyphs.map((g) => [...(g.snap ?? [])])).toEqual(
        expected.glyphs.map((g) => [...(g.snap ?? [])]),
      )
    }
    expect(withMotionAndSnap.glyphs.map((g) => g.originX)).toEqual(frozenOrigins)
  })

  it('preserves SNAPSHOT_FLAG_NO_DECORATIONS across reflowSnapshot and reflowSnapshotWithState without snapGrid', () => {
    const base = capture(['alpha', 'beta', 'gamma', 'delta'], 120)
    snapshotFlags.set(base, SNAPSHOT_FLAG_NO_DECORATIONS)

    const once = reflowSnapshot(base, 80)
    expect((snapshotFlags.get(once) ?? 0) & SNAPSHOT_FLAG_NO_DECORATIONS).toBe(
      SNAPSHOT_FLAG_NO_DECORATIONS,
    )
    expect(hasDecorations(once)).toBe(false)

    const state = createReflowState(base)
    const stateful = reflowSnapshotWithState(base, 80, state)
    expect((snapshotFlags.get(stateful) ?? 0) & SNAPSHOT_FLAG_NO_DECORATIONS).toBe(
      SNAPSHOT_FLAG_NO_DECORATIONS,
    )
    expect(hasDecorations(stateful)).toBe(false)
    expect(stateful.glyphs.map((g) => g.originX)).toEqual(once.glyphs.map((g) => g.originX))
    expect(stateful.glyphs.map((g) => g.lineBottom)).toEqual(once.glyphs.map((g) => g.lineBottom))
  })

  it('preserves SNAPSHOT_FLAG_UNCLIPPED on unclipped reflow, omits it on clipped reflow, and never sets IMMUTABLE_DOM', () => {
    const unclipped = capture(['alpha', 'beta', 'gamma', 'delta'], 120)
    snapshotFlags.set(
      unclipped,
      SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
    )

    const once = reflowSnapshot(unclipped, 80)
    expect(isUnclippedSnapshot(once)).toBe(true)
    expect(isDomSnapshot(once)).toBe(false)

    const state = createReflowState(unclipped)
    for (const width of [80, 160, 60]) {
      const stateful = reflowSnapshotWithState(unclipped, width, state)
      expect(isUnclippedSnapshot(stateful)).toBe(true)
      expect(isDomSnapshot(stateful)).toBe(false)
    }

    const overflowClipped = capture(['alpha', 'beta', 'gamma'], 120)
    snapshotFlags.set(overflowClipped, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS)
    expect(isUnclippedSnapshot(overflowClipped)).toBe(false)

    const clippedOnce = reflowSnapshot(overflowClipped, 80)
    expect(isUnclippedSnapshot(clippedOnce)).toBe(false)
    expect(isDomSnapshot(clippedOnce)).toBe(false)

    const clippedState = createReflowState(overflowClipped)
    const clippedStateful = reflowSnapshotWithState(overflowClipped, 80, clippedState)
    expect(isUnclippedSnapshot(clippedStateful)).toBe(false)
    expect(isDomSnapshot(clippedStateful)).toBe(false)
  })

  it('matches reflowSnapshot across consecutive reflowSnapshotWithState calls for RTL, justify, snap, shapes, hard breaks, and CJK', () => {
    const rtlJustified = rangeCapture(
      ['alpha', 'beta', '\ngamma', 'delta', 'epsilon'],
      200,
      'justify',
      {
        rtl: true,
        alignLast: 'center',
      },
    )
    const cjkGlyphs: GlyphLayout[] = Array.from('東京日本語', (ch, i) => ({
      glyphKey: `face\u0000${ch}`,
      fontSize: 16,
      originX: i * 16,
      lineBottom: 100,
      advance: 16,
      block: 0,
      breakBefore: 'soft' as const,
      gapBefore: 0,
      clip: [0, 0, 200, 120] as const,
      color: [1, 1, 1, 1] as const,
      sequence: i,
      z: 0,
    }))
    const cjkSnap: DomLayoutSnapshot = {
      width: 200,
      height: 120,
      glyphs: cjkGlyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 200,
          clip: [0, 0, 200, 120],
          textAlign: 'justify',
        },
      ],
      requests: [],
      atlasSignature: 'face',
      lineCount: 1,
    }
    const baseShape = capture(['ab', 'cd', 'ef'], 120)
    const shapedSnap: DomLayoutSnapshot = {
      ...baseShape,
      snapGrid: [2, 2],
      glyphs: baseShape.glyphs.map((g, i) => ({
        ...g,
        snap: [0.25, -0.25] as const,
        motionOrigin: [g.originX + 2, g.lineBottom + 2, i] as const,
        ...(i === 2 || i === 3 ? { shapeGroup: 0 } : {}),
      })),
    }

    for (const snap of [rtlJustified, cjkSnap, shapedSnap]) {
      const state = createReflowState(snap)
      for (const width of [90, 240, 55, 130, 200]) {
        const expected = reflowSnapshot(snap, width)
        const actual = reflowSnapshotWithState(snap, width, state)
        expect(actual.width).toBe(expected.width)
        expect(actual.height).toBeCloseTo(expected.height, 9)
        expect(actual.lineCount).toBe(expected.lineCount)
        expect(actual.glyphs.map((g) => g.originX)).toEqual(expected.glyphs.map((g) => g.originX))
        expect(actual.glyphs.map((g) => g.lineBottom)).toEqual(
          expected.glyphs.map((g) => g.lineBottom),
        )
        expect(actual.glyphs.map((g) => g.sequence)).toEqual(expected.glyphs.map((g) => g.sequence))
        expect(actual.glyphs.map((g) => [...g.clip])).toEqual(
          expected.glyphs.map((g) => [...g.clip]),
        )
        expect(actual.glyphs.map((g) => [...(g.motionOrigin ?? [])])).toEqual(
          expected.glyphs.map((g) => [...(g.motionOrigin ?? [])]),
        )
        expect(actual.glyphs.map((g) => [...(g.snap ?? [])])).toEqual(
          expected.glyphs.map((g) => [...(g.snap ?? [])]),
        )
      }
    }
  })

  // Texts that need more than a place on their line, each with whether the direct path takes them.
  it.each([
    ['an icon before the first line', [18, 28, 44, 54, 64, 20, 30, 40, 50], 2, true],
    ['a mark in the far corner', [30, 40, 90, 46, 56, 35, 45, 55, 65], 2, true],
    ['letters that a script moved', [3, 11, 31, 38, 52, 9, 23, 30, 44], 2, true],
    ['words that run the other way', [46, 36, 30, 20, 10, 30, 40, 50, 60], 2, false],
  ] as const)('places %s directly as reflowSnapshot does', (_, xs, wordEnd, taken) => {
    for (const textAlign of ['left', 'center'] as const) {
      const atlas = letterAtlas()
      const base = capture(['ab', 'cde', 'fghi'], 100)
      const snapshot: DomLayoutSnapshot = {
        ...base,
        glyphs: base.glyphs.map((glyph, index) => ({ ...glyph, originX: xs[index]! })),
        blocks: [{ ...base.blocks[0]!, textAlign }],
      }
      expect(base.glyphs[wordEnd]!.breakBefore).toBe('soft')
      snapshotFlags.set(
        snapshot,
        SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
      )
      const draw = () =>
        createGlyphGeometry(snapshot, atlas, 6, undefined, {
          omitUnclipped: true,
          omitZeroMeta: true,
        }).geometry
      const [expected, geometry] = [draw(), draw()]
      const runs = ensureReflowRuns(snapshot, createReflowState(snapshot))
      for (const width of [130, 60, 100]) {
        const placed = reflowGlyphGeometryDirect(geometry, snapshot, atlas, width, 6, runs)
        expect(placed !== null).toBe(taken || width === 100)
        if (!placed) continue
        updateGlyphGeometry(expected, reflowSnapshot(snapshot, width), atlas, 6)
        expect(Array.from(geometry.getAttribute('sdfRect').array)).toEqual(
          Array.from(expected.getAttribute('sdfRect').array),
        )
      }
    }
  })

  it('reflowDirectToRects matches reflowSnapshot + updateGlyphGeometry bit-for-bit across alignments and widths', () => {
    const atlas = letterAtlas()
    for (const [align, moved] of [
      ['left', 0],
      ['center', 0],
      ['right', 0],
      ['justify', 0],
      // Text that hangs out of its block.
      ['center', -5],
      ['right', -5],
    ] as const) {
      const base = capture(['ab', 'cde', 'fg', '\nhi', 'jklm', 'no'], 160)
      let depthReads = 0
      const glyphs: GlyphLayout[] = base.glyphs.map((g) => ({
        ...g,
        originX: g.originX + moved,
        glyphKey: `face\u0000${g.glyphKey.slice(-1)}`,
        get z() {
          depthReads++
          return 1.5
        },
      }))
      const snap: DomLayoutSnapshot = {
        ...base,
        glyphs,
        blocks: [
          {
            ...base.blocks[0]!,
            textAlign: align,
            ...(align === 'justify' ? { textAlignLast: 'left' as const } : {}),
          },
        ],
      }
      snapshotFlags.set(
        snap,
        SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
      )

      const refGeom = createGlyphGeometry(snap, atlas, 6, undefined, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }).geometry
      const dirGeom = createGlyphGeometry(snap, atlas, 6, undefined, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }).geometry

      const runs = ensureReflowRuns(snap, createReflowState(snap))
      // Include exact soft-break thresholds (20 + 6 + 30), fractional widths on either
      // side, and ample space around a forced break. Only the container bounds may change
      // between two widths that preserve all left-aligned breaks.
      for (const width of [70, 71, 55.999, 56, 56.001, 57, 82, 220, 219, 45, 160]) {
        if (width === 57) {
          const rect = dirGeom.getAttribute('sdfRect')
          rect.setX(0, -9999)
          rect.needsUpdate = true
        }
        const reflowed = reflowSnapshot(snap, width)
        const expectedMaxSeq = updateGlyphGeometry(refGeom, reflowed, atlas, 6)
        expect(expectedMaxSeq).not.toBeNull()

        depthReads = 0
        const direct = reflowGlyphGeometryDirect(dirGeom, snap, atlas, width, 6, runs)
        expect(direct).not.toBeNull()
        if (width !== 70) expect(depthReads).toBe(0)

        expect(direct!.width).toBe(reflowed.width)
        expect(direct!.height).toBeCloseTo(reflowed.height, 12)
        expect(direct!.lines).toBe(reflowed.lineCount)
        expect(direct!.maxSequence).toBe(expectedMaxSeq)
        expect((dirGeom as unknown as Record<symbol, unknown>)[UNIFORM_DEPTH]).toBe(
          (refGeom as unknown as Record<symbol, unknown>)[UNIFORM_DEPTH],
        )
        expect(Array.from(dirGeom.getAttribute('sdfRect').array)).toEqual(
          Array.from(refGeom.getAttribute('sdfRect').array),
        )
        expect(dirGeom.boundingBox?.min.toArray()).toEqual(refGeom.boundingBox?.min.toArray())
        expect(dirGeom.boundingBox?.max.toArray()).toEqual(refGeom.boundingBox?.max.toArray())
        expect(dirGeom.boundingSphere?.center.toArray()).toEqual(
          refGeom.boundingSphere?.center.toArray(),
        )
        expect(dirGeom.boundingSphere?.radius).toBe(refGeom.boundingSphere?.radius)
      }
    }
  })
})

/**
 * The same capture in world units, `pixelsPerUnit` pixels each, with the layout scale a capture
 * records. Chrome lays out in CSS pixels, or in device pixels (`layoutScale` to a CSS one).
 */
function inUnits(
  snapshot: DomLayoutSnapshot,
  pixelsPerUnit: number,
  layoutScale = 1,
): DomLayoutSnapshot {
  const unit = 1 / pixelsPerUnit
  const box = ([a, b, c, d]: GlyphLayout['clip']) =>
    [a * unit, b * unit, c * unit, d * unit] as const
  const scaled = {
    ...snapshot,
    width: snapshot.width * unit,
    height: snapshot.height * unit,
    glyphs: snapshot.glyphs.map((glyph) => ({
      ...glyph,
      fontSize: glyph.fontSize * unit,
      originX: glyph.originX * unit,
      lineBottom: glyph.lineBottom * unit,
      advance: glyph.advance * unit,
      clip: box(glyph.clip),
      ...(glyph.gapBefore === undefined ? {} : { gapBefore: glyph.gapBefore * unit }),
      ...(glyph.decorationWidth === undefined
        ? {}
        : { decorationWidth: glyph.decorationWidth * unit }),
    })),
    blocks: snapshot.blocks.map((block) => ({
      ...block,
      left: block.left * unit,
      firstBaseline: block.firstBaseline * unit,
      linePitch: block.linePitch * unit,
      width: block.width * unit,
      clip: box(block.clip),
    })),
    layoutScale: pixelsPerUnit * layoutScale,
  }
  return scaled
}

describe('reflowSnapshot line width', () => {
  // Chrome cuts a width to 1/64 of a layout pixel, and a line may be one more 64th wide.
  const widestLine = (width: number, layoutScale: number) =>
    (Math.floor(width * 64 * layoutScale) + 1) / 64 / layoutScale
  const SCALES = [
    [1, 1],
    [10, 1],
    [3, 1],
    [1, 2],
    [10, 1.5],
  ] as const

  it.each([
    ['left', false],
    ['center', false],
    ['right', false],
    ['justify', false],
    ['left', true],
    ['center', true],
    ['right', true],
    ['justify', true],
  ] as const)('breaks %s-aligned lines (rtl: %s) where Chrome does at any scale', (align, rtl) => {
    const natural = rangeCapture(PROSE, 200, align, { rtl })
    for (const [pixelsPerUnit, layoutScale] of SCALES) {
      const captured = inUnits(natural, pixelsPerUnit, layoutScale)
      const state = createReflowState(captured)
      // Lines of these widths fit: 'alpha beta', 'gamma delta', 'epsilon zeta', three words.
      for (const fits of [96, 106, 116, 152]) {
        for (const missing of [0, 0.004, 0.01, 0.02, 0.5]) {
          const width = fits - missing
          const limit = widestLine(width, layoutScale)
          const truth = rangeCapture(PROSE, width, align, { rtl, limit })
          const at = `${width} px, ${pixelsPerUnit} px per unit, layout at ${layoutScale}`
          for (const reflowed of [
            reflowSnapshot(captured, width / pixelsPerUnit),
            reflowSnapshotWithState(captured, width / pixelsPerUnit, state),
          ]) {
            expect(lines(reflowed), at).toEqual(lines(truth))
            expect(reflowed.lineCount, at).toBe(truth.lineCount)
            for (const [index, glyph] of truth.glyphs.entries()) {
              const placed = reflowed.glyphs[index]!.originX * pixelsPerUnit
              expect(Math.abs(placed - glyph.originX), at).toBeLessThan(0.016)
            }
          }
        }
      }
    }
  })

  it('aligns, justifies and clips by the width itself', () => {
    // 'gamma delta' is 106 wide: 0.01 too much, and still one line.
    const width = 105.99
    for (const [align, left, right] of [
      ['right', 9.99, width],
      ['center', 4.995, 100.995],
      ['justify', 0, width],
    ] as const) {
      const reflowed = reflowSnapshot(inUnits(rangeCapture(PROSE, 200, align), 1), width)
      expect(lines(reflowed).slice(0, 2)).toEqual(['alphabeta', 'gammadelta'])
      const [first, second] = lineEdges(reflowed)
      expectEdges(first!, left, right)
      expectEdges(second!, 0, 106)
      expect(reflowed.glyphs[0]!.clip[2]).toBeCloseTo(width, 9)
    }
  })

  it.each([
    ['one left-aligned block', 'left'],
    ['a right-aligned one', 'right'],
  ] as const)('breaks the drawn lines alike, retained between widths: %s', (_, align) => {
    const atlas = letterAtlas()
    const bare = { omitUnclipped: true, omitZeroMeta: true }
    for (const [pixelsPerUnit, layoutScale] of SCALES) {
      const captured = inUnits(rangeCapture(PROSE, 200, align), pixelsPerUnit, layoutScale)
      snapshotFlags.set(
        captured,
        SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
      )
      const drawn = createGlyphGeometry(captured, atlas, 6, undefined, bare).geometry
      const expected = createGlyphGeometry(captured, atlas, 6, undefined, bare).geometry
      const runs = ensureReflowRuns(captured, createReflowState(captured))
      // Down past two limits and up again. 'alpha beta' is 96 wide: from 95.996 to 95.98, only the
      // limit says whether it still fits.
      for (const width of [96, 95.996, 95.99, 95.98, 95.99, 95.996, 96.5, 152, 151.99, 151.98]) {
        const direct = reflowGlyphGeometryDirect(
          drawn,
          captured,
          atlas,
          width / pixelsPerUnit,
          6,
          runs,
        )
        const limit = widestLine(width, layoutScale)
        expect(direct!.lines).toBe(rangeCapture(PROSE, width, align, { limit }).lineCount)
        const reflowed = reflowSnapshot(captured, width / pixelsPerUnit)
        expect(updateGlyphGeometry(expected, reflowed, atlas, 6)).toBe(direct!.maxSequence)
        expect(Array.from(drawn.getAttribute('sdfRect').array)).toEqual(
          Array.from(expected.getAttribute('sdfRect').array),
        )
      }
    }
  })

  it('leaves columns of vertical text alone', () => {
    const base = rangeCapture(PROSE, 200)
    const columns: DomLayoutSnapshot = {
      ...base,
      blocks: [{ ...base.blocks[0]!, linePitch: 0, vertical: true }],
    }
    const captured = inUnits(columns, 1)
    for (const width of [96, 95.99, 30]) {
      expect(reflowSnapshot(captured, width).glyphs).toEqual(captured.glyphs)
    }
  })

  it('finds the layout scale of a snapped capture in its grid, and fits exactly without one', () => {
    const { layoutScale: _, ...unknown } = inUnits(
      rangeCapture(PROSE, 200),
      10,
    ) as DomLayoutSnapshot & {
      layoutScale: number
    }
    const firstLine = (snapshot: DomLayoutSnapshot, width: number) =>
      lines(reflowSnapshot(snapshot, width / 10))[0]
    // Two device pixels to a CSS one, ten CSS pixels to a unit.
    const snapped: DomLayoutSnapshot = { ...unknown, snapGrid: [80, 20] }
    expect(firstLine(snapped, 95.995)).toBe('alphabeta')
    expect(firstLine(snapped, 95.99)).toBe('alpha')
    expect(firstLine(unknown, 96.001)).toBe('alphabeta')
    expect(firstLine(unknown, 95.995)).toBe('alpha')
  })
})
