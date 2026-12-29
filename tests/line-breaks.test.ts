import { describe, expect, it } from 'vitest'

import { canBreakBetween, canBreakCjk, pieceOf } from '../src/text/lineBreaks.js'
import { reflowSnapshot } from '../src/text/reflow.js'
import type { DomLayoutSnapshot, GlyphLayout, TextBlockLayout } from '../src/types.js'

const graphemes = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

/** Cuts a word where a line may end: `state-|of-|the-|art`. */
const cut = (word: string): string => {
  const characters = Array.from(graphemes.segment(word), ({ segment }) => segment)
  return characters
    .map((character, i) =>
      i > 0 && canBreakBetween(characters[i - 2] ?? '', characters[i - 1]!, character)
        ? `|${character}`
        : character,
    )
    .join('')
}

describe('canBreakBetween', () => {
  // Each line was read from Chrome 159, which breaks them at these places and no other.
  it.each([
    'state-|of-|the-|art',
    'up-|to-|date,',
    '555-|0199',
    '9-|to-|5',
    'B-|12',
    '-5',
    '-|-|watch',
    'pre-)',
    '$20-$30',
    '#a-|#b',
    '10–|20',
    'garden|—|quiet',
    '“a”—|b',
    '3−4',
    'non‑breaking',
    'and/or',
    'https://example.com/docs?|lang=en',
    'mail@example.com',
    'wait…|what',
    'is?|it',
    'x!y',
    'f(x)',
    '(a)|(b)',
    '100%|(really)',
    '“Yes,”',
    'it’s',
    '¿Qué?',
    '1,000.50',
    '12:30',
    'a|🌸|b',
    '❤️|b',
  ])('%s', (word) => {
    expect(cut(word.replaceAll('|', ''))).toBe(word)
  })
})

describe('canBreakCjk', () => {
  it.each([
    ['花', '園', true],
    ['園', 'A', true],
    ['A', '園', true],
    ['。', '花', true],
    ['花', '。', false],
    ['「', '花', false],
    ['花', '」', false],
    ['花', ')', false],
    ['¥', '花', false],
    ['｢', '花', false],
    ['花', '｣', false],
    ['」', '花', true],
    ['«', '花', false],
    ['花', '»', false],
    ['a', 'b', false],
    ['\u200b', 'b', true],
    ['', '花', false],
  ])('%s then %s: %s', (left, right, expected) => {
    expect(canBreakCjk(left, right)).toBe(expected)
  })
})

describe('pieceOf', () => {
  it('reads the text of plain, shaped and rotated glyph keys', () => {
    expect(pieceOf('face\u0000a')).toEqual(['a', 0])
    expect(pieceOf('face\u0000-')).toEqual(['-', 1])
    expect(pieceOf('face\u0000\u0001ltr\u0001th\u00010\u0001ที่')).toEqual(['ที่', 2])
    expect(pieceOf('face\u0000花')).toEqual(['花', 3])
  })
})

interface Line {
  readonly text: string
  /** Distance to the line above. */
  readonly step?: number
  readonly x?: number
  readonly fontSize?: number
  /** This line starts after a forced break, or where the text wrapped. */
  readonly hard?: boolean
}

/** A captured block: every character is 10 wide, a space 5. */
function capture(
  width: number,
  lines: readonly Line[],
  block: Partial<TextBlockLayout> = {},
): DomLayoutSnapshot {
  const glyphs: GlyphLayout[] = []
  let bottom = 100
  for (const [index, { text, step = 20, x = 0, fontSize = 16, hard = false }] of lines.entries()) {
    if (index > 0) bottom -= step
    let pen = x
    let breakBefore: GlyphLayout['breakBefore'] = hard ? 'hard' : 'soft'
    let gapBefore: number | undefined = index > 0 && !hard ? 5 : undefined
    for (const { segment } of graphemes.segment(text)) {
      if (segment === ' ') {
        pen += 5
        breakBefore = 'soft'
        if (block.textAlign === 'justify') gapBefore = 5
        continue
      }
      glyphs.push({
        glyphKey: `face\u0000${segment}`,
        fontSize,
        originX: pen,
        lineBottom: bottom,
        advance: 10,
        block: 0,
        breakBefore,
        ...(gapBefore === undefined ? {} : { gapBefore }),
        clip: [0, 0, width, 120],
        color: [1, 1, 1, 1],
        sequence: glyphs.length,
        z: 0,
      })
      pen += 10
      breakBefore = 'none'
      gapBefore = undefined
    }
  }
  return {
    width,
    height: 120,
    glyphs,
    rects: [],
    blocks: [
      { left: 0, firstBaseline: 100, linePitch: 20, width, clip: [0, 0, width, 120], ...block },
    ],
    requests: [],
    atlasSignature: 'face',
    lineCount: lines.length,
  }
}

/** The lines of a snapshot, with the left edge and the distance from the first line of each. */
function lines(snapshot: DomLayoutSnapshot): [text: string, x: number, down: number][] {
  const rows = new Map<number, GlyphLayout[]>()
  const top = snapshot.glyphs[0]!.lineBottom
  for (const glyph of snapshot.glyphs) {
    const row = rows.get(glyph.lineBottom)
    if (row) row.push(glyph)
    else rows.set(glyph.lineBottom, [glyph])
  }
  return [...rows].map(([bottom, glyphs]) => [
    glyphs.map((glyph) => pieceOf(glyph.glyphKey)[0]).join(''),
    glyphs[0]!.originX,
    top - bottom,
  ])
}
const texts = (snapshot: DomLayoutSnapshot): string[] => lines(snapshot).map(([text]) => text)

describe('reflowSnapshot between spaces', () => {
  it('ends a line after a hyphen or a dash, and joins it again without a space', () => {
    const wide = capture(400, [{ text: 'a state-of-the-art idea' }])
    expect(texts(reflowSnapshot(wide, 90))).toEqual(['astate-', 'of-the-', 'artidea'])
    const narrow = capture(90, [{ text: 'a state-' }, { text: 'of-the-' }, { text: 'art idea' }])
    // The capture records a wrap with no space before it.
    const glyphs = narrow.glyphs.map((g) =>
      g.gapBefore === undefined ? g : { ...g, gapBefore: 0 },
    )
    const joined = reflowSnapshot({ ...narrow, glyphs }, 400)
    expect(joined.lineCount).toBe(1)
    expect(joined.glyphs.map((g) => g.originX)).toEqual(wide.glyphs.map((g) => g.originX))
  })

  it('ends a line of Thai, Lao, Khmer or Burmese text between words', () => {
    const thai = 'ดอกไม้บานในสวน'
    const starts = new Set(
      Array.from(
        new Intl.Segmenter('th', { granularity: 'word' }).segment(thai),
        ({ index }) => index,
      ),
    )
    const captured = capture(400, [{ text: thai }])
    for (const width of [60, 70, 80, 90, 100]) {
      const rows = texts(reflowSnapshot(captured, width))
      expect(rows.join('')).toBe(thai)
      expect(rows.length).toBeGreaterThan(1)
      let at = 0
      for (const row of rows) {
        expect(starts.has(at)).toBe(true)
        at += row.length
      }
    }
  })

  it('wraps Thai text at its spaces where the browser cannot find words', () => {
    const captured = capture(400, [{ text: 'ดอกไม้บาน ในสวน' }])
    const { Segmenter } = Intl
    Object.assign(Intl, { Segmenter: undefined })
    try {
      expect(texts(reflowSnapshot(captured, 60))).toEqual(['ดอกไม้บาน', 'ในสวน'])
    } finally {
      Object.assign(Intl, { Segmenter })
    }
  })

  it('keeps words that no rule parts, and text in an unknown key format', () => {
    expect(texts(reflowSnapshot(capture(400, [{ text: 'and/or 1,000.50' }]), 30))).toEqual([
      'and/or',
      '1,000.50',
    ])
  })

  it('does not widen a justified line after its hyphens', () => {
    const captured = capture(400, [{ text: 'on well-known art here' }], { textAlign: 'justify' })
    const reflowed = reflowSnapshot(captured, 140)
    expect(texts(reflowed)).toEqual(['onwell-known', 'arthere'])
    // The one space takes all 15 units left; `known` stays next to its hyphen.
    expect(reflowed.glyphs.slice(0, 12).map((g) => g.originX)).toEqual([
      0, 10, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130,
    ])
  })

  it('keeps kerning between characters that may part', () => {
    const captured = capture(400, [{ text: '花花花花' }])
    const glyphs = captured.glyphs.map((g, i) => ({
      ...g,
      originX: i * 9,
      advance: i < 3 ? 9 : 10,
      decorationWidth: 10,
      breakBefore: 'soft' as const,
      ...(i > 0 ? { gapBefore: 0 } : {}),
    }))
    // Four characters take 37 units, not 40.
    expect(reflowSnapshot({ ...captured, glyphs }, 37).lineCount).toBe(1)
    expect(reflowSnapshot({ ...captured, glyphs }, 36).lineCount).toBe(2)
  })
})

describe('reflowSnapshot across forced breaks', () => {
  const list = [
    { text: 'big title here', fontSize: 32, step: 0 },
    { text: 'one two three', step: 50, hard: true },
    { text: 'four five', step: 20 },
    { text: 'six seven', step: 36, x: 30, hard: true },
    { text: 'eight', step: 20, x: 30 },
  ]

  it('keeps the distance of headings, paragraphs and list items at the captured width', () => {
    const captured = capture(135, list)
    expect(lines(reflowSnapshot(captured, 135))).toEqual(lines(captured))
    expect(reflowSnapshot(captured, 135).height).toBe(captured.height)
  })

  it('wraps each of them on its own and pushes the rest down', () => {
    expect(lines(reflowSnapshot(capture(135, list), 100))).toEqual([
      ['bigtitle', 0, 0],
      // A heading of one line has no pitch of its own: the text's, at its size.
      ['here', 0, 40],
      ['onetwo', 0, 90],
      ['threefour', 0, 110],
      ['five', 0, 130],
      ['six', 30, 166],
      ['seven', 30, 186],
      ['eight', 30, 206],
    ])
  })

  it('indents only the first line of a paragraph', () => {
    const indented = capture(135, [{ text: 'one two three', x: 20 }, { text: 'four five six' }])
    expect(lines(reflowSnapshot(indented, 100)).map(([text, x]) => [text, x])).toEqual([
      ['onetwo', 20],
      ['threefour', 0],
      ['fivesix', 0],
    ])
    const single = capture(200, [{ text: 'one two three four', x: 20 }])
    expect(lines(reflowSnapshot(single, 100)).map(([text, x]) => [text, x])).toEqual([
      ['onetwo', 20],
      ['threefour', 0],
    ])
  })

  it('lets a first line hang to the left', () => {
    const hanging = capture(135, [{ text: 'one two three', x: -10 }, { text: 'four five six' }])
    expect(lines(reflowSnapshot(hanging, 100)).map(([text, x]) => [text, x])).toEqual([
      ['onetwo', -10],
      ['threefour', 0],
      ['fivesix', 0],
    ])
  })
})

describe('reflowSnapshot with letters off the baseline', () => {
  /** Captures the given lines with their digits raised. */
  const captured = (width: number, rows: readonly Line[]): DomLayoutSnapshot => {
    const snapshot = capture(width, rows)
    return {
      ...snapshot,
      glyphs: snapshot.glyphs.map((g) =>
        /\d$/.test(g.glyphKey) ? { ...g, fontSize: 10, lineBottom: g.lineBottom + 7 } : g,
      ),
    }
  }
  const heights = (snapshot: DomLayoutSnapshot): Record<string, number> => {
    const base = snapshot.glyphs[0]!.lineBottom
    return Object.fromEntries(
      snapshot.glyphs.map((g) => [pieceOf(g.glyphKey)[0], g.lineBottom - base]),
    )
  }

  it('keeps them raised where they start a new line', () => {
    const reflowed = reflowSnapshot(captured(400, [{ text: 'x2 ok 1up go' }]), 45)
    expect(reflowed.lineCount).toBe(3)
    expect(heights(reflowed)).toMatchObject({ x: 0, 2: 7, k: 0, 1: -13, u: -20, g: -40 })
  })

  it('finds the baseline of a captured line that starts with one', () => {
    const reflowed = reflowSnapshot(captured(45, [{ text: 'x2 ok' }, { text: '1up go' }]), 400)
    expect(reflowed.lineCount).toBe(1)
    expect(heights(reflowed)).toMatchObject({ x: 0, 2: 7, k: 0, 1: 7, u: 0, g: 0 })
  })
})
