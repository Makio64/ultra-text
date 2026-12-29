import {
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_RUN_MOTION,
  SNAPSHOT_FLAG_UNCLIPPED,
  isUnclippedSnapshot,
  snapshotFlags,
} from '../dom/markup.js'
import type { MutableGlyph } from '../dom/snapshot.js'
import type { DomLayoutSnapshot, GlyphLayout, TextBlockLayout } from '../types.js'
import {
  CJK_LETTER,
  LETTER,
  type Piece,
  UNSPACED_LETTER,
  canBreakBetween,
  pieceOf,
} from './lineBreaks.js'
import { snapGlyph } from './snap.js'

export { snapGlyph }

/**
 * Re-wraps a captured snapshot to a new content width without touching the DOM.
 *
 * Every metric this needs was measured by the browser at capture time: per-glyph
 * advances (so kerning survives), each word's own width, the gaps the browser put
 * between words and the natural width of their spaces, and each block's baseline
 * pitch. Line breaking is then a greedy pass over those numbers, which is why it costs
 * no layout read, no font measurement and no atlas work. Words wrap by their own width
 * in the block's content box, the space after a line's last word hanging as in CSS.
 * Reflowing back to the captured width gives the captured positions back. A capture made
 * with `pixelSnap` is re-wrapped from its unsnapped layout, and each glyph is then snapped
 * where it lands.
 *
 * Each line aligns as its block's captured `text-align` and `text-align-last` say: to
 * the left, the right or the centre, by the ink of its words, or justified. Padding, or the
 * other boxes of a row, may hold it off that place: it keeps this distance. A justified
 * line spreads its slack over its word spaces (and opt-in CJK breaks), never at a shape
 * glued to a word; a no-break space (U+00A0) is a word space it widens too, though no
 * line breaks there. The last line, and each line before a forced break, align by
 * `text-align-last`, or else on the start edge; a line of one word has no space to
 * spread and stays on the edge lines are laid from. Justification needs the natural word
 * spaces a browser capture records (Canvas measures them); a capture without them, such
 * as one taken in jsdom, keeps its justified blocks at their natural spacing.
 *
 * Lines also end where the browsers end them without a space: after hyphens and dashes,
 * between the words of Thai, Lao, Khmer and Burmese, and at `<wbr>` (`lineBreaks.ts`).
 * Text between two forced breaks wraps on its own, with its captured indent, its line
 * pitch and its distance to the text before it, and superscripts stay raised.
 *
 * This is a block-flow model, not a CSS engine. `white-space: nowrap`, soft hyphens,
 * `overflow-wrap`, `word-break: break-all`, full-width punctuation narrowed at a line's
 * edge, lines that smaller or raised text makes taller, bidi reordering within a line,
 * flex and grid rows that wrap or spread, and floats are not reproduced, and captured
 * background rectangles keep their captured geometry — only text moves.
 */
const rawOriginX = (glyph: GlyphLayout, grid: DomLayoutSnapshot['snapGrid']): number =>
  grid && glyph.snap ? glyph.originX - glyph.snap[0] : glyph.originX
const rawLineBottom = (glyph: GlyphLayout, grid: DomLayoutSnapshot['snapGrid']): number =>
  grid && glyph.snap ? glyph.lineBottom - glyph.snap[1] : glyph.lineBottom

/**
 * The widest line that fits `available`. Chrome cuts a width to 1/64 of a layout pixel, then takes
 * a line one 64th wider; the 0.001 covers rounding. A capture says how many layout pixels its unit
 * has: in `snapGrid`, or else in `layoutScale`. Without either, a line has to fit exactly.
 */
export const lineLimit = (snapshot: DomLayoutSnapshot, available: number): number => {
  const { layoutScale } = snapshot as { readonly layoutScale?: number }
  const steps = 64 * (snapshot.snapGrid?.[1] ?? layoutScale ?? 0)
  return steps ? (Math.floor(Math.fround(available * steps)) + 1.001) / steps : available
}

/** An advance leads to the next glyph, which is on the left in right-to-left text. */
const widthOf = ({ decorationWidth, advance, fontSize }: GlyphLayout, rtl: boolean): number =>
  decorationWidth ?? (rtl || advance > -2 * fontSize ? Math.abs(advance) : advance)

type PlacedGlyph = { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] } & {
  clip: [number, number, number, number]
}

export interface CachedRun {
  readonly end: number
  readonly lines: number
  readonly motion: boolean
  readonly overflowClip?: GlyphLayout['clip'] | undefined
  /** Seven numbers a word: its first glyph, its end, flags, ink width, gap, left edge, joined gaps. */
  readonly words?: readonly number[] | undefined
  /** Baseline of its first line, how far below it the last one is, and the distance between lines. */
  readonly first: number
  readonly depth: number
  readonly pitch: number
  /** How far its lines, and its first line on top of that, start from the block's edge. */
  readonly inset: number
  readonly indent: number
  /**
   * How far aligned lines stood to the right of their place, on top of that the first line (for
   * what lies before its text) and the last one (for what lies behind it), and out of the block.
   */
  readonly shift: number
  readonly lead: number
  readonly trail: number
  readonly out: number
  /** How far each glyph sits above the baseline of its line. */
  readonly rises?: Float64Array | undefined
}

export interface ReflowState {
  readonly glyphs: PlacedGlyph[]
  readonly clips: [number, number, number, number][]
  readonly blockClips: [number, number, number, number][]
  readonly glyphClips: ([number, number, number, number] | undefined)[]
  readonly motionOrigins: ([number, number, number] | undefined)[]
  readonly snaps: ([number, number] | undefined)[]
  /** Contiguous runs, word metrics, and original line counts depend only on the captured layout. */
  runs: CachedRun[]
}

export function createReflowState(_snapshot: DomLayoutSnapshot): ReflowState {
  return {
    glyphs: [],
    clips: [],
    blockClips: [],
    glyphClips: [],
    motionOrigins: [],
    snaps: [],
    runs: [],
  }
}

// Marks of a glyph: a line may start with it; it starts a captured line; it lies before the one
// before it, as in text of the other direction; its break has no space for justified text to widen.
const MAY_BREAK = 1
const LINE_START = 2
const BACKWARD = 4
const STILL = 8
let words: Intl.Segmenter | undefined

// Justified text widens the places beside Chinese and Japanese letters, not those beside Korean
// ones. A space it widens once behind these letters and signs, and twice behind an emoji.
const HANGUL = /[\u3130-\u318f\uac00-\ud7ff]/
const PLAIN =
  /(?![\u2020\u2021\u2030-\u2038\u203b-\u205e])[\p{L}\p{M}\p{Nd}\p{P}!-~\xa1-\xff\u20a0-\u20bf\u2122]$/u
const widens = (piece: Piece): boolean => piece[1] === CJK_LETTER && !HANGUL.test(piece[0])

/**
 * How far each glyph of a block sits above the baseline of its line, where fonts or sizes mix. The
 * largest letters of a line stand on it: of two baselines the one that more of them share. Fonts
 * reach below theirs by different amounts. Where the capture lacks baselines, as in Firefox and
 * Safari, the fonts that a line shares with those before it tell how it stands to them.
 */
function measureRises(
  rises: Float64Array,
  captured: readonly GlyphLayout[],
  from: number,
  to: number,
  grid: DomLayoutSnapshot['snapGrid'],
  marks: Uint8Array,
  pitch: number,
): void {
  const bottomAt = (index: number): number => rawLineBottom(captured[index]!, grid)
  const fontAt = (index: number): string => {
    const { fontSize, glyphKey } = captured[index]!
    return `${fontSize}${glyphKey.split('\0')[0]!}`
  }
  const letters = new Map<number, number>()
  const lines: { start: number; end: number; size: number; letter: number; base: number }[] = []
  let largest = 0
  for (let start = from, end = from; start < to; start = end) {
    while (++end < to && !(marks[end]! & LINE_START));
    let size = 0
    let letter = start
    let base = bottomAt(start)
    letters.clear()
    for (let i = start; i < end; i++) {
      const { fontSize, baselineOffset, shapeGroup } = captured[i]!
      if (shapeGroup !== undefined || fontSize < size) continue
      if (fontSize > size) letters.clear()
      size = fontSize
      const at = bottomAt(i) + (baselineOffset ?? 0)
      const count = (letters.get(at) ?? 0) + 1
      letters.set(at, count)
      if (count > (letters.get(base) ?? 0)) {
        base = at
        letter = i
      }
    }
    lines.push({ start, end, size, letter, base })
    largest = Math.max(largest, size)
  }
  const usual = new Map<string, number>()
  for (const [index, { start, end, size, letter, base }] of lines.entries()) {
    const fonts = new Map<string, number>()
    if (captured[letter]!.baselineOffset === undefined) {
      let face = ''
      let faceSize = 0
      for (let i = start; i < end; i++) {
        const { fontSize, glyphKey } = captured[i]!
        if (fontSize === faceSize && glyphKey.startsWith(face)) continue
        // How far raised or lowered text stands from the line tells nothing about its font.
        const rise = bottomAt(i) - base
        const smaller = size - fontSize
        const some = size * (smaller ? 0.05 : 0.15)
        if (rise < -some || rise > smaller * 0.4 + some) continue
        face = glyphKey.slice(0, glyphKey.indexOf('\0') + 1)
        faceSize = fontSize
        fonts.set(fontAt(i), rise)
      }
    }
    let above = 0
    for (const [font, rise] of fonts) {
      const known = usual.get(font)
      if (known === undefined) continue
      above = known - rise
      break
    }
    // Raised text that a line break cuts goes on as high as it was. It makes its line taller by that.
    const next = lines[index + 1]
    if (index && next && size < largest && captured[start]!.breakBefore !== 'hard') {
      const raised = rises[start - 1]! - bottomAt(start) + base
      if (raised > above && base - next.base > pitch + raised / 2) above = raised
    }
    for (const [font, rise] of fonts) usual.set(font, rise + above)
    for (let i = start; i < end; i++) rises[i] = bottomAt(i) - base + above
  }
}

/** The edges of a word without what stands far from it: a mark in a corner may be part of it. */
function widestPart(
  captured: readonly GlyphLayout[],
  from: number,
  to: number,
  rtl: boolean,
  grid: DomLayoutSnapshot['snapGrid'],
): [number, number] {
  const letters = captured
    .slice(from, to)
    .map((glyph) => ({ x: rawOriginX(glyph, grid), width: widthOf(glyph, rtl), glyph }))
    .sort((a, b) => a.x - b.x)
  let widest: [number, number] = [0, -1]
  let part: [number, number] | undefined
  for (const { x, width, glyph } of letters) {
    if (!part || x - part[1] > glyph.fontSize * 2) part = [x, x]
    part[1] = Math.max(part[1], x + width)
    if (part[1] - part[0] > widest[1] - widest[0]) widest = part
  }
  return widest
}

function buildRuns(snapshot: DomLayoutSnapshot): CachedRun[] {
  const captured: readonly Readonly<MutableGlyph>[] = snapshot.glyphs
  const totalGlyphs = captured.length
  const grid = snapshot.snapGrid
  const runs: CachedRun[] = []
  const marks = new Uint8Array(totalGlyphs)
  const pieces = new Map<string, Piece>()
  let allRises: Float64Array | undefined
  const pieceAt = (index: number): Piece => {
    const key = captured[index]!.glyphKey
    let piece = pieces.get(key)
    if (!piece) pieces.set(key, (piece = pieceOf(key)))
    return piece
  }
  const isLetters = (from: number, to: number): boolean => {
    for (let i = from; i < to; i++) if (/\p{L}/u.test(pieceAt(i)[0])) return true
    return false
  }
  // Marks the words of a stretch of text that has no spaces.
  const cutWords = (from: number, to: number): void => {
    if (typeof Intl.Segmenter !== 'function') return
    let text = ''
    for (let i = from; i < to; i++) text += pieceAt(i)[0]
    let at = 0
    let i = from
    words ??= new Intl.Segmenter(undefined, { granularity: 'word' })
    for (const { index } of words.segment(text)) {
      while (at < index) at += pieceAt(i++)[0].length
      if (at === index && i > from && !(marks[i]! & (LINE_START | BACKWARD))) marks[i]! |= MAY_BREAK
    }
  }
  let cursor = 0
  while (cursor < totalGlyphs) {
    const blockIndex = captured[cursor]!.block
    const block = snapshot.blocks[blockIndex]
    const blockPitch = block?.linePitch ?? 0
    const rtl = block?.direction === 'rtl'
    // Text between forced breaks makes a run of its own, which keeps its distance from the last.
    const starts: number[] = []
    let end = cursor
    let lines = 0
    let motion = false
    let mixed = false
    let text: GlyphLayout | undefined
    let ref = NaN
    let prevX = 0
    let prevWidth = 0
    let prevBottom = NaN
    // How far the line so far reaches, in reading direction and down, and its largest letters.
    let lineEnd = Infinity
    let lineLow = NaN
    let lineSize = 0
    let before = ''
    let left: Piece = ['', LETTER]
    let stretch = cursor
    for (; end < totalGlyphs && captured[end]!.block === blockIndex; end++) {
      const g = captured[end]!
      const { breakBefore } = g
      const bottom = rawLineBottom(g, grid)
      const x = rawOriginX(g, grid)
      const right = pieceAt(end)
      const width = widthOf(g, rtl)
      const edge = rtl ? -x : x + width
      const forced = end === cursor || breakBefore === 'hard'
      let starting = forced
      if (!forced && Math.abs(bottom - ref) > Math.max(blockPitch / 2, 1e-3)) {
        // Raised text keeps to its line. It touches the glyph before it, on either side, or it
        // stands behind the whole line so far and less than a line higher. The next line is lower
        // than all of this one. So is large text behind a small raised "$", but by less.
        const apart = Math.max(x - prevX - prevWidth, prevX - x - width)
        const touching = Math.abs(apart) < Math.min(width, prevWidth) / 2
        starting =
          (bottom < lineLow &&
            prevBottom - bottom >= g.fontSize * (rtl || x <= prevX ? 0.75 : 1.2)) ||
          bottom - prevBottom >= lineSize * (touching ? 1.2 : 0.95) ||
          !(touching || edge - width / 2 > lineEnd)
      }
      const spaced = forced || (breakBefore === 'soft' && g.gapBefore !== 0)
      let mark = 0
      if (g.shapeGroup !== undefined || g.motionOrigin !== undefined) motion = true
      if (g.shapeGroup === undefined) text ??= g
      if (starting) {
        mark = LINE_START
        ref = bottom
        lines++
      } else {
        if (Math.abs(bottom - ref) > blockPitch * 2e-3) mixed = true
        if (rtl ? x > prevX : x < prevX) mark = BACKWARD
      }
      lineEnd = starting ? edge : Math.max(lineEnd, edge)
      lineLow = starting ? bottom : Math.min(lineLow, bottom)
      lineSize = starting ? g.fontSize : Math.max(lineSize, g.fontSize)
      if (forced) starts.push(end)
      if (left[1] === UNSPACED_LETTER && (spaced || right[1] !== UNSPACED_LETTER)) {
        cutWords(stretch, end)
      }
      if (spaced || left[1] !== UNSPACED_LETTER) stretch = end
      const cjk = left[1] === CJK_LETTER || right[1] === CJK_LETTER
      if (spaced || (breakBefore === 'soft' && !(mark & BACKWARD))) {
        mark |= !spaced && !widens(left) && !widens(right) ? MAY_BREAK | STILL : MAY_BREAK
      } else if (
        !mark &&
        !cjk &&
        (left[1] === 1 || right[1] === 1) &&
        !captured[end - 1]!.nowrap &&
        canBreakBetween(before, left[0], right[0])
      ) {
        mark = MAY_BREAK
      }
      marks[end] = mark
      before = spaced ? '' : left[0]
      left = right
      prevX = x
      prevWidth = width
      prevBottom = bottom
    }
    if (left[1] === UNSPACED_LETTER) cutWords(stretch, end)
    if (!block || blockPitch <= 0) {
      runs.push({ end, lines: block?.linePitch === 0 ? 0 : lines, motion } as CachedRun)
      cursor = end
      continue
    }
    const rises = mixed ? (allRises ??= new Float64Array(totalGlyphs)) : undefined
    if (rises) measureRises(rises, captured, cursor, end, grid, marks, blockPitch)
    const refOf = (index: number): number =>
      rawLineBottom(captured[index]!, grid) - (rises ? rises[index]! : 0)
    const gc = text?.clip
    const bc = block.clip
    const overflowClip =
      gc && (gc[0] < bc[0] || gc[1] < bc[1] || gc[2] > bc[2] || gc[3] > bc[3]) ? gc : undefined
    const bodySize = captured[(cursor + end) >> 1]!.fontSize
    const justified = block.textAlign === 'justify' || block.textAlignLast === 'justify'
    for (let s = 0; s < starts.length; s++) {
      const from = starts[s]!
      const to = starts[s + 1] ?? end
      const words: number[] = []
      const { fontSize } = captured[from]!
      const first = refOf(from)
      let low = first
      let runLines = 1
      let edge = Infinity
      let restEdge = Infinity
      let out = 0
      let least = Infinity
      let most = -Infinity
      let firstOff = 0
      let lastOff = 0
      // Edges in reading direction. Text of the other direction makes a phrase, whose words come
      // before one another: where it starts and ends, the free room before it, and its word there.
      let lineNear = 0
      let near = 0
      let far = 0
      let room = 0
      let opening = -1
      let prevNear = 0
      let prevTurns = false
      let prevStart = from
      let pending = -1
      let apart = false
      const spare: { at: number; space: number; beyond: number; plain: boolean }[] = []
      // What a gap has beyond its space and the widening of its line is padding. The widening is the
      // smallest one that two spaces behind plain letters share: a single one may hold padding, or a
      // negative margin. An inline box of several words widens none of its own spaces.
      const keepPadding = (justifies: boolean): void => {
        const gaps = justifies
          ? spare
              .filter(({ plain, beyond }) => plain && beyond > fontSize * 0.002)
              .sort((a, b) => a.beyond - b.beyond)
          : spare
        const single = Math.min(...gaps.map(({ space }) => space))
        const shared = gaps.find(
          ({ beyond }, i) => (gaps[i + 1]?.beyond ?? 0) - beyond < fontSize * 0.06,
        )
        const widened = justifies ? (shared?.beyond ?? 0) : 0
        // Firefox widens the gap behind an inline element by up to half as much again.
        const some = Math.max(fontSize * 0.1, widened * 0.55)
        for (const { at, space, beyond } of gaps) {
          const padding = beyond - (widened && widened * Math.round(space / single))
          if (padding > some) words[at]! += padding
        }
        spare.length = 0
      }
      // Padding, or the other boxes of a row, hold lines off their aligned place: all of them by
      // what they share. An icon, a badge or an indent moves only the line that holds it. A line with
      // a mark before its text tells nothing.
      const endLine = (side: TextBlockLayout['textAlign']): void => {
        const at = (rtl ? -far : lineNear) - block.left
        const slack = block.width - far + lineNear
        out = Math.max(out, -at, at - slack)
        lastOff = 0
        if (!apart && slack > 0 && (side === 'center' || side === (rtl ? 'left' : 'right'))) {
          lastOff = at - alignedAt(side) * slack
          least = Math.min(least, lastOff)
          most = Math.max(most, lastOff)
        }
        if (runLines === 1) firstOff = lastOff
      }
      let start = from
      while (start < to) {
        const head = captured[start]!
        const lineStart = marks[start]! & LINE_START
        if (lineStart && low - refOf(start) > blockPitch / 2) {
          endLine(block.textAlign)
          keepPadding(block.textAlign === 'justify')
          runLines++
          low = refOf(start)
          apart = false
        }
        let wordEnd = start
        let wordLeft = Infinity
        let wordRight = -Infinity
        let joined = 0
        let wordHasGap = false
        let wordHasShape = false
        let holed = false
        do {
          const glyph = captured[wordEnd]!
          const x = rawOriginX(glyph, grid)
          const right = x + widthOf(glyph, rtl)
          // Justified text may widen a no-break space that much.
          if (
            wordEnd > start &&
            !glyph.gapBefore &&
            Math.max(x - wordRight, wordLeft - right) > glyph.fontSize * 2
          ) {
            holed = true
          }
          wordLeft = Math.min(wordLeft, x)
          wordRight = Math.max(wordRight, right)
          if (glyph.shapeGroup !== undefined) wordHasShape = true
          // A phrase of the other direction keeps the distances of its letters.
          if (
            justified &&
            glyph.gapBefore !== undefined &&
            wordEnd > start &&
            !(marks[wordEnd]! & BACKWARD)
          ) {
            wordHasGap = true
            joined += joinWidth(captured, wordEnd, rtl, grid)
          }
        } while (++wordEnd < to && !(marks[wordEnd]! & MAY_BREAK))
        if (holed) [wordLeft, wordRight] = widestPart(captured, start, wordEnd, rtl, grid)
        const offset = rtl ? block.left + block.width - wordRight : wordLeft - block.left
        if (runLines > 1) restEdge = Math.min(restEdge, offset)
        else edge = Math.min(edge, offset)
        const wordNear = rtl ? -wordRight : wordLeft
        const wordFar = rtl ? -wordLeft : wordRight
        // The captured distance is exact, but justified text widens it: at a space, and without one
        // where no plain letter stands before it.
        const last = pieceAt(Math.max(start - 1, 0))
        const plain = justified && !widens(last) && PLAIN.test(last[0])
        const { gapBefore = Infinity } = head
        const natural = justified && (gapBefore || !plain) ? gapBefore : Infinity
        const back = prevNear - wordFar
        const turned = !lineStart && wordNear < near && back > head.fontSize * -0.5
        const phrase = turned && back < head.fontSize * 2
        // Letters that run the other way show a phrase that a line break cuts.
        const next = wordEnd > start + 1 ? rawOriginX(captured[start + 1]!, grid) : wordLeft
        const turns = rtl ? next > rawOriginX(head, grid) : next < rawOriginX(head, grid)
        const joins = !!lineStart && prevTurns && isLetters(prevStart, start)
        let gap: number
        let jump = 0
        let beyond = 0
        if (phrase) {
          if (pending >= 0) words[pending]! |= 32
          gap = Math.min(natural, back)
          beyond = back - natural
          if (opening < 0) lineNear = wordNear
          else {
            words[opening] = Math.min(words[opening]!, (room -= near - wordNear))
            const before = spare.find(({ at }) => at === opening)
            if (before) before.beyond -= near - wordNear
          }
          near = wordNear
          far = Math.max(far, wordFar)
        } else {
          if (lineStart) {
            gap = head.gapBefore ?? head.fontSize * 0.26
            lineNear = wordNear
          } else {
            // What stands far before the text, as a mark in a corner does, moves up to it.
            if (turned) jump = wordNear - far
            room = wordNear - far - jump
            gap = Math.min(natural, room)
            beyond = room - natural
          }
          opening = lineStart ? -1 : words.length + 4
          near = wordNear
          far = wordFar
        }
        if (natural < Infinity) spare.push({ at: words.length + 4, space: natural, beyond, plain })
        if (jump) apart = true
        prevNear = wordNear
        prevTurns = turns || phrase
        prevStart = start
        pending = joins && !turns ? words.length + 2 : -1
        words.push(
          start,
          wordEnd,
          // Justified text widens its spaces, and the places where Chinese or Japanese may break.
          (head.gapBefore !== undefined && !(marks[start]! & STILL) ? 2 : 0) |
            (wordHasGap ? 4 : 0) |
            (wordHasShape ? 8 : 0) |
            (lineStart ? 16 : 0) |
            (phrase || (joins && turns) ? 32 : 0) |
            (jump ? 64 : 0) |
            // A mark in a corner, or the far box of a row, stands far from the words before it.
            (jump || (!lineStart && room > head.fontSize * 2) ? 128 : 0),
          wordRight - wordLeft + joined,
          gap,
          wordLeft,
          joined,
        )
        start = wordEnd
      }
      endLine(block.textAlignLast ?? block.textAlign)
      // The last line of text is widened too where an icon or generated text goes on below it: it
      // reaches the edge.
      const rest = rtl ? -far - block.left : block.left + block.width - far
      keepPadding(block.textAlignLast === 'justify' || Math.abs(rest) < fontSize * 0.1)
      // Lines that start away from the block's edge, as in a list, or only the first one does.
      const align = runLines > 1 ? block.textAlign : (block.textAlignLast ?? block.textAlign)
      const real = (offset: number): number =>
        (align && align !== 'justify') || Math.abs(offset) < fontSize * 0.1 ? 0 : offset
      const inset = runLines > 1 ? real(restEdge) : starts.length > 1 ? real(edge) : 0
      const before = (off: number): number => (rtl ? Math.min(off, 0) : Math.max(off, 0))
      const shift = runLines === 1 || least > most ? 0 : least > 0 ? least : Math.min(most, 0)
      const lead = before(firstOff - shift)
      const trail = lastOff - shift - before(lastOff - shift)
      runs.push({
        end: to,
        lines: runLines,
        motion,
        overflowClip,
        words,
        first,
        depth: first - low,
        // A heading of one line gives no pitch: the text's, at its size.
        pitch:
          runLines > 1 && (rises || starts.length > 1)
            ? (first - low) / (runLines - 1)
            : starts.length > 1
              ? (blockPitch * fontSize) / bodySize
              : blockPitch,
        inset,
        indent: real(edge - inset),
        shift,
        lead,
        trail,
        out,
        rises,
      })
    }
    cursor = end
  }
  return runs
}

/** @internal Lazily builds and caches word-wrap runs without cloning `PlacedGlyph` entries. */
export function ensureReflowRuns(
  snapshot: DomLayoutSnapshot,
  state: ReflowState,
): readonly CachedRun[] {
  if (state.runs.length === 0 && snapshot.glyphs.length > 0) state.runs = buildRuns(snapshot)
  return state.runs
}

export function reflowSnapshot(snapshot: DomLayoutSnapshot, width: number): DomLayoutSnapshot {
  return reflowSnapshotWithState(snapshot, width, createReflowState(snapshot))
}

/** Where in the room of its block an aligned line stands, from 0 at the left to 1. */
const alignedAt = (side: TextBlockLayout['textAlign']): number =>
  side === 'center' ? 0.5 : +(side === 'right')

/**
 * @internal The left end of an aligned line in a block that has `slack` to spare: as far from its
 * place as in the capture, but no farther out of the block.
 */
export const alignedLeft = (
  run: CachedRun,
  at: number,
  slack: number,
  first: boolean,
  last: boolean,
): number => {
  const place = at * slack + run.shift
  const left = place + (first ? run.lead : 0) + (last ? run.trail : 0)
  // What has no room beside the line stands on a line of its own.
  const fits = left >= -run.out && left <= slack + run.out
  return fits ? left : Math.min(Math.max(place, -run.out), slack + run.out)
}

/**
 * @internal How far a line moves that keeps the words of a captured line, and with them their
 * places, when its block has `slack` to spare where it had `was`. It stood `stood` from the left of
 * its block, and comes no farther out of it. A line too long for its block starts at the edge. One
 * whose parts stand far from one another, as a mark in a corner does, only moves (`stood` is NaN).
 */
export const keptMove = (
  run: CachedRun,
  at: number,
  slack: number,
  was: number,
  stood: number,
  rtl: boolean,
): number => {
  if (stood !== stood) return at * (slack - was)
  if (slack <= 0) return at * -Math.max(was, 0) + (rtl ? slack - Math.min(was, 0) : 0)
  const left = was > 0 ? stood + at * (slack - was) : at * slack
  return Math.min(Math.max(left, -run.out), slack + run.out) - stood
}

function joinWidth(
  captured: readonly GlyphLayout[],
  index: number,
  rtl: boolean,
  grid: DomLayoutSnapshot['snapGrid'],
): number {
  const left = captured[index - +!rtl]!
  return (
    captured[index]!.gapBefore! +
    rawOriginX(left, grid) +
    (left.decorationWidth ?? left.advance) -
    rawOriginX(captured[index - +rtl]!, grid)
  )
}

export function reflowSnapshotWithState(
  snapshot: DomLayoutSnapshot,
  width: number,
  state: ReflowState,
): DomLayoutSnapshot {
  if (!Number.isFinite(width) || width <= 0) {
    throw new RangeError('reflowSnapshot: width must be a positive finite number')
  }
  if (snapshot.textShaping === 'browser') {
    if (width === snapshot.width) return snapshot
    throw new Error('reflowSnapshot: browser-shaped text requires a DOM rebuild to change width')
  }
  const captured = snapshot.glyphs
  const totalGlyphs = captured.length
  if (totalGlyphs === 0) return { ...snapshot, width, lineCount: 0 }

  const grid = snapshot.snapGrid
  const hasGrid = grid !== undefined
  const widthDelta = width - snapshot.width
  const runs = ensureReflowRuns(snapshot, state)
  const { glyphs, clips } = state
  if (!glyphs.length) for (const glyph of captured) glyphs.push({ ...glyph } as PlacedGlyph)
  clips.length = 0
  let flowShift = 0
  let cursor = 0
  let lineCount = 0
  let hasShapeOrMotion = false
  let clip!: [number, number, number, number]
  let clipBlock = -1

  for (const run of runs) {
    const blockIndex = captured[cursor]!.block
    const block = snapshot.blocks[blockIndex]
    if (run.motion) hasShapeOrMotion = true
    // The captured width gives the captured letters back.
    if (!widthDelta || !block || block.linePitch <= 0) {
      const end = run.end
      for (let index = cursor; index < end; index++) {
        const glyph = captured[index]!
        if (index === cursor || glyph.clip !== captured[index - 1]!.clip) {
          clip = state.glyphClips[index] ??= [0, 0, 0, 0]
          for (let side = 0; side < 4; side++) clip[side] = glyph.clip[side]!
          clips.push(clip)
        }
        const slot = glyphs[index]!
        slot.originX = rawOriginX(glyph, grid)
        slot.lineBottom = rawLineBottom(glyph, grid)
        slot.sequence = glyph.sequence
        slot.clip = clip
        if (glyph.snap) slot.snap = glyph.snap
      }
      clipBlock = -1
      lineCount += run.lines
      cursor = end
      continue
    }

    const blockWidth = Math.max(0, block.width + widthDelta)
    const available = Math.max(0, blockWidth - run.inset)
    const limit = lineLimit(snapshot, available)
    const overflowClip = run.overflowClip
    if (blockIndex !== clipBlock) {
      clipBlock = blockIndex
      const bClip = block.clip
      clip = state.blockClips[blockIndex] ??= [0, 0, 0, 0]
      clip[0] = bClip[0]
      clip[2] = bClip[2] + blockWidth - block.width
      clip[3] = bClip[3] - flowShift
      if (overflowClip) {
        clip[0] += overflowClip[0] - bClip[0]
        clip[2] += overflowClip[2] - bClip[2]
        clip[3] = overflowClip[3] - flowShift
      }
      clips.push(clip)
    }
    let line = 0
    let penX = run.indent
    let lineSequence = 0
    let lineStart = 0
    let lineSpaces = 0
    // The line so far holds words of one captured line only, from its first on.
    let same = true
    // The phrase so far of the other direction: its place, its first glyph, and the spaces before it.
    let phraseX = 0
    let phraseStart = 0
    let turned = false
    let apart = false
    const rtl = block.direction === 'rtl'
    const align = block.textAlign
    const lastAlign = block.textAlignLast ?? (align === 'justify' ? undefined : align)
    const blockLeft = block.left + (rtl ? 0 : run.inset)
    const firstBaseline = run.first - flowShift
    const linePitch = run.pitch
    const rises = run.rises
    let baseline = firstBaseline

    const cachedWords = run.words!
    const wLen = cachedWords.length
    /** The captured baseline of the line that a glyph stands on. */
    const refOf = (index: number): number =>
      rawLineBottom(captured[index]!, grid) - (rises ? rises[index]! : 0)
    /** Moves the words of the line, up to the one at `to`, as its alignment says. */
    const alignLine = (to: number, side: typeof align): void => {
      const slack = available - penX
      const justify = side === 'justify'
      const at = side && !justify ? alignedAt(side) : +rtl
      if (!justify && at === +rtl && !turned) return
      if (same && (to === wLen || cachedWords[to + 2]! & 16) && !(justify && widthDelta)) {
        const end = cachedWords[to - 6]!
        const stood =
          (rtl ? slack : 0) + rawOriginX(captured[end - 1]!, grid) - glyphs[end - 1]!.originX
        const shift = keptMove(run, at, slack, slack - widthDelta, apart ? NaN : stood, rtl)
        for (let i = cachedWords[lineStart]!; i < end; i++) {
          glyphs[i]!.originX = rawOriginX(captured[i]!, grid) + shift
        }
        return
      }
      if ((!justify && at === +rtl) || slack <= 0) return
      const from = rtl ? slack : 0
      // A badge alone on the last line has its padding on both sides.
      const last = to === wLen && (at !== 0.5 || lineStart < to - 7)
      const shift = justify
        ? lineSpaces && (slack - 2 * from) / lineSpaces
        : alignedLeft(run, at, slack, line === 0, last) - from
      if (!shift) return
      let spaces = 0
      let phraseSpaces = 0
      for (let wi = lineStart; wi < to; wi += 7) {
        const start = cachedWords[wi]!
        const wFlags = cachedWords[wi + 2]!
        if (wi > lineStart && wFlags & 2) spaces++
        if (!justify || !(wFlags & 32) || wi === lineStart) {
          phraseStart = start
          phraseSpaces = spaces
        } else if (wFlags & 2) {
          for (let i = phraseStart; i < start; i++) glyphs[i]!.originX += shift
        }
        for (let i = start; i < cachedWords[wi + 1]!; i++) {
          if (wFlags & 4 && i > start && captured[i]!.gapBefore !== undefined) spaces++
          glyphs[i]!.originX += justify ? (wFlags & 32 ? phraseSpaces : spaces) * shift : shift
        }
      }
    }
    for (let wi = 0; wi < wLen; wi += 7) {
      const start = cachedWords[wi]!
      const wordEnd = cachedWords[wi + 1]!
      const wFlags = cachedWords[wi + 2]!
      const ink = cachedWords[wi + 3]!
      const gapBefore = cachedWords[wi + 4]!
      const wordLeft = cachedWords[wi + 5]!
      const joined = cachedWords[wi + 6]!
      if (lineSequence > 0 && penX + gapBefore + ink > limit) {
        alignLine(wi, align)
        line++
        // Lines that raised or larger text makes taller keep their distance while none changes.
        baseline =
          rises && same && wFlags & 16
            ? baseline - refOf(cachedWords[lineStart]!) + refOf(start)
            : rises
              ? baseline - linePitch
              : firstBaseline - line * linePitch
        penX = 0
        lineSequence = 0
        lineStart = wi
        lineSpaces = 0
        same = true
        turned = false
        apart = false
      }
      if (!(wFlags & 16) === (wi === lineStart)) same = false
      let x = lineSequence > 0 ? penX + gapBefore : penX
      const lineEnd = x + ink
      if (wFlags & 96) turned = true
      if (wFlags & 128) apart = true
      if (wFlags & 32 && lineSequence > 0) {
        // This word comes before the others of its phrase.
        const push = (rtl ? -1 : 1) * (lineEnd - penX)
        for (let i = phraseStart; i < start; i++) glyphs[i]!.originX += push
        x = phraseX
      } else {
        phraseX = x
        phraseStart = start
      }
      const left = rtl ? available - x - ink : x
      // Right-to-left text that leaves its block only for its inset, as a badge does, stays inside.
      const inside = rtl && left < -run.out && left + run.inset >= 0
      const baseOriginX = blockLeft + (inside ? -run.out : left) - wordLeft
      if (wi > lineStart && (wFlags & 2) !== 0) lineSpaces++
      const wordHasGap = (wFlags & 4) !== 0
      const wordHasShape = (wFlags & 8) !== 0
      if (!hasGrid && !rtl && !wordHasGap && !wordHasShape && !rises) {
        for (let index = start; index < wordEnd; index++) {
          const slot = glyphs[index]!
          slot.originX = baseOriginX + captured[index]!.originX
          slot.lineBottom = baseline
          slot.sequence = lineSequence++
          slot.clip = clip
        }
      } else {
        for (let index = start, shift = rtl ? joined : 0; index < wordEnd; index++) {
          const glyph = captured[index]!
          if (wordHasGap && index > start && glyph.gapBefore !== undefined) {
            lineSpaces++
            const j = joinWidth(captured, index, rtl, grid)
            shift += rtl ? -j : j
          }
          const nextSequence =
            wordHasShape &&
            glyph.shapeGroup !== undefined &&
            captured[index + 1]?.shapeGroup === glyph.shapeGroup
              ? lineSequence
              : lineSequence++
          const slot = glyphs[index]!
          slot.originX = baseOriginX + rawOriginX(glyph, grid) + shift
          slot.lineBottom = baseline + (rises ? rises[index]! : 0)
          slot.sequence = nextSequence
          slot.clip = clip
          if (glyph.snap) slot.snap = glyph.snap
        }
      }
      penX = lineEnd
    }
    const end = run.end
    alignLine(wLen, lastAlign)

    const added = rises ? firstBaseline - baseline - run.depth : (line + 1 - run.lines) * linePitch
    clip[1] = overflowClip ? overflowClip[1] - flowShift - added : baseline - linePitch

    flowShift += added
    lineCount += line + 1
    cursor = end
  }

  if (flowShift !== 0) {
    for (let i = 0, len = clips.length; i < len; i++) {
      const clip = clips[i]!
      clip[1] += flowShift
      clip[3] += flowShift
    }
  }

  if (hasGrid || hasShapeOrMotion) {
    for (let index = 0; index < totalGlyphs; index++) {
      const glyph = glyphs[index]!
      glyph.lineBottom += flowShift
      const original = captured[index]!
      if (!hasGrid && original.shapeGroup === undefined && !original.motionOrigin) continue
      const origX = rawOriginX(original, grid),
        origY = rawLineBottom(original, grid)
      if (original.shapeGroup !== undefined) {
        const dx = glyph.originX - origX
        const dy = glyph.lineBottom - origY
        const sg = (state.glyphClips[index] ??= [0, 0, 0, 0])
        sg[0] = Math.max(glyph.clip[0], original.clip[0] + dx)
        sg[1] = Math.max(glyph.clip[1], original.clip[1] + dy)
        sg[2] = Math.min(glyph.clip[2], original.clip[2] + dx)
        sg[3] = Math.min(glyph.clip[3], original.clip[3] + dy)
        glyph.clip = sg
      }
      if (original.motionOrigin) {
        const mo = (state.motionOrigins[index] ??= [0, 0, 0])
        mo[0] = original.motionOrigin[0] + glyph.originX - origX
        mo[1] = original.motionOrigin[1] + glyph.lineBottom - origY
        mo[2] = original.motionOrigin[2]
        glyph.motionOrigin = mo
      }
      if (grid && glyph.snap) {
        const dx = glyph.originX - origX,
          dy = origY - glyph.lineBottom + flowShift
        if (Math.abs(dx) + Math.abs(dy) < 1e-9) {
          glyph.originX += glyph.snap[0]
          glyph.lineBottom += glyph.snap[1]
        } else {
          snapGlyph(
            glyph,
            (dx - glyph.snap[0]) * grid[0],
            (dy + glyph.snap[1]) * grid[1],
            grid,
            0,
            (state.snaps[index] ??= [0, 0]),
          )
        }
      }
    }
  } else if (flowShift !== 0) {
    for (let index = 0; index < totalGlyphs; index++) {
      glyphs[index]!.lineBottom += flowShift
    }
  }
  const unclipped = isUnclippedSnapshot(snapshot)
  const result = {
    ...snapshot,
    glyphs,
    width,
    height: snapshot.height + flowShift,
    lineCount,
  } as DomLayoutSnapshot
  snapshotFlags.set(
    result,
    (hasShapeOrMotion ? SNAPSHOT_FLAG_RUN_MOTION : 0) |
      ((snapshotFlags.get(snapshot) ?? 0) & SNAPSHOT_FLAG_NO_DECORATIONS) |
      (unclipped ? SNAPSHOT_FLAG_UNCLIPPED : 0),
  )
  return result
}
