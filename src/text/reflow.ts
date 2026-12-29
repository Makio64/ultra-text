import {
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_RUN_MOTION,
  SNAPSHOT_FLAG_UNCLIPPED,
  isUnclippedSnapshot,
  snapshotFlags,
} from '../dom/markup.js'
import type { MutableGlyph } from '../dom/snapshot.js'
import type { DomLayoutSnapshot, GlyphLayout } from '../types.js'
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
 * Reflowing back to the captured width reproduces the captured positions, to the
 * layout's subpixel rounding where lines align. A capture made with `pixelSnap` is
 * re-wrapped from its unsnapped layout, and each glyph is then snapped where it lands.
 *
 * Each line aligns as its block's captured `text-align` and `text-align-last` say: to
 * the left, the right or the centre, by the ink of its words, or justified. A justified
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
 * edge, lines that smaller or raised text makes taller, bidi reordering within a line and
 * floats are not reproduced, and captured background rectangles keep their captured
 * geometry — only text moves.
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
  /** Baseline of its first line, and the distance between its lines. */
  readonly first: number
  readonly pitch: number
  /** How far its lines, and its first line on top of that, start from the block's edge. */
  readonly inset: number
  readonly indent: number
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

/**
 * How far each glyph of a block sits above the baseline of its line, where fonts or sizes mix.
 * A font keeps one distance from the baseline, so any font seen before tells where a line's is.
 */
function measureRises(
  rises: Float64Array,
  captured: readonly GlyphLayout[],
  from: number,
  to: number,
  grid: DomLayoutSnapshot['snapGrid'],
  marks: Uint8Array,
): void {
  const offsets = new Map<string, number>()
  const bottomAt = (index: number): number => rawLineBottom(captured[index]!, grid)
  const fontAt = (index: number): string => {
    const { fontSize, glyphKey } = captured[index]!
    return `${fontSize}${glyphKey.split('\0')[0]!}`
  }
  for (let start = from, end = from; start < to;) {
    while (++end < to && !(marks[end]! & LINE_START));
    let known = start
    while (known < end - 1 && !offsets.has(fontAt(known))) known++
    const seen = offsets.get(fontAt(known))
    const ref = seen === undefined ? bottomAt(start) : bottomAt(known) - seen
    for (; start < end; start++) {
      const font = fontAt(start)
      const rise = (rises[start] = bottomAt(start) - ref)
      if (!offsets.has(font)) offsets.set(font, rise)
    }
  }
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
    let before = ''
    let left: Piece = ['', LETTER]
    let stretch = cursor
    for (; end < totalGlyphs && captured[end]!.block === blockIndex; end++) {
      const g = captured[end]!
      const { breakBefore } = g
      const bottom = rawLineBottom(g, grid)
      const x = rawOriginX(g, grid)
      const right = pieceAt(end)
      const forced = end === cursor || breakBefore === 'hard'
      const spaced = forced || (breakBefore === 'soft' && g.gapBefore !== 0)
      let mark = 0
      if (g.shapeGroup !== undefined || g.motionOrigin !== undefined) motion = true
      if (g.shapeGroup === undefined) text ??= g
      if (forced || Math.abs(bottom - ref) > Math.max(blockPitch / 2, 1e-3)) {
        mark = LINE_START
        ref = bottom
        lines++
      } else {
        if (Math.abs(bottom - ref) > blockPitch * 2e-3) mixed = true
        if (rtl ? x > prevX : x < prevX) mark = BACKWARD
      }
      if (forced) starts.push(end)
      if (left[1] === UNSPACED_LETTER && (spaced || right[1] !== UNSPACED_LETTER)) {
        cutWords(stretch, end)
      }
      if (spaced || left[1] !== UNSPACED_LETTER) stretch = end
      const cjk = left[1] === CJK_LETTER || right[1] === CJK_LETTER
      if (spaced || breakBefore === 'soft') {
        mark |= !spaced && !cjk && left[0] ? MAY_BREAK | STILL : MAY_BREAK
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
    }
    if (left[1] === UNSPACED_LETTER) cutWords(stretch, end)
    if (!block || blockPitch <= 0) {
      runs.push({ end, lines: block?.linePitch === 0 ? 0 : lines, motion } as CachedRun)
      cursor = end
      continue
    }
    const rises = mixed ? (allRises ??= new Float64Array(totalGlyphs)) : undefined
    if (rises) measureRises(rises, captured, cursor, end, grid, marks)
    const refOf = (index: number): number =>
      rawLineBottom(captured[index]!, grid) - (rises ? rises[index]! : 0)
    const gc = text?.clip
    const bc = block.clip
    const overflowClip =
      gc && (gc[0] < bc[0] || gc[1] < bc[1] || gc[2] > bc[2] || gc[3] > bc[3]) ? gc : undefined
    const bodySize = captured[(cursor + end) >> 1]!.fontSize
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
      let prevLeft = 0
      let prevRight = 0
      let start = from
      while (start < to) {
        const head = captured[start]!
        const lineStart = marks[start]! & LINE_START
        if (lineStart && low - refOf(start) > blockPitch / 2) {
          runLines++
          low = refOf(start)
        }
        let wordEnd = start
        let wordWidth = 0
        let wordLeft = rawOriginX(head, grid)
        let wordRight = wordLeft
        let joined = 0
        let wordHasGap = false
        let wordHasShape = false
        let tail!: GlyphLayout
        do {
          tail = captured[wordEnd]!
          wordWidth += tail.advance
          if (tail.shapeGroup !== undefined) wordHasShape = true
          if (tail.gapBefore !== undefined && wordEnd > start) {
            wordHasGap = true
            joined += joinWidth(captured, wordEnd, rtl, grid)
          }
          if (rtl) {
            const gx = rawOriginX(tail, grid)
            wordLeft = Math.min(wordLeft, gx)
            wordRight = Math.max(wordRight, gx + (tail.decorationWidth ?? Math.abs(tail.advance)))
          }
        } while (++wordEnd < to && !(marks[wordEnd]! & MAY_BREAK))
        const tailDec = tail.decorationWidth ?? tail.advance
        const ink = (rtl ? wordRight - wordLeft : wordWidth - tail.advance + tailDec) + joined
        const offset = rtl ? block.left + block.width - wordRight : wordLeft - block.left
        if (runLines > 1) restEdge = Math.min(restEdge, offset)
        else edge = Math.min(edge, offset)
        words.push(
          start,
          wordEnd,
          // Justified text widens its spaces, and the places where Chinese or Japanese may break.
          (head.gapBefore !== undefined && !(marks[start]! & STILL) ? 2 : 0) |
            (wordHasGap ? 4 : 0) |
            (wordHasShape ? 8 : 0),
          ink,
          // The captured distance is exact, but justified text widens it.
          lineStart
            ? (head.gapBefore ?? head.fontSize * 0.26)
            : Math.min(
                head.gapBefore ?? Infinity,
                marks[start]! & BACKWARD ? 0 : rtl ? prevLeft - wordRight : wordLeft - prevRight,
              ),
          wordLeft,
          joined,
        )
        prevLeft = wordLeft
        prevRight = rawOriginX(tail, grid) + tailDec
        start = wordEnd
      }
      // Lines that start away from the block's edge, as in a list, or only the first one does.
      const align = runLines > 1 ? block.textAlign : (block.textAlignLast ?? block.textAlign)
      const real = (offset: number): number =>
        (align && align !== 'justify') || Math.abs(offset) < fontSize * 0.1 ? 0 : offset
      const inset = runLines > 1 ? real(restEdge) : starts.length > 1 ? real(edge) : 0
      runs.push({
        end: to,
        lines: runLines,
        motion,
        overflowClip,
        words,
        first,
        // A heading of one line gives no pitch: the text's, at its size.
        pitch:
          runLines > 1 && (rises || starts.length > 1)
            ? (first - low) / (runLines - 1)
            : starts.length > 1
              ? (blockPitch * fontSize) / bodySize
              : blockPitch,
        inset,
        indent: real(edge - inset),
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
    if (!block || block.linePitch <= 0) {
      const end = run.end
      for (let index = cursor; index < end; index++) {
        const glyph = captured[index]!
        const clip = (state.glyphClips[index] ??= [0, 0, 0, 0])
        for (let side = 0; side < 4; side++) clip[side] = glyph.clip[side]!
        const slot = glyphs[index]!
        slot.originX = rawOriginX(glyph, grid)
        slot.lineBottom = rawLineBottom(glyph, grid)
        slot.sequence = glyph.sequence
        slot.clip = clip
        if (glyph.snap) slot.snap = glyph.snap
        clips.push(clip)
      }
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
    const rtl = block.direction === 'rtl'
    const align = block.textAlign
    const lastAlign = block.textAlignLast ?? (align === 'justify' ? undefined : align)
    const blockLeft = block.left + (rtl ? 0 : run.inset)
    const firstBaseline = run.first - flowShift
    const linePitch = run.pitch
    const rises = run.rises

    const cachedWords = run.words!
    const wLen = cachedWords.length
    /** Moves the words of the line, up to the one at `to`, as its alignment says. */
    const alignLine = (to: number, side: typeof align): void => {
      const slack = available - penX
      if (!side || slack <= 0) return
      const justify = side === 'justify'
      const dir = rtl ? -slack : slack
      const shift = justify
        ? lineSpaces && dir / lineSpaces
        : side === 'center'
          ? dir * 0.5
          : (side === 'right') !== rtl
            ? dir
            : 0
      if (!shift) return
      let spaces = 0
      for (let wi = lineStart; wi < to; wi += 7) {
        const start = cachedWords[wi]!
        if (wi > lineStart && cachedWords[wi + 2]! & 2) spaces++
        for (let i = start; i < cachedWords[wi + 1]!; i++) {
          if (i > start && captured[i]!.gapBefore !== undefined) spaces++
          glyphs[i]!.originX += justify ? spaces * shift : shift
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
        penX = 0
        lineSequence = 0
        lineStart = wi
        lineSpaces = 0
      }
      const x = lineSequence > 0 ? penX + gapBefore : penX
      const baseline = firstBaseline - line * linePitch
      const baseOriginX = blockLeft + (rtl ? Math.max(0, available - x - ink) : x) - wordLeft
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
      penX = x + ink
    }
    const end = run.end
    const capturedLines = run.lines
    alignLine(wLen, lastAlign)

    const addedLines = line + 1 - capturedLines
    clip[1] = overflowClip
      ? overflowClip[1] - flowShift - addedLines * linePitch
      : firstBaseline - line * linePitch - linePitch

    flowShift += addedLines * linePitch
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
