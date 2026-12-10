import {
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_RUN_MOTION,
  SNAPSHOT_FLAG_UNCLIPPED,
  isUnclippedSnapshot,
  snapshotFlags,
} from '../dom/markup.js'
import type { DomLayoutSnapshot, GlyphLayout } from '../types.js'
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
 * This is a block-flow model, not a CSS engine. `text-indent`, mixed font sizes on a
 * line (each block keeps one line pitch), hyphenation, bidi reordering within a line
 * and floats are not reproduced, and captured background rectangles keep their
 * captured geometry — only text moves.
 */
const rawOriginX = (glyph: GlyphLayout, grid: DomLayoutSnapshot['snapGrid']): number =>
  grid && glyph.snap ? glyph.originX - glyph.snap[0] : glyph.originX
const rawLineBottom = (glyph: GlyphLayout, grid: DomLayoutSnapshot['snapGrid']): number =>
  grid && glyph.snap ? glyph.lineBottom - glyph.snap[1] : glyph.lineBottom

type PlacedGlyph = { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] } & {
  clip: [number, number, number, number]
}

export interface CachedRun {
  readonly end: number
  readonly lines: number
  readonly motion: boolean
  readonly overflowClip?: GlyphLayout['clip'] | undefined
  readonly words?: readonly number[] | undefined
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

function hydrateReflowState(snapshot: DomLayoutSnapshot, state: ReflowState): void {
  const captured = snapshot.glyphs
  const blocks = snapshot.blocks
  const hasGrid = snapshot.snapGrid !== undefined
  const n = captured.length
  const { glyphs, glyphClips, motionOrigins, snaps, blockClips } = state
  for (let b = blockClips.length; b < blocks.length; b++) blockClips.push([0, 0, 0, 0])
  glyphs.length = n
  glyphClips.length = n
  motionOrigins.length = n
  snaps.length = n
  for (let i = 0; i < n; i++) {
    const g = captured[i]!
    const block = blocks[g.block]
    glyphClips[i] =
      !block || block.linePitch <= 0 || g.shapeGroup !== undefined ? [...g.clip] : undefined
    motionOrigins[i] = g.motionOrigin ? [...g.motionOrigin] : undefined
    snaps[i] = hasGrid && g.snap ? [...g.snap] : undefined
    glyphs[i] = { ...g, clip: [0, 0, 0, 0] }
  }
}

function buildRuns(snapshot: DomLayoutSnapshot): CachedRun[] {
  const captured = snapshot.glyphs
  const totalGlyphs = captured.length
  const grid = snapshot.snapGrid
  const runs: CachedRun[] = []
  let cursor = 0
  while (cursor < totalGlyphs) {
    const blockIndex = captured[cursor]!.block
    const block = snapshot.blocks[blockIndex]
    if (!block || block.linePitch <= 0) {
      let end = cursor
      let motion = false
      while (end < totalGlyphs && captured[end]!.block === blockIndex) {
        const g = captured[end]!
        if (g.shapeGroup !== undefined || g.motionOrigin !== undefined) motion = true
        end++
      }
      runs.push({
        end,
        lines: block?.linePitch === 0 ? 0 : countCapturedLines(captured, cursor, end, grid),
        motion,
      })
      cursor = end
    } else {
      const wBuf: number[] = []
      const rtl = block.direction === 'rtl'
      let overflowClip: GlyphLayout['clip'] | undefined
      for (let i = cursor; i < totalGlyphs && captured[i]!.block === blockIndex; i++) {
        const g = captured[i]!
        if (g.shapeGroup !== undefined) continue
        const gc = g.clip
        const bc = block.clip
        if (gc[0] < bc[0] || gc[1] < bc[1] || gc[2] > bc[2] || gc[3] > bc[3]) overflowClip = gc
        break
      }
      let start = cursor
      let prevLeft = 0
      let prevBottom = NaN
      let prevRight = 0
      let motion = false
      while (start < totalGlyphs && captured[start]!.block === blockIndex) {
        const first = captured[start]!
        let wordEnd = start
        let wordWidth = 0
        let wordLeft = rawOriginX(first, grid)
        let wordRight = wordLeft
        let joined = 0
        let wordHasGap = false
        let wordHasShape = false
        let tail!: GlyphLayout
        let g = first
        for (;;) {
          tail = g
          wordWidth += g.advance
          if (g.shapeGroup !== undefined) {
            wordHasShape = true
            motion = true
          }
          if (g.motionOrigin !== undefined) motion = true
          if (g.gapBefore !== undefined && wordEnd > start) {
            wordHasGap = true
            joined += joinWidth(captured, wordEnd, rtl, grid)
          }
          if (rtl) {
            const gx = rawOriginX(g, grid)
            if (gx < wordLeft) wordLeft = gx
            const gr = gx + (g.decorationWidth ?? Math.abs(g.advance))
            if (gr > wordRight) wordRight = gr
          }
          if (++wordEnd >= totalGlyphs) break
          const next = captured[wordEnd]!
          if (next.block !== blockIndex || next.breakBefore !== 'none') break
          g = next
        }
        const tailDec = tail.decorationWidth ?? tail.advance
        const ink = (rtl ? wordRight - wordLeft : wordWidth - tail.advance + tailDec) + joined
        const tailBottom = rawLineBottom(tail, grid)
        const tailX = rawOriginX(tail, grid)
        const rawGap = first.gapBefore
        let gapBefore: number
        if (rawGap !== undefined) {
          gapBefore = rawGap
        } else {
          gapBefore = first.fontSize * 0.26
          if (start > cursor && prevBottom === rawLineBottom(first, grid)) {
            gapBefore = Math.max(0, rtl ? prevLeft - wordRight : wordLeft - prevRight)
          }
        }
        wBuf.push(
          start,
          wordEnd,
          (first.breakBefore === 'hard' ? 1 : 0) |
            (rawGap !== undefined ? 2 : 0) |
            (wordHasGap ? 4 : 0) |
            (wordHasShape ? 8 : 0),
          ink,
          gapBefore,
          wordLeft,
          joined,
        )
        prevLeft = wordLeft
        prevBottom = tailBottom
        prevRight = tailX + tailDec
        start = wordEnd
      }
      runs.push({
        end: start,
        lines: countCapturedLines(captured, cursor, start, grid),
        motion,
        overflowClip,
        words: wBuf,
      })
      cursor = start
    }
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
  return reflowCore(snapshot, width, undefined)
}

export function reflowSnapshotWithState(
  snapshot: DomLayoutSnapshot,
  width: number,
  state: ReflowState,
): DomLayoutSnapshot {
  return reflowCore(snapshot, width, state)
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

function alignLineGlyphs(
  captured: readonly GlyphLayout[],
  glyphs: PlacedGlyph[],
  lineStart: number,
  lineEnd: number,
  available: number,
  penX: number,
  lineSpaces: number,
  rtl: boolean,
  side: NonNullable<DomLayoutSnapshot['blocks'][number]['textAlign']> | undefined,
): void {
  const slack = side ? available - penX : 0
  if (slack <= 0) return
  const dir = rtl ? -slack : slack
  if (side === 'justify') {
    if (!lineSpaces) return
    const invSpaces = dir / lineSpaces
    for (let i = lineStart, spaces = 0; i < lineEnd; i++) {
      if (i > lineStart && captured[i]!.gapBefore !== undefined) spaces++
      glyphs[i]!.originX += spaces * invSpaces
    }
  } else {
    const shift = side === 'center' ? dir * 0.5 : (side === 'right') !== rtl ? dir : 0
    if (shift) for (let i = lineStart; i < lineEnd; i++) glyphs[i]!.originX += shift
  }
}

function reflowCore(
  snapshot: DomLayoutSnapshot,
  width: number,
  state: ReflowState | undefined,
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
  if (state && state.glyphs.length !== totalGlyphs) hydrateReflowState(snapshot, state)
  const runs = state ? ensureReflowRuns(snapshot, state) : buildRuns(snapshot)
  const glyphs = state ? state.glyphs : new Array<PlacedGlyph>(totalGlyphs)
  const clips = state ? ((state.clips.length = 0), state.clips) : []
  let flowShift = 0
  let cursor = 0
  let lineCount = 0
  let hasShapeOrMotion = false

  for (const run of runs) {
    const blockIndex = captured[cursor]!.block
    const block = snapshot.blocks[blockIndex]
    if (run.motion) hasShapeOrMotion = true
    if (!block || block.linePitch <= 0) {
      const end = run.end
      for (let index = cursor; index < end; index++) {
        const glyph = captured[index]!
        const origClip = glyph.clip
        let clip: [number, number, number, number]
        if (state) {
          clip = state.glyphClips[index]!
          clip[0] = origClip[0]
          clip[1] = origClip[1]
          clip[2] = origClip[2]
          clip[3] = origClip[3]
          const slot = glyphs[index]!
          slot.originX = rawOriginX(glyph, grid)
          slot.lineBottom = rawLineBottom(glyph, grid)
          slot.sequence = glyph.sequence
          slot.clip = clip
          if (hasGrid) {
            if (glyph.snap !== undefined) slot.snap = glyph.snap
            else if (slot.snap !== undefined) delete slot.snap
          }
        } else {
          clip = [origClip[0], origClip[1], origClip[2], origClip[3]]
          glyphs[index] = {
            ...glyph,
            originX: rawOriginX(glyph, grid),
            lineBottom: rawLineBottom(glyph, grid),
            clip,
          }
        }
        clips.push(clip)
      }
      lineCount += run.lines
      cursor = end
      continue
    }

    const available = Math.max(1, block.width + widthDelta)
    const bClip = block.clip
    const blockTop = bClip[3] - flowShift
    const clip: [number, number, number, number] = state
      ? state.blockClips[blockIndex]!
      : [0, 0, 0, 0]
    clip[0] = bClip[0]
    clip[1] = 0
    clip[2] = bClip[2] + available - block.width
    clip[3] = blockTop
    const overflowClip = run.overflowClip
    if (overflowClip) {
      clip[0] += overflowClip[0] - bClip[0]
      clip[2] += overflowClip[2] - bClip[2]
      clip[3] = overflowClip[3] - flowShift
    }
    clips.push(clip)
    let line = 0
    let penX = 0
    let lineSequence = 0
    let lineStart = cursor
    let lineSpaces = 0
    const rtl = block.direction === 'rtl'
    const align = block.textAlign
    const lastAlign = block.textAlignLast ?? (align === 'justify' ? undefined : align)
    const blockLeft = block.left
    const firstBaseline = block.firstBaseline - flowShift
    const linePitch = block.linePitch

    const cachedWords = run.words!
    const wLen = cachedWords.length
    for (let wi = 0; wi < wLen; wi += 7) {
      const start = cachedWords[wi]!
      const wordEnd = cachedWords[wi + 1]!
      const wFlags = cachedWords[wi + 2]!
      const ink = cachedWords[wi + 3]!
      const gapBefore = cachedWords[wi + 4]!
      const wordLeft = cachedWords[wi + 5]!
      const joined = cachedWords[wi + 6]!
      const isHard = (wFlags & 1) !== 0
      if (lineSequence > 0 && (isHard || penX + gapBefore + ink > available)) {
        if (align) {
          alignLineGlyphs(
            captured,
            glyphs,
            lineStart,
            start,
            available,
            penX,
            lineSpaces,
            rtl,
            isHard ? lastAlign : align,
          )
        }
        line++
        penX = 0
        lineSequence = 0
        lineStart = start
        lineSpaces = 0
      }
      const x = lineSequence > 0 ? penX + gapBefore : 0
      const baseline = firstBaseline - line * linePitch
      const baseOriginX = blockLeft + (rtl ? Math.max(0, available - x - ink) : x) - wordLeft
      if (start > lineStart && (wFlags & 2) !== 0) lineSpaces++
      const wordHasGap = (wFlags & 4) !== 0
      const wordHasShape = (wFlags & 8) !== 0
      if (!hasGrid && !rtl && !wordHasGap && !wordHasShape) {
        if (state) {
          for (let index = start; index < wordEnd; index++) {
            const glyph = captured[index]!
            const slot = glyphs[index]!
            slot.originX = baseOriginX + glyph.originX
            slot.lineBottom = baseline
            slot.sequence = lineSequence++
            slot.clip = clip
          }
        } else {
          for (let index = start; index < wordEnd; index++) {
            const glyph = captured[index]!
            glyphs[index] = {
              ...glyph,
              originX: baseOriginX + glyph.originX,
              lineBottom: baseline,
              sequence: lineSequence++,
              clip,
            }
          }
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
          const ox = baseOriginX + (hasGrid ? rawOriginX(glyph, grid) : glyph.originX) + shift
          if (state) {
            const slot = glyphs[index]!
            slot.originX = ox
            slot.lineBottom = baseline
            slot.sequence = nextSequence
            slot.clip = clip
            if (glyph.snap !== undefined) slot.snap = glyph.snap
            else if (slot.snap !== undefined) delete slot.snap
          } else {
            glyphs[index] = {
              ...glyph,
              originX: ox,
              lineBottom: baseline,
              sequence: nextSequence,
              clip,
            }
          }
        }
      }
      penX = x + ink
    }
    const end = run.end
    const capturedLines = run.lines
    if (lastAlign) {
      alignLineGlyphs(captured, glyphs, lineStart, end, available, penX, lineSpaces, rtl, lastAlign)
    }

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
        const sg: [number, number, number, number] = state ? state.glyphClips[index]! : [0, 0, 0, 0]
        sg[0] = Math.max(glyph.clip[0], original.clip[0] + dx)
        sg[1] = Math.max(glyph.clip[1], original.clip[1] + dy)
        sg[2] = Math.min(glyph.clip[2], original.clip[2] + dx)
        sg[3] = Math.min(glyph.clip[3], original.clip[3] + dy)
        glyph.clip = sg
      }
      if (original.motionOrigin) {
        const mo: [number, number, number] = state ? state.motionOrigins[index]! : [0, 0, 0]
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
            state?.snaps[index],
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

const scratchBaselines = new Set<number>()

function countCapturedLines(
  glyphs: readonly GlyphLayout[],
  from: number,
  to: number,
  grid: DomLayoutSnapshot['snapGrid'],
): number {
  if (to <= from) return 1
  let prev = NaN
  let prevRounded = NaN
  let count = 0
  for (let index = from; index < to; index++) {
    const g = glyphs[index]!
    const bottom = grid && g.snap ? g.lineBottom - g.snap[1] : g.lineBottom
    if (bottom !== prev) {
      prev = bottom
      const rounded = Math.round(bottom * 4)
      if (rounded !== prevRounded) {
        if (rounded > prevRounded) {
          scratchBaselines.clear()
          for (let i = from; i < to; i++) {
            const gi = glyphs[i]!
            const bi = grid && gi.snap ? gi.lineBottom - gi.snap[1] : gi.lineBottom
            scratchBaselines.add(Math.round(bi * 4))
          }
          return scratchBaselines.size
        }
        prevRounded = rounded
        count++
      }
    }
  }
  return count
}
