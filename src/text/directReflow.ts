import type { InstancedBufferGeometry } from 'three/webgpu'
import { hasDecorations, isDomSnapshot } from '../dom/markup.js'
import type { DomLayoutSnapshot, SdfAtlas } from '../types.js'
import type { GlyphTextMaterial } from './GlyphTextMaterial.js'
import { createGlyphGeometry } from './glyphGeometry.js'
import { finishDirectReflow, getDirectReflowTarget, updateGlyphGeometry } from './glyphUpdates.js'
import {
  type CachedRun,
  type ReflowState,
  alignedLeft,
  ensureReflowRuns,
  keptMove,
  lineLimit,
  reflowSnapshotWithState,
} from './reflow.js'

export * from './reflow.js'
export * as sdfUpdates from '../dom/updateSdfContent.js'

export interface LeftWrap {
  readonly minWidth: number
  readonly nextWidth: number
  readonly flowShift: number
  readonly lines: number
  readonly maxSequence: number
}

/** @internal */
export interface ReflowSize {
  readonly width: number
  readonly height: number
  readonly lines: number
}

/** @internal */
export interface DirectReflowResult extends ReflowSize {
  readonly maxSequence: number
}

/** @internal */
export interface ReflowContent {
  readonly m: GlyphTextMaterial
  readonly tg: InstancedBufferGeometry
  readonly a: boolean
  rg(geometry: InstancedBufferGeometry): void
}

/** @internal Apply an SDF reflow to the retained mesh, repacking only when needed. */
export function reflowSdfContent(
  content: ReflowContent,
  snapshot: DomLayoutSnapshot,
  width: number,
  atlas: SdfAtlas,
  strength: number,
  allowOmit: boolean,
  state: ReflowState,
): ReflowSize & { readonly snapshot?: DomLayoutSnapshot } {
  const runs = ensureReflowRuns(snapshot, state)
  const direct = reflowGlyphGeometryDirect(content.tg, snapshot, atlas, width, strength, runs)
  if (direct) {
    content.m.maxSequence.value = direct.maxSequence
    return direct
  }
  const reflowed = reflowSnapshotWithState(snapshot, width, state)
  let maxSequence = updateGlyphGeometry(content.tg, reflowed, atlas, strength)
  if (maxSequence === null) {
    const omit = !content.a && allowOmit
    const built = createGlyphGeometry(reflowed, atlas, strength, undefined, {
      omitUnclipped: omit,
      omitZeroMeta: omit,
    })
    content.rg(built.geometry)
    maxSequence = built.maxSequence
  }
  content.m.maxSequence.value = maxSequence
  return {
    width: reflowed.width,
    height: reflowed.height,
    lines: reflowed.lineCount,
    snapshot: reflowed,
  }
}

const alignCodeOf = (a: DomLayoutSnapshot['blocks'][number]['textAlign']): number =>
  a === 'center' ? 1 : a === 'right' ? 2 : a === 'justify' ? 3 : 0

let dirWordBaseX: Float64Array | undefined
let dirWordLine: Int32Array | undefined
let dirWordSpaces: Int32Array | undefined
let dirWordSeqStart: Int32Array | undefined
let dirLineBaseline: Float64Array | undefined
let dirLineShift: Float64Array | undefined
let dirLineJustify: Uint8Array | undefined

const UCLIP_MAX = Math.fround(1e9)
const UCLIP_MIN = -UCLIP_MAX

function finishDirectLineAlign(
  run: CachedRun,
  side: number,
  available: number,
  penX: number,
  lineSpaces: number,
  curLine: number,
  lineShift: Float64Array,
  lineJustify: Uint8Array,
  first: boolean,
  last: boolean,
): void {
  if (side === 0) return
  const slack = available - penX
  if (slack <= 0) return
  if (side === 3) {
    if (lineSpaces > 0) {
      lineJustify[curLine] = 1
      lineShift[curLine] = slack / lineSpaces
    }
  } else {
    lineShift[curLine] = alignedLeft(run, side / 2, slack, first, last)
  }
}

const dirDirty = new Int32Array(4)

function writeDirectWordSpan(
  rects: Float32Array,
  offsets: Float64Array,
  origX: Float64Array,
  ws: number,
  we: number,
  baseX: number,
  baseline: number,
  metadata: Float32Array | null,
  metaItemSize: number,
  seqStart: number,
  dirty: Int32Array,
): void {
  let rStart = dirty[0]!
  let rEnd = dirty[1]!
  let mStart = dirty[2]!
  let mEnd = dirty[3]!
  for (let i = ws; i < we; i++) {
    const off = i * 4
    const ox = baseX + origX[i]!
    const r0 = Math.fround(ox + offsets[off]!)
    const r1 = Math.fround(baseline + offsets[off + 1]!)
    const r2 = Math.fround(ox + offsets[off + 2]!)
    const r3 = Math.fround(baseline + offsets[off + 3]!)
    if (
      rects[off] !== r0 ||
      rects[off + 1] !== r1 ||
      rects[off + 2] !== r2 ||
      rects[off + 3] !== r3
    ) {
      rects[off] = r0
      rects[off + 1] = r1
      rects[off + 2] = r2
      rects[off + 3] = r3
      if (rEnd < 0) rStart = off
      rEnd = off + 4
    }
    if (metadata) {
      const mOff = i * metaItemSize
      const m0 = Math.fround(seqStart + (i - ws))
      if (metadata[mOff] !== m0) {
        metadata[mOff] = m0
        if (mEnd < 0) mStart = mOff
        mEnd = mOff + 1
      }
    }
  }
  dirty[0] = rStart
  dirty[1] = rEnd
  dirty[2] = mStart
  dirty[3] = mEnd
}

function reflowDirectLeftRun(
  rects: Float32Array,
  offsets: Float64Array,
  origX: Float64Array,
  words: readonly number[],
  origLines: number,
  blockLeft: number,
  firstBaseline: number,
  linePitch: number,
  limit: number,
  metadata: Float32Array | null,
  metaItemSize: number,
  indent: number,
): LeftWrap | null {
  // Left-aligned glyphs stay put across the limits that preserve every greedy break.
  let minWidth = 0
  let nextWidth = Infinity
  const wLen = words.length
  const total = origX.length
  let prevEnd = 0
  let line = 0
  let penX = indent
  let lineSequence = 0
  let maxSequence = 0
  for (let wi = 0; wi < wLen; wi += 7) {
    const start = words[wi]!
    const end = words[wi + 1]!
    const flags = words[wi + 2]!
    if (start !== prevEnd || end <= start || (flags & 108) !== 0) return null
    prevEnd = end
    const ink = words[wi + 3]!
    const gapBefore = words[wi + 4]!
    const joinedWidth = penX + gapBefore + ink
    if (lineSequence > 0 && joinedWidth > limit) {
      nextWidth = Math.min(nextWidth, joinedWidth)
      if (lineSequence - 1 > maxSequence) maxSequence = lineSequence - 1
      line++
      penX = 0
      lineSequence = 0
    } else if (lineSequence > 0) {
      minWidth = Math.max(minWidth, joinedWidth)
    }
    penX = (lineSequence > 0 ? penX + gapBefore : penX) + ink
    lineSequence += end - start
  }
  if (prevEnd !== total) return null
  if (lineSequence - 1 > maxSequence) maxSequence = lineSequence - 1
  const flowShift = (line + 1 - origLines) * linePitch
  const base0 = firstBaseline + flowShift
  let rStart = 0
  let rEnd = -1
  let mStart = 0
  let mEnd = -1
  if (total > 0) {
    let wi = 0
    let wEnd = words[1]!
    line = 0
    penX = indent + words[3]!
    lineSequence = wEnd
    let seq = 0
    let baseX = blockLeft + indent - words[5]!
    let baseline = base0
    for (let i = 0; i < total; i++) {
      if (i === wEnd) {
        wi += 7
        wEnd = words[wi + 1]!
        const ink = words[wi + 3]!
        const gapBefore = words[wi + 4]!
        if (penX + gapBefore + ink > limit) {
          line++
          penX = 0
          lineSequence = 0
          seq = 0
          baseline = firstBaseline - line * linePitch + flowShift
        }
        const x = lineSequence > 0 ? penX + gapBefore : 0
        baseX = blockLeft + x - words[wi + 5]!
        penX = x + ink
        lineSequence += wEnd - i
      }
      const off = i * 4
      const ox = baseX + origX[i]!
      const r0 = Math.fround(ox + offsets[off]!)
      const r1 = Math.fround(baseline + offsets[off + 1]!)
      const r2 = Math.fround(ox + offsets[off + 2]!)
      const r3 = Math.fround(baseline + offsets[off + 3]!)
      if (
        rects[off] !== r0 ||
        rects[off + 1] !== r1 ||
        rects[off + 2] !== r2 ||
        rects[off + 3] !== r3
      ) {
        rects[off] = r0
        rects[off + 1] = r1
        rects[off + 2] = r2
        rects[off + 3] = r3
        if (rEnd < 0) rStart = off
        rEnd = off + 4
      }
      if (metadata) {
        const mOff = i * metaItemSize
        const m0 = Math.fround(seq++)
        if (metadata[mOff] !== m0) {
          metadata[mOff] = m0
          if (mEnd < 0) mStart = mOff
          mEnd = mOff + 1
        }
      }
    }
  }
  dirDirty[0] = rStart
  dirDirty[1] = rEnd
  dirDirty[2] = mStart
  dirDirty[3] = mEnd
  return { minWidth, nextWidth, flowShift, lines: line + 1, maxSequence }
}

function reflowDirectGeneral(
  snapshot: DomLayoutSnapshot,
  runs: readonly CachedRun[],
  rects: Float32Array,
  offsets: Float64Array,
  origX: Float64Array,
  widthDelta: number,
  metadata: Float32Array | null,
  metaItemSize: number,
): { readonly flowShift: number; readonly lines: number; readonly maxSequence: number } | null {
  let wordCap = runs.length + 1
  for (const run of runs) {
    if (run.words) wordCap += (run.words.length / 7) | 0
  }
  if (!dirWordLine || dirWordLine.length < wordCap) {
    const cap = Math.max(256, wordCap * 2)
    dirWordBaseX = new Float64Array(cap)
    dirWordLine = new Int32Array(cap)
    dirWordSpaces = new Int32Array(cap)
    dirWordSeqStart = new Int32Array(cap)
    dirLineBaseline = new Float64Array(cap)
    dirLineShift = new Float64Array(cap)
    dirLineJustify = new Uint8Array(cap)
  }
  const wordBaseX = dirWordBaseX!
  const wordLine = dirWordLine
  const wordSpaces = dirWordSpaces!
  const wordSeqStart = dirWordSeqStart!
  const lineBaseline = dirLineBaseline!
  const lineShift = dirLineShift!
  const lineJustify = dirLineJustify!

  const captured = snapshot.glyphs
  let flowShift = 0
  let lineCount = 0
  let maxSequence = 0
  let globalLine = 0
  let outW = 0
  let cursor = 0

  for (const run of runs) {
    const block = snapshot.blocks[captured[cursor]!.block]
    if (!widthDelta || !run.words || !block || block.linePitch <= 0) {
      for (let i = cursor; i < run.end; i++) {
        const seq = captured[i]!.sequence
        if (seq > maxSequence) maxSequence = seq
      }
      lineCount += run.lines
      cursor = run.end
      continue
    }
    if (block.direction === 'rtl') return null
    const align = alignCodeOf(block.textAlign)
    const lastAlign = alignCodeOf(
      block.textAlignLast ?? (block.textAlign === 'justify' ? undefined : block.textAlign),
    )
    const available = Math.max(0, Math.max(0, block.width + widthDelta) - run.inset)
    const limit = lineLimit(snapshot, available)
    const blockLeft = block.left + run.inset
    const firstBaseline = run.first - flowShift
    const linePitch = run.pitch
    const words = run.words
    const wLen = words.length

    let line = 0
    let penX = run.indent
    let lineSequence = 0
    let lineStart = words[0]!
    let lineSpaces = 0
    let curLine = globalLine++
    let lineOut = outW
    // The line so far holds words of one captured line only, from its first on.
    let same = true
    let apart = false
    lineBaseline[curLine] = firstBaseline
    lineShift[curLine] = 0
    lineJustify[curLine] = 0
    const endLine = (wi: number, side: number): void => {
      if (side && same && (wi === wLen || words[wi + 2]! & 16) && !(side === 3 && widthDelta)) {
        const slack = available - penX
        const stood = apart ? NaN : -wordBaseX[lineOut]!
        lineShift[curLine] =
          side === 3 ? 0 : keptMove(run, side / 2, slack, slack - widthDelta, stood, false)
        wordBaseX.fill(0, lineOut, outW)
        return
      }
      finishDirectLineAlign(
        run,
        side,
        available,
        penX,
        lineSpaces,
        curLine,
        lineShift,
        lineJustify,
        line === 0,
        wi === wLen && (side !== 1 || lineStart !== words[wi - 7]),
      )
    }

    for (let wi = 0; wi < wLen; wi += 7) {
      const start = words[wi]!
      const end = words[wi + 1]!
      const flags = words[wi + 2]!
      if ((flags & 108) !== 0) return null
      const ink = words[wi + 3]!
      const gapBefore = words[wi + 4]!
      if (lineSequence > 0 && penX + gapBefore + ink > limit) {
        endLine(wi, align)
        if (lineSequence - 1 > maxSequence) maxSequence = lineSequence - 1
        line++
        penX = 0
        lineSequence = 0
        lineStart = start
        lineSpaces = 0
        curLine = globalLine++
        lineOut = outW
        same = true
        apart = false
        lineBaseline[curLine] = firstBaseline - line * linePitch
        lineShift[curLine] = 0
        lineJustify[curLine] = 0
      }
      if (!(flags & 16) === (start === lineStart)) same = false
      if (flags & 128) apart = true
      const x = lineSequence > 0 ? penX + gapBefore : penX
      if (start > lineStart && (flags & 2) !== 0) lineSpaces++
      wordLine[outW] = curLine
      wordBaseX[outW] = blockLeft + x - words[wi + 5]!
      wordSeqStart[outW] = lineSequence
      wordSpaces[outW++] = lineSpaces
      lineSequence += end - start
      penX = x + ink
    }
    if (lineSequence - 1 > maxSequence) maxSequence = lineSequence - 1
    endLine(wLen, lastAlign)
    flowShift += (line + 1 - run.lines) * linePitch
    lineCount += line + 1
    cursor = run.end
  }

  dirDirty[0] = 0
  dirDirty[1] = -1
  dirDirty[2] = 0
  dirDirty[3] = -1
  outW = 0
  cursor = 0
  for (const run of runs) {
    const block = snapshot.blocks[captured[cursor]!.block]
    if (!widthDelta || !run.words || !block || block.linePitch <= 0) {
      let rStart: number = dirDirty[0]
      let rEnd: number = dirDirty[1]
      let mStart: number = dirDirty[2]
      let mEnd: number = dirDirty[3]
      for (let i = cursor; i < run.end; i++) {
        const g = captured[i]!
        const off = i * 4
        const ox = g.originX
        const lb = g.lineBottom + flowShift
        const r0 = Math.fround(ox + offsets[off]!)
        const r1 = Math.fround(lb + offsets[off + 1]!)
        const r2 = Math.fround(ox + offsets[off + 2]!)
        const r3 = Math.fround(lb + offsets[off + 3]!)
        if (
          rects[off] !== r0 ||
          rects[off + 1] !== r1 ||
          rects[off + 2] !== r2 ||
          rects[off + 3] !== r3
        ) {
          rects[off] = r0
          rects[off + 1] = r1
          rects[off + 2] = r2
          rects[off + 3] = r3
          if (rEnd < 0) rStart = off
          rEnd = off + 4
        }
        if (metadata) {
          const mOff = i * metaItemSize
          const m0 = Math.fround(g.sequence)
          if (metadata[mOff] !== m0) {
            metadata[mOff] = m0
            if (mEnd < 0) mStart = mOff
            mEnd = mOff + 1
          }
        }
      }
      dirDirty[0] = rStart
      dirDirty[1] = rEnd
      dirDirty[2] = mStart
      dirDirty[3] = mEnd
      cursor = run.end
      continue
    }
    const words = run.words
    for (let wi = 0; wi < words.length; wi += 7, outW++) {
      const li = wordLine[outW]!
      const shiftVal = lineShift[li]!
      const adj = shiftVal === 0 ? 0 : lineJustify[li]! ? wordSpaces[outW]! * shiftVal : shiftVal
      writeDirectWordSpan(
        rects,
        offsets,
        origX,
        words[wi]!,
        words[wi + 1]!,
        wordBaseX[outW]! + adj,
        lineBaseline[li]! + flowShift,
        metadata,
        metaItemSize,
        wordSeqStart[outW]!,
        dirDirty,
      )
    }
    cursor = run.end
  }
  return { flowShift, lines: lineCount, maxSequence }
}

/**
 * @internal Fused word-wrap reflow directly from `ReflowState.runs[].words` into `sdfRect`,
 * updating bounds and dirty ranges without mutating `PlacedGlyph` objects.
 */
export function reflowGlyphGeometryDirect(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  width: number,
  motionPadding: number,
  runs: readonly CachedRun[],
): DirectReflowResult | null {
  if (!Number.isFinite(width) || width <= 0) {
    throw new RangeError('reflowSnapshot: width must be a positive finite number')
  }
  if (hasDecorations(snapshot)) return null
  for (const run of runs) {
    if (run.motion || run.rises) return null
  }
  const target = getDirectReflowTarget(geometry, snapshot, atlas)
  if (!target) return null
  const { rectAttribute, clipAttribute, metaAttribute, metaItemSize, cache } = target
  const { of: offsets, ox: origX, z0: minZ, z1: maxZ } = cache
  const constZ = cache.cz
  let newWrap: LeftWrap | null = null
  const rects = rectAttribute.array
  const metadata = metaAttribute ? metaAttribute.array : null
  const widthDelta = width - snapshot.width
  let res: {
    readonly flowShift: number
    readonly lines: number
    readonly maxSequence: number
  } | null = null
  if (runs.length === 1 && widthDelta) {
    const run = runs[0]!
    const block = snapshot.blocks[snapshot.glyphs[0]!.block]
    if (
      run.words &&
      block &&
      block.linePitch > 0 &&
      block.direction !== 'rtl' &&
      alignCodeOf(block.textAlign) === 0 &&
      alignCodeOf(block.textAlignLast) === 0
    ) {
      const limit = lineLimit(
        snapshot,
        Math.max(0, Math.max(0, block.width + widthDelta) - run.inset),
      )
      const last = cache.lw
      if (
        last?.snapshot === snapshot &&
        last.rect === rectAttribute &&
        last.array === rects &&
        last.version === rectAttribute.version &&
        last.metaVersion === (metaAttribute?.version ?? 0) &&
        last.clipVersion === (clipAttribute?.version ?? 0) &&
        limit >= last.result.minWidth &&
        limit < last.result.nextWidth
      ) {
        res = last.result
        dirDirty[0] = 0
        dirDirty[1] = -1
        dirDirty[2] = 0
        dirDirty[3] = -1
      } else {
        newWrap = reflowDirectLeftRun(
          rects,
          offsets,
          origX,
          run.words,
          run.lines,
          block.left + run.inset,
          run.first,
          run.pitch,
          limit,
          metadata,
          metaItemSize,
          run.indent,
        )
        res = newWrap
      }
    }
  }
  res ??= reflowDirectGeneral(
    snapshot,
    runs,
    rects,
    offsets,
    origX,
    widthDelta,
    metadata,
    metaItemSize,
  )
  if (!res) return null
  let cStart = 0
  let cEnd = -1
  if (clipAttribute) {
    const clips = clipAttribute.array
    const n4 = origX.length * 4
    for (let o = 0; o < n4; o += 4) {
      if (
        clips[o] !== UCLIP_MIN ||
        clips[o + 1] !== UCLIP_MIN ||
        clips[o + 2] !== UCLIP_MAX ||
        clips[o + 3] !== UCLIP_MAX
      ) {
        clips[o] = UCLIP_MIN
        clips[o + 1] = UCLIP_MIN
        clips[o + 2] = UCLIP_MAX
        clips[o + 3] = UCLIP_MAX
        if (cEnd < 0) cStart = o
        cEnd = o + 4
      }
    }
  }
  const height = snapshot.height + res.flowShift
  finishDirectReflow(
    geometry,
    rectAttribute,
    dirDirty[0]!,
    dirDirty[1]!,
    constZ,
    width,
    height,
    motionPadding,
    minZ,
    maxZ,
    clipAttribute,
    cStart,
    cEnd,
    metaAttribute,
    dirDirty[2],
    dirDirty[3],
  )
  if (newWrap && isDomSnapshot(snapshot)) {
    cache.lw = {
      snapshot,
      rect: rectAttribute,
      array: rects,
      version: rectAttribute.version,
      metaVersion: metaAttribute?.version ?? 0,
      clipVersion: clipAttribute?.version ?? 0,
      result: newWrap,
    }
  }
  return { width, height, lines: res.lines, maxSequence: res.maxSequence }
}
