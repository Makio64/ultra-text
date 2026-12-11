import type { WindfoilBoundingBox, WindfoilGlyphOutline } from '../types.js'

const EMPTY_BBOX: WindfoilBoundingBox = Object.freeze([0, 0, 0, 0])
const EMPTY_QUADRATICS = new Float32Array(0)
const MAX_SUBR_DEPTH = 10
/** Tolerance squared in font units for adaptive cubic-to-quadratic midpoint subdivision (<= 0.5). */
const CUBIC_TOL_SQ = 0.25
/** (12 * sqrt(3))^2 = 432: exact max error^2 of degree-reduced cubic-to-midpoint-quadratic is |D|^2 / 432. */
const CUBIC_ERROR_DENOM = 432
const MAX_CUBIC_DEPTH = 10

interface CffIndex {
  readonly count: number
  readonly offsets: Uint32Array
  readonly dataStart: number
  readonly end: number
}

const EMPTY_INDEX: CffIndex = {
  count: 0,
  offsets: new Uint32Array(0),
  dataStart: 0,
  end: 0,
}

type FontMatrix6 = readonly [number, number, number, number, number, number]

interface GlyphTransform {
  readonly subrs: CffIndex
  readonly bias: number
  readonly ma: number
  readonly mb: number
  readonly mc: number
  readonly md: number
  readonly mtx: number
  readonly mty: number
  readonly isIdentity: boolean
}

export const u16 = (b: Uint8Array, o: number): number => (b[o]! << 8) | b[o + 1]!
export const i16 = (b: Uint8Array, o: number): number => (((b[o]! << 8) | b[o + 1]!) << 16) >> 16
const i32 = (b: Uint8Array, o: number): number =>
  (b[o]! << 24) | (b[o + 1]! << 16) | (b[o + 2]! << 8) | b[o + 3]!
export const u32 = (b: Uint8Array, o: number): number => i32(b, o) >>> 0

const cffErr = (msg: string): Error => new Error(`CFF: ${msg}`)

function readUint(b: Uint8Array, at: number, size: number): number {
  let v = 0
  for (let k = 0; k < size; k++) v = v * 256 + b[at + k]!
  return v
}

function readIndex(b: Uint8Array, at: number, limit: number): CffIndex {
  if (at + 2 > limit) throw cffErr('INDEX')
  const count = u16(b, at)
  if (count === 0) return { count: 0, offsets: EMPTY_INDEX.offsets, dataStart: at + 2, end: at + 2 }
  if (at + 3 > limit) throw cffErr('INDEX header')
  const offSize = b[at + 2]!
  if (offSize < 1 || offSize > 4) throw cffErr('offSize')
  const offsetsStart = at + 3
  const dataStart = offsetsStart + (count + 1) * offSize
  if (dataStart > limit) throw cffErr('offsets')
  const offsets = new Uint32Array(count + 1)
  for (let i = 0; i <= count; i++) offsets[i] = readUint(b, offsetsStart + i * offSize, offSize)
  const end = dataStart + offsets[count]! - 1
  if (end > limit) throw cffErr('data')
  return { count, offsets, dataStart, end }
}

const subrBias = (count: number): number => (count < 1240 ? 107 : count < 33900 ? 1131 : 32768)

const REAL_NIB = '0123456789.E\0\0-'

function decodeDictReal(b: Uint8Array, cursor: number, end: number): [number, number] {
  let text = ''
  while (cursor < end) {
    const byte = b[cursor++]!
    for (let shift = 4; shift >= 0; shift -= 4) {
      const nib = (byte >>> shift) & 0x0f
      if (nib === 0x0f) return [Number.parseFloat(text || '0'), cursor]
      text += nib === 0x0c ? 'E-' : (REAL_NIB[nib] ?? '')
    }
  }
  return [Number.parseFloat(text || '0'), cursor]
}

const decodeSmallInt = (b0: number, b1: number): number =>
  b0 <= 246 ? b0 - 139 : b0 <= 250 ? ((b0 - 247) << 8) + b1 + 108 : -((b0 - 251) << 8) - b1 - 108

function parseDict(b: Uint8Array, start: number, end: number): Map<number, number[]> {
  const dict = new Map<number, number[]>()
  let operands: number[] = []
  let cursor = start
  while (cursor < end) {
    const b0 = b[cursor++]!
    if (b0 <= 21) {
      dict.set(b0 === 12 && cursor < end ? 0x0c00 | b[cursor++]! : b0, operands)
      operands = []
    } else if (b0 === 28) {
      operands.push(i16(b, cursor))
      cursor += 2
    } else if (b0 === 29) {
      operands.push(i32(b, cursor))
      cursor += 4
    } else if (b0 === 30) {
      const [val, next] = decodeDictReal(b, cursor, end)
      operands.push(val)
      cursor = next
    } else if (b0 >= 32 && b0 <= 254) {
      operands.push(decodeSmallInt(b0, b0 > 246 ? b[cursor++]! : 0))
    } else {
      throw cffErr('DICT')
    }
  }
  return dict
}

function parseFdSelect(
  b: Uint8Array,
  cffOffset: number,
  fdSelectOffset: number,
  glyphCount: number,
  limit: number,
): Uint16Array {
  let cursor = cffOffset + fdSelectOffset
  if (cursor >= limit) throw cffErr('FDSelect')
  const format = b[cursor++]!
  const fds = new Uint16Array(glyphCount)
  if (format === 0) {
    for (let gid = 0; gid < glyphCount && cursor < limit; gid++) fds[gid] = b[cursor++]!
  } else if (format === 3 || format === 4) {
    const is4 = format === 4
    const nRanges = is4 ? u32(b, cursor) : u16(b, cursor)
    cursor += is4 ? 4 : 2
    for (let r = 0; r < nRanges; r++) {
      const first = is4 ? u32(b, cursor) : u16(b, cursor)
      const fd = is4 ? u16(b, cursor + 4) : b[cursor + 2]!
      const next = is4 ? u32(b, cursor + 6) : u16(b, cursor + 3)
      cursor += is4 ? 6 : 3
      const end = Math.min(glyphCount, next)
      for (let gid = first; gid < end; gid++) fds[gid] = fd
    }
  } else {
    throw cffErr('FDSelect format')
  }
  return fds
}

const toFontMatrix = (v: number[] | undefined): FontMatrix6 | null =>
  v && v.length >= 6 ? [v[0]!, v[1]!, v[2]!, v[3]!, v[4]!, v[5]!] : null

const multiplyMatrices = (a: FontMatrix6, b: FontMatrix6): FontMatrix6 => [
  a[0] * b[0] + a[2] * b[1],
  a[1] * b[0] + a[3] * b[1],
  a[0] * b[2] + a[2] * b[3],
  a[1] * b[2] + a[3] * b[3],
  a[0] * b[4] + a[2] * b[5] + a[4],
  a[1] * b[4] + a[3] * b[5] + a[5],
]

function extendAxis(range: [number, number], p0: number, c: number, p1: number): void {
  let low = p0 < p1 ? p0 : p1
  let high = p0 < p1 ? p1 : p0
  if (c < low || c > high) {
    const d0 = p0 - c
    const denom = d0 + (p1 - c)
    if (denom !== 0) {
      const extreme = p0 - (d0 * d0) / denom
      if (extreme < low) low = extreme
      if (extreme > high) high = extreme
    }
  }
  if (low < range[0]) range[0] = low
  if (high > range[1]) range[1] = high
}

let cffQuads = new Float32Array(1024)

/**
 * Creates a per-glyph Type 2 CharString decoder for an OpenType `CFF ` table.
 */
export function createCffGlyphDecoder(
  b: Uint8Array,
  cffOffset: number,
  unitsPerEm: number,
  ascent: number,
  descent: number,
): (gid: number) => WindfoilGlyphOutline | null {
  const limit = b.byteLength
  if (cffOffset + 4 > limit) throw cffErr('header')
  if (b[cffOffset] !== 1) throw cffErr('version')
  const nameIndex = readIndex(b, cffOffset + b[cffOffset + 2]!, limit)
  const topDictIndex = readIndex(b, nameIndex.end, limit)
  if (topDictIndex.count < 1) throw cffErr('Top DICT')
  const topDict = parseDict(
    b,
    topDictIndex.dataStart + topDictIndex.offsets[0]! - 1,
    topDictIndex.dataStart + topDictIndex.offsets[1]! - 1,
  )
  const globalSubrs = readIndex(b, readIndex(b, topDictIndex.end, limit).end, limit)
  const globalBias = subrBias(globalSubrs.count)

  const charStringsOffset = topDict.get(17)?.[0]
  if (charStringsOffset === undefined) throw cffErr('CharStrings')
  const charStrings = readIndex(b, cffOffset + charStringsOffset, limit)
  const glyphCount = charStrings.count

  const charsetOffset = topDict.get(15)?.[0] ?? 0
  if (charsetOffset > 2 && glyphCount > 1 && cffOffset + charsetOffset >= limit) {
    throw cffErr('charset')
  }

  const readPrivate = (privOp: number[] | undefined): CffIndex => {
    if (!privOp || privOp.length < 2 || privOp[0]! <= 0) return EMPTY_INDEX
    const privStart = cffOffset + privOp[1]!
    const privEnd = privStart + privOp[0]!
    if (privEnd > limit) throw cffErr('Private DICT')
    const subrsOffset = parseDict(b, privStart, privEnd).get(19)?.[0]
    return subrsOffset === undefined ? EMPTY_INDEX : readIndex(b, privStart + subrsOffset, limit)
  }

  const topExplicitMatrix = toFontMatrix(topDict.get(0x0c07))
  const topMatrix: FontMatrix6 = topExplicitMatrix ?? [0.001, 0, 0, 0.001, 0, 0]
  const buildTransform = (subrs: CffIndex, fdMatrix: FontMatrix6 | null): GlyphTransform => {
    const raw = fdMatrix
      ? topExplicitMatrix
        ? multiplyMatrices(topExplicitMatrix, fdMatrix)
        : fdMatrix
      : topMatrix
    const ma = raw[0] * unitsPerEm
    const mb = raw[1] * unitsPerEm
    const mc = raw[2] * unitsPerEm
    const md = raw[3] * unitsPerEm
    const mtx = raw[4] * unitsPerEm
    const mty = raw[5] * unitsPerEm
    return {
      subrs,
      bias: subrBias(subrs.count),
      ma,
      mb,
      mc,
      md,
      mtx,
      mty,
      isIdentity:
        Math.max(
          Math.abs(ma - 1),
          Math.abs(mb),
          Math.abs(mc),
          Math.abs(md - 1),
          Math.abs(mtx),
          Math.abs(mty),
        ) < 1e-9,
    }
  }

  const fdArrayOffset = topDict.get(0x0c24)?.[0]
  const fdSelectOffset = topDict.get(0x0c25)?.[0]
  let fdEntries: GlyphTransform[] | null = null
  let fdSelect: Uint16Array | null = null
  let defaultTransform: GlyphTransform

  if (fdArrayOffset !== undefined && fdSelectOffset !== undefined) {
    const fdArray = readIndex(b, cffOffset + fdArrayOffset, limit)
    fdEntries = new Array<GlyphTransform>(fdArray.count)
    for (let i = 0; i < fdArray.count; i++) {
      const fdDict = parseDict(
        b,
        fdArray.dataStart + fdArray.offsets[i]! - 1,
        fdArray.dataStart + fdArray.offsets[i + 1]! - 1,
      )
      fdEntries[i] = buildTransform(readPrivate(fdDict.get(18)), toFontMatrix(fdDict.get(0x0c07)))
    }
    fdSelect = parseFdSelect(b, cffOffset, fdSelectOffset, glyphCount, limit)
    defaultTransform = buildTransform(EMPTY_INDEX, null)
  } else {
    defaultTransform = buildTransform(readPrivate(topDict.get(18)), null)
  }

  const stack: number[] = []
  const transient = new Float64Array(32)
  let hasTransient = false
  let localSubrs = defaultTransform.subrs
  let localBias = defaultTransform.bias
  let ma = defaultTransform.ma
  let mb = defaultTransform.mb
  let mc = defaultTransform.mc
  let md = defaultTransform.md
  let mtx = defaultTransform.mtx
  let mty = defaultTransform.mty
  let isIdentity = defaultTransform.isIdentity
  let quadLen = 0
  const xRange: [number, number] = [Infinity, -Infinity]
  const yRange: [number, number] = [Infinity, -Infinity]
  let haveWidth = false
  let stemCount = 0
  let done = false
  let curX = 0
  let curY = 0
  let startX = 0
  let startY = 0
  let contourOpen = false
  let contourHasSegs = false

  const tx = (x: number, y: number): number => (isIdentity ? x : ma * x + mc * y + mtx)
  const ty = (x: number, y: number): number => (isIdentity ? y : mb * x + md * y + mty)

  const pushQuad = (
    x0: number,
    y0: number,
    cx: number,
    cy: number,
    x1: number,
    y1: number,
  ): void => {
    if (quadLen + 6 > cffQuads.length) {
      let size = cffQuads.length
      while (size < quadLen + 6) size *= 2
      const next = new Float32Array(size)
      if (quadLen > 0) next.set(cffQuads.subarray(0, quadLen))
      cffQuads = next
    }
    cffQuads[quadLen++] = x0
    cffQuads[quadLen++] = y0
    cffQuads[quadLen++] = cx
    cffQuads[quadLen++] = cy
    cffQuads[quadLen++] = x1
    cffQuads[quadLen++] = y1
    extendAxis(xRange, x0, cx, x1)
    extendAxis(yRange, y0, cy, y1)
  }

  const emitLine = (x0: number, y0: number, x1: number, y1: number): void => {
    const px0 = tx(x0, y0)
    const py0 = ty(x0, y0)
    const px1 = tx(x1, y1)
    const py1 = ty(x1, y1)
    if (Math.abs(px1 - px0) < 1e-6 && Math.abs(py1 - py0) < 1e-6) return
    pushQuad(px0, py0, (px0 + px1) * 0.5, (py0 + py1) * 0.5, px1, py1)
  }

  const emitCubic = (
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    x3: number,
    y3: number,
    depth: number,
  ): void => {
    const dx = x3 - 3 * x2 + 3 * x1 - x0
    const dy = y3 - 3 * y2 + 3 * y1 - y0
    if ((dx * dx + dy * dy) / CUBIC_ERROR_DENOM <= CUBIC_TOL_SQ || depth >= MAX_CUBIC_DEPTH) {
      const cx = (3 * (x1 + x2) - (x0 + x3)) * 0.25
      const cy = (3 * (y1 + y2) - (y0 + y3)) * 0.25
      if (
        Math.max(Math.abs(x3 - x0), Math.abs(y3 - y0), Math.abs(cx - x0), Math.abs(cy - y0)) < 1e-6
      ) {
        return
      }
      pushQuad(x0, y0, cx, cy, x3, y3)
      return
    }
    const x01 = (x0 + x1) * 0.5
    const y01 = (y0 + y1) * 0.5
    const x12 = (x1 + x2) * 0.5
    const y12 = (y1 + y2) * 0.5
    const x23 = (x2 + x3) * 0.5
    const y23 = (y2 + y3) * 0.5
    const x012 = (x01 + x12) * 0.5
    const y012 = (y01 + y12) * 0.5
    const x123 = (x12 + x23) * 0.5
    const y123 = (y12 + y23) * 0.5
    const x0123 = (x012 + x123) * 0.5
    const y0123 = (y012 + y123) * 0.5
    emitCubic(x0, y0, x01, y01, x012, y012, x0123, y0123, depth + 1)
    emitCubic(x0123, y0123, x123, y123, x23, y23, x3, y3, depth + 1)
  }

  const closeContour = (): void => {
    if (contourOpen && contourHasSegs) {
      if (Math.abs(curX - startX) > 1e-6 || Math.abs(curY - startY) > 1e-6) {
        emitLine(curX, curY, startX, startY)
      }
    }
    contourOpen = contourHasSegs = false
  }

  const moveTo = (nx: number, ny: number): void => {
    closeContour()
    curX = startX = nx
    curY = startY = ny
    contourOpen = true
    contourHasSegs = false
  }

  const ensureOpen = (): void => {
    if (!contourOpen) {
      startX = curX
      startY = curY
      contourOpen = true
    }
  }

  const lineTo = (nx: number, ny: number): void => {
    ensureOpen()
    emitLine(curX, curY, nx, ny)
    curX = nx
    curY = ny
    contourHasSegs = true
  }

  const emitCurveTuple = (
    dx1: number,
    dy1: number,
    dx2: number,
    dy2: number,
    dx3: number,
    dy3: number,
  ): void => {
    ensureOpen()
    const cx1 = curX + dx1
    const cy1 = curY + dy1
    const cx2 = cx1 + dx2
    const cy2 = cy1 + dy2
    const nx = cx2 + dx3
    const ny = cy2 + dy3
    emitCubic(
      tx(curX, curY),
      ty(curX, curY),
      tx(cx1, cy1),
      ty(cx1, cy1),
      tx(cx2, cy2),
      ty(cx2, cy2),
      tx(nx, ny),
      ty(nx, ny),
      0,
    )
    curX = nx
    curY = ny
    contourHasSegs = true
  }

  const pop = (): number => stack.pop() ?? 0
  const popInt = (): number => Math.trunc(pop())
  const emitTupleAt = (i: number): void =>
    emitCurveTuple(
      stack[i]!,
      stack[i + 1]!,
      stack[i + 2]!,
      stack[i + 3]!,
      stack[i + 4]!,
      stack[i + 5]!,
    )

  const exec = (sliceStart: number, sliceEnd: number, depth: number): void => {
    if (depth > MAX_SUBR_DEPTH) throw cffErr('recursion')
    let cursor = sliceStart
    while (cursor < sliceEnd && !done) {
      const b0 = b[cursor++]!
      if (b0 >= 32) {
        if (b0 <= 254) {
          stack.push(decodeSmallInt(b0, b0 > 246 ? b[cursor++]! : 0))
        } else {
          stack.push(i32(b, cursor) / 65536)
          cursor += 4
        }
        continue
      }
      if (b0 === 28) {
        stack.push(i16(b, cursor))
        cursor += 2
        continue
      }

      const n = stack.length
      if (b0 === 10 || b0 === 29) {
        const subrs = b0 === 10 ? localSubrs : globalSubrs
        const idx = pop() + (b0 === 10 ? localBias : globalBias)
        if (idx >= 0 && idx < subrs.count) {
          exec(
            subrs.dataStart + subrs.offsets[idx]! - 1,
            subrs.dataStart + subrs.offsets[idx + 1]! - 1,
            depth + 1,
          )
        }
        continue
      }
      if (b0 === 11) return
      if (b0 === 12) {
        const op2 = b[cursor++]!
        if (op2 === 34) {
          if (n >= 7) {
            const dy2 = stack[2]!
            emitCurveTuple(stack[0]!, 0, stack[1]!, dy2, stack[3]!, 0)
            emitCurveTuple(stack[4]!, 0, stack[5]!, -dy2, stack[6]!, 0)
          }
          stack.length = 0
        } else if (op2 === 35) {
          if (n >= 12) {
            emitTupleAt(0)
            emitTupleAt(6)
          }
          stack.length = 0
        } else if (op2 === 36) {
          if (n >= 9) {
            const dy1 = stack[1]!,
              dy2 = stack[3]!,
              dy5 = stack[7]!
            emitCurveTuple(stack[0]!, dy1, stack[2]!, dy2, stack[4]!, 0)
            emitCurveTuple(stack[5]!, 0, stack[6]!, dy5, stack[8]!, -(dy1 + dy2 + dy5))
          }
          stack.length = 0
        } else if (op2 === 37) {
          if (n >= 11) {
            const dx = stack[0]! + stack[2]! + stack[4]! + stack[6]! + stack[8]!
            const dy = stack[1]! + stack[3]! + stack[5]! + stack[7]! + stack[9]!
            const d6 = stack[10]!
            const isH = Math.abs(dx) > Math.abs(dy)
            emitTupleAt(0)
            emitCurveTuple(
              stack[6]!,
              stack[7]!,
              stack[8]!,
              stack[9]!,
              isH ? d6 : -dx,
              isH ? -dy : d6,
            )
          }
          stack.length = 0
        } else if (op2 === 3 || op2 === 4) {
          const rhs = pop()
          const lhs = pop()
          stack.push((op2 === 3 ? lhs !== 0 && rhs !== 0 : lhs !== 0 || rhs !== 0) ? 1 : 0)
        } else if (op2 === 5) stack.push(pop() === 0 ? 1 : 0)
        else if (op2 === 9) stack.push(Math.abs(pop()))
        else if (op2 === 10) stack.push(pop() + pop())
        else if (op2 === 11) {
          const rhs = pop()
          stack.push(pop() - rhs)
        } else if (op2 === 12) {
          const rhs = pop()
          const lhs = pop()
          stack.push(rhs === 0 ? 0 : lhs / rhs)
        } else if (op2 === 14) stack.push(-pop())
        else if (op2 === 15) stack.push(pop() === pop() ? 1 : 0)
        else if (op2 === 18) stack.pop()
        else if (op2 === 20) {
          const idx = popInt()
          const val = pop()
          if (idx >= 0 && idx < 32) {
            transient[idx] = val
            hasTransient = true
          }
        } else if (op2 === 21) {
          const idx = popInt()
          stack.push(idx >= 0 && idx < 32 ? transient[idx]! : 0)
        } else if (op2 === 22) {
          const v2 = pop(),
            v1 = pop(),
            s2 = pop(),
            s1 = pop()
          stack.push(s1 <= s2 ? v1 : v2)
        } else if (op2 === 23) stack.push(0.5)
        else if (op2 === 24) stack.push(pop() * pop())
        else if (op2 === 26) {
          const a = pop()
          stack.push(a > 0 ? Math.sqrt(a) : 0)
        } else if (op2 === 27) stack.push(stack[n - 1] ?? 0)
        else if (op2 === 28) {
          const rhs = pop(),
            lhs = pop()
          stack.push(rhs, lhs)
        } else if (op2 === 29) {
          const atIdx = n - 2 - Math.max(0, popInt())
          stack.push(atIdx >= 0 ? stack[atIdx]! : (stack[0] ?? 0))
        } else if (op2 === 30) {
          const j = popInt(),
            cnt = popInt()
          if (cnt > 0 && cnt <= stack.length) {
            const start = stack.length - cnt
            const copy = stack.slice(start)
            const shift = ((j % cnt) + cnt) % cnt
            for (let k = 0; k < cnt; k++) stack[start + ((k + shift) % cnt)] = copy[k]!
          }
        } else stack.length = 0
        continue
      }

      switch (b0) {
        case 1:
        case 3:
        case 18:
        case 23:
        case 19:
        case 20:
          haveWidth = true
          stemCount += n >> 1
          if (b0 === 19 || b0 === 20) cursor += (stemCount + 7) >> 3
          break
        case 4:
        case 22: {
          let i = 0
          if (!haveWidth) {
            if ((n & 1) === 0) i = 1
            haveWidth = true
          }
          if (i < n) moveTo(b0 === 22 ? curX + stack[i]! : curX, b0 === 4 ? curY + stack[i]! : curY)
          break
        }
        case 21: {
          let i = 0
          if (!haveWidth) {
            if ((n & 1) === 1) i = 1
            haveWidth = true
          }
          if (i + 1 < n) moveTo(curX + stack[i]!, curY + stack[i + 1]!)
          break
        }
        case 5:
          for (let i = 0; i + 1 < n; i += 2) lineTo(curX + stack[i]!, curY + stack[i + 1]!)
          break
        case 6:
        case 7: {
          let h = b0 === 6
          for (const d of stack) {
            if (h) lineTo(curX + d, curY)
            else lineTo(curX, curY + d)
            h = !h
          }
          break
        }
        case 8:
          for (let i = 0; i + 5 < n; i += 6) emitTupleAt(i)
          break
        case 26:
        case 27: {
          const isH = b0 === 27
          let i = 0
          let d1 = n % 4 !== 0 ? stack[i++]! : 0
          while (i + 3 < n) {
            if (isH) emitCurveTuple(stack[i]!, d1, stack[i + 1]!, stack[i + 2]!, stack[i + 3]!, 0)
            else emitCurveTuple(d1, stack[i]!, stack[i + 1]!, stack[i + 2]!, 0, stack[i + 3]!)
            d1 = 0
            i += 4
          }
          break
        }
        case 30:
        case 31: {
          let h = b0 === 31
          for (let i = 0; i + 3 < n;) {
            const extra = i + 5 === n ? stack[i + 4]! : 0
            if (h) emitCurveTuple(stack[i]!, 0, stack[i + 1]!, stack[i + 2]!, extra, stack[i + 3]!)
            else emitCurveTuple(0, stack[i]!, stack[i + 1]!, stack[i + 2]!, stack[i + 3]!, extra)
            i += i + 5 === n ? 5 : 4
            h = !h
          }
          break
        }
        case 24: {
          let i = 0
          for (; i + 5 < n - 2; i += 6) emitTupleAt(i)
          if (i + 1 < n) lineTo(curX + stack[i]!, curY + stack[i + 1]!)
          break
        }
        case 25: {
          let i = 0
          for (; i + 1 < n - 6; i += 2) lineTo(curX + stack[i]!, curY + stack[i + 1]!)
          if (i + 5 < n) emitTupleAt(i)
          break
        }
        case 14:
          haveWidth = true
          closeContour()
          stack.length = 0
          done = true
          return
      }
      stack.length = 0
    }
  }

  return (gid: number): WindfoilGlyphOutline | null => {
    if (gid < 0 || gid >= glyphCount) return null
    const tr = (fdEntries && fdSelect ? fdEntries[fdSelect[gid]!] : undefined) ?? defaultTransform
    localSubrs = tr.subrs
    localBias = tr.bias
    ma = tr.ma
    mb = tr.mb
    mc = tr.mc
    md = tr.md
    mtx = tr.mtx
    mty = tr.mty
    isIdentity = tr.isIdentity

    quadLen = 0
    xRange[0] = yRange[0] = Infinity
    xRange[1] = yRange[1] = -Infinity
    stack.length = 0
    if (hasTransient) {
      transient.fill(0)
      hasTransient = false
    }
    haveWidth = done = contourOpen = contourHasSegs = false
    stemCount = curX = curY = startX = startY = 0

    exec(
      charStrings.dataStart + charStrings.offsets[gid]! - 1,
      charStrings.dataStart + charStrings.offsets[gid + 1]! - 1,
      0,
    )
    closeContour()

    const bbox: WindfoilBoundingBox =
      quadLen === 0 ? EMPTY_BBOX : Object.freeze([xRange[0], yRange[0], xRange[1], yRange[1]])
    return Object.freeze({
      unitsPerEm,
      ascent,
      descent,
      bbox,
      quadratics: quadLen === 0 ? EMPTY_QUADRATICS : cffQuads.slice(0, quadLen),
    })
  }
}
