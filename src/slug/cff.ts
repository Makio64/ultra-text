import type { WindfoilBoundingBox, WindfoilGlyphOutline } from '../types.js'

const EMPTY_BBOX: WindfoilBoundingBox = Object.freeze([0, 0, 0, 0])
const EMPTY_QUADRATICS = new Float32Array(0)
const MAX_SUBR_DEPTH = 10
/** Tolerance squared in font units for adaptive cubic-to-quadratic midpoint subdivision (<= 0.5). */
const CUBIC_TOL_SQ = 0.25
/** (12 * sqrt(3))^2 = 432: exact max error^2 of degree-reduced cubic-to-midpoint-quadratic is |D|^2 / 432. */
const CUBIC_ERROR_DENOM = 432
const MAX_CUBIC_DEPTH = 10

interface CffSlice {
  readonly start: number
  readonly end: number
}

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

interface PrivateSubrs {
  readonly localSubrs: CffIndex
  readonly localBias: number
}

interface GlyphTransform {
  readonly subrs: PrivateSubrs
  readonly ma: number
  readonly mb: number
  readonly mc: number
  readonly md: number
  readonly mtx: number
  readonly mty: number
  readonly isIdentity: boolean
}

function readUint(view: DataView, at: number, size: number): number {
  if (size === 1) return view.getUint8(at)
  if (size === 2) return view.getUint16(at)
  if (size === 3) return (view.getUint8(at) << 16) | view.getUint16(at + 1)
  return view.getUint32(at)
}

function readIndex(view: DataView, at: number, limit: number): CffIndex {
  if (at + 2 > limit) throw new Error('parseTrueTypeFont: truncated CFF INDEX')
  const count = view.getUint16(at)
  if (count === 0) {
    return { count: 0, offsets: new Uint32Array(0), dataStart: at + 2, end: at + 2 }
  }
  if (at + 3 > limit) throw new Error('parseTrueTypeFont: truncated CFF INDEX header')
  const offSize = view.getUint8(at + 2)
  if (offSize < 1 || offSize > 4) {
    throw new Error(`parseTrueTypeFont: invalid CFF INDEX offSize ${offSize}`)
  }
  const offsetsStart = at + 3
  const dataStart = offsetsStart + (count + 1) * offSize
  if (dataStart > limit) throw new Error('parseTrueTypeFont: truncated CFF INDEX offsets')
  const offsets = new Uint32Array(count + 1)
  for (let i = 0; i <= count; i++) {
    offsets[i] = readUint(view, offsetsStart + i * offSize, offSize)
  }
  const end = dataStart + offsets[count]! - 1
  if (end > limit) throw new Error('parseTrueTypeFont: truncated CFF INDEX data')
  return { count, offsets, dataStart, end }
}

function indexSlice(index: CffIndex, i: number): CffSlice {
  const start = index.dataStart + index.offsets[i]! - 1
  const end = index.dataStart + index.offsets[i + 1]! - 1
  return { start, end }
}

function subrBias(count: number): number {
  if (count < 1240) return 107
  if (count < 33900) return 1131
  return 32768
}

function decodeDictReal(view: DataView, cursor: number, end: number): [number, number] {
  let text = ''
  while (cursor < end) {
    const byte = view.getUint8(cursor++)
    for (let shift = 4; shift >= 0; shift -= 4) {
      const nib = (byte >>> shift) & 0x0f
      if (nib <= 9) text += String(nib)
      else if (nib === 0x0a) text += '.'
      else if (nib === 0x0b) text += 'E'
      else if (nib === 0x0c) text += 'E-'
      else if (nib === 0x0e) text += '-'
      else if (nib === 0x0f) return [Number.parseFloat(text || '0'), cursor]
    }
  }
  return [Number.parseFloat(text || '0'), cursor]
}

function parseDict(view: DataView, start: number, end: number): Map<number, number[]> {
  const dict = new Map<number, number[]>()
  let operands: number[] = []
  let cursor = start
  while (cursor < end) {
    const b0 = view.getUint8(cursor++)
    if (b0 <= 21) {
      const op = b0 === 12 && cursor < end ? 0x0c00 | view.getUint8(cursor++) : b0
      dict.set(op, operands)
      operands = []
    } else if (b0 === 28) {
      operands.push(view.getInt16(cursor))
      cursor += 2
    } else if (b0 === 29) {
      operands.push(view.getInt32(cursor))
      cursor += 4
    } else if (b0 === 30) {
      const [val, next] = decodeDictReal(view, cursor, end)
      operands.push(val)
      cursor = next
    } else if (b0 >= 32 && b0 <= 246) {
      operands.push(b0 - 139)
    } else if (b0 >= 247 && b0 <= 250) {
      operands.push((b0 - 247) * 256 + view.getUint8(cursor++) + 108)
    } else if (b0 >= 251 && b0 <= 254) {
      operands.push(-(b0 - 251) * 256 - view.getUint8(cursor++) - 108)
    } else {
      throw new Error(`parseTrueTypeFont: invalid CFF DICT byte ${b0}`)
    }
  }
  return dict
}

function validateCharsetOffset(
  cffOffset: number,
  charsetOffset: number,
  glyphCount: number,
  limit: number,
): void {
  if (charsetOffset > 2 && glyphCount > 1 && cffOffset + charsetOffset >= limit) {
    throw new Error('parseTrueTypeFont: invalid CFF charset offset')
  }
}

function parseFdSelect(
  view: DataView,
  cffOffset: number,
  fdSelectOffset: number,
  glyphCount: number,
  limit: number,
): Uint16Array {
  let cursor = cffOffset + fdSelectOffset
  if (cursor >= limit) throw new Error('parseTrueTypeFont: invalid CFF FDSelect offset')
  const format = view.getUint8(cursor++)
  const fds = new Uint16Array(glyphCount)
  if (format === 0) {
    for (let gid = 0; gid < glyphCount && cursor < limit; gid++) {
      fds[gid] = view.getUint8(cursor++)
    }
  } else if (format === 3) {
    const nRanges = view.getUint16(cursor)
    cursor += 2
    for (let r = 0; r < nRanges; r++) {
      const first = view.getUint16(cursor)
      const fd = view.getUint8(cursor + 2)
      const next = view.getUint16(cursor + 3)
      cursor += 3
      const end = Math.min(glyphCount, next)
      for (let gid = first; gid < end; gid++) fds[gid] = fd
    }
  } else if (format === 4) {
    const nRanges = view.getUint32(cursor)
    cursor += 4
    for (let r = 0; r < nRanges; r++) {
      const first = view.getUint32(cursor)
      const fd = view.getUint16(cursor + 4)
      const next = view.getUint32(cursor + 6)
      cursor += 6
      const end = Math.min(glyphCount, next)
      for (let gid = first; gid < end; gid++) fds[gid] = fd
    }
  } else {
    throw new Error(`parseTrueTypeFont: unsupported CFF FDSelect format ${format}`)
  }
  return fds
}

function toFontMatrix(values: number[] | undefined): FontMatrix6 | null {
  if (!values || values.length < 6) return null
  return [values[0]!, values[1]!, values[2]!, values[3]!, values[4]!, values[5]!]
}

function multiplyMatrices(a: FontMatrix6, b: FontMatrix6): FontMatrix6 {
  return [
    a[0] * b[0] + a[2] * b[1],
    a[1] * b[0] + a[3] * b[1],
    a[0] * b[2] + a[2] * b[3],
    a[1] * b[2] + a[3] * b[3],
    a[0] * b[4] + a[2] * b[5] + a[4],
    a[1] * b[4] + a[3] * b[5] + a[5],
  ]
}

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

function ensureQuadCapacity(required: number, currentLen: number): void {
  if (required <= cffQuads.length) return
  let size = cffQuads.length
  while (size < required) size *= 2
  const next = new Float32Array(size)
  if (currentLen > 0) next.set(cffQuads.subarray(0, currentLen))
  cffQuads = next
}

/**
 * Creates a per-glyph Type 2 CharString decoder for an OpenType `CFF ` table.
 */
export function createCffGlyphDecoder(
  view: DataView,
  cffOffset: number,
  unitsPerEm: number,
  ascent: number,
  descent: number,
): (gid: number) => WindfoilGlyphOutline | null {
  const limit = view.byteLength
  if (cffOffset + 4 > limit) {
    throw new Error('parseTrueTypeFont: truncated CFF header')
  }
  const major = view.getUint8(cffOffset)
  if (major !== 1) {
    throw new Error(`parseTrueTypeFont: unsupported CFF version ${major}`)
  }
  const hdrSize = view.getUint8(cffOffset + 2)
  const nameIndex = readIndex(view, cffOffset + hdrSize, limit)
  const topDictIndex = readIndex(view, nameIndex.end, limit)
  if (topDictIndex.count < 1) {
    throw new Error('parseTrueTypeFont: CFF Top DICT INDEX is empty')
  }
  const topSlice = indexSlice(topDictIndex, 0)
  const topDict = parseDict(view, topSlice.start, topSlice.end)
  const stringIndex = readIndex(view, topDictIndex.end, limit)
  const globalSubrs = readIndex(view, stringIndex.end, limit)
  const globalBias = subrBias(globalSubrs.count)

  const charStringsOffset = topDict.get(17)?.[0]
  if (charStringsOffset === undefined) {
    throw new Error('parseTrueTypeFont: CFF Top DICT missing CharStrings')
  }
  const charStrings = readIndex(view, cffOffset + charStringsOffset, limit)
  const glyphCount = charStrings.count

  const charsetOffset = topDict.get(15)?.[0] ?? 0
  validateCharsetOffset(cffOffset, charsetOffset, glyphCount, limit)

  const readPrivate = (privOperand: number[] | undefined): PrivateSubrs => {
    if (!privOperand || privOperand.length < 2 || privOperand[0]! <= 0) {
      return { localSubrs: EMPTY_INDEX, localBias: 107 }
    }
    const privStart = cffOffset + privOperand[1]!
    const privEnd = privStart + privOperand[0]!
    if (privEnd > limit) throw new Error('parseTrueTypeFont: truncated CFF Private DICT')
    const privDict = parseDict(view, privStart, privEnd)
    const subrsOffset = privDict.get(19)?.[0]
    if (subrsOffset === undefined) {
      return { localSubrs: EMPTY_INDEX, localBias: 107 }
    }
    const localSubrs = readIndex(view, privStart + subrsOffset, limit)
    return { localSubrs, localBias: subrBias(localSubrs.count) }
  }

  const defaultFontMatrix: FontMatrix6 = [0.001, 0, 0, 0.001, 0, 0]
  const topExplicitMatrix = toFontMatrix(topDict.get(0x0c07))
  const topMatrix = topExplicitMatrix ?? defaultFontMatrix
  const buildTransform = (subrs: PrivateSubrs, fdMatrix: FontMatrix6 | null): GlyphTransform => {
    const rawMatrix = fdMatrix
      ? topExplicitMatrix
        ? multiplyMatrices(topExplicitMatrix, fdMatrix)
        : fdMatrix
      : topMatrix
    const ma = rawMatrix[0] * unitsPerEm
    const mb = rawMatrix[1] * unitsPerEm
    const mc = rawMatrix[2] * unitsPerEm
    const md = rawMatrix[3] * unitsPerEm
    const mtx = rawMatrix[4] * unitsPerEm
    const mty = rawMatrix[5] * unitsPerEm
    return {
      subrs,
      ma,
      mb,
      mc,
      md,
      mtx,
      mty,
      isIdentity:
        Math.abs(ma - 1) < 1e-9 &&
        Math.abs(mb) < 1e-9 &&
        Math.abs(mc) < 1e-9 &&
        Math.abs(md - 1) < 1e-9 &&
        Math.abs(mtx) < 1e-9 &&
        Math.abs(mty) < 1e-9,
    }
  }

  const fdArrayOffset = topDict.get(0x0c24)?.[0]
  const fdSelectOffset = topDict.get(0x0c25)?.[0]
  let fdEntries: GlyphTransform[] | null = null
  let fdSelect: Uint16Array | null = null
  let defaultTransform: GlyphTransform

  if (fdArrayOffset !== undefined && fdSelectOffset !== undefined) {
    const fdArray = readIndex(view, cffOffset + fdArrayOffset, limit)
    fdEntries = new Array<GlyphTransform>(fdArray.count)
    for (let i = 0; i < fdArray.count; i++) {
      const slice = indexSlice(fdArray, i)
      const fdDict = parseDict(view, slice.start, slice.end)
      fdEntries[i] = buildTransform(readPrivate(fdDict.get(18)), toFontMatrix(fdDict.get(0x0c07)))
    }
    fdSelect = parseFdSelect(view, cffOffset, fdSelectOffset, glyphCount, limit)
    defaultTransform = buildTransform({ localSubrs: EMPTY_INDEX, localBias: 107 }, null)
  } else {
    defaultTransform = buildTransform(readPrivate(topDict.get(18)), null)
  }

  // Hoist scratch state and interpreter closures once per font so decoding each glyph allocates nothing extra.
  const stack: number[] = []
  const transient = new Float64Array(32)
  let hasTransient = false
  let localSubrs = defaultTransform.subrs.localSubrs
  let localBias = defaultTransform.subrs.localBias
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
    ensureQuadCapacity(quadLen + 6, quadLen)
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
    const errSq = (dx * dx + dy * dy) / CUBIC_ERROR_DENOM
    if (errSq <= CUBIC_TOL_SQ || depth >= MAX_CUBIC_DEPTH) {
      const cx = (3 * (x1 + x2) - (x0 + x3)) * 0.25
      const cy = (3 * (y1 + y2) - (y0 + y3)) * 0.25
      if (
        Math.abs(x3 - x0) < 1e-6 &&
        Math.abs(y3 - y0) < 1e-6 &&
        Math.abs(cx - x0) < 1e-6 &&
        Math.abs(cy - y0) < 1e-6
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
    contourOpen = false
    contourHasSegs = false
  }

  const moveTo = (nx: number, ny: number): void => {
    closeContour()
    curX = startX = nx
    curY = startY = ny
    contourOpen = true
    contourHasSegs = false
  }

  const lineTo = (nx: number, ny: number): void => {
    if (!contourOpen) {
      startX = curX
      startY = curY
      contourOpen = true
    }
    emitLine(curX, curY, nx, ny)
    curX = nx
    curY = ny
    contourHasSegs = true
  }

  const cubicTo = (
    cx1: number,
    cy1: number,
    cx2: number,
    cy2: number,
    nx: number,
    ny: number,
  ): void => {
    if (!contourOpen) {
      startX = curX
      startY = curY
      contourOpen = true
    }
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

  const emitCurveTuple = (
    dx1: number,
    dy1: number,
    dx2: number,
    dy2: number,
    dx3: number,
    dy3: number,
  ): void => {
    const cx1 = curX + dx1
    const cy1 = curY + dy1
    const cx2 = cx1 + dx2
    const cy2 = cy1 + dy2
    cubicTo(cx1, cy1, cx2, cy2, cx2 + dx3, cy2 + dy3)
  }

  const exec = (sliceStart: number, sliceEnd: number, depth: number): void => {
    if (depth > MAX_SUBR_DEPTH) {
      throw new Error('parseTrueTypeFont: CFF subroutine recursion limit exceeded')
    }
    let cursor = sliceStart
    while (cursor < sliceEnd && !done) {
      const b0 = view.getUint8(cursor++)
      if (b0 >= 32) {
        if (b0 <= 246) {
          stack.push(b0 - 139)
        } else if (b0 <= 250) {
          stack.push((b0 - 247) * 256 + view.getUint8(cursor++) + 108)
        } else if (b0 <= 254) {
          stack.push(-(b0 - 251) * 256 - view.getUint8(cursor++) - 108)
        } else {
          stack.push(view.getInt32(cursor) / 65536)
          cursor += 4
        }
        continue
      }
      if (b0 === 28) {
        stack.push(view.getInt16(cursor))
        cursor += 2
        continue
      }

      switch (b0) {
        case 1:
        case 3:
        case 18:
        case 23: {
          haveWidth = true
          stemCount += stack.length >> 1
          stack.length = 0
          break
        }
        case 19:
        case 20: {
          haveWidth = true
          stemCount += stack.length >> 1
          stack.length = 0
          cursor += (stemCount + 7) >> 3
          break
        }
        case 4: {
          let i = 0
          if (!haveWidth) {
            if (stack.length % 2 === 0) i = 1
            haveWidth = true
          }
          if (i < stack.length) moveTo(curX, curY + stack[i]!)
          stack.length = 0
          break
        }
        case 22: {
          let i = 0
          if (!haveWidth) {
            if (stack.length % 2 === 0) i = 1
            haveWidth = true
          }
          if (i < stack.length) moveTo(curX + stack[i]!, curY)
          stack.length = 0
          break
        }
        case 21: {
          let i = 0
          if (!haveWidth) {
            if (stack.length % 2 === 1) i = 1
            haveWidth = true
          }
          if (i + 1 < stack.length) moveTo(curX + stack[i]!, curY + stack[i + 1]!)
          stack.length = 0
          break
        }
        case 5: {
          for (let i = 0; i + 1 < stack.length; i += 2) {
            lineTo(curX + stack[i]!, curY + stack[i + 1]!)
          }
          stack.length = 0
          break
        }
        case 6:
        case 7: {
          let horizontal = b0 === 6
          for (const delta of stack) {
            if (horizontal) lineTo(curX + delta, curY)
            else lineTo(curX, curY + delta)
            horizontal = !horizontal
          }
          stack.length = 0
          break
        }
        case 8: {
          for (let i = 0; i + 5 < stack.length; i += 6) {
            emitCurveTuple(
              stack[i]!,
              stack[i + 1]!,
              stack[i + 2]!,
              stack[i + 3]!,
              stack[i + 4]!,
              stack[i + 5]!,
            )
          }
          stack.length = 0
          break
        }
        case 27: {
          const n = stack.length
          let i = 0
          let dy1 = n % 4 !== 0 ? stack[i++]! : 0
          while (i + 3 < n) {
            emitCurveTuple(stack[i]!, dy1, stack[i + 1]!, stack[i + 2]!, stack[i + 3]!, 0)
            dy1 = 0
            i += 4
          }
          stack.length = 0
          break
        }
        case 26: {
          const n = stack.length
          let i = 0
          let dx1 = n % 4 !== 0 ? stack[i++]! : 0
          while (i + 3 < n) {
            emitCurveTuple(dx1, stack[i]!, stack[i + 1]!, stack[i + 2]!, 0, stack[i + 3]!)
            dx1 = 0
            i += 4
          }
          stack.length = 0
          break
        }
        case 30:
        case 31: {
          const n = stack.length
          let horizontal = b0 === 31
          let i = 0
          while (i + 3 < n) {
            const extra = i + 5 === n ? stack[i + 4]! : 0
            if (horizontal) {
              emitCurveTuple(stack[i]!, 0, stack[i + 1]!, stack[i + 2]!, extra, stack[i + 3]!)
            } else {
              emitCurveTuple(0, stack[i]!, stack[i + 1]!, stack[i + 2]!, stack[i + 3]!, extra)
            }
            i += i + 5 === n ? 5 : 4
            horizontal = !horizontal
          }
          stack.length = 0
          break
        }
        case 24: {
          const curveEnd = stack.length - 2
          let i = 0
          for (; i + 5 < curveEnd; i += 6) {
            emitCurveTuple(
              stack[i]!,
              stack[i + 1]!,
              stack[i + 2]!,
              stack[i + 3]!,
              stack[i + 4]!,
              stack[i + 5]!,
            )
          }
          if (i + 1 < stack.length) {
            lineTo(curX + stack[i]!, curY + stack[i + 1]!)
          }
          stack.length = 0
          break
        }
        case 25: {
          const lineEnd = stack.length - 6
          let i = 0
          for (; i + 1 < lineEnd; i += 2) {
            lineTo(curX + stack[i]!, curY + stack[i + 1]!)
          }
          if (i + 5 < stack.length) {
            emitCurveTuple(
              stack[i]!,
              stack[i + 1]!,
              stack[i + 2]!,
              stack[i + 3]!,
              stack[i + 4]!,
              stack[i + 5]!,
            )
          }
          stack.length = 0
          break
        }
        case 10: {
          const idx = (stack.pop() ?? 0) + localBias
          if (idx >= 0 && idx < localSubrs.count) {
            const start = localSubrs.dataStart + localSubrs.offsets[idx]! - 1
            const end = localSubrs.dataStart + localSubrs.offsets[idx + 1]! - 1
            exec(start, end, depth + 1)
          }
          break
        }
        case 29: {
          const idx = (stack.pop() ?? 0) + globalBias
          if (idx >= 0 && idx < globalSubrs.count) {
            const start = globalSubrs.dataStart + globalSubrs.offsets[idx]! - 1
            const end = globalSubrs.dataStart + globalSubrs.offsets[idx + 1]! - 1
            exec(start, end, depth + 1)
          }
          break
        }
        case 11:
          return
        case 14:
          haveWidth = true
          closeContour()
          stack.length = 0
          done = true
          return
        case 12: {
          const op2 = view.getUint8(cursor++)
          switch (op2) {
            case 34: {
              if (stack.length >= 7) {
                const dy2 = stack[2]!
                emitCurveTuple(stack[0]!, 0, stack[1]!, dy2, stack[3]!, 0)
                emitCurveTuple(stack[4]!, 0, stack[5]!, -dy2, stack[6]!, 0)
              }
              stack.length = 0
              break
            }
            case 35: {
              if (stack.length >= 12) {
                emitCurveTuple(stack[0]!, stack[1]!, stack[2]!, stack[3]!, stack[4]!, stack[5]!)
                emitCurveTuple(stack[6]!, stack[7]!, stack[8]!, stack[9]!, stack[10]!, stack[11]!)
              }
              stack.length = 0
              break
            }
            case 36: {
              if (stack.length >= 9) {
                const dy1 = stack[1]!
                const dy2 = stack[3]!
                const dy5 = stack[7]!
                emitCurveTuple(stack[0]!, dy1, stack[2]!, dy2, stack[4]!, 0)
                emitCurveTuple(stack[5]!, 0, stack[6]!, dy5, stack[8]!, -(dy1 + dy2 + dy5))
              }
              stack.length = 0
              break
            }
            case 37: {
              if (stack.length >= 11) {
                const dx1 = stack[0]!
                const dy1 = stack[1]!
                const dx2 = stack[2]!
                const dy2 = stack[3]!
                const dx3 = stack[4]!
                const dy3 = stack[5]!
                const dx4 = stack[6]!
                const dy4 = stack[7]!
                const dx5 = stack[8]!
                const dy5 = stack[9]!
                const d6 = stack[10]!
                const dx = dx1 + dx2 + dx3 + dx4 + dx5
                const dy = dy1 + dy2 + dy3 + dy4 + dy5
                const isHoriz = Math.abs(dx) > Math.abs(dy)
                emitCurveTuple(dx1, dy1, dx2, dy2, dx3, dy3)
                emitCurveTuple(dx4, dy4, dx5, dy5, isHoriz ? d6 : -dx, isHoriz ? -dy : d6)
              }
              stack.length = 0
              break
            }
            case 3: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(a !== 0 && b !== 0 ? 1 : 0)
              break
            }
            case 4: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(a !== 0 || b !== 0 ? 1 : 0)
              break
            }
            case 5: {
              const a = stack.pop() ?? 0
              stack.push(a === 0 ? 1 : 0)
              break
            }
            case 9: {
              const a = stack.pop() ?? 0
              stack.push(Math.abs(a))
              break
            }
            case 10: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(a + b)
              break
            }
            case 11: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(a - b)
              break
            }
            case 12: {
              const b = stack.pop() ?? 1
              const a = stack.pop() ?? 0
              stack.push(b === 0 ? 0 : a / b)
              break
            }
            case 14: {
              stack.push(-(stack.pop() ?? 0))
              break
            }
            case 15: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(a === b ? 1 : 0)
              break
            }
            case 18: {
              stack.pop()
              break
            }
            case 20: {
              const i = Math.trunc(stack.pop() ?? 0)
              const val = stack.pop() ?? 0
              if (i >= 0 && i < 32) {
                transient[i] = val
                hasTransient = true
              }
              break
            }
            case 21: {
              const i = Math.trunc(stack.pop() ?? 0)
              stack.push(i >= 0 && i < 32 ? transient[i]! : 0)
              break
            }
            case 22: {
              const v2 = stack.pop() ?? 0
              const v1 = stack.pop() ?? 0
              const s2 = stack.pop() ?? 0
              const s1 = stack.pop() ?? 0
              stack.push(s1 <= s2 ? v1 : v2)
              break
            }
            case 23: {
              stack.push(0.5)
              break
            }
            case 24: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(a * b)
              break
            }
            case 26: {
              const a = stack.pop() ?? 0
              stack.push(a > 0 ? Math.sqrt(a) : 0)
              break
            }
            case 27: {
              const a = stack[stack.length - 1] ?? 0
              stack.push(a)
              break
            }
            case 28: {
              const b = stack.pop() ?? 0
              const a = stack.pop() ?? 0
              stack.push(b, a)
              break
            }
            case 29: {
              const i = Math.max(0, Math.trunc(stack.pop() ?? 0))
              const atIdx = stack.length - 1 - i
              stack.push(atIdx >= 0 ? stack[atIdx]! : (stack[0] ?? 0))
              break
            }
            case 30: {
              const j = Math.trunc(stack.pop() ?? 0)
              const n = Math.trunc(stack.pop() ?? 0)
              if (n > 0 && n <= stack.length) {
                const start = stack.length - n
                const sliceCopy = stack.slice(start)
                const shift = ((j % n) + n) % n
                for (let k = 0; k < n; k++) {
                  stack[start + ((k + shift) % n)] = sliceCopy[k]!
                }
              }
              break
            }
            default:
              stack.length = 0
              break
          }
          break
        }
        default:
          stack.length = 0
          break
      }
    }
  }

  return (gid: number): WindfoilGlyphOutline | null => {
    if (gid < 0 || gid >= glyphCount) return null
    const tr = (fdEntries && fdSelect ? fdEntries[fdSelect[gid]!] : undefined) ?? defaultTransform
    localSubrs = tr.subrs.localSubrs
    localBias = tr.subrs.localBias
    ma = tr.ma
    mb = tr.mb
    mc = tr.mc
    md = tr.md
    mtx = tr.mtx
    mty = tr.mty
    isIdentity = tr.isIdentity

    quadLen = 0
    xRange[0] = Infinity
    xRange[1] = -Infinity
    yRange[0] = Infinity
    yRange[1] = -Infinity
    stack.length = 0
    if (hasTransient) {
      transient.fill(0)
      hasTransient = false
    }
    haveWidth = false
    stemCount = 0
    done = false
    curX = 0
    curY = 0
    startX = 0
    startY = 0
    contourOpen = false
    contourHasSegs = false

    const start = charStrings.dataStart + charStrings.offsets[gid]! - 1
    const end = charStrings.dataStart + charStrings.offsets[gid + 1]! - 1
    exec(start, end, 0)
    closeContour()

    if (quadLen === 0) {
      return Object.freeze({
        unitsPerEm,
        ascent,
        descent,
        bbox: EMPTY_BBOX,
        quadratics: EMPTY_QUADRATICS,
      })
    }
    const bbox: WindfoilBoundingBox = Object.freeze([xRange[0], yRange[0], xRange[1], yRange[1]])
    return Object.freeze({
      unitsPerEm,
      ascent,
      descent,
      bbox,
      quadratics: cffQuads.slice(0, quadLen),
    })
  }
}
