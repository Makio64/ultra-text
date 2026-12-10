// Outline tracer: marching-squares contours of a box-filtered coverage mask at 0.5, with the
// area-exact crossing rule.
import type { CoverageMask, Polyline, TraceScratch } from './types.js'

const PURE = 0.499
const SINGLE_EDGE = new Int8Array([-1, 3, 4, 7, 9, -1, 8, 11, 14, 2, -1, 6, 13, 1, 12, -1])
const BYTE_COVERAGE = new Float32Array(256)
for (let i = 0; i < 256; i++) BYTE_COVERAGE[i] = Math.fround(i * (1 / 255) - 0.5)

function growArr<T extends Int32Array | Float64Array>(
  arr: T,
  Ctor: new (length: number) => T,
  minLen: number,
): T {
  const out = new Ctor(Math.max(arr.length * 2, minLen))
  out.set(arr)
  return out
}

function collinearFlat(points: Float64Array, a: number, b: number, c: number): boolean {
  const dx = points[b]! - points[a]!
  const dy = points[b + 1]! - points[a + 1]!
  const ex = points[c]! - points[b]!
  const ey = points[c + 1]! - points[b + 1]!
  return dx * ey === dy * ex && dx * ex + dy * ey >= 0
}

function sampleMask(
  alpha: CoverageMask['alpha'],
  width: number,
  height: number,
  stride: number,
  offset: number,
  rowStride: number,
  isFloat: boolean,
  gx: number,
  gy: number,
): number {
  if (gx <= 0 || gy <= 0 || gx > width || gy > height) return -0.5
  const v = alpha[(gy - 1) * rowStride + (gx - 1) * stride + offset]!
  return isFloat ? Math.fround(v - 0.5) : BYTE_COVERAGE[v]!
}

function emitRowEdges(
  alpha: CoverageMask['alpha'],
  width: number,
  height: number,
  stride: number,
  offset: number,
  rowStride: number,
  isFloat: boolean,
  gy: number,
  colShift: number,
  colStride: number,
  words: number,
  prevBits: Uint32Array,
  currBits: Uint32Array,
  next: Int32Array,
  scratch: TraceScratch,
  activeLen: number,
): number {
  let active = scratch.active
  const rowBase = gy << colShift
  const botShift = colStride << 1
  const maxRowNeed = activeLen + (words << 6)
  if (maxRowNeed > active.length) {
    active = scratch.active = growArr(active, Int32Array, Math.max(maxRowNeed, 1024))
  }
  let nextTop = prevBits[0]!
  let nextBot = currBits[0]!
  for (let w = 0; w < words - 1; w++) {
    const top0 = nextTop
    const bot0 = nextBot
    nextTop = prevBits[w + 1]!
    nextBot = currBits[w + 1]!
    if (
      ((top0 | bot0) === 0 && ((nextTop | nextBot) & 1) === 0) ||
      (top0 === 0xffffffff && bot0 === 0xffffffff && (nextTop & nextBot & 1) === 1)
    ) {
      continue
    }
    const top1 = (top0 >>> 1) | (nextTop << 31)
    const bot1 = (bot0 >>> 1) | (nextBot << 31)
    let activeWords = (top0 ^ top1) | (bot0 ^ bot1) | (top0 ^ bot0)
    while (activeWords !== 0) {
      const lsb = activeWords & -activeWords
      const bit = 31 - Math.clz32(lsb)
      activeWords ^= lsb
      const gx = (w << 5) + bit
      const baseE = (rowBase + gx) << 1
      const cell =
        ((top0 >>> bit) & 1) |
        (((top1 >>> bit) & 1) << 1) |
        (((bot1 >>> bit) & 1) << 2) |
        (((bot0 >>> bit) & 1) << 3)
      let pair = SINGLE_EDGE[cell]!
      const link = (p: number): void => {
        const pFrom = p >>> 2
        const pTo = p & 3
        const from = baseE + (pFrom === 2 ? botShift : pFrom & 1 ? 4 - pFrom : 0)
        next[from] = baseE + (pTo === 2 ? botShift : pTo & 1 ? 4 - pTo : 0) + 1
        if (p === 6 || p === 9) active[activeLen++] = from
      }
      if (pair >= 0) {
        link(pair)
      } else {
        const saddle =
          sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx, gy) *
            sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx + 1, gy + 1) -
          sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx + 1, gy) *
            sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx, gy + 1)
        pair = cell === 5 ? (saddle > 0 ? 1 : 3) : saddle < 0 ? 12 : 4
        link(pair)
        link(pair ^ 10)
      }
    }
  }
  return activeLen
}

function walkContours(
  alpha: CoverageMask['alpha'],
  width: number,
  height: number,
  stride: number,
  offset: number,
  rowStride: number,
  isFloat: boolean,
  colShift: number,
  colMask: number,
  activeLen: number,
  scratch: TraceScratch,
): number {
  const next = scratch.next
  const active = scratch.active
  let poly = scratch.poly
  if (poly.length < 4096) poly = scratch.poly = new Float64Array(4096)
  let polyStarts = scratch.polyStarts
  if (polyStarts.length < 64) polyStarts = scratch.polyStarts = new Int32Array(64)
  let polyLen = 0
  let contourCount = 0

  for (let idx = 0; idx < activeLen; idx++) {
    const start = active[idx]!
    if (next[start] === 0) continue
    let cStart = polyLen
    let len = 0
    let edge = start
    let ax = 0
    let ay = 0
    let bx = 0
    let by = 0
    do {
      const vertex = edge >>> 1
      const vertical = edge & 1
      const y = vertex >>> colShift
      const x = vertex & colMask
      const a = sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, x, y)
      const b = vertical
        ? sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, x, y + 1)
        : sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, x + 1, y)
      const interior =
        !isFloat &&
        x >= 1 &&
        y >= 1 &&
        (vertical ? x <= width && y < height : x < width && y <= height)
      let t: number
      if (interior && (a === -0.5 || a === 0.5 || b === -0.5 || b === 0.5)) {
        if (a === -0.5) t = 1 - b
        else if (a === 0.5) t = 1 + b
        else if (b === -0.5) t = a
        else t = -a
      } else {
        t = -a / (b - a)
        if (!interior) {
          const high = a >= 0 ? a : b
          const low = a >= 0 ? b : a
          if (high >= PURE || low <= -PURE) {
            let fromHigh = high + low + 0.5
            fromHigh = fromHigh < 0 ? 0 : fromHigh > 1 ? 1 : fromHigh
            t = a >= 0 ? fromHigh : 1 - fromHigh
          }
        }
      }
      const px = x - 0.5 + (vertical ? 0 : t)
      const py = y - 0.5 + (vertical ? t : 0)
      if (cStart + len + 2 > poly.length) {
        poly = scratch.poly = growArr(poly, Float64Array, 0)
      }
      if (len >= 4) {
        const dx = bx - ax
        const dy = by - ay
        const ex = px - bx
        const ey = py - by
        if (dx * ey === dy * ex && dx * ex + dy * ey >= 0) {
          poly[cStart + len - 2] = bx = px
          poly[cStart + len - 1] = by = py
        } else {
          ax = bx
          ay = by
          poly[cStart + len] = bx = px
          poly[cStart + len + 1] = by = py
          len += 2
        }
      } else {
        if (len === 0) {
          ax = px
          ay = py
        } else {
          bx = px
          by = py
        }
        poly[cStart + len] = px
        poly[cStart + len + 1] = py
        len += 2
      }
      const successor = next[edge]! - 1
      next[edge] = 0
      edge = successor
    } while (edge !== start)

    while (len >= 6 && collinearFlat(poly, cStart + len - 4, cStart + len - 2, cStart)) len -= 2
    while (len >= 6 && collinearFlat(poly, cStart + len - 2, cStart, cStart + 2)) {
      cStart += 2
      len -= 2
    }
    if (len >= 6) {
      if ((contourCount + 1) * 2 > polyStarts.length) {
        polyStarts = scratch.polyStarts = growArr(polyStarts, Int32Array, 0)
      }
      polyStarts[contourCount * 2] = cStart
      polyStarts[contourCount * 2 + 1] = cStart + len
      contourCount++
      polyLen = cStart + len
    }
  }
  return contourCount
}

/**
 * Traces 0.5 contours into `scratch.poly` (`[start0, end0, ...]` in `scratch.polyStarts`),
 * returning the number of closed contours written.
 */
export function marchingSquaresFlat(mask: CoverageMask, scratch: TraceScratch): number {
  const { alpha, width, height } = mask
  if (width <= 0 || height <= 0) return 0
  const stride = mask.stride ?? 1
  const offset = mask.offset ?? 0
  const rowStride = mask.rowStride ?? width * stride
  const isFloat = alpha instanceof Float32Array
  const thresh = isFloat ? 0.5 : 128
  const columns = width + 2
  let colShift = 2
  while (1 << colShift < columns) colShift++
  const colStride = 1 << colShift
  const colMask = colStride - 1
  const vertices = colStride * (height + 2)
  if (scratch.next.length < 2 * vertices) scratch.next = new Int32Array(2 * vertices)
  const next = scratch.next
  let activeLen = 0

  const words = ((columns + 31) >>> 5) + 1
  if (scratch.prevBits.length < words) {
    scratch.prevBits = new Uint32Array(words)
    scratch.currBits = new Uint32Array(words)
  } else if (scratch.currBits.length < words) {
    scratch.currBits = new Uint32Array(words)
  }
  let prevBits = scratch.prevBits
  let currBits = scratch.currBits
  prevBits.fill(0, 0, words)
  let prevOr = 0
  let currNeedsZero = true

  for (let gy = 0; gy <= height; gy++) {
    if (currNeedsZero) currBits.fill(0, 0, words)
    let currOr = 0
    if (gy < height) {
      for (let gx = 1, src = gy * rowStride + offset; gx <= width; gx++, src += stride) {
        if (alpha[src]! >= thresh) {
          currBits[gx >>> 5]! |= 1 << (gx & 31)
          currOr = 1
        }
      }
    }
    if ((prevOr | currOr) !== 0) {
      activeLen = emitRowEdges(
        alpha,
        width,
        height,
        stride,
        offset,
        rowStride,
        isFloat,
        gy,
        colShift,
        colStride,
        words,
        prevBits,
        currBits,
        next,
        scratch,
        activeLen,
      )
    }
    const swap = prevBits
    prevBits = currBits
    currBits = swap
    currNeedsZero = prevOr !== 0
    prevOr = currOr
  }

  return walkContours(
    alpha,
    width,
    height,
    stride,
    offset,
    rowStride,
    isFloat,
    colShift,
    colMask,
    activeLen,
    scratch,
  )
}

export function marchingSquares(mask: CoverageMask, scratch: TraceScratch): Polyline[] {
  const count = marchingSquaresFlat(mask, scratch)
  const contours = new Array<Polyline>(count)
  const poly = scratch.poly
  const starts = scratch.polyStarts
  for (let i = 0; i < count; i++) {
    contours[i] = Array.from(poly.subarray(starts[i * 2], starts[i * 2 + 1]))
  }
  return contours
}
