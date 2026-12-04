// Outline tracer: marching-squares contours of a box-filtered coverage mask at 0.5, with the
// area-exact crossing rule.
import type { CoverageMask, Polyline, TraceScratch } from './types.js'

const PURE = 0.499
const SINGLE_EDGE = new Int8Array([-1, 3, 4, 7, 9, -1, 8, 11, 14, 2, -1, 6, 13, 1, 12, -1])
const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1
const BYTE_COVERAGE = new Float32Array(256)
for (let i = 0; i < 256; i++) BYTE_COVERAGE[i] = Math.fround(i * (1 / 255) - 0.5)

interface CachedMaskViews {
  buffer: ArrayBufferLike
  byteOffset: number
  byteLength: number
  i32: Int32Array | null
  u32: Uint32Array | null
}
const maskViewCache = new WeakMap<TraceScratch, CachedMaskViews>()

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
  let active = scratch.active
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
  for (let k = 0; k < words; k++) prevBits[k] = 0
  let prevOr = 0
  let currNeedsZero = true

  let rgbaWords: Int32Array | null = null
  let byteWords: Uint32Array | null = null
  if (
    LITTLE_ENDIAN &&
    !isFloat &&
    (alpha.byteOffset & 3) === 0 &&
    (rowStride & 3) === 0 &&
    ((stride === 4 && offset >= 3 && ((offset - 3) & 3) === 0) ||
      (stride === 1 && (offset & 3) === 0))
  ) {
    let cached = maskViewCache.get(scratch)
    if (
      cached?.buffer !== alpha.buffer ||
      cached.byteOffset !== alpha.byteOffset ||
      cached.byteLength !== alpha.byteLength
    ) {
      cached = {
        buffer: alpha.buffer,
        byteOffset: alpha.byteOffset,
        byteLength: alpha.byteLength,
        i32: null,
        u32: null,
      }
      maskViewCache.set(scratch, cached)
    }
    if (stride === 4) {
      rgbaWords = cached.i32 ??= new Int32Array(
        alpha.buffer,
        alpha.byteOffset,
        alpha.byteLength >>> 2,
      )
    } else {
      byteWords = cached.u32 ??= new Uint32Array(
        alpha.buffer,
        alpha.byteOffset,
        alpha.byteLength >>> 2,
      )
    }
  }
  const wordRowStride = rowStride >>> 2
  const wordOffset = (offset - 3) >>> 2
  const byteWordOffset = offset >>> 2

  for (let gy = 0; gy <= height; gy++) {
    if (currNeedsZero) {
      for (let k = 0; k < words; k++) currBits[k] = 0
    }
    let currOr = 0
    if (gy < height) {
      if (rgbaWords !== null && gy * wordRowStride + wordOffset + width <= rgbaWords.length) {
        let gx = 1
        let wi = gy * wordRowStride + wordOffset
        // Pack 8 pixels per step, writing currBits once per 32-pixel word.
        if (width >= 31) {
          let wAcc = 0
          for (let bit = 1; bit < 29; bit += 4, gx += 4, wi += 4) {
            const a0 = rgbaWords[wi]!
            const a1 = rgbaWords[wi + 1]!
            const a2 = rgbaWords[wi + 2]!
            const a3 = rgbaWords[wi + 3]!
            if ((a0 | a1 | a2 | a3) < 0) {
              wAcc |=
                ((a0 >>> 31) | ((a1 >>> 31) << 1) | ((a2 >>> 31) << 2) | ((a3 >>> 31) << 3)) << bit
            }
          }
          for (; gx <= 31; gx++, wi++) {
            if (rgbaWords[wi]! < 0) wAcc |= 1 << gx
          }
          if (wAcc !== 0) {
            currBits[0] = wAcc
            currOr = 1
          }
          for (let wiBit = 1; gx + 31 <= width; wiBit++, gx += 32, wi += 32) {
            let word = 0
            for (let sub = 0; sub < 32; sub += 8) {
              const b0 = rgbaWords[wi + sub]!
              const b1 = rgbaWords[wi + sub + 1]!
              const b2 = rgbaWords[wi + sub + 2]!
              const b3 = rgbaWords[wi + sub + 3]!
              const b4 = rgbaWords[wi + sub + 4]!
              const b5 = rgbaWords[wi + sub + 5]!
              const b6 = rgbaWords[wi + sub + 6]!
              const b7 = rgbaWords[wi + sub + 7]!
              if ((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) < 0) {
                if ((b0 & b1 & b2 & b3 & b4 & b5 & b6 & b7) < 0) {
                  word |= 0xff << sub
                } else {
                  word |=
                    ((b0 >>> 31) |
                      ((b1 >>> 31) << 1) |
                      ((b2 >>> 31) << 2) |
                      ((b3 >>> 31) << 3) |
                      ((b4 >>> 31) << 4) |
                      ((b5 >>> 31) << 5) |
                      ((b6 >>> 31) << 6) |
                      ((b7 >>> 31) << 7)) <<
                    sub
                }
              }
            }
            if (word !== 0) {
              currBits[wiBit] = word
              currOr = 1
            }
          }
        }
        const fastEnd = width - 3
        for (; gx <= fastEnd; gx += 4, wi += 4) {
          const w0 = rgbaWords[wi]!
          const w1 = rgbaWords[wi + 1]!
          const w2 = rgbaWords[wi + 2]!
          const w3 = rgbaWords[wi + 3]!
          if ((w0 | w1 | w2 | w3) >= 0) continue
          const maskBits =
            (w0 >>> 31) | ((w1 >>> 31) << 1) | ((w2 >>> 31) << 2) | ((w3 >>> 31) << 3)
          const wiBit = gx >>> 5
          const shift = gx & 31
          currBits[wiBit]! |= maskBits << shift
          if (shift > 28) currBits[wiBit + 1]! |= maskBits >>> (32 - shift)
          currOr = 1
        }
        for (; gx <= width; gx++, wi++) {
          if (rgbaWords[wi]! < 0) {
            currBits[gx >>> 5]! |= 1 << (gx & 31)
            currOr = 1
          }
        }
      } else if (
        byteWords !== null &&
        gy * wordRowStride + byteWordOffset + ((width + 3) >>> 2) <= byteWords.length
      ) {
        let gx = 1
        let wi = gy * wordRowStride + byteWordOffset
        const fastEnd = width - 3
        for (; gx <= fastEnd; gx += 4, wi++) {
          const w = byteWords[wi]!
          if ((w & 0x80808080) === 0) continue
          const maskBits = ((w >>> 7) & 1) | ((w >>> 14) & 2) | ((w >>> 21) & 4) | ((w >>> 28) & 8)
          const wiBit = gx >>> 5
          const shift = gx & 31
          currBits[wiBit]! |= maskBits << shift
          if (shift > 28) currBits[wiBit + 1]! |= maskBits >>> (32 - shift)
          currOr = 1
        }
        for (let src = gy * rowStride + offset + gx - 1; gx <= width; gx++, src++) {
          if (alpha[src]! >= 128) {
            currBits[gx >>> 5]! |= 1 << (gx & 31)
            currOr = 1
          }
        }
      } else {
        for (let gx = 1, src = gy * rowStride + offset; gx <= width; gx++, src += stride) {
          if (alpha[src]! >= thresh) {
            currBits[gx >>> 5]! |= 1 << (gx & 31)
            currOr = 1
          }
        }
      }
    }
    if ((prevOr | currOr) !== 0) {
      const rowBase = gy << colShift
      const botShift = colStride << 1
      const maxRowNeed = activeLen + (words << 6)
      if (maxRowNeed > active.length) {
        const grown = new Int32Array(Math.max(active.length * 2, maxRowNeed, 1024))
        grown.set(active)
        active = scratch.active = grown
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
          if (pair >= 0) {
            const pFrom = pair >>> 2
            const pTo = pair & 3
            const from = baseE + (pFrom === 2 ? botShift : pFrom & 1 ? 4 - pFrom : 0)
            next[from] = baseE + (pTo === 2 ? botShift : pTo & 1 ? 4 - pTo : 0) + 1
            // Top and left edges already meet a segment in an earlier cell. A contour's first
            // segment in scan order therefore connects the right and bottom edges, in either direction.
            if (pair === 6 || pair === 9) active[activeLen++] = from
          } else {
            const saddle =
              sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx, gy) *
                sampleMask(
                  alpha,
                  width,
                  height,
                  stride,
                  offset,
                  rowStride,
                  isFloat,
                  gx + 1,
                  gy + 1,
                ) -
              sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx + 1, gy) *
                sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, gx, gy + 1)
            pair = cell === 5 ? (saddle > 0 ? 1 : 3) : saddle < 0 ? 12 : 4
            for (let pass = 0; pass < 2; pass++) {
              const p = pass === 0 ? pair : pair ^ 10
              const pFrom = p >>> 2
              const pTo = p & 3
              const from = baseE + (pFrom === 2 ? botShift : pFrom & 1 ? 4 - pFrom : 0)
              next[from] = baseE + (pTo === 2 ? botShift : pTo & 1 ? 4 - pTo : 0) + 1
              if (p === 6 || p === 9) active[activeLen++] = from
            }
          }
        }
      }
    }
    const swap = prevBits
    prevBits = currBits
    currBits = swap
    currNeedsZero = prevOr !== 0
    prevOr = currOr
  }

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
      let t: number
      if (
        !isFloat &&
        x >= 1 &&
        y >= 1 &&
        (vertical ? x <= width && y < height : x < width && y <= height)
      ) {
        const idxA = (y - 1) * rowStride + (x - 1) * stride + offset
        const aByte = alpha[idxA]!
        const bByte = alpha[idxA + (vertical ? rowStride : stride)]!
        // At a crossing with one pure endpoint, the area rule reduces to a single offset.
        if (aByte === 0) t = 1 - BYTE_COVERAGE[bByte]!
        else if (aByte === 255) t = 1 + BYTE_COVERAGE[bByte]!
        else if (bByte === 0) t = BYTE_COVERAGE[aByte]!
        else if (bByte === 255) t = -BYTE_COVERAGE[aByte]!
        else {
          const a = BYTE_COVERAGE[aByte]!
          const b = BYTE_COVERAGE[bByte]!
          t = -a / (b - a)
        }
      } else {
        const a = sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, x, y)
        const b = vertical
          ? sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, x, y + 1)
          : sampleMask(alpha, width, height, stride, offset, rowStride, isFloat, x + 1, y)
        t = -a / (b - a)
        const high = a >= 0 ? a : b
        const low = a >= 0 ? b : a
        if (high >= PURE || low <= -PURE) {
          let fromHigh = high + low + 0.5
          fromHigh = fromHigh < 0 ? 0 : fromHigh > 1 ? 1 : fromHigh
          t = a >= 0 ? fromHigh : 1 - fromHigh
        }
      }
      const px = x - 0.5 + (vertical ? 0 : t)
      const py = y - 0.5 + (vertical ? t : 0)
      if (len >= 4) {
        const dx = bx - ax
        const dy = by - ay
        const ex = px - bx
        const ey = py - by
        if (dx * ey === dy * ex && dx * ex + dy * ey >= 0) {
          poly[cStart + len - 2] = bx = px
          poly[cStart + len - 1] = by = py
        } else {
          if (cStart + len + 2 > poly.length) {
            const grown = new Float64Array(poly.length * 2)
            grown.set(poly)
            poly = scratch.poly = grown
          }
          ax = bx
          ay = by
          poly[cStart + len] = bx = px
          poly[cStart + len + 1] = by = py
          len += 2
        }
      } else {
        if (cStart + len + 2 > poly.length) {
          const grown = new Float64Array(poly.length * 2)
          grown.set(poly)
          poly = scratch.poly = grown
        }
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
        const grown = new Int32Array(polyStarts.length * 2)
        grown.set(polyStarts)
        polyStarts = scratch.polyStarts = grown
      }
      polyStarts[contourCount * 2] = cStart
      polyStarts[contourCount * 2 + 1] = cStart + len
      contourCount++
      polyLen = cStart + len
    }
  }
  return contourCount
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
