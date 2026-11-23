// Outline tracer: marching-squares contours of a box-filtered coverage mask at 0.5, with the
// area-exact crossing rule.
import type { CoverageMask, Polyline, TraceScratch } from './types.js'

const PURE = 0.499
const SINGLE_EDGE = new Int8Array([-1, 3, 4, 7, 9, -1, 8, 11, 14, 2, -1, 6, 13, 1, 12, -1])
const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1
const BYTE_COVERAGE = new Float32Array(256)
for (let i = 0; i < 256; i++) BYTE_COVERAGE[i] = Math.fround(i * (1 / 255) - 0.5)

function collinearFlat(points: Float64Array, a: number, b: number, c: number): boolean {
  const dx = points[b]! - points[a]!
  const dy = points[b + 1]! - points[a + 1]!
  const ex = points[c]! - points[b]!
  const ey = points[c + 1]! - points[b + 1]!
  return dx * ey === dy * ex && dx * ex + dy * ey >= 0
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
  const pushPair = (vertex: number, pair: number): void => {
    const pFrom = pair >>> 2
    const pTo = pair & 3
    const from = pFrom === 2 ? (vertex + colStride) << 1 : (vertex << 1) + (pFrom ? 4 - pFrom : 0)
    next[from] = (pTo === 2 ? (vertex + colStride) << 1 : (vertex << 1) + (pTo ? 4 - pTo : 0)) + 1
    if (activeLen === active.length) {
      const grown = new Int32Array(Math.max(active.length * 2, 1024))
      grown.set(active)
      active = scratch.active = grown
    }
    active[activeLen++] = from
  }

  const sample = (gx: number, gy: number): number =>
    gx <= 0 || gy <= 0 || gx > width || gy > height
      ? -0.5
      : isFloat
        ? Math.fround(alpha[(gy - 1) * rowStride + (gx - 1) * stride + offset]! - 0.5)
        : BYTE_COVERAGE[alpha[(gy - 1) * rowStride + (gx - 1) * stride + offset]!]!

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

  const rgbaWords =
    LITTLE_ENDIAN &&
    !isFloat &&
    stride === 4 &&
    offset >= 3 &&
    (alpha.byteOffset & 3) === 0 &&
    (rowStride & 3) === 0 &&
    ((offset - 3) & 3) === 0
      ? new Int32Array(alpha.buffer, alpha.byteOffset, alpha.byteLength >>> 2)
      : null
  const wordRowStride = rowStride >>> 2
  const wordOffset = (offset - 3) >>> 2
  const byteWords =
    LITTLE_ENDIAN &&
    !isFloat &&
    stride === 1 &&
    (alpha.byteOffset & 3) === 0 &&
    (rowStride & 3) === 0 &&
    (offset & 3) === 0
      ? new Uint32Array(alpha.buffer, alpha.byteOffset, alpha.byteLength >>> 2)
      : null
  const byteWordOffset = offset >>> 2

  for (let gy = 0; gy <= height; gy++) {
    currBits.fill(0, 0, words)
    let currOr = 0
    if (gy < height) {
      if (rgbaWords !== null && gy * wordRowStride + wordOffset + width <= rgbaWords.length) {
        let gx = 1
        let wi = gy * wordRowStride + wordOffset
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
      for (let w = 0; w < words - 1; w++) {
        const top0 = prevBits[w]!
        const bot0 = currBits[w]!
        const top1 = (top0 >>> 1) | (prevBits[w + 1]! << 31)
        const bot1 = (bot0 >>> 1) | (currBits[w + 1]! << 31)
        let activeWords = (top0 ^ top1) | (bot0 ^ bot1) | (top0 ^ bot0)
        while (activeWords !== 0) {
          const lsb = activeWords & -activeWords
          const bit = 31 - Math.clz32(lsb)
          activeWords ^= lsb
          const gx = (w << 5) + bit
          const vertex = rowBase + gx
          const cell =
            ((top0 >>> bit) & 1) |
            (((top1 >>> bit) & 1) << 1) |
            (((bot1 >>> bit) & 1) << 2) |
            (((bot0 >>> bit) & 1) << 3)
          const pair = SINGLE_EDGE[cell]!
          if (pair >= 0) {
            pushPair(vertex, pair)
          } else {
            const saddle =
              sample(gx, gy) * sample(gx + 1, gy + 1) - sample(gx + 1, gy) * sample(gx, gy + 1)
            const p = cell === 5 ? (saddle > 0 ? 1 : 3) : saddle < 0 ? 12 : 4
            pushPair(vertex, p)
            pushPair(vertex, p ^ 10)
          }
        }
      }
    }
    const swap = prevBits
    prevBits = currBits
    currBits = swap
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
    do {
      const vertex = edge >>> 1
      const vertical = edge & 1
      const y = vertex >>> colShift
      const x = vertex & colMask
      let a = 0
      let b = 0
      let t = -1
      if (
        !isFloat &&
        x >= 1 &&
        y >= 1 &&
        (vertical ? x <= width && y < height : x < width && y <= height)
      ) {
        const idxA = (y - 1) * rowStride + (x - 1) * stride + offset
        const aByte = alpha[idxA]!
        const bByte = alpha[idxA + (vertical ? rowStride : stride)]!
        if ((aByte === 255 && bByte === 0) || (aByte === 0 && bByte === 255)) {
          t = 0.5
        } else {
          a = BYTE_COVERAGE[aByte]!
          b = BYTE_COVERAGE[bByte]!
          if (aByte === 0 || aByte === 255 || bByte === 0 || bByte === 255) {
            const high = a >= 0 ? a : b
            const low = a >= 0 ? b : a
            let fromHigh = high + low + 0.5
            fromHigh = fromHigh < 0 ? 0 : fromHigh > 1 ? 1 : fromHigh
            t = a >= 0 ? fromHigh : 1 - fromHigh
          }
        }
      } else {
        a = sample(x, y)
        b = vertical ? sample(x, y + 1) : sample(x + 1, y)
      }
      if (t < 0) {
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
        const bOff = cStart + len - 2
        const bx = poly[bOff]!
        const by = poly[bOff + 1]!
        const dx = bx - poly[bOff - 2]!
        const dy = by - poly[bOff - 1]!
        const ex = px - bx
        const ey = py - by
        if (dx * ey === dy * ex && dx * ex + dy * ey >= 0) {
          poly[bOff] = px
          poly[bOff + 1] = py
        } else {
          if (cStart + len + 2 > poly.length) {
            const grown = new Float64Array(poly.length * 2)
            grown.set(poly)
            poly = scratch.poly = grown
          }
          poly[cStart + len] = px
          poly[cStart + len + 1] = py
          len += 2
        }
      } else {
        if (cStart + len + 2 > poly.length) {
          const grown = new Float64Array(poly.length * 2)
          grown.set(poly)
          poly = scratch.poly = grown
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
