// Outline tracer: marching-squares contours of a box-filtered coverage mask at 0.5, with the
// area-exact crossing rule.
import type { CoverageMask, Polyline, TraceScratch } from './types.js'

const PURE = 0.499
const SINGLE_EDGE = new Int8Array([-1, 3, 4, 7, 9, -1, 8, 11, 14, 2, -1, 6, 13, 1, 12, -1])

const edgeAt = (v: number, cols: number, s: number): number =>
  s === 2 ? 2 * (v + cols) : 2 * v + (s ? 4 - s : 0)

function collinear(points: readonly number[], a: number, b: number, c: number): boolean {
  const dx = points[b]! - points[a]!
  const dy = points[b + 1]! - points[a + 1]!
  const ex = points[c]! - points[b]!
  const ey = points[c + 1]! - points[b + 1]!
  return dx * ey === dy * ex && dx * ex + dy * ey >= 0
}

function appendPoint(points: Polyline, x: number, y: number): void {
  points.push(x, y)
  while (
    points.length >= 6 &&
    collinear(points, points.length - 6, points.length - 4, points.length - 2)
  )
    points.splice(-4, 2)
}

function closeContour(points: Polyline): void {
  while (points.length >= 6 && collinear(points, points.length - 4, points.length - 2, 0))
    points.length -= 2
  while (points.length >= 6 && collinear(points, points.length - 2, 0, 2)) points.splice(0, 2)
}

export function marchingSquares(mask: CoverageMask, scratch: TraceScratch): Polyline[] {
  const { alpha, width, height } = mask
  if (width <= 0 || height <= 0) return []
  const stride = mask.stride ?? 1
  const offset = mask.offset ?? 0
  const rowStride = mask.rowStride ?? width * stride
  const isFloat = alpha instanceof Float32Array
  const scale = isFloat ? 1 : 1 / 255
  const thresh = isFloat ? 0.5 : 128
  const columns = width + 2
  const vertices = columns * (height + 2)
  if (scratch.next.length < 2 * vertices) scratch.next = new Int32Array(2 * vertices)
  const next = scratch.next
  let active = scratch.active
  let activeLen = 0
  const pushPair = (vertex: number, pair: number): void => {
    const from = edgeAt(vertex, columns, pair >>> 2)
    next[from] = edgeAt(vertex, columns, pair & 3) + 1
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
      : Math.fround(alpha[(gy - 1) * rowStride + (gx - 1) * stride + offset]! * scale - 0.5)

  const words = ((columns + 31) >>> 5) + 1
  let prevBits = new Uint32Array(words)
  let currBits = new Uint32Array(words)
  let prevOr = 0

  for (let gy = 0; gy <= height; gy++) {
    currBits.fill(0)
    let currOr = 0
    if (gy < height) {
      for (let gx = 1, src = gy * rowStride + offset; gx <= width; gx++, src += stride) {
        if (alpha[src]! >= thresh) {
          const bit = 1 << (gx & 31)
          currBits[gx >>> 5]! |= bit
          currOr |= bit
        }
      }
    }
    if ((prevOr | currOr) !== 0) {
      const rowBase = gy * columns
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

  const contours: Polyline[] = []
  for (let idx = 0; idx < activeLen; idx++) {
    const start = active[idx]!
    if (next[start] === 0) continue
    const points: Polyline = []
    let edge = start
    do {
      const vertex = edge >>> 1
      const vertical = edge & 1
      const y = (vertex / columns) | 0
      const x = vertex - y * columns
      const a = sample(x, y)
      const b = vertical ? sample(x, y + 1) : sample(x + 1, y)
      let t = -a / (b - a)
      const high = a >= 0 ? a : b
      const low = a >= 0 ? b : a
      if (high >= PURE || low <= -PURE) {
        let fromHigh = high + low + 0.5
        fromHigh = fromHigh < 0 ? 0 : fromHigh > 1 ? 1 : fromHigh
        t = a >= 0 ? fromHigh : 1 - fromHigh
      }
      appendPoint(points, x - 0.5 + (vertical ? 0 : t), y - 0.5 + (vertical ? t : 0))
      const successor = next[edge]! - 1
      next[edge] = 0
      edge = successor
    } while (edge !== start)
    closeContour(points)
    if (points.length >= 6) contours.push(points)
  }
  return contours
}
