// Outline tracer: the 0.5 contours of a glyph's coverage mask fitted with quadratics, in the
// glyph's own frame. Pure: no canvas, no DOM, no module state.
import type { WindfoilBoundingBox } from '../../types.js'
import { marchingSquaresFlat } from './contours.js'
import { fitClosedPolyline } from './fit.js'
import type { CoverageMask, TraceScratch } from './types.js'

/** Fresh working memory for `traceCoverage`; reuse it across the glyphs of one tracer. */
export function createTraceScratch(): TraceScratch {
  const i = new Int32Array(0)
  const u = new Uint32Array(0)
  const f = new Float64Array(0)
  return {
    next: i,
    active: i,
    prevBits: u,
    currBits: u,
    matrix: f,
    rhs: f,
    ratio: f,
    work: f,
    error: f,
    knots: f,
    nextKnots: f,
    quads: f,
    outQuads: f,
    poly: f,
    polyStarts: i,
    result: new Float32Array(0),
  }
}

function polylineArea(points: Float64Array): number {
  let area = 0
  const n = points.length
  for (let i = 0; i < n; i += 2) {
    const j = i + 2 < n ? i + 2 : 0
    area += points[i]! * points[j + 1]! - points[j]! * points[i + 1]!
  }
  return area / 2
}

/** Signed area enclosed by a closed quadratic chain (exact, by Green's theorem). */
function quadraticsArea(q: Float64Array, len: number): number {
  let area = 0
  for (let o = 0; o < len; o += 6) {
    const x0 = q[o]!
    const y0 = q[o + 1]!
    const cx = q[o + 2]!
    const cy = q[o + 3]!
    const x1 = q[o + 4]!
    const y1 = q[o + 5]!
    // The chord term plus the curve's bulge.
    area += (x0 * y1 - x1 * y0) / 2 - ((x0 - cx) * (y1 - cy) - (x1 - cx) * (y0 - cy)) / 3
  }
  return area
}

/** At least two pieces, every value finite and no piece of zero length. */
function sound(q: Float64Array, len: number): boolean {
  if (len < 12) return false
  for (let i = 0; i < len; i++) if (!Number.isFinite(q[i]!)) return false
  for (let o = 0; o < len; o += 6)
    if (Math.abs(q[o]! - q[o + 4]!) + Math.abs(q[o + 1]! - q[o + 5]!) < 1e-6) return false
  return true
}

/**
 * Traces the 0.5 contours of a box-filtered coverage mask and fits each with quadratic Béziers
 * no further than `tolerance` mask pixels from it. The result is in mask pixels with its origin
 * at (`originX`, `baselineY`) and Y up, outer contours clockwise and holes counter-clockwise as
 * in TrueType; `bbox` bounds the curves themselves. A contour whose fit fails its checks keeps
 * its traced polyline as straight pieces. A mask without ink gives no quadratics and a zero box.
 */
export function traceCoverage(
  mask: CoverageMask,
  tolerance: number,
  scratch: TraceScratch = createTraceScratch(),
): { readonly quadratics: Float32Array; readonly bbox: WindfoilBoundingBox } {
  const contourCount = marchingSquaresFlat(mask, scratch)
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  let at = 0
  const ox = mask.originX
  const by = mask.baselineY
  let result = scratch.result
  const appendQuads = (q: Float64Array, len: number): void => {
    if (at + len > result.length) {
      const grown = new Float32Array(Math.max(result.length * 2, at + len, 256))
      grown.set(result.subarray(0, at))
      result = scratch.result = grown
    }
    for (let o = 0; o < len; o += 6, at += 6) {
      const qx0 = (result[at] = q[o]! - ox)
      const qy0 = (result[at + 1] = by - q[o + 1]!)
      const qcx = (result[at + 2] = q[o + 2]! - ox)
      const qcy = (result[at + 3] = by - q[o + 3]!)
      const qx1 = (result[at + 4] = q[o + 4]! - ox)
      const qy1 = (result[at + 5] = by - q[o + 5]!)

      let lowX = qx0 < qx1 ? qx0 : qx1
      let highX = qx0 < qx1 ? qx1 : qx0
      if (qcx < lowX || qcx > highX) {
        const d0 = qx0 - qcx
        const denominator = d0 + (qx1 - qcx)
        if (denominator !== 0) {
          const extreme = qx0 - (d0 * d0) / denominator
          if (extreme < lowX) lowX = extreme
          if (extreme > highX) highX = extreme
        }
      }
      if (lowX < minX) minX = lowX
      if (highX > maxX) maxX = highX

      let lowY = qy0 < qy1 ? qy0 : qy1
      let highY = qy0 < qy1 ? qy1 : qy0
      if (qcy < lowY || qcy > highY) {
        const d0 = qy0 - qcy
        const denominator = d0 + (qy1 - qcy)
        if (denominator !== 0) {
          const extreme = qy0 - (d0 * d0) / denominator
          if (extreme < lowY) lowY = extreme
          if (extreme > highY) highY = extreme
        }
      }
      if (lowY < minY) minY = lowY
      if (highY > maxY) maxY = highY
    }
  }

  for (let c = 0; c < contourCount; c++) {
    const start = scratch.polyStarts[c * 2]!
    const end = scratch.polyStarts[c * 2 + 1]!
    const points = scratch.poly.subarray(start, end)
    const area = polylineArea(points)
    let q = fitClosedPolyline(points, tolerance, scratch)
    if (q) {
      const qLen = q.length
      const fitted = quadraticsArea(q, qLen)
      if (!sound(q, qLen) || !(fitted * area > 0) || Math.abs(fitted) < 0.25 * Math.abs(area))
        q = null
    }
    if (!q) {
      const needed = points.length * 3
      const plain = (scratch.outQuads =
        scratch.outQuads.length < needed
          ? new Float64Array(Math.max(scratch.outQuads.length * 2, needed))
          : scratch.outQuads)
      for (let i = 0, o = 0, n = points.length; i < n; i += 2, o += 6) {
        const j = i + 2 < n ? i + 2 : 0
        plain[o] = points[i]!
        plain[o + 1] = points[i + 1]!
        plain[o + 2] = (points[i]! + points[j]!) / 2
        plain[o + 3] = (points[i + 1]! + points[j + 1]!) / 2
        plain[o + 4] = points[j]!
        plain[o + 5] = points[j + 1]!
      }
      if (!sound(plain, needed)) continue
      appendQuads(plain, needed)
      continue
    }
    appendQuads(q, q.length)
  }
  return {
    quadratics: at > 0 ? result.slice(0, at) : new Float32Array(0),
    bbox: at ? [minX, minY, maxX, maxY] : [0, 0, 0, 0],
  }
}
