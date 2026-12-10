// Outline tracer: the 0.5 contours of a glyph's coverage mask fitted with quadratics, in the
// glyph's own frame. Pure: no canvas, no DOM, no module state.
import type { WindfoilBoundingBox } from '../../types.js'
import { marchingSquaresFlat } from './contours.js'
import { fitClosedPolyline } from './fit.js'
import type { CoverageMask, TraceScratch } from './types.js'

/** Fresh working memory for `traceCoverage`; reuse it across the glyphs of one tracer. */
export function createTraceScratch(): TraceScratch {
  return {
    next: new Int32Array(16384),
    active: new Int32Array(1024),
    prevBits: new Uint32Array(8),
    currBits: new Uint32Array(8),
    matrix: new Float64Array(512),
    rhs: new Float64Array(512),
    ratio: new Float64Array(128),
    work: new Float64Array(4096),
    error: new Float64Array(128),
    knots: new Float64Array(128),
    nextKnots: new Float64Array(128),
    quads: new Float64Array(512),
    outQuads: new Float64Array(512),
    poly: new Float64Array(4096),
    polyStarts: new Int32Array(64),
    result: new Float32Array(512),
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

/**
 * Signed area enclosed by a closed quadratic chain (exact, by Green's theorem),
 * or `NaN` if fewer than two pieces, any value is non-finite, or any piece has near-zero chord.
 */
function fittedAreaIfSound(q: Float64Array, len: number): number {
  if (len < 12) return NaN
  let area = 0
  for (let o = 0; o < len; o += 6) {
    const x0 = q[o]!,
      y0 = q[o + 1]!,
      cx = q[o + 2]!,
      cy = q[o + 3]!,
      x1 = q[o + 4]!,
      y1 = q[o + 5]!,
      fin = Number.isFinite
    if (
      !fin(x0) ||
      !fin(y0) ||
      !fin(cx) ||
      !fin(cy) ||
      !fin(x1) ||
      !fin(y1) ||
      Math.abs(x0 - x1) + Math.abs(y0 - y1) < 1e-6
    ) {
      return NaN
    }
    // The chord term plus the curve's bulge.
    area += (x0 * y1 - x1 * y0) / 2 - ((x0 - cx) * (y1 - cy) - (x1 - cx) * (y0 - cy)) / 3
  }
  return area
}

function extendAxisBox(
  box: [number, number, number, number],
  axis: 0 | 1,
  p0: number,
  c: number,
  p1: number,
): void {
  let low = p0 < p1 ? p0 : p1
  let high = p0 < p1 ? p1 : p0
  if (c < low || c > high) {
    const d0 = p0 - c
    const denominator = d0 + (p1 - c)
    if (denominator !== 0) {
      const extreme = p0 - (d0 * d0) / denominator
      if (extreme < low) low = extreme
      if (extreme > high) high = extreme
    }
  }
  if (low < box[axis]) box[axis] = low
  const hiIdx = axis === 0 ? 2 : 3
  if (high > box[hiIdx]) box[hiIdx] = high
}

/**
 * Fits pre-traced closed contours (`poly`, `polyStarts`) into `scratch.result` quadratics and
 * computes their tight bbox in glyph coordinates.
 */
export function fitContoursView(
  contourCount: number,
  poly: Float64Array,
  polyStarts: Int32Array,
  originX: number,
  baselineY: number,
  tolerance: number,
  scratch: TraceScratch,
): { readonly quadratics: Float32Array; readonly bbox: WindfoilBoundingBox } {
  const box: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity]
  let at = 0
  let result = scratch.result

  for (let c = 0; c < contourCount; c++) {
    const start = polyStarts[c * 2]!
    const end = polyStarts[c * 2 + 1]!
    const points = poly.subarray(start, end)
    const area = polylineArea(points)
    let q = fitClosedPolyline(points, tolerance, scratch)
    let qLen = q ? q.length : 0
    if (q) {
      const fitted = fittedAreaIfSound(q, qLen)
      if (!(fitted * area > 0) || Math.abs(fitted) < 0.25 * Math.abs(area)) q = null
    }
    if (!q) {
      qLen = points.length * 3
      const plain = (scratch.outQuads =
        scratch.outQuads.length < qLen
          ? new Float64Array(Math.max(scratch.outQuads.length * 2, qLen))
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
      if (Number.isNaN(fittedAreaIfSound(plain, qLen))) continue
      q = plain
    }

    if (at + qLen > result.length) {
      const grown = new Float32Array(Math.max(result.length * 2, at + qLen, 256))
      grown.set(result.subarray(0, at))
      result = scratch.result = grown
    }
    for (let o = 0; o < qLen; o += 6, at += 6) {
      const qx0 = (result[at] = q[o]! - originX)
      const qy0 = (result[at + 1] = baselineY - q[o + 1]!)
      const qcx = (result[at + 2] = q[o + 2]! - originX)
      const qcy = (result[at + 3] = baselineY - q[o + 3]!)
      const qx1 = (result[at + 4] = q[o + 4]! - originX)
      const qy1 = (result[at + 5] = baselineY - q[o + 5]!)

      extendAxisBox(box, 0, qx0, qcx, qx1)
      extendAxisBox(box, 1, qy0, qcy, qy1)
    }
  }
  return {
    quadratics: result.subarray(0, at),
    bbox: at > 0 ? box : [0, 0, 0, 0],
  }
}

/**
 * Zero-copy variant of `traceCoverage`: `quadratics` is a view into `scratch.result` that is
 * overwritten by the next call using the same `scratch`.
 */
export function traceCoverageView(
  mask: CoverageMask,
  tolerance: number,
  scratch: TraceScratch = createTraceScratch(),
): { readonly quadratics: Float32Array; readonly bbox: WindfoilBoundingBox } {
  const contourCount = marchingSquaresFlat(mask, scratch)
  return fitContoursView(
    contourCount,
    scratch.poly,
    scratch.polyStarts,
    mask.originX,
    mask.baselineY,
    tolerance,
    scratch,
  )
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
  const view = traceCoverageView(mask, tolerance, scratch)
  const len = view.quadratics.length
  return {
    quadratics: len > 0 ? view.quadratics.slice() : new Float32Array(0),
    bbox: view.bbox,
  }
}
