// Outline tracer: curve fitter, a closed polyline to few quadratic Béziers.
import type { FittedOutline, TraceScratch } from './types.js'

const STRAIGHT = Math.sin((0.5 * Math.PI) / 180)
const CORNER_ANGLE = (55 * Math.PI) / 180
const CORNER_WINDOW = 3
const CORNER_SHARPNESS = 0.72
const CORNER_TRIM = 1
const CORNER_REACH = 1.5
const STEP = 0.5
const INITIAL_PIECE = 32
const MIN_PIECE = 1
const MAX_PIECES = 512
const SMOOTHING = 1e-4
const TAN_CORNER_SQ = Math.tan(CORNER_ANGLE - 1e-7) ** 2

interface Corner {
  readonly index: number
  readonly x: number
  readonly y: number
}

type SpanEnd = readonly [number, number] | null

interface SpanFit {
  readonly quads: Float64Array
  readonly error: Float64Array
  readonly worst: number
}

const mod = (a: number, n: number): number => ((a % n) + n) % n
const grow = (buf: Float64Array, need: number): Float64Array =>
  buf.length < need ? new Float64Array(Math.max(buf.length * 2, need)) : buf

function resampleClosed(
  points: ArrayLike<number>,
  scratch: TraceScratch,
): {
  samples: Float64Array
  count: number
  length: number
  spacing: number
} {
  const n = points.length >>> 1
  const cumulative = (scratch.matrix = grow(scratch.matrix, n + 1))
  cumulative[0] = 0
  for (let i = 0; i < n; i++) {
    const j = i + 1 < n ? i + 1 : 0
    cumulative[i + 1] =
      cumulative[i]! +
      Math.hypot(points[2 * j]! - points[2 * i]!, points[2 * j + 1]! - points[2 * i + 1]!)
  }
  const length = cumulative[n]!
  const count = Math.max(8, Math.round(length / STEP))
  const out = (scratch.work = grow(scratch.work, count * 5))
  const spacing = length / count
  let segment = 0
  for (let k = 0; k < count; k++) {
    const target = k * spacing
    while (segment < n - 1 && cumulative[segment + 1]! <= target) segment++
    const span = cumulative[segment + 1]! - cumulative[segment]!
    const t = span > 0 ? (target - cumulative[segment]!) / span : 0
    const j = segment + 1 < n ? segment + 1 : 0
    const x0 = points[2 * segment]!
    const y0 = points[2 * segment + 1]!
    out[2 * k] = x0 + (points[2 * j]! - x0) * t
    out[2 * k + 1] = y0 + (points[2 * j + 1]! - y0) * t
  }
  return { samples: out, count, length, spacing }
}

function turnAt(
  q: Float64Array,
  count: number,
  i: number,
  reach: number,
  minTanSq: number,
): number {
  const a = (i >= reach ? i - reach : i - reach + count) * 2
  const b = (i + reach < count ? i + reach : i + reach - count) * 2
  const ux = q[2 * i]! - q[a]!
  const uy = q[2 * i + 1]! - q[a + 1]!
  const vx = q[b]! - q[2 * i]!
  const vy = q[b + 1]! - q[2 * i + 1]!
  const dot = ux * vx + uy * vy
  const cross = ux * vy - uy * vx
  return dot > 0 && cross * cross <= minTanSq * dot * dot ? 0 : Math.abs(Math.atan2(cross, dot))
}

function fitLine(
  q: Float64Array,
  count: number,
  start: number,
  steps: number,
  dir: number,
): [number, number, number, number] {
  let mx = 0,
    my = 0,
    sxx = 0,
    sxy = 0,
    syy = 0
  for (let k = 0; k <= steps; k++) {
    const i = mod(start + dir * k, count) * 2
    mx += q[i]!
    my += q[i + 1]!
  }
  mx /= steps + 1
  my /= steps + 1
  for (let k = 0; k <= steps; k++) {
    const i = mod(start + dir * k, count) * 2
    const dx = q[i]! - mx
    const dy = q[i + 1]! - my
    sxx += dx * dx
    sxy += dx * dy
    syy += dy * dy
  }
  const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy)
  return [mx, my, Math.cos(angle), Math.sin(angle)]
}

function findCorners(
  q: Float64Array,
  count: number,
  spacing: number,
  scratch: TraceScratch,
): Corner[] {
  const window = Math.min(CORNER_WINDOW, (count * spacing) / 8)
  const reach = Math.max(2, Math.round(window / spacing))
  const half = Math.max(1, Math.round(reach / 2))
  if (count < 4 * reach) return []
  const turn = scratch.work.subarray(2 * count, 3 * count)
  for (let i = 0; i < count; i++) turn[i] = turnAt(q, count, i, reach, TAN_CORNER_SQ)
  const corners: number[] = []
  for (let i = 0; i < count; i++) {
    const ti = turn[i]!
    if (ti < CORNER_ANGLE) continue
    let peak = true
    for (let k = 1; k <= reach; k++) {
      if (
        turn[i + k < count ? i + k : i + k - count]! > ti ||
        turn[i >= k ? i - k : i - k + count]! >= ti
      ) {
        peak = false
        break
      }
    }
    if (peak && turnAt(q, count, i, half, 0) >= CORNER_SHARPNESS * ti) corners.push(i)
  }
  if (!corners.length) return []
  const skip = Math.max(1, Math.round(CORNER_TRIM / spacing))
  return corners.map((i, index) => {
    const previous = corners[mod(index - 1, corners.length)]!
    const following = corners[(index + 1) % corners.length]!
    const room = (a: number, b: number): number =>
      corners.length === 1 ? count : mod(b - a, count)
    const before = Math.min(reach + skip, Math.floor(room(previous, i) / 2)) - skip
    const after = Math.min(reach + skip, Math.floor(room(i, following) / 2)) - skip
    let x = q[2 * i]!
    let y = q[2 * i + 1]!
    if (before >= 2 && after >= 2) {
      const a = fitLine(q, count, i - skip, before, -1)
      const b = fitLine(q, count, i + skip, after, 1)
      const det = a[2] * b[3] - a[3] * b[2]
      if (Math.abs(det) > 0.2) {
        const t = ((b[0] - a[0]) * b[3] - (b[1] - a[1]) * b[2]) / det
        const px = a[0] + a[2] * t
        const py = a[1] + a[3] * t
        if (Math.hypot(px - x, py - y) <= CORNER_REACH) {
          x = px
          y = py
        }
      }
    }
    return { index: i, x, y }
  })
}

function toPoly(q: Float64Array, qo: number, p: Float64Array, po: number): void {
  const x0 = q[qo]!
  const y0 = q[qo + 1]!
  const bx = 2 * (q[qo + 2]! - x0)
  const by = 2 * (q[qo + 3]! - y0)
  p[po] = x0
  p[po + 1] = y0
  p[po + 2] = bx
  p[po + 3] = by
  p[po + 4] = q[qo + 4]! - x0 - bx
  p[po + 5] = q[qo + 5]! - y0 - by
}

function nearQuadraticSq(
  px: number,
  py: number,
  poly: Float64Array,
  o: number,
  guess: number,
  cutoffSq: number,
): number {
  const dx0 = poly[o]! - px
  const dy0 = poly[o + 1]! - py
  const bx = poly[o + 2]!
  const by = poly[o + 3]!
  const ax = poly[o + 4]!
  const ay = poly[o + 5]!
  let t = guess < 0 ? 0 : guess > 1 ? 1 : guess
  for (let k = 0; k < 3; k++) {
    const ex = (ax * t + bx) * t + dx0
    const ey = (ay * t + by) * t + dy0
    const dSq = ex * ex + ey * ey
    if (dSq <= cutoffSq) return dSq
    const dx = 2 * ax * t + bx
    const dy = 2 * ay * t + by
    const slope = dx * dx + dy * dy + 2 * (ex * ax + ey * ay)
    if (!(slope > 1e-12)) return dSq
    let next = t - (ex * dx + ey * dy) / slope
    next = next < 0 ? 0 : next > 1 ? 1 : next
    if (next === t) return dSq
    t = next
  }
  const ex = (ax * t + bx) * t + dx0
  const ey = (ay * t + by) * t + dy0
  return ex * ex + ey * ey
}

function addEntry(
  matrix: Float64Array,
  stride: number,
  n: number,
  i: number,
  j: number,
  v: number,
): void {
  const a = i < j ? i : j
  const b = i < j ? j : i
  if (b < n) matrix[(b - a) * stride + a]! += v
  else if (b === n) matrix[a === n ? 5 * stride : 3 * stride + a]! += v
  else matrix[a >= n ? 5 * stride + (a - n + 1) : 4 * stride + a]! += v
}

function addTriad(
  matrix: Float64Array,
  stride: number,
  n: number,
  i0: number,
  i1: number,
  i2: number,
  w0: number,
  w1: number,
  w2: number,
  scale: number,
): void {
  addEntry(matrix, stride, n, i1, i1, scale * w1 * w1)
  if (w0) {
    addEntry(matrix, stride, n, i0, i0, scale * w0 * w0)
    addEntry(matrix, stride, n, i0, i1, scale * w0 * w1)
    if (w2) addEntry(matrix, stride, n, i0, i2, scale * w0 * w2)
  }
  if (w2) {
    addEntry(matrix, stride, n, i2, i2, scale * w2 * w2)
    addEntry(matrix, stride, n, i1, i2, scale * w1 * w2)
  }
}

function fitSpline(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  knots: Float64Array,
  first: SpanEnd,
  last: SpanEnd,
  scratch: TraceScratch,
): Float64Array {
  const m = knots.length - 1
  const periodic = first === null
  const n = periodic ? m - 2 : m
  const stride = m + 2
  const bOff = 5 * stride
  const matLen = periodic ? bOff + 3 : 3 * stride
  const rhsLen = (periodic ? 4 : 2) * stride
  const matrix = (scratch.matrix = grow(scratch.matrix, matLen))
  const rhs = (scratch.rhs = grow(scratch.rhs, rhsLen))
  const ratio = (scratch.ratio = grow(scratch.ratio, m + 1))
  matrix.fill(0, 0, matLen)
  rhs.fill(0, 0, 2 * stride)

  for (let k = 0; k <= m; k++) {
    const idx = k < m ? k : m - 1
    const here = knots[idx + 1]! - knots[idx]!
    const before = k > 0 ? knots[k]! - knots[k - 1]! : periodic ? knots[m]! - knots[m - 1]! : 0
    const after = k < m ? here : periodic ? knots[1]! - knots[0]! : 0
    ratio[k] = after / (before + after || 1)
  }

  let piece = 0
  let k0 = knots[0]!
  let invSpan = 1 / (knots[1]! - k0)
  for (let i = 0; i < uLen; i++) {
    const ui = u[i]!
    while (piece < m - 1 && ui >= knots[piece + 1]!) {
      piece++
      k0 = knots[piece]!
      invSpan = 1 / (knots[piece + 1]! - k0)
    }
    let s = (ui - k0) * invSpan
    s = s < 0 ? 0 : s > 1 ? 1 : s
    const u0 = 1 - s
    const b0 = u0 * u0
    const b1 = 2 * s * u0
    const b2 = s * s
    let x = data[2 * i]!
    let y = data[2 * i + 1]!
    const r0 = ratio[piece]!
    const r1 = ratio[piece + 1]!
    const hasPrev = periodic || piece > 0
    const hasNext = periodic || piece < m - 1
    let wPrev = 0
    let wCurr = b1
    let wNext = 0
    if (!hasPrev) {
      x -= b0 * first[0]
      y -= b0 * first[1]
    } else {
      wPrev = b0 * r0
      wCurr += b0 * (1 - r0)
    }
    if (!hasNext) {
      x -= b2 * last![0]
      y -= b2 * last![1]
    } else {
      wCurr += b2 * r1
      wNext = b2 * (1 - r1)
    }
    rhs[piece]! += wCurr * x
    rhs[stride + piece]! += wCurr * y
    const prev = piece > 0 ? piece - 1 : m - 1
    const next = piece + 1 < m ? piece + 1 : 0
    if (hasPrev) {
      rhs[prev]! += wPrev * x
      rhs[stride + prev]! += wPrev * y
    }
    if (hasNext) {
      rhs[next]! += wNext * x
      rhs[stride + next]! += wNext * y
    }
    addTriad(matrix, stride, n, prev, piece, next, wPrev, wCurr, wNext, 1)
  }

  if (m >= 3) {
    for (let k = periodic ? 0 : 1, to = periodic ? m : m - 1; k < to; k++) {
      addTriad(
        matrix,
        stride,
        n,
        k > 0 ? k - 1 : m - 1,
        k,
        k + 1 < m ? k + 1 : 0,
        1,
        -2,
        1,
        SMOOTHING,
      )
    }
  } else {
    for (let k = 0; k < m; k++) matrix[k]! += 1e-9
  }

  if (periodic) rhs.set(matrix.subarray(3 * stride, 5 * stride), 2 * stride)

  const d1 = stride
  const d2 = 2 * stride
  const uOff = 2 * stride
  const vOff = 3 * stride
  for (let k = 0; k < n; k++) {
    const piv = matrix[k]!
    if (Math.abs(piv) < 1e-14) {
      matrix[k] = matrix[d1 + k] = matrix[d2 + k] = 0
      continue
    }
    const inv = 1 / piv
    const a1 = matrix[d1 + k]!
    const a2 = matrix[d2 + k]!
    const l1 = a1 * inv
    const l2 = a2 * inv
    matrix[k] = inv
    matrix[d1 + k] = l1
    matrix[d2 + k] = l2
    matrix[k + 1]! -= l1 * a1
    matrix[d1 + k + 1]! -= l1 * a2
    matrix[k + 2]! -= l2 * a2
    for (let o = 0; o < rhsLen; o += stride) {
      const rk = rhs[o + k]!
      rhs[o + k + 1]! -= l1 * rk
      rhs[o + k + 2]! -= l2 * rk
    }
  }

  for (let k = n - 1; k >= 0; k--) {
    const inv = matrix[k]!
    const l1 = matrix[d1 + k]!
    const l2 = matrix[d2 + k]!
    for (let o = 0; o < rhsLen; o += stride) {
      rhs[o + k] = inv === 0 ? 0 : rhs[o + k]! * inv - l1 * rhs[o + k + 1]! - l2 * rhs[o + k + 2]!
    }
  }

  if (periodic) {
    let s00 = matrix[bOff]!,
      s01 = matrix[bOff + 1]!,
      s11 = matrix[bOff + 2]!
    for (let k = 0; k < n; k++) {
      const uo = matrix[3 * stride + k]!
      const vo = matrix[4 * stride + k]!
      s00 -= uo * rhs[uOff + k]!
      s01 -= uo * rhs[vOff + k]!
      s11 -= vo * rhs[vOff + k]!
    }
    const det = s00 * s11 - s01 * s01
    for (let axis = 0; axis < 2; axis++) {
      const aOff = axis * stride
      let r0 = rhs[aOff + n]!
      let r1 = rhs[aOff + n + 1]!
      for (let k = 0; k < n; k++) {
        r0 -= matrix[3 * stride + k]! * rhs[aOff + k]!
        r1 -= matrix[4 * stride + k]! * rhs[aOff + k]!
      }
      const xu = Math.abs(det) < 1e-24 ? 0 : (r0 * s11 - r1 * s01) / det
      const xv = Math.abs(det) < 1e-24 ? 0 : (s00 * r1 - s01 * r0) / det
      rhs[aOff + n] = xu
      rhs[aOff + n + 1] = xv
      for (let k = 0; k < n; k++) rhs[aOff + k]! -= xu * rhs[uOff + k]! + xv * rhs[vOff + k]!
    }
  }

  const quads = new Float64Array(m * 6)
  let sx = periodic ? ratio[0]! * rhs[m - 1]! + (1 - ratio[0]!) * rhs[0]! : first[0]
  let sy = periodic ? ratio[0]! * rhs[d1 + m - 1]! + (1 - ratio[0]!) * rhs[d1]! : first[1]
  for (let k = 0; k < m; k++) {
    const o = k * 6
    const next = k + 1 < m ? k + 1 : 0
    const rk1 = ratio[k + 1]!
    const ex = !periodic && k + 1 === m ? last![0] : rk1 * rhs[k]! + (1 - rk1) * rhs[next]!
    const ey =
      !periodic && k + 1 === m ? last![1] : rk1 * rhs[d1 + k]! + (1 - rk1) * rhs[d1 + next]!
    quads[o] = sx
    quads[o + 1] = sy
    quads[o + 2] = rhs[k]!
    quads[o + 3] = rhs[d1 + k]!
    quads[o + 4] = sx = ex
    quads[o + 5] = sy = ey
  }
  return quads
}

function evaluateSpan(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  knots: Float64Array,
  first: SpanEnd,
  last: SpanEnd,
  tolerance: number,
  canEarlySplit: boolean,
  scratch: TraceScratch,
): SpanFit {
  const periodic = first === null
  const m = knots.length - 1
  const quads = fitSpline(data, u, uLen, knots, first, last, scratch)
  const poly = (scratch.rhs = grow(scratch.rhs, m * 6))
  for (let k = 0; k < m; k++) toPoly(quads, k * 6, poly, k * 6)
  const error = new Float64Array(m)
  let piece = -1
  let worst = 0
  const halfTolSq = (tolerance * 0.5) ** 2
  const tolSq = tolerance * tolerance
  let k0 = 0,
    k1 = 0,
    invSpan = 0,
    splittable = false
  for (let i = 0; i < uLen; i++) {
    const ui = u[i]!
    while (piece < 0 || (piece < m - 1 && ui >= k1)) {
      piece++
      k0 = knots[piece]!
      k1 = knots[piece + 1]!
      invSpan = 1 / (k1 - k0)
      splittable = canEarlySplit && k1 - k0 >= 2 * MIN_PIECE
    }
    const px = data[2 * i]!
    const py = data[2 * i + 1]!
    const curErr = error[piece]!
    let dSq = nearQuadraticSq(px, py, poly, piece * 6, (ui - k0) * invSpan, curErr)
    if (dSq > curErr) {
      if (dSq > halfTolSq) {
        if (piece > 0 || periodic) {
          const prevSq = nearQuadraticSq(
            px,
            py,
            poly,
            (piece > 0 ? piece - 1 : m - 1) * 6,
            1,
            curErr,
          )
          if (prevSq < dSq) dSq = prevSq
        }
        if (dSq > curErr && (piece < m - 1 || periodic)) {
          const nextSq = nearQuadraticSq(
            px,
            py,
            poly,
            (piece + 1 < m ? piece + 1 : 0) * 6,
            0,
            curErr,
          )
          if (nextSq < dSq) dSq = nextSq
        }
      }
      if (dSq > curErr) {
        error[piece] = dSq
        if (splittable && dSq > tolSq && piece < m - 1) {
          while (i + 1 < uLen && u[i + 1]! < k1) i++
        }
      }
    }
  }
  for (let k = 0; k < m; k++) {
    const d = Math.sqrt(error[k]!)
    error[k] = d
    if (d > worst) worst = d
  }
  return { quads, error, worst }
}

function fitSpan(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  range: number,
  first: SpanEnd,
  last: SpanEnd,
  tolerance: number,
  scratch: TraceScratch,
): { quads: Float64Array; error: number } {
  const minimum = first === null ? 4 : 1
  const count = Math.max(minimum, Math.round(range / INITIAL_PIECE))
  let knots = Float64Array.from({ length: count + 1 }, (_, k) => (k * range) / count)
  let fitted = evaluateSpan(
    data,
    u,
    uLen,
    knots,
    first,
    last,
    tolerance,
    count * 2 <= MAX_PIECES,
    scratch,
  )
  for (let round = 0; round < 12 && fitted.worst > tolerance; round++) {
    const m = knots.length - 1
    const next = [knots[0]!]
    let split = false
    for (let k = 0; k < m; k++) {
      if (fitted.error[k]! > tolerance && knots[k + 1]! - knots[k]! >= 2 * MIN_PIECE) {
        next.push(0.5 * (knots[k]! + knots[k + 1]!))
        split = true
      }
      next.push(knots[k + 1]!)
    }
    if (!split || next.length - 1 > MAX_PIECES) break
    knots = Float64Array.from(next)
    fitted = evaluateSpan(
      data,
      u,
      uLen,
      knots,
      first,
      last,
      tolerance,
      round + 1 < 12 && (knots.length - 1) * 2 <= MAX_PIECES,
      scratch,
    )
  }

  const quads = fitted.quads
  let quadLen = quads.length
  const bounds = knots
  let boundLen = bounds.length
  const budget = Math.max(tolerance, fitted.worst)
  const budgetSq = budget * budget
  let worst = fitted.worst
  let low = 0
  const buf = (scratch.matrix = grow(scratch.matrix, 12))
  const candidate = buf.subarray(0, 6)
  const candPoly = buf.subarray(6, 12)
  for (let k = 0; k + 1 < quadLen / 6 && quadLen / 6 > minimum;) {
    const a = k * 6
    const b = a + 6
    const ax0 = quads[a]!
    const ay0 = quads[a + 1]!
    const bx1 = quads[b + 4]!
    const by1 = quads[b + 5]!
    const d1x = quads[a + 2]! - ax0
    const d1y = quads[a + 3]! - ay0
    const d2x = quads[b + 2]! - bx1
    const d2y = quads[b + 3]! - by1
    const rx = bx1 - ax0
    const ry = by1 - ay0
    const det = d1x * d2y - d1y * d2x
    const chord = Math.hypot(rx, ry)
    let ok = chord > 1e-9
    candidate[0] = ax0
    candidate[1] = ay0
    candidate[4] = bx1
    candidate[5] = by1
    let curved = false
    if (ok && Math.abs(det) > 1e-12) {
      const t = (rx * d2y - ry * d2x) / det
      const v = (rx * d1y - ry * d1x) / det
      if (t > 1e-6 && v > 1e-6) {
        const cx = ax0 + d1x * t
        const cy = ay0 + d1y * t
        candidate[2] = cx
        candidate[3] = cy
        curved = Math.hypot(cx - ax0, cy - ay0) + Math.hypot(cx - bx1, cy - by1) <= 3 * chord
      }
    }
    if (ok && !curved) {
      const l1 = Math.hypot(d1x, d1y)
      const l2 = Math.hypot(d2x, d2y)
      if (
        Math.abs(d1x * ry - d1y * rx) <= STRAIGHT * l1 * chord &&
        d1x * rx + d1y * ry > 0 &&
        Math.abs(d2x * ry - d2y * rx) <= STRAIGHT * l2 * chord &&
        d2x * rx + d2y * ry < 0
      ) {
        candidate[2] = 0.5 * (ax0 + bx1)
        candidate[3] = 0.5 * (ay0 + by1)
      } else ok = false
    }
    let error = 0
    if (ok) {
      toPoly(candidate, 0, candPoly, 0)
      const b0 = bounds[k]!
      const b2 = bounds[k + 2]!
      while (low < uLen && u[low]! < b0) low++
      let high = low
      while (high < uLen && u[high]! < b2) high++
      let errorSq = 0
      const invSpan = 1 / (b2 - b0)
      const len = high - low
      const mid = len >> 1
      for (let step = 0; step < len; step++) {
        const i = low + (step === 0 ? mid : step <= mid ? step - 1 : step)
        const dSq = nearQuadraticSq(
          data[2 * i]!,
          data[2 * i + 1]!,
          candPoly,
          0,
          (u[i]! - b0) * invSpan,
          errorSq,
        )
        if (dSq > errorSq) {
          errorSq = dSq
          if (errorSq > budgetSq) break
        }
      }
      error = Math.sqrt(errorSq)
    }
    if (ok && error <= budget) {
      quads.set(candidate, a)
      quads.copyWithin(a + 6, a + 12, quadLen)
      quadLen -= 6
      bounds.copyWithin(k + 1, k + 2, boundLen)
      boundLen--
      if (error > worst) worst = error
    } else k++
  }
  return { quads: quads.subarray(0, quadLen), error: worst }
}

export function fitClosedPolyline(
  points: ArrayLike<number>,
  tolerance: number,
  scratch: TraceScratch,
): FittedOutline | null {
  if (points.length < 6) return null
  const { samples: q, count, length, spacing } = resampleClosed(points, scratch)
  if (!(length > 1e-6)) return null
  const corners = findCorners(q, count, spacing, scratch)
  let quadratics: Float64Array
  let maxError = 0
  if (!corners.length) {
    const u = scratch.work.subarray(2 * count, 3 * count)
    for (let i = 0; i < count; i++) u[i] = i * spacing
    const fitted = fitSpan(q, u, count, length, null, null, tolerance, scratch)
    maxError = fitted.error
    quadratics = Float64Array.from(fitted.quads)
  } else {
    const trim = Math.max(1, Math.round(CORNER_TRIM / spacing))
    const pieces: number[] = []
    const uBuf = scratch.work.subarray(2 * count, 3 * count)
    const dataBuf = scratch.work.subarray(3 * count, 5 * count)
    for (let c = 0; c < corners.length; c++) {
      const from = corners[c]!
      const to = corners[(c + 1) % corners.length]!
      const steps = corners.length === 1 ? count : mod(to.index - from.index, count)
      const range = steps * spacing
      const spanLen = steps - 2 * trim + 1
      if (spanLen < 2) {
        pieces.push(from.x, from.y, (from.x + to.x) / 2, (from.y + to.y) / 2, to.x, to.y)
      } else {
        for (let idx = 0, k = trim; idx < spanLen; idx++, k++) {
          const i = (from.index + k) % count
          dataBuf[2 * idx] = q[2 * i]!
          dataBuf[2 * idx + 1] = q[2 * i + 1]!
          uBuf[idx] = k * spacing
        }
        const fitted = fitSpan(
          dataBuf,
          uBuf,
          spanLen,
          range,
          [from.x, from.y],
          [to.x, to.y],
          tolerance,
          scratch,
        )
        if (fitted.error > maxError) maxError = fitted.error
        for (const q of fitted.quads) pieces.push(q)
      }
    }
    quadratics = Float64Array.from(pieces)
  }
  for (let i = 0, n = quadratics.length; i < n; i += 6) {
    const prev = (i || n) - 6
    quadratics[i] = quadratics[prev + 4]!
    quadratics[i + 1] = quadratics[prev + 5]!
  }
  return { quadratics, maxError }
}
