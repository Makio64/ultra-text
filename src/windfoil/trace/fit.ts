// Outline tracer: curve fitter, a closed polyline to few quadratic Béziers.
import type { FittedOutline, TraceScratch } from './types.js'

const MERGE_STRAIGHT = Math.sin((5 * Math.PI) / 180)
const CORNER_ANGLE = (45 * Math.PI) / 180
const CORNER_WINDOW = 3
const CORNER_SHARPNESS = 0.72
const CORNER_TRIM = 1
const CORNER_REACH = 1.5
const STEP = 0.5
const INITIAL_PIECE = 32
const MIN_PIECE = 1
const MAX_PIECES = 512
const SMOOTHING = 1e-4
const MERGE_STRAIGHT_SQ = MERGE_STRAIGHT * MERGE_STRAIGHT
const CORNER_REACH_SQ = CORNER_REACH * CORNER_REACH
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

const wrap = (i: number, n: number): number => (i < 0 ? i + n : i >= n ? i - n : i)
const grow = (buf: Float64Array, need: number): Float64Array =>
  buf.length < need ? new Float64Array(Math.max(buf.length * 2, need)) : buf
const growKeep = (buf: Float64Array, len: number, need: number): Float64Array => {
  if (buf.length >= need) return buf
  const out = new Float64Array(Math.max(buf.length * 2, need, 256))
  if (len > 0) out.set(buf.subarray(0, len))
  return out
}

function copyQuad(dst: Float64Array, dOff: number, src: Float64Array, sOff: number): void {
  dst[dOff] = src[sOff]!
  dst[dOff + 1] = src[sOff + 1]!
  dst[dOff + 2] = src[sOff + 2]!
  dst[dOff + 3] = src[sOff + 3]!
  dst[dOff + 4] = src[sOff + 4]!
  dst[dOff + 5] = src[sOff + 5]!
}

function emitSeg(
  out: Float64Array,
  at: number,
  fx: number,
  fy: number,
  lx: number,
  ly: number,
): number {
  out[at] = fx
  out[at + 1] = fy
  out[at + 2] = 0.5 * (fx + lx)
  out[at + 3] = 0.5 * (fy + ly)
  out[at + 4] = lx
  out[at + 5] = ly
  return at + 6
}

function emitRange(
  pts: ArrayLike<number>,
  n: number,
  lens: Float64Array,
  s0: number,
  s1: number,
  len: number,
  count: number,
  out: Float64Array,
  at: number,
  uAll: Float64Array | null,
  cumBase: number,
): number {
  const sp = len / count
  let seg = s0
  let cum = 0
  for (let k = 0; k < count; k++) {
    const tgt = k * sp
    while (seg < s1 && cum + lens[seg]! <= tgt) cum += lens[seg++]!
    const l = lens[seg]!
    const t = l > 0 ? (tgt - cum) / l : 0
    const s = seg * 2
    const j = seg + 1 < n ? s + 2 : 0
    const x0 = pts[s]!
    const y0 = pts[s + 1]!
    const d = at * 2
    out[d] = x0 + (pts[j]! - x0) * t
    out[d + 1] = y0 + (pts[j + 1]! - y0) * t
    if (uAll) uAll[at] = cumBase + tgt
    at++
  }
  return at
}

/** Resamples a closed polyline at uniform arc-length steps (`STEP`) for corner detection and fitting. */
function resampleClosed(
  pts: ArrayLike<number>,
  n: number,
  scratch: TraceScratch,
): {
  samples: Float64Array
  uAll: Float64Array | null
  count: number
  length: number
  spacing: number
} {
  const lens = (scratch.matrix = grow(scratch.matrix, n + 1))
  let length = 0
  let excess = 0
  for (let i = 0, p = 0; i < n; i++, p += 2) {
    const j = i + 1 < n ? p + 2 : 0
    const dx = pts[j]! - pts[p]!
    const dy = pts[j + 1]! - pts[p + 1]!
    const l = dx === 0 ? Math.abs(dy) : dy === 0 ? Math.abs(dx) : Math.sqrt(dx * dx + dy * dy)
    lens[i] = l
    length += l
    if (l > 20) excess += l - 14
  }
  if (!(length > 1e-6)) {
    return { samples: scratch.work, uAll: null, count: 0, length, spacing: STEP }
  }
  if (excess <= 24 || length <= 48) {
    const count = Math.max(8, Math.round(length / STEP))
    const out = (scratch.work = grow(scratch.work, count * 5))
    emitRange(pts, n, lens, 0, n - 1, length, count, out, 0, null, 0)
    return { samples: out, uAll: null, count, length, spacing: length / count }
  }
  // Keep 0.5px uniform spacing across curved runs and 5px caps of >20px straight edges.
  let count = 0
  for (let i = 0; i < n;) {
    const l = lens[i]!
    if (l > 20) {
      count += 20 + Math.max(0, Math.floor((l - 10) / 12))
      i++
    } else {
      let run = l
      i++
      while (i < n && lens[i]! <= 20) run += lens[i++]!
      count += Math.max(1, Math.round(run / STEP))
    }
  }
  const buf = (scratch.work = grow(scratch.work, count * 6))
  const uAll = buf.subarray(5 * count, 6 * count)
  let at = 0
  let cum = 0
  for (let i = 0; i < n;) {
    const l = lens[i]!
    if (l > 20) {
      const s = i * 2
      const j = i + 1 < n ? s + 2 : 0
      const x0 = pts[s]!
      const y0 = pts[s + 1]!
      const dx = pts[j]! - x0
      const dy = pts[j + 1]! - y0
      const invL = 1 / l
      const midSpan = l - 10
      const midCount = Math.max(0, Math.floor(midSpan / 12))
      const total = 20 + midCount
      for (let s = 0; s < total; s++) {
        const ds =
          s <= 10
            ? s * 0.5
            : s <= 10 + midCount
              ? 5 + (midSpan * (s - 10)) / (midCount + 1)
              : l - (total - s) * 0.5
        const t = ds * invL
        buf[at * 2] = x0 + dx * t
        buf[at * 2 + 1] = y0 + dy * t
        uAll[at++] = cum + ds
      }
      cum += l
      i++
    } else {
      const r0 = i
      let run = l
      i++
      while (i < n && lens[i]! <= 20) run += lens[i++]!
      at = emitRange(
        pts,
        n,
        lens,
        r0,
        i - 1,
        run,
        Math.max(1, Math.round(run / STEP)),
        buf,
        at,
        uAll,
        cum,
      )
      cum += run
    }
  }
  return { samples: buf, uAll, count, length, spacing: STEP }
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
  const c = i * 2
  const cx = q[c]!
  const cy = q[c + 1]!
  const ux = cx - q[a]!
  const uy = cy - q[a + 1]!
  const vx = q[b]! - cx
  const vy = q[b + 1]! - cy
  const dot = ux * vx + uy * vy
  const cross = ux * vy - uy * vx
  return dot > 0 && cross * cross <= minTanSq * dot * dot ? 0 : Math.abs(Math.atan2(cross, dot))
}

function fitLineInto(
  q: Float64Array,
  count: number,
  start: number,
  steps: number,
  dir: number,
  out: Float64Array,
  off: number,
): void {
  const s0 = wrap(start, count) * 2
  const bx = q[s0]!
  const by = q[s0 + 1]!
  let sx = 0
  let sy = 0
  let sxx = 0
  let sxy = 0
  let syy = 0
  for (let k = 1; k <= steps; k++) {
    const i = wrap(start + dir * k, count) * 2
    const dx = q[i]! - bx
    const dy = q[i + 1]! - by
    sx += dx
    sy += dy
    sxx += dx * dx
    sxy += dx * dy
    syy += dy * dy
  }
  const invN = 1 / (steps + 1)
  const mx = sx * invN
  const my = sy * invN
  const ang = 0.5 * Math.atan2(2 * (sxy - sx * my), sxx - sx * mx - (syy - sy * my))
  out[off] = bx + mx
  out[off + 1] = by + my
  out[off + 2] = Math.cos(ang)
  out[off + 3] = Math.sin(ang)
}

function findCorners(
  q: Float64Array,
  count: number,
  length: number,
  spacing: number,
  scratch: TraceScratch,
): Corner[] {
  const reach = Math.max(2, Math.round(Math.min(CORNER_WINDOW, length / 8) / spacing))
  const half = Math.min(reach - 1, Math.max(1, Math.round(reach / 2)) + 1)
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
  const acuteSkip = Math.max(skip, Math.round(2.5 / spacing))
  const acuteReach = Math.max(reach, Math.round(4 / spacing))
  const cCount = corners.length
  const lb = (scratch.ratio = grow(scratch.ratio, 8))
  const out = new Array<Corner>(cCount)
  for (let index = 0; index < cCount; index++) {
    const i = corners[index]!
    const ti = turn[i]!
    const ultra = ti > 2.65
    const cSkip = ultra ? acuteSkip : skip
    const cReach = ultra ? acuteReach : reach
    const prev = corners[index > 0 ? index - 1 : cCount - 1]!
    const next = corners[index + 1 < cCount ? index + 1 : 0]!
    const rPrev = cCount === 1 ? count : i >= prev ? i - prev : i - prev + count
    const rNext = cCount === 1 ? count : next >= i ? next - i : next - i + count
    const before = Math.min(cReach + cSkip, rPrev >> 1) - cSkip
    const after = Math.min(cReach + cSkip, rNext >> 1) - cSkip
    let x = q[2 * i]!
    let y = q[2 * i + 1]!
    if (before >= 2 && after >= 2) {
      fitLineInto(q, count, i - cSkip, before, -1, lb, 0)
      fitLineInto(q, count, i + cSkip, after, 1, lb, 4)
      const adx = lb[2]!
      const ady = lb[3]!
      const bdx = lb[6]!
      const bdy = lb[7]!
      const det = adx * bdy - ady * bdx
      if (Math.abs(det) > 0.2) {
        const t = ((lb[4]! - lb[0]!) * bdy - (lb[5]! - lb[1]!) * bdx) / det
        const dx = lb[0]! + adx * t - x
        const dy = lb[1]! + ady * t - y
        const d2 = dx * dx + dy * dy
        if (d2 <= (ultra ? 6.25 : CORNER_REACH_SQ)) {
          const maxR = ultra ? 2.2 : ti > 2.44 ? CORNER_REACH : 0.75
          const sc = d2 <= maxR * maxR ? 1 : maxR / Math.sqrt(d2)
          x += dx * sc
          y += dy * sc
        }
      }
    }
    out[index] = { index: i, x, y }
  }
  return out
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

function refineNearSq(
  dx0: number,
  dy0: number,
  bx: number,
  by: number,
  ax: number,
  ay: number,
  t: number,
  ex: number,
  ey: number,
  dSq: number,
  cutoffSq: number,
): number {
  for (let k = 0; k < 3; k++) {
    const dx = 2 * ax * t + bx
    const dy = 2 * ay * t + by
    const slope = dx * dx + dy * dy + 2 * (ex * ax + ey * ay)
    if (!(slope > 1e-12)) return dSq
    let next = t - (ex * dx + ey * dy) / slope
    next = next < 0 ? 0 : next > 1 ? 1 : next
    if (Math.abs(next - t) < 1e-4) return dSq
    t = next
    ex = (ax * t + bx) * t + dx0
    ey = (ay * t + by) * t + dy0
    dSq = ex * ex + ey * ey
    if (dSq <= cutoffSq) return dSq
  }
  return dSq
}

function neighborQuadSq(
  px: number,
  py: number,
  pad: number,
  quads: Float64Array,
  qOff: number,
  poly: Float64Array,
  poOff: number,
  guess: number,
  skipSq: number,
): number {
  const q0x = quads[qOff]!
  const qcx = quads[qOff + 2]!
  const q1x = quads[qOff + 4]!
  const q0y = quads[qOff + 1]!
  const qcy = quads[qOff + 3]!
  const q1y = quads[qOff + 5]!
  if (
    px < Math.min(q0x, qcx, q1x) - pad ||
    px > Math.max(q0x, qcx, q1x) + pad ||
    py < Math.min(q0y, qcy, q1y) - pad ||
    py > Math.max(q0y, qcy, q1y) + pad
  ) {
    return Infinity
  }
  const dx0 = poly[poOff]! - px
  const dy0 = poly[poOff + 1]! - py
  const bx = poly[poOff + 2]!
  const by = poly[poOff + 3]!
  const ax = poly[poOff + 4]!
  const ay = poly[poOff + 5]!
  const ex = (ax * guess + bx) * guess + dx0
  const ey = (ay * guess + by) * guess + dy0
  const dSq = ex * ex + ey * ey
  return dSq <= skipSq ? dSq : refineNearSq(dx0, dy0, bx, by, ax, ay, guess, ex, ey, dSq, skipSq)
}

function segDistSq(px: number, py: number, sdx: number, sdy: number, invLenSq: number): number {
  let t = invLenSq > 0 ? (px * sdx + py * sdy) * invLenSq : 0
  t = t < 0 ? 0 : t > 1 ? 1 : t
  const ex = px - t * sdx
  const ey = py - t * sdy
  return ex * ex + ey * ey
}

function addEntry(mat: Float64Array, st: number, n: number, i: number, j: number, v: number): void {
  const a = i < j ? i : j
  const b = i < j ? j : i
  if (b < n) mat[(b - a) * st + a]! += v
  else if (b === n) mat[a === n ? 5 * st : 3 * st + a]! += v
  else mat[a >= n ? 5 * st + (a - n + 1) : 4 * st + a]! += v
}

function addTriad(
  mat: Float64Array,
  st: number,
  n: number,
  i0: number,
  i1: number,
  i2: number,
  s: number,
): void {
  addEntry(mat, st, n, i0, i0, s)
  addEntry(mat, st, n, i1, i1, 4 * s)
  addEntry(mat, st, n, i2, i2, s)
  addEntry(mat, st, n, i0, i1, -2 * s)
  addEntry(mat, st, n, i1, i2, -2 * s)
  addEntry(mat, st, n, i0, i2, s)
}

function fitSpline(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  knots: Float64Array,
  m: number,
  first: SpanEnd,
  last: SpanEnd,
  sc: TraceScratch,
): Float64Array {
  const closed = first === null
  const n = closed ? m - 2 : m
  const st = m + 2
  const d1 = st
  const d2 = 2 * st
  const bOff = 5 * st
  const matLen = closed ? bOff + 3 : 3 * st
  const rhsLen = (closed ? 4 : 2) * st
  const mat = (sc.matrix = grow(sc.matrix, matLen))
  const rhs = (sc.rhs = grow(sc.rhs, rhsLen))
  const ratio = (sc.ratio = grow(sc.ratio, m + 1))
  mat.fill(0, 0, matLen)
  rhs.fill(0, 0, 2 * st)

  for (let k = 0; k <= m; k++) {
    const idx = k < m ? k : m - 1
    const here = knots[idx + 1]! - knots[idx]!
    const before = k > 0 ? knots[k]! - knots[k - 1]! : closed ? knots[m]! - knots[m - 1]! : 0
    const after = k < m ? here : closed ? knots[1]! - knots[0]! : 0
    ratio[k] = after / (before + after || 1)
  }

  const fxEnd = first ? first[0] : 0
  const fyEnd = first ? first[1] : 0
  const lxEnd = last ? last[0] : 0
  const lyEnd = last ? last[1] : 0
  for (let p = 0, i = 0; p < m; p++) {
    const k0 = knots[p]!
    const k1 = knots[p + 1]!
    const inv = 1 / (k1 - k0)
    const hasP = closed || p > 0
    const hasN = closed || p < m - 1
    const r0 = hasP ? ratio[p]! : 0
    const omR1 = hasN ? 1 - ratio[p + 1]! : 0
    const fxW = hasP ? 0 : fxEnd
    const fyW = hasP ? 0 : fyEnd
    const lxW = hasN ? 0 : lxEnd
    const lyW = hasN ? 0 : lyEnd
    let rxP = 0
    let ryP = 0
    let rxC = 0
    let ryC = 0
    let rxN = 0
    let ryN = 0
    let mPP = 0
    let mPC = 0
    let mPN = 0
    let mCC = 0
    let mCN = 0
    let mNN = 0
    const start = i
    for (let d = i * 2; i < uLen; i++, d += 2) {
      const ui = u[i]!
      if (p < m - 1 && ui >= k1) break
      let s = (ui - k0) * inv
      s = s < 0 ? 0 : s > 1 ? 1 : s
      const u0 = 1 - s
      const b0 = u0 * u0
      const b2 = s * s
      const x = data[d]! - b0 * fxW - b2 * lxW
      const y = data[d + 1]! - b0 * fyW - b2 * lyW
      const wP = b0 * r0
      const wN = b2 * omR1
      const wC = 1 - wP - wN - (hasP ? 0 : b0) - (hasN ? 0 : b2)
      rxP += wP * x
      ryP += wP * y
      rxC += wC * x
      ryC += wC * y
      rxN += wN * x
      ryN += wN * y
      mPP += wP * wP
      mPC += wP * wC
      mPN += wP * wN
      mCC += wC * wC
      mCN += wC * wN
      mNN += wN * wN
    }
    if (i === start) continue
    rhs[p]! += rxC
    rhs[st + p]! += ryC
    addEntry(mat, st, n, p, p, mCC)
    const prev = p > 0 ? p - 1 : m - 1
    const next = p + 1 < m ? p + 1 : 0
    if (hasP) {
      rhs[prev]! += rxP
      rhs[st + prev]! += ryP
      addEntry(mat, st, n, prev, prev, mPP)
      addEntry(mat, st, n, prev, p, mPC)
      if (hasN) addEntry(mat, st, n, prev, next, mPN)
    }
    if (hasN) {
      rhs[next]! += rxN
      rhs[st + next]! += ryN
      addEntry(mat, st, n, next, next, mNN)
      addEntry(mat, st, n, p, next, mCN)
    }
  }

  if (m >= 3) {
    for (let k = closed ? 0 : 1, to = closed ? m : m - 1; k < to; k++) {
      addTriad(mat, st, n, k > 0 ? k - 1 : m - 1, k, k + 1 < m ? k + 1 : 0, SMOOTHING)
    }
  } else if (m === 1 && !closed && !(mat[0]! > 1e-12)) {
    rhs[0] = 0.5 * (fxEnd + lxEnd)
    rhs[d1] = 0.5 * (fyEnd + lyEnd)
    mat[0] = 1
  } else {
    for (let k = 0; k < m; k++) mat[k]! += 1e-9
  }

  if (closed) rhs.set(mat.subarray(3 * st, 5 * st), 2 * st)

  const uOff = 2 * st
  const vOff = 3 * st
  for (let k = 0; k < n; k++) {
    const piv = mat[k]!
    if (Math.abs(piv) < 1e-14) {
      mat[k] = mat[d1 + k] = mat[d2 + k] = 0
      continue
    }
    const inv = 1 / piv
    const a1 = mat[d1 + k]!
    const a2 = mat[d2 + k]!
    const l1 = (mat[d1 + k] = a1 * inv)
    const l2 = (mat[d2 + k] = a2 * inv)
    mat[k] = inv
    mat[k + 1]! -= l1 * a1
    mat[d1 + k + 1]! -= l1 * a2
    mat[k + 2]! -= l2 * a2
    for (let o = 0; o < rhsLen; o += st) {
      const rk = rhs[o + k]!
      rhs[o + k + 1]! -= l1 * rk
      rhs[o + k + 2]! -= l2 * rk
    }
  }

  for (let k = n - 1; k >= 0; k--) {
    const inv = mat[k]!
    const l1 = mat[d1 + k]!
    const l2 = mat[d2 + k]!
    for (let o = 0; o < rhsLen; o += st) {
      rhs[o + k] = inv === 0 ? 0 : rhs[o + k]! * inv - l1 * rhs[o + k + 1]! - l2 * rhs[o + k + 2]!
    }
  }

  if (closed) {
    let s00 = mat[bOff]!
    let s01 = mat[bOff + 1]!
    let s11 = mat[bOff + 2]!
    for (let k = 0; k < n; k++) {
      const uo = mat[3 * st + k]!
      const vo = mat[4 * st + k]!
      s00 -= uo * rhs[uOff + k]!
      s01 -= uo * rhs[vOff + k]!
      s11 -= vo * rhs[vOff + k]!
    }
    const det = s00 * s11 - s01 * s01
    for (let axis = 0; axis < 2; axis++) {
      const aOff = axis * st
      let r0 = rhs[aOff + n]!
      let r1 = rhs[aOff + n + 1]!
      for (let k = 0; k < n; k++) {
        r0 -= mat[3 * st + k]! * rhs[aOff + k]!
        r1 -= mat[4 * st + k]! * rhs[aOff + k]!
      }
      const xu = Math.abs(det) < 1e-24 ? 0 : (r0 * s11 - r1 * s01) / det
      const xv = Math.abs(det) < 1e-24 ? 0 : (s00 * r1 - s01 * r0) / det
      rhs[aOff + n] = xu
      rhs[aOff + n + 1] = xv
      for (let k = 0; k < n; k++) rhs[aOff + k]! -= xu * rhs[uOff + k]! + xv * rhs[vOff + k]!
    }
  }

  const quads = (sc.quads = grow(sc.quads, m * 6))
  let sx = closed ? ratio[0]! * rhs[m - 1]! + (1 - ratio[0]!) * rhs[0]! : first[0]
  let sy = closed ? ratio[0]! * rhs[d1 + m - 1]! + (1 - ratio[0]!) * rhs[d1]! : first[1]
  for (let k = 0; k < m; k++) {
    const o = k * 6
    const next = k + 1 < m ? k + 1 : 0
    const rk1 = ratio[k + 1]!
    const ex = !closed && k + 1 === m ? last![0] : rk1 * rhs[k]! + (1 - rk1) * rhs[next]!
    const ey = !closed && k + 1 === m ? last![1] : rk1 * rhs[d1 + k]! + (1 - rk1) * rhs[d1 + next]!
    quads[o] = sx
    quads[o + 1] = sy
    quads[o + 2] = rhs[k]!
    quads[o + 3] = rhs[d1 + k]!
    quads[o + 4] = sx = ex
    quads[o + 5] = sy = ey
  }
  return quads.subarray(0, m * 6)
}

function evaluateSpan(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  knots: Float64Array,
  m: number,
  first: SpanEnd,
  last: SpanEnd,
  tol: number,
  canSplit: boolean,
  measErr: boolean,
  sc: TraceScratch,
): SpanFit {
  const closed = first === null
  const quads = fitSpline(data, u, uLen, knots, m, first, last, sc)
  const poly = (sc.rhs = grow(sc.rhs, m * 6))
  for (let k = 0; k < m; k++) toPoly(quads, k * 6, poly, k * 6)
  const err = (sc.error = grow(sc.error, m))
  err.fill(0, 0, m)
  let worst = 0
  let willSplit = false
  const halfTolSq = (tol * 0.5) ** 2
  const tolSq = tol * tol
  for (let p = 0, i = 0; p < m; p++) {
    const k0 = knots[p]!
    const k1 = knots[p + 1]!
    const splittable = canSplit && k1 - k0 >= 2 * MIN_PIECE
    if (willSplit && !splittable) {
      if (p < m - 1) {
        while (i < uLen && u[i]! < k1) i++
        continue
      }
      break
    }
    const inv = 1 / (k1 - k0)
    const cut = splittable && (willSplit || !measErr)
    const po = p * 6
    const x0 = poly[po]!
    const y0 = poly[po + 1]!
    const bx = poly[po + 2]!
    const by = poly[po + 3]!
    const ax = poly[po + 4]!
    const ay = poly[po + 5]!
    const hasP = p > 0 || closed
    const hasN = p < m - 1 || closed
    const prevOff = (p > 0 ? p - 1 : m - 1) * 6
    const nextOff = (p + 1 < m ? p + 1 : 0) * 6
    const limit = p < m - 1 ? k1 : Infinity
    let cur = 0
    let skip = cut ? tolSq : 0
    for (let d = i * 2; i < uLen; i++, d += 2) {
      const ui = u[i]!
      if (ui >= limit) break
      let t = (ui - k0) * inv
      t = t < 0 ? 0 : t > 1 ? 1 : t
      const dx0 = x0 - data[d]!
      const dy0 = y0 - data[d + 1]!
      const gx = (ax * t + bx) * t + dx0
      const gy = (ay * t + by) * t + dy0
      const gSq = gx * gx + gy * gy
      if (gSq <= skip) continue
      let dSq = refineNearSq(dx0, dy0, bx, by, ax, ay, t, gx, gy, gSq, skip)
      if (dSq > skip) {
        if (dSq > halfTolSq) {
          const px = x0 - dx0
          const py = y0 - dy0
          const pad = Math.sqrt(dSq)
          if (hasP && t < 0.35) {
            const pSq = neighborQuadSq(px, py, pad, quads, prevOff, poly, prevOff, 1, skip)
            if (pSq < dSq) dSq = pSq
          }
          if (dSq > skip && hasN && t > 0.65) {
            const nSq = neighborQuadSq(px, py, pad, quads, nextOff, poly, nextOff, 0, skip)
            if (nSq < dSq) dSq = nSq
          }
        }
        if (dSq > skip) {
          cur = skip = dSq
          if (splittable && dSq > tolSq) {
            willSplit = true
            if (p < m - 1) {
              i++
              while (i < uLen && u[i]! < limit) i++
              break
            }
            i = uLen
            break
          }
        }
      }
    }
    err[p] = cur
  }
  for (let k = 0; k < m; k++) {
    const d = Math.sqrt(err[k]!)
    err[k] = d
    if (d > worst) worst = d
  }
  return { quads, error: err, worst }
}

function tryMergePair(quads: Float64Array, a: number, b: number, out: Float64Array): number {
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
  const chordSq = rx * rx + ry * ry
  if (!(chordSq > 1e-18)) return 0
  const det = d1x * d2y - d1y * d2x
  out[0] = ax0
  out[1] = ay0
  out[4] = bx1
  out[5] = by1
  if (Math.abs(det) > 1e-12) {
    const t = (rx * d2y - ry * d2x) / det
    const v = (rx * d1y - ry * d1x) / det
    if (t > 1e-6 && v > 1e-6) {
      const cx = ax0 + d1x * t
      const cy = ay0 + d1y * t
      const aSq = (cx - ax0) ** 2 + (cy - ay0) ** 2
      const bSq = (cx - bx1) ** 2 + (cy - by1) ** 2
      const rem = 9 * chordSq - aSq - bSq
      if (rem >= 0 && 4 * aSq * bSq <= rem * rem) {
        out[2] = cx
        out[3] = cy
        return 1
      }
    }
  }
  if (
    d1x * rx + d1y * ry > 0 &&
    d2x * rx + d2y * ry < 0 &&
    (d1x * ry - d1y * rx) ** 2 <= MERGE_STRAIGHT_SQ * (d1x * d1x + d1y * d1y) * chordSq &&
    (d2x * ry - d2y * rx) ** 2 <= MERGE_STRAIGHT_SQ * (d2x * d2x + d2y * d2y) * chordSq
  ) {
    out[2] = 0.5 * (ax0 + bx1)
    out[3] = 0.5 * (ay0 + by1)
    return 2
  }
  return 0
}

function spanSliceErrorSq(
  data: Float64Array,
  u: Float64Array,
  from: number,
  to: number,
  uOrigin: number,
  invSpan: number,
  poly: Float64Array,
  budgetSq: number,
  errorSq: number,
): number {
  const c0x = poly[0]!
  const c0y = poly[1]!
  const cbx = poly[2]!
  const cby = poly[3]!
  const cax = poly[4]!
  const cay = poly[5]!
  const len = to - from
  const mid = len >> 1
  for (let step = 0; step < len; step++) {
    const i = from + (step === 0 ? mid : step <= mid ? step - 1 : step)
    let t = (u[i]! - uOrigin) * invSpan
    t = t < 0 ? 0 : t > 1 ? 1 : t
    const dx0 = c0x - data[2 * i]!
    const dy0 = c0y - data[2 * i + 1]!
    const ex = (cax * t + cbx) * t + dx0
    const ey = (cay * t + cby) * t + dy0
    const guessSq = ex * ex + ey * ey
    if (guessSq <= budgetSq) {
      if (guessSq > errorSq) errorSq = guessSq
      continue
    }
    const dSq = refineNearSq(dx0, dy0, cbx, cby, cax, cay, t, ex, ey, guessSq, budgetSq)
    if (dSq > errorSq) {
      errorSq = dSq
      if (errorSq > budgetSq) return errorSq
    }
  }
  return errorSq
}

function fitSpan(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  range: number,
  first: SpanEnd,
  last: SpanEnd,
  tol: number,
  measErr: boolean,
  sc: TraceScratch,
  mergeScale = 1,
): { quads: Float64Array; error: number } {
  const minP = first === null ? 4 : 1
  let m = Math.max(minP, Math.round(range / INITIAL_PIECE))
  if (range > 32 && uLen >= 8) {
    const step = Math.max(1, uLen >> 3)
    let turn = 0
    let ax = data[0]!
    let ay = data[1]!
    let pdx = 0
    let pdy = 0
    let pOk = false
    for (let i = step; i < uLen; i += step) {
      const idx = i + step >= uLen ? uLen - 1 : i
      const bx = data[2 * idx]!
      const by = data[2 * idx + 1]!
      const dx = bx - ax
      const dy = by - ay
      const lSq = dx * dx + dy * dy
      if (lSq > 1e-6) {
        const inv = 1 / Math.sqrt(lSq)
        const ndx = dx * inv
        const ndy = dy * inv
        if (pOk) turn += Math.sqrt(Math.max(0, 2 * (1 - (pdx * ndx + pdy * ndy))))
        pdx = ndx
        pdy = ndy
        pOk = true
      }
      ax = bx
      ay = by
      if (idx === uLen - 1) break
    }
    m = Math.max(m, Math.min(MAX_PIECES, Math.round(turn * 1.45)))
  }
  let knots = (sc.knots = grow(sc.knots, m + 1))
  for (let k = 0; k <= m; k++) knots[k] = (k * range) / m
  let fit: SpanFit
  for (let r = 0; ; r++) {
    fit = evaluateSpan(
      data,
      u,
      uLen,
      knots,
      m,
      first,
      last,
      tol,
      r < 12 && m * 2 <= MAX_PIECES,
      measErr,
      sc,
    )
    if (r === 12 || fit.worst <= tol) break
    const next = (sc.nextKnots = grow(sc.nextKnots, m * 2 + 1))
    let nLen = 0
    next[nLen++] = knots[0]!
    let split = false
    let u0 = 0
    for (let k = 0; k < m; k++) {
      const k0 = knots[k]!
      const k1 = knots[k + 1]!
      let u1 = u0
      if (k < m - 1) while (u1 < uLen && u[u1]! < k1) u1++
      else u1 = uLen
      if (fit.error[k]! > tol && k1 - k0 >= 2 * MIN_PIECE && u1 - u0 >= 3) {
        const mid = 0.5 * (k0 + k1)
        let left = 0
        for (let idx = u0; idx < u1 && u[idx]! < mid; idx++) left++
        if (left >= 2 && u1 - u0 - left >= 2) {
          next[nLen++] = mid
          split = true
        } else if (u1 - u0 >= 4) {
          const uMid = u[u0 + ((u1 - u0) >> 1)]!
          if (uMid - k0 >= MIN_PIECE && k1 - uMid >= MIN_PIECE) {
            next[nLen++] = uMid
            split = true
          }
        }
      }
      u0 = u1
      next[nLen++] = k1
    }
    const nextM = nLen - 1
    if (!split || nextM > MAX_PIECES) break
    sc.knots = next
    sc.nextKnots = knots
    knots = next
    m = nextM
  }

  const qd = fit.quads
  const nP = qd.length / 6
  const bd = knots
  const bSq = Math.max(tol * mergeScale, fit.worst) ** 2
  let worst = fit.worst
  let low = 0
  const work = (sc.matrix = grow(sc.matrix, 12))
  const cand = work.subarray(0, 6)
  const cPoly = work.subarray(6, 12)
  let wr = 0
  let rd = 1
  let live = nP
  for (; rd < nP && live > minP; rd++) {
    const wO = wr * 6
    const rO = rd * 6
    let merged = false
    const kind = tryMergePair(qd, wO, rO, cand)
    if (kind !== 0) {
      const b0 = bd[wr]!
      const b2 = bd[rd + 1]!
      while (low < uLen && u[low]! < b0) low++
      let hi = low
      while (hi < uLen && u[hi]! < b2) hi++
      const inv = 1 / (b2 - b0)
      toPoly(cand, 0, cPoly, 0)
      let eSq = spanSliceErrorSq(data, u, low, hi, b0, inv, cPoly, bSq, 0)
      if (eSq > bSq && kind === 1) {
        const sdx = cand[4]! - cand[0]!
        const sdy = cand[5]! - cand[1]!
        const sLSq = sdx * sdx + sdy * sdy
        const midI = (low + hi) >> 1
        if (
          segDistSq(
            data[2 * midI]! - cand[0]!,
            data[2 * midI + 1]! - cand[1]!,
            sdx,
            sdy,
            sLSq > 1e-18 ? 1 / sLSq : 0,
          ) <= bSq
        ) {
          cand[2] = 0.5 * (cand[0]! + cand[4]!)
          cand[3] = 0.5 * (cand[1]! + cand[5]!)
          toPoly(cand, 0, cPoly, 0)
          eSq = spanSliceErrorSq(data, u, low, hi, b0, inv, cPoly, bSq, 0)
        }
      }
      if (eSq <= bSq) {
        copyQuad(qd, wO, cand, 0)
        const err = Math.sqrt(eSq)
        if (err > worst) worst = err
        live--
        merged = true
      }
    }
    if (!merged) {
      wr++
      if (wr !== rd) {
        copyQuad(qd, wr * 6, qd, rO)
        bd[wr] = bd[rd]!
      }
    }
  }
  if (rd < nP) {
    const tail = nP - rd
    if (wr + 1 !== rd) {
      qd.copyWithin((wr + 1) * 6, rd * 6, nP * 6)
      bd.copyWithin(wr + 1, rd, nP)
    }
    wr += tail
  }
  let fP = wr + 1
  bd[fP] = bd[nP]!

  if (first === null && fP > minP && tryMergePair(qd, (fP - 1) * 6, 0, cand) !== 0) {
    toPoly(cand, 0, cPoly, 0)
    const s0 = bd[fP - 1]!
    const b1 = bd[1]!
    const inv = 1 / (range - s0 + b1)
    let hEnd = 0
    while (hEnd < uLen && u[hEnd]! < b1) hEnd++
    let t0 = uLen
    while (t0 > 0 && u[t0 - 1]! >= s0) t0--
    let eSq = spanSliceErrorSq(data, u, t0, uLen, s0, inv, cPoly, bSq, 0)
    if (eSq <= bSq) {
      eSq = spanSliceErrorSq(data, u, 0, hEnd, s0 - range, inv, cPoly, bSq, eSq)
      if (eSq <= bSq) {
        copyQuad(qd, 0, cand, 0)
        const err = Math.sqrt(eSq)
        if (err > worst) worst = err
        fP--
      }
    }
  }
  return { quads: qd.subarray(0, fP * 6), error: worst }
}

function fitClosedPolylineInternal(
  points: ArrayLike<number>,
  tol: number,
  sc: TraceScratch,
  measErr: boolean,
  own: boolean,
): FittedOutline | null {
  if (points.length < 6) return null
  const {
    samples: q,
    uAll,
    count,
    length,
    spacing: sp,
  } = resampleClosed(points, points.length >>> 1, sc)
  if (!(length > 1e-6)) return null
  const corners = findCorners(q, count, length, sp, sc)
  let quads: Float64Array
  let maxErr = 0
  const uBuf = sc.work.subarray(2 * count, 3 * count)
  const dBuf = sc.work.subarray(3 * count, 5 * count)
  if (!corners.length) {
    const st = count > 128 ? 2 : 1
    let src = q
    let fLen = count
    if (st > 1) {
      src = dBuf
      fLen = 0
      for (let i = 0, d = 0; i < count; i += 2, d += 2) {
        const qi = i * 2
        dBuf[d] = q[qi]!
        dBuf[d + 1] = q[qi + 1]!
        uBuf[fLen++] = uAll ? uAll[i]! : i * sp
      }
    } else if (uAll) {
      uBuf.set(uAll)
    } else {
      for (let i = 0; i < count; i++) uBuf[i] = i * sp
    }
    const fit = fitSpan(src, uBuf, fLen, length, null, null, tol, measErr, sc, st > 1 ? 1.02 : 1)
    maxErr = fit.error
    quads = own ? fit.quads.slice() : fit.quads
  } else {
    const trim = Math.max(1, Math.round(CORNER_TRIM / sp))
    let oq = sc.outQuads
    let oLen = 0
    for (let c = 0; c < corners.length; c++) {
      const from = corners[c]!
      const to = corners[wrap(c + 1, corners.length)]!
      const steps = corners.length === 1 ? count : wrap(to.index - from.index, count)
      let range = steps * sp
      if (uAll) {
        const r = corners.length === 1 ? length : uAll[to.index]! - uAll[from.index]!
        range = r >= 0 ? r : r + length
      }
      const sLen = steps - 2 * trim + 1
      const fx = from.x
      const fy = from.y
      const lx = to.x
      const ly = to.y
      let straight = sLen < 2
      if (!straight) {
        const sdx = lx - fx
        const sdy = ly - fy
        const sLSq = sdx * sdx + sdy * sdy
        if (sLSq > 1e-10 && Math.abs(sdx) + Math.abs(sdy) >= 1e-6) {
          const invLSq = 1 / sLSq
          const tolSq = tol * tol
          const midQ = ((from.index + trim + (sLen >> 1)) % count) * 2
          let mSq = segDistSq(q[midQ]! - fx, q[midQ + 1]! - fy, sdx, sdy, invLSq)
          if (mSq <= tolSq) {
            let qi0 = (from.index + trim) % count
            for (let idx = 0; idx < sLen; idx++) {
              const qi = qi0 * 2
              const dSq = segDistSq(q[qi]! - fx, q[qi + 1]! - fy, sdx, sdy, invLSq)
              if (dSq > mSq) {
                mSq = dSq
                if (mSq > tolSq) break
              }
              if (++qi0 === count) qi0 = 0
            }
          }
          if (mSq <= tolSq) {
            const err = Math.sqrt(mSq)
            if (err > maxErr) maxErr = err
            straight = true
          }
        }
      }
      if (straight) {
        oq = sc.outQuads = growKeep(oq, oLen, oLen + 6)
        oLen = emitSeg(oq, oLen, fx, fy, lx, ly)
        continue
      }
      const st = sLen > 80 ? 2 : 1
      const fromQ = from.index + trim
      const lastI = sLen - 1
      let fLen = 0
      const uFrom = uAll ? uAll[from.index]! : 0
      for (let idx = 0, d = 0; ;) {
        const qIdx = (fromQ + idx) % count
        const qi = qIdx * 2
        dBuf[d] = q[qi]!
        dBuf[d + 1] = q[qi + 1]!
        if (uAll) {
          let du = uAll[qIdx]! - uFrom
          if (du < 0) du += length
          uBuf[fLen++] = du
        } else {
          uBuf[fLen++] = (trim + idx) * sp
        }
        if (idx >= lastI) break
        d += 2
        idx += st
        if (idx > lastI) idx = lastI
      }
      const fit = fitSpan(
        dBuf,
        uBuf,
        fLen,
        range,
        [fx, fy],
        [lx, ly],
        tol,
        measErr,
        sc,
        st > 1 ? 1.02 : 1,
      )
      if (fit.error > maxErr) maxErr = fit.error
      const fq = fit.quads
      oq = sc.outQuads = growKeep(oq, oLen, oLen + fq.length)
      oq.set(fq, oLen)
      oLen += fq.length
    }
    const view = oq.subarray(0, oLen)
    quads = own ? view.slice() : view
  }
  for (let i = 0, n = quads.length; i < n; i += 6) {
    const prev = (i || n) - 6
    quads[i] = quads[prev + 4]!
    quads[i + 1] = quads[prev + 5]!
  }
  return { quadratics: quads, maxError: maxErr }
}

/** Zero-copy variant for `traceCoverage`; caller consumes `.quadratics` before mutating `scratch`. */
export function fitClosedPolylineScratch(
  points: ArrayLike<number>,
  tolerance: number,
  scratch: TraceScratch,
): FittedOutline | null {
  return fitClosedPolylineInternal(points, tolerance, scratch, false, false)
}

export function fitClosedPolyline(
  points: ArrayLike<number>,
  tolerance: number,
  scratch: TraceScratch,
  measureError = true,
): FittedOutline | null {
  return fitClosedPolylineInternal(points, tolerance, scratch, measureError, true)
}
