// Outline tracer: curve fitter, a closed polyline to few quadratic Béziers.
import type { TraceScratch } from './types.js'

const { abs, min, max, sqrt, round, atan2 } = Math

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

const EMPTY_F64: Float64Array = new Float64Array(0)

let cornerIndices = new Int32Array(64)
let cornerCoords: Float64Array = new Float64Array(128)

let rSamples: Float64Array = EMPTY_F64
let rCount = 0
let rLength = 0
let rSpacing = STEP

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v)
const wrap = (i: number, n: number): number => (i < 0 ? i + n : i >= n ? i - n : i)
const grow = (buf: Float64Array, need: number, keep = 0): Float64Array => {
  if (buf.length >= need) return buf
  const out = new Float64Array(max(buf.length * 2, need, 256))
  if (keep > 0) out.set(buf.subarray(0, keep))
  return out
}
const setMid = (
  q: Float64Array,
  o: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): void => {
  q[o + 2] = 0.5 * (x0 + x1)
  q[o + 3] = 0.5 * (y0 + y1)
}

function copyQuad(dst: Float64Array, dOff: number, src: Float64Array, sOff: number): void {
  for (let k = 0; k < 6; k++) dst[dOff + k] = src[sOff + k]!
}

/** Resamples a closed polyline at uniform arc-length steps (`STEP`) for corner detection and fitting. */
function resampleClosed(pts: Float64Array, n: number, scratch: TraceScratch): void {
  const lens = (scratch.matrix = grow(scratch.matrix, n + 1))
  let length = 0
  for (let i = 0, p = 0; i < n; i++, p += 2) {
    const j = i + 1 < n ? p + 2 : 0
    const dx = pts[j]! - pts[p]!
    const dy = pts[j + 1]! - pts[p + 1]!
    const l = dx === 0 ? abs(dy) : dy === 0 ? abs(dx) : sqrt(dx * dx + dy * dy)
    lens[i] = l
    length += l
  }
  if (!(length > 1e-6)) {
    rSamples = scratch.work
    rCount = 0
    rLength = length
    rSpacing = STEP
    return
  }
  const count = max(8, round(length / STEP))
  const out = (scratch.work = grow(scratch.work, count * 5))
  const sp = length / count
  let seg = 0
  let cum = 0
  for (let k = 0; k < count; k++) {
    const tgt = k * sp
    while (seg < n - 1 && cum + lens[seg]! <= tgt) cum += lens[seg++]!
    const l = lens[seg]!
    const t = l > 0 ? (tgt - cum) / l : 0
    const s = seg * 2
    const j = seg + 1 < n ? s + 2 : 0
    const x0 = pts[s]!
    const y0 = pts[s + 1]!
    const d = k * 2
    out[d] = x0 + (pts[j]! - x0) * t
    out[d + 1] = y0 + (pts[j + 1]! - y0) * t
  }
  rSamples = out
  rCount = count
  rLength = length
  rSpacing = sp
}

function turnAt(
  q: Float64Array,
  count: number,
  i: number,
  reach: number,
  minTanSq: number,
): number {
  const a = wrap(i - reach, count) * 2
  const b = wrap(i + reach, count) * 2
  const c = i * 2
  const cx = q[c]!
  const cy = q[c + 1]!
  const ux = cx - q[a]!
  const uy = cy - q[a + 1]!
  const vx = q[b]! - cx
  const vy = q[b + 1]! - cy
  const dot = ux * vx + uy * vy
  const cross = ux * vy - uy * vx
  return dot > 0 && cross * cross <= minTanSq * dot * dot ? 0 : abs(atan2(cross, dot))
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
  let idx = wrap(start, count)
  const s0 = idx * 2
  const bx = q[s0]!
  const by = q[s0 + 1]!
  let sx = 0
  let sy = 0
  let sxx = 0
  let sxy = 0
  let syy = 0
  for (let k = 1; k <= steps; k++) {
    idx = wrap(idx + dir, count)
    const i = idx * 2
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
  const ang = 0.5 * atan2(2 * (sxy - sx * my), sxx - sx * mx - (syy - sy * my))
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
): number {
  const reach = max(2, round(min(CORNER_WINDOW, length / 8) / spacing))
  const half = min(reach - 1, max(1, round(reach / 2)) + 1)
  if (count < 4 * reach) return 0
  const turn = scratch.work.subarray(2 * count, 3 * count)
  for (let i = 0; i < count; i++) turn[i] = turnAt(q, count, i, reach, TAN_CORNER_SQ)
  let cCount = 0
  for (let i = 0; i < count; i++) {
    const ti = turn[i]!
    if (ti < CORNER_ANGLE) continue
    let peak = true
    for (let k = 1; k <= reach; k++) {
      if (turn[wrap(i + k, count)]! > ti || turn[wrap(i - k, count)]! >= ti) {
        peak = false
        break
      }
    }
    if (peak && turnAt(q, count, i, half, 0) >= CORNER_SHARPNESS * ti) {
      if (cCount >= cornerIndices.length) {
        const grown = new Int32Array(cornerIndices.length * 2)
        grown.set(cornerIndices)
        cornerIndices = grown
      }
      cornerIndices[cCount++] = i
    }
  }
  if (cCount === 0) return 0
  cornerCoords = grow(cornerCoords, cCount * 2)
  const skip = max(1, round(CORNER_TRIM / spacing))
  const acuteSkip = max(skip, round(2.5 / spacing))
  const acuteReach = max(reach, round(4 / spacing))
  const lb = (scratch.ratio = grow(scratch.ratio, 8))
  for (let index = 0; index < cCount; index++) {
    const i = cornerIndices[index]!
    const ti = turn[i]!
    const ultra = ti > 2.65
    const cSkip = ultra ? acuteSkip : skip
    const cReach = ultra ? acuteReach : reach
    const prev = cornerIndices[index > 0 ? index - 1 : cCount - 1]!
    const next = cornerIndices[index + 1 < cCount ? index + 1 : 0]!
    const rPrev = cCount === 1 ? count : wrap(i - prev, count)
    const rNext = cCount === 1 ? count : wrap(next - i, count)
    const before = min(cReach + cSkip, rPrev >> 1) - cSkip
    const after = min(cReach + cSkip, rNext >> 1) - cSkip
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
      if (abs(det) > 0.2) {
        const t = ((lb[4]! - lb[0]!) * bdy - (lb[5]! - lb[1]!) * bdx) / det
        const dx = lb[0]! + adx * t - x
        const dy = lb[1]! + ady * t - y
        const d2 = dx * dx + dy * dy
        if (d2 <= (ultra ? 6.25 : CORNER_REACH_SQ)) {
          const maxR = ultra ? 2.2 : ti > 2.44 ? CORNER_REACH : 0.75
          const sc = d2 <= maxR * maxR ? 1 : maxR / sqrt(d2)
          x += dx * sc
          y += dy * sc
        }
      }
    }
    cornerCoords[index * 2] = x
    cornerCoords[index * 2 + 1] = y
  }
  return cCount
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
    const next = clamp01(t - (ex * dx + ey * dy) / slope)
    if (abs(next - t) < 1e-4) return dSq
    t = next
    ex = (ax * t + bx) * t + dx0
    ey = (ay * t + by) * t + dy0
    dSq = ex * ex + ey * ey
    if (dSq <= cutoffSq) return dSq
  }
  return dSq
}

function outAxis(v: number, a: number, b: number, c: number, pad: number): boolean {
  return v < min(a, b, c) - pad || v > max(a, b, c) + pad
}

function polyDistSq(
  px: number,
  py: number,
  t: number,
  poly: Float64Array,
  po: number,
  skip: number,
): number {
  const dx0 = poly[po]! - px
  const dy0 = poly[po + 1]! - py
  const bx = poly[po + 2]!
  const by = poly[po + 3]!
  const ax = poly[po + 4]!
  const ay = poly[po + 5]!
  const ex = (ax * t + bx) * t + dx0
  const ey = (ay * t + by) * t + dy0
  const gSq = ex * ex + ey * ey
  return gSq <= skip ? gSq : refineNearSq(dx0, dy0, bx, by, ax, ay, t, ex, ey, gSq, skip)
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
  if (
    outAxis(px, quads[qOff]!, quads[qOff + 2]!, quads[qOff + 4]!, pad) ||
    outAxis(py, quads[qOff + 1]!, quads[qOff + 3]!, quads[qOff + 5]!, pad)
  ) {
    return Infinity
  }
  return polyDistSq(px, py, guess, poly, poOff, skipSq)
}

function segDistSq(px: number, py: number, sdx: number, sdy: number, invLenSq: number): number {
  const t = clamp01(invLenSq > 0 ? (px * sdx + py * sdy) * invLenSq : 0)
  const ex = px - t * sdx
  const ey = py - t * sdy
  return ex * ex + ey * ey
}

function addBandMat(
  mat: Float64Array,
  st: number,
  n: number,
  uCol: number,
  vCol: number,
  bOff: number,
  i: number,
  j: number,
  v: number,
): void {
  const a = i < j ? i : j
  const b = i < j ? j : i
  mat[
    b < n
      ? (b - a) * st + a
      : b === n
        ? a === n
          ? bOff
          : uCol + a
        : a >= n
          ? bOff + (a - n + 1)
          : vCol + a
  ]! += v
}

function fitSpline(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  knots: Float64Array,
  m: number,
  closed: boolean,
  fxEnd: number,
  fyEnd: number,
  lxEnd: number,
  lyEnd: number,
  sc: TraceScratch,
): Float64Array {
  const n = closed ? m - 2 : m
  const st = m + 2
  const d1 = st
  const d2 = 2 * st
  const uCol = 3 * st
  const vCol = 4 * st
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

  for (let p = 0, i = 0; p < m; p++) {
    const k0 = knots[p]!,
      k1 = knots[p + 1]!,
      inv = 1 / (k1 - k0),
      hasP = closed || p > 0,
      hasN = closed || p < m - 1,
      r0 = hasP ? ratio[p]! : 0,
      omR1 = hasN ? 1 - ratio[p + 1]! : 0,
      fxW = hasP ? 0 : fxEnd,
      fyW = hasP ? 0 : fyEnd,
      lxW = hasN ? 0 : lxEnd,
      lyW = hasN ? 0 : lyEnd,
      e0 = hasP ? 0 : 1,
      e2 = hasN ? 0 : 1,
      start = i,
      limit = p < m - 1 ? k1 : Infinity
    let rxP = 0,
      ryP = 0,
      rxC = 0,
      ryC = 0,
      rxN = 0,
      ryN = 0,
      mPP = 0,
      mPC = 0,
      mPN = 0,
      mCC = 0,
      mCN = 0,
      mNN = 0
    for (let d = i * 2; i < uLen; i++, d += 2) {
      const ui = u[i]!
      if (ui >= limit) break
      const s = clamp01((ui - k0) * inv),
        u0 = 1 - s,
        b0 = u0 * u0,
        b2 = s * s,
        x = data[d]! - b0 * fxW - b2 * lxW,
        y = data[d + 1]! - b0 * fyW - b2 * lyW,
        wP = b0 * r0,
        wN = b2 * omR1,
        wC = 1 - wP - wN - e0 * b0 - e2 * b2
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
    addBandMat(mat, st, n, uCol, vCol, bOff, p, p, mCC)
    const prev = p > 0 ? p - 1 : m - 1
    const next = p + 1 < m ? p + 1 : 0
    if (hasP) {
      rhs[prev]! += rxP
      rhs[st + prev]! += ryP
      addBandMat(mat, st, n, uCol, vCol, bOff, prev, prev, mPP)
      addBandMat(mat, st, n, uCol, vCol, bOff, prev, p, mPC)
      if (hasN) addBandMat(mat, st, n, uCol, vCol, bOff, prev, next, mPN)
    }
    if (hasN) {
      rhs[next]! += rxN
      rhs[st + next]! += ryN
      addBandMat(mat, st, n, uCol, vCol, bOff, next, next, mNN)
      addBandMat(mat, st, n, uCol, vCol, bOff, p, next, mCN)
    }
  }

  if (m >= 3) {
    const s = SMOOTHING
    for (let k = closed ? 0 : 1, kEnd = closed ? m : m - 1; k < kEnd; k++) {
      const i0 = k > 0 ? k - 1 : m - 1
      const i2 = k + 1 < m ? k + 1 : 0
      addBandMat(mat, st, n, uCol, vCol, bOff, i0, i0, s)
      addBandMat(mat, st, n, uCol, vCol, bOff, k, k, 4 * s)
      addBandMat(mat, st, n, uCol, vCol, bOff, i2, i2, s)
      addBandMat(mat, st, n, uCol, vCol, bOff, i0, k, -2 * s)
      addBandMat(mat, st, n, uCol, vCol, bOff, k, i2, -2 * s)
      addBandMat(mat, st, n, uCol, vCol, bOff, i0, i2, s)
    }
  } else if (m === 1 && !closed && !(mat[0]! > 1e-12)) {
    rhs[0] = 0.5 * (fxEnd + lxEnd)
    rhs[d1] = 0.5 * (fyEnd + lyEnd)
    mat[0] = 1
  } else {
    for (let k = 0; k < m; k++) mat[k]! += 1e-9
  }

  if (closed) rhs.set(mat.subarray(uCol, uCol + d2), d2)

  for (let k = 0; k < n; k++) {
    const piv = mat[k]!
    if (abs(piv) < 1e-14) {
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
      const uo = mat[uCol + k]!
      const vo = mat[vCol + k]!
      s00 -= uo * rhs[d2 + k]!
      s01 -= uo * rhs[uCol + k]!
      s11 -= vo * rhs[uCol + k]!
    }
    const det = s00 * s11 - s01 * s01
    const invDet = abs(det) < 1e-24 ? 0 : 1 / det
    for (let axis = 0; axis < 2; axis++) {
      const aOff = axis * st
      let r0 = rhs[aOff + n]!
      let r1 = rhs[aOff + n + 1]!
      for (let k = 0; k < n; k++) {
        r0 -= mat[uCol + k]! * rhs[aOff + k]!
        r1 -= mat[vCol + k]! * rhs[aOff + k]!
      }
      const xu = (r0 * s11 - r1 * s01) * invDet
      const xv = (s00 * r1 - s01 * r0) * invDet
      rhs[aOff + n] = xu
      rhs[aOff + n + 1] = xv
      for (let k = 0; k < n; k++) rhs[aOff + k]! -= xu * rhs[d2 + k]! + xv * rhs[uCol + k]!
    }
  }

  const quads = (sc.quads = grow(sc.quads, m * 6))
  let sx = closed ? ratio[0]! * rhs[m - 1]! + (1 - ratio[0]!) * rhs[0]! : fxEnd
  let sy = closed ? ratio[0]! * rhs[d1 + m - 1]! + (1 - ratio[0]!) * rhs[d1]! : fyEnd
  for (let k = 0; k < m; k++) {
    const o = k * 6
    const next = k + 1 < m ? k + 1 : 0
    const rk1 = ratio[k + 1]!
    const endK = !closed && k + 1 === m
    const ex = endK ? lxEnd : rk1 * rhs[k]! + (1 - rk1) * rhs[next]!
    const ey = endK ? lyEnd : rk1 * rhs[d1 + k]! + (1 - rk1) * rhs[d1 + next]!
    quads[o] = sx
    quads[o + 1] = sy
    quads[o + 2] = rhs[k]!
    quads[o + 3] = rhs[d1 + k]!
    quads[o + 4] = sx = ex
    quads[o + 5] = sy = ey
  }
  return quads
}

const stepAt = (from: number, len: number, step: number): number =>
  from + (step < 0 ? (step === -3 ? len >> 1 : step === -2 ? len >> 2 : (len * 3) >> 2) : step)

function evaluateSpan(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  knots: Float64Array,
  m: number,
  closed: boolean,
  fxEnd: number,
  fyEnd: number,
  lxEnd: number,
  lyEnd: number,
  tol: number,
  canSplit: boolean,
  sc: TraceScratch,
): number {
  const quads = fitSpline(data, u, uLen, knots, m, closed, fxEnd, fyEnd, lxEnd, lyEnd, sc)
  const poly = (sc.rhs = grow(sc.rhs, m * 6))
  for (let k = 0; k < m; k++) toPoly(quads, k * 6, poly, k * 6)
  const err = (sc.error = grow(sc.error, m))
  err.fill(0, 0, m)
  let worstSq = 0
  let willSplit = false
  const tolSq = tol * tol
  const halfTolSq = 0.25 * tolSq
  for (let p = 0, i = 0; p < m; p++) {
    const k0 = knots[p]!
    const k1 = knots[p + 1]!
    const splittable = canSplit && k1 - k0 >= 2 * MIN_PIECE
    const limit = p < m - 1 ? k1 : Infinity
    let spanEnd = i
    while (spanEnd < uLen && u[spanEnd]! < limit) spanEnd++
    if (willSplit && !splittable) {
      i = spanEnd
      continue
    }
    const inv = 1 / (k1 - k0)
    const po = p * 6
    const hasP = p > 0 || closed
    const hasN = p < m - 1 || closed
    const prevOff = (p > 0 ? p - 1 : m - 1) * 6
    const nextOff = (p + 1 < m ? p + 1 : 0) * 6
    const len = spanEnd - i
    let cur = 0
    let skip = tolSq
    for (let step = splittable && len >= 4 ? -3 : 0; step < len; step++) {
      const idx = stepAt(i, len, step)
      const t = clamp01((u[idx]! - k0) * inv)
      const d = idx * 2
      const px = data[d]!
      const py = data[d + 1]!
      let dSq = polyDistSq(px, py, t, poly, po, skip)
      if (dSq > skip) {
        if (dSq > halfTolSq) {
          const pad = sqrt(dSq)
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
          if (splittable) {
            willSplit = true
            break
          }
        }
      }
    }
    i = spanEnd
    err[p] = cur
    if (cur > worstSq) worstSq = cur
  }
  return worstSq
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
  if (abs(det) > 1e-12) {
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
    setMid(out, 0, ax0, ay0, bx1, by1)
    return 2
  }
  return 0
}

function spanErrSq(
  data: Float64Array,
  u: Float64Array,
  cPoly: Float64Array,
  bSq: number,
  from: number,
  to: number,
  uOrigin: number,
  invSpan: number,
  acc: number,
): number {
  const len = to - from
  for (let step = len >= 4 ? -3 : 0; step < len; step++) {
    const i = stepAt(from, len, step)
    const dSq = polyDistSq(
      data[2 * i]!,
      data[2 * i + 1]!,
      clamp01((u[i]! - uOrigin) * invSpan),
      cPoly,
      0,
      bSq,
    )
    if (dSq > acc) {
      acc = dSq
      if (acc > bSq) return acc
    }
  }
  return acc
}

function trySpanPoly(
  qd: Float64Array,
  a: number,
  b: number,
  data: Float64Array,
  u: Float64Array,
  l0: number,
  h0: number,
  b0: number,
  inv: number,
  bSq: number,
  cand: Float64Array,
  cPoly: Float64Array,
  h1 = 0,
  b1 = 0,
): boolean {
  const kind = tryMergePair(qd, a, b, cand)
  if (kind === 0) return false
  toPoly(cand, 0, cPoly, 0)
  let eSq = spanErrSq(data, u, cPoly, bSq, l0, h0, b0, inv, 0)
  if (h1 > 0 && eSq <= bSq) eSq = spanErrSq(data, u, cPoly, bSq, 0, h1, b1, inv, eSq)
  if (h1 === 0 && eSq > bSq && kind === 1) {
    const sdx = cand[4]! - cand[0]!
    const sdy = cand[5]! - cand[1]!
    const sLSq = sdx * sdx + sdy * sdy
    const m2 = 2 * ((l0 + h0) >> 1)
    if (
      segDistSq(
        data[m2]! - cand[0]!,
        data[m2 + 1]! - cand[1]!,
        sdx,
        sdy,
        sLSq > 1e-18 ? 1 / sLSq : 0,
      ) <= bSq
    ) {
      setMid(cand, 0, cand[0]!, cand[1]!, cand[4]!, cand[5]!)
      toPoly(cand, 0, cPoly, 0)
      eSq = spanErrSq(data, u, cPoly, bSq, l0, h0, b0, inv, 0)
    }
  }
  return eSq <= bSq
}

function fitSpan(
  data: Float64Array,
  u: Float64Array,
  uLen: number,
  range: number,
  closed: boolean,
  fxEnd: number,
  fyEnd: number,
  lxEnd: number,
  lyEnd: number,
  tol: number,
  sc: TraceScratch,
  mergeScale: number,
): Float64Array {
  const minP = closed ? 4 : 1
  let m = max(minP, round(range / INITIAL_PIECE))
  if (range > 32 && uLen >= 8) {
    const step = max(1, uLen >> 3)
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
        const inv = 1 / sqrt(lSq)
        const ndx = dx * inv
        const ndy = dy * inv
        if (pOk) turn += sqrt(max(0, 2 * (1 - (pdx * ndx + pdy * ndy))))
        pdx = ndx
        pdy = ndy
        pOk = true
      }
      ax = bx
      ay = by
      if (idx === uLen - 1) break
    }
    m = max(m, min(MAX_PIECES, round(turn * 1.45)))
  }
  let knots = (sc.knots = grow(sc.knots, m + 1))
  for (let k = 0; k <= m; k++) knots[k] = (k * range) / m
  const tolSq = tol * tol
  let worstSq: number
  for (let r = 0; ; r++) {
    worstSq = evaluateSpan(
      data,
      u,
      uLen,
      knots,
      m,
      closed,
      fxEnd,
      fyEnd,
      lxEnd,
      lyEnd,
      tol,
      r < 12 && m * 2 <= MAX_PIECES,
      sc,
    )
    if (r === 12 || worstSq <= tolSq) break
    const err = sc.error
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
      if (err[k]! > tolSq && k1 - k0 >= 2 * MIN_PIECE && u1 - u0 >= 3) {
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

  const qd = sc.quads
  const nP = m
  const bd = knots
  const bSq = max((tol * mergeScale) ** 2, worstSq)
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
    const b0 = bd[wr]!
    const b2 = bd[rd + 1]!
    while (low < uLen && u[low]! < b0) low++
    let hi = low
    while (hi < uLen && u[hi]! < b2) hi++
    if (trySpanPoly(qd, wO, rO, data, u, low, hi, b0, 1 / (b2 - b0), bSq, cand, cPoly)) {
      copyQuad(qd, wO, cand, 0)
      live--
    } else {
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

  if (closed && fP > minP) {
    const s0 = bd[fP - 1]!
    const b1 = bd[1]!
    let hEnd = 0
    while (hEnd < uLen && u[hEnd]! < b1) hEnd++
    let t0 = uLen
    while (t0 > 0 && u[t0 - 1]! >= s0) t0--
    if (
      trySpanPoly(
        qd,
        (fP - 1) * 6,
        0,
        data,
        u,
        t0,
        uLen,
        s0,
        1 / (range - s0 + b1),
        bSq,
        cand,
        cPoly,
        hEnd,
        s0 - range,
      )
    ) {
      copyQuad(qd, 0, cand, 0)
      fP--
    }
  }
  return qd.subarray(0, fP * 6)
}

function decimateSpan(
  q: Float64Array,
  count: number,
  qStart: number,
  sLen: number,
  trim: number,
  st: number,
  sp: number,
  closed: boolean,
  uBuf: Float64Array,
  dBuf: Float64Array,
): number {
  const lastI = sLen - 1
  let fLen = 0
  for (let idx = 0, d = 0, qIdx = qStart; ;) {
    const qi = qIdx * 2
    dBuf[d] = q[qi]!
    dBuf[d + 1] = q[qi + 1]!
    uBuf[fLen++] = (trim + idx) * sp
    if (closed ? idx + st >= sLen : idx >= lastI) break
    d += 2
    const nextIdx = idx + st > lastI ? lastI : idx + st
    qIdx = wrap(qIdx + nextIdx - idx, count)
    idx = nextIdx
  }
  return fLen
}

/**
 * A closed polyline as a closed chain of quadratics `[x0, y0, cx, cy, x1, y1, ...]` in the
 * polyline's own units, each piece starting where the previous one ended. Zero-copy: the result
 * is a view of `sc`; consume it before the next call with the same scratch.
 */
export function fitClosedPolyline(
  points: Float64Array,
  tol: number,
  sc: TraceScratch,
): Float64Array | null {
  if (points.length < 6) return null
  resampleClosed(points, points.length >>> 1, sc)
  const q = rSamples
  const count = rCount
  const length = rLength
  const sp = rSpacing
  rSamples = EMPTY_F64
  if (!(length > 1e-6)) return null
  const cCount = findCorners(q, count, length, sp, sc)
  let quads: Float64Array
  const work = sc.work
  const uBuf = work.subarray(2 * count, 3 * count)
  const dBuf = work.subarray(3 * count, 5 * count)
  if (cCount === 0) {
    const st = count > 64 ? 2 : 1
    let src = q
    let fLen = count
    if (st > 1) {
      src = dBuf
      fLen = decimateSpan(q, count, 0, count, 0, 2, sp, true, uBuf, dBuf)
    } else {
      for (let i = 0; i < count; i++) uBuf[i] = i * sp
    }
    quads = fitSpan(src, uBuf, fLen, length, true, 0, 0, 0, 0, tol, sc, st > 1 ? 1.02 : 1)
  } else {
    const trim = max(1, round(CORNER_TRIM / sp))
    let oq = sc.outQuads
    let oLen = 0
    for (let c = 0; c < cCount; c++) {
      const fromIndex = cornerIndices[c]!
      const nextC = c + 1 < cCount ? c + 1 : 0
      const toIndex = cornerIndices[nextC]!
      const steps = cCount === 1 ? count : wrap(toIndex - fromIndex, count)
      const range = steps * sp
      const sLen = steps - 2 * trim + 1
      const fx = cornerCoords[c * 2]!
      const fy = cornerCoords[c * 2 + 1]!
      const lx = cornerCoords[nextC * 2]!
      const ly = cornerCoords[nextC * 2 + 1]!
      let straight = sLen < 2
      const qStart = wrap(fromIndex + trim, count)
      if (!straight) {
        const sdx = lx - fx
        const sdy = ly - fy
        const sLSq = sdx * sdx + sdy * sdy
        if (sLSq > 1e-10) {
          const invLSq = 1 / sLSq
          const tolSq = tol * tol
          const midQ = wrap(qStart + (sLen >> 1), count) * 2
          let mSq = segDistSq(q[midQ]! - fx, q[midQ + 1]! - fy, sdx, sdy, invLSq)
          if (mSq <= tolSq) {
            let qi0 = qStart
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
          if (mSq <= tolSq) straight = true
        }
      }
      if (straight) {
        oq = grow(oq, oLen + 6, oLen)
        oq[oLen] = fx
        oq[oLen + 1] = fy
        setMid(oq, oLen, fx, fy, lx, ly)
        oq[oLen + 4] = lx
        oq[oLen + 5] = ly
        oLen += 6
        continue
      }
      const st = sLen > 48 ? 2 : 1
      const fLen = decimateSpan(q, count, qStart, sLen, trim, st, sp, false, uBuf, dBuf)
      const fq = fitSpan(dBuf, uBuf, fLen, range, false, fx, fy, lx, ly, tol, sc, st > 1 ? 1.02 : 1)
      oq = grow(oq, oLen + fq.length, oLen)
      oq.set(fq, oLen)
      oLen += fq.length
    }
    sc.outQuads = oq
    quads = oq.subarray(0, oLen)
  }
  for (let i = 0, n = quads.length; i < n; i += 6) {
    const prev = (i || n) - 6
    quads[i] = quads[prev + 4]!
    quads[i + 1] = quads[prev + 5]!
  }
  return quads
}
