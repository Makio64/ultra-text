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

// Corner windows and spans can cross the seam at most once.
const wrapIndex = (index: number, length: number): number =>
  index < 0 ? index + length : index >= length ? index - length : index
const grow = (buf: Float64Array, need: number): Float64Array =>
  buf.length < need ? new Float64Array(Math.max(buf.length * 2, need)) : buf
const growPreserve = (buf: Float64Array, len: number, need: number): Float64Array => {
  if (buf.length >= need) return buf
  const grown = new Float64Array(Math.max(buf.length * 2, need, 256))
  if (len > 0) grown.set(buf.subarray(0, len))
  return grown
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
  const segLens = (scratch.matrix = grow(scratch.matrix, n + 1))
  let length = 0
  let straightExcess = 0
  for (let i = 0, p = 0; i < n; i++, p += 2) {
    const j = i + 1 < n ? p + 2 : 0
    const dx = pts[j]! - pts[p]!
    const dy = pts[j + 1]! - pts[p + 1]!
    const segLen = dx === 0 ? Math.abs(dy) : dy === 0 ? Math.abs(dx) : Math.sqrt(dx * dx + dy * dy)
    segLens[i] = segLen
    length += segLen
    if (segLen > 20) straightExcess += segLen - 14
  }
  if (!(length > 1e-6)) {
    return { samples: scratch.work, uAll: null, count: 0, length, spacing: STEP }
  }
  if (straightExcess <= 24 || length <= 48) {
    const count = Math.max(8, Math.round(length / STEP))
    const out = (scratch.work = grow(scratch.work, count * 5))
    const spacing = length / count
    let cum = 0
    let segment = 0
    for (let k = 0, d = 0; k < count; k++, d += 2) {
      const target = k * spacing
      while (segment < n - 1 && cum + segLens[segment]! <= target) {
        cum += segLens[segment]!
        segment++
      }
      const span = segLens[segment]!
      const t = span > 0 ? (target - cum) / span : 0
      const s = segment * 2
      const j = segment + 1 < n ? s + 2 : 0
      const x0 = pts[s]!
      const y0 = pts[s + 1]!
      out[d] = x0 + (pts[j]! - x0) * t
      out[d + 1] = y0 + (pts[j + 1]! - y0) * t
    }
    return { samples: out, uAll: null, count, length, spacing }
  }
  // Keep 0.5px uniform spacing across curved runs and within 5px caps of >20px straight
  // edges while spacing long straight interiors every <=12px so corners stay exact.
  let count = 0
  let i = 0
  while (i < n) {
    const segLen = segLens[i]!
    if (segLen > 20) {
      count += 20 + Math.max(0, Math.floor((segLen - 10) / 12))
      i++
    } else {
      let runLen = segLen
      i++
      while (i < n && segLens[i]! <= 20) runLen += segLens[i++]!
      count += Math.max(1, Math.round(runLen / STEP))
    }
  }
  const buf = (scratch.work = grow(scratch.work, count * 6))
  const uAll = buf.subarray(5 * count, 6 * count)
  let at = 0
  let cum = 0
  i = 0
  while (i < n) {
    const segLen = segLens[i]!
    if (segLen > 20) {
      const s = i * 2
      const j = i + 1 < n ? s + 2 : 0
      const x0 = pts[s]!
      const y0 = pts[s + 1]!
      const dx = pts[j]! - x0
      const dy = pts[j + 1]! - y0
      const invL = 1 / segLen
      const stepT = 0.5 * invL
      for (let k = 0; k <= 10; k++) {
        const t = k * stepT
        const d = at * 2
        buf[d] = x0 + dx * t
        buf[d + 1] = y0 + dy * t
        uAll[at++] = cum + segLen * t
      }
      const midSpan = segLen - 10
      const midCount = Math.max(0, Math.floor(midSpan / 12))
      if (midCount > 0) {
        const midDiv = midCount + 1
        for (let k = 1; k <= midCount; k++) {
          const ds = 5 + (midSpan * k) / midDiv
          const t = ds * invL
          const d = at * 2
          buf[d] = x0 + dx * t
          buf[d + 1] = y0 + dy * t
          uAll[at++] = cum + ds
        }
      }
      for (let k = 9; k >= 1; k--) {
        const t = 1 - k * stepT
        const d = at * 2
        buf[d] = x0 + dx * t
        buf[d + 1] = y0 + dy * t
        uAll[at++] = cum + segLen * t
      }
      cum += segLen
      i++
    } else {
      const runStart = i
      let runLen = segLen
      i++
      while (i < n && segLens[i]! <= 20) runLen += segLens[i++]!
      const sub = Math.max(1, Math.round(runLen / STEP))
      const runSp = runLen / sub
      let seg = runStart
      let segCum = 0
      for (let k = 0; k < sub; k++) {
        const tgt = k * runSp
        while (seg < i - 1 && segCum + segLens[seg]! <= tgt) {
          segCum += segLens[seg]!
          seg++
        }
        const sp = segLens[seg]!
        const t = sp > 0 ? (tgt - segCum) / sp : 0
        const ss = seg * 2
        const jj = seg + 1 < n ? ss + 2 : 0
        const x0 = pts[ss]!
        const y0 = pts[ss + 1]!
        const d = at * 2
        buf[d] = x0 + (pts[jj]! - x0) * t
        buf[d + 1] = y0 + (pts[jj + 1]! - y0) * t
        uAll[at++] = cum + tgt
      }
      cum += runLen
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
  const ux = q[2 * i]! - q[a]!
  const uy = q[2 * i + 1]! - q[a + 1]!
  const vx = q[b]! - q[2 * i]!
  const vy = q[b + 1]! - q[2 * i + 1]!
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
  let mx = 0
  let my = 0
  let sxx = 0
  let sxy = 0
  let syy = 0
  for (let k = 0; k <= steps; k++) {
    let idx = start + dir * k
    while (idx < 0) idx += count
    while (idx >= count) idx -= count
    const i = idx * 2
    mx += q[i]!
    my += q[i + 1]!
  }
  const invN = 1 / (steps + 1)
  mx *= invN
  my *= invN
  for (let k = 0; k <= steps; k++) {
    let idx = start + dir * k
    while (idx < 0) idx += count
    while (idx >= count) idx -= count
    const i = idx * 2
    const dx = q[i]! - mx
    const dy = q[i + 1]! - my
    sxx += dx * dx
    sxy += dx * dy
    syy += dy * dy
  }
  const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy)
  out[off] = mx
  out[off + 1] = my
  out[off + 2] = Math.cos(angle)
  out[off + 3] = Math.sin(angle)
}

function findCorners(
  q: Float64Array,
  count: number,
  length: number,
  spacing: number,
  scratch: TraceScratch,
): Corner[] {
  const window = Math.min(CORNER_WINDOW, length / 8)
  const reach = Math.max(2, Math.round(window / spacing))
  // Check outside 1 px AA bevels so sharp 90° inner corners pass while circular bends still fail (< 0.72).
  const half = Math.min(reach - 1, Math.max(1, Math.round(reach / 2)) + 1)
  if (count < 4 * reach) return []
  const turn = scratch.work.subarray(2 * count, 3 * count)
  for (let i = 0; i < reach; i++) turn[i] = turnAt(q, count, i, reach, TAN_CORNER_SQ)
  for (let i = reach, end = count - reach; i < end; i++) {
    const a = (i - reach) * 2
    const c = i * 2
    const b = (i + reach) * 2
    const cx = q[c]!
    const cy = q[c + 1]!
    const ux = cx - q[a]!
    const uy = cy - q[a + 1]!
    const vx = q[b]! - cx
    const vy = q[b + 1]! - cy
    const dot = ux * vx + uy * vy
    const cross = ux * vy - uy * vx
    turn[i] =
      dot > 0 && cross * cross <= TAN_CORNER_SQ * dot * dot ? 0 : Math.abs(Math.atan2(cross, dot))
  }
  for (let i = count - reach; i < count; i++) turn[i] = turnAt(q, count, i, reach, TAN_CORNER_SQ)
  const corners: number[] = []
  for (let i = 0; i < count; i++) {
    const ti = turn[i]!
    if (ti < CORNER_ANGLE) continue
    let peak = true
    if (i >= reach && i + reach < count) {
      for (let k = 1; k <= reach; k++) {
        if (turn[i + k]! > ti || turn[i - k]! >= ti) {
          peak = false
          break
        }
      }
    } else {
      for (let k = 1; k <= reach; k++) {
        if (
          turn[i + k < count ? i + k : i + k - count]! > ti ||
          turn[i >= k ? i - k : i - k + count]! >= ti
        ) {
          peak = false
          break
        }
      }
    }
    if (peak && turnAt(q, count, i, half, 0) >= CORNER_SHARPNESS * ti) corners.push(i)
  }
  if (!corners.length) return []
  const skip = Math.max(1, Math.round(CORNER_TRIM / spacing))
  const acuteSkip = Math.max(skip, Math.round(2.5 / spacing))
  const acuteReach = Math.max(reach, Math.round(4 / spacing))
  const cCount = corners.length
  const lineBuf = (scratch.ratio = grow(scratch.ratio, 8))
  const out = new Array<Corner>(cCount)
  for (let index = 0; index < cCount; index++) {
    const i = corners[index]!
    const ti = turn[i]!
    const ultraAcute = ti > 2.65
    const cSkip = ultraAcute ? acuteSkip : skip
    const cReach = ultraAcute ? acuteReach : reach
    const previous = corners[index > 0 ? index - 1 : cCount - 1]!
    const following = corners[index + 1 < cCount ? index + 1 : 0]!
    const roomPrev = cCount === 1 ? count : i >= previous ? i - previous : i - previous + count
    const roomNext = cCount === 1 ? count : following >= i ? following - i : following - i + count
    const before = Math.min(cReach + cSkip, roomPrev >> 1) - cSkip
    const after = Math.min(cReach + cSkip, roomNext >> 1) - cSkip
    let x = q[2 * i]!
    let y = q[2 * i + 1]!
    if (before >= 2 && after >= 2) {
      fitLineInto(q, count, i - cSkip, before, -1, lineBuf, 0)
      fitLineInto(q, count, i + cSkip, after, 1, lineBuf, 4)
      const ax = lineBuf[0]!
      const ay = lineBuf[1]!
      const adx = lineBuf[2]!
      const ady = lineBuf[3]!
      const bx = lineBuf[4]!
      const by = lineBuf[5]!
      const bdx = lineBuf[6]!
      const bdy = lineBuf[7]!
      const det = adx * bdy - ady * bdx
      if (Math.abs(det) > 0.2) {
        const t = ((bx - ax) * bdy - (by - ay) * bdx) / det
        const px = ax + adx * t
        const py = ay + ady * t
        const dx = px - x
        const dy = py - y
        const d2 = dx * dx + dy * dy
        const acceptR2 = ultraAcute ? 2.5 * 2.5 : CORNER_REACH_SQ
        if (d2 <= acceptR2) {
          const maxR = ultraAcute ? 2.2 : ti > 2.44 ? CORNER_REACH : 0.75
          if (d2 <= maxR * maxR) {
            x = px
            y = py
          } else {
            const sc = maxR / Math.sqrt(d2)
            x += dx * sc
            y += dy * sc
          }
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

function refineNearQuadraticSq(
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

function nearQuadraticSq(
  px: number,
  py: number,
  x0: number,
  y0: number,
  bx: number,
  by: number,
  ax: number,
  ay: number,
  guess: number,
  cutoffSq: number,
): number {
  const dx0 = x0 - px
  const dy0 = y0 - py
  const t = guess < 0 ? 0 : guess > 1 ? 1 : guess
  const ex = (ax * t + bx) * t + dx0
  const ey = (ay * t + by) * t + dy0
  const dSq = ex * ex + ey * ey
  if (dSq <= cutoffSq) return dSq
  return refineNearQuadraticSq(dx0, dy0, bx, by, ax, ay, t, ex, ey, dSq, cutoffSq)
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
  m: number,
  first: SpanEnd,
  last: SpanEnd,
  scratch: TraceScratch,
): Float64Array {
  if (m === 1 && first !== null && last !== null) {
    const fx = first[0]
    const fy = first[1]
    const lx = last[0]
    const ly = last[1]
    const k0 = knots[0]!
    const invSpan = 1 / (knots[1]! - k0)
    let mCC = 0
    let rxC = 0
    let ryC = 0
    for (let i = 0; i < uLen; i++) {
      let s = (u[i]! - k0) * invSpan
      s = s < 0 ? 0 : s > 1 ? 1 : s
      const u0 = 1 - s
      const b0 = u0 * u0
      const b1 = 2 * s * u0
      const b2 = s * s
      rxC += b1 * (data[2 * i]! - b0 * fx - b2 * lx)
      ryC += b1 * (data[2 * i + 1]! - b0 * fy - b2 * ly)
      mCC += b1 * b1
    }
    const quads = (scratch.quads = grow(scratch.quads, 6))
    const denom = mCC + 1e-9
    quads[0] = fx
    quads[1] = fy
    quads[2] = mCC > 1e-12 ? rxC / denom : 0.5 * (fx + lx)
    quads[3] = mCC > 1e-12 ? ryC / denom : 0.5 * (fy + ly)
    quads[4] = lx
    quads[5] = ly
    return quads.subarray(0, 6)
  }
  const periodic = first === null
  const n = periodic ? m - 2 : m
  const stride = m + 2
  const d1 = stride
  const d2 = 2 * stride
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

  const fxEnd = first ? first[0] : 0
  const fyEnd = first ? first[1] : 0
  const lxEnd = last ? last[0] : 0
  const lyEnd = last ? last[1] : 0
  for (let piece = 0, i = 0; piece < m; piece++) {
    const k0 = knots[piece]!
    const k1 = knots[piece + 1]!
    const invSpan = 1 / (k1 - k0)
    const hasPrev = periodic || piece > 0
    const hasNext = periodic || piece < m - 1
    const r0 = hasPrev ? ratio[piece]! : 0
    const omR0 = hasPrev ? 1 - r0 : 0
    const r1 = hasNext ? ratio[piece + 1]! : 0
    const omR1 = hasNext ? 1 - r1 : 0
    const fxW = hasPrev ? 0 : fxEnd
    const fyW = hasPrev ? 0 : fyEnd
    const lxW = hasNext ? 0 : lxEnd
    const lyW = hasNext ? 0 : lyEnd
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
    if (hasPrev && hasNext) {
      let sX = 0
      let sY = 0
      let sB0 = 0
      let sB2 = 0
      let sB0x = 0
      let sB0y = 0
      let sB2x = 0
      let sB2y = 0
      let sB00 = 0
      let sB02 = 0
      let sB22 = 0
      for (let d = i * 2; i < uLen; i++, d += 2) {
        const ui = u[i]!
        if (piece < m - 1 && ui >= k1) break
        let s = (ui - k0) * invSpan
        s = s < 0 ? 0 : s > 1 ? 1 : s
        const u0 = 1 - s
        const b0 = u0 * u0
        const b2 = s * s
        const x = data[d]!
        const y = data[d + 1]!
        sX += x
        sY += y
        sB0 += b0
        sB2 += b2
        sB0x += b0 * x
        sB0y += b0 * y
        sB2x += b2 * x
        sB2y += b2 * y
        sB00 += b0 * b0
        sB02 += b0 * b2
        sB22 += b2 * b2
      }
      if (i === start) continue
      const cnt = i - start
      rxP = r0 * sB0x
      ryP = r0 * sB0y
      rxN = omR1 * sB2x
      ryN = omR1 * sB2y
      rxC = sX - rxP - rxN
      ryC = sY - ryP - ryN
      const sumWP = r0 * sB0
      const sumWN = omR1 * sB2
      mPP = r0 * r0 * sB00
      mPN = r0 * omR1 * sB02
      mNN = omR1 * omR1 * sB22
      mPC = sumWP - mPP - mPN
      mCN = sumWN - mPN - mNN
      mCC = cnt - 2 * (sumWP + sumWN) + mPP + 2 * mPN + mNN
    } else {
      for (let d = i * 2; i < uLen; i++, d += 2) {
        const ui = u[i]!
        if (piece < m - 1 && ui >= k1) break
        let s = (ui - k0) * invSpan
        s = s < 0 ? 0 : s > 1 ? 1 : s
        const u0 = 1 - s
        const b0 = u0 * u0
        const b1 = 2 * s * u0
        const b2 = s * s
        const x = data[d]! - b0 * fxW - b2 * lxW
        const y = data[d + 1]! - b0 * fyW - b2 * lyW
        const wP = b0 * r0
        const wC = b1 + b0 * omR0 + b2 * r1
        const wN = b2 * omR1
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
    }
    rhs[piece]! += rxC
    rhs[stride + piece]! += ryC
    if (periodic) {
      const prev = piece > 0 ? piece - 1 : m - 1
      const next = piece + 1 < m ? piece + 1 : 0
      rhs[prev]! += rxP
      rhs[stride + prev]! += ryP
      rhs[next]! += rxN
      rhs[stride + next]! += ryN
      addEntry(matrix, stride, n, piece, piece, mCC)
      addEntry(matrix, stride, n, prev, prev, mPP)
      addEntry(matrix, stride, n, prev, piece, mPC)
      addEntry(matrix, stride, n, prev, next, mPN)
      addEntry(matrix, stride, n, next, next, mNN)
      addEntry(matrix, stride, n, piece, next, mCN)
    } else {
      matrix[piece]! += mCC
      if (hasPrev) {
        const prev = piece - 1
        rhs[prev]! += rxP
        rhs[stride + prev]! += ryP
        matrix[prev]! += mPP
        matrix[d1 + prev]! += mPC
        if (hasNext) matrix[d2 + prev]! += mPN
      }
      if (hasNext) {
        const next = piece + 1
        rhs[next]! += rxN
        rhs[stride + next]! += ryN
        matrix[next]! += mNN
        matrix[d1 + piece]! += mCN
      }
    }
  }

  if (m >= 3) {
    if (periodic) {
      for (let k = 0; k < m; k++) {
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
      for (let k = 1, to = m - 1; k < to; k++) {
        matrix[k - 1]! += SMOOTHING
        matrix[k]! += 4 * SMOOTHING
        matrix[k + 1]! += SMOOTHING
        matrix[d1 + k - 1]! += -2 * SMOOTHING
        matrix[d1 + k]! += -2 * SMOOTHING
        matrix[d2 + k - 1]! += SMOOTHING
      }
    }
  } else {
    for (let k = 0; k < m; k++) matrix[k]! += 1e-9
  }

  if (periodic) rhs.set(matrix.subarray(3 * stride, 5 * stride), 2 * stride)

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

  const quads = (scratch.quads = grow(scratch.quads, m * 6))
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
  tolerance: number,
  canEarlySplit: boolean,
  measureError: boolean,
  scratch: TraceScratch,
): SpanFit {
  const periodic = first === null
  const quads = fitSpline(data, u, uLen, knots, m, first, last, scratch)
  const poly = (scratch.rhs = grow(scratch.rhs, m * 6))
  for (let k = 0; k < m; k++) toPoly(quads, k * 6, poly, k * 6)
  const error = (scratch.error = grow(scratch.error, m))
  error.fill(0, 0, m)
  let worst = 0
  let willSplit = false
  const halfTolSq = (tolerance * 0.5) ** 2
  const tolSq = tolerance * tolerance
  for (let piece = 0, i = 0; piece < m; piece++) {
    const k0 = knots[piece]!
    const k1 = knots[piece + 1]!
    const splittable = canEarlySplit && k1 - k0 >= 2 * MIN_PIECE
    if (willSplit && !splittable) {
      if (piece < m - 1) {
        while (i < uLen && u[i]! < k1) i++
        continue
      }
      break
    }
    const invSpan = 1 / (k1 - k0)
    const useTolCutoff = splittable && (willSplit || !measureError)
    const po = piece * 6
    const x0 = poly[po]!
    const y0 = poly[po + 1]!
    const bx = poly[po + 2]!
    const by = poly[po + 3]!
    const ax = poly[po + 4]!
    const ay = poly[po + 5]!
    const hasPrev = piece > 0 || periodic
    const hasNext = piece < m - 1 || periodic
    const poPrev = (piece > 0 ? piece - 1 : m - 1) * 6
    const poNext = (piece + 1 < m ? piece + 1 : 0) * 6
    const limit = piece < m - 1 ? k1 : Infinity
    let curErr = 0
    let skipSq = useTolCutoff ? tolSq : 0
    const qPrevOff = (piece > 0 ? piece - 1 : m - 1) * 6
    const qNextOff = (piece + 1 < m ? piece + 1 : 0) * 6
    for (let d = i * 2; i < uLen; i++, d += 2) {
      const ui = u[i]!
      if (ui >= limit) break
      let t = (ui - k0) * invSpan
      if (t < 0) t = 0
      else if (t > 1) t = 1
      const dx0 = x0 - data[d]!
      const dy0 = y0 - data[d + 1]!
      const gx = (ax * t + bx) * t + dx0
      const gy = (ay * t + by) * t + dy0
      const guessSq = gx * gx + gy * gy
      if (guessSq <= skipSq) continue
      let dSq = refineNearQuadraticSq(dx0, dy0, bx, by, ax, ay, t, gx, gy, guessSq, skipSq)
      if (dSq > skipSq) {
        if (dSq > halfTolSq) {
          const px = x0 - dx0
          const py = y0 - dy0
          const pad = Math.sqrt(dSq)
          if (hasPrev && t < 0.35) {
            const p0x = quads[qPrevOff]!
            const pcx = quads[qPrevOff + 2]!
            const p1x = quads[qPrevOff + 4]!
            const p0y = quads[qPrevOff + 1]!
            const pcy = quads[qPrevOff + 3]!
            const p1y = quads[qPrevOff + 5]!
            if (
              px >= Math.min(p0x, pcx, p1x) - pad &&
              px <= Math.max(p0x, pcx, p1x) + pad &&
              py >= Math.min(p0y, pcy, p1y) - pad &&
              py <= Math.max(p0y, pcy, p1y) + pad
            ) {
              const prevSq = nearQuadraticSq(
                px,
                py,
                poly[poPrev]!,
                poly[poPrev + 1]!,
                poly[poPrev + 2]!,
                poly[poPrev + 3]!,
                poly[poPrev + 4]!,
                poly[poPrev + 5]!,
                1,
                skipSq,
              )
              if (prevSq < dSq) dSq = prevSq
            }
          }
          if (dSq > skipSq && hasNext && t > 0.65) {
            const n0x = quads[qNextOff]!
            const ncx = quads[qNextOff + 2]!
            const n1x = quads[qNextOff + 4]!
            const n0y = quads[qNextOff + 1]!
            const ncy = quads[qNextOff + 3]!
            const n1y = quads[qNextOff + 5]!
            if (
              px >= Math.min(n0x, ncx, n1x) - pad &&
              px <= Math.max(n0x, ncx, n1x) + pad &&
              py >= Math.min(n0y, ncy, n1y) - pad &&
              py <= Math.max(n0y, ncy, n1y) + pad
            ) {
              const nextSq = nearQuadraticSq(
                px,
                py,
                poly[poNext]!,
                poly[poNext + 1]!,
                poly[poNext + 2]!,
                poly[poNext + 3]!,
                poly[poNext + 4]!,
                poly[poNext + 5]!,
                0,
                skipSq,
              )
              if (nextSq < dSq) dSq = nextSq
            }
          }
        }
        if (dSq > skipSq) {
          curErr = dSq
          skipSq = dSq
          if (splittable && dSq > tolSq) {
            willSplit = true
            if (piece < m - 1) {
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
    error[piece] = curErr
  }
  for (let k = 0; k < m; k++) {
    const d = Math.sqrt(error[k]!)
    error[k] = d
    if (d > worst) worst = d
  }
  return { quads, error, worst }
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
  const maxArmsSq = 9 * chordSq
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
      const cd1x = cx - ax0
      const cd1y = cy - ay0
      const cd2x = cx - bx1
      const cd2y = cy - by1
      const aSq = cd1x * cd1x + cd1y * cd1y
      const bSq = cd2x * cd2x + cd2y * cd2y
      const rem = maxArmsSq - aSq - bSq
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
  c0x: number,
  c0y: number,
  cbx: number,
  cby: number,
  cax: number,
  cay: number,
  budgetSq: number,
  errorSq: number,
): number {
  const len = to - from
  const mid = len >> 1
  for (let step = 0; step < len; step++) {
    const i = from + (step === 0 ? mid : step <= mid ? step - 1 : step)
    const px = data[2 * i]!
    const py = data[2 * i + 1]!
    let t = (u[i]! - uOrigin) * invSpan
    if (t < 0) t = 0
    else if (t > 1) t = 1
    const dx0 = c0x - px
    const dy0 = c0y - py
    const ex = (cax * t + cbx) * t + dx0
    const ey = (cay * t + cby) * t + dy0
    const guessSq = ex * ex + ey * ey
    if (guessSq <= budgetSq) {
      if (guessSq > errorSq) errorSq = guessSq
      continue
    }
    const dSq = refineNearQuadraticSq(dx0, dy0, cbx, cby, cax, cay, t, ex, ey, guessSq, budgetSq)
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
  tolerance: number,
  measureError: boolean,
  scratch: TraceScratch,
  mergeScale = 1,
): { quads: Float64Array; error: number } {
  const minimum = first === null ? 4 : 1
  let m = Math.max(minimum, Math.round(range / INITIAL_PIECE))
  if (range > 32 && uLen >= 8) {
    const step = Math.max(1, uLen >> 3)
    let turnSum = 0
    let pAx = data[0]!
    let pAy = data[1]!
    let prevDx = 0
    let prevDy = 0
    let prevOk = false
    for (let i = step; i < uLen; i += step) {
      const idx = i + step >= uLen ? uLen - 1 : i
      const bx = data[2 * idx]!
      const by = data[2 * idx + 1]!
      const dx = bx - pAx
      const dy = by - pAy
      const lenSq = dx * dx + dy * dy
      if (lenSq > 1e-6) {
        const inv = 1 / Math.sqrt(lenSq)
        const ndx = dx * inv
        const ndy = dy * inv
        if (prevOk) turnSum += Math.sqrt(Math.max(0, 2 * (1 - (prevDx * ndx + prevDy * ndy))))
        prevDx = ndx
        prevDy = ndy
        prevOk = true
      }
      pAx = bx
      pAy = by
      if (idx === uLen - 1) break
    }
    const mCurv = Math.round(turnSum * 1.45)
    if (mCurv > m) m = Math.min(MAX_PIECES, mCurv)
  }
  let knots = (scratch.knots = grow(scratch.knots, m + 1))
  for (let k = 0; k <= m; k++) knots[k] = (k * range) / m
  let fitted = evaluateSpan(
    data,
    u,
    uLen,
    knots,
    m,
    first,
    last,
    tolerance,
    m * 2 <= MAX_PIECES,
    measureError,
    scratch,
  )
  for (let round = 0; round < 12 && fitted.worst > tolerance; round++) {
    const next = (scratch.nextKnots = grow(scratch.nextKnots, m * 2 + 1))
    let nextLen = 0
    next[nextLen++] = knots[0]!
    let split = false
    let uStart = 0
    for (let k = 0; k < m; k++) {
      const k0 = knots[k]!
      const k1 = knots[k + 1]!
      let uEnd = uStart
      if (k < m - 1) {
        while (uEnd < uLen && u[uEnd]! < k1) uEnd++
      } else {
        uEnd = uLen
      }
      if (fitted.error[k]! > tolerance && k1 - k0 >= 2 * MIN_PIECE && uEnd - uStart >= 3) {
        const mid = 0.5 * (k0 + k1)
        let leftCount = 0
        for (let idx = uStart; idx < uEnd && u[idx]! < mid; idx++) leftCount++
        if (leftCount >= 2 && uEnd - uStart - leftCount >= 2) {
          next[nextLen++] = mid
          split = true
        } else if (uEnd - uStart >= 4) {
          const uMid = u[uStart + ((uEnd - uStart) >> 1)]!
          if (uMid - k0 >= MIN_PIECE && k1 - uMid >= MIN_PIECE) {
            next[nextLen++] = uMid
            split = true
          }
        }
      }
      uStart = uEnd
      next[nextLen++] = k1
    }
    const nextM = nextLen - 1
    if (!split || nextM > MAX_PIECES) break
    scratch.knots = next
    scratch.nextKnots = knots
    knots = next
    m = nextM
    fitted = evaluateSpan(
      data,
      u,
      uLen,
      knots,
      m,
      first,
      last,
      tolerance,
      round + 1 < 12 && m * 2 <= MAX_PIECES,
      measureError,
      scratch,
    )
  }

  const quads = fitted.quads
  const numPieces = quads.length / 6
  const bounds = knots
  const budget = Math.max(tolerance * mergeScale, fitted.worst)
  const budgetSq = budget * budget
  let worst = fitted.worst
  let low = 0
  const cand = (scratch.matrix = grow(scratch.matrix, 6))
  let write = 0
  let read = 1
  let livePieces = numPieces
  for (; read < numPieces && livePieces > minimum; read++) {
    const wOff = write * 6
    const rOff = read * 6
    let merged = false
    const mergeKind = tryMergePair(quads, wOff, rOff, cand)
    if (mergeKind !== 0) {
      const b0 = bounds[write]!
      const b2 = bounds[read + 1]!
      while (low < uLen && u[low]! < b0) low++
      let high = low
      while (high < uLen && u[high]! < b2) high++
      const invSpan = 1 / (b2 - b0)
      const c0x = cand[0]!
      const c0y = cand[1]!
      let cbx = 2 * (cand[2]! - c0x)
      let cby = 2 * (cand[3]! - c0y)
      const cax = cand[4]! - c0x - cbx
      const cay = cand[5]! - c0y - cby
      let errorSq = spanSliceErrorSq(
        data,
        u,
        low,
        high,
        b0,
        invSpan,
        c0x,
        c0y,
        cbx,
        cby,
        cax,
        cay,
        budgetSq,
        0,
      )
      if (errorSq > budgetSq && mergeKind === 1) {
        const lx = cand[4]!
        const ly = cand[5]!
        const sdx = lx - c0x
        const sdy = ly - c0y
        const sLenSq = sdx * sdx + sdy * sdy
        const midI = (low + high) >> 1
        const mpx = data[2 * midI]! - c0x
        const mpy = data[2 * midI + 1]! - c0y
        let mt = sLenSq > 1e-18 ? (mpx * sdx + mpy * sdy) / sLenSq : 0
        if (mt < 0) mt = 0
        else if (mt > 1) mt = 1
        const mex = mpx - mt * sdx
        const mey = mpy - mt * sdy
        if (mex * mex + mey * mey <= budgetSq) {
          cand[2] = 0.5 * (c0x + lx)
          cand[3] = 0.5 * (c0y + ly)
          cbx = 2 * (cand[2] - c0x)
          cby = 2 * (cand[3] - c0y)
          errorSq = spanSliceErrorSq(
            data,
            u,
            low,
            high,
            b0,
            invSpan,
            c0x,
            c0y,
            cbx,
            cby,
            0,
            0,
            budgetSq,
            0,
          )
        }
      }
      if (errorSq <= budgetSq) {
        quads[wOff] = cand[0]!
        quads[wOff + 1] = cand[1]!
        quads[wOff + 2] = cand[2]!
        quads[wOff + 3] = cand[3]!
        quads[wOff + 4] = cand[4]!
        quads[wOff + 5] = cand[5]!
        const err = Math.sqrt(errorSq)
        if (err > worst) worst = err
        livePieces--
        merged = true
      }
    }
    if (!merged) {
      write++
      if (write !== read) {
        const dst = write * 6
        quads[dst] = quads[rOff]!
        quads[dst + 1] = quads[rOff + 1]!
        quads[dst + 2] = quads[rOff + 2]!
        quads[dst + 3] = quads[rOff + 3]!
        quads[dst + 4] = quads[rOff + 4]!
        quads[dst + 5] = quads[rOff + 5]!
        bounds[write] = bounds[read]!
      }
    }
  }
  if (read < numPieces) {
    const tailCount = numPieces - read
    if (write + 1 !== read) {
      quads.copyWithin((write + 1) * 6, read * 6, numPieces * 6)
      bounds.copyWithin(write + 1, read, numPieces)
    }
    write += tailCount
  }
  let finalPieces = write + 1
  bounds[finalPieces] = bounds[numPieces]!

  if (first === null && finalPieces > minimum) {
    const lastOff = (finalPieces - 1) * 6
    if (tryMergePair(quads, lastOff, 0, cand) !== 0) {
      const c0x = cand[0]!
      const c0y = cand[1]!
      const cbx = 2 * (cand[2]! - c0x)
      const cby = 2 * (cand[3]! - c0y)
      const cax = cand[4]! - c0x - cbx
      const cay = cand[5]! - c0y - cby
      const seamStart = bounds[finalPieces - 1]!
      const b1 = bounds[1]!
      const invSpan = 1 / (range - seamStart + b1)
      let headEnd = 0
      while (headEnd < uLen && u[headEnd]! < b1) headEnd++
      let tailStart = uLen
      while (tailStart > 0 && u[tailStart - 1]! >= seamStart) tailStart--
      let errorSq = spanSliceErrorSq(
        data,
        u,
        tailStart,
        uLen,
        seamStart,
        invSpan,
        c0x,
        c0y,
        cbx,
        cby,
        cax,
        cay,
        budgetSq,
        0,
      )
      if (errorSq <= budgetSq) {
        errorSq = spanSliceErrorSq(
          data,
          u,
          0,
          headEnd,
          seamStart - range,
          invSpan,
          c0x,
          c0y,
          cbx,
          cby,
          cax,
          cay,
          budgetSq,
          errorSq,
        )
        if (errorSq <= budgetSq) {
          quads[0] = cand[0]!
          quads[1] = cand[1]!
          quads[2] = cand[2]!
          quads[3] = cand[3]!
          quads[4] = cand[4]!
          quads[5] = cand[5]!
          const err = Math.sqrt(errorSq)
          if (err > worst) worst = err
          finalPieces--
        }
      }
    }
  }
  return { quads: quads.subarray(0, finalPieces * 6), error: worst }
}

function fitClosedPolylineInternal(
  points: ArrayLike<number>,
  tolerance: number,
  scratch: TraceScratch,
  measureError: boolean,
  ownResult: boolean,
): FittedOutline | null {
  if (points.length < 6) return null
  const {
    samples: q,
    uAll,
    count,
    length,
    spacing,
  } = resampleClosed(points, points.length >>> 1, scratch)
  if (!(length > 1e-6)) return null
  const corners = findCorners(q, count, length, spacing, scratch)
  let quadratics: Float64Array
  let maxError = 0
  if (!corners.length) {
    if (count > 128) {
      const u = scratch.work.subarray(2 * count, 3 * count)
      const dataBuf = scratch.work.subarray(3 * count, 5 * count)
      let fitLen = 0
      for (let i = 0, d = 0; i < count; i += 2, d += 2) {
        const qi = i * 2
        dataBuf[d] = q[qi]!
        dataBuf[d + 1] = q[qi + 1]!
        u[fitLen++] = uAll ? uAll[i]! : i * spacing
      }
      const fitted = fitSpan(
        dataBuf,
        u,
        fitLen,
        length,
        null,
        null,
        tolerance,
        measureError,
        scratch,
        1.02,
      )
      maxError = fitted.error
      quadratics = ownResult ? fitted.quads.slice() : fitted.quads
    } else {
      const u = scratch.work.subarray(2 * count, 3 * count)
      if (uAll) u.set(uAll)
      else for (let i = 0; i < count; i++) u[i] = i * spacing
      const fitted = fitSpan(q, u, count, length, null, null, tolerance, measureError, scratch)
      maxError = fitted.error
      quadratics = ownResult ? fitted.quads.slice() : fitted.quads
    }
  } else {
    const trim = Math.max(1, Math.round(CORNER_TRIM / spacing))
    let outQuads = scratch.outQuads
    let outLen = 0
    const uBuf = scratch.work.subarray(2 * count, 3 * count)
    const dataBuf = scratch.work.subarray(3 * count, 5 * count)
    for (let c = 0; c < corners.length; c++) {
      const from = corners[c]!
      const to = corners[wrapIndex(c + 1, corners.length)]!
      const steps = corners.length === 1 ? count : wrapIndex(to.index - from.index, count)
      let range = steps * spacing
      if (uAll) {
        const r = corners.length === 1 ? length : uAll[to.index]! - uAll[from.index]!
        range = r >= 0 ? r : r + length
      }
      const spanLen = steps - 2 * trim + 1
      if (spanLen < 2) {
        outQuads = scratch.outQuads = growPreserve(outQuads, outLen, outLen + 6)
        outQuads[outLen++] = from.x
        outQuads[outLen++] = from.y
        outQuads[outLen++] = (from.x + to.x) / 2
        outQuads[outLen++] = (from.y + to.y) / 2
        outQuads[outLen++] = to.x
        outQuads[outLen++] = to.y
      } else {
        // Direct straight-line check (midpoint first) on q before copying or fitting.
        const fx = from.x
        const fy = from.y
        const lx = to.x
        const ly = to.y
        const sdx = lx - fx
        const sdy = ly - fy
        const sLenSq = sdx * sdx + sdy * sdy
        if (sLenSq > 1e-10 && Math.abs(sdx) + Math.abs(sdy) >= 1e-6) {
          const invLenSq = 1 / sLenSq
          const tolSq = tolerance * tolerance
          const midQ = ((from.index + trim + (spanLen >> 1)) % count) * 2
          const mpx = q[midQ]! - fx
          const mpy = q[midQ + 1]! - fy
          let mt = (mpx * sdx + mpy * sdy) * invLenSq
          if (mt < 0) mt = 0
          else if (mt > 1) mt = 1
          const mex = mpx - mt * sdx
          const mey = mpy - mt * sdy
          let maxDistSq = mex * mex + mey * mey
          if (maxDistSq <= tolSq) {
            let qIdx = (from.index + trim) % count
            for (let idx = 0; idx < spanLen; idx++) {
              const qi = qIdx * 2
              const px = q[qi]! - fx
              const py = q[qi + 1]! - fy
              let t = (px * sdx + py * sdy) * invLenSq
              if (t < 0) t = 0
              else if (t > 1) t = 1
              const ex = px - t * sdx
              const ey = py - t * sdy
              const dSq = ex * ex + ey * ey
              if (dSq > maxDistSq) {
                maxDistSq = dSq
                if (maxDistSq > tolSq) break
              }
              if (++qIdx === count) qIdx = 0
            }
          }
          if (maxDistSq <= tolSq) {
            const err = Math.sqrt(maxDistSq)
            if (err > maxError) maxError = err
            outQuads = scratch.outQuads = growPreserve(outQuads, outLen, outLen + 6)
            outQuads[outLen++] = fx
            outQuads[outLen++] = fy
            outQuads[outLen++] = 0.5 * (fx + lx)
            outQuads[outLen++] = 0.5 * (fy + ly)
            outQuads[outLen++] = lx
            outQuads[outLen++] = ly
            continue
          }
        }
        const stride = spanLen > 80 ? 2 : 1
        let qIdx = (from.index + trim) % count
        let fitLen = 0
        const uFrom = uAll ? uAll[from.index]! : 0
        for (let idx = 0, d = 0, k = trim; idx < spanLen; idx += stride, d += 2, k += stride) {
          const qi = qIdx * 2
          dataBuf[d] = q[qi]!
          dataBuf[d + 1] = q[qi + 1]!
          if (uAll) {
            let du = uAll[qIdx]! - uFrom
            if (du < 0) du += length
            uBuf[fitLen++] = du
          } else {
            uBuf[fitLen++] = k * spacing
          }
          qIdx += stride
          if (qIdx >= count) qIdx -= count
        }
        if (stride > 1 && (spanLen - 1) % stride !== 0) {
          const lastIdx = (from.index + trim + spanLen - 1) % count
          const qi = lastIdx * 2
          dataBuf[fitLen * 2] = q[qi]!
          dataBuf[fitLen * 2 + 1] = q[qi + 1]!
          if (uAll) {
            let du = uAll[lastIdx]! - uFrom
            if (du < 0) du += length
            uBuf[fitLen++] = du
          } else {
            uBuf[fitLen++] = (trim + spanLen - 1) * spacing
          }
        }
        const fitted = fitSpan(
          dataBuf,
          uBuf,
          fitLen,
          range,
          [from.x, from.y],
          [to.x, to.y],
          tolerance,
          measureError,
          scratch,
          stride > 1 ? 1.02 : 1,
        )
        if (fitted.error > maxError) maxError = fitted.error
        const fq = fitted.quads
        const fqLen = fq.length
        outQuads = scratch.outQuads = growPreserve(outQuads, outLen, outLen + fqLen)
        outQuads.set(fq, outLen)
        outLen += fqLen
      }
    }
    const view = outQuads.subarray(0, outLen)
    quadratics = ownResult ? view.slice() : view
  }
  for (let i = 0, n = quadratics.length; i < n; i += 6) {
    const prev = (i || n) - 6
    quadratics[i] = quadratics[prev + 4]!
    quadratics[i + 1] = quadratics[prev + 5]!
  }
  return { quadratics, maxError }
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
