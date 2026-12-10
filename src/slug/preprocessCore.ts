import type { GlyphRequest, WindfoilBoundingBox, WindfoilGlyphOutline } from '../types.js'
import { throwIfAborted } from '../windfoil/abortable.js'
import {
  readBox,
  readFiniteFloat32,
  readFlatCoordinates,
  type WindfoilGlyphHeader,
  type WindfoilGlyphSource,
  type WindfoilLayerHeader,
  type WindfoilPreprocessOptions,
  type WindfoilPreprocessResult,
  type WindfoilPreprocessStats,
} from '../windfoil/outlineValidation.js'

export const SLUG_ROW_STRIDE = 1
export const SLUG_TARGET_PIECES_PER_BAND = 3
export const SLUG_MAX_BANDS = 32

export type SlugGlyphSource = WindfoilGlyphSource
export type SlugGlyphHeader = WindfoilGlyphHeader
export type SlugLayerHeader = WindfoilLayerHeader
export type SlugPreprocessStats = WindfoilPreprocessStats
export type SlugPreprocessResult = WindfoilPreprocessResult
export type SlugPreprocessOptions = Omit<WindfoilPreprocessOptions, 'orientLayers'> & {
  /** Pack `[c1, c3]` and paired `c2` entries into 128-bit `vec4f` slots (`true` by default). */
  readonly vec4Curves?: boolean
}

function chooseBandCount(pieceCount: number, targetPiecesPerBand: number): number {
  if (pieceCount <= targetPiecesPerBand) return 1
  return Math.min(Math.ceil(pieceCount / targetPiecesPerBand), SLUG_MAX_BANDS)
}

function extremumParameter(start: number, control: number, end: number): number | undefined {
  const secondDifference = start - 2 * control + end
  if (Math.abs(secondDifference) <= 1e-7) return undefined
  const parameter = (start - control) / secondDifference
  return parameter > 1e-4 && parameter < 1 - 1e-4 ? parameter : undefined
}

let scratchPieces = new Float64Array(2048)

function pushSubdividedQuadratic(
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number,
  t: number,
  output: Float64Array,
  at: number,
): number {
  const x01 = x0 + (cx - x0) * t
  const y01 = y0 + (cy - y0) * t
  const x12 = cx + (x1 - cx) * t
  const y12 = cy + (y1 - cy) * t
  const xMid = x01 + (x12 - x01) * t
  const yMid = y01 + (y12 - y01) * t
  output[at] = x0
  output[at + 1] = y0
  output[at + 2] = x01
  output[at + 3] = y01
  output[at + 4] = xMid
  output[at + 5] = yMid
  output[at + 6] = xMid
  output[at + 7] = yMid
  output[at + 8] = x12
  output[at + 9] = y12
  output[at + 10] = x1
  output[at + 11] = y1
  return at + 12
}

function splitOutline(quadratics: ArrayLike<number>, signal: AbortSignal | undefined): number {
  const quadLen = quadratics.length
  const maxOut = quadLen * 3
  if (scratchPieces.length < maxOut) {
    let size = scratchPieces.length
    while (size < maxOut) size *= 2
    scratchPieces = new Float64Array(size)
  }
  const output = scratchPieces
  let at = 0
  for (let offset = 0; offset < quadLen; offset += 6) {
    if (signal && offset % 1536 === 0) throwIfAborted(signal)
    const x0 = quadratics[offset]!,
      y0 = quadratics[offset + 1]!,
      controlX = quadratics[offset + 2]!,
      controlY = quadratics[offset + 3]!,
      x1 = quadratics[offset + 4]!,
      y1 = quadratics[offset + 5]!
    const insideBox =
      controlX >= (x0 < x1 ? x0 : x1) &&
      controlX <= (x0 > x1 ? x0 : x1) &&
      controlY >= (y0 < y1 ? y0 : y1) &&
      controlY <= (y0 > y1 ? y0 : y1)
    const xExtremum = insideBox ? undefined : extremumParameter(x0, controlX, x1)
    const yExtremum = insideBox ? undefined : extremumParameter(y0, controlY, y1)
    if (xExtremum === undefined && yExtremum === undefined) {
      output[at] = x0
      output[at + 1] = y0
      output[at + 2] = controlX
      output[at + 3] = controlY
      output[at + 4] = x1
      output[at + 5] = y1
      at += 6
      continue
    }
    const first =
      xExtremum === undefined
        ? yExtremum!
        : yExtremum === undefined
          ? xExtremum
          : Math.min(xExtremum, yExtremum)
    at = pushSubdividedQuadratic(x0, y0, controlX, controlY, x1, y1, first, output, at)
    if (xExtremum === undefined || yExtremum === undefined || xExtremum === yExtremum) {
      continue
    }
    const parameter = (Math.max(xExtremum, yExtremum) - first) / (1 - first)
    if (!(parameter > 0 && parameter < 1)) {
      continue
    }
    at -= 6
    at = pushSubdividedQuadratic(
      output[at]!,
      output[at + 1]!,
      output[at + 2]!,
      output[at + 3]!,
      output[at + 4]!,
      output[at + 5]!,
      parameter,
      output,
      at,
    )
  }
  return at
}

let bucketCapacity = 64
let hBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
let vBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
const hBucketCounts = new Int32Array(SLUG_MAX_BANDS)
const vBucketCounts = new Int32Array(SLUG_MAX_BANDS)
let boundsScratch = new Float32Array(2048)
let spanFlagsScratch = new Uint8Array(512)
const MAX_ROW_CURVES = 63
const bandClippedScratch = new Float32Array(MAX_ROW_CURVES * 6)
const bandRayMaxScratch = new Float32Array(MAX_ROW_CURVES)
const bandLinearScratch = new Uint8Array(MAX_ROW_CURVES)
const descOrder = new Uint8Array(MAX_ROW_CURVES)
let scratchCurves = new Float32Array(16384)
let scratchRows = new Uint32Array(2048)
const dedupeKey = new Int32Array(4)
const dedupeOffset = new Int32Array(4)
const dedupeStart = new Int32Array(4)

let pCurveLen = 0
let pRowLen = 0
let pCurveOffset = 0

function growSlugScratch<T extends Float32Array | Uint32Array>(
  buf: T,
  Ctor: new (length: number) => T,
  required: number,
  currentLen: number,
  minSize: number,
): T {
  if (required <= buf.length) return buf
  const next = new Ctor(Math.max(buf.length * 2, required, minSize))
  if (currentLen > 0) next.set(buf.subarray(0, currentLen))
  return next
}

function ensureSlugCurveCapacity(required: number, currentLen: number): Float32Array {
  return (scratchCurves = growSlugScratch(scratchCurves, Float32Array, required, currentLen, 16384))
}

function ensureSlugRowCapacity(required: number, currentLen: number): Uint32Array {
  return (scratchRows = growSlugScratch(scratchRows, Uint32Array, required, currentLen, 2048))
}

function clipBandT(v0: number, vc: number, v1: number, target: number, invDv: number): number {
  return invDv !== 0
    ? Math.min(Math.max((target - v0) * invDv, 0), 1)
    : solveMonotoneT(v0, vc, v1, target)
}

function solveMonotoneT(v0: number, vc: number, v1: number, target: number): number {
  const b = v0 - vc
  const a = b - (vc - v1)
  if (Math.abs(a) <= 1e-7) {
    const dv = v1 - v0
    return dv !== 0 ? Math.min(Math.max((target - v0) / dv, 0), 1) : 0
  }
  const c = v0 - target
  const d = Math.sqrt(Math.max(b * b - a * c, 0))
  const q = v0 < v1 ? b - d : b + d
  return Math.abs(q) > 1e-12 ? Math.min(Math.max(c / q, 0), 1) : 0
}

const SLUG_CURVE_START_LIMIT = 1 << 17
const SLUG_CURVE_START_LIMIT_VEC2 = 1 << 18
const SLUG_ALL_LINEAR_BIT = 0x4000
const SLUG_LINEAR_EPS = 1e-6

function throwBandStartLimit(curveStart: number, vec4Curves: boolean): never {
  throw new RangeError(`Slug ${vec4Curves ? 17 : 18}-bit band start limit (${curveStart})`)
}

function packEmptyRow(curveStart: number, vec4Curves: boolean): number {
  const shift = vec4Curves ? 15 : 14
  const limit = vec4Curves ? SLUG_CURVE_START_LIMIT : SLUG_CURVE_START_LIMIT_VEC2
  return curveStart >= limit ? 0 : (curveStart << shift) >>> 0
}

function packBandRow(
  curveStart: number,
  count: number,
  bandUMin: number,
  bandUMax: number,
  uMinGlyph: number,
  uMaxGlyph: number,
  uScale16: number,
  allLinear: boolean,
  vec4Curves: boolean,
): number {
  const shift = vec4Curves ? 15 : 14
  const limit = vec4Curves ? SLUG_CURVE_START_LIMIT : SLUG_CURVE_START_LIMIT_VEC2
  if (curveStart >= limit) throwBandStartLimit(curveStart, vec4Curves)
  const linearBit = vec4Curves && allLinear ? SLUG_ALL_LINEAR_BIT : 0
  if (count === 0 || uScale16 <= 0) {
    return ((curveStart << shift) | linearBit | count) >>> 0
  }
  const qMin = Math.max(0, Math.min(15, Math.floor((bandUMin - uMinGlyph) * uScale16 - 1e-3)))
  const qMax = Math.max(0, Math.min(15, Math.floor((uMaxGlyph - bandUMax) * uScale16 - 1e-3)))
  return ((curveStart << shift) | linearBit | (qMax << 10) | (qMin << 6) | count) >>> 0
}

function pushBuckets(
  data: Int32Array,
  counts: Int32Array,
  stride: number,
  bandCount: number,
  lo: number,
  hi: number,
  origin: number,
  inv: number,
  eps: number,
  piece: number,
): void {
  let first = 0
  let last = 0
  if (bandCount > 1 && inv > 0) {
    const f = Math.floor((lo - eps - origin) * inv)
    const l = Math.floor((hi + eps - origin) * inv)
    const max = bandCount - 1
    first = f < 0 ? 0 : f > max ? max : f
    last = l < 0 ? 0 : l > max ? max : l
  }
  for (let band = first; band <= last; band++) {
    data[band * stride + counts[band]!] = piece
    counts[band] = counts[band]! + 1
  }
}

function emitDirectionalBands(
  bucketData: Int32Array,
  bucketCounts: Int32Array,
  bandCount: number,
  bandOrigin: number,
  bandStep: number,
  epsOrtho: number,
  uMinGlyph: number,
  uMaxGlyph: number,
  uInvSpan: number,
  vec4Curves: boolean,
): number {
  const pieces = scratchPieces
  const bucketStride = bucketCapacity
  let bandedPieces = 0
  let rowLen = pRowLen
  let curveLen = pCurveLen
  const rows = ensureSlugRowCapacity(rowLen + bandCount, rowLen)
  const multiBand = bandCount > 1 && bandStep > 0
  const uScale16 = uInvSpan * 16
  let dedupeCount = 0
  for (let band = 0; band < bandCount; band++) {
    const count = bucketCounts[band]!
    const curveStart = (vec4Curves ? curveLen >>> 2 : curveLen >>> 1) + pCurveOffset
    if (count === 0) {
      rows[rowLen++] = packEmptyRow(curveStart, vec4Curves)
      continue
    }
    const vLo = multiBand ? bandOrigin + band * bandStep - epsOrtho : 0
    const vHi = multiBand ? bandOrigin + (band + 1) * bandStep + epsOrtho : 0
    const bucketBase = band * bucketStride
    let bandUMin = Infinity
    let emitted = 0

    for (let i = 0; i < count; i++) {
      const pieceIdx = bucketData[bucketBase + i]!
      const offset = pieceIdx * 6
      const u0 = pieces[offset]!
      const v0 = pieces[offset + 1]!
      const uc = pieces[offset + 2]!
      const vc = pieces[offset + 3]!
      const u1 = pieces[offset + 4]!
      const v1 = pieces[offset + 5]!

      let q0u = u0,
        q0v = v0,
        q1u = uc,
        q1v = vc,
        q2u = u1,
        q2v = v1

      const collinear = (spanFlagsScratch[pieceIdx]! & 4) !== 0
      if (multiBand) {
        const vMin = v0 < v1 ? v0 : v1
        const vMax = v0 < v1 ? v1 : v0
        if (vMax <= vLo || vMin >= vHi) continue
        if (!(u0 === u1 && u0 === uc) && (vMin < vLo || vMax > vHi)) {
          const rising = v0 < v1
          const loBound = rising ? vLo : vHi
          const hiBound = rising ? vHi : vLo
          const invDv = collinear && v1 !== v0 ? 1 / (v1 - v0) : 0
          const ta = (rising ? v0 < loBound : v0 > loBound)
            ? clipBandT(v0, vc, v1, loBound, invDv)
            : 0
          const tb = (rising ? v1 > hiBound : v1 < hiBound)
            ? clipBandT(v0, vc, v1, hiBound, invDv)
            : 1
          if (!(tb > ta)) continue
          if (ta > 0 || tb < 1) {
            if (collinear) {
              const du = u1 - u0
              q0u = u0 + du * ta
              q2u = u0 + du * tb
              q1u = (q0u + q2u) * 0.5
              q0v = ta === 0 ? v0 : loBound
              q2v = tb === 1 ? v1 : hiBound
              q1v = (q0v + q2v) * 0.5
            } else {
              const ua = 1 - ta
              const ub = 1 - tb
              q0u = ua * ua * u0 + 2 * ua * ta * uc + ta * ta * u1
              q2u = ub * ub * u0 + 2 * ub * tb * uc + tb * tb * u1
              q1u = ua * ub * u0 + (ua * tb + ta * ub) * uc + ta * tb * u1
              q0v = ta === 0 ? v0 : loBound
              q2v = tb === 1 ? v1 : hiBound
              q1v = ua * ub * v0 + (ua * tb + ta * ub) * vc + ta * tb * v1
            }
            if (Math.fround(q0v) === Math.fround(q2v)) continue
          }
        }
      }

      const pieceUMin = q0u < q2u ? q0u : q2u
      const pieceUMax = q0u > q2u ? q0u : q2u
      if (!collinear) {
        const pieceVMin = q0v < q2v ? q0v : q2v
        const pieceVMax = q0v > q2v ? q0v : q2v
        if (q1u < pieceUMin) q1u = pieceUMin
        else if (q1u > pieceUMax) q1u = pieceUMax
        if (q1v < pieceVMin) q1v = pieceVMin
        else if (q1v > pieceVMax) q1v = pieceVMax
      }
      if (pieceUMin < bandUMin) bandUMin = pieceUMin

      // The six-bit row count retains the greatest 63 bounds. An equal later
      // bound keeps its source order and still contributes to bandUMin above.
      const key = Math.fround(pieceUMax)
      let slot = emitted
      let j = emitted
      if (emitted >= MAX_ROW_CURVES) {
        j = MAX_ROW_CURVES - 1
        if (key <= bandRayMaxScratch[j]!) continue
        slot = descOrder[j]!
      } else {
        emitted++
      }

      // Constant-u pieces (e.g. vertical stems in H-bands) yield exact B_u(t) = c1.u in solveLinearStraddle
      // without loading c2 or taking sqrt().
      const linear =
        collinear ||
        Math.fround(q0u) === Math.fround(q2u) ||
        (Math.abs(q0u - 2 * q1u + q2u) <= SLUG_LINEAR_EPS &&
          Math.abs(q0v - 2 * q1v + q2v) <= SLUG_LINEAR_EPS)

      const outOffset = slot * 6
      // Scratch stores [p1.u, p1.v, p3.u, p3.v, p2.u, p2.v] before SoA band emission.
      bandClippedScratch[outOffset] = q0u
      bandClippedScratch[outOffset + 1] = q0v
      bandClippedScratch[outOffset + 2] = q2u
      bandClippedScratch[outOffset + 3] = q2v
      bandClippedScratch[outOffset + 4] = q1u
      bandClippedScratch[outOffset + 5] = q1v
      bandLinearScratch[slot] = linear ? 1 : 0
      while (j > 0 && bandRayMaxScratch[j - 1]! < key) {
        bandRayMaxScratch[j] = bandRayMaxScratch[j - 1]!
        descOrder[j] = descOrder[j - 1]!
        j--
      }
      bandRayMaxScratch[j] = key
      descOrder[j] = slot
    }

    if (emitted === 0) {
      rows[rowLen++] = packEmptyRow(curveStart, vec4Curves)
      continue
    }

    const emitCount = emitted
    let allLinear = vec4Curves
    if (allLinear) {
      for (let i = 0; i < emitCount; i++) {
        if (!bandLinearScratch[i]) {
          allLinear = false
          break
        }
      }
    }
    const c2Floats = vec4Curves ? (allLinear ? 0 : ((emitCount + 1) >>> 1) * 4) : emitCount * 2
    // Emit all endpoint pairs [p1_i, p3_i] contiguously first, then middle controls [p2_i].
    const needLen = curveLen + emitCount * 4 + c2Floats
    const curves =
      needLen <= scratchCurves.length ? scratchCurves : ensureSlugCurveCapacity(needLen, curveLen)
    let curveWrite = curveLen
    for (let i = 0; i < emitCount; i++) {
      const outOffset = descOrder[i]! * 6
      curves[curveWrite] = bandClippedScratch[outOffset]!
      curves[curveWrite + 1] = bandClippedScratch[outOffset + 1]!
      curves[curveWrite + 2] = bandClippedScratch[outOffset + 2]!
      curves[curveWrite + 3] = bandClippedScratch[outOffset + 3]!
      curveWrite += 4
    }
    if (!allLinear) {
      for (let i = 0; i < emitCount; i++) {
        const outOffset = descOrder[i]! * 6
        curves[curveWrite] = bandClippedScratch[outOffset + 4]!
        curves[curveWrite + 1] = bandClippedScratch[outOffset + 5]!
        curveWrite += 2
      }
      if (vec4Curves && (emitCount & 1) !== 0) {
        curves[curveWrite] = 0
        curves[curveWrite + 1] = 0
        curveWrite += 2
      }
    }
    const dKey = (emitCount << 1) | (allLinear ? 1 : 0)
    const floatLen = curveWrite - curveLen
    let rowCurveStart = -1
    if (emitCount <= 8) {
      const firstFloat = curves[curveLen]
      for (let p = Math.max(0, dedupeCount - 4); p < dedupeCount; p++) {
        const slot = p & 3
        if (dedupeKey[slot] !== dKey) continue
        const prevOff = dedupeOffset[slot]!
        if (curves[prevOff] !== firstFloat) continue
        let eq = true
        for (let k = 1; k < floatLen; k++) {
          if (curves[curveLen + k] !== curves[prevOff + k]) {
            eq = false
            break
          }
        }
        if (eq) {
          rowCurveStart = dedupeStart[slot]!
          break
        }
      }
    }
    if (rowCurveStart < 0) {
      rowCurveStart = curveStart
      const slot = dedupeCount & 3
      dedupeKey[slot] = dKey
      dedupeOffset[slot] = curveLen
      dedupeStart[slot] = curveStart
      dedupeCount++
      curveLen = curveWrite
    }
    rows[rowLen++] = packBandRow(
      rowCurveStart,
      emitCount,
      bandUMin,
      bandRayMaxScratch[0]!,
      uMinGlyph,
      uMaxGlyph,
      uScale16,
      allLinear,
      vec4Curves,
    )
    bandedPieces += emitCount
  }
  pRowLen = rowLen
  pCurveLen = curveLen
  return bandedPieces
}

let bRowBase = 0
let bBandCount = 0
let bBandH = 0
let bInvH = 0
let bMono = 0
let bRows = 0
let bPieces = 0

function buildSlugBands(
  quadratics: ArrayLike<number>,
  bbox: WindfoilBoundingBox,
  targetPiecesPerBand: number,
  vec4Curves: boolean,
  signal?: AbortSignal,
): void {
  const pieceLen = splitOutline(quadratics, signal)
  const pieces = scratchPieces
  const monotonePieceCount = pieceLen / 6
  const rowBase = pRowLen
  if (monotonePieceCount === 0) {
    const emptyRow = packEmptyRow(
      (vec4Curves ? pCurveLen >>> 2 : pCurveLen >>> 1) + pCurveOffset,
      vec4Curves,
    )
    const rows = ensureSlugRowCapacity(pRowLen + 2, pRowLen)
    rows[pRowLen++] = emptyRow
    rows[pRowLen++] = emptyRow
    bRowBase = rowBase
    bBandCount = 1 | (1 << 8)
    bBandH = 0
    bInvH = 0
    bMono = 0
    bRows = 2
    bPieces = 0
    return
  }
  if (spanFlagsScratch.length < monotonePieceCount) {
    let size = spanFlagsScratch.length
    while (size < monotonePieceCount) size *= 2
    boundsScratch = new Float32Array(size * 4)
    spanFlagsScratch = new Uint8Array(size)
  }
  if (bucketCapacity < monotonePieceCount) {
    while (bucketCapacity < monotonePieceCount) bucketCapacity *= 2
    hBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
    vBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
  }

  let hActivePieces = 0
  let vActivePieces = 0
  const isFloat32Input = quadratics instanceof Float32Array
  const bounds = boundsScratch
  for (let i = 0; i < monotonePieceCount; i++) {
    const offset = i * 6
    const x0 = pieces[offset]!,
      y0 = pieces[offset + 1]!,
      cx = pieces[offset + 2]!,
      cy = pieces[offset + 3]!,
      x1 = pieces[offset + 4]!,
      y1 = pieces[offset + 5]!
    const bo = i * 4
    bounds[bo] = x0 < x1 ? x0 : x1
    bounds[bo + 1] = x0 > x1 ? x0 : x1
    bounds[bo + 2] = y0 < y1 ? y0 : y1
    bounds[bo + 3] = y0 > y1 ? y0 : y1
    const isLine =
      (Math.abs(x0 - 2 * cx + x1) <= 1e-7 && Math.abs(y0 - 2 * cy + y1) <= 1e-7) ||
      (isFloat32Input && cx === Math.fround((x0 + x1) * 0.5) && cy === Math.fround((y0 + y1) * 0.5))
    const hActive = bounds[bo + 2]! !== bounds[bo + 3]! ? 1 : 0
    const vActive = bounds[bo] !== bounds[bo + 1]! ? 2 : 0
    spanFlagsScratch[i] = hActive | vActive | (isLine ? 4 : 0)
    hActivePieces += hActive
    vActivePieces += vActive >>> 1
  }

  const hBandCount = chooseBandCount(Math.max(hActivePieces, 1), targetPiecesPerBand)
  const vBandCount = chooseBandCount(Math.max(vActivePieces, 1), targetPiecesPerBand)
  const width = bbox[2] - bbox[0]
  const height = bbox[3] - bbox[1]
  const invSpanX = width > 0 ? 1 / width : 0
  const invSpanY = height > 0 ? 1 / height : 0
  const invW = vBandCount * invSpanX
  const invH = hBandCount * invSpanY
  const epsX = width > 0 ? width * 1e-4 : 0
  const epsY = height > 0 ? height * 1e-4 : 0

  hBucketCounts.fill(0, 0, hBandCount)
  vBucketCounts.fill(0, 0, vBandCount)

  const rotY0 = -bbox[2]
  const stride = bucketCapacity
  if (hBandCount === 1 && vBandCount === 1) {
    for (let i = 0; i < monotonePieceCount; i++) {
      const flags = spanFlagsScratch[i]!
      if (flags & 1) hBucketData[hBucketCounts[0]!++] = i
      if (flags & 2) vBucketData[vBucketCounts[0]!++] = i
    }
  } else {
    for (let i = 0; i < monotonePieceCount; i++) {
      const flags = spanFlagsScratch[i]!
      const bo = i * 4
      // Cull horizontal segments from horizontal bands and vertical segments from vertical bands.
      if (flags & 1) {
        pushBuckets(
          hBucketData,
          hBucketCounts,
          stride,
          hBandCount,
          bounds[bo + 2]!,
          bounds[bo + 3]!,
          bbox[1],
          invH,
          epsY,
          i,
        )
      }
      if (flags & 2) {
        pushBuckets(
          vBucketData,
          vBucketCounts,
          stride,
          vBandCount,
          -bounds[bo + 1]!,
          -bounds[bo]!,
          rotY0,
          invW,
          epsX,
          i,
        )
      }
    }
  }

  const hBanded = emitDirectionalBands(
    hBucketData,
    hBucketCounts,
    hBandCount,
    bbox[1],
    height > 0 ? height / hBandCount : 0,
    epsY,
    bbox[0],
    bbox[2],
    invSpanX,
    vec4Curves,
  )
  // Transform into the vertical ray's frame (u, v) = (y, -x) in-place before V-band emission.
  for (let i = 0; i < pieceLen; i += 6) {
    const x0 = pieces[i]!
    const xc = pieces[i + 2]!
    const x1 = pieces[i + 4]!
    pieces[i] = pieces[i + 1]!
    pieces[i + 1] = -x0
    pieces[i + 2] = pieces[i + 3]!
    pieces[i + 3] = -xc
    pieces[i + 4] = pieces[i + 5]!
    pieces[i + 5] = -x1
  }
  const vBanded = emitDirectionalBands(
    vBucketData,
    vBucketCounts,
    vBandCount,
    rotY0,
    width > 0 ? width / vBandCount : 0,
    epsX,
    bbox[1],
    bbox[3],
    invSpanY,
    vec4Curves,
  )

  bRowBase = rowBase
  bBandCount = hBandCount | (vBandCount << 8)
  bBandH = invW
  bInvH = invH
  bMono = monotonePieceCount
  bRows = hBandCount + vBandCount
  bPieces = hBanded + vBanded
}

interface NormalizedOutline {
  readonly unitsPerEm: number
  readonly ascent: number
  readonly descent: number
  readonly bbox: WindfoilBoundingBox
  readonly quadratics: ArrayLike<number>
  readonly layers?: ReturnType<NonNullable<SlugPreprocessOptions['normalizeLayers']>>
  readonly clipBox?: WindfoilBoundingBox
}

function normalizeOutline(
  value: unknown,
  index: number,
  normalizeLayers?: SlugPreprocessOptions['normalizeLayers'],
): NormalizedOutline {
  const prefix = `sources[${index}].outline`
  if (typeof value !== 'object' || value === null) {
    throw new TypeError(`${prefix} must be an object`)
  }
  const outline = value as {
    readonly unitsPerEm?: unknown
    readonly ascent?: unknown
    readonly descent?: unknown
    readonly bbox?: unknown
    readonly quadratics?: unknown
    readonly layers?: unknown
    readonly clipBox?: unknown
  }
  const unitsPerEm = readFiniteFloat32(outline.unitsPerEm, `${prefix}.unitsPerEm`)
  if (unitsPerEm <= 0) throw new RangeError(`${prefix}.unitsPerEm must be positive`)
  const ascent = readFiniteFloat32(outline.ascent, `${prefix}.ascent`)
  const descent = readFiniteFloat32(outline.descent, `${prefix}.descent`)
  const bbox = readBox(outline.bbox, `${prefix}.bbox`)
  const quadratics = readFlatCoordinates(outline.quadratics, `${prefix}.quadratics`)
  if (quadratics.length % 6 !== 0) {
    throw new RangeError(`${prefix}.quadratics length must be a multiple of 6`)
  }
  const clipBox =
    outline.clipBox === undefined ? undefined : readBox(outline.clipBox, `${prefix}.clipBox`)
  const base: NormalizedOutline = { unitsPerEm, ascent, descent, bbox, quadratics }
  if (outline.layers === undefined && clipBox === undefined) return base
  const flatQuadratics = Array.isArray(quadratics)
    ? (quadratics as readonly number[])
    : Array.from(quadratics)
  const layers = normalizeLayers?.(outline.layers ?? [], flatQuadratics, bbox, unitsPerEm, prefix)
  return {
    ...base,
    quadratics: flatQuadratics,
    ...(layers ? { layers } : {}),
    ...(clipBox ? { clipBox } : {}),
  }
}

function equalValues(left: unknown, right: unknown): boolean {
  if (left === right) return true
  if (typeof left !== 'object' || !left || typeof right !== 'object' || !right) return false
  if (Array.isArray(left) !== Array.isArray(right)) return false
  const a = left as Record<string, unknown>,
    b = right as Record<string, unknown>
  let countA = 0
  for (const k in a) {
    if (k !== 'paintLabel' && a[k] !== undefined) {
      if (!equalValues(a[k], b[k])) return false
      countA++
    }
  }
  let countB = 0
  for (const k in b) if (k !== 'paintLabel' && b[k] !== undefined) countB++
  return countA === countB
}

function outlinesEqual(left: NormalizedOutline, right: NormalizedOutline): boolean {
  if (
    left.unitsPerEm !== right.unitsPerEm ||
    left.ascent !== right.ascent ||
    left.descent !== right.descent ||
    !equalValues(left.bbox, right.bbox) ||
    left.quadratics.length !== right.quadratics.length
  ) {
    return false
  }
  for (let index = 0; index < left.quadratics.length; index++) {
    if (left.quadratics[index] !== right.quadratics[index]) return false
  }
  return equalValues(left.layers, right.layers) && equalValues(left.clipBox, right.clipBox)
}

export type { GlyphRequest, WindfoilBoundingBox, WindfoilGlyphOutline }

/** @internal Precomputed vec4 Slug bands tuple for a single glyph, relative to `curveStart = 0`. */
export type PrecomputedSlugBands = readonly [
  targetPiecesPerBand: number,
  curves: Float32Array,
  rows: Uint32Array,
  bandCount: number,
  bandH: number,
  invH: number,
  monotonePieceCount: number,
  bandRows: number,
  bandedPieces: number,
]

const PRECOMPUTED_SLUG_MAP = Symbol.for('ultraTextPrecomputedSlugMap')

/** @internal Precomputes vec4 Slug bands for one glyph into shared scratch views (copy before next call). */
export function precomputeVec4SlugGlyphBandsView(
  quadratics: Float32Array,
  bbox: WindfoilBoundingBox,
  targetPiecesPerBand: number,
): PrecomputedSlugBands {
  pCurveLen = 0
  pRowLen = 0
  pCurveOffset = 0
  buildSlugBands(quadratics, bbox, targetPiecesPerBand, true)
  return [
    targetPiecesPerBand,
    scratchCurves.subarray(0, pCurveLen),
    scratchRows.subarray(0, pRowLen),
    bBandCount,
    bBandH,
    bInvH,
    bMono,
    bRows,
    bPieces,
  ]
}

/** @internal Precomputes vec4 Slug bands for one glyph into tightly-sized buffers. */
export function precomputeVec4SlugGlyphBands(
  quadratics: Float32Array,
  bbox: WindfoilBoundingBox,
  targetPiecesPerBand: number,
): PrecomputedSlugBands {
  const view = precomputeVec4SlugGlyphBandsView(quadratics, bbox, targetPiecesPerBand)
  return [
    view[0],
    view[1].slice(),
    view[2].slice(),
    view[3],
    view[4],
    view[5],
    view[6],
    view[7],
    view[8],
  ]
}

/**
 * Splits outlines into monotone pieces and packs bidirectional horizontal + vertical Slug
 * bands with endpoint-first `[p1, p3, p2]` layout and orthogonal degenerate culling.
 */
export function preprocessSlugGlyphs(
  sources: readonly SlugGlyphSource[],
  options: SlugPreprocessOptions = {},
): SlugPreprocessResult {
  return preprocessSlugGlyphsBatch(sources, options, 0, 0)
}

export function preprocessSlugGlyphsBatch(
  sources: readonly SlugGlyphSource[],
  options: SlugPreprocessOptions = {},
  curveFloatOffset = 0,
  rowUintOffset = 0,
): SlugPreprocessResult {
  throwIfAborted(options.signal)
  if (!Array.isArray(sources)) throw new TypeError('sources must be an array')
  const targetPiecesPerBand =
    options.targetPiecesPerBand === undefined
      ? SLUG_TARGET_PIECES_PER_BAND
      : readFiniteFloat32(options.targetPiecesPerBand, 'options.targetPiecesPerBand')
  if (!(targetPiecesPerBand > 0)) throw new RangeError('targetPiecesPerBand must be positive')

  const keyToIndex = new Map<string, number>()
  const uniqueKeys: string[] = []
  const uniqueOutlines: NormalizedOutline[] = []
  const uniqueRaws: unknown[] = []
  let estimatedQuadFloats = 0
  let estimatedLayers = 0
  for (let index = 0; index < sources.length; index++) {
    throwIfAborted(options.signal)
    const raw = (sources as readonly unknown[])[index] as
      { readonly request?: unknown; readonly outline?: unknown } | null | undefined
    if (!raw || typeof raw !== 'object') throw new TypeError(`sources[${index}] invalid`)
    if (!raw.request || typeof raw.request !== 'object') {
      throw new TypeError(`sources[${index}].request invalid`)
    }
    const key = (raw.request as { readonly key?: unknown }).key
    if (typeof key !== 'string' || key.length === 0) {
      throw new TypeError(`sources[${index}].request.key invalid`)
    }
    const existingIdx = keyToIndex.get(key)
    if (existingIdx !== undefined) {
      if (raw.outline !== undefined && uniqueRaws[existingIdx] === raw.outline) continue
      const outline = normalizeOutline(raw.outline, index, options.normalizeLayers)
      if (!outlinesEqual(uniqueOutlines[existingIdx]!, outline)) {
        throw new Error(`Duplicate glyph key "${key}" has conflicting outlines`)
      }
      continue
    }
    const outline = normalizeOutline(raw.outline, index, options.normalizeLayers)
    keyToIndex.set(key, uniqueKeys.length)
    uniqueKeys.push(key)
    uniqueOutlines.push(outline)
    uniqueRaws.push(raw.outline)
    if (outline.layers !== undefined) {
      estimatedLayers += outline.layers.length
      for (const layer of outline.layers) estimatedQuadFloats += layer.quadratics.length
    } else {
      estimatedLayers++
      estimatedQuadFloats += outline.quadratics.length
    }
  }

  const vec4Curves = options.vec4Curves !== false
  if ((curveFloatOffset & (vec4Curves ? 3 : 1)) !== 0) {
    throw new RangeError(`curveFloatOffset alignment (${vec4Curves ? 4 : 2})`)
  }

  const order = new Int32Array(uniqueKeys.length)
  for (let i = 0; i < order.length; i++) order[i] = i
  if (order.length > 1) {
    order.sort((a, b) =>
      uniqueKeys[a]! < uniqueKeys[b]! ? -1 : uniqueKeys[a]! > uniqueKeys[b]! ? 1 : 0,
    )
  }
  ensureSlugCurveCapacity(Math.ceil(estimatedQuadFloats * 8), 0)
  ensureSlugRowCapacity(estimatedLayers * 32, 0)
  pCurveLen = 0
  pRowLen = 0
  pCurveOffset = vec4Curves ? curveFloatOffset >>> 2 : curveFloatOffset >>> 1
  const glyphs = new Map<string, SlugGlyphHeader>()
  let totalMonotonePieces = 0
  let totalBands = 0
  let totalBandedPieces = 0
  let totalPaintLayers = 0
  let layered = false
  const precomputedMap =
    vec4Curves && !options.normalizeLayers
      ? (globalThis as Record<symbol, WeakMap<object, PrecomputedSlugBands> | undefined>)[
          PRECOMPUTED_SLUG_MAP
        ]
      : undefined

  const packBand = (quads: ArrayLike<number>, bbox: WindfoilBoundingBox): void => {
    buildSlugBands(quads, bbox, targetPiecesPerBand, vec4Curves, options.signal)
    totalMonotonePieces += bMono
    totalBands += bRows
    totalBandedPieces += bPieces
  }

  const setHeader = (
    key: string,
    outline: NormalizedOutline,
    rowBase: number,
    bandCount: number,
    bandH: number,
    invH: number,
    monotonePieceCount: number,
    layers?: SlugLayerHeader[],
  ) =>
    glyphs.set(key, {
      rowBase,
      bandCount,
      bandH,
      invH,
      unitsPerEm: outline.unitsPerEm,
      ascent: outline.ascent,
      descent: outline.descent,
      bbox: outline.bbox,
      monotonePieceCount,
      ...(layers ? { layers } : {}),
      ...(outline.clipBox ? { clipBox: outline.clipBox } : {}),
    })

  for (const entryIndex of order) {
    throwIfAborted(options.signal)
    const key = uniqueKeys[entryIndex]!
    const outline = uniqueOutlines[entryIndex]!
    if (outline.layers !== undefined) {
      layered = true
      const layerHeaders: SlugLayerHeader[] = []
      let glyphPieces = 0
      for (const layer of outline.layers) {
        packBand(layer.quadratics, layer.bbox)
        glyphPieces += bMono
        totalPaintLayers++
        layerHeaders.push({
          rowBase: bRowBase + rowUintOffset,
          bandCount: bBandCount,
          bandH: bBandH,
          invH: bInvH,
          bbox: layer.bbox,
          monotonePieceCount: bMono,
          paintKind: layer.paintKind,
          rgba: layer.rgba,
          paint: layer.paint,
          paintLabel: layer.paintLabel,
        })
      }
      const first = layerHeaders[0]
      setHeader(
        key,
        outline,
        first?.rowBase ?? pRowLen + rowUintOffset,
        first ? 1 : 0,
        first?.bandH ?? 0,
        first?.invH ?? 0,
        glyphPieces,
        layerHeaders,
      )
      continue
    }

    const pre =
      precomputedMap && !outline.clipBox
        ? precomputedMap.get(uniqueRaws[entryIndex] as object)
        : undefined
    if (pre?.[0] === targetPiecesPerBand) {
      const rowBase = pRowLen
      const curveLenBefore = pCurveLen
      const srcCurves = pre[1]
      const srcRows = pre[2]
      const cLen = srcCurves.length
      const rLen = srcRows.length
      if (cLen > 0) {
        ensureSlugCurveCapacity(curveLenBefore + cLen, curveLenBefore).set(
          srcCurves,
          curveLenBefore,
        )
        pCurveLen = curveLenBefore + cLen
      }
      const dstRows = ensureSlugRowCapacity(rowBase + rLen, rowBase)
      const curveDelta = (curveLenBefore >>> 2) + pCurveOffset
      for (let i = 0; i < rLen; i++) {
        const w = srcRows[i]!
        const newStart = (w >>> 15) + curveDelta
        if (newStart >= SLUG_CURVE_START_LIMIT) {
          if ((w & 0x3f) !== 0) throwBandStartLimit(newStart, true)
          dstRows[rowBase + i] = 0
        } else {
          dstRows[rowBase + i] = ((newStart << 15) | (w & 0x7fff)) >>> 0
        }
      }
      pRowLen = rowBase + rLen
      totalMonotonePieces += pre[6]
      totalBands += pre[7]
      totalBandedPieces += pre[8]
      bRowBase = rowBase
      bBandCount = pre[3]
      bBandH = pre[4]
      bInvH = pre[5]
      bMono = pre[6]
    } else {
      packBand(outline.quadratics, outline.bbox)
    }
    if (bMono > 0) totalPaintLayers++
    setHeader(key, outline, bRowBase + rowUintOffset, bBandCount, bBandH, bInvH, bMono)
  }

  const result: SlugPreprocessResult = {
    layered,
    curves: scratchCurves.slice(0, pCurveLen),
    rows: scratchRows.slice(0, pRowLen),
    glyphs,
    stats: {
      paintLayers: totalPaintLayers,
      uniqueGlyphs: uniqueKeys.length,
      monotonePieces: totalMonotonePieces,
      bandCount: totalBands,
      bandedPieces: totalBandedPieces,
      duplication: totalMonotonePieces > 0 ? totalBandedPieces / totalMonotonePieces : 0,
    },
  }
  if (!vec4Curves) {
    Object.defineProperty(result, Symbol.for('ultraTextVec2Curves'), { value: true })
  }
  return result
}
