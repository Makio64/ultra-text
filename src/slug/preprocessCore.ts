import type { GlyphRequest, WindfoilBoundingBox, WindfoilGlyphOutline } from '../types.js'
import {
  readBox,
  readFiniteFloat32,
  readFlatNumbers,
  type WindfoilGlyphHeader,
  type WindfoilGlyphSource,
  type WindfoilLayerHeader,
  type WindfoilPreprocessOptions,
  type WindfoilPreprocessResult,
  type WindfoilPreprocessStats,
} from '../windfoil/outlineValidation.js'

export const SLUG_ROW_STRIDE = 1
export const SLUG_TARGET_PIECES_PER_BAND = 1.5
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

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw signal.reason ?? new DOMException('Slug preprocessing was aborted', 'AbortError')
  }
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

let scratchPieces = new Float64Array(1024)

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
    if (offset % 1536 === 0) throwIfAborted(signal)
    const x0 = quadratics[offset]!,
      y0 = quadratics[offset + 1]!,
      controlX = quadratics[offset + 2]!,
      controlY = quadratics[offset + 3]!,
      x1 = quadratics[offset + 4]!,
      y1 = quadratics[offset + 5]!
    if (
      controlX >= (x0 < x1 ? x0 : x1) &&
      controlX <= (x0 > x1 ? x0 : x1) &&
      controlY >= (y0 < y1 ? y0 : y1) &&
      controlY <= (y0 > y1 ? y0 : y1)
    ) {
      output[at] = x0
      output[at + 1] = y0
      output[at + 2] = controlX
      output[at + 3] = controlY
      output[at + 4] = x1
      output[at + 5] = y1
      at += 6
      continue
    }
    const xExtremum = extremumParameter(x0, controlX, x1)
    const yExtremum = extremumParameter(y0, controlY, y1)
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
    if (xExtremum === undefined || yExtremum === undefined || xExtremum === yExtremum) {
      at = pushSubdividedQuadratic(x0, y0, controlX, controlY, x1, y1, first, output, at)
      continue
    }
    const parameter = (Math.max(xExtremum, yExtremum) - first) / (1 - first)
    if (!(parameter > 0 && parameter < 1)) {
      at = pushSubdividedQuadratic(x0, y0, controlX, controlY, x1, y1, first, output, at)
      continue
    }
    const x01 = x0 + (controlX - x0) * first
    const y01 = y0 + (controlY - y0) * first
    const x12 = controlX + (x1 - controlX) * first
    const y12 = controlY + (y1 - controlY) * first
    const xMid = x01 + (x12 - x01) * first
    const yMid = y01 + (y12 - y01) * first
    output[at] = x0
    output[at + 1] = y0
    output[at + 2] = x01
    output[at + 3] = y01
    output[at + 4] = xMid
    output[at + 5] = yMid
    at = pushSubdividedQuadratic(xMid, yMid, x12, y12, x1, y1, parameter, output, at + 6)
  }
  return at
}

let bucketCapacity = 64
let hBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
let vBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
const hBucketCounts = new Int32Array(SLUG_MAX_BANDS)
const vBucketCounts = new Int32Array(SLUG_MAX_BANDS)
let xMinScratch = new Float32Array(256)
let xMaxScratch = new Float32Array(256)
let yMinScratch = new Float32Array(256)
let yMaxScratch = new Float32Array(256)
let spanFlagsScratch = new Uint8Array(256)
let collinearScratch = new Uint8Array(256)
const MAX_ROW_CURVES = 63
const bandClippedScratch = new Float32Array(MAX_ROW_CURVES * 6)
const bandRayMaxScratch = new Float32Array(MAX_ROW_CURVES)
const bandLinearScratch = new Uint8Array(MAX_ROW_CURVES)
const descOrder = new Uint8Array(MAX_ROW_CURVES)
let scratchCurves = new Float32Array(1024)
let scratchRows = new Uint32Array(256)

interface PackedSlugBuffers {
  curveLen: number
  rowLen: number
  curveStartOffset: number
}

function ensureSlugCurveCapacity(required: number, currentLen: number): Float32Array {
  if (required <= scratchCurves.length) return scratchCurves
  const next = new Float32Array(Math.max(scratchCurves.length * 2, required, 1024))
  if (currentLen > 0) next.set(scratchCurves.subarray(0, currentLen))
  scratchCurves = next
  return next
}

function ensureSlugRowCapacity(required: number, currentLen: number): Uint32Array {
  if (required <= scratchRows.length) return scratchRows
  const next = new Uint32Array(Math.max(scratchRows.length * 2, required, 256))
  if (currentLen > 0) next.set(scratchRows.subarray(0, currentLen))
  scratchRows = next
  return next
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

function packBandRow(
  curveStart: number,
  count: number,
  bandUMin: number,
  bandUMax: number,
  uMinGlyph: number,
  uMaxGlyph: number,
  uInvSpan: number,
  allLinear: boolean,
  vec4Curves: boolean,
): number {
  const shift = vec4Curves ? 15 : 14
  const limit = vec4Curves ? SLUG_CURVE_START_LIMIT : SLUG_CURVE_START_LIMIT_VEC2
  if (curveStart >= limit) {
    throw new RangeError(
      `Slug curve buffer exceeded ${vec4Curves ? 17 : 18}-bit band start limit (${curveStart} >= ${limit})`,
    )
  }
  const linearBit = vec4Curves && allLinear ? SLUG_ALL_LINEAR_BIT : 0
  if (count === 0 || uInvSpan <= 0) {
    return ((curveStart << shift) | linearBit | count) >>> 0
  }
  const qMin = Math.max(0, Math.min(15, Math.floor((bandUMin - uMinGlyph) * uInvSpan * 16 - 1e-3)))
  const qMax = Math.max(0, Math.min(15, Math.floor((uMaxGlyph - bandUMax) * uInvSpan * 16 - 1e-3)))
  return ((curveStart << shift) | linearBit | (qMax << 10) | (qMin << 6) | count) >>> 0
}

function emitDirectionalBands(
  pieces: Float64Array,
  bucketData: Int32Array,
  bucketCounts: Int32Array,
  bucketStride: number,
  bandCount: number,
  bandOrigin: number,
  bandStep: number,
  epsOrtho: number,
  uMinGlyph: number,
  uMaxGlyph: number,
  uInvSpan: number,
  rotated: boolean,
  vec4Curves: boolean,
  packed: PackedSlugBuffers,
): number {
  let bandedPieces = 0
  let rowLen = packed.rowLen
  let curveLen = packed.curveLen
  const rows = ensureSlugRowCapacity(rowLen + bandCount, rowLen)
  const startShift = vec4Curves ? 15 : 14
  const startLimit = vec4Curves ? SLUG_CURVE_START_LIMIT : SLUG_CURVE_START_LIMIT_VEC2
  for (let band = 0; band < bandCount; band++) {
    const count = bucketCounts[band]!
    const curveStart = (vec4Curves ? curveLen >>> 2 : curveLen >>> 1) + packed.curveStartOffset
    const emptyRow = curveStart >= startLimit ? 0 : (curveStart << startShift) >>> 0
    if (count === 0) {
      rows[rowLen++] = emptyRow
      continue
    }
    const vLo = bandOrigin + band * bandStep - epsOrtho
    const vHi = bandOrigin + (band + 1) * bandStep + epsOrtho
    const bucketBase = band * bucketStride
    let bandUMin = Infinity
    let emitted = 0

    for (let i = 0; i < count; i++) {
      const pieceIdx = bucketData[bucketBase + i]!
      const offset = pieceIdx * 6
      // Transform into the ray's frame: (u, v) = (x, y) for H-bands, (y, -x) for V-bands.
      const u0 = rotated ? pieces[offset + 1]! : pieces[offset]!
      const v0 = rotated ? -pieces[offset]! : pieces[offset + 1]!
      const uc = rotated ? pieces[offset + 3]! : pieces[offset + 2]!
      const vc = rotated ? -pieces[offset + 2]! : pieces[offset + 3]!
      const u1 = rotated ? pieces[offset + 5]! : pieces[offset + 4]!
      const v1 = rotated ? -pieces[offset + 4]! : pieces[offset + 5]!

      let q0u = u0,
        q0v = v0,
        q1u = uc,
        q1v = vc,
        q2u = u1,
        q2v = v1

      const vMin = v0 < v1 ? v0 : v1
      const vMax = v0 < v1 ? v1 : v0
      const collinear = collinearScratch[pieceIdx] === 1
      if (bandCount > 1 && bandStep > 0) {
        if (vMax <= vLo || vMin >= vHi) continue
        if (!(u0 === u1 && u0 === uc) && (vMin < vLo || vMax > vHi)) {
          const rising = v0 < v1
          let ta: number
          let tb: number
          if (collinear && v1 !== v0) {
            const invDv = 1 / (v1 - v0)
            ta = rising
              ? v0 < vLo
                ? Math.min(Math.max((vLo - v0) * invDv, 0), 1)
                : 0
              : v0 > vHi
                ? Math.min(Math.max((vHi - v0) * invDv, 0), 1)
                : 0
            tb = rising
              ? v1 > vHi
                ? Math.min(Math.max((vHi - v0) * invDv, 0), 1)
                : 1
              : v1 < vLo
                ? Math.min(Math.max((vLo - v0) * invDv, 0), 1)
                : 1
          } else {
            ta = rising
              ? v0 < vLo
                ? solveMonotoneT(v0, vc, v1, vLo)
                : 0
              : v0 > vHi
                ? solveMonotoneT(v0, vc, v1, vHi)
                : 0
            tb = rising
              ? v1 > vHi
                ? solveMonotoneT(v0, vc, v1, vHi)
                : 1
              : v1 < vLo
                ? solveMonotoneT(v0, vc, v1, vLo)
                : 1
          }
          if (!(tb > ta)) continue
          if (ta > 0 || tb < 1) {
            if (collinear) {
              const du = u1 - u0
              q0u = Math.fround(u0 + du * ta)
              q0v = Math.fround(ta === 0 ? v0 : rising ? vLo : vHi)
              q2u = Math.fround(u0 + du * tb)
              q2v = Math.fround(tb === 1 ? v1 : rising ? vHi : vLo)
              q1u = (q0u + q2u) * 0.5
              q1v = (q0v + q2v) * 0.5
            } else {
              const ua = 1 - ta
              const ub = 1 - tb
              q0u = ua * ua * u0 + 2 * ua * ta * uc + ta * ta * u1
              q0v = ta === 0 ? v0 : rising ? vLo : vHi
              q2u = ub * ub * u0 + 2 * ub * tb * uc + tb * tb * u1
              q2v = tb === 1 ? v1 : rising ? vHi : vLo
              q1u = ua * ub * u0 + (ua * tb + ta * ub) * uc + ta * tb * u1
              q1v = ua * ub * v0 + (ua * tb + ta * ub) * vc + ta * tb * v1
            }
            if (Math.fround(q0v) === Math.fround(q2v)) continue
          }
        }
      }

      const pieceUMin = q0u < q2u ? q0u : q2u
      const pieceUMax = q0u > q2u ? q0u : q2u
      const pieceVMin = q0v < q2v ? q0v : q2v
      const pieceVMax = q0v > q2v ? q0v : q2v
      if (q1u < pieceUMin) q1u = pieceUMin
      else if (q1u > pieceUMax) q1u = pieceUMax
      if (q1v < pieceVMin) q1v = pieceVMin
      else if (q1v > pieceVMax) q1v = pieceVMax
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
      rows[rowLen++] = emptyRow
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
    const curves = ensureSlugCurveCapacity(curveLen + emitCount * 4 + c2Floats, curveLen)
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
    curveLen = curveWrite
    rows[rowLen++] = packBandRow(
      curveStart,
      emitCount,
      bandUMin,
      bandRayMaxScratch[0]!,
      uMinGlyph,
      uMaxGlyph,
      uInvSpan,
      allLinear,
      vec4Curves,
    )
    bandedPieces += emitCount
  }
  packed.rowLen = rowLen
  packed.curveLen = curveLen
  return bandedPieces
}

function buildSlugBands(
  quadratics: ArrayLike<number>,
  bbox: WindfoilBoundingBox,
  targetPiecesPerBand: number,
  vec4Curves: boolean,
  packed: PackedSlugBuffers,
  signal?: AbortSignal,
): {
  rowBase: number
  bandCount: number
  bandH: number
  invH: number
  monotonePieceCount: number
  bandRows: number
  bandedPieces: number
} {
  const pieceLen = splitOutline(quadratics, signal)
  const pieces = scratchPieces
  const monotonePieceCount = pieceLen / 6
  const rowBase = packed.rowLen
  if (monotonePieceCount === 0) {
    const emptyStart =
      (vec4Curves ? packed.curveLen >>> 2 : packed.curveLen >>> 1) + packed.curveStartOffset
    const emptyRow = vec4Curves
      ? emptyStart >= SLUG_CURVE_START_LIMIT
        ? 0
        : (emptyStart << 15) >>> 0
      : emptyStart >= SLUG_CURVE_START_LIMIT_VEC2
        ? 0
        : (emptyStart << 14) >>> 0
    const rows = ensureSlugRowCapacity(packed.rowLen + 2, packed.rowLen)
    rows[packed.rowLen++] = emptyRow
    rows[packed.rowLen++] = emptyRow
    return {
      rowBase,
      bandCount: 1 | (1 << 8),
      bandH: 0,
      invH: 0,
      monotonePieceCount: 0,
      bandRows: 2,
      bandedPieces: 0,
    }
  }
  if (xMinScratch.length < monotonePieceCount) {
    let size = xMinScratch.length
    while (size < monotonePieceCount) size *= 2
    xMinScratch = new Float32Array(size)
    xMaxScratch = new Float32Array(size)
    yMinScratch = new Float32Array(size)
    yMaxScratch = new Float32Array(size)
    spanFlagsScratch = new Uint8Array(size)
    collinearScratch = new Uint8Array(size)
  }
  if (bucketCapacity < monotonePieceCount) {
    while (bucketCapacity < monotonePieceCount) bucketCapacity *= 2
    hBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
    vBucketData = new Int32Array(SLUG_MAX_BANDS * bucketCapacity)
  }

  let hActivePieces = 0
  let vActivePieces = 0
  const isFloat32Input = quadratics instanceof Float32Array
  for (let i = 0; i < monotonePieceCount; i++) {
    const offset = i * 6
    const x0 = pieces[offset]!,
      y0 = pieces[offset + 1]!,
      cx = pieces[offset + 2]!,
      cy = pieces[offset + 3]!,
      x1 = pieces[offset + 4]!,
      y1 = pieces[offset + 5]!
    const xMinF = Math.fround(x0 < x1 ? x0 : x1)
    const xMaxF = Math.fround(x0 > x1 ? x0 : x1)
    const yMinF = Math.fround(y0 < y1 ? y0 : y1)
    const yMaxF = Math.fround(y0 > y1 ? y0 : y1)
    xMinScratch[i] = xMinF
    xMaxScratch[i] = xMaxF
    yMinScratch[i] = yMinF
    yMaxScratch[i] = yMaxF
    const isLine =
      (Math.abs(x0 - 2 * cx + x1) <= 1e-7 && Math.abs(y0 - 2 * cy + y1) <= 1e-7) ||
      (isFloat32Input && cx === Math.fround((x0 + x1) * 0.5) && cy === Math.fround((y0 + y1) * 0.5))
    collinearScratch[i] = isLine ? 1 : 0
    const hActive = yMinF !== yMaxF ? 1 : 0
    const vActive = xMinF !== xMaxF ? 2 : 0
    spanFlagsScratch[i] = hActive | vActive
    hActivePieces += hActive
    vActivePieces += vActive >>> 1
  }

  const width = bbox[2] - bbox[0]
  const height = bbox[3] - bbox[1]
  const invSpanX = width > 0 ? 1 / width : 0
  const invSpanY = height > 0 ? 1 / height : 0
  const hBandCount = chooseBandCount(Math.max(hActivePieces, 1), targetPiecesPerBand)
  const vBandCount = chooseBandCount(Math.max(vActivePieces, 1), targetPiecesPerBand)
  const invW = vBandCount * invSpanX
  const invH = hBandCount * invSpanY
  const epsX = width > 0 ? width * 1e-4 : 0
  const epsY = height > 0 ? height * 1e-4 : 0

  hBucketCounts.fill(0, 0, hBandCount)
  vBucketCounts.fill(0, 0, vBandCount)

  const rotY0 = -bbox[2]
  const stride = bucketCapacity
  const hOrigin = bbox[1]
  const hMax = hBandCount - 1
  const vMax = vBandCount - 1
  const hasHInv = invH > 0
  const hasVInv = invW > 0
  for (let i = 0; i < monotonePieceCount; i++) {
    const flags = spanFlagsScratch[i]!
    // Cull horizontal segments from horizontal bands (zero Y span never crosses a horizontal ray).
    if (flags & 1) {
      let firstH = 0
      let lastH = 0
      if (hBandCount > 1 && hasHInv) {
        const f = Math.floor((yMinScratch[i]! - epsY - hOrigin) * invH)
        const l = Math.floor((yMaxScratch[i]! + epsY - hOrigin) * invH)
        firstH = f < 0 ? 0 : f > hMax ? hMax : f
        lastH = l < 0 ? 0 : l > hMax ? hMax : l
      }
      for (let band = firstH; band <= lastH; band++) {
        const idx = hBucketCounts[band]!
        hBucketData[band * stride + idx] = i
        hBucketCounts[band] = idx + 1
      }
    }

    // Cull vertical segments from vertical bands (zero X span never crosses a vertical ray).
    if (flags & 2) {
      let firstV = 0
      let lastV = 0
      if (vBandCount > 1 && hasVInv) {
        const f = Math.floor((-xMaxScratch[i]! - epsX - rotY0) * invW)
        const l = Math.floor((-xMinScratch[i]! + epsX - rotY0) * invW)
        firstV = f < 0 ? 0 : f > vMax ? vMax : f
        lastV = l < 0 ? 0 : l > vMax ? vMax : l
      }
      for (let band = firstV; band <= lastV; band++) {
        const idx = vBucketCounts[band]!
        vBucketData[band * stride + idx] = i
        vBucketCounts[band] = idx + 1
      }
    }
  }

  const hBanded = emitDirectionalBands(
    pieces,
    hBucketData,
    hBucketCounts,
    stride,
    hBandCount,
    bbox[1],
    height > 0 ? height / hBandCount : 0,
    epsY,
    bbox[0],
    bbox[2],
    invSpanX,
    false,
    vec4Curves,
    packed,
  )
  const vBanded = emitDirectionalBands(
    pieces,
    vBucketData,
    vBucketCounts,
    stride,
    vBandCount,
    rotY0,
    width > 0 ? width / vBandCount : 0,
    epsX,
    bbox[1],
    bbox[3],
    invSpanY,
    true,
    vec4Curves,
    packed,
  )

  return {
    rowBase,
    bandCount: hBandCount | (vBandCount << 8),
    bandH: invW,
    invH,
    monotonePieceCount,
    bandRows: hBandCount + vBandCount,
    bandedPieces: hBanded + vBanded,
  }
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

function readQuadraticsFast(value: unknown, label: string): ArrayLike<number> {
  if (value instanceof Float32Array) {
    let check = 0
    const len = value.length
    let i = 0
    for (const end = len - 3; i < end; i += 4) {
      const v0 = value[i]!
      const v1 = value[i + 1]!
      const v2 = value[i + 2]!
      const v3 = value[i + 3]!
      check += v0 - v0 + (v1 - v1) + (v2 - v2) + (v3 - v3)
    }
    for (; i < len; i++) {
      const v = value[i]!
      check += v - v
    }
    if (!Number.isNaN(check)) return value
  } else if (value instanceof Float64Array || Array.isArray(value)) {
    const list = value as ArrayLike<unknown>
    let valid = true
    for (let i = 0, len = list.length; i < len; i++) {
      const item = list[i]
      if (typeof item !== 'number') {
        valid = false
        break
      }
      const f = Math.fround(item)
      if (f - f !== 0) {
        valid = false
        break
      }
    }
    if (valid) return list as ArrayLike<number>
  }
  return readFlatNumbers(value, label)
}

function normalizeOutline(
  value: unknown,
  label: string,
  normalizeLayers?: SlugPreprocessOptions['normalizeLayers'],
): NormalizedOutline {
  if (typeof value !== 'object' || value === null) {
    throw new TypeError(`${label} must be an object`)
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
  const unitsPerEm = readFiniteFloat32(outline.unitsPerEm, `${label}.unitsPerEm`)
  if (unitsPerEm <= 0) throw new RangeError(`${label}.unitsPerEm must be positive`)
  const ascent = readFiniteFloat32(outline.ascent, `${label}.ascent`)
  const descent = readFiniteFloat32(outline.descent, `${label}.descent`)
  const bbox = readBox(outline.bbox, `${label}.bbox`)
  const quadratics = readQuadraticsFast(outline.quadratics, `${label}.quadratics`)
  if (quadratics.length % 6 !== 0) {
    throw new RangeError(`${label}.quadratics length must be a multiple of 6`)
  }
  const clipBox =
    outline.clipBox === undefined ? undefined : readBox(outline.clipBox, `${label}.clipBox`)
  if (outline.layers === undefined && clipBox === undefined) {
    return { unitsPerEm, ascent, descent, bbox, quadratics }
  }
  const flatQuadratics = Array.isArray(quadratics)
    ? (quadratics as readonly number[])
    : readFlatNumbers(outline.quadratics, `${label}.quadratics`)
  const layers = normalizeLayers?.(outline.layers ?? [], flatQuadratics, bbox, unitsPerEm, label)
  return {
    unitsPerEm,
    ascent,
    descent,
    bbox,
    quadratics: flatQuadratics,
    ...(layers ? { layers } : {}),
    ...(clipBox ? { clipBox } : {}),
  }
}

function equalValues(left: unknown, right: unknown): boolean {
  if (left === right) return true
  if (typeof left !== 'object' || left === null || typeof right !== 'object' || right === null)
    return false
  if (Array.isArray(left) !== Array.isArray(right)) return false
  const a = left as Record<string, unknown>,
    b = right as Record<string, unknown>,
    keys = Object.keys(a).filter((key) => key !== 'paintLabel' && a[key] !== undefined),
    otherKeys = Object.keys(b).filter((key) => key !== 'paintLabel' && b[key] !== undefined)
  return keys.length === otherKeys.length && keys.every((key) => equalValues(a[key], b[key]))
}

function outlinesEqual(left: NormalizedOutline, right: NormalizedOutline): boolean {
  if (
    left.unitsPerEm !== right.unitsPerEm ||
    left.ascent !== right.ascent ||
    left.descent !== right.descent
  ) {
    return false
  }
  for (let index = 0; index < left.bbox.length; index++) {
    if (left.bbox[index] !== right.bbox[index]) return false
  }
  if (left.quadratics.length !== right.quadratics.length) return false
  for (let index = 0; index < left.quadratics.length; index++) {
    if (left.quadratics[index] !== right.quadratics[index]) return false
  }
  return equalValues(left.layers, right.layers) && equalValues(left.clipBox, right.clipBox)
}

export type { GlyphRequest, WindfoilBoundingBox, WindfoilGlyphOutline }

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
  if (!Array.isArray(sources)) {
    throw new TypeError('sources must be an array of SlugGlyphSource records')
  }
  const targetPiecesPerBand =
    options.targetPiecesPerBand === undefined
      ? SLUG_TARGET_PIECES_PER_BAND
      : readFiniteFloat32(options.targetPiecesPerBand, 'options.targetPiecesPerBand')
  if (!(targetPiecesPerBand > 0)) {
    throw new RangeError('options.targetPiecesPerBand must be a positive number')
  }

  const uniqueByKey = new Map<string, NormalizedOutline>()
  const uniqueRaw = new Map<string, unknown>()
  for (let index = 0; index < sources.length; index++) {
    throwIfAborted(options.signal)
    const raw = (sources as readonly unknown[])[index] as
      { readonly request?: unknown; readonly outline?: unknown } | null | undefined
    if (typeof raw !== 'object' || raw === null) {
      throw new TypeError(`sources[${index}] must be an object`)
    }
    if (typeof raw.request !== 'object' || raw.request === null) {
      throw new TypeError(`sources[${index}].request must be a GlyphRequest`)
    }
    const key = (raw.request as { readonly key?: unknown }).key
    if (typeof key !== 'string' || key.length === 0) {
      throw new TypeError(`sources[${index}].request.key must be a non-empty string`)
    }
    if (raw.outline !== undefined && uniqueRaw.get(key) === raw.outline) {
      continue
    }
    const outline = normalizeOutline(
      raw.outline,
      `sources[${index}].outline`,
      options.normalizeLayers,
    )
    const existing = uniqueByKey.get(key)
    if (existing !== undefined) {
      if (!outlinesEqual(existing, outline)) {
        throw new Error(`Duplicate glyph key "${key}" has conflicting outlines`)
      }
      continue
    }
    uniqueByKey.set(key, outline)
    uniqueRaw.set(key, raw.outline)
  }

  const vec4Curves = options.vec4Curves !== false
  if (vec4Curves && (curveFloatOffset & 3) !== 0) {
    throw new RangeError('curveFloatOffset must be a multiple of 4 for vec4 Slug curves')
  }
  if (!vec4Curves && (curveFloatOffset & 1) !== 0) {
    throw new RangeError('curveFloatOffset must be a multiple of 2 for vec2 Slug curves')
  }

  const sortedKeys = [...uniqueByKey.keys()].sort()
  let estimatedQuadFloats = 0
  let estimatedLayers = 0
  for (const key of sortedKeys) {
    const outline = uniqueByKey.get(key)!
    if (outline.layers !== undefined) {
      estimatedLayers += outline.layers.length
      for (const layer of outline.layers) estimatedQuadFloats += layer.quadratics.length
    } else {
      estimatedLayers++
      estimatedQuadFloats += outline.quadratics.length
    }
  }
  ensureSlugCurveCapacity(Math.ceil(estimatedQuadFloats * 4.5), 0)
  ensureSlugRowCapacity(estimatedLayers * 16, 0)
  const packed: PackedSlugBuffers = {
    curveLen: 0,
    rowLen: 0,
    curveStartOffset: vec4Curves ? curveFloatOffset >>> 2 : curveFloatOffset >>> 1,
  }
  const glyphs = new Map<string, SlugGlyphHeader>()
  let totalMonotonePieces = 0
  let totalBands = 0
  let totalBandedPieces = 0
  let totalPaintLayers = 0
  let layered = false

  for (const key of sortedKeys) {
    throwIfAborted(options.signal)
    const outline = uniqueByKey.get(key)!
    if (outline.layers !== undefined) {
      layered = true
      const layerHeaders: SlugLayerHeader[] = []
      let glyphPieces = 0
      for (const layer of outline.layers) {
        const built = buildSlugBands(
          layer.quadratics,
          layer.bbox,
          targetPiecesPerBand,
          vec4Curves,
          packed,
          options.signal,
        )
        glyphPieces += built.monotonePieceCount
        totalMonotonePieces += built.monotonePieceCount
        totalBands += built.bandRows
        totalBandedPieces += built.bandedPieces
        totalPaintLayers++
        layerHeaders.push({
          rowBase: built.rowBase + rowUintOffset,
          bandCount: built.bandCount,
          bandH: built.bandH,
          invH: built.invH,
          bbox: layer.bbox,
          monotonePieceCount: built.monotonePieceCount,
          paintKind: layer.paintKind,
          rgba: layer.rgba,
          paint: layer.paint,
          paintLabel: layer.paintLabel,
        })
      }
      const first = layerHeaders[0]
      glyphs.set(key, {
        rowBase: first?.rowBase ?? packed.rowLen + rowUintOffset,
        bandCount: first ? 1 : 0,
        bandH: first?.bandH ?? 0,
        invH: first?.invH ?? 0,
        unitsPerEm: outline.unitsPerEm,
        ascent: outline.ascent,
        descent: outline.descent,
        bbox: outline.bbox,
        monotonePieceCount: glyphPieces,
        layers: layerHeaders,
        ...(outline.clipBox ? { clipBox: outline.clipBox } : {}),
      })
      continue
    }

    const built = buildSlugBands(
      outline.quadratics,
      outline.bbox,
      targetPiecesPerBand,
      vec4Curves,
      packed,
      options.signal,
    )
    totalMonotonePieces += built.monotonePieceCount
    totalBands += built.bandRows
    totalBandedPieces += built.bandedPieces
    if (built.monotonePieceCount > 0) totalPaintLayers++
    glyphs.set(key, {
      rowBase: built.rowBase + rowUintOffset,
      bandCount: built.bandCount,
      bandH: built.bandH,
      invH: built.invH,
      unitsPerEm: outline.unitsPerEm,
      ascent: outline.ascent,
      descent: outline.descent,
      bbox: outline.bbox,
      monotonePieceCount: built.monotonePieceCount,
      ...(outline.clipBox ? { clipBox: outline.clipBox } : {}),
    })
  }

  const result: SlugPreprocessResult = {
    layered,
    curves: scratchCurves.slice(0, packed.curveLen),
    rows: scratchRows.slice(0, packed.rowLen),
    glyphs,
    stats: {
      paintLayers: totalPaintLayers,
      uniqueGlyphs: sortedKeys.length,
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
