import type {
  GlyphRequest,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
  WindfoilPaint,
  WindfoilQuadratic,
} from '../types.js'
import {
  checkFloat32,
  float32Bits,
  readBox,
  readFiniteFloat32,
  readFlatCoordinates,
  readFlatNumbers,
  WINDFOIL_MAX_LAYERS,
  type NormalizedLayer,
  type WindfoilGlyphHeader,
  type WindfoilGlyphSource,
  type WindfoilLayerHeader,
  type WindfoilPreprocessOptions,
  type WindfoilPreprocessResult,
  type WindfoilPreprocessStats,
} from './outlineValidation.js'

export {
  readBox,
  readFiniteFloat32,
  readFlatCoordinates,
  readFlatNumbers,
  WINDFOIL_MAX_LAYERS,
  type NormalizedLayer,
  type WindfoilGlyphHeader,
  type WindfoilGlyphSource,
  type WindfoilLayerHeader,
  type WindfoilPreprocessOptions,
  type WindfoilPreprocessResult,
  type WindfoilPreprocessStats,
}
export type { GlyphRequest, WindfoilBoundingBox, WindfoilGlyphOutline, WindfoilQuadratic }

/**
 * CPU preprocessing for the horizontal-band acceleration structure described by
 * texel-org/windfoil. The geometry and banding behavior is based on the
 * Apache-2.0 reference at commit 46bb1f170938564b08e358c3be20dac1b4b9e7fb.
 */

export const WINDFOIL_ROW_STRIDE = 6
export const WINDFOIL_TARGET_PIECES_PER_BAND = 10
export const WINDFOIL_MAX_BANDS = 64
export const WINDFOIL_ALL_LINEAR_BIT = 0x80000000
const WINDFOIL_LINEAR_EPS = 1e-6

const FLOAT32_FAR = 3e38

interface NormalizedOutline {
  readonly unitsPerEm: number
  readonly ascent: number
  readonly descent: number
  readonly bbox: WindfoilBoundingBox
  readonly quadratics: ArrayLike<number>
  readonly layers?: readonly NormalizedLayer[]
  readonly clipBox?: WindfoilBoundingBox
}

interface NormalizedSource {
  readonly key: string
  readonly outline: NormalizedOutline
}

interface BandHeader {
  readonly rowBase: number
  readonly bandCount: number
  readonly bandH: number
  readonly invH: number
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw signal.reason ?? new DOMException('Windfoil preprocessing was aborted', 'AbortError')
  }
}

function normalizeOutline(
  value: unknown,
  label: string,
  normalizeLayers?: WindfoilPreprocessOptions['normalizeLayers'],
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

  const quadratics = readFlatCoordinates(outline.quadratics, `${label}.quadratics`)
  if (quadratics.length % 6 !== 0) {
    throw new RangeError(`${label}.quadratics length must be a multiple of 6`)
  }

  const clipBox =
    outline.clipBox === undefined ? undefined : readBox(outline.clipBox, `${label}.clipBox`)
  if (outline.layers === undefined && clipBox === undefined) {
    return { unitsPerEm, ascent, descent, bbox, quadratics }
  }
  const layers = normalizeLayers?.(outline.layers ?? [], quadratics, bbox, unitsPerEm, label)

  return {
    unitsPerEm,
    ascent,
    descent,
    bbox,
    quadratics,
    ...(layers ? { layers } : {}),
    ...(clipBox ? { clipBox } : {}),
  }
}

/** Runtime validation for data received from a font-outline provider. */
export function validateWindfoilGlyphOutline(
  outline: unknown,
  normalizeLayers?: WindfoilPreprocessOptions['normalizeLayers'],
): asserts outline is WindfoilGlyphOutline {
  normalizeOutline(outline, 'outline', normalizeLayers)
}

function normalizeSource(
  value: unknown,
  index: number,
  normalizeLayers?: WindfoilPreprocessOptions['normalizeLayers'],
): NormalizedSource {
  if (typeof value !== 'object' || value === null) {
    throw new TypeError(`sources[${index}] must be an object`)
  }
  const source = value as { readonly request?: unknown; readonly outline?: unknown }
  if (typeof source.request !== 'object' || source.request === null) {
    throw new TypeError(`sources[${index}].request must be a GlyphRequest`)
  }
  const key = (source.request as { readonly key?: unknown }).key
  if (typeof key !== 'string' || key.length === 0) {
    throw new TypeError(`sources[${index}].request.key must be a non-empty string`)
  }
  return {
    key,
    outline: normalizeOutline(source.outline, `sources[${index}].outline`, normalizeLayers),
  }
}

function equalValues(left: unknown, right: unknown): boolean {
  if (left === right) return true
  if (typeof left !== 'object' || left === null || typeof right !== 'object' || right === null)
    return false
  if (Array.isArray(left)) {
    if (!Array.isArray(right) || left.length !== right.length) return false
    for (let i = 0; i < left.length; i++) {
      if (!equalValues(left[i], right[i])) return false
    }
    return true
  }
  if (Array.isArray(right)) return false
  const a = left as Record<string, unknown>,
    b = right as Record<string, unknown>,
    keys = Object.keys(a).filter((key) => key !== 'paintLabel' && a[key] !== undefined),
    otherKeys = Object.keys(b).filter((key) => key !== 'paintLabel' && b[key] !== undefined)
  return keys.length === otherKeys.length && keys.every((key) => equalValues(a[key], b[key]))
}

function sameNums(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}

function layersEqual(
  left: readonly NormalizedLayer[] | undefined,
  right: readonly NormalizedLayer[] | undefined,
): boolean {
  if (left === right) return true
  if (left?.length !== right?.length) return false
  if (!left || !right) return true
  for (let i = 0; i < left.length; i++) {
    const a = left[i]!,
      b = right[i]!
    if (
      a.paintKind !== b.paintKind ||
      !sameNums(a.bbox, b.bbox) ||
      !sameNums(a.rgba, b.rgba) ||
      !sameNums(a.quadratics, b.quadratics) ||
      !equalValues(a.paint, b.paint)
    ) {
      return false
    }
  }
  return true
}

function outlinesEqual(left: NormalizedOutline, right: NormalizedOutline): boolean {
  return (
    left === right ||
    (left.unitsPerEm === right.unitsPerEm &&
      left.ascent === right.ascent &&
      left.descent === right.descent &&
      sameNums(left.bbox, right.bbox) &&
      sameNums(left.quadratics, right.quadratics) &&
      layersEqual(left.layers, right.layers) &&
      equalValues(left.clipBox, right.clipBox))
  )
}

function extremumParameter(start: number, control: number, end: number): number | undefined {
  const secondDifference = start - 2 * control + end
  if (secondDifference === 0) return undefined
  const parameter = (start - control) / secondDifference
  return parameter > 0 && parameter < 1 ? parameter : undefined
}

/** Splits one quadratic at each interior x/y extremum, producing one to three pieces. */
export function splitQuadraticIntoMonotonePieces(
  quadratic: ArrayLike<number>,
): readonly WindfoilQuadratic[] {
  const values = readFlatNumbers(quadratic, 'quadratic', 6)
  const len = splitOutline(values, undefined)
  const out: WindfoilQuadratic[] = []
  for (let i = 0; i < len; i += 6) {
    out.push([
      scratchPieces[i]!,
      scratchPieces[i + 1]!,
      scratchPieces[i + 2]!,
      scratchPieces[i + 3]!,
      scratchPieces[i + 4]!,
      scratchPieces[i + 5]!,
    ])
  }
  return out
}

function writeSubdividedQuadratic(
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number,
  t: number,
  output: Float64Array,
  outIdx: number,
): number {
  const x01 = x0 + (cx - x0) * t
  const y01 = y0 + (cy - y0) * t
  const x12 = cx + (x1 - cx) * t
  const y12 = cy + (y1 - cy) * t
  const xMid = x01 + (x12 - x01) * t
  const yMid = y01 + (y12 - y01) * t
  output[outIdx] = x0
  output[outIdx + 1] = y0
  output[outIdx + 2] = x01
  output[outIdx + 3] = y01
  output[outIdx + 4] = xMid
  output[outIdx + 5] = yMid
  output[outIdx + 6] = xMid
  output[outIdx + 7] = yMid
  output[outIdx + 8] = x12
  output[outIdx + 9] = y12
  output[outIdx + 10] = x1
  output[outIdx + 11] = y1
  return outIdx + 12
}

let scratchPieces = new Float64Array(1024)

function splitOutline(quadratics: ArrayLike<number>, signal: AbortSignal | undefined): number {
  const quadLen = quadratics.length
  const maxFloats = quadLen * 3
  if (maxFloats > scratchPieces.length) {
    scratchPieces = new Float64Array(Math.max(scratchPieces.length * 2, maxFloats, 1024))
  }
  const output = scratchPieces
  let outLen = 0
  for (let offset = 0; offset < quadLen; offset += 6) {
    if (signal && (offset & 1023) === 0 && offset % 1536 === 0) throwIfAborted(signal)
    const x0 = quadratics[offset]!,
      y0 = quadratics[offset + 1]!,
      controlX = quadratics[offset + 2]!,
      controlY = quadratics[offset + 3]!,
      x1 = quadratics[offset + 4]!,
      y1 = quadratics[offset + 5]!
    // A control point inside the endpoint interval makes that coordinate monotone.
    // Most font/SVG segments already satisfy both axes, so emit them without any
    // per-segment parameter, tuple or subdivision arrays during a cold build.
    const xExtremum =
      controlX >= (x0 < x1 ? x0 : x1) && controlX <= (x0 > x1 ? x0 : x1)
        ? undefined
        : extremumParameter(x0, controlX, x1)
    const yExtremum =
      controlY >= (y0 < y1 ? y0 : y1) && controlY <= (y0 > y1 ? y0 : y1)
        ? undefined
        : extremumParameter(y0, controlY, y1)
    if (xExtremum === undefined && yExtremum === undefined) {
      output[outLen] = x0
      output[outLen + 1] = y0
      output[outLen + 2] = controlX
      output[outLen + 3] = controlY
      output[outLen + 4] = x1
      output[outLen + 5] = y1
      outLen += 6
      continue
    }
    const first =
      xExtremum === undefined
        ? yExtremum!
        : yExtremum === undefined
          ? xExtremum
          : Math.min(xExtremum, yExtremum)
    if (xExtremum === undefined || yExtremum === undefined || xExtremum === yExtremum) {
      outLen = writeSubdividedQuadratic(x0, y0, controlX, controlY, x1, y1, first, output, outLen)
      continue
    }
    const parameter = (Math.max(xExtremum, yExtremum) - first) / (1 - first)
    if (!(parameter > 0 && parameter < 1)) {
      outLen = writeSubdividedQuadratic(x0, y0, controlX, controlY, x1, y1, first, output, outLen)
      continue
    }
    const x01 = x0 + (controlX - x0) * first
    const y01 = y0 + (controlY - y0) * first
    const x12 = controlX + (x1 - controlX) * first
    const y12 = controlY + (y1 - controlY) * first
    const xMid = x01 + (x12 - x01) * first
    const yMid = y01 + (y12 - y01) * first
    output[outLen] = x0
    output[outLen + 1] = y0
    output[outLen + 2] = x01
    output[outLen + 3] = y01
    output[outLen + 4] = xMid
    output[outLen + 5] = yMid
    outLen = writeSubdividedQuadratic(xMid, yMid, x12, y12, x1, y1, parameter, output, outLen + 6)
  }
  return outLen
}

function chooseBandCount(pieceCount: number, targetPiecesPerBand: number): number {
  if (pieceCount <= targetPiecesPerBand) return 1
  return Math.min(Math.ceil(pieceCount / targetPiecesPerBand), WINDFOIL_MAX_BANDS)
}

function bandIndex(y: number, y0: number, invH: number, bandCount: number): number {
  if (invH <= 0) return 0
  return Math.min(Math.max(Math.floor((y - y0) * invH), 0), bandCount - 1)
}

function monotoneRoot(
  a: number,
  hy: number,
  start: number,
  end: number,
  value: number,
  rising: boolean,
): number {
  if (rising ? start >= value : start <= value) return 0
  if (rising ? end <= value : end >= value) return 1
  if (a === 0) {
    const root = (value - start) / (end - start)
    return root <= 0 ? 0 : root >= 1 ? 1 : root
  }
  const c = start - value
  const disc = hy * hy - a * c
  const rootD = disc > 0 ? Math.sqrt(disc) : 0
  const den = hy + (rising ? rootD : -rootD)
  if (den === 0) return 0
  const root = -c / den
  return root <= 0 ? 0 : root >= 1 ? 1 : root
}

function bandWindingArea(
  pieces: Float64Array,
  bucketData: Int32Array,
  bucketOffset: number,
  bucketLen: number,
  xReference: number,
  bandMin: number,
  bandMax: number,
): number {
  let area = 0
  for (let i = 0; i < bucketLen; i++) {
    const offset = bucketData[bucketOffset + i]! * 6
    const y0 = pieces[offset + 1]!
    const y1 = pieces[offset + 5]!
    if (y0 === y1) continue
    const rising = y1 >= y0
    const yLo = rising ? y0 : y1
    const yHi = rising ? y1 : y0
    const overlapMin = bandMin > yLo ? bandMin : yLo
    const overlapMax = bandMax < yHi ? bandMax : yHi
    if (overlapMax <= overlapMin) continue

    const x0 = pieces[offset]!
    const controlX = pieces[offset + 2]!
    const controlY = pieces[offset + 3]!
    const x1 = pieces[offset + 4]!

    if (yLo >= bandMin && yHi <= bandMax) {
      area +=
        ((x0 + controlX + x1) / 3 - xReference) * (y1 - y0) +
        ((x1 - x0) * (y0 - 2 * controlY + y1)) / 6
      continue
    }

    const ay = y0 - 2 * controlY + y1
    const hy = controlY - y0
    const by = 2 * hy
    const ax = x0 - 2 * controlX + x1
    const bx = 2 * (controlX - x0)
    const cx = x0 - xReference
    const c3 = 0.5 * ax * ay
    const c2 = (ax * by + 2 * bx * ay) / 3
    const c1 = 0.5 * bx * by + cx * ay
    const c0 = cx * by

    const startParameter = (rising ? y0 >= bandMin : y0 <= bandMax)
      ? 0
      : monotoneRoot(ay, hy, y0, y1, rising ? overlapMin : overlapMax, rising)
    const endParameter = (rising ? y1 <= bandMax : y1 >= bandMin)
      ? 1
      : monotoneRoot(ay, hy, y0, y1, rising ? overlapMax : overlapMin, rising)
    if (endParameter <= startParameter) continue

    const endValue =
      endParameter === 1
        ? c3 + c2 + c1 + c0
        : ((c3 * endParameter + c2) * endParameter + c1) * endParameter * endParameter +
          c0 * endParameter
    const startValue =
      startParameter === 0
        ? 0
        : ((c3 * startParameter + c2) * startParameter + c1) * startParameter * startParameter +
          c0 * startParameter
    area += endValue - startValue
  }
  return area
}

/**
 * The x at which as many band pieces start left of a fragment as end right of it.
 *
 * A fragment right of the split walks the band by descending x-maximum and stops
 * at the first piece wholly to its left; one left of it walks by ascending
 * x-minimum and stops at the first piece wholly to its right. Each walk then
 * visits at most the pieces on its own side. Because `xMin` is ascending and
 * `xMax` is descending, the median interval of their 2N bounds is found in
 * O(log N) steps and centered at its midpoint.
 */
function balancedSplit(count: number, xMin: Float64Array, xMax: Float64Array): number {
  if (count === 0) return 0
  let lo = 0
  let hi = count
  while (lo < hi) {
    const i = (lo + hi) >>> 1
    if (xMax[i]! > xMin[i]!) lo = i + 1
    else hi = i
  }
  const lower =
    lo === 0 ? xMax[0]! : lo === count ? xMin[count - 1]! : Math.max(xMin[lo - 1]!, xMax[lo]!)
  const upper =
    lo === 0 ? xMin[0]! : lo === count ? xMax[count - 1]! : Math.min(xMin[lo]!, xMax[lo - 1]!)
  return 0.5 * (lower + upper)
}

function assertUint32(value: number, label: string): void {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
    throw new RangeError(`${label} exceeds Uint32 storage`)
  }
}

let scratchPieceXMin = new Float64Array(256)
let scratchPieceXMax = new Float64Array(256)
let scratchPieceHasYSpan = new Uint8Array(256)
let scratchPieceFirstBand = new Uint8Array(256)
let scratchPieceLastBand = new Uint8Array(256)
let scratchGather = new Int32Array(256)
let scratchByXMin = new Int32Array(256)
let scratchCurves = new Float32Array(0)
let scratchRows = new Uint32Array(0)
let scratchBucketData = new Int32Array(512)
const scratchBucketCounts = new Int32Array(WINDFOIL_MAX_BANDS)
const scratchBucketOffsets = new Int32Array(WINDFOIL_MAX_BANDS + 1)
let scratchBandClipped = new Float64Array(256)
let scratchBandSource = new Int32Array(256)
let scratchBandXMin = new Float64Array(256)
let scratchBandXMax = new Float64Array(256)
let scratchRawXMin = new Float64Array(0)
let scratchRawXMax = new Float64Array(0)
let scratchSortTmp = new Int32Array(0)

const SORT_RUN = 24

function sortBand(
  arr: Int32Array,
  keys: Float64Array,
  tmp: Int32Array,
  len: number,
  desc: boolean,
): void {
  for (let start = 0; start < len; start += SORT_RUN) {
    const end = start + SORT_RUN < len ? start + SORT_RUN : len
    for (let i = start + 1; i < end; i++) {
      const idx = arr[i]!
      const val = keys[idx]!
      let j = i - 1
      if (desc) {
        while (j >= start && keys[arr[j]!]! < val) {
          arr[j + 1] = arr[j]!
          j--
        }
      } else {
        while (j >= start && keys[arr[j]!]! > val) {
          arr[j + 1] = arr[j]!
          j--
        }
      }
      arr[j + 1] = idx
    }
  }
  let src = arr
  let dst = tmp
  for (let width = SORT_RUN; width < len; width <<= 1) {
    for (let lo = 0; lo < len; lo += width << 1) {
      const mid = lo + width
      if (mid >= len) {
        for (let k = lo; k < len; k++) dst[k] = src[k]!
        break
      }
      const hi = lo + (width << 1) < len ? lo + (width << 1) : len
      let i = lo
      let j = mid
      let out = lo
      if (desc) {
        while (i < mid && j < hi) {
          const ai = src[i]!
          const bj = src[j]!
          if (keys[ai]! >= keys[bj]!) {
            dst[out++] = ai
            i++
          } else {
            dst[out++] = bj
            j++
          }
        }
      } else {
        while (i < mid && j < hi) {
          const ai = src[i]!
          const bj = src[j]!
          if (keys[ai]! <= keys[bj]!) {
            dst[out++] = ai
            i++
          } else {
            dst[out++] = bj
            j++
          }
        }
      }
      while (i < mid) dst[out++] = src[i++]!
      while (j < hi) dst[out++] = src[j++]!
    }
    const swap = src
    src = dst
    dst = swap
  }
  if (src !== arr) {
    arr.set(src.subarray(0, len))
  }
}

interface PackedBuffers {
  curveLen: number
  rowLen: number
  curveStartOffset: number
  rowIndexOffset: number
}

function ensureCurveCapacity(required: number, currentLen: number): Float32Array {
  if (required <= scratchCurves.length) return scratchCurves
  const next = new Float32Array(Math.max(scratchCurves.length * 2, required, 1024))
  if (currentLen > 0) next.set(scratchCurves.subarray(0, currentLen))
  scratchCurves = next
  return next
}

function ensureRowCapacity(required: number, currentLen: number): Uint32Array {
  if (required <= scratchRows.length) return scratchRows
  const next = new Uint32Array(Math.max(scratchRows.length * 2, required, 256))
  if (currentLen > 0) next.set(scratchRows.subarray(0, currentLen))
  scratchRows = next
  return next
}

function fileBands(
  pieces: Float64Array,
  pieceCount: number,
  y0: number,
  y1: number,
  clipScale: number,
  packed: PackedBuffers,
  targetPiecesPerBand: number,
  signal: AbortSignal | undefined,
): BandHeader {
  const bandCount = chooseBandCount(pieceCount, targetPiecesPerBand)
  const invH = bandCount > 1 && y1 > y0 ? bandCount / (y1 - y0) : 0
  scratchBucketCounts.fill(0, 0, bandCount)
  if (pieceCount > scratchPieceXMin.length) {
    const cap = Math.max(scratchPieceXMin.length * 2, pieceCount)
    scratchPieceXMin = new Float64Array(cap)
    scratchPieceXMax = new Float64Array(cap)
    scratchPieceHasYSpan = new Uint8Array(cap)
    scratchPieceFirstBand = new Uint8Array(cap)
    scratchPieceLastBand = new Uint8Array(cap)
    scratchGather = new Int32Array(cap)
    scratchByXMin = new Int32Array(cap)
    scratchBandSource = new Int32Array(cap)
    scratchBandXMin = new Float64Array(cap)
    scratchBandXMax = new Float64Array(cap)
  }
  const pieceXMin = scratchPieceXMin
  const pieceXMax = scratchPieceXMax
  const pieceHasYSpan = scratchPieceHasYSpan
  const pieceFirstBand = scratchPieceFirstBand
  const pieceLastBand = scratchPieceLastBand
  let xLeft = Number.POSITIVE_INFINITY
  let xRight = Number.NEGATIVE_INFINITY

  for (let pieceIndex = 0; pieceIndex < pieceCount; pieceIndex++) {
    if (signal && (pieceIndex & 255) === 0) throwIfAborted(signal)
    const offset = pieceIndex * 6
    const py0 = pieces[offset + 1]!
    const py1 = pieces[offset + 3]!
    const py2 = pieces[offset + 5]!
    let yMin = py0 < py1 ? py0 : py1
    if (py2 < yMin) yMin = py2
    let yMax = py0 > py1 ? py0 : py1
    if (py2 > yMax) yMax = py2
    const firstBand = bandIndex(yMin, y0, invH, bandCount)
    const lastBand = bandIndex(yMax, y0, invH, bandCount)
    pieceFirstBand[pieceIndex] = firstBand
    pieceLastBand[pieceIndex] = lastBand
    for (let band = firstBand; band <= lastBand; band++) {
      scratchBucketCounts[band]!++
    }
    const fPy0 = Math.fround(py0)
    pieceHasYSpan[pieceIndex] = fPy0 !== Math.fround(py1) || fPy0 !== Math.fround(py2) ? 1 : 0
    const px0 = pieces[offset]!
    const px1 = pieces[offset + 2]!
    const px2 = pieces[offset + 4]!
    let xMin = px0 < px1 ? px0 : px1
    if (px2 < xMin) xMin = px2
    let xMax = px0 > px1 ? px0 : px1
    if (px2 > xMax) xMax = px2
    pieceXMin[pieceIndex] = xMin
    pieceXMax[pieceIndex] = xMax
    if (xMin < xLeft) xLeft = xMin
    if (xMax > xRight) xRight = xMax
  }

  let totalBanded = 0
  for (let band = 0; band < bandCount; band++) {
    scratchBucketOffsets[band] = totalBanded
    totalBanded += scratchBucketCounts[band]!
    scratchBucketCounts[band] = scratchBucketOffsets[band]!
  }
  scratchBucketOffsets[bandCount] = totalBanded
  if (totalBanded > scratchBucketData.length) {
    scratchBucketData = new Int32Array(Math.max(scratchBucketData.length * 2, totalBanded))
  }
  const bucketData = scratchBucketData
  for (let pieceIndex = 0; pieceIndex < pieceCount; pieceIndex++) {
    const firstBand = pieceFirstBand[pieceIndex]!
    const lastBand = pieceLastBand[pieceIndex]!
    for (let band = firstBand; band <= lastBand; band++) {
      bucketData[scratchBucketCounts[band]!++] = pieceIndex
    }
  }

  const rowBase = packed.rowLen / WINDFOIL_ROW_STRIDE + packed.rowIndexOffset
  assertUint32(rowBase, 'rowBase')
  const exactBandH = bandCount > 1 ? (y1 - y0) / bandCount : y1 - y0
  const roundedInvH = checkFloat32(invH, 'inverse band height')
  const bandH = checkFloat32(
    bandCount > 1 && roundedInvH > 0 ? 1 / roundedInvH : exactBandH,
    'band height',
  )

  const gather = scratchGather
  const byXMin = scratchByXMin
  const bandSource = scratchBandSource
  const bandXMin = scratchBandXMin
  const bandXMax = scratchBandXMax
  let rawXMin = scratchRawXMin
  let rawXMax = scratchRawXMax
  let sortTmp = scratchSortTmp
  const rows = ensureRowCapacity(packed.rowLen + bandCount * WINDFOIL_ROW_STRIDE, packed.rowLen)
  const fY0 = Math.fround(y0)
  const clipEps = Math.max(exactBandH, bandH) * 2e-3 + clipScale * 6.103515625e-5
  const clipBands = clipScale > 0 && bandCount > 1 && exactBandH > 0
  const minClipSpan = xRight > xLeft ? (xRight - xLeft) * 0.04 : 0

  for (let band = 0; band < bandCount; band++) {
    throwIfAborted(signal)
    const bucketOffset = scratchBucketOffsets[band]!
    const bucketLen = scratchBucketOffsets[band + 1]! - bucketOffset
    const useHybridSort = bucketLen > SORT_RUN
    if (useHybridSort && bucketLen > sortTmp.length) {
      const cap = Math.max(pieceCount, bucketLen)
      scratchRawXMin = rawXMin = new Float64Array(cap)
      scratchRawXMax = rawXMax = new Float64Array(cap)
      scratchSortTmp = sortTmp = new Int32Array(cap)
    }
    let gatherLen = 0
    let clippedFloats = 0
    let xMin = FLOAT32_FAR
    let xMax = -FLOAT32_FAR
    let allLinear = true
    const clipLo =
      !clipBands || band === 0
        ? -Infinity
        : Math.min(y0 + band * exactBandH, fY0 + band * bandH) - clipEps
    const clipHi =
      !clipBands || band + 1 === bandCount
        ? Infinity
        : Math.max(y0 + (band + 1) * exactBandH, fY0 + (band + 1) * bandH) + clipEps

    for (let i = 0; i < bucketLen; i++) {
      const pieceIndex = bucketData[bucketOffset + i]!
      let pMin = pieceXMin[pieceIndex]!
      let pMax = pieceXMax[pieceIndex]!
      if (!pieceHasYSpan[pieceIndex]) {
        if (pMin < xMin) xMin = pMin
        if (pMax > xMax) xMax = pMax
        continue
      }
      const offset = pieceIndex * 6
      let sourceOff = offset
      if (clipBands && pMax - pMin > minClipSpan) {
        const needLo = pieceFirstBand[pieceIndex]! < band
        const needHi = pieceLastBand[pieceIndex]! > band
        if (needLo || needHi) {
          const py0 = pieces[offset + 1]!
          const py1 = pieces[offset + 3]!
          const py2 = pieces[offset + 5]!
          const rising = py2 >= py0
          const ay = py0 - 2 * py1 + py2
          const hy = py1 - py0
          const ta = rising
            ? needLo
              ? monotoneRoot(ay, hy, py0, py2, clipLo, true)
              : 0
            : needHi
              ? monotoneRoot(ay, hy, py0, py2, clipHi, false)
              : 0
          const tb = rising
            ? needHi
              ? monotoneRoot(ay, hy, py0, py2, clipHi, true)
              : 1
            : needLo
              ? monotoneRoot(ay, hy, py0, py2, clipLo, false)
              : 1
          if ((ta > 0 || tb < 1) && tb > ta) {
            const px0 = pieces[offset]!,
              px1 = pieces[offset + 2]!,
              px2 = pieces[offset + 4]!,
              ua = 1 - ta,
              ub = 1 - tb,
              qx0 = ua * ua * px0 + 2 * ua * ta * px1 + ta * ta * px2,
              qy0 = ua * ua * py0 + 2 * ua * ta * py1 + ta * ta * py2,
              qx2 = ub * ub * px0 + 2 * ub * tb * px1 + tb * tb * px2,
              qy2 = ub * ub * py0 + 2 * ub * tb * py1 + tb * tb * py2,
              cMinX = qx0 < qx2 ? qx0 : qx2,
              cMaxX = qx0 > qx2 ? qx0 : qx2,
              cMinY = qy0 < qy2 ? qy0 : qy2,
              cMaxY = qy0 > qy2 ? qy0 : qy2
            let qx1 = ua * ub * px0 + (ua * tb + ta * ub) * px1 + ta * tb * px2,
              qy1 = ua * ub * py0 + (ua * tb + ta * ub) * py1 + ta * tb * py2
            if (qx1 < cMinX) qx1 = cMinX
            else if (qx1 > cMaxX) qx1 = cMaxX
            if (qy1 < cMinY) qy1 = cMinY
            else if (qy1 > cMaxY) qy1 = cMaxY
            pMin = cMinX
            pMax = cMaxX
            if (clippedFloats + 6 > scratchBandClipped.length) {
              const grown = new Float64Array(
                Math.max(scratchBandClipped.length * 2, clippedFloats + 6),
              )
              grown.set(scratchBandClipped.subarray(0, clippedFloats))
              scratchBandClipped = grown
            }
            scratchBandClipped[clippedFloats] = qx0
            scratchBandClipped[clippedFloats + 1] = qy0
            scratchBandClipped[clippedFloats + 2] = qx1
            scratchBandClipped[clippedFloats + 3] = qy1
            scratchBandClipped[clippedFloats + 4] = qx2
            scratchBandClipped[clippedFloats + 5] = qy2
            sourceOff = ~clippedFloats
            clippedFloats += 6
          }
        }
      }
      if (allLinear) {
        const src = sourceOff < 0 ? scratchBandClipped : pieces
        const off = sourceOff < 0 ? ~sourceOff : sourceOff
        if (
          Math.abs(src[off]! - 2 * src[off + 2]! + src[off + 4]!) > WINDFOIL_LINEAR_EPS ||
          Math.abs(src[off + 1]! - 2 * src[off + 3]! + src[off + 5]!) > WINDFOIL_LINEAR_EPS
        ) {
          allLinear = false
        }
      }
      if (pMin < xMin) xMin = pMin
      if (pMax > xMax) xMax = pMax
      bandSource[gatherLen] = sourceOff
      if (useHybridSort) {
        rawXMin[gatherLen] = pMin
        rawXMax[gatherLen] = pMax
        byXMin[gatherLen] = gatherLen
        gather[gatherLen] = gatherLen
      } else {
        // Maintain both stable traversal orders alongside their bounds for small bands.
        let j = gatherLen
        while (j > 0 && bandXMin[j - 1]! > pMin) {
          bandXMin[j] = bandXMin[j - 1]!
          byXMin[j] = byXMin[j - 1]!
          j--
        }
        bandXMin[j] = pMin
        byXMin[j] = gatherLen
        j = gatherLen
        while (j > 0 && bandXMax[j - 1]! < pMax) {
          bandXMax[j] = bandXMax[j - 1]!
          gather[j] = gather[j - 1]!
          j--
        }
        bandXMax[j] = pMax
        gather[j] = gatherLen
      }
      gatherLen++
    }

    if (useHybridSort) {
      if (gatherLen > 1) {
        sortBand(byXMin, rawXMin, sortTmp, gatherLen, false)
        sortBand(gather, rawXMax, sortTmp, gatherLen, true)
        for (let i = 0; i < gatherLen; i++) {
          bandXMin[i] = rawXMin[byXMin[i]!]!
          bandXMax[i] = rawXMax[gather[i]!]!
        }
      } else if (gatherLen === 1) {
        bandXMin[0] = rawXMin[0]!
        bandXMax[0] = rawXMax[0]!
      }
    }

    const curveStart = (packed.curveLen >>> 2) + packed.curveStartOffset
    assertUint32(curveStart, 'curveStart')
    assertUint32(gatherLen, 'curveCount')
    const bandClipped = scratchBandClipped
    allLinear = gatherLen > 0 && allLinear
    const q2Vec4Floats = allLinear ? 0 : ((gatherLen + 1) >>> 1) * 4
    const curves = ensureCurveCapacity(
      packed.curveLen + 2 * (gatherLen * 4 + q2Vec4Floats),
      packed.curveLen,
    )
    let curveWrite = packed.curveLen
    for (let traversal = 0; traversal < 2; traversal++) {
      const list = traversal ? byXMin : gather
      for (let i = 0; i < gatherLen; i++) {
        const srcOff = bandSource[list[i]!]!
        const src = srcOff < 0 ? bandClipped : pieces
        const off = srcOff < 0 ? ~srcOff : srcOff
        curves[curveWrite] = src[off]!
        curves[curveWrite + 1] = src[off + 1]!
        curves[curveWrite + 2] = src[off + 4]!
        curves[curveWrite + 3] = src[off + 5]!
        curveWrite += 4
      }
      if (!allLinear) {
        for (let i = 0; i < gatherLen; i++) {
          const srcOff = bandSource[list[i]!]!
          const src = srcOff < 0 ? bandClipped : pieces
          const off = srcOff < 0 ? ~srcOff : srcOff
          curves[curveWrite] = src[off + 2]!
          curves[curveWrite + 1] = src[off + 3]!
          curveWrite += 2
        }
        if ((gatherLen & 1) !== 0) {
          curves[curveWrite] = 0
          curves[curveWrite + 1] = 0
          curveWrite += 2
        }
      }
    }
    packed.curveLen = curveWrite
    const split = balancedSplit(gatherLen, bandXMin, bandXMax)
    const area = gatherLen
      ? bandWindingArea(
          pieces,
          bucketData,
          bucketOffset,
          bucketLen,
          xLeft,
          y0 + band * exactBandH,
          y0 + (band + 1) * exactBandH,
        )
      : 0
    const density = area / Math.max(bandH * (xMax - xMin), 1e-30)
    const rowWrite = packed.rowLen
    rows[rowWrite] = curveStart
    rows[rowWrite + 1] = ((allLinear ? WINDFOIL_ALL_LINEAR_BIT : 0) | gatherLen) >>> 0
    rows[rowWrite + 2] = float32Bits(density, 'band density')
    rows[rowWrite + 3] = float32Bits(xMin, 'band xMin')
    rows[rowWrite + 4] = float32Bits(xMax, 'band xMax')
    rows[rowWrite + 5] = float32Bits(split, 'band split')
    packed.rowLen = rowWrite + WINDFOIL_ROW_STRIDE
  }

  return { rowBase, bandCount, bandH, invH: roundedInvH }
}

function shouldTransposeLayer(
  pieces: Float64Array,
  pieceFloats: number,
  bbox: WindfoilBoundingBox,
  monotonePieceCount: number,
  bands: number,
): boolean {
  const xLow = bbox[0],
    xHigh = bbox[2],
    xExtent = xHigh - xLow
  const yLow = bbox[1],
    yHigh = bbox[3],
    yExtent = yHigh - yLow
  if (!(xExtent > 0 && yExtent > 0)) return false
  let xSpan = 0
  let ySpan = 0
  for (let i = 0; i < pieceFloats; i += 6) {
    const x0 = pieces[i]!,
      y0 = pieces[i + 1]!,
      cx = pieces[i + 2]!,
      cy = pieces[i + 3]!,
      x1 = pieces[i + 4]!,
      y1 = pieces[i + 5]!
    if (
      x0 < xLow ||
      x0 > xHigh ||
      cx < xLow ||
      cx > xHigh ||
      x1 < xLow ||
      x1 > xHigh ||
      y0 < yLow ||
      y0 > yHigh ||
      cy < yLow ||
      cy > yHigh ||
      y1 < yLow ||
      y1 > yHigh
    ) {
      return false
    }
    xSpan += Math.abs(x1 - x0)
    ySpan += Math.abs(y1 - y0)
  }
  const walked0 = (monotonePieceCount + (bands * xSpan) / xExtent) / xExtent
  const walked1 = (monotonePieceCount + (bands * ySpan) / yExtent) / yExtent
  return walked0 < 0.8 * walked1
}

/**
 * Builds shared curve and row storage for the unique request keys in `sources`.
 * Conflicting outlines under one key reject instead of making sharing order-dependent.
 */
export function preprocessWindfoilGlyphs(
  sources: readonly WindfoilGlyphSource[],
  options: WindfoilPreprocessOptions = {},
): WindfoilPreprocessResult {
  return preprocessWindfoilGlyphsBatch(sources, options, 0, 0)
}

export function preprocessWindfoilGlyphsBatch(
  sources: readonly WindfoilGlyphSource[],
  options: WindfoilPreprocessOptions = {},
  curveFloatOffset = 0,
  rowUintOffset = 0,
): WindfoilPreprocessResult {
  throwIfAborted(options.signal)
  const targetPiecesPerBand = options.targetPiecesPerBand ?? WINDFOIL_TARGET_PIECES_PER_BAND
  if (!Number.isInteger(targetPiecesPerBand) || targetPiecesPerBand <= 0) {
    throw new RangeError('targetPiecesPerBand must be a positive integer')
  }

  const keyToIndex = new Map<string, number>()
  const uniqueKeys: string[] = []
  const uniqueOutlines: NormalizedOutline[] = []
  const uniqueRaws: unknown[] = []
  let estimatedQuadFloats = 0
  let estimatedLayers = 0
  for (let index = 0; index < sources.length; index++) {
    throwIfAborted(options.signal)
    const entry = sources[index] as
      | { readonly request?: { readonly key?: unknown }; readonly outline?: unknown }
      | null
      | undefined
    const rawKey = entry?.request?.key
    let checkedRawKey: string | undefined
    if (typeof rawKey === 'string' && rawKey.length > 0) {
      checkedRawKey = rawKey
      const existingIdx = keyToIndex.get(rawKey)
      if (existingIdx !== undefined) {
        if (entry?.outline !== undefined && uniqueRaws[existingIdx] === entry.outline) {
          continue
        }
        const source = normalizeSource(sources[index], index, options.normalizeLayers)
        if (!outlinesEqual(uniqueOutlines[existingIdx]!, source.outline)) {
          throw new Error(`GlyphRequest key ${JSON.stringify(source.key)} has conflicting outlines`)
        }
        continue
      }
    }
    const source = normalizeSource(sources[index], index, options.normalizeLayers)
    if (source.key !== checkedRawKey) {
      const existingIdx = keyToIndex.get(source.key)
      if (existingIdx !== undefined) {
        if (!outlinesEqual(uniqueOutlines[existingIdx]!, source.outline)) {
          throw new Error(`GlyphRequest key ${JSON.stringify(source.key)} has conflicting outlines`)
        }
        continue
      }
    }
    keyToIndex.set(source.key, uniqueKeys.length)
    uniqueKeys.push(source.key)
    uniqueOutlines.push(source.outline)
    uniqueRaws.push(sources[index]!.outline)
    if (source.outline.layers !== undefined) {
      const srcLayers = source.outline.layers
      estimatedLayers += srcLayers.length
      for (let li = 0, ll = srcLayers.length; li < ll; li++) {
        estimatedQuadFloats += srcLayers[li]!.quadratics.length
      }
    } else {
      estimatedLayers++
      estimatedQuadFloats += source.outline.quadratics.length
    }
  }

  if ((curveFloatOffset & 3) !== 0) {
    throw new RangeError('curveFloatOffset must be a multiple of 4 for vec4 Windfoil curves')
  }
  const packed: PackedBuffers = {
    curveLen: 0,
    rowLen: 0,
    curveStartOffset: curveFloatOffset >>> 2,
    rowIndexOffset: rowUintOffset / WINDFOIL_ROW_STRIDE,
  }
  const glyphs = new Map<string, WindfoilGlyphHeader>()
  let monotonePieces = 0
  let paintLayers = 0
  let layered = false
  try {
    const order = new Int32Array(uniqueKeys.length)
    for (let i = 0; i < order.length; i++) order[i] = i
    if (order.length > 1) {
      if (order.length <= 24) {
        for (let i = 1; i < order.length; i++) {
          const idx = order[i]!
          const key = uniqueKeys[idx]!
          let j = i
          while (j > 0 && uniqueKeys[order[j - 1]!]! > key) {
            order[j] = order[j - 1]!
            j--
          }
          order[j] = idx
        }
      } else {
        order.sort((a, b) =>
          uniqueKeys[a]! < uniqueKeys[b]! ? -1 : uniqueKeys[a]! > uniqueKeys[b]! ? 1 : 0,
        )
      }
    }
    if (estimatedQuadFloats > 0) {
      ensureCurveCapacity(Math.max(1024, estimatedQuadFloats * 4), 0)
    }
    if (estimatedLayers > 0) {
      ensureRowCapacity(Math.max(256, estimatedLayers * 20), 0)
    }
    for (const entryIdx of order) {
      throwIfAborted(options.signal)
      const key = uniqueKeys[entryIdx]!
      const outline = uniqueOutlines[entryIdx]!
      let rowBase = 0
      let bandCount = 0
      let bandH = 0
      let invH = 0
      let hasFirst = false
      let glyphPieces = 0
      const richLayers = outline.layers
      const layers: WindfoilLayerHeader[] | undefined = richLayers ? [] : undefined
      const orient = richLayers && options.orientLayers?.(outline)
      const glyphBox = outline.clipBox ?? outline.bbox
      const glyphScale = richLayers
        ? 0
        : Math.max(
            Math.abs(outline.bbox[0]),
            Math.abs(outline.bbox[1]),
            Math.abs(outline.bbox[2]),
            Math.abs(outline.bbox[3]),
            Math.abs(glyphBox[0]) + (glyphBox[2] - glyphBox[0]),
            Math.abs(glyphBox[1]) + (glyphBox[3] - glyphBox[1]),
            1e-6,
          )
      const layerCount = richLayers ? richLayers.length : 1
      for (let l = 0; l < layerCount; l++) {
        throwIfAborted(options.signal)
        const rich = richLayers?.[l]
        if (rich && (!rich.quadratics.length || (rich.paintKind === 1 && rich.rgba[3] === 0)))
          continue
        const pieceFloats = splitOutline(
          rich ? rich.quadratics : outline.quadratics,
          options.signal,
        )
        const monotonePieceCount = pieceFloats / 6
        if (rich && monotonePieceCount === 0) continue
        monotonePieces += monotonePieceCount
        glyphPieces += monotonePieceCount
        if (monotonePieceCount > 0) paintLayers++
        const pieces = scratchPieces
        const bbox = rich ? rich.bbox : outline.bbox
        const bands = chooseBandCount(monotonePieceCount, targetPiecesPerBand)
        const transposed =
          !!orient &&
          bands > 1 &&
          shouldTransposeLayer(pieces, pieceFloats, bbox, monotonePieceCount, bands)
        if (transposed) {
          for (let i = 0; i < pieceFloats; i += 2) {
            const temp = pieces[i]!
            pieces[i] = pieces[i + 1]!
            pieces[i + 1] = temp
          }
        }
        const h = fileBands(
          pieces,
          monotonePieceCount,
          bbox[transposed ? 0 : 1],
          bbox[transposed ? 2 : 3],
          glyphScale,
          packed,
          targetPiecesPerBand,
          options.signal,
        )
        if (!hasFirst) {
          hasFirst = true
          rowBase = h.rowBase
          bandCount = h.bandCount
          bandH = h.bandH
          invH = h.invH
        }
        if (rich && layers) {
          if (!layered && (rich.paintKind !== 0 || rich.rgba[3] !== 1)) layered = true
          const lh: {
            rowBase: number
            bandCount: number
            bandH: number
            invH: number
            transposed?: true
            bbox: WindfoilBoundingBox
            monotonePieceCount: number
            paintKind: 0 | 1 | 2
            rgba: readonly [number, number, number, number]
            paint: WindfoilPaint
            paintLabel: string
          } = {
            rowBase: h.rowBase,
            bandCount: h.bandCount,
            bandH: h.bandH,
            invH: h.invH,
            bbox: rich.bbox,
            monotonePieceCount,
            paintKind: rich.paintKind,
            rgba: rich.rgba,
            paint: rich.paint,
            paintLabel: rich.paintLabel,
          }
          if (transposed) lh.transposed = true
          layers.push(lh)
        }
      }
      if (layers && layers.length > 1) layered = true
      const header: {
        rowBase: number
        bandCount: number
        bandH: number
        invH: number
        unitsPerEm: number
        ascent: number
        descent: number
        bbox: WindfoilBoundingBox
        monotonePieceCount: number
        layers?: WindfoilLayerHeader[]
        clipBox?: WindfoilBoundingBox
      } = {
        rowBase,
        bandCount,
        bandH,
        invH,
        unitsPerEm: outline.unitsPerEm,
        ascent: outline.ascent,
        descent: outline.descent,
        bbox: outline.bbox,
        monotonePieceCount: glyphPieces,
      }
      if (layers) header.layers = layers
      if (outline.clipBox) header.clipBox = outline.clipBox
      glyphs.set(key, header)
    }
    throwIfAborted(options.signal)

    // Band filing duplication only; each band's second traversal order is not counted.
    let bandedPieces = 0
    for (let row = 1; row < packed.rowLen; row += WINDFOIL_ROW_STRIDE) {
      bandedPieces += scratchRows[row]! & 0x7fffffff
    }
    return {
      layered,
      curves: scratchCurves.slice(0, packed.curveLen),
      rows: scratchRows.slice(0, packed.rowLen),
      glyphs,
      stats: {
        paintLayers,
        uniqueGlyphs: glyphs.size,
        monotonePieces,
        bandCount: packed.rowLen / WINDFOIL_ROW_STRIDE,
        bandedPieces,
        duplication: monotonePieces > 0 ? bandedPieces / monotonePieces : 1,
      },
    }
  } finally {
    if (scratchPieces.length > 98304) {
      scratchPieces = new Float64Array(1024)
    }
    if (scratchBucketData.length > 65536) scratchBucketData = new Int32Array(512)
    if (scratchBandClipped.length > 65536) scratchBandClipped = new Float64Array(256)
    if (scratchCurves.length > 262144) scratchCurves = new Float32Array(0)
    if (scratchRows.length > 65536) scratchRows = new Uint32Array(0)
    if (scratchPieceXMin.length > 16384) {
      scratchPieceXMin = new Float64Array(256)
      scratchPieceXMax = new Float64Array(256)
      scratchPieceHasYSpan = new Uint8Array(256)
      scratchPieceFirstBand = new Uint8Array(256)
      scratchPieceLastBand = new Uint8Array(256)
      scratchGather = new Int32Array(256)
      scratchByXMin = new Int32Array(256)
      scratchBandSource = new Int32Array(256)
      scratchBandXMin = new Float64Array(256)
      scratchBandXMax = new Float64Array(256)
    }
    if (scratchSortTmp.length > 16384) {
      scratchRawXMin = new Float64Array(0)
      scratchRawXMax = new Float64Array(0)
      scratchSortTmp = new Int32Array(0)
    }
  }
}

/** Shared keyed-outline preprocessing for the shapes API. */
export function preprocessWindfoilOutlines(
  sources: readonly { readonly key: string; readonly outline: WindfoilGlyphOutline }[],
  options: WindfoilPreprocessOptions = {},
): WindfoilPreprocessResult {
  return preprocessWindfoilGlyphs(
    sources.map((source) => ({
      request: { key: source.key } as GlyphRequest,
      outline: source.outline,
    })),
    options,
  )
}
