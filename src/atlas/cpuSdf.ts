import { encodeSdfWasm, encodeSdfWasmSlices, prewarmCpuSdfWasm, SEED_COST } from './cpuSdfWasm.js'

/** @internal Pre-compiles and initializes the CPU SDF WASM SIMD kernel before first bake. */
export { prewarmCpuSdfWasm }

/**
 * A finite stand-in for infinity in the squared-distance grids.
 *
 * Keeping the sentinel finite avoids `Infinity - Infinity` while constructing
 * the lower envelope of parabolas. Its square root is far beyond any practical
 * atlas extent, so missing inside/outside pixels still saturate at the correct
 * encoded endpoint.
 */
const FAR_DISTANCE_SQUARED = 1e20

type AlphaPixels = Uint8Array | Uint8ClampedArray

const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1

/** The alpha byte of each RGBA pixel, as the encoder reads coverage. */
export function alphaOfRgba(rgba: Uint8ClampedArray, pixelCount: number): Uint8Array {
  const alpha = new Uint8Array(pixelCount)
  for (let source = 3, target = 0; target < pixelCount; source += 4, target++) {
    alpha[target] = rgba[source]!
  }
  return alpha
}

function isAlphaPixels(pixels: unknown): pixels is AlphaPixels {
  return pixels instanceof Uint8Array || pixels instanceof Uint8ClampedArray
}

function assertGrid(
  actualLength: number,
  width: number,
  height: number,
  pxRange: number,
  stride: 1 | 4,
  name: string,
): number {
  if (!Number.isInteger(width) || width <= 0) {
    throw new RangeError(`${name}: width must be a positive integer`)
  }
  if (!Number.isInteger(height) || height <= 0) {
    throw new RangeError(`${name}: height must be a positive integer`)
  }

  const pixelCount = width * height
  if (!Number.isSafeInteger(pixelCount)) {
    throw new RangeError(`${name}: width * height exceeds the safe integer range`)
  }
  if (actualLength !== pixelCount * stride) {
    throw new RangeError(
      `${name}: alpha length ${actualLength} does not match ${stride === 1 ? 'width * height' : 'width * height * 4'} (${pixelCount * stride})`,
    )
  }
  if (!Number.isFinite(pxRange) || pxRange <= 0) {
    throw new RangeError(`${name}: pxRange must be a positive finite number`)
  }

  return pixelCount
}

function assertInputs(
  pixels: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
  stride: 1 | 4,
  name: string,
): number {
  if (!isAlphaPixels(pixels)) {
    throw new TypeError(`${name}: alpha must be a Uint8Array or Uint8ClampedArray`)
  }
  return assertGrid(pixels.length, width, height, pxRange, stride, name)
}

let edtMinOut = 0
let edtMaxOut = -1

/**
 * Exact one-dimensional squared Euclidean distance transform.
 *
 * This is the lower-envelope algorithm from Felzenszwalb and Huttenlocher. It
 * runs in O(length), performs no allocations, and accepts non-zero seed costs
 * so fractional alpha coverage can place the glyph edge between pixel centres.
 * The envelope retains the original costs before writing back into the grid,
 * avoiding a copy of each column in both directions.
 */
function edt1d(
  grid: Float32Array,
  startSeed: number,
  endSeed: number,
  outStart: number,
  outEnd: number,
  clampSqDist: number,
  maxRadius: number,
): void {
  let first = startSeed
  while (first <= endSeed && grid[first]! >= clampSqDist) first++
  if (first > endSeed) {
    edtMinOut = outEnd + 1
    edtMaxOut = outStart - 1
    return
  }

  const firstCost = grid[first]!
  if (first === outStart) {
    let different = first + 1
    if (firstCost <= 1) {
      while (different <= endSeed && grid[different]! <= 1) different++
    } else {
      while (different <= endSeed && grid[different] === firstCost) different++
    }
    // A constant line or a line of immediate seeds (cost <= 1) is already its own distance transform.
    if (different > endSeed && endSeed >= outEnd) {
      edtMinOut = outStart
      edtMaxOut = outEnd
      return
    }
  }

  const parabolaIndices = scratchParabolaIndices
  const parabolaCosts = scratchParabolaCosts
  const parabolaOffsets = scratchParabolaOffsets
  const boundaries = scratchBoundaries
  let envelopeEnd = 0
  parabolaIndices[0] = first
  parabolaCosts[0] = firstCost
  parabolaOffsets[0] = firstCost + first * first

  let prevCost = firstCost
  for (let q = first + 1; q <= endSeed; q++) {
    let cost = grid[q]!
    if (cost >= clampSqDist) {
      prevCost = cost
      while (q < endSeed && grid[q + 1]! >= clampSqDist) q++
      continue
    }
    if (cost <= 1 && prevCost <= 1) {
      while (q < endSeed && grid[q + 1]! <= 1) q++
      cost = grid[q]!
    } else if (cost === prevCost) {
      while (q < endSeed && grid[q + 1] === cost) q++
    }
    prevCost = cost
    const costPlusQSquared = cost + q * q
    while (
      envelopeEnd > 0 &&
      costPlusQSquared - parabolaOffsets[envelopeEnd]! <=
        boundaries[envelopeEnd]! * (q - parabolaIndices[envelopeEnd]!)
    ) {
      envelopeEnd--
    }
    const twiceIntersection =
      (costPlusQSquared - parabolaOffsets[envelopeEnd]!) / (q - parabolaIndices[envelopeEnd]!)

    envelopeEnd++
    parabolaIndices[envelopeEnd] = q
    parabolaCosts[envelopeEnd] = cost
    parabolaOffsets[envelopeEnd] = costPlusQSquared
    boundaries[envelopeEnd] = twiceIntersection
  }

  if (envelopeEnd === 0) {
    const nearest = parabolaIndices[0]
    const cost = parabolaCosts[0]
    const segStart = nearest - maxRadius > outStart ? nearest - maxRadius : outStart
    const segEnd = nearest + maxRadius < outEnd ? nearest + maxRadius : outEnd
    for (let q = segStart, delta = segStart - nearest; q <= segEnd; q++, delta++) {
      const d = delta * delta + cost
      if (d < grid[q]!) grid[q] = d
    }
    edtMinOut = segStart
    edtMaxOut = segEnd
    return
  }

  const minOut = first - maxRadius > outStart ? first - maxRadius : outStart
  const lastSeed = parabolaIndices[envelopeEnd]!
  const maxOut = lastSeed + maxRadius < outEnd ? lastSeed + maxRadius : outEnd
  let b0 = minOut
  for (let e = 0; e <= envelopeEnd; e++) {
    let b1 = maxOut
    if (e < envelopeEnd) {
      const half = boundaries[e + 1]! * 0.5
      if (half < b0) continue
      if (half < maxOut) b1 = half | 0
    }
    if (b1 >= b0) {
      const nearest = parabolaIndices[e]!
      const cost = parabolaCosts[e]!
      const r0 = nearest - maxRadius
      const r1 = nearest + maxRadius
      const segStart = b0 > r0 ? b0 : r0
      const segEnd = b1 < r1 ? b1 : r1
      for (let q = segStart, delta = segStart - nearest; q <= segEnd; q++, delta++) {
        const d = delta * delta + cost
        if (d < grid[q]!) grid[q] = d
      }
      b0 = b1 + 1
      if (b0 > maxOut) break
    }
  }
  edtMinOut = minOut
  edtMaxOut = maxOut
}

let narrowRange = 0
const narrowBytes = new Uint8Array(256)

/** At ranges up to two, a seed in another texel is at least one pixel away and saturates. */
function encodeNarrowSdf(
  pixels: AlphaPixels,
  encoded: Uint8Array,
  stride: 1 | 4,
  pxRange: number,
  startPixel: number,
): Uint8Array {
  if (pxRange !== narrowRange) {
    const scale = 255 / pxRange
    for (let alpha = 1; alpha < 255; alpha++) {
      const cost = SEED_COST[alpha]!
      const distance = Math.sqrt(Math.abs(cost)) * scale
      narrowBytes[alpha] = Math.max(0, Math.min(255, cost < 0 ? 128 + distance : 128 - distance))
    }
    narrowBytes[255] = 255
    narrowRange = pxRange
  }
  let index = 0
  if (stride === 4 && LITTLE_ENDIAN && (pixels.byteOffset & 3) === 0) {
    const u32 = new Uint32Array(pixels.buffer, pixels.byteOffset, pixels.byteLength >>> 2)
    let p = startPixel
    for (; index + 4 <= encoded.length; index += 4, p += 4) {
      const w0 = u32[p]!
      const w1 = u32[p + 1]!
      const w2 = u32[p + 2]!
      const w3 = u32[p + 3]!
      if ((w0 | w1 | w2 | w3) >>> 24 === 0) continue
      encoded[index] = narrowBytes[w0 >>> 24]!
      encoded[index + 1] = narrowBytes[w1 >>> 24]!
      encoded[index + 2] = narrowBytes[w2 >>> 24]!
      encoded[index + 3] = narrowBytes[w3 >>> 24]!
    }
    for (; index < encoded.length; index++, p++) encoded[index] = narrowBytes[u32[p]! >>> 24]!
    return encoded
  }
  let at = startPixel * stride + stride - 1
  for (; index + 4 <= encoded.length; index += 4, at += 4 * stride) {
    const a = pixels[at]!
    const b = pixels[at + stride]!
    const c = pixels[at + 2 * stride]!
    const d = pixels[at + 3 * stride]!
    if ((a | b | c | d) === 0) continue
    encoded[index] = narrowBytes[a]!
    encoded[index + 1] = narrowBytes[b]!
    encoded[index + 2] = narrowBytes[c]!
    encoded[index + 3] = narrowBytes[d]!
  }
  for (; index < encoded.length; index++, at += stride) encoded[index] = narrowBytes[pixels[at]!]!
  return encoded
}

let scratchDistances = new Float32Array(0)
let scratchParabolaIndices = new Int32Array(0)
let scratchParabolaCosts = new Float64Array(0)
let scratchParabolaOffsets = new Float64Array(0)
let scratchBoundaries = new Float64Array(0)
let scratchInside = new Float32Array(0)
let scratchOutside = new Float32Array(0)
let scratchSentinel = -1
let scratchActiveRows = new Int32Array(0)
let scratchFirstInk = new Int32Array(0)
let scratchLastInk = new Int32Array(0)

/**
 * Alpha seeds cost less than 0.25. A closer seed therefore always beats a
 * farther seed in the same direction (squared integer distances differ by at
 * least one). Each empty or solid run is bounded by at most one seed on each
 * side, so one pass splits each run at its midpoint and fills both ends.
 */
function horizontalRowDistances(
  pixels: AlphaPixels,
  pixelRow: number,
  stride: 1 | 4,
  distances: Float32Array,
  distRow: number,
  colStart: number,
  colEnd: number,
  firstNonZero: number,
  lastNonZero: number,
  maxRadius: number,
  width: number,
): void {
  const base = pixelRow * stride + (stride === 4 ? 3 : 0)
  for (let x = colStart; x <= colEnd; x++) {
    const coverage = pixels[base + x * stride]!
    if (coverage === 0 || coverage === 255) {
      const a = x
      if (x < firstNonZero) x = firstNonZero - 1
      else if (x > lastNonZero) x = colEnd
      else while (x + 1 <= lastNonZero && pixels[base + (x + 1) * stride] === coverage) x++
      const isZero = coverage === 0
      const sign = isZero ? 1 : -1
      const lCov = a > 0 && a >= firstNonZero ? pixels[base + (a - 1) * stride]! : -1
      const rCov =
        x < lastNonZero
          ? pixels[base + (x + 1) * stride]!
          : x === lastNonZero && x + 1 < width
            ? 0
            : -1
      const lSc = lCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[lCov]!
      const rSc = rCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[rCov]!
      const lCost = lSc > 0 ? lSc : 0
      const rCost = rSc > 0 ? rSc : 0
      const mid = rCov < 0 ? x : lCov < 0 ? a - 1 : (a + x - (rCost < lCost ? 1 : 0)) >> 1
      const lEnd = lCov < 0 ? a - 1 : mid < a + maxRadius - 1 ? mid : a + maxRadius - 1
      const rStart = rCov < 0 ? x + 1 : mid + 1 > x - maxRadius + 1 ? mid + 1 : x - maxRadius + 1
      for (let p = a, d = 1; p <= lEnd; p++, d++) distances[distRow + p] = sign * (d * d + lCost)
      if (lEnd + 1 < rStart) {
        distances.fill(sign * FAR_DISTANCE_SQUARED, distRow + lEnd + 1, distRow + rStart)
      }
      for (let p = rStart, d = x + 1 - rStart; p <= x; p++, d--) {
        distances[distRow + p] = sign * (d * d + rCost)
      }
    } else {
      distances[distRow + x] = SEED_COST[coverage]!
    }
  }
}

let scanBandCount = 0
let scanBandMinX = 0
let scanBandMaxX = -1
let scanLastActiveY = -1

function scanBand(
  pixels: AlphaPixels,
  stride: 1 | 4,
  width: number,
  scanY: number,
  effectiveEndY: number,
  skipEmptyRows: boolean,
  maxRadius: number,
): number {
  let bandCount = 0
  let bandMinX = width
  let bandMaxX = -1
  let lastActiveY = -1
  const gapLimit = 2 * maxRadius
  const alphaOff = stride === 4 ? 3 : 0
  for (; scanY < effectiveEndY; scanY++) {
    const rowBase = scanY * width * stride + alphaOff
    let firstNonZero = 0
    while (firstNonZero < width && pixels[rowBase + firstNonZero * stride] === 0) firstNonZero++
    if (firstNonZero === width) {
      if (!skipEmptyRows) {
        scratchFirstInk[bandCount] = width
        scratchLastInk[bandCount] = -1
        scratchActiveRows[bandCount++] = scanY
        lastActiveY = scanY
      } else if (bandCount > 0 && scanY - lastActiveY >= gapLimit) {
        scanY++
        break
      }
      continue
    }
    let lastNonZero = width - 1
    while (lastNonZero > firstNonZero && pixels[rowBase + lastNonZero * stride] === 0) lastNonZero--
    scratchFirstInk[bandCount] = firstNonZero
    scratchLastInk[bandCount] = lastNonZero
    scratchActiveRows[bandCount++] = scanY
    lastActiveY = scanY
    if (firstNonZero < bandMinX) bandMinX = firstNonZero
    if (lastNonZero > bandMaxX) bandMaxX = lastNonZero
  }
  scanBandCount = bandCount
  scanBandMinX = bandMinX
  scanBandMaxX = bandMaxX
  scanLastActiveY = lastActiveY
  return scanY
}

function encodeBandColumns(
  distances: Float32Array,
  inside: Float32Array,
  outside: Float32Array,
  activeRows: Int32Array,
  encoded: Uint8Array,
  colStart: number,
  colEnd: number,
  bandCount: number,
  distStride: number,
  contiguousBand: boolean,
  firstActiveY: number,
  yBase: number,
  lastLocal: number,
  bandHeight: number,
  clampSqDist: number,
  maxRadius: number,
  width: number,
  outYStart: number,
  outLastY: number,
  scale255: number,
  sentinel: number,
): void {
  const localBase = firstActiveY - yBase
  for (let x = colStart; x <= colEnd; x++) {
    let r = 0
    let offset = x
    while (r < bandCount && distances[offset]! >= clampSqDist) {
      r++
      offset += distStride
    }
    if (r === bandCount) continue

    const firstInSeed = contiguousBand ? localBase + r : activeRows[r]! - yBase
    let lastInSeed = firstInSeed
    let firstNeg = -1
    let lastNeg = -1
    let negCount = 0
    let maxNegDist = 0
    for (; r < bandCount; r++, offset += distStride) {
      const distance = distances[offset]!
      if (distance >= clampSqDist) continue
      const ly = contiguousBand ? localBase + r : activeRows[r]! - yBase
      lastInSeed = ly
      if (distance >= 0) {
        inside[ly] = distance
      } else {
        const negDist = -distance
        inside[ly] = 0
        outside[ly] = negDist
        if (negDist > maxNegDist) maxNegDist = negDist
        if (firstNeg < 0) firstNeg = ly
        lastNeg = ly
        negCount++
      }
    }
    let yStart = 0
    let yEnd = lastLocal
    if (negCount < bandHeight) {
      edt1d(inside, firstInSeed, lastInSeed, 0, lastLocal, clampSqDist, maxRadius)
      yStart = edtMinOut
      yEnd = edtMaxOut
    }
    if (maxNegDist > 1) {
      edt1d(
        outside,
        firstNeg > 0 ? firstNeg - 1 : 0,
        lastNeg < lastLocal ? lastNeg + 1 : lastLocal,
        firstNeg,
        lastNeg,
        clampSqDist,
        maxRadius,
      )
    }

    const globalYStart = yBase + yStart
    const globalYEnd = yBase + yEnd
    const gqStart = globalYStart > outYStart ? globalYStart : outYStart
    const gqEnd = globalYEnd < outLastY ? globalYEnd : outLastY
    if (gqStart <= gqEnd) {
      let ly = gqStart - yBase
      const qEnd = gqEnd - yBase
      let idx = (gqStart - outYStart) * width + x
      for (; ly <= qEnd; ly++, idx += width) {
        const inSq = inside[ly]!
        if (inSq > 0) {
          if (inSq < clampSqDist) encoded[idx] = (128 - Math.sqrt(inSq) * scale255) | 0
        } else {
          const outSq = outside[ly]!
          encoded[idx] = outSq >= clampSqDist ? 255 : (128 + Math.sqrt(outSq) * scale255) | 0
        }
      }
    }
    if (firstNeg >= 0) {
      for (let c = firstNeg; c <= lastNeg; c++) outside[c] = 0
    }
    for (let c = yStart; c <= yEnd; c++) inside[c] = sentinel
  }
}

function encodeSdf(
  pixels: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
  stride: 1 | 4,
  outYStart = 0,
  outYEnd = height,
): Uint8Array {
  const pixelCount = assertInputs(
    pixels,
    width,
    height,
    pxRange,
    stride,
    stride === 1 ? 'encodeSdfFromAlpha' : 'encodeSdfFromRgba',
  )
  if (
    !Number.isInteger(outYStart) ||
    !Number.isInteger(outYEnd) ||
    outYStart < 0 ||
    outYEnd > height ||
    outYStart >= outYEnd
  ) {
    throw new RangeError('encodeSdf: invalid strip row bounds')
  }
  const outLength =
    outYStart === 0 && outYEnd === height ? pixelCount : width * (outYEnd - outYStart)
  const scale255 = 255 / pxRange
  const clampSqDist = 0.25 * pxRange * pxRange * (1 + 1e-6)
  // Keep the general encoder's behavior if the squared range underflows to zero.
  if (pxRange <= 2 && clampSqDist > 0) {
    return encodeNarrowSdf(pixels, new Uint8Array(outLength), stride, pxRange, outYStart * width)
  }
  const skipEmptyRows = clampSqDist <= FAR_DISTANCE_SQUARED
  if (skipEmptyRows && LITTLE_ENDIAN) {
    const wasmEncoded = encodeSdfWasm(pixels, width, height, pxRange, stride, outYStart, outYEnd)
    if (wasmEncoded) return wasmEncoded
  }
  const encoded = new Uint8Array(outLength)
  // At half the range or farther the encoded byte already reaches its endpoint.
  const maxRadius = skipEmptyRows
    ? Math.max(1, Math.ceil(0.5 * pxRange) - 1)
    : Math.max(width, height)
  const searchHalo = skipEmptyRows ? Math.ceil(0.5 * pxRange + 1) : height
  // Pad power-of-two widths by one 64-byte cache line (16 floats) so vertical
  // column gathers do not alias onto the same L1 cache set on every row.
  const distStride = (width & 63) === 0 ? width + 16 : width
  const effectiveStartY = skipEmptyRows && outYStart > searchHalo ? outYStart - searchHalo : 0
  const effectiveEndY =
    skipEmptyRows && outYEnd + searchHalo < height ? outYEnd + searchHalo : height
  if (scratchActiveRows.length < height) {
    const cap = height < 512 ? 512 : height
    scratchActiveRows = new Int32Array(cap)
    scratchFirstInk = new Int32Array(cap)
    scratchLastInk = new Int32Array(cap)
  }
  const activeRows = scratchActiveRows
  const sentinel = skipEmptyRows ? FAR_DISTANCE_SQUARED : clampSqDist
  const lastRow = height - 1

  let anyNonZero = false
  let scanY = effectiveStartY
  while (scanY < effectiveEndY) {
    scanY = scanBand(pixels, stride, width, scanY, effectiveEndY, skipEmptyRows, maxRadius)
    const bandCount = scanBandCount
    const bandMinX = scanBandMinX
    const bandMaxX = scanBandMaxX
    const lastActiveY = scanLastActiveY

    if (bandCount === 0) break
    if (bandMaxX >= 0) anyNonZero = true
    if (!anyNonZero) {
      const byte = 128 - Math.sqrt(FAR_DISTANCE_SQUARED) * scale255
      const fillByte = byte <= 0 ? 0 : byte | 0
      if (fillByte !== 0) encoded.fill(fillByte)
      if (scratchDistances.length > 4_500_000) scratchDistances = new Float32Array(0)
      return encoded
    }

    const firstActiveY = activeRows[0]!
    const contiguousBand = lastActiveY - firstActiveY === bandCount - 1
    const bandMinY = skipEmptyRows ? (firstActiveY > maxRadius ? firstActiveY - maxRadius : 0) : 0
    const bandMaxY = skipEmptyRows
      ? lastActiveY + maxRadius < lastRow
        ? lastActiveY + maxRadius
        : lastRow
      : lastRow
    if (bandMaxY < outYStart || bandMinY >= outYEnd) continue

    const colStart = skipEmptyRows ? (bandMinX > maxRadius ? bandMinX - maxRadius : 0) : 0
    const colEnd = skipEmptyRows
      ? bandMaxX + maxRadius < width - 1
        ? bandMaxX + maxRadius
        : width - 1
      : width - 1

    // Horizontal distances are consumed one band at a time, including every row
    // for ranges where the finite missing-seed distance can affect the output.
    const needed = distStride * bandCount
    if (scratchDistances.length < needed) scratchDistances = new Float32Array(needed)
    const distances = scratchDistances
    for (let r = 0; r < bandCount; r++) {
      const distRow = r * distStride
      const pixelRow = activeRows[r]! * width
      const first = scratchFirstInk[r]!
      if (first === width) {
        distances.fill(FAR_DISTANCE_SQUARED, distRow + colStart, distRow + colEnd + 1)
        continue
      }
      const last = scratchLastInk[r]!
      horizontalRowDistances(
        pixels,
        pixelRow,
        stride,
        distances,
        distRow,
        colStart,
        colEnd,
        first,
        last,
        maxRadius,
        width,
      )
    }
    const bandHeight = bandMaxY - bandMinY + 1
    if (scratchInside.length < bandHeight) {
      const cap = bandHeight < 512 ? 512 : bandHeight
      scratchParabolaIndices = new Int32Array(cap)
      scratchParabolaCosts = new Float64Array(cap)
      scratchParabolaOffsets = new Float64Array(cap)
      scratchBoundaries = new Float64Array(cap)
      scratchInside = new Float32Array(cap)
      scratchOutside = new Float32Array(cap)
      scratchInside.fill(sentinel)
      scratchSentinel = sentinel
    } else if (scratchSentinel !== sentinel) {
      scratchInside.fill(sentinel)
      scratchSentinel = sentinel
    }
    const inside = scratchInside
    const outside = scratchOutside
    const lastLocal = bandHeight - 1
    const outLastY = outYEnd - 1

    encodeBandColumns(
      distances,
      inside,
      outside,
      activeRows,
      encoded,
      colStart,
      colEnd,
      bandCount,
      distStride,
      contiguousBand,
      firstActiveY,
      bandMinY,
      lastLocal,
      bandHeight,
      clampSqDist,
      maxRadius,
      width,
      outYStart,
      outLastY,
      scale255,
      sentinel,
    )
  }

  if (scratchDistances.length > 4_500_000) scratchDistances = new Float32Array(0)
  return encoded
}

/**
 * Encode an alpha coverage mask as a single-channel signed distance field.
 *
 * The returned byte uses the conventional SDF encoding:
 *
 * - the edge is 0.5 (the nearest byte representation is 128),
 * - inside pixels are greater than 0.5,
 * - outside pixels are less than 0.5,
 * - `pxRange` pixels of signed distance span one encoded unit.
 *
 * Fractional source alpha is retained as a sub-pixel seed cost rather than
 * thresholded away. The two exact Euclidean distance transforms are O(width *
 * height); temporary storage is one active row band plus O(height) scratch.
 */
export function encodeSdfFromAlpha(
  alpha: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
): Uint8Array {
  return encodeSdf(alpha, width, height, pxRange, 1)
}

/**
 * @internal Equivalent to `encodeSdfFromAlpha(alphaOfRgba(rgba, width * height), ...)`,
 * reading the alpha channel directly from packed RGBA bytes without an intermediate buffer.
 */
export function encodeSdfFromRgba(
  rgba: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
  outYStart?: number,
  outYEnd?: number,
): Uint8Array {
  return encodeSdf(rgba, width, height, pxRange, 4, outYStart, outYEnd)
}

/**
 * @internal Equivalent to `encodeSdfFromRgba` over the concatenation of `top` and `bottom`,
 * copying both slices directly into WASM memory when the WASM SIMD path is active.
 */
export function encodeSdfFromRgbaSlices(
  top: AlphaPixels,
  bottom: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
): Uint8Array {
  if (!isAlphaPixels(top) || !isAlphaPixels(bottom)) {
    throw new TypeError('encodeSdfFromRgbaSlices: slices must be a Uint8Array or Uint8ClampedArray')
  }
  const totalBytes = top.byteLength + bottom.byteLength
  assertGrid(totalBytes, width, height, pxRange, 4, 'encodeSdfFromRgbaSlices')
  const clampSqDist = 0.25 * pxRange * pxRange * (1 + 1e-6)
  const skipEmptyRows = clampSqDist <= FAR_DISTANCE_SQUARED
  if ((pxRange > 2 || clampSqDist === 0) && skipEmptyRows && LITTLE_ENDIAN) {
    const wasmEncoded = encodeSdfWasmSlices(top, bottom, width, height, pxRange, 0, height)
    if (wasmEncoded) return wasmEncoded
  }
  const combined = new Uint8ClampedArray(totalBytes)
  combined.set(top, 0)
  combined.set(bottom, top.byteLength)
  return encodeSdfFromRgba(combined, width, height, pxRange)
}
