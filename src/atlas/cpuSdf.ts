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

function assertInputs(
  pixels: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
  stride: 1 | 4,
  name: string,
): number {
  if (!(pixels instanceof Uint8Array) && !(pixels instanceof Uint8ClampedArray)) {
    throw new TypeError(`${name}: alpha must be a Uint8Array or Uint8ClampedArray`)
  }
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
  if (pixels.length !== pixelCount * stride) {
    throw new RangeError(
      `${name}: alpha length ${pixels.length} does not match ${stride === 1 ? 'width * height' : 'width * height * 4'} (${pixelCount * stride})`,
    )
  }
  if (!Number.isFinite(pxRange) || pxRange <= 0) {
    throw new RangeError(`${name}: pxRange must be a positive finite number`)
  }

  return pixelCount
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
  if (first === endSeed) {
    const minOut = first - maxRadius > outStart ? first - maxRadius : outStart
    const maxOut = first + maxRadius < outEnd ? first + maxRadius : outEnd
    for (let q = minOut; q < first; q++) {
      const delta = first - q
      const d = delta * delta + firstCost
      if (d < grid[q]!) grid[q] = d
    }
    for (let q = first + 1; q <= maxOut; q++) {
      const delta = q - first
      const d = delta * delta + firstCost
      if (d < grid[q]!) grid[q] = d
    }
    edtMinOut = minOut
    edtMaxOut = maxOut
    return
  }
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

  const minOut = first - maxRadius > outStart ? first - maxRadius : outStart
  const lastSeed = parabolaIndices[envelopeEnd]!
  const maxOut = lastSeed + maxRadius < outEnd ? lastSeed + maxRadius : outEnd
  let b0 = minOut
  for (let e = 0; e <= envelopeEnd; e++) {
    const b1 = e === envelopeEnd ? maxOut : Math.floor(boundaries[e + 1]! * 0.5)
    if (b1 >= b0) {
      const nearest = parabolaIndices[e]!
      const cost = parabolaCosts[e]!
      const r0 = nearest - maxRadius
      const r1 = nearest + maxRadius
      const s1 = maxOut < b1 ? maxOut : b1
      const segStart = b0 > r0 ? b0 : r0
      const segEnd = s1 < r1 ? s1 : r1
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

const SEED_COST = Float32Array.from({ length: 256 }, (_, coverage) => {
  const edgeOffset = 0.5 - coverage / 255
  const sq = Math.fround(edgeOffset * edgeOffset)
  return coverage < 128 ? sq : -sq
})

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
let scratchParabolaCosts = new Float32Array(0)
let scratchParabolaOffsets = new Float64Array(0)
let scratchBoundaries = new Float64Array(0)
let scratchInside = new Float32Array(0)
let scratchOutside = new Float32Array(0)
let scratchActiveRows = new Int32Array(0)
let scratchFirstInk = new Int32Array(0)
let scratchLastInk = new Int32Array(0)

function fillMargin(
  distances: Float32Array,
  distRow: number,
  colStart: number,
  colEnd: number,
  firstNonZero: number,
  lastNonZero: number,
  firstCov: number,
  lastCov: number,
  maxRadius: number,
): void {
  if (firstNonZero > colStart) {
    const sc = SEED_COST[firstCov]!
    const rCost = sc > 0 ? sc : 0
    const rStart = firstNonZero - maxRadius > colStart ? firstNonZero - maxRadius : colStart
    if (colStart < rStart)
      distances.fill(FAR_DISTANCE_SQUARED, distRow + colStart, distRow + rStart)
    for (let p = rStart, d = firstNonZero - rStart; p < firstNonZero; p++, d--) {
      distances[distRow + p] = d * d + rCost
    }
  }
  if (lastNonZero < colEnd) {
    const sc = SEED_COST[lastCov]!
    const lCost = sc > 0 ? sc : 0
    const lEnd = lastNonZero + maxRadius < colEnd ? lastNonZero + maxRadius : colEnd
    for (let p = lastNonZero + 1, d = 1; p <= lEnd; p++, d++) {
      distances[distRow + p] = d * d + lCost
    }
    if (lEnd < colEnd)
      distances.fill(FAR_DISTANCE_SQUARED, distRow + lEnd + 1, distRow + colEnd + 1)
  }
}

/**
 * Alpha seeds cost less than 0.25. A closer seed therefore always beats a
 * farther seed in the same direction (squared integer distances differ by at
 * least one). Each empty or solid run is bounded by at most one seed on each
 * side, so one pass splits each run at its midpoint and fills both ends.
 */
function horizontalRowDistances(
  alpha: AlphaPixels,
  alphaRow: number,
  distances: Float32Array,
  distRow: number,
  colStart: number,
  colEnd: number,
  firstNonZero: number,
  lastNonZero: number,
  maxRadius: number,
  width: number,
): void {
  if (firstNonZero > colStart || lastNonZero < colEnd) {
    fillMargin(
      distances,
      distRow,
      colStart,
      colEnd,
      firstNonZero,
      lastNonZero,
      alpha[alphaRow + firstNonZero]!,
      alpha[alphaRow + lastNonZero]!,
      maxRadius,
    )
  }
  for (let x = firstNonZero; x <= lastNonZero; x++) {
    const coverage = alpha[alphaRow + x]!
    if (coverage === 0 || coverage === 255) {
      const a = x
      while (x + 1 <= lastNonZero && alpha[alphaRow + x + 1] === coverage) x++
      const isZero = coverage === 0
      const sign = isZero ? 1 : -1
      const lCov = a > 0 ? alpha[alphaRow + a - 1]! : -1
      const rCov = x < lastNonZero ? alpha[alphaRow + x + 1]! : x + 1 < width ? 0 : -1
      const lSc = lCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[lCov]!
      const rSc = rCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[rCov]!
      const lCost = lSc > 0 ? lSc : 0
      const rCost = rSc > 0 ? rSc : 0
      const mid = rCov < 0 ? x : lCov < 0 ? a - 1 : (a + x - (rCost < lCost ? 1 : 0)) >> 1
      const lEnd = lCov < 0 ? a - 1 : mid < a + maxRadius - 1 ? mid : a + maxRadius - 1
      const rStart = rCov < 0 ? x + 1 : mid + 1 > x - maxRadius + 1 ? mid + 1 : x - maxRadius + 1
      for (let p = a, d = 1; p <= lEnd; p++, d++) distances[distRow + p] = sign * (d * d + lCost)
      if (lEnd + 1 < rStart) {
        const far = sign * FAR_DISTANCE_SQUARED
        if (rStart - lEnd <= 17) {
          for (let p = lEnd + 1; p < rStart; p++) distances[distRow + p] = far
        } else {
          distances.fill(far, distRow + lEnd + 1, distRow + rStart)
        }
      }
      for (let p = rStart, d = x + 1 - rStart; p <= x; p++, d--) {
        distances[distRow + p] = sign * (d * d + rCost)
      }
    } else {
      distances[distRow + x] = SEED_COST[coverage]!
    }
  }
}

function horizontalRgbaRowDistances(
  pixels: AlphaPixels,
  base: number,
  distances: Float32Array,
  distRow: number,
  colStart: number,
  colEnd: number,
  firstNonZero: number,
  lastNonZero: number,
  maxRadius: number,
  width: number,
): void {
  if (firstNonZero > colStart || lastNonZero < colEnd) {
    fillMargin(
      distances,
      distRow,
      colStart,
      colEnd,
      firstNonZero,
      lastNonZero,
      pixels[base + (firstNonZero << 2)]!,
      pixels[base + (lastNonZero << 2)]!,
      maxRadius,
    )
  }
  for (let x = firstNonZero; x <= lastNonZero; x++) {
    const coverage = pixels[base + (x << 2)]!
    if (coverage === 0 || coverage === 255) {
      const a = x
      while (x + 1 <= lastNonZero && pixels[base + ((x + 1) << 2)] === coverage) x++
      const isZero = coverage === 0
      const sign = isZero ? 1 : -1
      const lCov = a > 0 ? pixels[base + ((a - 1) << 2)]! : -1
      const rCov = x < lastNonZero ? pixels[base + ((x + 1) << 2)]! : x + 1 < width ? 0 : -1
      const lSc = lCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[lCov]!
      const rSc = rCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[rCov]!
      const lCost = lSc > 0 ? lSc : 0
      const rCost = rSc > 0 ? rSc : 0
      const mid = rCov < 0 ? x : lCov < 0 ? a - 1 : (a + x - (rCost < lCost ? 1 : 0)) >> 1
      const lEnd = lCov < 0 ? a - 1 : mid < a + maxRadius - 1 ? mid : a + maxRadius - 1
      const rStart = rCov < 0 ? x + 1 : mid + 1 > x - maxRadius + 1 ? mid + 1 : x - maxRadius + 1
      for (let p = a, d = 1; p <= lEnd; p++, d++) distances[distRow + p] = sign * (d * d + lCost)
      if (lEnd + 1 < rStart) {
        const far = sign * FAR_DISTANCE_SQUARED
        if (rStart - lEnd <= 17) {
          for (let p = lEnd + 1; p < rStart; p++) distances[distRow + p] = far
        } else {
          distances.fill(far, distRow + lEnd + 1, distRow + rStart)
        }
      }
      for (let p = rStart, d = x + 1 - rStart; p <= x; p++, d--) {
        distances[distRow + p] = sign * (d * d + rCost)
      }
    } else {
      distances[distRow + x] = SEED_COST[coverage]!
    }
  }
}

function horizontalRgbaRowDistancesU32(
  u32: Uint32Array,
  pixelRow: number,
  distances: Float32Array,
  distRow: number,
  colStart: number,
  colEnd: number,
  firstNonZero: number,
  lastNonZero: number,
  maxRadius: number,
  width: number,
): void {
  if (firstNonZero > colStart || lastNonZero < colEnd) {
    fillMargin(
      distances,
      distRow,
      colStart,
      colEnd,
      firstNonZero,
      lastNonZero,
      u32[pixelRow + firstNonZero]! >>> 24,
      u32[pixelRow + lastNonZero]! >>> 24,
      maxRadius,
    )
  }
  const dOff = distRow - pixelRow
  const pLast = pixelRow + lastNonZero
  const pWidth = pixelRow + width
  for (let p = pixelRow + firstNonZero; p <= pLast; p++) {
    const word = u32[p]!
    if (word < 0x01000000 || word >= 0xff000000) {
      const isZero = word < 0x01000000
      const a = p
      if (isZero) {
        while (
          p + 4 <= pLast &&
          (u32[p + 1]! | u32[p + 2]! | u32[p + 3]! | u32[p + 4]!) >>> 24 === 0
        ) {
          p += 4
        }
        while (p + 1 <= pLast && u32[p + 1]! < 0x01000000) p++
      } else {
        while (
          p + 4 <= pLast &&
          (u32[p + 1]! & u32[p + 2]! & u32[p + 3]! & u32[p + 4]!) >>> 24 === 255
        ) {
          p += 4
        }
        while (p + 1 <= pLast && u32[p + 1]! >= 0xff000000) p++
      }
      const sign = isZero ? 1 : -1
      const lCov = a > pixelRow ? u32[a - 1]! >>> 24 : -1
      const rCov = p < pLast ? u32[p + 1]! >>> 24 : p + 1 < pWidth ? 0 : -1
      const lSc = lCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[lCov]!
      const rSc = rCov < 0 ? FAR_DISTANCE_SQUARED : sign * SEED_COST[rCov]!
      const lCost = lSc > 0 ? lSc : 0
      const rCost = rSc > 0 ? rSc : 0
      const mid = rCov < 0 ? p : lCov < 0 ? a - 1 : (a + p - (rCost < lCost ? 1 : 0)) >> 1
      const lEnd = lCov < 0 ? a - 1 : mid < a + maxRadius - 1 ? mid : a + maxRadius - 1
      const rStart = rCov < 0 ? p + 1 : mid + 1 > p - maxRadius + 1 ? mid + 1 : p - maxRadius + 1
      for (let dp = dOff + a, end = dOff + lEnd, d = 1; dp <= end; dp++, d++) {
        distances[dp] = sign * (d * d + lCost)
      }
      if (lEnd + 1 < rStart) {
        const far = sign * FAR_DISTANCE_SQUARED
        if (rStart - lEnd <= 65) {
          for (let dp = dOff + lEnd + 1, end = dOff + rStart; dp < end; dp++) distances[dp] = far
        } else {
          distances.fill(far, dOff + lEnd + 1, dOff + rStart)
        }
      }
      for (let dp = dOff + rStart, end = dOff + p, d = p + 1 - rStart; dp <= end; dp++, d--) {
        distances[dp] = sign * (d * d + rCost)
      }
    } else {
      distances[dOff + p] = SEED_COST[word >>> 24]!
    }
  }
}

let scanBandCount = 0
let scanBandMinX = 0
let scanBandMaxX = -1
let scanLastActiveY = -1

function scanBandRgbaU32(
  u32: Uint32Array,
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
  for (; scanY < effectiveEndY; scanY++) {
    const pixelRow = scanY * width
    const pEnd = pixelRow + width
    let p = pixelRow
    while (
      p + 8 <= pEnd &&
      (u32[p]! |
        u32[p + 1]! |
        u32[p + 2]! |
        u32[p + 3]! |
        u32[p + 4]! |
        u32[p + 5]! |
        u32[p + 6]! |
        u32[p + 7]!) >>>
        24 ===
        0
    ) {
      p += 8
    }
    while (p + 4 <= pEnd && (u32[p]! | u32[p + 1]! | u32[p + 2]! | u32[p + 3]!) >>> 24 === 0) {
      p += 4
    }
    while (p < pEnd && u32[p]! < 0x01000000) p++
    const firstNonZero = p - pixelRow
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
    let q = pEnd - 1
    while (q - 4 >= p && (u32[q]! | u32[q - 1]! | u32[q - 2]! | u32[q - 3]!) >>> 24 === 0) {
      q -= 4
    }
    while (q > p && u32[q]! < 0x01000000) q--
    const lastNonZero = q - pixelRow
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

function scanBandGeneric(
  pixels: AlphaPixels,
  u32: Uint32Array | null,
  isRgba: boolean,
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
  for (; scanY < effectiveEndY; scanY++) {
    const pixelRow = scanY * width
    let firstNonZero = 0
    let lastNonZero = width - 1
    if (!isRgba) {
      if (u32 !== null && (pixelRow & 3) === 0) {
        const wStart = pixelRow >>> 2
        const wEnd = wStart + (width >>> 2)
        let w = wStart
        while (w < wEnd && u32[w] === 0) w++
        firstNonZero = (w - wStart) << 2
      }
      while (firstNonZero < width && pixels[pixelRow + firstNonZero] === 0) firstNonZero++
      if (firstNonZero < width) {
        if (u32 !== null && ((pixelRow + width) & 3) === 0) {
          const wMin = (pixelRow + firstNonZero) >>> 2
          let w = ((pixelRow + width) >>> 2) - 1
          while (w > wMin && u32[w] === 0) w--
          lastNonZero = ((w - (pixelRow >>> 2) + 1) << 2) - 1
          if (lastNonZero >= width) lastNonZero = width - 1
        }
        while (lastNonZero > firstNonZero && pixels[pixelRow + lastNonZero] === 0) lastNonZero--
      }
    } else {
      const rgbaRowBase = pixelRow << 2
      while (firstNonZero < width && pixels[rgbaRowBase + (firstNonZero << 2) + 3] === 0) {
        firstNonZero++
      }
      if (firstNonZero < width) {
        while (lastNonZero > firstNonZero && pixels[rgbaRowBase + (lastNonZero << 2) + 3] === 0) {
          lastNonZero--
        }
      }
    }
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
  const isRgba = stride === 4
  const encoded = new Uint8Array(
    outYStart === 0 && outYEnd === height ? pixelCount : width * (outYEnd - outYStart),
  )
  const scale255 = 255 / pxRange
  const clampSqDist = 0.25 * pxRange * pxRange * (1 + 1e-6)
  // Keep the general encoder's behavior if the squared range underflows to zero.
  if (pxRange <= 2 && clampSqDist > 0) {
    return encodeNarrowSdf(pixels, encoded, stride, pxRange, outYStart * width)
  }
  const skipEmptyRows = clampSqDist <= FAR_DISTANCE_SQUARED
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
  if (scratchParabolaIndices.length < height) {
    scratchParabolaIndices = new Int32Array(height)
    scratchParabolaCosts = new Float32Array(height)
    scratchParabolaOffsets = new Float64Array(height)
    scratchBoundaries = new Float64Array(height)
    scratchInside = new Float32Array(height)
    scratchOutside = new Float32Array(height)
    scratchActiveRows = new Int32Array(height)
    scratchFirstInk = new Int32Array(height)
    scratchLastInk = new Int32Array(height)
  }
  const activeRows = scratchActiveRows
  const inside = scratchInside
  const outside = scratchOutside
  const sentinel = skipEmptyRows ? FAR_DISTANCE_SQUARED : clampSqDist
  inside.fill(sentinel, 0, height)
  outside.fill(0, 0, height)
  const lastRow = height - 1
  const u32 =
    (!isRgba || LITTLE_ENDIAN) && (pixels.byteOffset & 3) === 0
      ? new Uint32Array(pixels.buffer, pixels.byteOffset, pixels.byteLength >>> 2)
      : null

  const rgbaWords = isRgba ? u32 : null

  let anyNonZero = false
  let scanY = effectiveStartY
  while (scanY < effectiveEndY) {
    scanY = rgbaWords
      ? scanBandRgbaU32(rgbaWords, width, scanY, effectiveEndY, skipEmptyRows, maxRadius)
      : scanBandGeneric(pixels, u32, isRgba, width, scanY, effectiveEndY, skipEmptyRows, maxRadius)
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
      if (rgbaWords) {
        horizontalRgbaRowDistancesU32(
          rgbaWords,
          pixelRow,
          distances,
          distRow,
          colStart,
          colEnd,
          first,
          last,
          maxRadius,
          width,
        )
      } else if (!isRgba) {
        horizontalRowDistances(
          pixels,
          pixelRow,
          distances,
          distRow,
          colStart,
          colEnd,
          first,
          last,
          maxRadius,
          width,
        )
      } else {
        horizontalRgbaRowDistances(
          pixels,
          (pixelRow << 2) + 3,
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
    }
    const bandHeight = bandMaxY - bandMinY + 1
    const outLastY = outYEnd - 1

    for (let x = colStart; x <= colEnd; x++) {
      let r = 0
      let offset = x
      while (r < bandCount && distances[offset]! >= clampSqDist) {
        r++
        offset += distStride
      }
      if (r === bandCount) continue
      const firstInSeed = contiguousBand ? firstActiveY + r : activeRows[r]!
      let lastInSeed = firstInSeed
      let firstNeg = -1
      let lastNeg = -1
      let negCount = 0
      // Avoid activeRows[r] indirection when the vertical band has no skipped empty rows.
      if (contiguousBand) {
        for (; r < bandCount; r++, offset += distStride) {
          const distance = distances[offset]!
          if (distance >= clampSqDist) continue
          const y = firstActiveY + r
          lastInSeed = y
          if (distance >= 0) {
            inside[y] = distance
          } else {
            inside[y] = 0
            outside[y] = -distance
            if (firstNeg < 0) firstNeg = y
            lastNeg = y
            negCount++
          }
        }
      } else {
        for (; r < bandCount; r++, offset += distStride) {
          const distance = distances[offset]!
          if (distance >= clampSqDist) continue
          const y = activeRows[r]!
          lastInSeed = y
          if (distance >= 0) {
            inside[y] = distance
          } else {
            inside[y] = 0
            outside[y] = -distance
            if (firstNeg < 0) firstNeg = y
            lastNeg = y
            negCount++
          }
        }
      }
      let yStart = bandMinY
      let yEnd = bandMaxY
      if (negCount < bandHeight) {
        edt1d(inside, firstInSeed, lastInSeed, bandMinY, bandMaxY, clampSqDist, maxRadius)
        yStart = edtMinOut
        yEnd = edtMaxOut
      }
      const qStart = yStart > outYStart ? yStart : outYStart
      const qEnd = yEnd < outLastY ? yEnd : outLastY
      if (firstNeg >= 0) {
        edt1d(
          outside,
          firstNeg > 0 ? firstNeg - 1 : 0,
          lastNeg < lastRow ? lastNeg + 1 : lastRow,
          firstNeg,
          lastNeg,
          clampSqDist,
          maxRadius,
        )
      }
      if (qStart <= qEnd) {
        let y = qStart
        let idx = (y - outYStart) * width + x
        if (firstNeg < 0) {
          for (; y <= qEnd; y++, idx += width) {
            const inSq = inside[y]!
            if (inSq < clampSqDist) encoded[idx] = (128 - Math.sqrt(inSq) * scale255) | 0
          }
        } else {
          const pureInEnd = firstNeg - 1 < qEnd ? firstNeg - 1 : qEnd
          for (; y <= pureInEnd; y++, idx += width) {
            const inSq = inside[y]!
            if (inSq < clampSqDist) encoded[idx] = (128 - Math.sqrt(inSq) * scale255) | 0
          }
          const negEnd = lastNeg < qEnd ? lastNeg : qEnd
          for (; y <= negEnd; y++, idx += width) {
            const inSq = inside[y]!
            if (inSq > 0) {
              if (inSq < clampSqDist) encoded[idx] = (128 - Math.sqrt(inSq) * scale255) | 0
            } else {
              const outSq = outside[y]!
              encoded[idx] = outSq >= clampSqDist ? 255 : (128 + Math.sqrt(outSq) * scale255) | 0
            }
          }
          for (; y <= qEnd; y++, idx += width) {
            const inSq = inside[y]!
            if (inSq < clampSqDist) encoded[idx] = (128 - Math.sqrt(inSq) * scale255) | 0
          }
        }
      }
      if (firstNeg >= 0) {
        for (let c = firstNeg; c <= lastNeg; c++) outside[c] = 0
      }
      for (let c = yStart; c <= yEnd; c++) inside[c] = sentinel
    }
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
