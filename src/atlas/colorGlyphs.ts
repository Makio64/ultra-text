interface ColorSlot {
  readonly x: number
  readonly y: number
  readonly width: number
  readonly height: number
}

const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1

/** @internal Probe a glyph without constructing a colour band. */
export function slotHasColor(
  white: Uint8ClampedArray,
  black: Uint8ClampedArray,
  width: number,
  slot: ColorSlot,
): boolean {
  if (LITTLE_ENDIAN && (white.byteOffset & 3) === 0 && (black.byteOffset & 3) === 0) {
    const light = new Int32Array(white.buffer, white.byteOffset, white.byteLength >>> 2)
    const dark = new Int32Array(black.buffer, black.byteOffset, black.byteLength >>> 2)
    const highBits = 0x808080
    let row = slot.y * width + slot.x
    const end = row + slot.height * width
    const slotW = slot.width
    for (; row < end; row += width) {
      for (let at = row, rowEnd = row + slotW; at < rowEnd; at++) {
        const w = light[at]!
        if (w >= 0) continue
        const b = dark[at]!
        if ((w & ~b & highBits) === highBits && ((w - b) & highBits) === highBits) continue
        return true
      }
    }
    return false
  }
  const rowBytes = width * 4
  const slotBytes = slot.width * 4
  const start = (slot.y * width + slot.x) * 4
  const end = start + slot.height * rowBytes
  for (let row = start; row < end; row += rowBytes) {
    for (let at = row; at < row + slotBytes; at += 4) {
      if (white[at + 3]! < 128) continue
      if (
        white[at]! - black[at]! < 128 ||
        white[at + 1]! - black[at + 1]! < 128 ||
        white[at + 2]! - black[at + 2]! < 128
      ) {
        return true
      }
    }
  }
  return false
}

let scratchDistances = new Uint16Array(0)

/**
 * The nearest Manhattan-distance seed, with ties going to the first seed in raster order.
 * First find the nearest seed in each row (left wins ties), then compare rows (top wins ties).
 */
function spreadColors(
  words: Uint32Array,
  white: Uint8ClampedArray,
  width: number,
  firstInk: number,
  lastInk: number,
): void {
  const top = Math.floor(firstInk / width) * width
  const bottom = (Math.floor(lastInk / width) + 1) * width
  const count = bottom - top
  const far = width + count / width
  let distances: Uint16Array | Float64Array
  if (far > 0xffff) distances = new Float64Array(count)
  else if (count > 65536) distances = new Uint16Array(count)
  else {
    if (scratchDistances.length < count) scratchDistances = new Uint16Array(count)
    distances = scratchDistances
  }

  // Write an empty row span using its nearest horizontal seed and the previous row's result.
  const fillSpan = (
    start: number,
    end: number,
    horizontal: number,
    step: number,
    word: number,
  ): void => {
    for (let pixel = start; pixel < end; pixel++, horizontal += step) {
      const i = pixel - top
      const above = i >= width ? distances[i - width]! + 1 : far
      if (above <= horizontal) {
        distances[i] = above
        words[pixel] = words[pixel - width]!
      } else {
        distances[i] = horizontal
        words[pixel] = word
      }
    }
  }

  for (let row = top; row < bottom; row += width) {
    const end = row + width
    let left = row - 1
    let leftWord = 0
    for (let pixel = row; pixel < end; pixel++) {
      if (white[pixel * 4 + 3]! < 128) continue
      const word = words[pixel]!
      if (pixel > left + 1) {
        const middle = left < row ? left : left + Math.floor((pixel - left) / 2)
        fillSpan(left + 1, middle + 1, 1, 1, leftWord)
        fillSpan(middle + 1, pixel, pixel - middle - 1, -1, word)
      }
      distances[pixel - top] = 0
      left = pixel
      leftWord = word
    }
    if (left < row) {
      words.copyWithin(row, row - width, row)
      for (let i = row - top; i < end - top; i++) distances[i] = distances[i - width]! + 1
    } else {
      fillSpan(left + 1, end, 1, 1, leftWord)
    }
  }

  for (let pixel = bottom - width - 1; pixel >= top; pixel--) {
    const i = pixel - top
    const below = distances[i + width]! + 1
    if (below < distances[i]!) {
      distances[i] = below
      words[pixel] = words[pixel + width]!
    }
  }
  // Beyond the outermost ink rows, every seed is equally many extra rows away.
  for (let row = 0; row < top; row += width) words.copyWithin(row, top, top + width)
  for (let row = bottom; row < words.length; row += width)
    words.copyWithin(row, bottom - width, bottom)
}

/** @internal Classify fill-invariant ink and extend its colour (or foreground transparency). */
export function encodeColorBand(
  white: Uint8ClampedArray,
  black: Uint8ClampedArray,
  width: number,
  height: number,
  pxRange: number,
  slots: readonly ColorSlot[],
): { data: Uint8Array; colored: boolean[] } {
  const count = width * height
  const data = new Uint8Array(count * 4)
  const words = new Uint32Array(data.buffer)
  const light = new DataView(white.buffer, white.byteOffset, white.byteLength)
  const dark = new DataView(black.buffer, black.byteOffset, black.byteLength)
  const result = new DataView(data.buffer)
  let first = 0
  let last = count - 1
  while (first <= last && white[first * 4 + 3]! < 128) first++
  while (last >= first && white[last * 4 + 3]! < 128) last--

  let inkCount = 0
  let hasColor = false
  for (let index = first; index <= last; index++) {
    const at = index * 4
    const w = light.getInt32(at, true)
    if (w >= 0) continue // Little-endian RGBA has its alpha high bit in the sign bit.
    inkCount++
    const b = dark.getInt32(at, true)
    // Each light channel must be >= 128 and its dark channel < 128 for their
    // difference to reach 128. The subtraction then cannot borrow across channels.
    const highBits = 0x808080
    if ((w & ~b & highBits) === highBits && ((w - b) & highBits) === highBits) continue
    result.setInt32(at, b | 0xff000000, true)
    hasColor = true
  }
  const colored = slots.map((slot) => {
    if (!hasColor) return false
    const xEnd = slot.x + slot.width
    const yEnd = slot.y + slot.height
    for (let y = slot.y; y < yEnd; y++) {
      const row = y * width
      for (let x = slot.x; x < xEnd; x++) {
        if (words[row + x]) return true
      }
    }
    return false
  })
  if (pxRange <= 0 || !hasColor || inkCount === count) return { data, colored }
  spreadColors(words, white, width, first, last)
  return { data, colored }
}
