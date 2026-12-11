interface ColorSlot {
  readonly x: number
  readonly y: number
  readonly width: number
  readonly height: number
}

const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1
const confirmedColorKeysByAtlas = new WeakMap<object, Set<string>>()

/** @internal Remember confirmed colour glyph keys on an atlas about to undergo a full rebuild. */
export function rememberConfirmedColorKeys(atlas: object, keys: readonly string[]): void {
  if (!keys.length) return
  let set = confirmedColorKeysByAtlas.get(atlas)
  if (!set) {
    set = new Set<string>()
    confirmedColorKeysByAtlas.set(atlas, set)
  }
  for (const key of keys) set.add(key)
}

/** @internal Consume confirmed colour glyph keys remembered on `atlas` before rebuild. */
export function takeConfirmedColorKeys(atlas: object | undefined): Set<string> | undefined {
  if (!atlas) return undefined
  const set = confirmedColorKeysByAtlas.get(atlas)
  if (set) confirmedColorKeysByAtlas.delete(atlas)
  return set
}

function rowHasColor32(light: Int32Array, dark: Int32Array, start: number, count: number): boolean {
  const highBits = 0x808080
  for (let at = start, end = start + count; at < end; at++) {
    const w = light[at]!
    if (w >= 0) continue
    const b = dark[at]!
    if ((w & ~b & highBits) === highBits && ((w - b) & highBits) === highBits) continue
    return true
  }
  return false
}

function rowHasColorBytes(
  white: Uint8ClampedArray,
  black: Uint8ClampedArray,
  start: number,
  byteCount: number,
): boolean {
  for (let at = start, end = start + byteCount; at < end; at += 4) {
    if (white[at + 3]! < 128) continue
    if (
      white[at]! - black[at]! < 128 ||
      white[at + 1]! - black[at + 1]! < 128 ||
      white[at + 2]! - black[at + 2]! < 128
    ) {
      return true
    }
  }
  return false
}

function slotHasColor32(
  light: Int32Array,
  dark: Int32Array,
  width: number,
  slot: ColorSlot,
): boolean {
  const { x, y, width: slotW, height } = slot
  if (slotW <= 0 || height <= 0) return false
  const cy = y + (height >> 1)
  let rowDown = cy * width + x
  if (rowHasColor32(light, dark, rowDown, slotW)) return true
  let rowUp = rowDown
  let remDown = y + height - 1 - cy
  let remUp = cy - y
  while (remDown > 0 || remUp > 0) {
    if (remDown > 0) {
      remDown--
      rowDown += width
      if (rowHasColor32(light, dark, rowDown, slotW)) return true
    }
    if (remUp > 0) {
      remUp--
      rowUp -= width
      if (rowHasColor32(light, dark, rowUp, slotW)) return true
    }
  }
  return false
}

function slotHasColorBytes(
  white: Uint8ClampedArray,
  black: Uint8ClampedArray,
  width: number,
  slot: ColorSlot,
): boolean {
  const { x, y, width: slotW, height } = slot
  if (slotW <= 0 || height <= 0) return false
  const rowBytes = width * 4
  const slotBytes = slotW * 4
  const cy = y + (height >> 1)
  let rowDown = cy * rowBytes + x * 4
  if (rowHasColorBytes(white, black, rowDown, slotBytes)) return true
  let rowUp = rowDown
  let remDown = y + height - 1 - cy
  let remUp = cy - y
  while (remDown > 0 || remUp > 0) {
    if (remDown > 0) {
      remDown--
      rowDown += rowBytes
      if (rowHasColorBytes(white, black, rowDown, slotBytes)) return true
    }
    if (remUp > 0) {
      remUp--
      rowUp -= rowBytes
      if (rowHasColorBytes(white, black, rowUp, slotBytes)) return true
    }
  }
  return false
}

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
    return slotHasColor32(light, dark, width, slot)
  }
  return slotHasColorBytes(white, black, width, slot)
}

/** @internal Classify band slots without WASM copies or allocating a dilated output buffer. */
export function classifyColorBandSlots(
  white: Uint8ClampedArray,
  black: Uint8ClampedArray,
  width: number,
  slots: readonly ColorSlot[],
): boolean[] {
  const colored = new Array<boolean>(slots.length)
  if (slots.length === 0) return colored
  if (width <= 0 || white.byteLength === 0 || black.byteLength === 0) {
    return colored.fill(false)
  }
  if (LITTLE_ENDIAN && (white.byteOffset & 3) === 0 && (black.byteOffset & 3) === 0) {
    const light = new Int32Array(white.buffer, white.byteOffset, white.byteLength >>> 2)
    const dark = new Int32Array(black.buffer, black.byteOffset, black.byteLength >>> 2)
    for (let i = 0; i < slots.length; i++) {
      colored[i] = slotHasColor32(light, dark, width, slots[i]!)
    }
    return colored
  }
  for (let i = 0; i < slots.length; i++) {
    colored[i] = slotHasColorBytes(white, black, width, slots[i]!)
  }
  return colored
}

let scratchDistances = new Uint16Array(0)

function spreadColorRow32(
  words: Uint32Array,
  light32: Int32Array,
  distances: Uint16Array | Float64Array,
  width: number,
  row: number,
  top: number,
  isFirstRow: boolean,
): void {
  const end = row + width
  let left = row - 1
  let leftWord = 0
  if (isFirstRow) {
    for (let pixel = row; pixel < end; pixel++) {
      if (light32[pixel]! >= 0) continue
      const word = words[pixel]!
      if (pixel > left + 1) {
        if (left < row) {
          for (let p = row, h = pixel - row; p < pixel; p++, h--) {
            distances[p - top] = h
            words[p] = word
          }
        } else {
          const middle = left + ((pixel - left) >> 1)
          for (let p = left + 1, h = 1; p <= middle; p++, h++) {
            distances[p - top] = h
            words[p] = leftWord
          }
          for (let p = middle + 1, h = pixel - middle - 1; p < pixel; p++, h--) {
            distances[p - top] = h
            words[p] = word
          }
        }
      }
      distances[pixel - top] = 0
      left = pixel
      leftWord = word
    }
    for (let p = left + 1, h = 1; p < end; p++, h++) {
      distances[p - top] = h
      words[p] = leftWord
    }
    return
  }

  for (let pixel = row; pixel < end; pixel++) {
    if (light32[pixel]! >= 0) continue
    const word = words[pixel]!
    if (pixel > left + 1) {
      const middle = left < row ? left : left + ((pixel - left) >> 1)
      for (let p = left + 1, h = 1; p <= middle; p++, h++) {
        const i = p - top
        const above = distances[i - width]! + 1
        if (above <= h) {
          distances[i] = above
          words[p] = words[p - width]!
        } else {
          distances[i] = h
          words[p] = leftWord
        }
      }
      for (let p = middle + 1, h = pixel - middle - 1; p < pixel; p++, h--) {
        const i = p - top
        const above = distances[i - width]! + 1
        if (above <= h) {
          distances[i] = above
          words[p] = words[p - width]!
        } else {
          distances[i] = h
          words[p] = word
        }
      }
    }
    distances[pixel - top] = 0
    left = pixel
    leftWord = word
  }
  if (left < row) {
    words.copyWithin(row, row - width, row)
    for (let i = row - top, lim = end - top; i < lim; i++) distances[i] = distances[i - width]! + 1
  } else {
    for (let p = left + 1, h = 1; p < end; p++, h++) {
      const i = p - top
      const above = distances[i - width]! + 1
      if (above <= h) {
        distances[i] = above
        words[p] = words[p - width]!
      } else {
        distances[i] = h
        words[p] = leftWord
      }
    }
  }
}

function spreadColorRowByte(
  words: Uint32Array,
  white: Uint8ClampedArray,
  distances: Uint16Array | Float64Array,
  width: number,
  row: number,
  top: number,
  isFirstRow: boolean,
): void {
  const end = row + width
  let left = row - 1
  let leftWord = 0
  if (isFirstRow) {
    for (let pixel = row; pixel < end; pixel++) {
      if (white[pixel * 4 + 3]! < 128) continue
      const word = words[pixel]!
      if (pixel > left + 1) {
        if (left < row) {
          for (let p = row, h = pixel - row; p < pixel; p++, h--) {
            distances[p - top] = h
            words[p] = word
          }
        } else {
          const middle = left + ((pixel - left) >> 1)
          for (let p = left + 1, h = 1; p <= middle; p++, h++) {
            distances[p - top] = h
            words[p] = leftWord
          }
          for (let p = middle + 1, h = pixel - middle - 1; p < pixel; p++, h--) {
            distances[p - top] = h
            words[p] = word
          }
        }
      }
      distances[pixel - top] = 0
      left = pixel
      leftWord = word
    }
    for (let p = left + 1, h = 1; p < end; p++, h++) {
      distances[p - top] = h
      words[p] = leftWord
    }
    return
  }

  for (let pixel = row; pixel < end; pixel++) {
    if (white[pixel * 4 + 3]! < 128) continue
    const word = words[pixel]!
    if (pixel > left + 1) {
      const middle = left < row ? left : left + ((pixel - left) >> 1)
      for (let p = left + 1, h = 1; p <= middle; p++, h++) {
        const i = p - top
        const above = distances[i - width]! + 1
        if (above <= h) {
          distances[i] = above
          words[p] = words[p - width]!
        } else {
          distances[i] = h
          words[p] = leftWord
        }
      }
      for (let p = middle + 1, h = pixel - middle - 1; p < pixel; p++, h--) {
        const i = p - top
        const above = distances[i - width]! + 1
        if (above <= h) {
          distances[i] = above
          words[p] = words[p - width]!
        } else {
          distances[i] = h
          words[p] = word
        }
      }
    }
    distances[pixel - top] = 0
    left = pixel
    leftWord = word
  }
  if (left < row) {
    words.copyWithin(row, row - width, row)
    for (let i = row - top, lim = end - top; i < lim; i++) distances[i] = distances[i - width]! + 1
  } else {
    for (let p = left + 1, h = 1; p < end; p++, h++) {
      const i = p - top
      const above = distances[i - width]! + 1
      if (above <= h) {
        distances[i] = above
        words[p] = words[p - width]!
      } else {
        distances[i] = h
        words[p] = leftWord
      }
    }
  }
}

/**
 * The nearest Manhattan-distance seed, with ties going to the first seed in raster order.
 * First find the nearest seed in each row (left wins ties), then compare rows (top wins ties).
 */
function spreadColors(
  words: Uint32Array,
  white: Uint8ClampedArray,
  light32: Int32Array | null,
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

  if (light32 !== null) {
    spreadColorRow32(words, light32, distances, width, top, top, true)
    for (let row = top + width; row < bottom; row += width) {
      spreadColorRow32(words, light32, distances, width, row, top, false)
    }
  } else {
    spreadColorRowByte(words, white, distances, width, top, top, true)
    for (let row = top + width; row < bottom; row += width) {
      spreadColorRowByte(words, white, distances, width, row, top, false)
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

const COLOR_WASM_PAGE = 65_536
const COLOR_MAX_PAGES = 1024
const COLOR_RETAIN_BYTES = 24 * 1024 * 1024
const COLOR_B64_ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
const COLOR_WASM_B64 =
  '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'

interface ColorWasmExports {
  c: (whitePtr: number, blackPtr: number, outPtr: number, count: number) => void
  s: (
    whitePtr: number,
    outPtr: number,
    distPtr: number,
    width: number,
    count: number,
    top: number,
    bottom: number,
  ) => void
}

let colorMod: WebAssembly.Module | null = null
let colorModFailed = false
let colorMem: WebAssembly.Memory | null = null
let colorExports: ColorWasmExports | null = null
let colorMemBuf: ArrayBuffer | null = null
let colorMemU8: Uint8Array | null = null
let colorMemI32: Int32Array | null = null
let colorMemU32: Uint32Array | null = null

function clearColorMem(): void {
  colorMem = null
  colorExports = null
  colorMemBuf = null
  colorMemU8 = null
  colorMemI32 = null
  colorMemU32 = null
}

function getColorMemViews(mem: WebAssembly.Memory): {
  u8: Uint8Array
  i32: Int32Array
  u32: Uint32Array
} {
  const buf = mem.buffer
  if (colorMemBuf !== buf) {
    colorMemBuf = buf
    colorMemU8 = new Uint8Array(buf)
    colorMemI32 = new Int32Array(buf)
    colorMemU32 = new Uint32Array(buf)
  }
  return { u8: colorMemU8!, i32: colorMemI32!, u32: colorMemU32! }
}

function rowHasWords(words: Uint32Array, start: number, count: number): boolean {
  for (let at = start, end = start + count; at < end; at++) {
    if (words[at]) return true
  }
  return false
}

function classifyColoredSlots(
  words: Uint32Array,
  wordOffset: number,
  width: number,
  slots: readonly ColorSlot[],
): boolean[] {
  const colored = new Array<boolean>(slots.length)
  for (let i = 0; i < slots.length; i++) {
    const { x, y, width: slotW, height } = slots[i]!
    if (slotW <= 0 || height <= 0) {
      colored[i] = false
      continue
    }
    const cy = y + (height >> 1)
    let rowDown = wordOffset + cy * width + x
    if (rowHasWords(words, rowDown, slotW)) {
      colored[i] = true
      continue
    }
    let rowUp = rowDown
    let remDown = y + height - 1 - cy
    let remUp = cy - y
    let found = false
    while (remDown > 0 || remUp > 0) {
      if (remDown > 0) {
        remDown--
        rowDown += width
        if (rowHasWords(words, rowDown, slotW)) {
          found = true
          break
        }
      }
      if (remUp > 0) {
        remUp--
        rowUp -= width
        if (rowHasWords(words, rowUp, slotW)) {
          found = true
          break
        }
      }
    }
    colored[i] = found
  }
  return colored
}

function decodeColorWasm(): Uint8Array<ArrayBuffer> {
  if (typeof atob === 'function') {
    const bin = atob(COLOR_WASM_B64)
    const out = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i)
    return out
  }
  const pad = COLOR_WASM_B64.endsWith('==') ? 2 : COLOR_WASM_B64.endsWith('=') ? 1 : 0
  const out = new Uint8Array((COLOR_WASM_B64.length * 3) / 4 - pad)
  for (let i = 0, j = 0; i < COLOR_WASM_B64.length; i += 4) {
    const a = COLOR_B64_ALPHA.indexOf(COLOR_WASM_B64[i]!)
    const b = COLOR_B64_ALPHA.indexOf(COLOR_WASM_B64[i + 1]!)
    const c = COLOR_B64_ALPHA.indexOf(COLOR_WASM_B64[i + 2]!)
    const d = COLOR_B64_ALPHA.indexOf(COLOR_WASM_B64[i + 3]!)
    out[j++] = (a << 2) | (b >> 4)
    if (j < out.length) out[j++] = ((b & 15) << 4) | (c >> 2)
    if (j < out.length) out[j++] = ((c & 3) << 6) | d
  }
  return out
}

function hasColorWasmSupport(): boolean {
  return (
    typeof WebAssembly !== 'undefined' &&
    typeof WebAssembly.Module === 'function' &&
    typeof WebAssembly.Memory === 'function' &&
    typeof WebAssembly.Instance === 'function'
  )
}

function ensureColorWasm(neededPages: number): ColorWasmExports | null {
  if (!colorMod) {
    if (colorModFailed) return null
    try {
      colorMod = new WebAssembly.Module(decodeColorWasm())
    } catch {
      colorModFailed = true
      return null
    }
  }
  try {
    if (!colorMem || !colorExports) {
      colorMem = new WebAssembly.Memory({ initial: neededPages, maximum: COLOR_MAX_PAGES })
      const inst = new WebAssembly.Instance(colorMod, { e: { m: colorMem } })
      colorExports = inst.exports as unknown as ColorWasmExports
    } else {
      const currentPages = colorMem.buffer.byteLength >>> 16
      if (neededPages > currentPages) colorMem.grow(neededPages - currentPages)
    }
    return colorExports
  } catch {
    clearColorMem()
    return null
  }
}

/** @internal Pre-compiles and initializes the colour-glyph WASM module before first bake. */
export function prewarmColorGlyphsWasm(): boolean {
  if (!hasColorWasmSupport()) return false
  if (colorExports) return true
  return ensureColorWasm(16) !== null
}

function tryColorWasm(
  white: Uint8ClampedArray,
  black: Uint8ClampedArray,
  width: number,
  height: number,
  pxRange: number,
  slots: readonly ColorSlot[],
): { data: Uint8Array; colored: boolean[] } | null {
  if (!hasColorWasmSupport()) {
    return null
  }
  const count = width * height
  if (white.byteLength !== count * 4 || black.byteLength !== count * 4 || width + height > 0xffff) {
    return null
  }
  const whitePtr = 64
  const blackPtr = (whitePtr + count * 4 + 15) & ~15
  const outPtr = (blackPtr + count * 4 + 15) & ~15
  const distPtr = (outPtr + count * 4 + 15) & ~15
  const totalBytes = distPtr + count * 2 + 16
  if (!Number.isSafeInteger(totalBytes) || totalBytes > COLOR_MAX_PAGES * COLOR_WASM_PAGE) {
    return null
  }
  const exports = ensureColorWasm(Math.ceil(totalBytes / COLOR_WASM_PAGE))
  if (!exports || !colorMem) return null
  const { u8, i32, u32 } = getColorMemViews(colorMem)
  u8.set(white, whitePtr)
  u8.set(black, blackPtr)
  exports.c(whitePtr, blackPtr, outPtr, count)
  const first = i32[0]!
  const last = i32[1]!
  const inkCount = i32[2]!
  const hasColor = i32[3] !== 0
  let colored: boolean[]
  if (!hasColor) {
    colored = slots.length > 0 ? new Array<boolean>(slots.length).fill(false) : []
  } else {
    colored = slots.length > 0 ? classifyColoredSlots(u32, outPtr >>> 2, width, slots) : []
    if (pxRange > 0 && inkCount < count) {
      const top = Math.floor(first / width) * width
      const bottom = (Math.floor(last / width) + 1) * width
      exports.s(whitePtr, outPtr, distPtr, width, count, top, bottom)
    }
  }
  const data = u8.slice(outPtr, outPtr + count * 4)
  if (colorMem.buffer.byteLength > COLOR_RETAIN_BYTES) {
    clearColorMem()
  }
  return { data, colored }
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
  if (count === 0) {
    return {
      data: new Uint8Array(0),
      colored: slots.length > 0 ? new Array<boolean>(slots.length).fill(false) : [],
    }
  }
  if (LITTLE_ENDIAN && (white.byteOffset & 3) === 0 && (black.byteOffset & 3) === 0) {
    const wasmResult = tryColorWasm(white, black, width, height, pxRange, slots)
    if (wasmResult) return wasmResult
  }
  const data = new Uint8Array(count * 4)
  const words = new Uint32Array(data.buffer)
  const light32 =
    LITTLE_ENDIAN && (white.byteOffset & 3) === 0
      ? new Int32Array(white.buffer, white.byteOffset, white.byteLength >>> 2)
      : null
  const dark32 =
    light32 && (black.byteOffset & 3) === 0
      ? new Int32Array(black.buffer, black.byteOffset, black.byteLength >>> 2)
      : null
  let first = 0
  let last = count - 1
  if (light32) {
    while (first <= last && light32[first]! >= 0) first++
    while (last >= first && light32[last]! >= 0) last--
  } else {
    while (first <= last && white[first * 4 + 3]! < 128) first++
    while (last >= first && white[last * 4 + 3]! < 128) last--
  }

  let inkCount = 0
  let hasColor = false
  const highBits = 0x808080
  if (light32 && dark32) {
    for (let index = first; index <= last; index++) {
      const w = light32[index]!
      if (w >= 0) continue // Little-endian RGBA has its alpha high bit in the sign bit.
      inkCount++
      const b = dark32[index]!
      // Each light channel must be >= 128 and its dark channel < 128 for their
      // difference to reach 128. The subtraction then cannot borrow across channels.
      if ((w & ~b & highBits) === highBits && ((w - b) & highBits) === highBits) continue
      words[index] = b | 0xff000000
      hasColor = true
    }
  } else {
    const light = new DataView(white.buffer, white.byteOffset, white.byteLength)
    const dark = new DataView(black.buffer, black.byteOffset, black.byteLength)
    const result = new DataView(data.buffer)
    for (let index = first; index <= last; index++) {
      const at = index * 4
      const w = light.getInt32(at, true)
      if (w >= 0) continue
      inkCount++
      const b = dark.getInt32(at, true)
      if ((w & ~b & highBits) === highBits && ((w - b) & highBits) === highBits) continue
      result.setInt32(at, b | 0xff000000, true)
      hasColor = true
    }
  }
  if (!hasColor) {
    return {
      data,
      colored: slots.length > 0 ? new Array<boolean>(slots.length).fill(false) : [],
    }
  }
  const colored = slots.length > 0 ? classifyColoredSlots(words, 0, width, slots) : []
  if (pxRange <= 0 || inkCount === count) return { data, colored }
  spreadColors(words, white, light32, width, first, last)
  return { data, colored }
}
