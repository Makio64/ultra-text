/**
 * Compact inline WebAssembly SIMD (`v128`) 2D Euclidean distance transform (EDT) kernel for CPU
 * SDF encoding.
 *
 * Uses 4-wide `f32x4` SIMD for horizontal distance ramps, symmetric vertical window with
 * contiguous 4-byte output stores, and `f32x4` quantization with exact `f64` boundary guards
 * to stay 0-diff against the JS encoder in `cpuSdf.ts`. Compiles lazily (or via
 * `prewarmCpuSdfWasm()`) and falls back cleanly to JS if WebAssembly or WASM SIMD is
 * unavailable, blocked by CSP, `maxRadius > 64`, or one strip exceeds 64 MiB.
 */

type AlphaPixels = Uint8Array | Uint8ClampedArray

type WasmEncodeFn = (
  pixelsPtr: number,
  outPtr: number,
  distPtr: number,
  rowPtr: number,
  rowCap: number,
  tilePtr: number,
  width: number,
  height: number,
  stride: number,
  outYStart: number,
  outYEnd: number,
  maxRadius: number,
  effStartY: number,
  effEndY: number,
  distStride: number,
  clampSqDist: number,
  scale255: number,
) => void

const PAGE_BYTES = 65_536
const MAX_WASM_PAGES = 1024 // 64 MiB
const MAX_WASM_BYTES = MAX_WASM_PAGES * PAGE_BYTES
const RETAIN_WASM_BYTES = 24 * 1024 * 1024
const RELEASE_MS = 10_000 // like the idle workers
const PREWARM_PAGES = 96 // 6 MiB: covers 404x1596 atlases without memory.grow

/** Sub-pixel seed cost lookup shared by JS and WASM encoders. */
export const SEED_COST = Float32Array.from({ length: 256 }, (_, coverage) => {
  const edgeOffset = 0.5 - coverage / 255
  const sq = Math.fround(edgeOffset * edgeOffset)
  return coverage < 128 ? sq : -sq
})

// Compiled from `win6.wat` via `wasm-as --enable-simd --enable-bulk-memory` + `wasm-opt -O3`.
// Imports `e.m` (WebAssembly.Memory), exports `e`.
const WASM_B64 =
  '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'

function decodeBase64(b64: string): Uint8Array<ArrayBuffer> {
  const bin = atob(b64)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return bytes
}

let cachedModule: WebAssembly.Module | null = null
let compileFailed = false
let wasmMemory: WebAssembly.Memory | null = null
let wasmEncodeFn: WasmEncodeFn | null = null
let releaseTimer: ReturnType<typeof setTimeout> | undefined

/** Memory cannot shrink. Only the compiled module, which takes the time, outlives an idle spell. */
function releaseLater(): void {
  clearTimeout(releaseTimer)
  releaseTimer = setTimeout(() => {
    wasmMemory = wasmEncodeFn = null
  }, RELEASE_MS)
  // Node would otherwise wait for the timer before it exits.
  ;(releaseTimer as { unref?: () => void }).unref?.()
}

function hasWebAssemblySupport(): boolean {
  return (
    typeof atob === 'function' &&
    typeof WebAssembly !== 'undefined' &&
    typeof WebAssembly.Module === 'function' &&
    typeof WebAssembly.Memory === 'function' &&
    typeof WebAssembly.Instance === 'function'
  )
}

function getModule(): WebAssembly.Module | null {
  if (cachedModule) return cachedModule
  if (compileFailed) return null
  try {
    cachedModule = new WebAssembly.Module(decodeBase64(WASM_B64))
    return cachedModule
  } catch {
    compileFailed = true
    return null
  }
}

function ensureInstance(mod: WebAssembly.Module, initialPages: number): WasmEncodeFn | null {
  try {
    if (!wasmMemory || !wasmEncodeFn) {
      wasmMemory = new WebAssembly.Memory({ initial: initialPages, maximum: MAX_WASM_PAGES })
      new Float32Array(wasmMemory.buffer, 0, 256).set(SEED_COST)
      const instance = new WebAssembly.Instance(mod, { e: { m: wasmMemory } })
      wasmEncodeFn = instance.exports['e'] as WasmEncodeFn
    } else {
      const currentPages = wasmMemory.buffer.byteLength >>> 16
      if (initialPages > currentPages) {
        wasmMemory.grow(initialPages - currentPages)
      }
    }
    releaseLater()
    return wasmEncodeFn
  } catch {
    wasmMemory = null
    wasmEncodeFn = null
    return null
  }
}

/**
 * Pre-compiles the WASM SIMD module, allocates initial linear memory, populates `SEED_COST`,
 * and instantiates the kernel before the first bake. Returns `false` if unsupported or blocked.
 */
export function prewarmCpuSdfWasm(): boolean {
  if (!hasWebAssemblySupport()) return false
  const mod = getModule()
  if (!mod) return false
  return ensureInstance(mod, PREWARM_PAGES) !== null
}

function runEncodeSdfWasm(
  first: AlphaPixels,
  second: AlphaPixels | undefined,
  width: number,
  height: number,
  pxRange: number,
  stride: 1 | 4,
  outYStart: number,
  outYEnd: number,
  target?: Uint8Array,
): Uint8Array | null {
  if (!hasWebAssemblySupport()) return null
  const mod = getModule()
  if (!mod) return null

  const scale255 = 255 / pxRange
  const clampSqDist = 0.25 * pxRange * pxRange * (1 + 1e-6)
  const maxRadius = Math.max(1, Math.ceil(0.5 * pxRange) - 1)
  if (maxRadius > 64) return null
  const searchHalo = Math.ceil(0.5 * pxRange + 1)
  const distStride = (width & 63) === 0 ? width + 16 : width
  const effStartY = outYStart > searchHalo ? outYStart - searchHalo : 0
  const effEndY = outYEnd + searchHalo < height ? outYEnd + searchHalo : height
  const effH = effEndY - effStartY
  // Bound the SIMD workspace for large synchronous bakes. One page covers alignment,
  // seed costs and up to 2 * maxRadius extra scratch rows (80 bytes each).
  const rowBytes = width * stride
  const bytesPerRow = rowBytes + width + distStride * 4 + 80
  const maxRows = Math.floor((RETAIN_WASM_BYTES - PAGE_BYTES) / bytesPerRow)
  if (effH > maxRows && maxRows >= 4 * searchHalo) {
    // Target 6 MiB of output rows and leave at least half the budget for both
    // halos. Each recursive call then fits in a single pass.
    const rows = Math.max(2 * searchHalo, maxRows >> 2)
    const result = new Uint8Array(width * (outYEnd - outYStart))
    for (let y = outYStart; y < outYEnd; y += rows) {
      const end = Math.min(y + rows, outYEnd)
      const top = Math.max(y - searchHalo, 0)
      const bottom = Math.min(end + searchHalo, height)
      const from = top * rowBytes
      const to = bottom * rowBytes
      const encoded = runEncodeSdfWasm(
        first.subarray(from, to),
        second?.subarray(Math.max(0, from - first.byteLength), Math.max(0, to - first.byteLength)),
        width,
        bottom - top,
        pxRange,
        stride,
        y - top,
        end - top,
        result.subarray((y - outYStart) * width, (end - outYStart) * width),
      )
      if (!encoded) return null
    }
    return result
  }
  const rowCap = (Math.min(height, effH + 2 * maxRadius) + 3) & ~3
  const outLen = width * (outYEnd - outYStart)

  const srcFirst =
    !second && effStartY === 0 && effEndY < height
      ? first.subarray(0, effEndY * width * stride)
      : first
  const firstBytes = srcFirst.byteLength
  const secondBytes = second ? second.byteLength : 0
  // Reject oversized rows before the pointer alignment below narrows offsets to i32.
  if (firstBytes + secondBytes + outLen + distStride * effH * 4 > MAX_WASM_BYTES) return null
  const pixelsPtr = 1024
  const outPtr = (pixelsPtr + firstBytes + secondBytes + 15) & ~15
  const rowPtr = (outPtr + outLen + 15) & ~15
  const distPtr = (rowPtr + rowCap * 48 + 15) & ~15
  const tilePtr = (distPtr + distStride * effH * 4 + 15) & ~15
  const totalBytes = tilePtr + 8 * rowCap * 4
  if (!Number.isSafeInteger(totalBytes) || totalBytes > MAX_WASM_BYTES) return null

  const neededPages = Math.ceil(totalBytes / PAGE_BYTES)
  const encodeFn = ensureInstance(mod, neededPages)
  if (!encodeFn || !wasmMemory) return null

  const mem = new Uint8Array(wasmMemory.buffer)
  if (firstBytes > 0) mem.set(srcFirst, pixelsPtr)
  if (second && secondBytes > 0) mem.set(second, pixelsPtr + firstBytes)
  encodeFn(
    pixelsPtr,
    outPtr,
    distPtr,
    rowPtr,
    rowCap,
    tilePtr,
    width,
    height,
    stride,
    outYStart,
    outYEnd,
    maxRadius,
    effStartY,
    effEndY,
    distStride,
    clampSqDist,
    scale255,
  )
  const out = target ?? mem.slice(outPtr, outPtr + outLen)
  if (target) target.set(mem.subarray(outPtr, outPtr + outLen))
  if (wasmMemory.buffer.byteLength > RETAIN_WASM_BYTES) {
    wasmMemory = null
    wasmEncodeFn = null
  }
  return out
}

/**
 * Runs the 2D SDF encoder in WebAssembly SIMD for `skipEmptyRows` little-endian inputs.
 * Returns `null` when WebAssembly or WASM SIMD is unavailable, blocked by CSP, or one strip exceeds 64 MiB.
 */
export function encodeSdfWasm(
  pixels: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
  stride: 1 | 4,
  outYStart: number,
  outYEnd: number,
): Uint8Array | null {
  return runEncodeSdfWasm(pixels, undefined, width, height, pxRange, stride, outYStart, outYEnd)
}

/**
 * Runs the 2D SDF encoder in WebAssembly SIMD directly from contiguous top and bottom RGBA slices,
 * eliminating any intermediate JS concatenation allocation.
 */
export function encodeSdfWasmSlices(
  top: AlphaPixels,
  bottom: AlphaPixels,
  width: number,
  height: number,
  pxRange: number,
  outYStart: number,
  outYEnd: number,
): Uint8Array | null {
  return runEncodeSdfWasm(top, bottom, width, height, pxRange, 4, outYStart, outYEnd)
}
