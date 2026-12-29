import type { VanillaGlyphInstances } from './vanillaBounds.js'
import type { VanillaSdfAtlas } from './vanillaGpuHelpers.js'

/** One fixed layout in capture units. The reveal map counts source code points. */
export interface BakedSdfLayout {
  readonly width: number
  readonly height: number
  readonly glyphs: VanillaGlyphInstances
  readonly reveal?: Uint32Array | undefined
}

/** Draw-ready data. The atlas contains pixels only, without a font or a glyph lookup table. */
export interface BakedSdf {
  readonly atlas: Pick<VanillaSdfAtlas, 'width' | 'height' | 'pxRange' | 'bakeSize'> & {
    readonly data: Uint8Array
  }
  readonly layouts: readonly BakedSdfLayout[]
}

// UTS1. Little-endian, one R8 plane then 4-byte-aligned layouts. Metadata
// uses doubles so that fractional CSS dimensions survive a round trip.
const MAGIC = 0x31535455
const HEADER = 32
const LAYOUT = 120
const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1

function check(ok: unknown): asserts ok {
  if (!ok) throw new RangeError('Invalid or unsupported baked SDF data')
}
function uint(n: number): boolean {
  return Number.isInteger(n) && n >= 0 && n <= 0xffffffff
}
function plane(width: number, height: number, pxRange: number, bakeSize: number): number {
  check(
    littleEndian && uint(width) && width > 0 && uint(height) && height > 0 && uint(width * height),
  )
  check(Number.isFinite(pxRange) && pxRange > 0 && Number.isFinite(bakeSize) && bakeSize > 0)
  return Math.ceil((width * height) / 4) * 4
}

function validStride(size: number): size is 2 | 3 {
  return size === 2 || size === 3
}

function fields(g: VanillaGlyphInstances, reveal?: Uint32Array) {
  const { count, metaItemSize } = g
  check(uint(count) && uint(g.maxSequence) && validStride(metaItemSize))
  check(
    g.rects instanceof Float32Array &&
      g.uvRects instanceof Uint16Array &&
      g.colors instanceof Uint8Array,
  )
  const arrays = [g.rects, g.uvRects, g.colors, g.trims, g.clips, g.metadata, g.runMotion, reveal]
  const sizes = [4, 4, 4, 4, 4, metaItemSize, 3, 1]
  for (const [i, a] of arrays.entries()) {
    if (!a) continue
    check(a.length === count * sizes[i]!)
    if (a instanceof Float32Array) check(a.every(Number.isFinite))
  }
  check(!g.trims || g.trims instanceof Uint16Array)
  check(!g.clips || g.clips instanceof Float32Array)
  check(!g.metadata || g.metadata instanceof Float32Array)
  check(!g.runMotion || g.runMotion instanceof Float32Array)
  if (reveal) {
    check(reveal instanceof Uint32Array)
    for (let i = 1; i < count; i++) check(reveal[i]! >= reveal[i - 1]!)
  }
  return arrays
}

/** Bake a CPU R8 atlas and fixed layouts once. Use atlasMode 'cpu' and colorGlyphs 'none'. */
export function encodeBakedSdf(
  atlas: Pick<VanillaSdfAtlas, 'data' | 'width' | 'height' | 'pxRange' | 'bakeSize' | 'colorLayer'>,
  layouts: readonly BakedSdfLayout[],
): Uint8Array<ArrayBuffer> {
  const { width, height, pxRange, bakeSize, data } = atlas
  if (!data || atlas.colorLayer)
    throw new RangeError(
      "encodeBakedSdf: needs a CPU atlas without colour glyphs (atlasMode: 'cpu', colorGlyphs: 'none')",
    )
  const start = HEADER + plane(width, height, pxRange, bakeSize)
  check(data instanceof Uint8Array && data.length === width * height && uint(layouts.length))
  let bytes = start
  const packed = layouts.map(({ glyphs: g, reveal }) => {
    const arrays = fields(g, reveal)
    bytes += LAYOUT
    for (const a of arrays) bytes += a?.byteLength ?? 0
    return arrays
  })
  check(uint(bytes))
  const result = new Uint8Array(bytes)
  const view = new DataView(result.buffer)
  view.setUint32(0, MAGIC, true)
  view.setUint32(4, width, true)
  view.setUint32(8, height, true)
  view.setUint32(12, layouts.length, true)
  view.setFloat64(16, pxRange, true)
  view.setFloat64(24, bakeSize, true)
  result.set(data, HEADER)
  let at = start
  for (const [i, l] of layouts.entries()) {
    const g = l.glyphs
    const b = g.bounds
    const flags =
      (g.trims ? 1 : 0) |
      (g.clips ? 2 : 0) |
      (g.metadata ? 4 : 0) |
      (g.runMotion ? 8 : 0) |
      (l.reveal ? 16 : 0) |
      (g.uniformZ !== undefined ? 32 : 0)
    view.setUint32(at, g.count, true)
    view.setUint32(at + 4, g.maxSequence, true)
    view.setUint32(at + 8, g.metaItemSize, true)
    view.setUint32(at + 12, flags, true)
    const vals = [l.width, l.height, g.uniformZ ?? 0, ...b.min, ...b.max, ...b.center, b.radius]
    check(
      vals.length === 13 &&
        vals.every(Number.isFinite) &&
        l.width >= 0 &&
        l.height >= 0 &&
        b.radius >= 0,
    )
    for (const [k, v] of vals.entries()) view.setFloat64(at + 16 + k * 8, v, true)
    at += LAYOUT
    for (const a of packed[i]!)
      if (a) {
        result.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), at)
        at += a.byteLength
      }
  }
  return result
}

/**
 * Decode without the DOM. Aligned inputs are borrowed, so keep their bytes
 * immutable while using the returned atlas and layouts.
 */
export function decodeBakedSdf(input: ArrayBuffer | Uint8Array): BakedSdf {
  const raw = input instanceof Uint8Array ? input : new Uint8Array(input)
  const bytes = raw.byteOffset % 4 ? new Uint8Array(raw) : raw
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const u = (at: number) => view.getUint32(at, true)
  const f = (at: number) => view.getFloat64(at, true)
  check(bytes.length >= HEADER && u(0) === MAGIC)
  const width = u(4),
    height = u(8),
    n = u(12),
    pxRange = f(16),
    bakeSize = f(24)
  let at = HEADER + plane(width, height, pxRange, bakeSize)
  check(at + n * LAYOUT <= bytes.length)
  const data = bytes.subarray(HEADER, HEADER + width * height)
  const layouts: BakedSdfLayout[] = []
  for (let i = 0; i < n; i++) {
    check(at + LAYOUT <= bytes.length)
    const count = u(at),
      maxSequence = u(at + 4),
      metaItemSize = u(at + 8),
      flags = u(at + 12)
    check(flags < 64 && validStride(metaItemSize))
    const d = (k: number) => f(at + 16 + k * 8)
    const xyz = (k: number): [number, number, number] => [d(k), d(k + 1), d(k + 2)]
    for (let j = 0; j < 13; j++) check(Number.isFinite(d(j)))
    const w = d(0),
      h = d(1),
      z = d(2)
    check(w >= 0 && h >= 0 && d(12) >= 0)
    const bounds = { min: xyz(3), max: xyz(6), center: xyz(9), radius: d(12) }
    at += LAYOUT
    function take(size: number) {
      const offset = at
      at += size * count
      check(at <= bytes.length)
      return bytes.byteOffset + offset
    }
    const floats = (k: number) => new Float32Array(bytes.buffer, take(4 * k), count * k)
    const uv = () => new Uint16Array(bytes.buffer, take(8), count * 4)
    const glyphs: VanillaGlyphInstances = {
      count,
      maxSequence,
      metaItemSize,
      bounds,
      rects: floats(4),
      uvRects: uv(),
      colors: new Uint8Array(bytes.buffer, take(4), count * 4),
      trims: flags & 1 ? uv() : null,
      clips: flags & 2 ? floats(4) : null,
      metadata: flags & 4 ? floats(metaItemSize) : null,
      runMotion: flags & 8 ? floats(3) : null,
      ...(flags & 32 ? { uniformZ: z } : {}),
    }
    const reveal = flags & 16 ? new Uint32Array(bytes.buffer, take(4), count) : undefined
    fields(glyphs, reveal)
    layouts.push({ width: w, height: h, glyphs, ...(reveal ? { reveal } : {}) })
  }
  check(at === bytes.length)
  return { atlas: { width, height, pxRange, bakeSize, data }, layouts }
}
