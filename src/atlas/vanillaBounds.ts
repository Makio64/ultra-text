/** Engine-agnostic 3D axis-aligned bounding box and bounding sphere. */
export interface VanillaBounds {
  readonly min: readonly [x: number, y: number, z: number]
  readonly max: readonly [x: number, y: number, z: number]
  readonly center: readonly [x: number, y: number, z: number]
  readonly radius: number
}

/** Packed typed-array instance attributes for SDF glyphs. */
export interface VanillaGlyphInstances {
  count: number
  maxSequence: number
  /** `[x0, y0, x1, y1]` per glyph in local capture units (`count * 4`). */
  rects: Float32Array
  /** Normalized `unorm16` `[u0, v1, u1, v0]` per glyph (`count * 4`). */
  uvRects: Uint16Array
  /** Normalized `unorm16` support trim `[u0, v1, u1, v0]` per glyph (`count * 4`), or `null` with `runMotion`. */
  trims: Uint16Array | null
  /** `[x0, y0, x1, y1]` clip box per glyph (`count * 4`), or `null` when omitted as unclipped. */
  clips: Float32Array | null
  /** Normalized `unorm8` `[r, g, b, a]` per glyph (`count * 4`). */
  colors: Uint8Array
  /** `[sequence, z]` or `[sequence, z, switchEm]` per glyph (`count * metaItemSize`), or `null` when omitted at uniform depth. */
  metadata: Float32Array | null
  metaItemSize: 2 | 3
  /** Constant Z depth when `metadata` is `null`. */
  uniformZ?: number
  /** `[centerX, centerY, ordinal]` per glyph (`count * 3`) when shaped runs or SVG groups are present. */
  runMotion: Float32Array | null
  bounds: VanillaBounds
}

/** Packed typed-array instance attributes for DOM background rectangles. */
export interface VanillaRectInstances {
  count: number
  readonly receiveShadow: boolean
  /** `[x0, y0, x1, y1]` per rectangle (`count * 4`). */
  rects: Float32Array
  /** Normalized `unorm8` `[r, g, b, a]` per rectangle (`count * 4`). */
  colors: Uint8Array
  /** Corner radius per rectangle (`count`). */
  radii: Float32Array
  /** Z depth per rectangle (`count`). */
  depths: Float32Array
  bounds: VanillaBounds
}

/** Packed typed-array instance attributes for CSS text decorations. */
export interface VanillaDecorationInstances {
  count: number
  /** Source glyph `[x0, y0, x1, y1]` per decoration (`count * 4`). */
  rects: Float32Array
  /** Decoration stroke `[x0, y0, x1, y1]` per decoration (`count * 4`). */
  decorationRects: Float32Array
  /** Motion index per decoration (`count`). */
  decorationIndices: Float32Array
  /** Normalized `unorm8` `[r, g, b, a]` per decoration (`count * 4`). */
  colors: Uint8Array
  /** `[x0, y0, x1, y1]` clip box per decoration (`count * 4`). */
  clips: Float32Array
  /** `[sequence, z]` per decoration (`count * 2`). */
  metadata: Float32Array
  /** `[centerX, centerY, ordinal]` per decoration (`count * 3`) when shaped runs are present. */
  runMotion: Float32Array | null
  bounds: VanillaBounds
}

export function byte(value: number): number {
  if (value <= 0) return 0
  if (value >= 1) return 255
  return (value * 255 + 0.5) | 0
}

/** Computes a bounding box and sphere in local capture coordinates. */
export function computeInstanceBounds(
  width: number,
  height: number,
  padding = 0,
  minZ = 0,
  maxZ = 0,
): VanillaBounds {
  const minX = -padding
  const minY = -padding
  const minBoundZ = minZ - padding
  const maxX = width + padding
  const maxY = height + padding
  const maxBoundZ = maxZ + padding
  const cx = (minX + maxX) * 0.5
  const cy = (minY + maxY) * 0.5
  const cz = (minBoundZ + maxBoundZ) * 0.5
  const dx = maxX - cx
  const dy = maxY - cy
  const dz = maxBoundZ - cz
  return {
    min: [minX, minY, minBoundZ],
    max: [maxX, maxY, maxBoundZ],
    center: [cx, cy, cz],
    radius: Math.sqrt(dx * dx + dy * dy + dz * dz),
  }
}
