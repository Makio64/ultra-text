import type { normalizeLayers } from './layerNormalization.js'
import type {
  GlyphRequest,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
  WindfoilPaint,
} from '../types.js'

export const WINDFOIL_MAX_LAYERS = 1024

export interface WindfoilGlyphSource {
  readonly request: GlyphRequest
  readonly outline: WindfoilGlyphOutline
}

export interface WindfoilLayerHeader {
  readonly rowBase: number
  readonly bandCount: number
  readonly bandH: number
  readonly invH: number
  readonly bbox: WindfoilBoundingBox
  readonly monotonePieceCount: number
  readonly paintKind: 0 | 1 | 2
  readonly rgba: readonly [number, number, number, number]
  readonly paint: WindfoilPaint
  readonly paintLabel: string
  /** Bands run along x: the stored pieces and band header have x and y swapped. */
  readonly transposed?: boolean
  paintIndex?: number
}

export interface WindfoilGlyphHeader {
  /** Index of the first row record, not the first u32. */
  readonly rowBase: number
  readonly bandCount: number
  readonly bandH: number
  readonly invH: number
  readonly unitsPerEm: number
  readonly ascent: number
  readonly descent: number
  readonly bbox: WindfoilBoundingBox
  readonly monotonePieceCount: number
  readonly layers?: readonly WindfoilLayerHeader[]
  readonly clipBox?: WindfoilBoundingBox
}

export interface WindfoilPreprocessStats {
  readonly paintLayers: number
  readonly uniqueGlyphs: number
  readonly monotonePieces: number
  readonly bandCount: number
  readonly bandedPieces: number
  readonly duplication: number
}

export interface WindfoilPreprocessResult {
  /**
   * Three vec2 values per band-duplicated monotone quadratic. From `curveStart`,
   * each band stores its `curveCount` pieces by descending x-maximum, then the
   * same pieces again by ascending x-minimum.
   */
  readonly layered: boolean
  readonly curves: Float32Array
  /** `[curveStart, curveCount, densityBits, xMinBits, xMaxBits, splitBits]` per band. */
  readonly rows: Uint32Array
  /** Glyph metadata keyed by `GlyphRequest.key`. */
  readonly glyphs: ReadonlyMap<string, WindfoilGlyphHeader>
  readonly stats: WindfoilPreprocessStats
}

export interface WindfoilPreprocessOptions {
  /** Target monotone-piece count before band overlap; defaults to `10`. */
  readonly targetPiecesPerBand?: number
  readonly signal?: AbortSignal
  readonly normalizeLayers?: typeof normalizeLayers
  /**
   * Layered outlines this returns true for are drawn only by the composite shader, which may
   * integrate a layer along x: such a layer is filed in vertical bands when that walks fewer
   * pieces (wide, short layers), and its header is marked `transposed`.
   */
  readonly orientLayers?: (outline: { readonly clipBox?: WindfoilBoundingBox }) => boolean
}

export interface NormalizedLayer {
  readonly bbox: WindfoilBoundingBox
  readonly quadratics: ArrayLike<number>
  readonly paint: WindfoilPaint
  readonly paintLabel: string
  readonly paintKind: 0 | 1 | 2
  readonly rgba: readonly [number, number, number, number]
}

const scratchF32 = new Float32Array(1)
const scratchU32 = new Uint32Array(scratchF32.buffer)

export function checkFloat32(value: number, label: string): number {
  scratchF32[0] = value
  const f = scratchF32[0]
  if (f - f !== 0) {
    throw new RangeError(`${label} must be representable as a finite float32`)
  }
  return f
}

export function float32Bits(value: number, label: string): number {
  checkFloat32(value, label)
  return scratchU32[0]!
}

export function readFiniteFloat32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new TypeError(`${label} must be a finite number`)
  }
  checkFloat32(value, label)
  return value
}

export function readFlatNumbers(
  value: unknown,
  label: string,
  expectedLength?: number,
): readonly number[] {
  if (typeof value !== 'object' || value === null || !('length' in value)) {
    throw new TypeError(`${label} must be an array-like list of numbers`)
  }

  const length = (value as { readonly length: unknown }).length
  if (!Number.isSafeInteger(length) || (length as number) < 0) {
    throw new RangeError(`${label}.length must be a non-negative safe integer`)
  }
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new RangeError(`${label} must contain exactly ${expectedLength} numbers`)
  }

  const source = value as Readonly<Record<number, unknown>>
  const result = new Array<number>(length as number)
  for (let index = 0; index < result.length; index++) {
    const item = source[index]
    result[index] =
      typeof item === 'number' && Number.isFinite(Math.fround(item))
        ? item
        : readFiniteFloat32(item, `${label}[${index}]`)
  }
  return result
}

export function readFlatCoordinates(value: unknown, label: string): ArrayLike<number> {
  if (value instanceof Float32Array) {
    for (let index = 0; index < value.length; index++) {
      const v = value[index]!
      if (v - v !== 0) readFiniteFloat32(v, `${label}[${index}]`)
    }
    return value
  }
  if (value instanceof Float64Array) {
    for (let index = 0; index < value.length; index++) {
      const f = Math.fround(value[index]!)
      if (f - f !== 0) readFiniteFloat32(value[index], `${label}[${index}]`)
    }
    return value
  }
  if (Array.isArray(value)) {
    for (let index = 0, len = value.length; index < len; index++) {
      const item: unknown = value[index]
      const f = typeof item === 'number' ? Math.fround(item) : NaN
      if (f - f !== 0) readFiniteFloat32(item, `${label}[${index}]`)
    }
    return value as readonly number[]
  }
  return readFlatNumbers(value, label)
}

export function readBox(value: unknown, label: string): WindfoilBoundingBox {
  const v = readFlatNumbers(value, label, 4)
  if (v[0]! > v[2]! || v[1]! > v[3]!)
    throw new RangeError(`${label} minima must not exceed its maxima`)
  return v as unknown as WindfoilBoundingBox
}
