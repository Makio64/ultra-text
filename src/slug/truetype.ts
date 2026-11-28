import type {
  GlyphRequest,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
  WindfoilOutlineProvider,
} from '../types.js'
import { createCffGlyphDecoder } from './cff.js'

export interface TrueTypeFont {
  readonly unitsPerEm: number
  readonly ascent: number
  readonly descent: number
  readonly glyphCount: number
  has(codePoint: number): boolean
  outline(character: string): WindfoilGlyphOutline | null
  outlineForCodePoint(codePoint: number): WindfoilGlyphOutline | null
}

export type ParsedFont = TrueTypeFont

export interface FontOutlineProviderOptions {
  /** Optional caller-supplied WOFF2 decompressor invoked when `'wOF2'` magic bytes are detected. */
  readonly decodeWoff2?: (bytes: Uint8Array) => Uint8Array | Promise<Uint8Array>
}

function isArrayBufferLike(value: unknown): value is ArrayBuffer {
  return (
    value instanceof ArrayBuffer || Object.prototype.toString.call(value) === '[object ArrayBuffer]'
  )
}

function toDataView(source: ArrayBuffer | ArrayBufferView): DataView {
  if (isArrayBufferLike(source)) return new DataView(source)
  if (ArrayBuffer.isView(source)) {
    return new DataView(source.buffer, source.byteOffset, source.byteLength)
  }
  throw new TypeError('parseTrueTypeFont: expected an ArrayBuffer or ArrayBufferView')
}

const EMPTY_BBOX: WindfoilBoundingBox = Object.freeze([0, 0, 0, 0])
const EMPTY_QUADRATICS = new Float32Array(0)

let ttEnds = new Uint16Array(32)
let ttFlags = new Uint8Array(256)
let ttXs = new Int32Array(256)
let ttYs = new Int32Array(256)
let ttExX = new Float64Array(512)
let ttExY = new Float64Array(512)
let ttExOn = new Uint8Array(512)
let ttQuads = new Float32Array(1024)
let compX = new Float64Array(256)
let compY = new Float64Array(256)
let compOn = new Uint8Array(256)
let compStarts = new Uint32Array(32)
let compLens = new Uint32Array(32)

function ensurePointScratch(count: number): void {
  if (count <= ttFlags.length) return
  let size = ttFlags.length
  while (size < count) size *= 2
  ttFlags = new Uint8Array(size)
  ttXs = new Int32Array(size)
  ttYs = new Int32Array(size)
}

function ensureCompositePoints(required: number, currentLen: number): void {
  if (required <= compX.length) return
  let size = compX.length
  while (size < required) size *= 2
  const nx = new Float64Array(size)
  const ny = new Float64Array(size)
  const no = new Uint8Array(size)
  if (currentLen > 0) {
    nx.set(compX.subarray(0, currentLen))
    ny.set(compY.subarray(0, currentLen))
    no.set(compOn.subarray(0, currentLen))
  }
  compX = nx
  compY = ny
  compOn = no
}

function ensureCompositeContours(required: number, currentLen: number): void {
  if (required <= compStarts.length) return
  let size = compStarts.length
  while (size < required) size *= 2
  const ns = new Uint32Array(size)
  const nl = new Uint32Array(size)
  if (currentLen > 0) {
    ns.set(compStarts.subarray(0, currentLen))
    nl.set(compLens.subarray(0, currentLen))
  }
  compStarts = ns
  compLens = nl
}

function ensureExpandedScratch(count: number): void {
  if (count <= ttExX.length) return
  let size = ttExX.length
  while (size < count) size *= 2
  ttExX = new Float64Array(size)
  ttExY = new Float64Array(size)
  ttExOn = new Uint8Array(size)
}

function ensureQuadScratch(required: number, currentLen: number): void {
  if (required <= ttQuads.length) return
  let size = ttQuads.length
  while (size < required) size *= 2
  const next = new Float32Array(size)
  if (currentLen > 0) next.set(ttQuads.subarray(0, currentLen))
  ttQuads = next
}

function emitContourRange(
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  onMask: ArrayLike<number>,
  first: number,
  len: number,
  quadLen: number,
): number {
  if (len < 2) return quadLen
  ensureExpandedScratch(len * 2)
  let exLen = 0
  let firstOn = -1
  for (let i = 0; i < len; i++) {
    const p0 = first + i
    const p1 = first + (i + 1 === len ? 0 : i + 1)
    const x0 = xs[p0]!
    const y0 = ys[p0]!
    const on0 = onMask[p0]! & 1
    if (on0 && firstOn < 0) firstOn = exLen
    ttExX[exLen] = x0
    ttExY[exLen] = y0
    ttExOn[exLen] = on0
    exLen++
    if (!on0 && !(onMask[p1]! & 1)) {
      if (firstOn < 0) firstOn = exLen
      ttExX[exLen] = (x0 + xs[p1]!) * 0.5
      ttExY[exLen] = (y0 + ys[p1]!) * 0.5
      ttExOn[exLen] = 1
      exLen++
    }
  }
  if (firstOn < 0) return quadLen
  ensureQuadScratch(quadLen + exLen * 6, quadLen)
  let curX = ttExX[firstOn]!
  let curY = ttExY[firstOn]!
  let step = 1
  while (step <= exLen) {
    const rawIdx = firstOn + step
    const idx = rawIdx >= exLen ? rawIdx - exLen : rawIdx
    if (ttExOn[idx]!) {
      const px = ttExX[idx]!
      const py = ttExY[idx]!
      ttQuads[quadLen++] = curX
      ttQuads[quadLen++] = curY
      ttQuads[quadLen++] = (curX + px) * 0.5
      ttQuads[quadLen++] = (curY + py) * 0.5
      ttQuads[quadLen++] = px
      ttQuads[quadLen++] = py
      curX = px
      curY = py
      step++
    } else {
      const rawEnd = firstOn + step + 1
      const endIdx = rawEnd >= exLen ? rawEnd - exLen : rawEnd
      const endX = ttExX[endIdx]!
      const endY = ttExY[endIdx]!
      ttQuads[quadLen++] = curX
      ttQuads[quadLen++] = curY
      ttQuads[quadLen++] = ttExX[idx]!
      ttQuads[quadLen++] = ttExY[idx]!
      ttQuads[quadLen++] = endX
      ttQuads[quadLen++] = endY
      curX = endX
      curY = endY
      step += 2
    }
  }
  return quadLen
}

/**
 * Lightweight runtime TrueType (`.ttf` `glyf` table) and OpenType CFF (`.otf` `CFF ` table)
 * outline reader for Slug. Supports Unicode `cmap` formats 4 and 12, simple & composite TrueType
 * contours, and CFF Type 2 CharStrings with adaptive cubic-to-quadratic conversion.
 */
export function parseTrueTypeFont(source: ArrayBuffer | ArrayBufferView): TrueTypeFont {
  const view = toDataView(source)
  if (view.byteLength < 12) {
    throw new Error('parseTrueTypeFont: buffer is too short to be a TrueType or OpenType font')
  }
  const sfntVersion = view.getUint32(0)
  if (sfntVersion === 0x774f4632) {
    throw new Error(
      'parseTrueTypeFont: compressed WOFF2 buffers require a decodeWoff2 hook; pass an uncompressed .ttf/.otf buffer, supply decodeWoff2 to createFontOutlineProvider, or omit outlineProvider to trace loaded webfonts',
    )
  }
  if (sfntVersion === 0x774f4646) {
    throw new Error(
      'parseTrueTypeFont: compressed WOFF buffers are unsupported; pass an uncompressed .ttf/.otf buffer or omit outlineProvider to trace loaded webfonts',
    )
  }

  const numTables = view.getUint16(4)
  const tables = new Map<string, number>()
  for (let i = 0; i < numTables; i++) {
    const at = 12 + i * 16
    if (at + 16 > view.byteLength) break
    const tag = String.fromCharCode(
      view.getUint8(at),
      view.getUint8(at + 1),
      view.getUint8(at + 2),
      view.getUint8(at + 3),
    )
    tables.set(tag, view.getUint32(at + 8))
  }

  const isCff = sfntVersion === 0x4f54544f || (tables.has('CFF ') && !tables.has('glyf'))
  const cffOffset = isCff ? tables.get('CFF ') : undefined
  if (isCff && cffOffset === undefined) {
    throw new Error('parseTrueTypeFont: OpenType CFF (.otf) font is missing "CFF " table')
  }

  const table = (tag: string): number => {
    const offset = tables.get(tag)
    if (offset === undefined) throw new Error(`parseTrueTypeFont: missing "${tag}" table`)
    return offset
  }

  const head = table('head')
  const unitsPerEm = view.getUint16(head + 18)
  const hhea = table('hhea')
  const ascent = view.getInt16(hhea + 4)
  const descent = view.getInt16(hhea + 6)
  const glyphCount = view.getUint16(table('maxp') + 4)

  const cmapBase = table('cmap')
  const subtableCount = view.getUint16(cmapBase + 2)
  let chosen = -1
  let chosenFormat = 0
  for (let i = 0; i < subtableCount; i++) {
    const at = cmapBase + 4 + i * 8
    const platform = view.getUint16(at)
    const encoding = view.getUint16(at + 2)
    const offset = cmapBase + view.getUint32(at + 4)
    const format = view.getUint16(offset)
    const unicode = platform === 0 || (platform === 3 && (encoding === 1 || encoding === 10))
    if (unicode && (format === 12 || (format === 4 && chosenFormat !== 12))) {
      chosen = offset
      chosenFormat = format
    }
  }
  if (chosen < 0) throw new Error('parseTrueTypeFont: font has no Unicode cmap subtable')

  const f4Segments = chosenFormat === 4 ? view.getUint16(chosen + 6) >> 1 : 0
  const f4Ends = chosen + 14
  const f4Starts = f4Ends + f4Segments * 2 + 2
  const f4Deltas = f4Starts + f4Segments * 2
  const f4Ranges = f4Deltas + f4Segments * 2
  const f12Groups = chosenFormat === 12 ? view.getUint32(chosen + 12) : 0
  const f12Base = chosen + 16
  // Lazy binary search + small ASCII table avoids O(totalGlyphs) upfront Map builds on cold start.
  const asciiCmap = new Int32Array(256).fill(-2)
  const cmapCache = new Map<number, number>()
  const lookupGlyphIndex = (codePoint: number): number => {
    if (!Number.isInteger(codePoint) || codePoint < 0 || codePoint > 0x10ffff) return -1
    if (codePoint < 256) {
      const cached = asciiCmap[codePoint]!
      if (cached !== -2) return cached
    } else {
      const cached = cmapCache.get(codePoint)
      if (cached !== undefined) return cached
    }

    let result = -1
    if (chosenFormat === 4) {
      if (codePoint < 0xffff && f4Segments > 0) {
        let lo = 0
        let hi = f4Segments - 1
        while (lo <= hi) {
          const mid = (lo + hi) >>> 1
          const end = view.getUint16(f4Ends + mid * 2)
          if (codePoint > end) lo = mid + 1
          else hi = mid - 1
        }
        if (lo < f4Segments) {
          const start = view.getUint16(f4Starts + lo * 2)
          if (codePoint >= start) {
            const rangeOffset = view.getUint16(f4Ranges + lo * 2)
            let glyph = codePoint
            if (rangeOffset !== 0) {
              glyph = view.getUint16(f4Ranges + lo * 2 + rangeOffset + (codePoint - start) * 2)
            }
            if (glyph !== 0) {
              glyph = (glyph + view.getInt16(f4Deltas + lo * 2)) & 0xffff
              if (glyph !== 0) result = glyph
            }
          }
        }
      }
    } else if (f12Groups > 0) {
      let lo = 0
      let hi = f12Groups - 1
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1
        const start = view.getUint32(f12Base + mid * 12)
        if (codePoint < start) hi = mid - 1
        else lo = mid + 1
      }
      if (hi >= 0) {
        const at = f12Base + hi * 12
        const start = view.getUint32(at)
        const end = view.getUint32(at + 4)
        if (codePoint <= end) {
          const glyph = (view.getUint32(at + 8) + (codePoint - start)) >>> 0
          if (glyph !== 0) result = glyph
        }
      }
    }

    if (codePoint < 256) asciiCmap[codePoint] = result
    else cmapCache.set(codePoint, result)
    return result
  }

  const decodeCff =
    cffOffset !== undefined
      ? createCffGlyphDecoder(view, cffOffset, unitsPerEm, ascent, descent)
      : null
  const longOffsets = decodeCff ? false : view.getInt16(head + 50) !== 0
  const loca = decodeCff ? 0 : table('loca')
  const glyf = decodeCff ? 0 : table('glyf')
  const glyphOffset = (index: number): number =>
    longOffsets ? view.getUint32(loca + index * 4) : view.getUint16(loca + index * 2) * 2

  function readSimplePoints(at: number, contourCount: number): number {
    if (contourCount === 0) return 0
    if (contourCount > ttEnds.length) {
      let size = ttEnds.length
      while (size < contourCount) size *= 2
      ttEnds = new Uint16Array(size)
    }
    for (let c = 0; c < contourCount; c++) {
      ttEnds[c] = view.getUint16(at + 10 + c * 2)
    }
    const pointCount = ttEnds[contourCount - 1]! + 1
    let cursor = at + 10 + contourCount * 2
    cursor += 2 + view.getUint16(cursor)
    ensurePointScratch(pointCount)
    let fIdx = 0
    while (fIdx < pointCount) {
      const flag = view.getUint8(cursor++)
      ttFlags[fIdx++] = flag
      if (flag & 8) {
        const repeat = view.getUint8(cursor++)
        const end = Math.min(pointCount, fIdx + repeat)
        while (fIdx < end) ttFlags[fIdx++] = flag
      }
    }
    let vx = 0
    for (let i = 0; i < pointCount; i++) {
      const flag = ttFlags[i]!
      if (flag & 2) {
        const delta = view.getUint8(cursor++)
        vx += flag & 16 ? delta : -delta
      } else if (!(flag & 16)) {
        vx += view.getInt16(cursor)
        cursor += 2
      }
      ttXs[i] = vx
    }
    let vy = 0
    for (let i = 0; i < pointCount; i++) {
      const flag = ttFlags[i]!
      if (flag & 4) {
        const delta = view.getUint8(cursor++)
        vy += flag & 32 ? delta : -delta
      } else if (!(flag & 32)) {
        vy += view.getInt16(cursor)
        cursor += 2
      }
      ttYs[i] = vy
    }
    return pointCount
  }

  function decodeSimpleGlyph(
    at: number,
    contourCount: number,
    bbox: WindfoilBoundingBox,
  ): WindfoilGlyphOutline {
    if (contourCount === 0) {
      return Object.freeze({
        unitsPerEm,
        ascent,
        descent,
        bbox,
        quadratics: EMPTY_QUADRATICS,
      })
    }
    readSimplePoints(at, contourCount)
    let quadLen = 0
    let first = 0
    for (let c = 0; c < contourCount; c++) {
      const last = ttEnds[c]!
      quadLen = emitContourRange(ttXs, ttYs, ttFlags, first, last - first + 1, quadLen)
      first = last + 1
    }
    return Object.freeze({
      unitsPerEm,
      ascent,
      descent,
      bbox,
      quadratics: ttQuads.slice(0, quadLen),
    })
  }

  function appendGlyphContours(
    index: number,
    a: number,
    b: number,
    c: number,
    d: number,
    dx: number,
    dy: number,
    depth: number,
    state: { pointLen: number; contourLen: number },
  ): boolean {
    if (index < 0 || index >= glyphCount || depth > 8) return false
    const start = glyphOffset(index)
    if (glyphOffset(index + 1) <= start) return true
    const at = glyf + start
    const contourCount = view.getInt16(at)
    if (contourCount >= 0) {
      const pointCount = readSimplePoints(at, contourCount)
      if (pointCount === 0) return true
      ensureCompositePoints(state.pointLen + pointCount, state.pointLen)
      ensureCompositeContours(state.contourLen + contourCount, state.contourLen)
      const ptBase = state.pointLen
      for (let p = 0; p < pointCount; p++) {
        const x = ttXs[p]!
        const y = ttYs[p]!
        compX[ptBase + p] = a * x + c * y + dx
        compY[ptBase + p] = b * x + d * y + dy
        compOn[ptBase + p] = ttFlags[p]! & 1
      }
      let first = 0
      for (let k = 0; k < contourCount; k++) {
        const last = ttEnds[k]!
        compStarts[state.contourLen] = ptBase + first
        compLens[state.contourLen] = last - first + 1
        state.contourLen++
        first = last + 1
      }
      state.pointLen = ptBase + pointCount
      return true
    }

    let cursor = at + 10
    for (;;) {
      const flags = view.getUint16(cursor)
      const component = view.getUint16(cursor + 2)
      cursor += 4
      if (!(flags & 2)) return false
      const cdx = flags & 1 ? view.getInt16(cursor) : view.getInt8(cursor)
      const cdy = flags & 1 ? view.getInt16(cursor + 2) : view.getInt8(cursor + 1)
      cursor += flags & 1 ? 4 : 2
      let ca = 1,
        cb = 0,
        cc = 0,
        cd = 1
      if (flags & 8) {
        ca = cd = view.getInt16(cursor) / 16384
        cursor += 2
      } else if (flags & 0x40) {
        ca = view.getInt16(cursor) / 16384
        cd = view.getInt16(cursor + 2) / 16384
        cursor += 4
      } else if (flags & 0x80) {
        ca = view.getInt16(cursor) / 16384
        cb = view.getInt16(cursor + 2) / 16384
        cc = view.getInt16(cursor + 4) / 16384
        cd = view.getInt16(cursor + 6) / 16384
        cursor += 8
      }
      const ok = appendGlyphContours(
        component,
        a * ca + c * cb,
        b * ca + d * cb,
        a * cc + c * cd,
        b * cc + d * cd,
        a * cdx + c * cdy + dx,
        b * cdx + d * cdy + dy,
        depth + 1,
        state,
      )
      if (!ok) return false
      if (!(flags & 0x20)) return true
    }
  }

  function decodeCompositeGlyph(at: number, index: number): WindfoilGlyphOutline | null {
    const bbox: WindfoilBoundingBox = Object.freeze([
      view.getInt16(at + 2),
      view.getInt16(at + 4),
      view.getInt16(at + 6),
      view.getInt16(at + 8),
    ])
    const state = { pointLen: 0, contourLen: 0 }
    if (!appendGlyphContours(index, 1, 0, 0, 1, 0, 0, 0, state)) return null
    let quadLen = 0
    for (let k = 0; k < state.contourLen; k++) {
      quadLen = emitContourRange(compX, compY, compOn, compStarts[k]!, compLens[k]!, quadLen)
    }
    return Object.freeze({
      unitsPerEm,
      ascent,
      descent,
      bbox,
      quadratics: ttQuads.slice(0, quadLen),
    })
  }

  const cache = new Map<number, WindfoilGlyphOutline | null>()
  const outlineForCodePoint = (codePoint: number): WindfoilGlyphOutline | null => {
    const index = lookupGlyphIndex(codePoint)
    if (index < 0) return null
    let entry = cache.get(index)
    if (entry === undefined) {
      if (index < 0 || index >= glyphCount) {
        entry = null
      } else if (decodeCff) {
        entry = decodeCff(index)
      } else {
        const start = glyphOffset(index)
        if (glyphOffset(index + 1) <= start) {
          entry = Object.freeze({
            unitsPerEm,
            ascent,
            descent,
            bbox: EMPTY_BBOX,
            quadratics: EMPTY_QUADRATICS,
          })
        } else {
          const at = glyf + start
          const contourCount = view.getInt16(at)
          if (contourCount >= 0) {
            const bbox: WindfoilBoundingBox = Object.freeze([
              view.getInt16(at + 2),
              view.getInt16(at + 4),
              view.getInt16(at + 6),
              view.getInt16(at + 8),
            ])
            entry = decodeSimpleGlyph(at, contourCount, bbox)
          } else {
            entry = decodeCompositeGlyph(at, index)
          }
        }
      }
      cache.set(index, entry)
    }
    return entry
  }
  return {
    unitsPerEm,
    ascent,
    descent,
    glyphCount,
    has(codePoint: number): boolean {
      return lookupGlyphIndex(codePoint) >= 0
    },
    outlineForCodePoint,
    outline(character: string): WindfoilGlyphOutline | null {
      const code = character.codePointAt(0)
      if (code === undefined || character.length !== (code > 0xffff ? 2 : 1)) return null
      return outlineForCodePoint(code)
    },
  }
}

export type TrueTypeFontSource =
  | ArrayBuffer
  | ArrayBufferView
  | TrueTypeFont
  | ReadonlyMap<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>
  | Readonly<Record<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>>

export type FontSource = TrueTypeFontSource

export const parseFont = parseTrueTypeFont

type FontEntryResolver = () => TrueTypeFont | Promise<TrueTypeFont>

function isWoff2Source(entry: ArrayBuffer | ArrayBufferView): boolean {
  const view = toDataView(entry)
  return view.byteLength >= 4 && view.getUint32(0) === 0x774f4632
}

function toUint8Array(entry: ArrayBuffer | ArrayBufferView): Uint8Array {
  if (entry instanceof Uint8Array) return entry
  if (ArrayBuffer.isView(entry)) {
    return new Uint8Array(entry.buffer, entry.byteOffset, entry.byteLength)
  }
  return new Uint8Array(entry)
}

function compileFontEntry(
  entry: ArrayBuffer | ArrayBufferView | TrueTypeFont,
  decodeWoff2?: (bytes: Uint8Array) => Uint8Array | Promise<Uint8Array>,
): FontEntryResolver {
  if ('outline' in entry && typeof entry.outline === 'function') {
    return () => entry
  }
  const binary = entry as ArrayBuffer | ArrayBufferView
  if (isWoff2Source(binary)) {
    if (!decodeWoff2) {
      // Preserve immediate error when no WOFF2 decoder is supplied.
      parseTrueTypeFont(binary)
    }
    const decoder = decodeWoff2!
    let cached: TrueTypeFont | null = null
    let pending: Promise<TrueTypeFont> | null = null
    return () => {
      if (cached) return cached
      if (pending) return pending
      const decoded = decoder(toUint8Array(binary))
      if (typeof (decoded as PromiseLike<Uint8Array>).then === 'function') {
        pending = Promise.resolve(decoded).then(
          (bytes) => {
            cached = parseTrueTypeFont(bytes)
            pending = null
            return cached
          },
          (error: unknown) => {
            pending = null
            throw error
          },
        )
        return pending
      }
      cached = parseTrueTypeFont(decoded as Uint8Array)
      return cached
    }
  }
  const parsed = parseTrueTypeFont(binary)
  return () => parsed
}

function normalizeFamilyToken(family: string): string {
  return family
    .trim()
    .replace(/^['"]|['"]$/g, '')
    .toLowerCase()
}

function isParsedFont(value: TrueTypeFont | Promise<TrueTypeFont>): value is TrueTypeFont {
  return 'outline' in value && typeof value.outline === 'function'
}

/**
 * Creates a `WindfoilOutlineProvider` from a single `.ttf`/`.otf` (or `.woff2` with `decodeWoff2`)
 * buffer/`TrueTypeFont` or a family-keyed map/object of buffers (with optional `'*'` fallback key).
 */
export function createTrueTypeOutlineProvider(
  source: TrueTypeFontSource,
  options?: FontOutlineProviderOptions,
): WindfoilOutlineProvider {
  const decodeWoff2 = options?.decodeWoff2
  if (
    isArrayBufferLike(source) ||
    ArrayBuffer.isView(source) ||
    ('outline' in source && typeof source.outline === 'function')
  ) {
    const resolveFont = compileFontEntry(
      source as ArrayBuffer | ArrayBufferView | TrueTypeFont,
      decodeWoff2,
    )
    return (request: GlyphRequest, signal?: AbortSignal) => {
      signal?.throwIfAborted()
      const fontOrPromise = resolveFont()
      if (isParsedFont(fontOrPromise)) return fontOrPromise.outline(request.character)
      return fontOrPromise.then((font) => {
        signal?.throwIfAborted()
        return font.outline(request.character)
      })
    }
  }

  const families = new Map<string, FontEntryResolver>()
  const entries =
    source instanceof Map
      ? (source as ReadonlyMap<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>).entries()
      : Object.entries(
          source as Readonly<Record<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>>,
        )
  for (const [key, value] of entries) {
    families.set(
      key === '*' ? '*' : normalizeFamilyToken(key),
      compileFontEntry(value, decodeWoff2),
    )
  }
  const fallbackResolver = families.get('*') ?? null
  // Consecutive glyphs normally share a family list. Keep raw token matches
  // across style switches, including misses, without retaining every CSS name.
  const matches = new Map<string, FontEntryResolver | null>()
  let lastFamily: string | undefined
  let tokens: string[] = []

  const resolveChainAsync = async (
    resolvers: readonly FontEntryResolver[],
    startIndex: number,
    firstPromise: Promise<TrueTypeFont>,
    character: string,
    signal?: AbortSignal,
  ): Promise<WindfoilGlyphOutline | null> => {
    const firstFont = await firstPromise
    signal?.throwIfAborted()
    const firstOutline = firstFont.outline(character)
    if (firstOutline) return firstOutline
    for (let i = startIndex + 1; i < resolvers.length; i++) {
      const next = resolvers[i]!()
      const font = isParsedFont(next) ? next : await next
      signal?.throwIfAborted()
      const outline = font.outline(character)
      if (outline) return outline
    }
    return null
  }

  const resolveToken = (token: string): FontEntryResolver | null => {
    let matched = matches.get(token)
    if (matched === undefined) {
      matched = families.get(normalizeFamilyToken(token)) ?? null
      if (matches.size === 32) matches.clear()
      matches.set(token, matched)
    }
    return matched
  }

  return (request: GlyphRequest, signal?: AbortSignal) => {
    signal?.throwIfAborted()
    const family = request.font.family
    if (family !== lastFamily) {
      tokens = family.split(',')
      lastFamily = family
    }
    for (let i = 0; i < tokens.length; i++) {
      const matched = resolveToken(tokens[i]!)
      if (!matched) continue
      const fontOrPromise = matched()
      if (isParsedFont(fontOrPromise)) {
        const outline = fontOrPromise.outline(request.character)
        if (outline) return outline
      } else {
        const tail: FontEntryResolver[] = [matched]
        for (let j = i + 1; j < tokens.length; j++) {
          const next = resolveToken(tokens[j]!)
          if (next) tail.push(next)
        }
        if (fallbackResolver) tail.push(fallbackResolver)
        return resolveChainAsync(tail, 0, fontOrPromise, request.character, signal)
      }
    }
    if (fallbackResolver) {
      const fontOrPromise = fallbackResolver()
      if (isParsedFont(fontOrPromise)) return fontOrPromise.outline(request.character)
      return fontOrPromise.then((font) => {
        signal?.throwIfAborted()
        return font.outline(request.character)
      })
    }
    return null
  }
}

export const createFontOutlineProvider = createTrueTypeOutlineProvider
