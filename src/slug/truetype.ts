import type {
  GlyphRequest,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
  WindfoilOutlineProvider,
} from '../types.js'
import { createCffGlyphDecoder, i16 as readI16, u16 as readU16, u32 as readU32 } from './cff.js'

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

const isBinarySource = (value: unknown): value is ArrayBuffer | ArrayBufferView =>
  value instanceof ArrayBuffer ||
  ArrayBuffer.isView(value) ||
  Object.prototype.toString.call(value) === '[object ArrayBuffer]'

function toUint8View(source: ArrayBuffer | ArrayBufferView): Uint8Array {
  if (source instanceof Uint8Array) return source
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
  }
  if (isBinarySource(source)) return new Uint8Array(source)
  throw new TypeError('parseTrueTypeFont: expected ArrayBuffer or ArrayBufferView')
}

const ttErr = (msg: string): never => {
  throw new Error(`parseTrueTypeFont: ${msg}`)
}

const EMPTY_BBOX: WindfoilBoundingBox = Object.freeze([0, 0, 0, 0])
const EMPTY_QUADRATICS = new Float32Array(0)

let ttEnds = new Uint16Array(32)
let ttFlags = new Uint8Array(256)
let ttXs = new Int32Array(256)
let ttYs = new Int32Array(256)
let ttQuads = new Float32Array(1024)
let compX = new Float64Array(256)
let compY = new Float64Array(256)
let compOn = new Uint8Array(256)
let compStarts = new Uint32Array(32)
let compLens = new Uint32Array(32)

function nextPow2(current: number, required: number): number {
  let size = current
  while (size < required) size *= 2
  return size
}

function growTyped<T extends Uint16Array | Uint8Array | Uint32Array | Float32Array | Float64Array>(
  arr: T,
  Ctor: new (length: number) => T,
  required: number,
  copyLen = 0,
): T {
  const next = new Ctor(nextPow2(arr.length, required))
  if (copyLen > 0) next.set(arr.subarray(0, copyLen))
  return next
}

function pushTTQuad(
  quadLen: number,
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number,
): number {
  ttQuads[quadLen] = x0
  ttQuads[quadLen + 1] = y0
  ttQuads[quadLen + 2] = cx
  ttQuads[quadLen + 3] = cy
  ttQuads[quadLen + 4] = x1
  ttQuads[quadLen + 5] = y1
  return quadLen + 6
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
  if (quadLen + len * 6 > ttQuads.length) {
    ttQuads = growTyped(ttQuads, Float32Array, quadLen + len * 6, quadLen)
  }
  let start = -1
  for (let i = 0; i < len; i++) {
    if (onMask[first + i]! & 1) {
      start = i
      break
    }
  }
  if (start < 0) {
    let curX = (xs[first]! + xs[first + 1]!) * 0.5
    let curY = (ys[first]! + ys[first + 1]!) * 0.5
    for (let k = 1; k <= len; k++) {
      const p0 = first + (k === len ? 0 : k)
      const p1 = first + (k + 1 >= len ? k + 1 - len : k + 1)
      const cx = xs[p0]!
      const cy = ys[p0]!
      const mx = (cx + xs[p1]!) * 0.5
      const my = (cy + ys[p1]!) * 0.5
      quadLen = pushTTQuad(quadLen, curX, curY, cx, cy, mx, my)
      curX = mx
      curY = my
    }
    return quadLen
  }
  let curX = xs[first + start]!
  let curY = ys[first + start]!
  for (let step = 1; step <= len;) {
    const raw = start + step
    const idx = first + (raw >= len ? raw - len : raw)
    const px = xs[idx]!
    const py = ys[idx]!
    if (onMask[idx]! & 1) {
      quadLen = pushTTQuad(quadLen, curX, curY, (curX + px) * 0.5, (curY + py) * 0.5, px, py)
      curX = px
      curY = py
      step++
    } else {
      const nRaw = start + step + 1
      const nIdx = first + (nRaw >= len ? nRaw - len : nRaw)
      const nx = xs[nIdx]!
      const ny = ys[nIdx]!
      if (onMask[nIdx]! & 1) {
        quadLen = pushTTQuad(quadLen, curX, curY, px, py, nx, ny)
        curX = nx
        curY = ny
        step += 2
      } else {
        const mx = (px + nx) * 0.5
        const my = (py + ny) * 0.5
        quadLen = pushTTQuad(quadLen, curX, curY, px, py, mx, my)
        curX = mx
        curY = my
        step++
      }
    }
  }
  return quadLen
}

/**
 * Lightweight runtime TrueType (`.ttf` `glyf` table) and OpenType CFF (`.otf` `CFF ` table)
 * outline reader for Slug. Supports Unicode `cmap` formats 4 and 12, simple & composite TrueType
 * contours, and CFF Type 2 CharStrings with adaptive cubic-to-quadratic conversion.
 */
const SFNT_TAGS = 'headhheamaxpcmaplocaglyfCFF '

export function parseTrueTypeFont(source: ArrayBuffer | ArrayBufferView): TrueTypeFont {
  const bytes = toUint8View(source)
  const byteLen = bytes.byteLength
  if (byteLen < 12) ttErr('buffer too short')
  const u16 = (o: number): number => readU16(bytes, o)
  const i16 = (o: number): number => readI16(bytes, o)
  const u32 = (o: number): number => readU32(bytes, o)

  const sfntVersion = u32(0)
  if (sfntVersion === 0x774f4632) ttErr('WOFF2 requires decodeWoff2')
  if (sfntVersion === 0x774f4646) ttErr('WOFF is unsupported')

  const numTables = u16(4)
  const offs = [-1, -1, -1, -1, -1, -1, -1]
  for (let i = 0; i < numTables; i++) {
    const at = 12 + i * 16
    if (at + 16 > byteLen) break
    const b0 = bytes[at]!
    const b1 = bytes[at + 1]!
    const b2 = bytes[at + 2]!
    const b3 = bytes[at + 3]!
    for (let k = 0; k < 7; k++) {
      const t = k * 4
      if (
        b0 === SFNT_TAGS.charCodeAt(t) &&
        b1 === SFNT_TAGS.charCodeAt(t + 1) &&
        b2 === SFNT_TAGS.charCodeAt(t + 2) &&
        b3 === SFNT_TAGS.charCodeAt(t + 3)
      ) {
        offs[k] = u32(at + 8)
        break
      }
    }
  }

  const req = (k: number): number =>
    offs[k]! >= 0 ? offs[k]! : ttErr(`missing "${SFNT_TAGS.slice(k * 4, k * 4 + 4)}" table`)
  const cffOff = offs[6]!
  const isCff = sfntVersion === 0x4f54544f || (cffOff >= 0 && offs[5]! < 0)
  if (isCff) req(6)

  const head = req(0)
  const unitsPerEm = u16(head + 18)
  const hhea = req(1)
  const ascent = i16(hhea + 4)
  const descent = i16(hhea + 6)
  const glyphCount = u16(req(2) + 4)

  const cmapBase = req(3)
  const subtableCount = u16(cmapBase + 2)
  let chosen = -1
  let chosenFormat = 0
  for (let i = 0; i < subtableCount; i++) {
    const at = cmapBase + 4 + i * 8
    const platform = u16(at)
    const encoding = u16(at + 2)
    const offset = cmapBase + u32(at + 4)
    const format = u16(offset)
    if (
      (platform === 0 || (platform === 3 && (encoding === 1 || encoding === 10))) &&
      (format === 12 || (format === 4 && chosenFormat !== 12))
    ) {
      chosen = offset
      chosenFormat = format
    }
  }
  if (chosen < 0) ttErr('font has no Unicode cmap subtable')

  const f4Segments = chosenFormat === 4 ? u16(chosen + 6) >> 1 : 0
  const f4Ends = chosen + 14
  const f4Starts = f4Ends + f4Segments * 2 + 2
  const f4Deltas = f4Starts + f4Segments * 2
  const f4Ranges = f4Deltas + f4Segments * 2
  const f12Groups = chosenFormat === 12 ? u32(chosen + 12) : 0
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
          if (codePoint > u16(f4Ends + mid * 2)) lo = mid + 1
          else hi = mid - 1
        }
        if (lo < f4Segments) {
          const start = u16(f4Starts + lo * 2)
          if (codePoint >= start) {
            const rangeOffset = u16(f4Ranges + lo * 2)
            let glyph =
              rangeOffset !== 0
                ? u16(f4Ranges + lo * 2 + rangeOffset + (codePoint - start) * 2)
                : codePoint
            if (glyph !== 0) {
              glyph = (glyph + i16(f4Deltas + lo * 2)) & 0xffff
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
        if (codePoint < u32(f12Base + mid * 12)) hi = mid - 1
        else lo = mid + 1
      }
      if (hi >= 0) {
        const at = f12Base + hi * 12
        const start = u32(at)
        if (codePoint <= u32(at + 4)) {
          const glyph = (u32(at + 8) + (codePoint - start)) >>> 0
          if (glyph !== 0) result = glyph
        }
      }
    }

    if (codePoint < 256) asciiCmap[codePoint] = result
    else cmapCache.set(codePoint, result)
    return result
  }

  const decodeCff = isCff ? createCffGlyphDecoder(bytes, cffOff, unitsPerEm, ascent, descent) : null
  const longOffsets = decodeCff ? false : i16(head + 50) !== 0
  const loca = decodeCff ? 0 : req(4)
  const glyf = decodeCff ? 0 : req(5)
  const glyphOffset = (index: number): number =>
    longOffsets ? u32(loca + index * 4) : u16(loca + index * 2) * 2

  function readSimplePoints(at: number, contourCount: number): number {
    if (contourCount === 0) return 0
    if (contourCount > ttEnds.length) {
      ttEnds = new Uint16Array(nextPow2(ttEnds.length, contourCount))
    }
    for (let c = 0; c < contourCount; c++) ttEnds[c] = u16(at + 10 + c * 2)
    const pointCount = ttEnds[contourCount - 1]! + 1
    let cursor = at + 10 + contourCount * 2
    cursor += 2 + u16(cursor)
    if (pointCount > ttFlags.length) {
      const size = nextPow2(ttFlags.length, pointCount)
      ttFlags = new Uint8Array(size)
      ttXs = new Int32Array(size)
      ttYs = new Int32Array(size)
    }
    let fIdx = 0
    while (fIdx < pointCount) {
      const flag = bytes[cursor++]!
      ttFlags[fIdx++] = flag
      if (flag & 8) {
        const end = Math.min(pointCount, fIdx + bytes[cursor++]!)
        while (fIdx < end) ttFlags[fIdx++] = flag
      }
    }
    for (let axis = 0; axis < 2; axis++) {
      const shortBit = 2 << axis
      const sameBit = 16 << axis
      const dst = axis === 0 ? ttXs : ttYs
      let v = 0
      for (let i = 0; i < pointCount; i++) {
        const flag = ttFlags[i]!
        if (flag & shortBit) {
          const delta = bytes[cursor++]!
          v += flag & sameBit ? delta : -delta
        } else if (!(flag & sameBit)) {
          v += i16(cursor)
          cursor += 2
        }
        dst[i] = v
      }
    }
    return pointCount
  }

  const makeOutline = (bbox: WindfoilBoundingBox, quadratics: Float32Array): WindfoilGlyphOutline =>
    Object.freeze({ unitsPerEm, ascent, descent, bbox, quadratics })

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
    const contourCount = i16(at)
    if (contourCount >= 0) {
      const pointCount = readSimplePoints(at, contourCount)
      if (pointCount === 0) return true
      const ptBase = state.pointLen
      if (ptBase + pointCount > compX.length) {
        compX = growTyped(compX, Float64Array, ptBase + pointCount, ptBase)
        compY = growTyped(compY, Float64Array, ptBase + pointCount, ptBase)
        compOn = growTyped(compOn, Uint8Array, ptBase + pointCount, ptBase)
      }
      if (state.contourLen + contourCount > compStarts.length) {
        compStarts = growTyped(
          compStarts,
          Uint32Array,
          state.contourLen + contourCount,
          state.contourLen,
        )
        compLens = growTyped(
          compLens,
          Uint32Array,
          state.contourLen + contourCount,
          state.contourLen,
        )
      }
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
        compLens[state.contourLen++] = last - first + 1
        first = last + 1
      }
      state.pointLen = ptBase + pointCount
      return true
    }

    let cursor = at + 10
    for (;;) {
      const flags = u16(cursor)
      const component = u16(cursor + 2)
      cursor += 4
      if (!(flags & 2)) return false
      const cdx = flags & 1 ? i16(cursor) : (bytes[cursor]! << 24) >> 24
      const cdy = flags & 1 ? i16(cursor + 2) : (bytes[cursor + 1]! << 24) >> 24
      cursor += flags & 1 ? 4 : 2
      let ca = 1,
        cb = 0,
        cc = 0,
        cd = 1
      if (flags & 8) {
        ca = cd = i16(cursor) / 16384
        cursor += 2
      } else if (flags & 0x40) {
        ca = i16(cursor) / 16384
        cd = i16(cursor + 2) / 16384
        cursor += 4
      } else if (flags & 0x80) {
        ca = i16(cursor) / 16384
        cb = i16(cursor + 2) / 16384
        cc = i16(cursor + 4) / 16384
        cd = i16(cursor + 6) / 16384
        cursor += 8
      }
      if (
        !appendGlyphContours(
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
      ) {
        return false
      }
      if (!(flags & 0x20)) return true
    }
  }

  const cache = new Map<number, WindfoilGlyphOutline | null>()
  const asciiOutlines = new Array<WindfoilGlyphOutline | null | undefined>(128)
  const outlineForCodePoint = (codePoint: number): WindfoilGlyphOutline | null => {
    const isAscii = codePoint >= 0 && codePoint < 128 && (codePoint | 0) === codePoint
    if (isAscii) {
      const hit = asciiOutlines[codePoint]
      if (hit !== undefined) return hit
    }
    const index = lookupGlyphIndex(codePoint)
    if (index < 0) {
      if (isAscii) asciiOutlines[codePoint] = null
      return null
    }
    let entry = cache.get(index)
    if (entry === undefined) {
      if (index >= glyphCount) {
        entry = null
      } else if (decodeCff) {
        entry = decodeCff(index)
      } else {
        const start = glyphOffset(index)
        if (glyphOffset(index + 1) <= start) {
          entry = makeOutline(EMPTY_BBOX, EMPTY_QUADRATICS)
        } else {
          const at = glyf + start
          const contourCount = i16(at)
          const bbox: WindfoilBoundingBox = Object.freeze([
            i16(at + 2),
            i16(at + 4),
            i16(at + 6),
            i16(at + 8),
          ])
          if (contourCount === 0) {
            entry = makeOutline(bbox, EMPTY_QUADRATICS)
          } else if (contourCount > 0) {
            readSimplePoints(at, contourCount)
            let quadLen = 0
            let first = 0
            for (let c = 0; c < contourCount; c++) {
              const last = ttEnds[c]!
              quadLen = emitContourRange(ttXs, ttYs, ttFlags, first, last - first + 1, quadLen)
              first = last + 1
            }
            entry = makeOutline(bbox, ttQuads.slice(0, quadLen))
          } else {
            const state = { pointLen: 0, contourLen: 0 }
            if (!appendGlyphContours(index, 1, 0, 0, 1, 0, 0, 0, state)) {
              entry = null
            } else {
              let quadLen = 0
              for (let k = 0; k < state.contourLen; k++) {
                quadLen = emitContourRange(
                  compX,
                  compY,
                  compOn,
                  compStarts[k]!,
                  compLens[k]!,
                  quadLen,
                )
              }
              entry = makeOutline(bbox, ttQuads.slice(0, quadLen))
            }
          }
        }
      }
      cache.set(index, entry)
    }
    if (isAscii) asciiOutlines[codePoint] = entry
    return entry
  }

  return {
    unitsPerEm,
    ascent,
    descent,
    glyphCount,
    has: (codePoint: number): boolean => lookupGlyphIndex(codePoint) >= 0,
    outlineForCodePoint,
    outline(character: string): WindfoilGlyphOutline | null {
      if (character.length === 1) {
        const c = character.charCodeAt(0)
        if (c < 128) {
          const hit = asciiOutlines[c]
          return hit !== undefined ? hit : outlineForCodePoint(c)
        }
      }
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

const isParsedFont = (value: unknown): value is TrueTypeFont =>
  typeof value === 'object' &&
  value !== null &&
  'outline' in value &&
  typeof (value as { outline?: unknown }).outline === 'function'

function compileFontEntry(
  entry: ArrayBuffer | ArrayBufferView | TrueTypeFont,
  decodeWoff2?: (bytes: Uint8Array) => Uint8Array | Promise<Uint8Array>,
): FontEntryResolver {
  if (isParsedFont(entry)) return () => entry
  const bytes = toUint8View(entry)
  if (bytes.byteLength >= 4 && readU32(bytes, 0) === 0x774f4632) {
    if (!decodeWoff2) parseTrueTypeFont(entry)
    let cached: TrueTypeFont | null = null
    let pending: Promise<TrueTypeFont> | null = null
    return () => {
      if (cached) return cached
      if (pending) return pending
      const decoded = decodeWoff2!(bytes)
      if (typeof (decoded as PromiseLike<Uint8Array>).then === 'function') {
        return (pending = Promise.resolve(decoded).then(
          (out) => {
            pending = null
            return (cached = parseTrueTypeFont(out))
          },
          (error: unknown) => {
            pending = null
            throw error
          },
        ))
      }
      return (cached = parseTrueTypeFont(decoded as Uint8Array))
    }
  }
  const parsed = parseTrueTypeFont(entry)
  return () => parsed
}

const normalizeFamilyToken = (family: string): string =>
  family
    .trim()
    .replace(/^['"]|['"]$/g, '')
    .toLowerCase()

function resolveSingleOutline(
  resolver: FontEntryResolver,
  character: string,
  signal?: AbortSignal,
): WindfoilGlyphOutline | null | Promise<WindfoilGlyphOutline | null> {
  const fontOrPromise = resolver()
  if (isParsedFont(fontOrPromise)) return fontOrPromise.outline(character)
  return fontOrPromise.then((font) => {
    signal?.throwIfAborted()
    return font.outline(character)
  })
}

export function createTrueTypeOutlineProvider(
  source: TrueTypeFontSource,
  options?: FontOutlineProviderOptions,
): WindfoilOutlineProvider {
  const decodeWoff2 = options?.decodeWoff2
  if (isBinarySource(source) || isParsedFont(source)) {
    const resolveFont = compileFontEntry(source, decodeWoff2)
    return (request: GlyphRequest, signal?: AbortSignal) => {
      signal?.throwIfAborted()
      return resolveSingleOutline(resolveFont, request.character, signal)
    }
  }

  const families = new Map<string, FontEntryResolver>()
  for (const [key, value] of source instanceof Map
    ? (source as ReadonlyMap<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>).entries()
    : Object.entries(
        source as Readonly<Record<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>>,
      )) {
    families.set(
      key === '*' ? '*' : normalizeFamilyToken(key),
      compileFontEntry(value, decodeWoff2),
    )
  }
  const fallbackResolver = families.get('*') ?? null
  const matches = new Map<string, FontEntryResolver | null>()
  let lastFamily: string | undefined
  let tokens: string[] = []

  const resolveChainAsync = async (
    resolvers: readonly FontEntryResolver[],
    firstPromise: Promise<TrueTypeFont>,
    character: string,
    signal?: AbortSignal,
  ): Promise<WindfoilGlyphOutline | null> => {
    const firstOutline = (await firstPromise).outline(character)
    signal?.throwIfAborted()
    if (firstOutline) return firstOutline
    for (let i = 1; i < resolvers.length; i++) {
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
        return resolveChainAsync(tail, fontOrPromise, request.character, signal)
      }
    }
    return fallbackResolver
      ? resolveSingleOutline(fallbackResolver, request.character, signal)
      : null
  }
}

export const createFontOutlineProvider = createTrueTypeOutlineProvider
