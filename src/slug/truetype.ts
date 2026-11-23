import type {
  GlyphRequest,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
  WindfoilOutlineProvider,
} from '../types.js'

export interface TrueTypeFont {
  readonly unitsPerEm: number
  readonly ascent: number
  readonly descent: number
  readonly glyphCount: number
  has(codePoint: number): boolean
  outline(character: string): WindfoilGlyphOutline | null
  outlineForCodePoint(codePoint: number): WindfoilGlyphOutline | null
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
 * Lightweight runtime TrueType (`.ttf` `glyf` table) outline reader for Slug.
 * Supports Unicode `cmap` formats 4 and 12, simple quadratic contours (including
 * implied midpoints and all-off-curve rings), and offset/affine composite glyphs.
 */
export function parseTrueTypeFont(source: ArrayBuffer | ArrayBufferView): TrueTypeFont {
  const view = toDataView(source)
  if (view.byteLength < 12) {
    throw new Error('parseTrueTypeFont: buffer is too short to be a TrueType font')
  }
  const sfntVersion = view.getUint32(0)
  if (sfntVersion === 0x774f4632 || sfntVersion === 0x774f4646) {
    throw new Error(
      'parseTrueTypeFont: compressed WOFF/WOFF2 buffers are unsupported; pass an uncompressed .ttf buffer or omit outlineProvider to trace loaded webfonts',
    )
  }
  if (sfntVersion === 0x4f54544f) {
    throw new Error(
      'parseTrueTypeFont: OpenType CFF (.otf) outlines are unsupported; pass a TrueType (.ttf) buffer or omit outlineProvider to trace loaded webfonts',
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

  const table = (tag: string): number => {
    const offset = tables.get(tag)
    if (offset === undefined) throw new Error(`parseTrueTypeFont: missing "${tag}" table`)
    return offset
  }

  const head = table('head')
  const unitsPerEm = view.getUint16(head + 18)
  const longOffsets = view.getInt16(head + 50) !== 0
  const hhea = table('hhea')
  const ascent = view.getInt16(hhea + 4)
  const descent = view.getInt16(hhea + 6)
  const glyphCount = view.getUint16(table('maxp') + 4)
  const loca = table('loca')
  const glyf = table('glyf')
  const glyphOffset = (index: number): number =>
    longOffsets ? view.getUint32(loca + index * 4) : view.getUint16(loca + index * 2) * 2

  const cmap = new Map<number, number>()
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

  if (chosenFormat === 4) {
    const segments = view.getUint16(chosen + 6) >> 1
    const ends = chosen + 14
    const starts = ends + segments * 2 + 2
    const deltas = starts + segments * 2
    const ranges = deltas + segments * 2
    for (let segment = 0; segment < segments; segment++) {
      const end = view.getUint16(ends + segment * 2)
      const start = view.getUint16(starts + segment * 2)
      const delta = view.getInt16(deltas + segment * 2)
      const rangeOffset = view.getUint16(ranges + segment * 2)
      for (let code = start; code <= end && code !== 0xffff; code++) {
        let glyph = code
        if (rangeOffset !== 0) {
          glyph = view.getUint16(ranges + segment * 2 + rangeOffset + (code - start) * 2)
          if (glyph === 0) continue
        }
        glyph = (glyph + delta) & 0xffff
        if (glyph !== 0) cmap.set(code, glyph)
      }
    }
  } else {
    const groups = view.getUint32(chosen + 12)
    for (let group = 0; group < groups; group++) {
      const at = chosen + 16 + group * 12
      const start = view.getUint32(at)
      const end = view.getUint32(at + 4)
      const first = view.getUint32(at + 8)
      for (let code = start; code <= end; code++) {
        const glyph = first + code - start
        if (glyph !== 0) cmap.set(code, glyph)
      }
    }
  }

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
    const index = cmap.get(codePoint)
    if (index === undefined) return null
    let entry = cache.get(index)
    if (entry === undefined && !cache.has(index)) {
      if (index < 0 || index >= glyphCount) {
        entry = null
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
    return entry ?? null
  }
  return {
    unitsPerEm,
    ascent,
    descent,
    glyphCount,
    has(codePoint: number): boolean {
      return cmap.has(codePoint)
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

function asParsedFont(entry: ArrayBuffer | ArrayBufferView | TrueTypeFont): TrueTypeFont {
  if ('outline' in entry && typeof entry.outline === 'function') return entry
  return parseTrueTypeFont(entry as ArrayBuffer | ArrayBufferView)
}

function normalizeFamilyToken(family: string): string {
  return family
    .trim()
    .replace(/^['"]|['"]$/g, '')
    .toLowerCase()
}

/**
 * Creates a `WindfoilOutlineProvider` from a single `.ttf` buffer/`TrueTypeFont` or a family-keyed
 * map/object of `.ttf` buffers (with optional `'*'` fallback key).
 */
export function createTrueTypeOutlineProvider(source: TrueTypeFontSource): WindfoilOutlineProvider {
  if (
    isArrayBufferLike(source) ||
    ArrayBuffer.isView(source) ||
    ('outline' in source && typeof source.outline === 'function')
  ) {
    const font = asParsedFont(source as ArrayBuffer | ArrayBufferView | TrueTypeFont)
    return (request: GlyphRequest, signal?: AbortSignal) => {
      signal?.throwIfAborted()
      return font.outline(request.character)
    }
  }

  const families = new Map<string, TrueTypeFont>()
  const entries =
    source instanceof Map
      ? (source as ReadonlyMap<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>).entries()
      : Object.entries(
          source as Readonly<Record<string, ArrayBuffer | ArrayBufferView | TrueTypeFont>>,
        )
  for (const [key, value] of entries) {
    families.set(key === '*' ? '*' : normalizeFamilyToken(key), asParsedFont(value))
  }
  const fallbackFont = families.get('*') ?? null

  return (request: GlyphRequest, signal?: AbortSignal) => {
    signal?.throwIfAborted()
    for (const token of request.font.family.split(',')) {
      const matched = families.get(normalizeFamilyToken(token))
      if (matched) {
        const outline = matched.outline(request.character)
        if (outline) return outline
      }
    }
    return fallbackFont?.outline(request.character) ?? null
  }
}
