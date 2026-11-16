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

interface ContourPoint {
  readonly x: number
  readonly y: number
  readonly on: boolean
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

function ensurePointScratch(count: number): void {
  if (count <= ttFlags.length) return
  let size = ttFlags.length
  while (size < count) size *= 2
  ttFlags = new Uint8Array(size)
  ttXs = new Int32Array(size)
  ttYs = new Int32Array(size)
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
    let quadLen = 0
    let first = 0
    for (let c = 0; c < contourCount; c++) {
      const last = ttEnds[c]!
      const len = last - first + 1
      if (len < 2) {
        first = last + 1
        continue
      }
      ensureExpandedScratch(len * 2)
      let exLen = 0
      let firstOn = -1
      for (let i = 0; i < len; i++) {
        const p0 = first + i
        const p1 = first + (i + 1 === len ? 0 : i + 1)
        const x0 = ttXs[p0]!
        const y0 = ttYs[p0]!
        const on0 = ttFlags[p0]! & 1
        if (on0 && firstOn < 0) firstOn = exLen
        ttExX[exLen] = x0
        ttExY[exLen] = y0
        ttExOn[exLen] = on0
        exLen++
        if (!on0 && !(ttFlags[p1]! & 1)) {
          if (firstOn < 0) firstOn = exLen
          ttExX[exLen] = (x0 + ttXs[p1]!) * 0.5
          ttExY[exLen] = (y0 + ttYs[p1]!) * 0.5
          ttExOn[exLen] = 1
          exLen++
        }
      }
      first = last + 1
      if (firstOn < 0) continue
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
    }
    return Object.freeze({
      unitsPerEm,
      ascent,
      descent,
      bbox,
      quadratics: ttQuads.slice(0, quadLen),
    })
  }

  function readContours(
    index: number,
    depth = 0,
  ): { contours: ContourPoint[][]; bbox: WindfoilBoundingBox } | null {
    if (index < 0 || index >= glyphCount || depth > 8) return null
    const start = glyphOffset(index)
    if (glyphOffset(index + 1) <= start) {
      return { contours: [], bbox: [0, 0, 0, 0] }
    }
    const at = glyf + start
    const contourCount = view.getInt16(at)
    const bbox: WindfoilBoundingBox = [
      view.getInt16(at + 2),
      view.getInt16(at + 4),
      view.getInt16(at + 6),
      view.getInt16(at + 8),
    ]
    const contours: ContourPoint[][] = []
    if (contourCount >= 0) {
      const ends: number[] = []
      for (let c = 0; c < contourCount; c++) {
        ends.push(view.getUint16(at + 10 + c * 2))
      }
      const pointCount = contourCount > 0 ? ends[contourCount - 1]! + 1 : 0
      let cursor = at + 10 + contourCount * 2
      cursor += 2 + view.getUint16(cursor)
      const flags: number[] = []
      while (flags.length < pointCount) {
        const flag = view.getUint8(cursor++)
        flags.push(flag)
        if (flag & 8) {
          for (let repeat = view.getUint8(cursor++); repeat > 0; repeat--) flags.push(flag)
        }
      }
      const readAxis = (shortBit: number, sameBit: number): number[] => {
        const values: number[] = []
        let value = 0
        for (const flag of flags) {
          if (flag & shortBit) {
            const delta = view.getUint8(cursor++)
            value += flag & sameBit ? delta : -delta
          } else if (!(flag & sameBit)) {
            value += view.getInt16(cursor)
            cursor += 2
          }
          values.push(value)
        }
        return values
      }
      const xs = readAxis(2, 16)
      const ys = readAxis(4, 32)
      let first = 0
      for (const last of ends) {
        const contour: ContourPoint[] = []
        for (let p = first; p <= last; p++) {
          contour.push({ x: xs[p]!, y: ys[p]!, on: (flags[p]! & 1) === 1 })
        }
        contours.push(contour)
        first = last + 1
      }
      return { contours, bbox }
    }

    let cursor = at + 10
    for (;;) {
      const flags = view.getUint16(cursor)
      const component = view.getUint16(cursor + 2)
      cursor += 4
      if (!(flags & 2)) return null
      const dx = flags & 1 ? view.getInt16(cursor) : view.getInt8(cursor)
      const dy = flags & 1 ? view.getInt16(cursor + 2) : view.getInt8(cursor + 1)
      cursor += flags & 1 ? 4 : 2
      const f2dot14 = (offset: number): number => view.getInt16(offset) / 16384
      let a = 1,
        b = 0,
        c = 0,
        d = 1
      if (flags & 8) {
        a = d = f2dot14(cursor)
        cursor += 2
      } else if (flags & 0x40) {
        a = f2dot14(cursor)
        d = f2dot14(cursor + 2)
        cursor += 4
      } else if (flags & 0x80) {
        a = f2dot14(cursor)
        b = f2dot14(cursor + 2)
        c = f2dot14(cursor + 4)
        d = f2dot14(cursor + 6)
        cursor += 8
      }
      const child = readContours(component, depth + 1)
      if (!child) return null
      for (const contour of child.contours) {
        contours.push(
          contour.map(({ x, y, on }) => ({ x: a * x + c * y + dx, y: b * x + d * y + dy, on })),
        )
      }
      if (!(flags & 0x20)) return { contours, bbox }
    }
  }

  function toQuadratics(contours: readonly ContourPoint[][]): Float32Array {
    const out: number[] = []
    for (const contour of contours) {
      if (contour.length < 2) continue
      const expanded: ContourPoint[] = []
      for (let i = 0; i < contour.length; i++) {
        const pt = contour[i]!
        const next = contour[(i + 1) % contour.length]!
        expanded.push(pt)
        if (!pt.on && !next.on) {
          expanded.push({ x: (pt.x + next.x) * 0.5, y: (pt.y + next.y) * 0.5, on: true })
        }
      }
      const firstOn = expanded.findIndex((pt) => pt.on)
      if (firstOn < 0) continue
      const points =
        firstOn === 0 ? expanded : expanded.slice(firstOn).concat(expanded.slice(0, firstOn))
      let current = points[0]!
      for (let i = 1; i <= points.length; i++) {
        const pt = points[i % points.length]!
        if (pt.on) {
          out.push(
            current.x,
            current.y,
            (current.x + pt.x) * 0.5,
            (current.y + pt.y) * 0.5,
            pt.x,
            pt.y,
          )
          current = pt
        } else {
          const end = points[++i % points.length]!
          out.push(current.x, current.y, pt.x, pt.y, end.x, end.y)
          current = end
        }
      }
    }
    return new Float32Array(out)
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
            const decoded = readContours(index)
            entry = decoded
              ? Object.freeze({
                  unitsPerEm,
                  ascent,
                  descent,
                  bbox: Object.freeze(decoded.bbox),
                  quadratics: toQuadratics(decoded.contours),
                })
              : null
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
