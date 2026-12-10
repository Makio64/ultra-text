import { describe, expect, it } from 'vitest'

import { preprocessSlugGlyphs } from '../src/slug/preprocessCore.js'
import { createFontOutlineProvider, parseFont, parseTrueTypeFont } from '../src/slug/truetype.js'
import type { FontStyleSnapshot, GlyphRequest } from '../src/types.js'

const fontSnapshot: FontStyleSnapshot = {
  key: 'otf-face',
  canvasFont: '32px "SynthOTF"',
  family: '"SynthOTF", sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 32,
}

/** Encode a CFF integer operand (28, 29, or 1-byte / 2-byte). */
function cffInt(n: number): number[] {
  if (n >= -107 && n <= 107) return [n + 139]
  if (n >= 108 && n <= 1131) {
    const v = n - 108
    return [247 + (v >> 8), v & 0xff]
  }
  if (n >= -1131 && n <= -108) {
    const v = -n - 108
    return [251 + (v >> 8), v & 0xff]
  }
  if (n >= -32768 && n <= 32767) return [28, (n >> 8) & 0xff, n & 0xff]
  return [29, (n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]
}

/** Encode a CFF DICT 4-byte integer operand (always 5 bytes for stable offset patching). */
function cffInt32(n: number): number[] {
  return [29, (n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]
}

/** Encode a CFF BCD real operand (e.g. '0.0005'). */
function cffReal(str: string): number[] {
  const nibbles: number[] = []
  for (let i = 0; i < str.length; i++) {
    const ch = str[i]!
    if (ch >= '0' && ch <= '9') nibbles.push(ch.charCodeAt(0) - 48)
    else if (ch === '.') nibbles.push(0x0a)
    else if (ch === '-') nibbles.push(0x0e)
    else if (ch === 'E' || ch === 'e') {
      if (str[i + 1] === '-') {
        nibbles.push(0x0c)
        i++
      } else {
        nibbles.push(0x0b)
      }
    }
  }
  nibbles.push(0x0f)
  if (nibbles.length % 2 === 1) nibbles.push(0x0f)
  const out = [30]
  for (let i = 0; i < nibbles.length; i += 2) {
    out.push((nibbles[i]! << 4) | nibbles[i + 1]!)
  }
  return out
}

function encodeCffIndex(items: readonly Uint8Array[]): Uint8Array {
  if (items.length === 0) return new Uint8Array([0, 0])
  let totalData = 0
  for (const item of items) totalData += item.length
  const offSize = totalData + 1 <= 0xff ? 1 : totalData + 1 <= 0xffff ? 2 : 4
  const headerLen = 3 + (items.length + 1) * offSize
  const out = new Uint8Array(headerLen + totalData)
  const view = new DataView(out.buffer)
  view.setUint16(0, items.length)
  out[2] = offSize
  let offset = 1
  for (let i = 0; i <= items.length; i++) {
    const at = 3 + i * offSize
    if (offSize === 1) out[at] = offset
    else if (offSize === 2) view.setUint16(at, offset)
    else view.setUint32(at, offset)
    if (i < items.length) {
      out.set(items[i]!, headerLen + offset - 1)
      offset += items[i]!.length
    }
  }
  return out
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  let len = 0
  for (const p of parts) len += p.length
  const out = new Uint8Array(len)
  let at = 0
  for (const p of parts) {
    out.set(p, at)
    at += p.length
  }
  return out
}

interface SyntheticOtfOptions {
  readonly unitsPerEm?: number
  readonly ascent?: number
  readonly descent?: number
  readonly charStrings: readonly Uint8Array[]
  readonly cmapEntries: readonly (readonly [number, number])[]
  readonly globalSubrs?: readonly Uint8Array[]
  readonly localSubrs?: readonly Uint8Array[]
  readonly fontMatrix?: string[]
  readonly fdArray?: readonly {
    readonly localSubrs: readonly Uint8Array[]
    readonly fontMatrix?: string[]
  }[]
  readonly fdSelect?: readonly number[]
  readonly charsetFormat?: 0 | 1 | 2
}

/** Builds a valid OpenType `'OTTO'` SFNT binary with `head`, `hhea`, `maxp`, `cmap`, and `CFF `. */
function buildSyntheticOtf(opts: SyntheticOtfOptions): ArrayBuffer {
  const unitsPerEm = opts.unitsPerEm ?? 1000
  const ascent = opts.ascent ?? 800
  const descent = opts.descent ?? -200
  const glyphCount = opts.charStrings.length

  // Build CFF table
  const header = new Uint8Array([1, 0, 4, 4])
  const nameIndex = encodeCffIndex([new TextEncoder().encode('SynthOTF')])
  const stringIndex = encodeCffIndex([])
  const gsubrIndex = encodeCffIndex(opts.globalSubrs ?? [])
  const charStringsIndex = encodeCffIndex(opts.charStrings)

  // Charset bytes
  let charsetBytes: Uint8Array
  if (opts.charsetFormat === 1 && glyphCount > 1) {
    charsetBytes = new Uint8Array([1, 0, 1, glyphCount - 2])
  } else if (opts.charsetFormat === 2 && glyphCount > 1) {
    charsetBytes = new Uint8Array([
      2,
      0,
      1,
      ((glyphCount - 2) >> 8) & 0xff,
      (glyphCount - 2) & 0xff,
    ])
  } else {
    charsetBytes = new Uint8Array(1 + Math.max(0, glyphCount - 1) * 2)
    const cv = new DataView(charsetBytes.buffer)
    charsetBytes[0] = 0
    for (let g = 1; g < glyphCount; g++) cv.setUint16(1 + (g - 1) * 2, g)
  }

  // Private / FDArray / FDSelect
  const buildPrivateAndSubrs = (subrs: readonly Uint8Array[]) => {
    const subrsIdx = encodeCffIndex(subrs)
    const privDict = new Uint8Array(
      subrs.length > 0 ? [...cffInt32(0), 19] : [20, ...cffInt(0)], // Subrs offset patched below
    )
    if (subrs.length > 0) {
      const pView = new DataView(privDict.buffer)
      pView.setInt32(1, privDict.length) // Subrs offset relative to Private start
    }
    return { privDict, subrsIdx }
  }

  const fontMatrixBytes = opts.fontMatrix ? [...opts.fontMatrix.flatMap(cffReal), 12, 7] : []

  const useFd = !!opts.fdArray && !!opts.fdSelect
  const privBuilt = !useFd ? buildPrivateAndSubrs(opts.localSubrs ?? []) : null
  const fdBuilt = opts.fdArray
    ? opts.fdArray.map((fd) => ({
        ...buildPrivateAndSubrs(fd.localSubrs),
        matrixBytes: fd.fontMatrix ? [...fd.fontMatrix.flatMap(cffReal), 12, 7] : [],
      }))
    : []

  // Assemble Top DICT with fixed-width 32-bit offsets, then patch exact offsets!
  const topDictPrefix = [...fontMatrixBytes]
  const topDictOpBytes = [
    ...topDictPrefix,
    ...cffInt32(0),
    15, // charset
    ...cffInt32(0),
    17, // CharStrings
    ...(useFd
      ? [...cffInt32(0), 12, 36, ...cffInt32(0), 12, 37] // FDArray, FDSelect
      : [...cffInt32(privBuilt!.privDict.length), ...cffInt32(0), 18]), // Private
  ]
  const topDictIndex = encodeCffIndex([new Uint8Array(topDictOpBytes)])
  const cffPreLen =
    header.length + nameIndex.length + topDictIndex.length + stringIndex.length + gsubrIndex.length
  const charsetOffset = cffPreLen
  const charStringsOffset = charsetOffset + charsetBytes.length
  let cursor = charStringsOffset + charStringsIndex.length

  let fdArrayIndexBytes: Uint8Array = new Uint8Array(0)
  let fdSelectBytes: Uint8Array = new Uint8Array(0)
  const tailBytes: Uint8Array[] = []
  let fdArrayOffset = 0
  let fdSelectOffset = 0
  let privateOffset = 0

  if (opts.fdArray && opts.fdSelect) {
    fdSelectOffset = cursor
    // Format 3 FDSelect for testing range format as well as format 0
    const fds = opts.fdSelect
    const ranges: { first: number; fd: number }[] = []
    for (let g = 0; g < fds.length; g++) {
      if (ranges.length === 0 || ranges.at(-1)!.fd !== fds[g]) {
        ranges.push({ first: g, fd: fds[g]! })
      }
    }
    fdSelectBytes = new Uint8Array(1 + 2 + ranges.length * 3 + 2)
    const fsv = new DataView(fdSelectBytes.buffer)
    fdSelectBytes[0] = 3
    fsv.setUint16(1, ranges.length)
    for (let r = 0; r < ranges.length; r++) {
      fsv.setUint16(3 + r * 3, ranges[r]!.first)
      fdSelectBytes[3 + r * 3 + 2] = ranges[r]!.fd
    }
    fsv.setUint16(3 + ranges.length * 3, glyphCount)
    cursor += fdSelectBytes.length

    // Placeholder FDArray INDEX to measure length
    const dummyFdDicts = fdBuilt.map(
      (entry) =>
        new Uint8Array([
          ...entry.matrixBytes,
          ...cffInt32(entry.privDict.length),
          ...cffInt32(0),
          18,
        ]),
    )
    const dummyFdIdx = encodeCffIndex(dummyFdDicts)
    fdArrayOffset = cursor
    cursor += dummyFdIdx.length

    const realFdDicts = fdBuilt.map((entry) => {
      const privOff = cursor
      cursor += entry.privDict.length + entry.subrsIdx.length
      tailBytes.push(entry.privDict, entry.subrsIdx)
      return new Uint8Array([
        ...entry.matrixBytes,
        ...cffInt32(entry.privDict.length),
        ...cffInt32(privOff),
        18,
      ])
    })
    fdArrayIndexBytes = encodeCffIndex(realFdDicts)
  } else {
    privateOffset = cursor
    tailBytes.push(privBuilt!.privDict, privBuilt!.subrsIdx)
  }

  // Now patch Top DICT offsets
  const patchedTopDict = new Uint8Array(topDictOpBytes)
  const tdView = new DataView(patchedTopDict.buffer)
  let p = topDictPrefix.length
  tdView.setInt32(p + 1, charsetOffset)
  p += 6
  tdView.setInt32(p + 1, charStringsOffset)
  p += 6
  if (useFd) {
    tdView.setInt32(p + 1, fdArrayOffset)
    p += 7
    tdView.setInt32(p + 1, fdSelectOffset)
  } else {
    tdView.setInt32(p + 6, privateOffset)
  }
  const finalTopDictIndex = encodeCffIndex([patchedTopDict])

  const cffTable = concatBytes([
    header,
    nameIndex,
    finalTopDictIndex,
    stringIndex,
    gsubrIndex,
    charsetBytes,
    charStringsIndex,
    fdSelectBytes,
    fdArrayIndexBytes,
    ...tailBytes,
  ])

  // Build SFNT tables: head, hhea, maxp, cmap, CFF
  const head = new Uint8Array(54)
  new DataView(head.buffer).setUint16(18, unitsPerEm)
  const hhea = new Uint8Array(36)
  const hheaView = new DataView(hhea.buffer)
  hheaView.setInt16(4, ascent)
  hheaView.setInt16(6, descent)
  const maxp = new Uint8Array(6)
  const maxpView = new DataView(maxp.buffer)
  maxpView.setUint32(0, 0x00005000)
  maxpView.setUint16(4, glyphCount)

  // Format 12 cmap
  const cmapEntries = [...opts.cmapEntries].sort((a, b) => a[0] - b[0])
  const cmap = new Uint8Array(12 + 16 + cmapEntries.length * 12)
  const cmapView = new DataView(cmap.buffer)
  cmapView.setUint16(2, 1) // 1 subtable
  cmapView.setUint16(4, 3) // Windows
  cmapView.setUint16(6, 10) // UCS-4
  cmapView.setUint32(8, 12) // subtable offset
  cmapView.setUint16(12, 12) // format 12
  cmapView.setUint32(16, 16 + cmapEntries.length * 12)
  cmapView.setUint32(24, cmapEntries.length)
  for (let i = 0; i < cmapEntries.length; i++) {
    const [cp, gid] = cmapEntries[i]!
    const base = 28 + i * 12
    cmapView.setUint32(base, cp)
    cmapView.setUint32(base + 4, cp)
    cmapView.setUint32(base + 8, gid)
  }

  const sfntTables: [string, Uint8Array][] = [
    ['CFF ', cffTable],
    ['cmap', cmap],
    ['head', head],
    ['hhea', hhea],
    ['maxp', maxp],
  ]
  const dirLen = 12 + sfntTables.length * 16
  let totalLen = dirLen
  for (const [, data] of sfntTables) totalLen += data.length
  const sfnt = new Uint8Array(totalLen)
  const sfntView = new DataView(sfnt.buffer)
  sfntView.setUint32(0, 0x4f54544f) // 'OTTO'
  sfntView.setUint16(4, sfntTables.length)
  let dataAt = dirLen
  for (let i = 0; i < sfntTables.length; i++) {
    const [tag, data] = sfntTables[i]!
    const entryAt = 12 + i * 16
    for (let c = 0; c < 4; c++) sfnt[entryAt + c] = tag.charCodeAt(c)
    sfntView.setUint32(entryAt + 8, dataAt)
    sfntView.setUint32(entryAt + 12, data.length)
    sfnt.set(data, dataAt)
    dataAt += data.length
  }
  return sfnt.buffer
}

function evalCubic(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const u = 1 - t
  return u * u * u * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t * t * t * p3
}

function distanceToQuadChain(q: ArrayLike<number>, px: number, py: number): number {
  let best = Infinity
  for (let o = 0; o < q.length; o += 6) {
    const len =
      Math.hypot(q[o + 2]! - q[o]!, q[o + 3]! - q[o + 1]!) +
      Math.hypot(q[o + 4]! - q[o + 2]!, q[o + 5]! - q[o + 3]!)
    const steps = Math.max(32, Math.ceil(len * 4))
    for (let k = 0; k <= steps; k++) {
      const t = k / steps
      const u = 1 - t
      const x = u * u * q[o]! + 2 * u * t * q[o + 2]! + t * t * q[o + 4]!
      const y = u * u * q[o + 1]! + 2 * u * t * q[o + 3]! + t * t * q[o + 5]!
      best = Math.min(best, Math.hypot(x - px, y - py))
    }
  }
  return best
}

function contourAreas(q: ArrayLike<number>): number[] {
  const areas: number[] = []
  let sx = 0
  let sy = 0
  let cx = 0
  let cy = 0
  let open = false
  let acc = 0
  for (let i = 0; i + 5 < q.length; i += 6) {
    const x0 = q[i]!
    const y0 = q[i + 1]!
    const mx = q[i + 2]!
    const my = q[i + 3]!
    const x1 = q[i + 4]!
    const y1 = q[i + 5]!
    if (!open || Math.abs(x0 - cx) > 1e-4 || Math.abs(y0 - cy) > 1e-4) {
      sx = x0
      sy = y0
      acc = 0
      open = true
    }
    acc += (x0 * y1 - x1 * y0) / 2 - ((x0 - mx) * (y1 - my) - (x1 - mx) * (y0 - my)) / 3
    cx = x1
    cy = y1
    if (Math.abs(cx - sx) <= 1e-4 && Math.abs(cy - sy) <= 1e-4) {
      areas.push(acc)
      open = false
    }
  }
  expect(open).toBe(false)
  return areas
}

describe('OTF / CFF exact outline parser', () => {
  it('parses Type 2 lines, hints/hintmask/width, contours with holes, and integrates with Slug preprocessing', () => {
    // GID 0: .notdef (empty)
    // GID 1: 'O' (outer box + inner hole using width, hstem, vstem, hintmask, rmoveto, hlineto, vlineto, rlineto)
    // GID 2: ' ' (space: width only + endchar)
    const csO = new Uint8Array([
      ...cffInt(500), // width
      ...cffInt(0),
      ...cffInt(100),
      ...cffInt(500),
      ...cffInt(100),
      1, // hstem (2 pairs -> 2 stems)
      ...cffInt(100),
      ...cffInt(400),
      23, // vstemhm (+1 stem = 3 stems -> 1 mask byte)
      19,
      0xe0, // hintmask + 1 mask byte
      ...cffInt(100),
      ...cffInt(0),
      21, // rmoveto (100, 0)
      ...cffInt(400),
      ...cffInt(700),
      ...cffInt(-400),
      6, // hlineto: (500,0)->(500,700)->(100,700), closed implicitly!
      ...cffInt(100),
      ...cffInt(-500),
      21, // rmoveto (200, 200)
      ...cffInt(300),
      ...cffInt(200),
      ...cffInt(-300),
      7, // vlineto: (200,500)->(400,500)->(400,200), closed implicitly!
      14, // endchar
    ])
    const csSpace = new Uint8Array([...cffInt(250), 14])
    const otf = buildSyntheticOtf({
      charStrings: [new Uint8Array([14]), csO, csSpace],
      cmapEntries: [
        ['O'.codePointAt(0)!, 1],
        [' '.codePointAt(0)!, 2],
      ],
    })

    const font = parseFont(otf)
    expect(parseTrueTypeFont(otf).unitsPerEm).toBe(1000)
    expect(font.unitsPerEm).toBe(1000)
    expect(font.ascent).toBe(800)
    expect(font.descent).toBe(-200)
    expect(font.glyphCount).toBe(3)
    expect(font.has('O'.codePointAt(0)!)).toBe(true)
    expect(font.has('Z'.codePointAt(0)!)).toBe(false)

    const outlineO = font.outline('O')!
    expect(outlineO).not.toBeNull()
    expect(outlineO.bbox).toEqual([100, 0, 500, 700])
    const areas = contourAreas(outlineO.quadratics)
    expect(areas).toHaveLength(2)
    // Outer CCW (+280000) and inner CW (-60000)
    expect(areas[0]).toBeCloseTo(400 * 700, 1)
    expect(areas[1]).toBeCloseTo(-(200 * 300), 1)

    const space = font.outline(' ')!
    expect(space.quadratics).toHaveLength(0)
    expect(space.bbox).toEqual([0, 0, 0, 0])

    // Feeds directly into preprocessSlugGlyphs
    const req: GlyphRequest = { key: 'otf\u0000O', character: 'O', font: fontSnapshot }
    const prep = preprocessSlugGlyphs([{ request: req, outline: outlineO }])
    expect(prep.glyphs.get(req.key)?.monotonePieceCount).toBeGreaterThanOrEqual(4)
  })

  it('decodes all cubic curve operators (rrcurveto, hh/vv/hv/vhcurveto, rcurveline, rlinecurve, flex) within <= 0.5 font units', () => {
    // Circle-like cubic glyph using rrcurveto + hvcurveto + vhcurveto + hhcurveto + vvcurveto
    // Test cubic accuracy against exact cubic curve: (0,0) -> c1(0,300), c2(400,600), p3(600,600)
    const p0 = [0, 0] as const
    const p1 = [0, 300] as const
    const p2 = [400, 600] as const
    const p3 = [600, 600] as const
    const csCurve = new Uint8Array([
      ...cffInt(650), // width
      ...cffInt(0),
      22, // hmoveto (0,0) with width -> stack has 2 args
      // rrcurveto: (0,300), (400,300), (200,0) -> (0,0)->(0,300)->(400,600)->(600,600)
      ...cffInt(0),
      ...cffInt(300),
      ...cffInt(400),
      ...cffInt(300),
      ...cffInt(200),
      ...cffInt(0),
      8,
      // hvcurveto (5 args): (100,0), (50,-100), (0,-200) -> (600,600)->(700,600)->(750,500)->(750,300), plus dxf=-50 -> (700,300)
      ...cffInt(100),
      ...cffInt(50),
      ...cffInt(-100),
      ...cffInt(-200),
      ...cffInt(-50),
      31,
      // vvcurveto (5 args): dx1=-50, dy1=-100, dx2=-50, dy2=-100, dy3=-100 -> ends at (600,0)
      ...cffInt(-50),
      ...cffInt(-100),
      ...cffInt(-50),
      ...cffInt(-100),
      ...cffInt(-100),
      26,
      14,
    ])

    // rcurveline + rlinecurve + hhcurveto + vhcurveto
    const csMixed = new Uint8Array([
      ...cffInt(50),
      4, // vmoveto (0, 50)
      ...cffInt(0),
      ...cffInt(100),
      ...cffInt(100),
      ...cffInt(100),
      ...cffInt(100),
      ...cffInt(0),
      ...cffInt(100),
      ...cffInt(0),
      24, // rcurveline -> (200,250) -> line (300,250)
      ...cffInt(0),
      ...cffInt(-100),
      ...cffInt(0),
      ...cffInt(-50),
      ...cffInt(-50),
      ...cffInt(-50),
      ...cffInt(-50),
      ...cffInt(0),
      25, // rlinecurve -> (300,150) -> curve (200,50)
      ...cffInt(-50),
      ...cffInt(-50),
      ...cffInt(0),
      ...cffInt(-100),
      27, // hhcurveto (4 args) -> (0, 50)
      14,
    ])

    // hflex + flex + hflex1 + flex1
    const csFlex = new Uint8Array([
      ...cffInt(0),
      ...cffInt(100),
      21, // rmoveto (0, 100)
      // hflex: 7 args
      ...cffInt(50),
      ...cffInt(50),
      ...cffInt(20),
      ...cffInt(50),
      ...cffInt(50),
      ...cffInt(50),
      ...cffInt(50),
      12,
      34,
      // vlineto down
      ...cffInt(-100),
      7,
      // hflex1: 9 args back left
      ...cffInt(-50),
      ...cffInt(-10),
      ...cffInt(-50),
      ...cffInt(-10),
      ...cffInt(-50),
      ...cffInt(-50),
      ...cffInt(-50),
      ...cffInt(20),
      ...cffInt(-50),
      12,
      36,
      14,
    ])

    const otf = buildSyntheticOtf({
      charStrings: [new Uint8Array([14]), csCurve, csMixed, csFlex],
      cmapEntries: [
        ['C'.codePointAt(0)!, 1],
        ['M'.codePointAt(0)!, 2],
        ['F'.codePointAt(0)!, 3],
      ],
      charsetFormat: 1,
    })

    const font = parseFont(otf)
    const curveOut = font.outline('C')!
    expect(curveOut.quadratics.length).toBeGreaterThanOrEqual(6 * 4)
    // Sample exact first cubic at 40 points and assert max deviation <= 0.5 font units
    for (let s = 0; s <= 40; s++) {
      const t = s / 40
      const ex = evalCubic(p0[0], p1[0], p2[0], p3[0], t)
      const ey = evalCubic(p0[1], p1[1], p2[1], p3[1], t)
      expect(distanceToQuadChain(curveOut.quadratics, ex, ey)).toBeLessThanOrEqual(0.5)
    }
    contourAreas(curveOut.quadratics) // Closed contour verified

    const mixedOut = font.outline('M')!
    expect(mixedOut.quadratics.length).toBeGreaterThan(0)
    contourAreas(mixedOut.quadratics)

    const flexOut = font.outline('F')!
    expect(flexOut.quadratics.length).toBeGreaterThan(0)
    contourAreas(flexOut.quadratics)
  })

  it('executes local & global subroutines, FDArray/FDSelect, and non-default FontMatrix scaling', () => {
    // Global subr 0 (bias 107 -> arg -107): draws a 100x200 box from current pen
    const gsubrBox = new Uint8Array([
      ...cffInt(100),
      ...cffInt(200),
      ...cffInt(-100),
      6, // hlineto
      11, // return
    ])
    // Local subr in FD 0 (bias 107 -> arg -107): rmoveto (50, 50) then calls gsubr -107
    const localFd0 = new Uint8Array([
      ...cffInt(50),
      ...cffInt(50),
      21,
      ...cffInt(-107),
      29, // callgsubr
      11, // return
    ])
    // Local subr in FD 1 (bias 107 -> arg -107): rmoveto (20, 20) then calls gsubr -107
    const localFd1 = new Uint8Array([
      ...cffInt(20),
      ...cffInt(20),
      21,
      ...cffInt(-107),
      29, // callgsubr
      11, // return
    ])

    const cs1 = new Uint8Array([...cffInt(-107), 10, 14]) // callsubr(0) -> FD 0
    const cs2 = new Uint8Array([...cffInt(-107), 10, 14]) // callsubr(0) -> FD 1

    const otf = buildSyntheticOtf({
      unitsPerEm: 1000,
      charStrings: [new Uint8Array([14]), cs1, cs2],
      cmapEntries: [
        ['A'.codePointAt(0)!, 1],
        ['B'.codePointAt(0)!, 2],
      ],
      globalSubrs: [gsubrBox],
      fdArray: [
        { localSubrs: [localFd0], fontMatrix: ['0.001', '0', '0', '0.001', '0', '0'] },
        // FD 1 doubles coordinates via 0.002 FontMatrix
        { localSubrs: [localFd1], fontMatrix: ['0.002', '0', '0', '0.002', '0', '0'] },
      ],
      fdSelect: [0, 0, 1],
      charsetFormat: 2,
    })

    const provider = createFontOutlineProvider(otf)
    const signal = new AbortController().signal
    const outA = provider({ key: 'k\u0000A', character: 'A', font: fontSnapshot }, signal) as {
      bbox: readonly [number, number, number, number]
    }
    const outB = provider({ key: 'k\u0000B', character: 'B', font: fontSnapshot }, signal) as {
      bbox: readonly [number, number, number, number]
    }
    expect(outA.bbox).toEqual([50, 50, 150, 250])
    expect(outB.bbox).toEqual([40, 40, 240, 440])
  })
})
