import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { precomputeVec4SlugGlyphBands, preprocessSlugGlyphs } from '../src/slug/preprocessCore.js'
import { parseTrueTypeFont } from '../src/slug/truetype.js'
import { marchingSquares, marchingSquaresFlat } from '../src/windfoil/trace/contours.js'
import {
  createTraceScratch,
  fitContoursView,
  traceCoverage,
  traceCoverageView,
} from '../src/windfoil/trace/outline.js'
import { buildMarchingSquaresWasm } from '../src/windfoil/trace/traceWasmBuilder.js'
import {
  createWorkerWasmTracer,
  decodeTraceWorkerWasm,
} from '../src/windfoil/trace/traceWorkerWasm.js'

/** Exact box-filtered coverage of axis-aligned rectangles: `[x0, y0, x1, y1, sign]`. */
function rectangleMask(
  width: number,
  height: number,
  rectangles: readonly (readonly [number, number, number, number, number])[],
): Float32Array {
  const mask = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let coverage = 0
      for (const [x0, y0, x1, y1, sign] of rectangles) {
        const w = Math.max(0, Math.min(x + 1, x1) - Math.max(x, x0))
        const h = Math.max(0, Math.min(y + 1, y1) - Math.max(y, y0))
        coverage += sign * w * h
      }
      mask[y * width + x] = coverage
    }
  }
  return mask
}

/** Box-filtered coverage of any shape, from `n` x `n` samples per texel. */
function sampledMask(
  width: number,
  height: number,
  inside: (x: number, y: number) => boolean,
  n = 32,
): Float32Array {
  const mask = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let hits = 0
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) if (inside(x + (i + 0.5) / n, y + (j + 0.5) / n)) hits++
      }
      mask[y * width + x] = hits / (n * n)
    }
  }
  return mask
}

/** Closed contours of a quadratic run: a piece that does not start where the last ended opens one. */
function contoursOf(q: Float32Array): Float32Array[] {
  const out: number[][] = []
  for (let o = 0; o < q.length; o += 6) {
    const last = out.at(-1)
    if (!last || last.at(-2) !== q[o] || last.at(-1) !== q[o + 1]) out.push([])
    out.at(-1)!.push(...q.subarray(o, o + 6))
  }
  return out.map((contour) => Float32Array.from(contour))
}

/** Signed area of a closed quadratic chain, Y up: negative for clockwise. */
function areaOf(q: ArrayLike<number>): number {
  let area = 0
  for (let o = 0; o < q.length; o += 6) {
    const [x0, y0, cx, cy, x1, y1] = [q[o]!, q[o + 1]!, q[o + 2]!, q[o + 3]!, q[o + 4]!, q[o + 5]!]
    area += (x0 * y1 - x1 * y0) / 2 - ((x0 - cx) * (y1 - cy) - (x1 - cx) * (y0 - cy)) / 3
  }
  return area
}

/** Distance from (px, py) to the nearest point of the quadratic run, sampled finely. */
function distanceTo(q: Float32Array, px: number, py: number): number {
  let best = Infinity
  for (let o = 0; o < q.length; o += 6) {
    const len =
      Math.hypot(q[o + 2]! - q[o]!, q[o + 3]! - q[o + 1]!) +
      Math.hypot(q[o + 4]! - q[o + 2]!, q[o + 5]! - q[o + 3]!)
    const steps = Math.max(64, Math.ceil(len * 16))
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

describe('outline tracer core', () => {
  it('keeps row-major contour starts through holes and diagonal saddle cells', () => {
    const alpha = Uint8Array.from('1110101011100001', (bit) => Number(bit) * 255)
    const contours = marchingSquares(
      { alpha, width: 4, height: 4, originX: 0, baselineY: 4 },
      createTraceScratch(),
    )
    expect(contours).toEqual([
      [0, 0.5, 0.5, 0, 2.5, 0, 3, 0.5, 3, 2.5, 2.5, 3, 0.5, 3, 0, 2.5],
      [1.5, 1, 1, 1.5, 1.5, 2, 2, 1.5],
      [3, 3.5, 3.5, 3, 4, 3.5, 3.5, 4],
    ])
  })

  it('traces a square with a square hole as two contours of opposite winding and the exact area', () => {
    const width = 128
    const height = 128
    // Off-grid edges exercise the area-exact crossings.
    const alpha = rectangleMask(width, height, [
      [10.3, 12.6, 110.8, 113.1, 1],
      [40.45, 41.7, 80.25, 81.9, -1],
    ])
    const { quadratics, bbox } = traceCoverage(
      { alpha, width, height, originX: 10, baselineY: 120 },
      0.25,
    )
    const contours = contoursOf(quadratics)
    expect(contours).toHaveLength(2)
    const areas = contours.map(areaOf).sort((a, b) => a - b)
    // TrueType winding with Y up: the outer contour runs clockwise, the hole counter-clockwise.
    expect(areas[0]).toBeLessThan(0)
    expect(areas[1]).toBeGreaterThan(0)
    const exact = 100.5 * 100.5 - 39.8 * 40.2
    expect(Math.abs(Math.abs(areas[0]! + areas[1]!) - exact) / exact).toBeLessThan(0.005)
    // Glyph frame: x from the pen, y up from the baseline.
    expect(bbox[0]).toBeCloseTo(0.3, 1)
    expect(bbox[2]).toBeCloseTo(100.8, 1)
    expect(bbox[1]).toBeCloseTo(120 - 113.1, 1)
    expect(bbox[3]).toBeCloseTo(120 - 12.6, 1)
  })

  it('keeps a one-pixel 45° hairline as one stroke through its saddle cells', () => {
    const width = 64
    const height = 64
    // A strip one pixel wide (perpendicular) along y = x, from (8, 8) to (56, 56).
    const alpha = sampledMask(width, height, (x, y) => {
      const along = (x + y) / Math.SQRT2
      const across = (x - y) / Math.SQRT2
      return Math.abs(across) <= 0.5 && along >= 8 * Math.SQRT2 && along <= 56 * Math.SQRT2
    })
    const scratch = createTraceScratch()
    expect(
      marchingSquares({ alpha, width, height, originX: 0, baselineY: 0 }, scratch),
    ).toHaveLength(1)
    const { quadratics } = traceCoverage(
      { alpha, width, height, originX: 0, baselineY: 0 },
      0.25,
      scratch,
    )
    const contours = contoursOf(quadratics)
    expect(contours).toHaveLength(1)
    // Y up: clockwise, as an outer contour.
    expect(areaOf(contours[0]!)).toBeLessThan(0)
    expect(Math.abs(areaOf(contours[0]!))).toBeGreaterThan(0.8 * 48 * Math.SQRT2)
  })

  it('keeps the vertex of an acute wedge within a bounded distance', () => {
    const width = 160
    const height = 96
    // A 30° wedge with its vertex at (20.4, 48.3), opening to the right.
    const half = (15 * Math.PI) / 180
    const [vx, vy] = [20.4, 48.3]
    const alpha = sampledMask(width, height, (x, y) => {
      const dx = x - vx
      const dy = y - vy
      return dx > 0 && dx < 120 && Math.abs(dy) <= dx * Math.tan(half)
    })
    const { quadratics } = traceCoverage({ alpha, width, height, originX: 0, baselineY: 0 }, 0.25)
    expect(contoursOf(quadratics)).toHaveLength(1)
    // The vertex in the glyph frame (Y up): the fit rebuilds most of what the 0.5 contour of
    // a box-filtered vertex loses.
    expect(distanceTo(quadratics, vx, -vy)).toBeLessThan(1)
    // Away from the vertex the sides stay within the tolerance and the raster's round-off.
    const sx = vx + 80
    const sy = vy + 80 * Math.tan(half)
    expect(distanceTo(quadratics, sx, -sy)).toBeLessThan(0.3)
  })

  it('keeps the traced polyline as straight pieces where the fit collapses', () => {
    // Two faint texels side by side: the fitted chain encloses nothing, the 0.5 contour does.
    const alpha = new Float32Array(8 * 8)
    alpha[3 * 8 + 3] = 0.6
    alpha[3 * 8 + 4] = 0.6
    const { quadratics } = traceCoverage(
      { alpha, width: 8, height: 8, originX: 0, baselineY: 0 },
      0.25,
    )
    expect(contoursOf(quadratics)).toHaveLength(1)
    expect(quadratics).toHaveLength(6 * 6)
    for (let o = 0; o < quadratics.length; o += 6) {
      expect(quadratics[o + 2]).toBeCloseTo((quadratics[o]! + quadratics[o + 4]!) / 2, 6)
      expect(quadratics[o + 3]).toBeCloseTo((quadratics[o + 1]! + quadratics[o + 5]!) / 2, 6)
    }
    expect(areaOf(quadratics)).toBeCloseTo(-0.22, 3)
  })

  it('returns no curves and a zero box for a blank mask, bytes or floats', () => {
    for (const alpha of [new Uint8ClampedArray(32 * 16), new Float32Array(32 * 16).fill(0.49)]) {
      const traced = traceCoverage(
        { alpha, width: 32, height: 16, originX: 4, baselineY: 12 },
        0.25,
      )
      expect(traced.quadratics).toHaveLength(0)
      expect(traced.bbox).toEqual([0, 0, 0, 0])
    }
  })

  it('reads canvas RGBA alpha in place and closes ink that touches the mask edge', () => {
    const width = 24
    const height = 20
    const rgba = new Uint8ClampedArray(width * height * 4)
    // Full coverage from the left edge to x = 12, rows 0..20: ink on three edges of the mask.
    for (let y = 0; y < height; y++)
      for (let x = 0; x < 12; x++) rgba[(y * width + x) * 4 + 3] = 255
    const { quadratics, bbox } = traceCoverage(
      { alpha: rgba, width, height, stride: 4, offset: 3, originX: 0, baselineY: height },
      0.25,
    )
    expect(contoursOf(quadratics)).toHaveLength(1)
    expect(Math.abs(areaOf(quadratics))).toBeCloseTo(12 * 20, 0)
    for (const [index, value] of [0, 0, 12, 20].entries()) expect(bbox[index]).toBeCloseTo(value, 6)
  })

  it('traces a sub-tile inside a larger sheet via rowStride identically to an isolated mask', () => {
    const tileW = 28
    const tileH = 24
    const sheetW = 96
    const sheetH = 64
    const tileX = 31
    const tileY = 19
    const solo = new Uint8ClampedArray(tileW * tileH * 4)
    const sheet = new Uint8ClampedArray(sheetW * sheetH * 4).fill(200)
    for (let y = 0; y < tileH; y++) {
      for (let x = 0; x < tileW; x++) {
        const a = x >= 6 && x < 20 && y >= 4 && y < 18 ? (x === 6 ? 140 : 255) : 0
        solo[(y * tileW + x) * 4 + 3] = a
        sheet[((tileY + y) * sheetW + (tileX + x)) * 4 + 3] = a
      }
    }
    const standalone = traceCoverage(
      { alpha: solo, width: tileW, height: tileH, stride: 4, offset: 3, originX: 4, baselineY: 20 },
      0.25,
    )
    const embedded = traceCoverage(
      {
        alpha: sheet,
        width: tileW,
        height: tileH,
        stride: 4,
        offset: (tileY * sheetW + tileX) * 4 + 3,
        rowStride: sheetW * 4,
        originX: 4,
        baselineY: 20,
      },
      0.25,
    )
    expect(embedded.bbox).toEqual(standalone.bbox)
    expect(embedded.quadratics).toEqual(standalone.quadratics)
  })

  it('emits one quadratic per straight side even on long subpixel-angled stems', () => {
    const width = 256
    const height = 256
    const angle = 0.05
    const cos = Math.cos(angle)
    const sin = Math.sin(angle)
    const alpha = sampledMask(
      width,
      height,
      (x, y) => {
        const dx = x - 128
        const dy = y - 128
        const rx = dx * cos + dy * sin
        const ry = -dx * sin + dy * cos
        return Math.abs(rx) <= 15 && Math.abs(ry) <= 100
      },
      16,
    )
    const { quadratics } = traceCoverage({ alpha, width, height, originX: 0, baselineY: 256 }, 0.25)
    expect(contoursOf(quadratics)).toHaveLength(1)
    expect(quadratics.length / 6).toBe(4)
    expect(Math.abs(Math.abs(areaOf(quadratics)) - 30 * 200) / (30 * 200)).toBeLessThan(0.01)
  })

  it('closes cornerless oval loops cleanly across the periodic seam with accurate area', () => {
    const width = 256
    const height = 256
    const alpha = new Uint8ClampedArray(width * height)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dx = (x + 0.5 - 128) / 50
        const dy = (y + 0.5 - 128) / 95
        const d = (Math.hypot(dx, dy) - 1) * 50
        alpha[y * width + x] = Math.round(Math.max(0, Math.min(1, 0.5 - d)) * 255)
      }
    }
    const { quadratics } = traceCoverage({ alpha, width, height, originX: 0, baselineY: 256 }, 0.25)
    const contours = contoursOf(quadratics)
    expect(contours).toHaveLength(1)
    const q = contours[0]!
    expect(q.length / 6).toBeGreaterThanOrEqual(4)
    expect(q.length / 6).toBeLessThanOrEqual(10)
    expect(q[0]).toBeCloseTo(q[q.length - 2]!, 4)
    expect(q[1]).toBeCloseTo(q[q.length - 1]!, 4)
    const exactArea = Math.PI * 50 * 95
    expect(Math.abs(-areaOf(q) - exactArea) / exactArea).toBeLessThan(0.01)
  })

  it('keeps straight and obtuse-corner glyphs compact (H, X, N) and curved glyphs smooth (O, S, g)', () => {
    const ttfPath = resolve(process.cwd(), 'tests/fixtures/fonts/latin.ttf')
    const bytes = readFileSync(ttfPath)
    const font = parseTrueTypeFont(
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    )

    const rasterizeOutline = (character: string, size = 256, margin = 8) => {
      const outline = font.outline(character)!
      const scale = size / outline.unitsPerEm
      const [bx0, by0, bx1, by1] = outline.bbox
      const x0 = Math.floor(bx0 * scale) - margin
      const y0 = Math.floor(by0 * scale) - margin
      const x1 = Math.ceil(bx1 * scale) + margin
      const y1 = Math.ceil(by1 * scale) + margin
      const width = x1 - x0
      const height = y1 - y0
      const rgba = new Uint8ClampedArray(width * height * 4)
      const q = outline.quadratics
      const segs: number[] = []
      const originX = -x0
      const baselineY = y1
      for (let i = 0; i < q.length; i += 6) {
        const p0x = originX + q[i]! * scale
        const p0y = baselineY - q[i + 1]! * scale
        const cx = originX + q[i + 2]! * scale
        const cy = baselineY - q[i + 3]! * scale
        const p1x = originX + q[i + 4]! * scale
        const p1y = baselineY - q[i + 5]! * scale
        let px = p0x
        let py = p0y
        for (let s = 1; s <= 8; s++) {
          const t = s / 8
          const u = 1 - t
          const nx = u * u * p0x + 2 * u * t * cx + t * t * p1x
          const ny = u * u * p0y + 2 * u * t * cy + t * t * p1y
          if (py !== ny) segs.push(px, py, nx, ny)
          px = nx
          py = ny
        }
      }
      for (let py = 0; py < height; py++) {
        const counts = new Uint8Array(width)
        for (let sy = 0; sy < 4; sy++) {
          const y = py + (sy + 0.5) / 4
          const xs: number[] = []
          for (let k = 0; k < segs.length; k += 4) {
            const y0s = segs[k + 1]!
            const y1s = segs[k + 3]!
            if ((y0s <= y && y1s > y) || (y1s <= y && y0s > y)) {
              xs.push(
                segs[k]! + ((y - y0s) * (segs[k + 2]! - segs[k]!)) / (y1s - y0s),
                y1s > y0s ? 1 : -1,
              )
            }
          }
          const n = xs.length / 2
          for (let a = 0; a < n; a++) {
            for (let b = a + 1; b < n; b++) {
              if (xs[b * 2]! < xs[a * 2]!) {
                const tx = xs[a * 2]!
                const tw = xs[a * 2 + 1]!
                xs[a * 2] = xs[b * 2]!
                xs[a * 2 + 1] = xs[b * 2 + 1]!
                xs[b * 2] = tx
                xs[b * 2 + 1] = tw
              }
            }
          }
          let wind = 0
          let idx = 0
          for (let px = 0; px < width; px++) {
            for (let sx = 0; sx < 4; sx++) {
              const x = px + (sx + 0.5) / 4
              while (idx < n && xs[idx * 2]! <= x) {
                wind += xs[idx * 2 + 1]!
                idx++
              }
              if (wind !== 0) counts[px]!++
            }
          }
        }
        for (let px = 0; px < width; px++) {
          rgba[(py * width + px) * 4 + 3] = Math.round((counts[px]! / 16) * 255)
        }
      }
      return {
        mask: { alpha: rgba, width, height, stride: 4, offset: 3, originX, baselineY },
        gtArea: areaOf(q) * scale * scale,
      }
    }

    const scratch = createTraceScratch()
    const expectations: readonly [string, number, number][] = [
      ['H', 1, 12],
      ['X', 1, 12],
      ['N', 1, 18],
      ['O', 2, 22],
      ['S', 1, 30],
      ['g', 2, 32],
    ]
    for (const [ch, expectedContours, maxQuads] of expectations) {
      const { mask, gtArea } = rasterizeOutline(ch)
      const { quadratics } = traceCoverage(mask, 0.25, scratch)
      const contours = contoursOf(quadratics)
      expect(contours, `${ch} contours`).toHaveLength(expectedContours)
      expect(quadratics.length / 6, `${ch} quadratic count`).toBeLessThanOrEqual(maxQuads)
      const tracedArea = areaOf(quadratics)
      expect(Math.abs(tracedArea - gtArea) / Math.abs(gtArea), `${ch} area`).toBeLessThan(0.005)
      for (const contour of contours) {
        expect(contour[0]).toBeCloseTo(contour[contour.length - 2]!, 4)
        expect(contour[1]).toBeCloseTo(contour[contour.length - 1]!, 4)
      }
    }
  })

  it('returns a zero-copy scratch view from traceCoverageView matching traceCoverage', () => {
    const width = 40
    const height = 40
    const alpha = rectangleMask(width, height, [[8.2, 9.4, 31.7, 29.5, 1]])
    const scratch = createTraceScratch()
    const owned = traceCoverage({ alpha, width, height, originX: 4, baselineY: 36 }, 0.25)
    const view = traceCoverageView(
      { alpha, width, height, originX: 4, baselineY: 36 },
      0.25,
      scratch,
    )

    expect(view.bbox).toEqual(owned.bbox)
    expect(view.quadratics).toEqual(owned.quadratics)
    expect(view.quadratics.buffer).toBe(scratch.result.buffer)
    expect(owned.quadratics.buffer).not.toBe(scratch.result.buffer)

    // Subsequent call with empty mask overwrites view length to 0 without affecting `owned`.
    const empty = traceCoverageView(
      { alpha: new Float32Array(width * height), width, height, originX: 0, baselineY: 0 },
      0.25,
      scratch,
    )
    expect(empty.quadratics).toHaveLength(0)
    expect(empty.bbox).toEqual([0, 0, 0, 0])
    expect(owned.quadratics.length).toBeGreaterThan(0)
  })

  it('matches contours across wide RGBA, packed byte, and float masks at word boundaries', () => {
    // Non-multiple-of-4 width >= 64 exercises 4-pixel word steps, cross-word shift > 28, and tail.
    const width = 67
    const height = 38
    const floatMask = sampledMask(
      width,
      height,
      (x, y) => {
        const dx = (x - 33.5) / 24
        const dy = (y - 19) / 13
        const outer = dx * dx + dy * dy <= 1
        const inner = Math.abs(x - 33.5) <= 6 && Math.abs(y - 19) <= 4
        return outer && !inner
      },
      8,
    )
    const byteMask = new Uint8Array(width * height)
    const rgbaMask = new Uint8ClampedArray(width * height * 4)
    for (let i = 0; i < floatMask.length; i++) {
      const byte = Math.round(floatMask[i]! * 255)
      byteMask[i] = byte
      rgbaMask[i * 4 + 3] = byte
    }

    const scratchA = createTraceScratch()
    const scratchB = createTraceScratch()
    const scratchC = createTraceScratch()
    const fromBytes = marchingSquares(
      { alpha: byteMask, width, height, originX: 0, baselineY: height },
      scratchA,
    )
    const fromRgba = marchingSquares(
      { alpha: rgbaMask, width, height, stride: 4, offset: 3, originX: 0, baselineY: height },
      scratchB,
    )
    expect(fromRgba).toEqual(fromBytes)

    // Unaligned byte offset falls back to scalar byte loop and must produce identical contours.
    const paddedBytes = new Uint8Array(width * height + 1)
    paddedBytes.set(byteMask, 1)
    const fromUnaligned = marchingSquares(
      {
        alpha: paddedBytes.subarray(1),
        width,
        height,
        originX: 0,
        baselineY: height,
      },
      scratchC,
    )
    expect(fromUnaligned).toEqual(fromBytes)
  })

  it('precomputes vec4 Slug bands from traced TrueType outlines with exact preprocessSlugGlyphs parity', () => {
    const ttfPath = resolve(process.cwd(), 'tests/fixtures/fonts/latin.ttf')
    const bytes = readFileSync(ttfPath)
    const ttf = parseTrueTypeFont(
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    )
    const scratch = createTraceScratch()
    const fakeFont = {
      key: 'latin',
      canvasFont: '16px Latin',
      family: 'Latin',
      weight: '400',
      style: 'normal',
      stretch: 'normal',
      variant: 'normal',
      kerning: 'auto',
      featureSettings: 'normal',
      variationSettings: 'normal',
      opticalSizing: 'auto',
      size: 16,
    } as const

    for (const ch of ['H', 'O', 'S', 'g']) {
      const outline = ttf.outline(ch)!
      const traced = traceCoverageView(
        {
          alpha: new Uint8Array(64 * 64),
          width: 64,
          height: 64,
          originX: 0,
          baselineY: 64,
        },
        0.25,
        scratch,
      )
      expect(traced.quadratics.length).toBe(0)
      const q = new Float32Array(outline.quadratics)
      const pre = precomputeVec4SlugGlyphBands(q, outline.bbox, 1.5)
      const direct = preprocessSlugGlyphs(
        [
          {
            request: { key: `latin\u0000${ch}`, character: ch, font: fakeFont },
            outline: { ...outline, quadratics: q },
          },
        ],
        { targetPiecesPerBand: 1.5 },
      )
      const header = direct.glyphs.get(`latin\u0000${ch}`)!
      expect(pre[1]).toEqual(direct.curves)
      expect(pre[2]).toEqual(direct.rows)
      expect(pre[3]).toBe(header.bandCount)
      expect(pre[4]).toBe(header.bandH)
      expect(pre[5]).toBe(header.invH)
      expect(pre[6]).toBe(header.monotonePieceCount)
      expect(pre[7]).toBe(direct.stats.bandCount)
      expect(pre[8]).toBe(direct.stats.bandedPieces)
    }
  })

  it('matches WASM marching-squares contours and fitContoursView bit-for-bit across packed multi-tile sheets', () => {
    const wasm = createWorkerWasmTracer()!
    expect(wasm).not.toBeNull()

    const sheetW = 160
    const sheetH = 120
    const rowStride = sheetW * 4
    const rgba = new Uint8ClampedArray(sheetH * rowStride)
    // Tile 0 (odd width 73x61): box with hole + diagonal edge
    for (let y = 6; y < 56; y++) {
      for (let x = 8; x < 64; x++) {
        const inHole = x >= 24 && x <= 44 && y >= 18 && y <= 38
        const diagCut = x + y > 105
        if (!inHole && !diagCut) rgba[(y * sheetW + x) * 4 + 3] = x === 8 || y === 6 ? 180 : 255
      }
    }
    // Tile 1 (width 67x53 at x=80, y=4): 45° saddle hairline + oval
    for (let y = 8; y < 48; y++) {
      for (let x = 86; x < 142; x++) {
        const lx = x - 80
        const ly = y - 4
        const r = Math.hypot((lx - 34) / 14, (ly - 24) / 12)
        if ((Math.abs(lx - ly) <= 1 && lx >= 4 && lx <= 18) || (r <= 1 && r >= 0.45)) {
          rgba[(y * sheetW + x) * 4 + 3] = Math.min(255, Math.round((1 - Math.abs(r - 0.72)) * 255))
        }
      }
    }
    // Tile 2 (empty 20x20 at x=80, y=70)
    const tiles = [
      { x: 2, y: 2, w: 73, h: 61, ox: 4, by: 56 },
      { x: 80, y: 4, w: 67, h: 53, ox: 4, by: 48 },
      { x: 80, y: 70, w: 20, h: 20, ox: 2, by: 16 },
    ] as const

    expect(wasm.loadSheet(rgba)).toBe(true)
    const jsScratch = createTraceScratch()
    const wasmScratch = createTraceScratch()
    for (const tile of tiles) {
      const off = tile.y * rowStride + tile.x * 4 + 3
      const jsCount = marchingSquaresFlat(
        {
          alpha: rgba,
          width: tile.w,
          height: tile.h,
          stride: 4,
          offset: off,
          rowStride,
          originX: tile.ox,
          baselineY: tile.by,
        },
        jsScratch,
      )
      const wRes = wasm.traceTile(off, tile.w, tile.h, rowStride)!
      expect(wRes).not.toBeNull()
      expect(wRes.count).toBe(jsCount)
      for (let c = 0; c < jsCount; c++) {
        const jsS = jsScratch.polyStarts[c * 2]!
        const jsE = jsScratch.polyStarts[c * 2 + 1]!
        const wS = wRes.polyStarts[c * 2]!
        const wE = wRes.polyStarts[c * 2 + 1]!
        expect(wE - wS).toBe(jsE - jsS)
        expect(Array.from(wRes.poly.subarray(wS, wE))).toEqual(
          Array.from(jsScratch.poly.subarray(jsS, jsE)),
        )
      }
      const jsTraced = traceCoverageView(
        {
          alpha: rgba,
          width: tile.w,
          height: tile.h,
          stride: 4,
          offset: off,
          rowStride,
          originX: tile.ox,
          baselineY: tile.by,
        },
        0.25,
        jsScratch,
      )
      const wTraced = fitContoursView(
        wRes.count,
        wRes.poly,
        wRes.polyStarts,
        tile.ox,
        tile.by,
        0.25,
        wasmScratch,
      )
      expect(wTraced.bbox).toEqual(jsTraced.bbox)
      expect(wTraced.quadratics).toEqual(jsTraced.quadratics)

      const wFit = wasm.traceAndFitTile(off, tile.w, tile.h, rowStride, tile.ox, tile.by, 0.25)
      expect(wFit).not.toBeNull()
      expect(wFit!.quadratics.length).toBe(jsTraced.quadratics.length)
      for (let k = 0; k < 4; k++) {
        expect(wFit!.bbox[k]).toBeCloseTo(jsTraced.bbox[k]!, 5)
      }
      for (let k = 0; k < jsTraced.quadratics.length; k++) {
        expect(wFit!.quadratics[k]).toBeCloseTo(jsTraced.quadratics[k]!, 4)
      }
    }
  })

  it('matches JS traceCoverageView on larger cornered and holed shapes in traceAndFitTile', () => {
    const tracer = createWorkerWasmTracer()!
    expect(tracer).not.toBeNull()
    const w = 128
    const h = 128
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let y = 10; y < 118; y++) {
      for (let x = 10; x < 118; x++) {
        const stem = x >= 18 && x <= 38 && y >= 18 && y <= 110
        const diag = Math.abs(y - (20 + (x - 36) * 1.1)) <= 12 && x >= 36 && x <= 106
        const lobe = Math.hypot((x - 78) / 28, (y - 78) / 26) <= 1
        const hole = Math.hypot((x - 78) / 11, (y - 78) / 10) <= 1
        if ((stem || diag || lobe) && !hole) {
          rgba[(y * w + x) * 4 + 3] = 255
        }
      }
    }
    expect(tracer.loadSheet(rgba)).toBe(true)
    const jsScratch = createTraceScratch()
    const jsTraced = traceCoverageView(
      {
        alpha: rgba,
        width: w,
        height: h,
        stride: 4,
        offset: 3,
        rowStride: w * 4,
        originX: 12,
        baselineY: 112,
      },
      0.25,
      jsScratch,
    )
    const wFit = tracer.traceAndFitTile(3, w, h, w * 4, 12, 112, 0.25)!
    expect(wFit).not.toBeNull()
    expect(wFit.quadratics.length).toBe(jsTraced.quadratics.length)
    for (let k = 0; k < 4; k++) expect(wFit.bbox[k]).toBeCloseTo(jsTraced.bbox[k]!, 5)
    for (let k = 0; k < jsTraced.quadratics.length; k++) {
      expect(wFit.quadratics[k]).toBeCloseTo(jsTraced.quadratics[k]!, 4)
    }
  })

  it('matches traceWasmBuilder output byte-for-byte in embedded base64 WASM', () => {
    const decoded = decodeTraceWorkerWasm()
    const built = buildMarchingSquaresWasm()
    expect(decoded.length).toBe(built.length)
    expect(decoded).toEqual(built)
  })

  it('falls back to null gracefully when WebAssembly compilation is unavailable', async () => {
    vi.stubGlobal('WebAssembly', {
      Module: () => {
        throw new Error('CSP wasm-unsafe-eval blocked')
      },
    })
    vi.resetModules()
    const mod = await import('../src/windfoil/trace/traceWorkerWasm.js')
    expect(mod.createWorkerWasmTracer()).toBeNull()
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

describe('Wave 6 trace module hardening', () => {
  it('clears the cached loadOutlineMod promise after a transient dynamic import failure', async () => {
    vi.resetModules()
    let fail = true
    vi.doMock('../src/windfoil/trace/outline.js', async (importOriginal) => {
      if (fail) {
        await Promise.resolve()
        throw new Error('transient outline chunk failure')
      }
      return importOriginal()
    })
    const { installFakeFonts, installFakeGlyphCanvas } =
      await import('./helpers/fake-glyph-canvas.js')
    const fonts = installFakeFonts()
    installFakeGlyphCanvas({
      A: { boxes: [[0.1, 0, 0.8, 0.7]], advance: 0.9 },
    })
    try {
      const { createTracedOutlineProvider } = await import('../src/windfoil/tracedOutlines.js')
      const { provider } = createTracedOutlineProvider(document, { size: 64, worker: false })
      const req = {
        key: 'face\u0000A',
        character: 'A',
        font: {
          key: 'face',
          canvasFont: '64px Test',
          family: 'Test',
          weight: '400',
          style: 'normal',
          stretch: 'normal',
          variant: 'normal',
          kerning: 'none' as const,
          featureSettings: 'normal',
          variationSettings: 'normal',
          opticalSizing: 'auto' as const,
          size: 32,
        },
      }
      await expect(provider(req, new AbortController().signal)).rejects.toMatchObject({
        cause: { message: 'transient outline chunk failure' },
      })

      fail = false
      const recovered = await provider(req, new AbortController().signal)
      expect(recovered?.quadratics.length).toBeGreaterThan(0)
    } finally {
      vi.doUnmock('../src/windfoil/trace/outline.js')
      fonts.restore()
    }
  })
})
