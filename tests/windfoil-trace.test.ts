import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

import { parseTrueTypeFont } from '../src/slug/truetype.js'
import { marchingSquares } from '../src/windfoil/trace/contours.js'
import { createTraceScratch, traceCoverage } from '../src/windfoil/trace/outline.js'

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
})
