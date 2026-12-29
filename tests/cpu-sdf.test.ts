import { describe, expect, it, vi } from 'vitest'

import {
  encodeSdfFromAlpha,
  encodeSdfFromRgba,
  encodeSdfFromRgbaSlices,
  prewarmCpuSdfWasm,
} from '../src/atlas/cpuSdf.js'
import { encodeSdfWasm, encodeSdfWasmSlices } from '../src/atlas/cpuSdfWasm.js'
import { refineContour } from '../src/atlas/shapeRaster.js'

function at(values: Uint8Array, index: number): number {
  const value = values[index]
  if (value === undefined) throw new RangeError(`Missing test value at index ${index}`)
  return value
}

// Independent reference: compare every pixel with every possible seed instead
// of using separable row/column transforms or a lower envelope.
function bruteForceSdf(
  alpha: Uint8Array,
  width: number,
  height: number,
  range: number,
): Uint8Array {
  const result = new Uint8Array(alpha.length)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let inside = Math.fround(1e20)
      let outside = Math.fround(1e20)
      for (let sy = 0; sy < height; sy++) {
        for (let sx = 0; sx < width; sx++) {
          const coverage = alpha[sy * width + sx]!
          const offset = 0.5 - coverage / 255
          // The encoder stores seed costs and each axis result as f32.
          const distance = (cost: number): number =>
            Math.fround(Math.fround((x - sx) ** 2 + Math.fround(cost)) + (y - sy) ** 2)
          if (coverage > 0) {
            inside = Math.min(inside, distance(offset > 0 ? offset ** 2 : 0))
          }
          if (coverage < 255) {
            outside = Math.min(outside, distance(offset < 0 ? offset ** 2 : 0))
          }
        }
      }
      const normalized = 0.5 + (Math.sqrt(outside) - Math.sqrt(inside)) * (1 / range)
      result[y * width + x] = Math.round(Math.max(0, Math.min(1, normalized)) * 255)
    }
  }
  return result
}

describe('encodeSdfFromAlpha', () => {
  it('matches weighted Euclidean distances for fractional and binary masks', () => {
    let seed = 7127
    const random = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed / 2 ** 32
    }
    for (const [width, height] of [
      [9, 1],
      [1, 9],
      [7, 5],
      [4, 8],
    ] as const) {
      for (const range of [0.25, 2, 12, 1e12]) {
        for (const binary of [false, true]) {
          const alpha = Uint8Array.from({ length: width * height }, () =>
            binary ? (random() < 0.5 ? 0 : 255) : Math.floor(random() * 256),
          )
          expect(encodeSdfFromAlpha(alpha, width, height, range)).toEqual(
            bruteForceSdf(alpha, width, height, range),
          )
        }
      }
    }
  })

  it('matches the reference through the narrow-range cutoff with unaligned RGBA views and tails', () => {
    const samples = [0, 1, 64, 127, 128, 191, 254, 255]
    for (const length of [17, 18, 19, 20]) {
      const alpha = Uint8Array.from({ length }, (_, i) => samples[i % samples.length]!)
      const rgba = new Uint8ClampedArray(length * 4 + 1).subarray(1).fill(255)
      alpha.forEach((coverage, i) => {
        rgba[i * 4 + 3] = coverage
      })
      for (const range of [0.25, 2, 2.001, 0.75, 2]) {
        const expected = bruteForceSdf(alpha, length, 1, range)
        expect(encodeSdfFromAlpha(alpha, length, 1, range)).toEqual(expected)
        expect(encodeSdfFromRgba(rgba, length, 1, range)).toEqual(expected)
      }
    }
  })

  it('preserves distances across growing, separated row bands and a one-row gap', () => {
    const width = 4
    const height = 83
    const alpha = new Uint8Array(width * height)
    for (let y = 0; y < height; y++) {
      if (y < 3 || (y >= 12 && y < 32) || (y >= 41 && y !== 55)) {
        alpha[y * width + (y % width)] = y % 3 === 0 ? 255 : 119
      }
    }
    for (const range of [4, 5.25, 12, 1e12]) {
      expect(encodeSdfFromAlpha(alpha, width, height, range)).toEqual(
        bruteForceSdf(alpha, width, height, range),
      )
    }
  })

  it('chooses the cheaper fractional seed at equal horizontal distances', () => {
    const alpha = new Uint8Array([64, 0, 127])
    expect(encodeSdfFromAlpha(alpha, 3, 1, 4)).toEqual(bruteForceSdf(alpha, 3, 1, 4))
    alpha.reverse()
    expect(encodeSdfFromAlpha(alpha, 3, 1, 4)).toEqual(bruteForceSdf(alpha, 3, 1, 4))
  })

  it('preserves every alpha seed cost along both axes and leaves its input intact', () => {
    const alpha = Uint8Array.from({ length: 256 }, (_, index) => index)
    const original = alpha.slice()
    for (const [width, height] of [
      [256, 1],
      [1, 256],
      [16, 16],
    ] as const) {
      for (const range of [0.25, 4, 12, 1e12]) {
        expect(encodeSdfFromAlpha(alpha, width, height, range)).toEqual(
          bruteForceSdf(alpha, width, height, range),
        )
      }
    }
    expect(alpha).toEqual(original)
  })

  it('handles long empty and solid runs, distant seeds and rectangular grids', () => {
    for (const [width, height] of [
      [73, 3],
      [3, 73],
      [19, 17],
    ] as const) {
      for (const background of [0, 255]) {
        const alpha = new Uint8Array(width * height).fill(background)
        alpha[0] = 255 - background
        alpha[Math.floor(alpha.length / 2)] = 127
        alpha[alpha.length - 1] = 128
        for (const range of [2, 128, 1e12]) {
          expect(encodeSdfFromAlpha(alpha, width, height, range)).toEqual(
            bruteForceSdf(alpha, width, height, range),
          )
        }
      }
    }
  })

  it('preserves finite missing-seed distances even for very large ranges', () => {
    for (const coverage of [0, 255]) {
      const alpha = new Uint8Array(12).fill(coverage)
      expect(encodeSdfFromAlpha(alpha, 4, 3, 1e12)).toEqual(bruteForceSdf(alpha, 4, 3, 1e12))
    }
  })

  it('validates the pixel type, dimensions, length, and distance range', () => {
    expect(() =>
      encodeSdfFromAlpha(new Uint16Array([0]) as unknown as Uint8Array, 1, 1, 1),
    ).toThrow(TypeError)

    expect(() => encodeSdfFromAlpha(new Uint8Array(0), 0, 1, 1)).toThrow(
      /width must be a positive integer/,
    )
    expect(() => encodeSdfFromAlpha(new Uint8Array(1), 1.5, 1, 1)).toThrow(
      /width must be a positive integer/,
    )
    expect(() => encodeSdfFromAlpha(new Uint8Array(0), 1, -1, 1)).toThrow(
      /height must be a positive integer/,
    )
    expect(() => encodeSdfFromAlpha(new Uint8Array(2), 1, 1, 1)).toThrow(
      /does not match width \* height/,
    )
    expect(() => encodeSdfFromAlpha(new Uint8Array(1), 1, 1, 0)).toThrow(
      /pxRange must be a positive finite number/,
    )
    expect(() => encodeSdfFromAlpha(new Uint8Array(1), 1, 1, Number.POSITIVE_INFINITY)).toThrow(
      /pxRange must be a positive finite number/,
    )
  })

  it('encodes the edge around 128 with the correct inside/outside sign', () => {
    const outsideEdge = at(encodeSdfFromAlpha(new Uint8Array([127]), 1, 1, 8), 0)
    const insideEdge = at(encodeSdfFromAlpha(new Uint8Array([128]), 1, 1, 8), 0)

    expect(outsideEdge).toBe(127)
    expect(insideEdge).toBe(128)

    const binaryEdge = encodeSdfFromAlpha(new Uint8Array([0, 255]), 2, 1, 4)
    const outside = at(binaryEdge, 0)
    const inside = at(binaryEdge, 1)

    expect(outside).toBeLessThan(128)
    expect(inside).toBeGreaterThan(127)
    expect(outside + inside).toBe(255)
    expect((outside + inside) / 2).toBe(127.5)
  })

  it('is symmetric across horizontal, vertical, and diagonal reflections', () => {
    const width = 5
    const height = 5
    const alpha = new Uint8Array(width * height)
    alpha[2 * width + 2] = 255

    const sdf = encodeSdfFromAlpha(alpha, width, height, 8)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const value = at(sdf, y * width + x)
        expect(value).toBe(at(sdf, y * width + (width - 1 - x)))
        expect(value).toBe(at(sdf, (height - 1 - y) * width + x))
        expect(value).toBe(at(sdf, x * width + y))
      }
    }
  })

  it('changes monotonically from far outside through the solid centre', () => {
    const alpha = new Uint8Array([0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0])
    const sdf = encodeSdfFromAlpha(alpha, alpha.length, 1, 8)
    const centre = 5

    for (let index = 1; index <= centre; index++) {
      expect(at(sdf, index)).toBeGreaterThan(at(sdf, index - 1))
    }
    for (let index = centre + 1; index < sdf.length; index++) {
      expect(at(sdf, index)).toBeLessThan(at(sdf, index - 1))
    }
  })

  it('handles one-pixel, one-dimensional, all-solid, and all-empty inputs', () => {
    expect([...encodeSdfFromAlpha(new Uint8Array([0]), 1, 1, 4)]).toEqual([0])
    expect([...encodeSdfFromAlpha(new Uint8Array([255]), 1, 1, 4)]).toEqual([255])

    const horizontal = encodeSdfFromAlpha(new Uint8Array([0, 0, 255, 0, 0]), 5, 1, 8)
    const vertical = encodeSdfFromAlpha(new Uint8Array([0, 0, 255, 0, 0]), 1, 5, 8)
    expect([...vertical]).toEqual([...horizontal])

    expect([...encodeSdfFromAlpha(new Uint8ClampedArray(6).fill(255), 3, 2, 4)]).toEqual(
      new Array<number>(6).fill(255),
    )
    expect([...encodeSdfFromAlpha(new Uint8ClampedArray(6), 3, 2, 4)]).toEqual(
      new Array<number>(6).fill(0),
    )
  })

  it('encodes horizontal strips with maxRadius halo byte-identically to the full image', () => {
    let seed = 1337
    const width = 37
    const height = 97
    const pxRange = 12
    const halo = Math.ceil(0.5 * pxRange + 1)
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed >>> 24
    })
    const full = encodeSdfFromRgba(rgba, width, height, pxRange)
    const assembled = new Uint8Array(width * height)
    const strips = 4
    for (let i = 0; i < strips; i++) {
      const outY0 = Math.floor((i * height) / strips)
      const outY1 = Math.floor(((i + 1) * height) / strips)
      const srcY0 = Math.max(0, outY0 - halo)
      const srcY1 = Math.min(height, outY1 + halo)
      const stripRgba = rgba.subarray(srcY0 * width * 4, srcY1 * width * 4)
      const part = encodeSdfFromRgba(
        stripRgba,
        width,
        srcY1 - srcY0,
        pxRange,
        outY0 - srcY0,
        outY1 - srcY0,
      )
      assembled.set(part, outY0 * width)
    }
    expect(assembled).toEqual(full)

    // Unsliced full-buffer strip calls crop scanY strictly around [outY0 - maxRadius, outY1 + maxRadius).
    const fullStripAssembled = new Uint8Array(width * height)
    for (let i = 0; i < strips; i++) {
      const outY0 = Math.floor((i * height) / strips)
      const outY1 = Math.floor(((i + 1) * height) / strips)
      fullStripAssembled.set(
        encodeSdfFromRgba(rgba, width, height, pxRange, outY0, outY1),
        outY0 * width,
      )
    }
    expect(fullStripAssembled).toEqual(full)
  })

  it('encodes aligned RGBA inputs at pxRange <= 2 bit-identically with RGB noise in transparent pixels and strip bounds', () => {
    const samples = [0, 0, 0, 0, 1, 64, 127, 128, 191, 254, 255]
    for (const length of [17, 18, 19, 20]) {
      const height = 4
      const alpha = Uint8Array.from(
        { length: length * height },
        (_, i) => samples[i % samples.length]!,
      )
      const rgba = new Uint8ClampedArray(length * height * 4)
      for (let i = 0; i < alpha.length; i++) {
        // Non-zero RGB on alpha === 0 ensures the Uint32Array path checks only the alpha byte.
        rgba[i * 4] = 255
        rgba[i * 4 + 1] = (i * 37) & 0xff
        rgba[i * 4 + 2] = (i * 73) & 0xff
        rgba[i * 4 + 3] = alpha[i]!
      }
      for (const range of [0.25, 1, 2]) {
        const expected = bruteForceSdf(alpha, length, height, range)
        expect(encodeSdfFromRgba(rgba, length, height, range)).toEqual(expected)
        const strip = encodeSdfFromRgba(rgba, length, height, range, 1, 3)
        expect(strip).toEqual(expected.subarray(length, length * 3))
      }
    }
  })

  it('reuses pre-sized 512-row scratch cleanly from 96-row warmup through >400-row and >512-row encodes', () => {
    const warmup = new Uint8ClampedArray(96 * 96 * 4)
    warmup[(48 * 96 + 48) * 4 + 3] = 255
    expect(encodeSdfFromRgba(warmup, 96, 96, 12)).toHaveLength(96 * 96)

    const stripW = 8
    const stripH = 415
    const stripRgba = new Uint8ClampedArray(stripW * stripH * 4)
    stripRgba[(200 * stripW + 4) * 4 + 3] = 255
    const stripOut = encodeSdfFromRgba(stripRgba, stripW, stripH, 12)
    expect(stripOut[200 * stripW + 4]).toBeGreaterThan(128)
    expect(stripOut[0]).toBe(0)

    const tallH = 600
    const tallRgba = new Uint8ClampedArray(stripW * tallH * 4)
    tallRgba[(550 * stripW + 4) * 4 + 3] = 255
    const tallOut = encodeSdfFromRgba(tallRgba, stripW, tallH, 12)
    expect(tallOut[550 * stripW + 4]).toBeGreaterThan(128)
    expect(tallOut[0]).toBe(0)
  })

  it('matches exact Euclidean distances for non-contiguous bands, top/bottom-touching glyphs, strip slices, and !skipEmptyRows on 128x128', () => {
    const width = 128
    const height = 128
    const alpha = new Uint8Array(width * height)
    const rgba = new Uint8ClampedArray(width * height * 4)

    // Top-touching solid + AA glyph (y = 0..5)
    for (let y = 0; y <= 5; y++) {
      for (let x = 8; x <= 20; x++) {
        alpha[y * width + x] = y === 5 || x === 8 || x === 20 ? 120 : 255
      }
    }
    // Non-contiguous band with small gaps (< 2 * maxRadius for pxRange=36, maxRadius=17)
    for (let y = 22; y <= 27; y++) {
      for (let x = 40; x <= 60; x++) alpha[y * width + x] = 255
    }
    for (let y = 36; y <= 40; y++) {
      for (let x = 44; x <= 56; x++) alpha[y * width + x] = (x + y) % 2 === 0 ? 255 : 140
    }
    // Separate band (>= 2 * maxRadius away from row 40)
    for (let y = 84; y <= 88; y++) {
      for (let x = 70; x <= 90; x++) alpha[y * width + x] = 200
    }
    // Bottom-touching glyph (y = 123..127)
    for (let y = 123; y < height; y++) {
      for (let x = 96; x <= 116; x++) {
        alpha[y * width + x] = y === 123 ? 96 : 255
      }
    }

    for (let i = 0; i < alpha.length; i++) {
      rgba[i * 4] = (i * 17) & 0xff
      rgba[i * 4 + 1] = (i * 53) & 0xff
      rgba[i * 4 + 2] = (i * 97) & 0xff
      rgba[i * 4 + 3] = alpha[i]!
    }

    const inkSeeds: { sx: number; sy: number; cost: number }[] = []
    for (let sy = 0; sy < height; sy++) {
      for (let sx = 0; sx < width; sx++) {
        const cov = alpha[sy * width + sx]!
        if (cov > 0) {
          const offset = 0.5 - cov / 255
          inkSeeds.push({ sx, sy, cost: offset > 0 ? Math.fround(offset ** 2) : 0 })
        }
      }
    }

    const exactSparseSdf = (range: number): Uint8Array => {
      const result = new Uint8Array(width * height)
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const cov = alpha[y * width + x]!
          let inside = cov === 255 ? 0 : Math.fround(1e20)
          if (cov < 255) {
            for (const seed of inkSeeds) {
              const d = Math.fround(
                Math.fround((x - seed.sx) ** 2 + seed.cost) + (y - seed.sy) ** 2,
              )
              if (d < inside) inside = d
            }
          }
          let outside = cov === 0 ? 0 : Math.fround(1e20)
          if (cov > 0) {
            const sy0 = Math.max(0, y - 40)
            const sy1 = Math.min(height - 1, y + 40)
            const sx0 = Math.max(0, x - 40)
            const sx1 = Math.min(width - 1, x + 40)
            for (let sy = sy0; sy <= sy1; sy++) {
              for (let sx = sx0; sx <= sx1; sx++) {
                const sc = alpha[sy * width + sx]!
                if (sc < 255) {
                  const off = 0.5 - sc / 255
                  const cost = off < 0 ? Math.fround(off ** 2) : 0
                  const d = Math.fround(Math.fround((x - sx) ** 2 + cost) + (y - sy) ** 2)
                  if (d < outside) outside = d
                }
              }
            }
          }
          const normalized = 0.5 + (Math.sqrt(outside) - Math.sqrt(inside)) * (1 / range)
          result[y * width + x] = Math.round(Math.max(0, Math.min(1, normalized)) * 255)
        }
      }
      return result
    }

    const stripBounds = [0, 17, 43, 89, 113, 128]
    for (const range of [36, 1e12]) {
      const expected = exactSparseSdf(range)
      expect(encodeSdfFromAlpha(alpha, width, height, range)).toEqual(expected)
      expect(encodeSdfFromRgba(rgba, width, height, range)).toEqual(expected)

      const assembled = new Uint8Array(width * height)
      for (let i = 0; i < stripBounds.length - 1; i++) {
        const outY0 = stripBounds[i]!
        const outY1 = stripBounds[i + 1]!
        const slice = encodeSdfFromRgba(rgba, width, height, range, outY0, outY1)
        expect(slice).toEqual(expected.subarray(outY0 * width, outY1 * width))
        assembled.set(slice, outY0 * width)
      }
      expect(assembled).toEqual(expected)
    }
  })

  it('matches the JS fallback bit-identically across glyph patterns, odd/pow2 widths, pxRanges, strides, and strips', () => {
    let seed = 9001
    const nextByte = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed >>> 24
    }
    const buildGlyphPattern = (width: number, height: number): Uint8Array => {
      const alpha = new Uint8Array(width * height)
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          // Mix hollow glyph boxes, 1px hairline strokes, AA edges, and vertical gaps
          if (y < 2 && x < 5) {
            alpha[y * width + x] = x === 4 ? 128 : 255
          } else if (y >= 6 && y < height - 6 && x >= 3 && x < width - 3) {
            const cellX = x % 19
            const cellY = y % 29
            if (cellY < 16 && cellX < 12) {
              const border = cellX === 0 || cellX === 11 || cellY === 0 || cellY === 15
              const hole = cellX >= 4 && cellX <= 7 && cellY >= 5 && cellY <= 10
              alpha[y * width + x] = hole ? 0 : border ? (nextByte() & 127) + 64 : 255
            }
          } else if (y === height - 1 && x === width - 1) {
            alpha[y * width + x] = 200
          }
        }
      }
      return alpha
    }

    const cases: readonly (readonly [number, number])[] = [
      [1, 9],
      [9, 1],
      [19, 17],
      [37, 97],
      [64, 64],
      [128, 128],
      [256, 33],
    ]
    for (const [width, height] of cases) {
      const alpha = buildGlyphPattern(width, height)
      const rgba = new Uint8ClampedArray(width * height * 4 + 3).subarray(3)
      for (let i = 0; i < alpha.length; i++) {
        rgba[i * 4] = nextByte()
        rgba[i * 4 + 1] = nextByte()
        rgba[i * 4 + 2] = nextByte()
        rgba[i * 4 + 3] = alpha[i]!
      }
      for (const pxRange of [4, 12, 24, 32]) {
        const wasmAlpha = encodeSdfFromAlpha(alpha, width, height, pxRange)
        const wasmRgba = encodeSdfFromRgba(rgba, width, height, pxRange)
        const y0 = Math.floor(height / 3)
        const y1 = Math.max(y0 + 1, Math.floor((2 * height) / 3))
        const wasmStrip = encodeSdfFromRgba(rgba, width, height, pxRange, y0, y1)

        let jsAlpha: Uint8Array
        let jsRgba: Uint8Array
        let jsStrip: Uint8Array
        vi.stubGlobal('WebAssembly', undefined)
        try {
          jsAlpha = encodeSdfFromAlpha(alpha, width, height, pxRange)
          jsRgba = encodeSdfFromRgba(rgba, width, height, pxRange)
          jsStrip = encodeSdfFromRgba(rgba, width, height, pxRange, y0, y1)
        } finally {
          vi.unstubAllGlobals()
        }
        expect(wasmAlpha).toEqual(jsAlpha)
        expect(wasmRgba).toEqual(jsRgba)
        expect(wasmStrip).toEqual(jsStrip)
      }
    }

    // Empty and solid masks
    for (const fill of [0, 255]) {
      const alpha = new Uint8Array(64 * 17).fill(fill)
      const rgba = new Uint8ClampedArray(64 * 17 * 4)
      for (let i = 0; i < alpha.length; i++) rgba[i * 4 + 3] = fill
      const wasmA = encodeSdfFromAlpha(alpha, 64, 17, 24)
      const wasmR = encodeSdfFromRgba(rgba, 64, 17, 24)
      vi.stubGlobal('WebAssembly', undefined)
      try {
        expect(wasmA).toEqual(encodeSdfFromAlpha(alpha, 64, 17, 24))
        expect(wasmR).toEqual(encodeSdfFromRgba(rgba, 64, 17, 24))
      } finally {
        vi.unstubAllGlobals()
      }
    }
  })

  it('falls back gracefully when WebAssembly.Module compilation throws (e.g. CSP) or Memory.grow fails', async () => {
    const width = 17
    const height = 19
    const alpha = new Uint8Array(width * height)
    for (let y = 4; y < 14; y++) {
      for (let x = 4; x < 12; x++) alpha[y * width + x] = x === 4 || y === 4 ? 120 : 255
    }
    const expected = encodeSdfFromAlpha(alpha, width, height, 12)

    vi.resetModules()
    const OriginalWebAssembly = globalThis.WebAssembly
    vi.stubGlobal('WebAssembly', {
      ...OriginalWebAssembly,
      Module: vi.fn(function () {
        throw new Error('CompileError: CSP wasm-unsafe-eval blocked')
      }),
      Memory: OriginalWebAssembly.Memory,
      Instance: OriginalWebAssembly.Instance,
    })
    try {
      const mod = await import('../src/atlas/cpuSdf.js')
      expect(mod.encodeSdfFromAlpha(alpha, width, height, 12)).toEqual(expected)
      // Second call hits cached compileFailed path without throwing
      expect(mod.encodeSdfFromAlpha(alpha, width, height, 12)).toEqual(expected)
    } finally {
      vi.unstubAllGlobals()
      vi.resetModules()
    }

    // Memory.grow failure fallback after a smaller warmup allocation
    vi.resetModules()
    const growSpy = vi.spyOn(WebAssembly.Memory.prototype, 'grow').mockImplementation(() => {
      throw new RangeError('WebAssembly.Memory.grow(): Maximum memory size exceeded')
    })
    try {
      const mod = await import('../src/atlas/cpuSdf.js')
      expect(mod.encodeSdfFromAlpha(new Uint8Array(16).fill(255), 4, 4, 4)).toHaveLength(16)
      // Trigger grow past initial pages for a larger buffer
      const largeW = 300
      const largeH = 300
      const largeAlpha = new Uint8Array(largeW * largeH)
      largeAlpha[150 * largeW + 150] = 255
      const out = mod.encodeSdfFromAlpha(largeAlpha, largeW, largeH, 12)
      expect(out[150 * largeW + 150]).toBeGreaterThan(128)
      expect(out[0]).toBe(0)
    } finally {
      growSpy.mockRestore()
      vi.resetModules()
    }
  })

  it('keeps oversized RGBA masks in SIMD across strip boundaries and split inputs', () => {
    // A single pass would exceed the 64 MiB linear memory limit. The moving edge
    // and gaps exercise distances to ink on both sides of every strip boundary.
    const width = 2048
    const height = 3712
    const rgba = new Uint8ClampedArray(width * height * 4)
    for (let y = 0; y < height; y++) {
      if (y % 9 < 3) continue
      const x = y % (width - 8)
      const offset = (y * width + x) * 4
      rgba[offset + 3] = 170
      rgba[offset + 7] = 255
    }
    const range = 12.5
    const result = encodeSdfWasm(rgba, width, height, range, 4, 0, height)
    expect(result).not.toBeNull()
    const split = width * height * 2 + 3
    const sliced = encodeSdfWasmSlices(
      rgba.subarray(0, split),
      rgba.subarray(split),
      width,
      height,
      range,
      11,
      height - 17,
    )
    expect(sliced).not.toBeNull()
    vi.stubGlobal('WebAssembly', undefined)
    try {
      const reference = encodeSdfFromRgba(rgba, width, height, range)
      expect(result!.length).toBe(reference.length)
      expect(result!.every((value, i) => value === reference[i])).toBe(true)
      expect(sliced!.length).toBe(width * (height - 28))
      expect(sliced!.every((value, i) => value === reference[width * 11 + i])).toBe(true)
    } finally {
      vi.unstubAllGlobals()
    }
  }, 20_000)

  it('handles a small encode after a large atlas', () => {
    const width = 1800
    const height = 1800
    const rgba = new Uint8ClampedArray(width * height * 4)
    rgba[(900 * width + 900) * 4 + 3] = 255
    const hugeOut = encodeSdfFromRgba(rgba, width, height, 12)
    expect(hugeOut[900 * width + 900]).toBeGreaterThan(128)
    expect(hugeOut[0]).toBe(0)

    const small = new Uint8ClampedArray(8 * 8 * 4)
    small[(4 * 8 + 4) * 4 + 3] = 255
    const smallOut = encodeSdfFromRgba(small, 8, 8, 8)
    expect(smallOut[4 * 8 + 4]).toBeGreaterThan(128)
    expect(smallOut[0]).toBe(0)
  })

  it('prewarms the WASM SIMD module and matches JS fallback cleanly when WebAssembly is disabled', () => {
    expect(prewarmCpuSdfWasm()).toBe(true)

    const width = 48
    const height = 40
    const rgba = new Uint8ClampedArray(width * height * 4)
    for (let y = 8; y < 32; y++) {
      for (let x = 10; x < 38; x++) {
        rgba[(y * width + x) * 4 + 3] = x === 10 || y === 8 ? 140 : 255
      }
    }
    const wasmOut = encodeSdfFromRgba(rgba, width, height, 12)
    vi.stubGlobal('WebAssembly', undefined)
    try {
      expect(prewarmCpuSdfWasm()).toBe(false)
      expect(wasmOut).toEqual(encodeSdfFromRgba(rgba, width, height, 12))
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('matches JS fallback with 0-diff parity across randomized sizes up to 2048x2048 and pxRange 2..64', () => {
    let seed = 20261207
    const rnd = (): number => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0)
    const cases: readonly (readonly [number, number, number])[] = [
      [127, 131, 4.5],
      [404, 150, 12],
      [512, 64, 24],
      [1024, 96, 36],
      [2048, 32, 64],
      [32, 2048, 25],
      [2048, 2048, 16],
    ]
    for (const [width, height, pxRange] of cases) {
      const rgba = new Uint8ClampedArray(width * height * 4)
      if (width * height > 262_144) {
        // Sparse glyph clusters for huge 2048x2048 buffers to keep unit test fast
        for (let y = 16; y < height; y += 240) {
          for (let x = 16; x < width; x += 240) {
            for (let dy = 0; dy < 20; dy++) {
              for (let dx = 0; dx < 16; dx++) {
                const edge = dx === 0 || dy === 0 || dx === 15 || dy === 19
                rgba[((y + dy) * width + x + dx) * 4 + 3] = edge ? (rnd() & 127) + 64 : 255
              }
            }
          }
        }
      } else {
        for (let y = 0; y < height; y++) {
          if (y % 23 < 8) {
            for (let x = 0; x < width; x++) {
              if (x % 17 < 6) {
                rgba[(y * width + x) * 4 + 3] = (rnd() & 3) === 0 ? rnd() & 255 : 255
              }
            }
          }
        }
      }
      const wasmOut = encodeSdfFromRgba(rgba, width, height, pxRange)
      let jsOut: Uint8Array
      vi.stubGlobal('WebAssembly', undefined)
      try {
        jsOut = encodeSdfFromRgba(rgba, width, height, pxRange)
      } finally {
        vi.unstubAllGlobals()
      }
      let maxAbsDiff = 0
      for (let i = 0; i < wasmOut.length; i++) {
        const diff = Math.abs(wasmOut[i]! - jsOut[i]!)
        if (diff > maxAbsDiff) maxAbsDiff = diff
      }
      expect(maxAbsDiff).toBe(0)
    }
  })

  it('encodes RGBA slices with 0-diff parity across split heights, ranges, and JS fallback', () => {
    let seed = 424242
    const nextByte = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed >>> 24
    }

    const cases: readonly (readonly [number, number, number])[] = [
      [19, 17, 1.5],
      [37, 43, 12],
      [64, 64, 24],
      [131, 97, 130], // maxRadius > 64 triggers JS fallback from WASM path
      [404, 152, 12],
      [32, 16, 1e12], // !skipEmptyRows triggers JS fallback
    ]
    for (const [width, height, pxRange] of cases) {
      const rgba = new Uint8ClampedArray(width * height * 4)
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = (y * width + x) * 4
          rgba[i] = nextByte()
          rgba[i + 1] = nextByte()
          rgba[i + 2] = nextByte()
          rgba[i + 3] = (x + y) % 7 === 0 ? (nextByte() & 127) + 64 : y % 5 === 0 ? 255 : 0
        }
      }
      const expected = encodeSdfFromRgba(rgba, width, height, pxRange)
      const splitRows = [0, 1, Math.floor(height / 3), Math.floor((2 * height) / 3), height]
      for (const splitRow of splitRows) {
        const splitByte = splitRow * width * 4
        const top = rgba.subarray(0, splitByte)
        const bottom = rgba.subarray(splitByte)
        expect(encodeSdfFromRgbaSlices(top, bottom, width, height, pxRange)).toEqual(expected)

        // Also test independent aligned/unaligned copies & JS fallback when WebAssembly is undefined
        if (splitRow === Math.floor(height / 3)) {
          const topCopy = new Uint8ClampedArray(top.length + 3).subarray(3)
          topCopy.set(top)
          const bottomCopy = new Uint8Array(bottom.length)
          bottomCopy.set(bottom)
          expect(encodeSdfFromRgbaSlices(topCopy, bottomCopy, width, height, pxRange)).toEqual(
            expected,
          )

          vi.stubGlobal('WebAssembly', undefined)
          try {
            expect(encodeSdfFromRgbaSlices(topCopy, bottomCopy, width, height, pxRange)).toEqual(
              expected,
            )
          } finally {
            vi.unstubAllGlobals()
          }
        }
      }
    }
  })

  it('frees the WASM memory ten seconds after the last bake and compiles nothing for the next', async () => {
    vi.resetModules()
    const { encodeSdfWasm: encode, prewarmCpuSdfWasm: prewarm } =
      await import('../src/atlas/cpuSdfWasm.js')
    const Memory = vi.spyOn(WebAssembly, 'Memory')
    const Module = vi.spyOn(WebAssembly, 'Module')
    vi.useFakeTimers()
    try {
      const pixels = Uint8Array.from({ length: 32 * 32 }, (_, i) => (i % 7 === 0 ? 255 : i % 256))
      const bake = () => encode(pixels, 32, 32, 8, 1, 0, 32)
      expect(prewarm()).toBe(true)
      vi.advanceTimersByTime(9_000)
      const first = bake()
      expect(first).not.toBeNull()
      // Each bake starts the wait again.
      vi.advanceTimersByTime(9_000)
      expect(bake()).toEqual(first)
      expect(Memory).toHaveBeenCalledTimes(1)
      vi.advanceTimersByTime(10_000)
      expect(vi.getTimerCount()).toBe(0)
      expect(bake()).toEqual(first)
      expect(Memory).toHaveBeenCalledTimes(2)
      expect(Module).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
      vi.restoreAllMocks()
      vi.resetModules()
    }
  })

  it('validates slice types, dimensions, combined byte length, and pxRange in encodeSdfFromRgbaSlices', () => {
    const empty = new Uint8ClampedArray(0)
    const onePx = new Uint8ClampedArray(4)

    expect(() =>
      encodeSdfFromRgbaSlices(new Uint16Array(2) as unknown as Uint8ClampedArray, empty, 1, 1, 4),
    ).toThrow(TypeError)
    expect(() =>
      encodeSdfFromRgbaSlices(onePx, new Uint16Array(2) as unknown as Uint8ClampedArray, 1, 2, 4),
    ).toThrow(TypeError)

    expect(() => encodeSdfFromRgbaSlices(onePx, empty, 0, 1, 4)).toThrow(
      /width must be a positive integer/,
    )
    expect(() => encodeSdfFromRgbaSlices(onePx, empty, 1, 0, 4)).toThrow(
      /height must be a positive integer/,
    )
    expect(() => encodeSdfFromRgbaSlices(onePx, onePx, 1, 1, 4)).toThrow(
      /does not match width \* height \* 4/,
    )
    expect(() => encodeSdfFromRgbaSlices(onePx, empty, 1, 1, 0)).toThrow(
      /pxRange must be a positive finite number/,
    )
    expect(() => encodeSdfFromRgbaSlices(onePx, empty, 1, 1, Number.NaN)).toThrow(
      /pxRange must be a positive finite number/,
    )
  })
})

describe('refineContour', () => {
  const size = 24

  /** RGBA coverage of a shape, from the distance that a point lies inside its edge. */
  function covered(inside: (x: number, y: number) => number) {
    const rgba = new Uint8ClampedArray(size * size * 4)
    const steps = 16
    for (let y = 2; y < size - 2; y++) {
      for (let x = 2; x < size - 2; x++) {
        let hits = 0
        for (let v = 0; v < steps; v++) {
          for (let u = 0; u < steps; u++) {
            if (inside(x + (u + 0.5) / steps, y + (v + 0.5) / steps) > 0) hits++
          }
        }
        rgba[(y * size + x) * 4 + 3] = Math.round((hits / steps ** 2) * 255)
      }
    }
    return { rgba, distance: (x: number, y: number) => inside(x + 0.5, y + 0.5) }
  }

  /** A half plane whose edge passes `shift` texels from the centre. */
  const halfPlane = (angle: number, shift: number) =>
    covered((x, y) => (x - size / 2) * Math.cos(angle) + (y - size / 2) * Math.sin(angle) - shift)

  /** The farthest that the drawn contour, between texel centres, lies from the real edge. */
  function contourError(
    field: Uint8Array,
    distance: (x: number, y: number) => number,
    [stepX, stepY]: readonly [number, number],
    margin = 8,
  ): number {
    let worst = 0
    for (let y = margin; y < size - margin; y++) {
      for (let x = margin; x < size - margin; x++) {
        const here = at(field, y * size + x) - 127.5
        const next = at(field, (y + stepY) * size + x + stepX) - 127.5
        if (here * next > 0) continue
        const t = here / (here - next)
        worst = Math.max(worst, Math.abs(distance(x + t * stepX, y + t * stepY)))
      }
    }
    return worst
  }

  it.each([2, 4, 12])('puts a straight edge where its coverage does, at a range of %i', (range) => {
    let refinedError = 0
    let plainError = 0
    for (let degrees = 0; degrees < 360; degrees += 11) {
      for (const shift of [0, 0.2, 0.45, 0.7]) {
        const { rgba, distance } = halfPlane((degrees * Math.PI) / 180, shift)
        const plain = encodeSdfFromRgba(rgba, size, size, range)
        const refined = plain.slice()
        refineContour(refined, rgba, size, range, [{ x: 2, y: 2, width: 20, height: 20 }])
        for (const step of [
          [1, 0],
          [0, 1],
        ] as const) {
          refinedError = Math.max(refinedError, contourError(refined, distance, step))
          plainError = Math.max(plainError, contourError(plain, distance, step))
        }
      }
    }
    expect(plainError).toBeGreaterThan(0.15)
    expect(refinedError).toBeLessThan(0.05)
  })

  it.each([0, 90, 180, 270])(
    'measures from an edge between two texels, at %i degrees',
    (degrees) => {
      // It covers neither in part, and lies half a texel from the centre of each.
      const { rgba, distance } = halfPlane((degrees * Math.PI) / 180, 1)
      const field = encodeSdfFromRgba(rgba, size, size, 4)
      refineContour(field, rgba, size, 4, [{ x: 2, y: 2, width: 20, height: 20 }])
      let beside = 0
      for (let y = 8; y < 16; y++) {
        for (let x = 8; x < 16; x++) {
          if (Math.abs(distance(x, y)) > 1) continue
          beside++
          expect(((at(field, y * size + x) - 128) * 4) / 255).toBeCloseTo(distance(x, y), 1)
        }
      }
      expect(beside).toBe(16)
    },
  )

  // Where a circle runs along a border of texels, one side has partly covered neighbours beside
  // it and the other has none: correcting one side alone would move the contour.
  it.each([6, 8])('follows a circle with a radius of %i texels', (radius) => {
    let worst = 0
    for (const right of [0, 0.31, 0.5, 0.77]) {
      for (const down of [0, 0.21, 0.5]) {
        const { rgba, distance } = covered(
          (x, y) => radius - Math.hypot(x - size / 2 - right, y - size / 2 - down),
        )
        const field = encodeSdfFromRgba(rgba, size, size, 4)
        refineContour(field, rgba, size, 4, [{ x: 1, y: 1, width: 22, height: 22 }])
        worst = Math.max(
          worst,
          contourError(field, distance, [1, 0], 2),
          contourError(field, distance, [0, 1], 2),
        )
      }
    }
    expect(worst).toBeLessThan(0.035)
  })

  // Both edges of such a stroke lie beside each of its texels: taken for a texel long, they would
  // thin it.
  it.each([
    [0.7, 0.89],
    [0.8, 0.915],
    [0.9, 0.97],
  ])('draws a slanted stroke %f texels wide at %f of its width or more', (width, share) => {
    let drawn = 0
    let real = 0
    for (let degrees = -70; degrees <= 70; degrees += degrees === -20 ? 40 : 5) {
      const angle = (degrees * Math.PI) / 180
      for (const shift of [0, 0.25, 0.5, 0.75]) {
        const { rgba } = covered(
          (x, y) =>
            width / 2 -
            Math.abs((x - size / 2) * Math.cos(angle) + (y - size / 2) * Math.sin(angle) - shift),
        )
        const field = encodeSdfFromRgba(rgba, size, size, 8)
        refineContour(field, rgba, size, 8, [{ x: 2, y: 2, width: 20, height: 20 }])
        for (let y = 10; y < 14; y++) {
          real += width / Math.cos(angle)
          for (let x = 2; x < size - 3; x++) {
            const left = at(field, y * size + x) - 127.5
            const right = at(field, y * size + x + 1) - 127.5
            const inside = Math.max(left, right)
            const outside = Math.min(left, right)
            if (inside > 0) drawn += outside < 0 ? inside / (inside - outside) : 1
          }
        }
      }
    }
    expect(drawn / real).toBeGreaterThan(share)
  })

  it('gives the mirror image of a mask the mirror image of its field', () => {
    const last = size - 1
    // A stroke with both edges beside each texel, and a curve.
    const { rgba } = covered((x, y) =>
      Math.max(
        0.4 - Math.abs((x - 9) * Math.cos(0.3) + (y - size / 2) * Math.sin(0.3)),
        3.3 - Math.hypot(x - 17.2, y - 13.4),
      ),
    )
    const field = encodeSdfFromRgba(rgba, size, size, 8)
    const refined = field.slice()
    const boxes = [{ x: 1, y: 1, width: 22, height: 22 }]
    refineContour(refined, rgba, size, 8, boxes)
    expect(refined).not.toEqual(field)
    for (const place of [
      (x: number, y: number) => y * size + last - x,
      (x: number, y: number) => (last - y) * size + x,
      (x: number, y: number) => x * size + y,
    ]) {
      const mask = new Uint8ClampedArray(rgba.length)
      const start = new Uint8Array(field.length)
      const expected = new Uint8Array(field.length)
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const from = y * size + x
          const to = place(x, y)
          mask[to * 4 + 3] = rgba[from * 4 + 3]!
          start[to] = at(field, from)
          expected[to] = at(refined, from)
        }
      }
      refineContour(start, mask, size, 8, boxes)
      expect(start).toEqual(expected)
    }
  })

  it.each([0.7, 0.8, 0.9])('keeps a hairline %f texels wide inside one row of texels', (width) => {
    for (const step of [1, size]) {
      const rgba = new Uint8ClampedArray(size * size * 4)
      const line = 12 * (size + 1 - step)
      for (let along = 4; along < size - 4; along++) {
        rgba[(line + along * step) * 4 + 3] = Math.round(width * 255)
      }
      const plain = encodeSdfFromRgba(rgba, size, size, 12)
      const refined = plain.slice()
      refineContour(refined, rgba, size, 12, [{ x: 2, y: 2, width: 20, height: 20 }])
      const middle = line + 12 * step
      expect(at(refined, middle)).toBeGreaterThan(128)
      expect(at(refined, middle)).toBe(at(plain, middle))
    }
  })

  it('only changes texels beside the contour, inside the given boxes', () => {
    const { rgba, distance } = halfPlane(0.4, 0.3)
    const plain = encodeSdfFromRgba(rgba, size, size, 12)
    const refined = plain.slice()
    refineContour(refined, rgba, size, 12, [{ x: 0, y: 0, width: size, height: 12 }])
    let changed = 0
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (refined[y * size + x] === plain[y * size + x]) continue
        changed++
        expect(y).toBeLessThan(12)
        const edge = Math.min(
          Math.abs(distance(x, y)),
          ...[x - 2, size - 3 - x, y - 2].map((far) => Math.abs(far + 0.5)),
        )
        expect(edge).toBeLessThan(2)
      }
    }
    expect(changed).toBeGreaterThan(10)
    const untouched = plain.slice()
    refineContour(untouched, rgba, size, 12, [])
    expect(untouched).toEqual(plain)
  })
})
