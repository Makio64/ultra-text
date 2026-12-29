import { describe, expect, it, vi } from 'vitest'
import { float, vec2, vec3 } from 'three/tsl'
import {
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  RGBAFormat,
  SRGBColorSpace,
  type DataTexture,
  type UniformNode,
} from 'three/webgpu'
import {
  classifyColorBandSlots,
  encodeColorBand,
  prewarmColorGlyphsWasm,
  slotHasColor,
  splitOpacity,
} from '../src/atlas/colorGlyphs.js'
import { createColorLayer } from '../src/atlas/colorTexture.js'
import { resolveTextTone, TextTone } from '../src/text/tone.js'
import { encodeColorBand as referenceColorBand } from './helpers/color-band-reference.js'

const pixels = (...values: number[][]) => new Uint8ClampedArray(values.flat())
const color = [40, 120, 220, 255]
const white = [255, 255, 255, 255]
const black = [0, 0, 0, 255]
const empty = [0, 0, 0, 0]
const slot = (x: number, width = 1) => ({ x, y: 0, width, height: 1 })

it('probes only the requested slot using the same ink thresholds as the full colour band', () => {
  const W = pixels(
    color,
    empty,
    color,
    white,
    [255, 255, 255, 127],
    white,
    empty,
    white,
    [255, 255, 255, 128],
  )
  const B = pixels(
    color,
    empty,
    color,
    black,
    color,
    black,
    empty,
    [127, 127, 127, 255],
    [127, 128, 127, 255],
  )
  const slots = [
    { x: 0, y: 0, width: 1, height: 3 },
    { x: 1, y: 0, width: 1, height: 3 },
    { x: 1, y: 1, width: 2, height: 1 },
    { x: 1, y: 1, width: 2, height: 2 },
  ]
  const flags = slots.map((slot) => slotHasColor(W, B, 3, slot))
  expect(flags).toEqual([true, false, false, true])
  expect(flags).toEqual(referenceColorBand(W, B, 3, 3, 0, slots).colored)
})

describe('encodeColorBand', () => {
  it('matches the full-queue reference across seeded noisy bands and ranges', () => {
    let seed = 42
    const random = (): number => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) >>> 24
    for (let trial = 0; trial < 120; trial++) {
      const width = 1 + (random() % 37),
        height = 1 + (random() % 29)
      const white = Uint8ClampedArray.from({ length: width * height * 4 }, random)
      const black = Uint8ClampedArray.from(white, (value, index) =>
        index % 4 === 3 ? value : random() % 3 ? value : 0,
      )
      const slots = [
        { x: 0, y: 0, width, height },
        { x: random() % width, y: random() % height, width: 1, height: 1 },
      ]
      const expected = referenceColorBand(white, black, width, height, trial % 41, slots)
      expect(encodeColorBand(white, black, width, height, trial % 41, slots)).toEqual(expected)
      expect(slots.map((slot) => slotHasColor(white, black, width, slot))).toEqual(expected.colored)
    }
  })
  it('distinguishes foreground ink from chromatic, white, black and grayscale colour ink', () => {
    const input = pixels(white, color, white, black, [120, 120, 120, 255])
    const result = encodeColorBand(
      input,
      pixels(black, color, white, black, [120, 120, 120, 255]),
      5,
      1,
      0,
      [slot(0), slot(1), slot(2), slot(3), slot(4)],
    )
    expect(result.colored).toEqual([false, true, true, true, true])
    expect([...result.data]).toEqual([0, 0, 0, 0, ...color, ...white, ...black, 120, 120, 120, 255])
  })
  it('tolerates small read noise and rejects coverage below the SDF contour', () => {
    const result = encodeColorBand(
      pixels([252, 251, 253, 255], [42, 118, 218, 255], [40, 120, 220, 127]),
      pixels([2, 1, 3, 255], color, color),
      3,
      1,
      0,
      [slot(0), slot(1), slot(2)],
    )
    expect(result.colored).toEqual([false, true, false])
  })
  it('labels every empty texel by its nearest ink, without crossing row borders', () => {
    const W = pixels(color, empty, white, empty, empty, empty, empty, empty)
    const B = pixels(color, empty, black, empty, empty, empty, empty, empty)
    const result = encodeColorBand(W, B, 4, 2, 2, [slot(0), slot(2)])
    expect(result.colored).toEqual([true, false])
    // Colour carries its alpha on; foreground ink and what lies nearest to it stay clear.
    expect([...result.data.filter((_, index) => index % 4 === 3)]).toEqual([
      255, 255, 0, 0, 255, 255, 0, 0,
    ])
    // The end of one row and the start of the next are no neighbours: the texel under the
    // colour's row end is one step from the foreground ink and four from the colour.
    const row = pixels(empty, empty, empty, color, empty, white, empty, empty)
    const dark = pixels(empty, empty, empty, color, empty, black, empty, empty)
    expect([
      ...encodeColorBand(row, dark, 4, 2, 2, []).data.filter((_, index) => index % 4 === 3),
    ]).toEqual([0, 0, 255, 255, 0, 0, 0, 255])
  })
  it('reaches as far as the band, whatever the distance range, and halfway to other ink', () => {
    const W = new Uint8ClampedArray(40 * 4)
    W.set(color)
    W.set(white, 39 * 4)
    const B = W.slice()
    B.set(black, 39 * 4)
    const alpha = [...encodeColorBand(W, B, 40, 1, 2, []).data].filter((_, i) => i % 4 === 3)
    expect(alpha).toEqual([...Array<number>(20).fill(255), ...Array<number>(20).fill(0)])
    // Text that shares a slot with colour keeps its side free of that colour.
    const colours = [...encodeColorBand(W, B, 40, 1, 2, []).data.slice(0, 21 * 4)]
    expect(colours).toEqual([...Array.from({ length: 20 }, () => color).flat(), ...empty])
  })
  it('only classifies with a range of zero, or without colour ink', () => {
    const source = pixels(color, empty, empty)
    const classified = encodeColorBand(source, source, 3, 1, 0, [slot(0, 3)])
    expect(classified.colored).toEqual([true])
    expect([...classified.data]).toEqual([...color, ...empty, ...empty])
    const ink = encodeColorBand(pixels(white, empty), pixels(black, empty), 2, 1, 12, [slot(0, 2)])
    expect(ink.colored).toEqual([false])
    expect([...ink.data]).toEqual([...empty, ...empty])
  })
  it('prefers the left seed when two colours are equally far away in one row', () => {
    const red = [250, 20, 10, 255],
      blue = [10, 20, 250, 255]
    const source = pixels(red, red, empty, blue, blue)
    const result = encodeColorBand(source, source, 5, 1, 8, [slot(0, 5)])
    expect([...result.data]).toEqual([...red, ...red, ...red, ...blue, ...blue])
  })
  it('prefers the upper seed at a two-dimensional tie, including when that seed is foreground', () => {
    const width = 7
    const height = 9
    const slot = { x: 0, y: 0, width, height }
    const red = [220, 30, 40, 255]
    const blue = [30, 70, 240, 255]
    for (const foreground of [false, true]) {
      const W = new Uint8ClampedArray(width * height * 4 + 1).subarray(1)
      const B = new Uint8ClampedArray(width * height * 4 + 2).subarray(2)
      const top = (2 * width + 4) * 4
      const bottom = (4 * width + 2) * 4
      W.set(foreground ? white : red, top)
      B.set(foreground ? black : red, top)
      W.set(blue, bottom)
      B.set(blue, bottom)
      const actual = encodeColorBand(W, B, width, height, 12, [slot])
      expect(actual).toEqual(referenceColorBand(W, B, width, height, 12, [slot]))
      const tie = (3 * width + 3) * 4
      expect([...actual.data.subarray(tie, tie + 4)]).toEqual(foreground ? empty : red)
    }
  })

  it('keeps the nearest colour beyond the range of a 16-bit distance', () => {
    const width = 65539
    const W = new Uint8ClampedArray(width * 4)
    W.set(color)
    const result = encodeColorBand(W, W, width, 1, 8, [slot(0), slot(width - 1)])
    expect(result.colored).toEqual([true, false])
    expect([...result.data.subarray(-4)]).toEqual(color)
  })
  it('does not wrap dilation distance for ranges exceeding one byte', () => {
    const source = new Uint8ClampedArray(300 * 4)
    source.set(color)
    const result = encodeColorBand(source, source, 300, 1, 600, [slot(0, 300)])
    expect(result.colored).toEqual([true])
    for (let x = 0; x < 300; x++) expect([...result.data.slice(x * 4, x * 4 + 4)]).toEqual(color)
  })
  it('dilates observed ink independently of the slots used to report colour flags', () => {
    const source = pixels(color, empty, empty)
    expect([...encodeColorBand(source, source, 3, 1, 2, []).data]).toEqual([
      ...color,
      ...color,
      ...color,
    ])
  })
  it('keeps mixed runs premultiplied by binary colour weight', () => {
    const result = encodeColorBand(
      pixels(white, color, white),
      pixels(black, color, black),
      3,
      1,
      12,
      [slot(0, 3)],
    )
    expect(result.colored).toEqual([true])
    expect([...result.data]).toEqual([...empty, ...color, ...empty])
  })

  it('matches the reference across aligned, unaligned, and mixed-alignment subarrays with sub-threshold alpha RGB noise', () => {
    const width = 5
    const height = 3
    const slotFull = { x: 0, y: 0, width, height }
    const baseW = new Uint8ClampedArray(width * height * 4)
    const baseB = new Uint8ClampedArray(width * height * 4)
    // Non-zero RGB on alpha < 128 must be treated as empty, and alpha === 128 as ink.
    baseW.set([255, 200, 150, 127], 0)
    baseB.set([10, 20, 30, 127], 0)
    baseW.set(white, 4)
    baseB.set(black, 4)
    baseW.set([100, 150, 200, 128], (width + 2) * 4)
    baseB.set([100, 150, 200, 128], (width + 2) * 4)
    baseW.set(color, (2 * width + 4) * 4)
    baseB.set(color, (2 * width + 4) * 4)

    const expected = referenceColorBand(baseW, baseB, width, height, 6, [slotFull])
    expect(encodeColorBand(baseW, baseB, width, height, 6, [slotFull])).toEqual(expected)

    const unalignedW = new Uint8ClampedArray(baseW.length + 1).subarray(1)
    unalignedW.set(baseW)
    const unalignedB = new Uint8ClampedArray(baseB.length + 2).subarray(2)
    unalignedB.set(baseB)

    expect(encodeColorBand(baseW, unalignedB, width, height, 6, [slotFull])).toEqual(expected)
    expect(encodeColorBand(unalignedW, baseB, width, height, 6, [slotFull])).toEqual(expected)
  })

  it('falls back cleanly to JS when WebAssembly is unavailable or compilation fails', async () => {
    const W = pixels(color, empty, white, empty, empty, empty, empty, empty)
    const B = pixels(color, empty, black, empty, empty, empty, empty, empty)
    const expected = referenceColorBand(W, B, 4, 2, 12, [slot(0), slot(2)])

    vi.stubGlobal('WebAssembly', undefined)
    try {
      expect(encodeColorBand(W, B, 4, 2, 12, [slot(0), slot(2)])).toEqual(expected)
    } finally {
      vi.unstubAllGlobals()
    }

    vi.resetModules()
    const OrigWasm = globalThis.WebAssembly
    vi.stubGlobal('WebAssembly', {
      ...OrigWasm,
      Module: vi.fn(() => {
        throw new Error('CSP blocked')
      }),
      Memory: OrigWasm.Memory,
      Instance: OrigWasm.Instance,
    })
    try {
      const mod = await import('../src/atlas/colorGlyphs.js')
      expect(mod.encodeColorBand(W, B, 4, 2, 12, [slot(0), slot(2)])).toEqual(expected)
      expect(mod.encodeColorBand(W, B, 4, 2, 12, [slot(0), slot(2)])).toEqual(expected)
    } finally {
      vi.unstubAllGlobals()
      vi.resetModules()
    }
  })

  it('prewarms the colour-glyph WASM module and returns false when WebAssembly is unavailable or blocked', async () => {
    expect(prewarmColorGlyphsWasm()).toBe(true)
    expect(prewarmColorGlyphsWasm()).toBe(true)

    vi.stubGlobal('WebAssembly', undefined)
    try {
      expect(prewarmColorGlyphsWasm()).toBe(false)
    } finally {
      vi.unstubAllGlobals()
    }

    vi.resetModules()
    const OrigWasm = globalThis.WebAssembly
    vi.stubGlobal('WebAssembly', {
      ...OrigWasm,
      Module: vi.fn(() => {
        throw new Error('CSP blocked')
      }),
      Memory: OrigWasm.Memory,
      Instance: OrigWasm.Instance,
    })
    try {
      const mod = await import('../src/atlas/colorGlyphs.js')
      expect(mod.prewarmColorGlyphsWasm()).toBe(false)
    } finally {
      vi.unstubAllGlobals()
      vi.resetModules()
    }
  })

  it('handles zero-sized bands, empty slot lists, and monochrome bands across WASM and JS paths', () => {
    const emptyBand = new Uint8ClampedArray(0)
    expect(encodeColorBand(emptyBand, emptyBand, 0, 0, 12, [slot(0)])).toEqual({
      data: new Uint8Array(0),
      colored: [false],
    })
    expect(encodeColorBand(emptyBand, emptyBand, 0, 0, 12, [])).toEqual({
      data: new Uint8Array(0),
      colored: [],
    })

    const monoW = pixels(white, empty, white, empty)
    const monoB = pixels(black, empty, black, empty)
    const monoSlots = [slot(0, 2), slot(2, 2)]
    const wasmMono = encodeColorBand(monoW, monoB, 4, 1, 12, monoSlots)
    expect(wasmMono.colored).toEqual([false, false])
    expect(wasmMono.data).toEqual(new Uint8Array(16))
    expect(encodeColorBand(monoW, monoB, 4, 1, 12, []).colored).toEqual([])

    vi.stubGlobal('WebAssembly', undefined)
    try {
      expect(encodeColorBand(monoW, monoB, 4, 1, 12, monoSlots)).toEqual(wasmMono)
      expect(encodeColorBand(monoW, monoB, 4, 1, 12, []).colored).toEqual([])
    } finally {
      vi.unstubAllGlobals()
    }
  })
})

describe('createColorLayer', () => {
  it('uses a top-origin sRGB RGBA texture with matching filtering and clamped anisotropy', () => {
    const band = { top: 4, height: 2, data: new Uint8Array(4 * 2 * 4) }
    const layer = createColorLayer(band, 4, { mipmaps: true, anisotropy: 8 }, 4)
    expect(layer.top).toBe(4)
    expect((layer.texture.image as { data: Uint8Array }).data).toBe(band.data)
    expect(layer.texture.colorSpace).toBe(SRGBColorSpace)
    expect(layer.texture.format).toBe(RGBAFormat)
    expect(layer.texture.flipY).toBe(false)
    expect(layer.texture.generateMipmaps).toBe(true)
    expect(layer.texture.minFilter).toBe(LinearMipmapLinearFilter)
    expect(layer.texture.anisotropy).toBe(4)
    expect(createColorLayer(band, 4, {}, 4).texture.minFilter).toBe(LinearFilter)
  })

  it('reads the opacity of see-through glyphs from a texture that is freed with the colours', () => {
    const band = { top: 4, height: 2, data: new Uint8Array(4 * 2 * 4) }
    const opacity = new Uint8Array(4 * 2).fill(255)
    const layer = createColorLayer({ ...band, opacity }, 4, { mipmaps: true, anisotropy: 8 }, 4)
    const read = new Set<DataTexture>()
    layer.opacity!(vec2(0)).traverse((node) => {
      const { isTextureNode, value } = node as { isTextureNode?: boolean; value?: DataTexture }
      if (isTextureNode) read.add(value!)
    })
    expect(read.size).toBe(1)
    const [map] = read
    expect(map!.image.data).toBe(opacity)
    expect(map!.format).toBe(RedFormat)
    expect(map!.colorSpace).toBe(NoColorSpace)
    expect(map!.flipY).toBe(false)
    expect(map!.minFilter).toBe(LinearMipmapLinearFilter)
    expect(map!.anisotropy).toBe(4)
    const freed = vi.fn()
    map!.addEventListener('dispose', freed)
    layer.texture.dispose()
    expect(freed).toHaveBeenCalledOnce()
    // Solid glyphs need none.
    expect(Object.keys(createColorLayer(band, 4, {}, 4))).toEqual(['texture', 'top', 'height'])
  })

  it('leans see-through ink on the backdrop only while somebody knows it', () => {
    const data = new Uint8Array(4 * 2 * 4)
    const layer = createColorLayer(
      { top: 4, height: 2, data, opacity: new Uint8Array(8) },
      4,
      {},
      4,
    )
    const tone = new TextTone(resolveTextTone(undefined)!)
    const { rgb } = layer.ink!(vec2(0), vec3(0, 0, 1), float(1), tone)
    const uniforms = new Set<UniformNode<'float', number>>()
    rgb.traverse((node) => {
      const uniform = node as UniformNode<'float', number>
      if (uniform.updateType === 'render') uniforms.add(uniform)
    })
    uniforms.delete(tone.curve as never)
    expect(uniforms.size).toBe(1)
    const [known] = uniforms
    const shown = (): number => {
      known!.update({} as never)
      return known!.value
    }
    // White is assumed. Leaning on it would make a dark blue shadow glow in a dark scene.
    expect(shown()).toBe(0)
    tone.update(resolveTextTone({ backdrop: '#000' })!)
    expect(shown()).toBe(1)
    tone.update(resolveTextTone(undefined, { backdrop: 1 })!)
    expect(shown()).toBe(1)
  })
})

describe('splitOpacity', () => {
  // One 24 x 24 slot at x 8 of a 40 x 24 band, inked with `alphaAt`, and what the split makes of
  // it: the outline left in both passes and the opacity, at a texel of the slot.
  const W = 40
  const H = 24
  const split = (alphaAt: (x: number, y: number) => number) => {
    const white = new Uint8ClampedArray(W * H * 4)
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < 24; x++) white.set([40, 120, 220, alphaAt(x, y)], (y * W + 8 + x) * 4)
    }
    const black = white.slice()
    const opacity = splitOpacity(white, black, W, H, 4, [{ x: 8, y: 0, width: 24, height: H }])
    expect(black).toEqual(white)
    return {
      opacity,
      at: (x: number, y: number) => [white[(y * W + 8 + x) * 4 + 3], opacity?.[y * W + 8 + x]],
    }
  }
  const inside = (x: number, y: number, from: number, to: number) =>
    x >= from && x <= to && y >= from && y <= to

  it('gives a pane with smooth edges a solid outline and one opacity, also past its edge', () => {
    const { at, opacity } = split((x, y) =>
      inside(x, y, 6, 17) ? 128 : inside(x, y, 5, 18) ? 64 : 0,
    )
    expect(at(12, 12)).toEqual([255, 128])
    // Half covered: the contour runs through this texel, and the opacity is the pane's.
    expect(at(5, 12)).toEqual([128, 128])
    expect(at(12, 18)).toEqual([128, 128])
    expect(at(3, 12)).toEqual([0, 128])
    // Nothing leaves the slot.
    expect(opacity!.filter((_, index) => index % W < 8 || index % W > 31)).toEqual(
      new Uint8Array(H * 16).fill(255),
    )
  })

  it('leaves solid glyphs alone, with their smooth edges, soft rims and hairlines', () => {
    for (const alphaAt of [
      (x: number, y: number) => (inside(x, y, 6, 17) ? 255 : inside(x, y, 5, 18) ? 100 : 0),
      (x: number, y: number) => (inside(x, y, 4, 19) ? (x % 3 === 0 ? 120 : 255) : 0),
      (x: number, y: number) => (inside(x, y, 4, 19) ? Math.min(255, (x - 3) * 60) : 0),
    ]) {
      const { at, opacity } = split(alphaAt)
      expect(opacity).toBeUndefined()
      for (let x = 0; x < 24; x++) expect(at(x, 12)).toEqual([alphaAt(x, 12), undefined])
    }
  })

  it('keeps soft rims as opacity: they have no contour', () => {
    const ramp = [20, 60, 100, 140, 180]
    const { at } = split((x, y) => (inside(x, y, 4, 19) ? (ramp[x - 4] ?? 180) : 0))
    for (let x = 4; x < 12; x++) expect(at(x, 12)).toEqual([255, ramp[x - 4] ?? 180])
  })

  it('does not take the gap between a frame and its glass for an outside', () => {
    const row = [255, 255, 255, 255, 255, 71, 0, 40, 40, 40, 40, 40, 40, 40, 40]
    const { at } = split((x, y) => (inside(x, y, 4, 18) ? row[x - 4]! : 0))
    expect(at(9, 12)).toEqual([255, 71])
    expect(at(8, 12)).toEqual([255, 255])
    expect(at(11, 12)).toEqual([255, 40])
  })
})

describe('classifyColorBandSlots and center-outward slotHasColor', () => {
  it('detects color ink at top edge, bottom edge, vertical center, and unaligned views', () => {
    const w = 15
    const h = 15
    for (const py of [0, h >> 1, h - 1]) {
      const white = new Uint8ClampedArray(w * h * 4)
      const black = new Uint8ClampedArray(w * h * 4)
      // Fill white/black background
      for (let i = 0; i < w * h; i++) {
        white[i * 4] = 255
        white[i * 4 + 1] = 255
        white[i * 4 + 2] = 255
        white[i * 4 + 3] = 255
        black[i * 4 + 3] = 255
      }
      // Put one colored pixel inside an inset slot { x: 2, y: 2, width: 11, height: 11 }
      const ix = py === 0 ? 2 : py === h - 1 ? 12 : 7
      const iy = Math.min(12, Math.max(2, py))
      const idx = (iy * w + ix) * 4
      white[idx] = 230
      white[idx + 1] = 110
      white[idx + 2] = 40
      black[idx] = 230
      black[idx + 1] = 110
      black[idx + 2] = 40

      const slot = { x: 2, y: 2, width: 11, height: 11 }
      expect(slotHasColor(white, black, w, slot)).toBe(true)

      // Unaligned byteOffset (+2 bytes) fallback path
      const wRaw = new Uint8Array(white.byteLength + 6)
      const bRaw = new Uint8Array(black.byteLength + 6)
      wRaw.set(white, 2)
      bRaw.set(black, 2)
      const wUnaligned = new Uint8ClampedArray(wRaw.buffer, 2, white.length)
      const bUnaligned = new Uint8ClampedArray(bRaw.buffer, 2, black.length)
      expect(slotHasColor(wUnaligned, bUnaligned, w, slot)).toBe(true)
    }

    // Pure monochrome stroke on white vs black produces false
    const monoW = new Uint8ClampedArray(w * h * 4)
    const monoB = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < w * h; i++) {
      const p = i * 4
      monoW[p] = monoW[p + 1] = monoW[p + 2] = monoW[p + 3] = 255
      monoB[p + 3] = 255
    }
    const center = (7 * w + 7) * 4
    monoW[center] = 220
    monoW[center + 1] = 220
    monoW[center + 2] = 220
    monoB[center] = 0
    monoB[center + 1] = 0
    monoB[center + 2] = 0
    expect(slotHasColor(monoW, monoB, w, { x: 0, y: 0, width: w, height: h })).toBe(false)
  })

  it('matches encodeColorBand().colored across 30 seeded multi-slot random bands', () => {
    let seed = 0x51a7c0de
    const nextU32 = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0
      return seed
    }
    for (let trial = 0; trial < 30; trial++) {
      const w = 13 + (nextU32() % 45)
      const h = 11 + (nextU32() % 41)
      const white = new Uint8ClampedArray(w * h * 4)
      const black = new Uint8ClampedArray(w * h * 4)
      const slots = [
        { x: 0, y: 0, width: 0, height: 5 },
        { x: 1, y: 1, width: 5, height: 0 },
      ]
      const count = 4 + (nextU32() % 6)
      for (let s = 0; s < count; s++) {
        const sw = 1 + (nextU32() % Math.max(1, Math.min(14, w - 1)))
        const sh = 1 + (nextU32() % Math.max(1, Math.min(14, h - 1)))
        const sx = nextU32() % Math.max(1, w - sw)
        const sy = nextU32() % Math.max(1, h - sh)
        slots.push({ x: sx, y: sy, width: sw, height: sh })
        const mode = nextU32() % 4
        if (mode === 0) continue // empty slot
        const hits = mode === 1 ? 1 : 3
        for (let k = 0; k < hits; k++) {
          const px = sx + (nextU32() % sw)
          const py = sy + (nextU32() % sh)
          const i = (py * w + px) * 4
          if (mode === 3) {
            // Color ink
            const r = 40 + (nextU32() % 200)
            const g = 40 + (nextU32() % 200)
            const b = 40 + (nextU32() % 200)
            const a = 128 + (nextU32() % 128)
            white[i] = r
            white[i + 1] = g
            white[i + 2] = b
            white[i + 3] = a
            black[i] = r
            black[i + 1] = g
            black[i + 2] = b
            black[i + 3] = a
          } else {
            // Monochrome barrier ink (white background passes through, black blocks)
            const a = 128 + (nextU32() % 128)
            white[i] = 255
            white[i + 1] = 255
            white[i + 2] = 255
            white[i + 3] = a
            black[i] = 0
            black[i + 1] = 0
            black[i + 2] = 0
            black[i + 3] = a
          }
        }
      }
      const fast = classifyColorBandSlots(white, black, w, slots)
      const encoded = encodeColorBand(white, black, w, h, 0, slots)
      expect(fast).toEqual(encoded.colored)
    }
  })
})
