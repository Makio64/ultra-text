import { describe, expect, it } from 'vitest'
import { decodeBakedSdf, encodeBakedSdf, type BakedSdfLayout } from '../src/sdf.js'
import { computeInstanceBounds } from '../src/atlas/vanillaBounds.js'

const atlas = { width: 3, height: 1, data: Uint8Array.of(0, 128, 255), pxRange: 4, bakeSize: 48 }
const line: BakedSdfLayout = {
  width: 12.5,
  height: 14.2,
  reveal: Uint32Array.of(1, 3),
  glyphs: {
    count: 2,
    maxSequence: 1,
    rects: Float32Array.of(0, 0, 5, 10, 7, 0, 12, 10),
    uvRects: Uint16Array.of(0, 65535, 32000, 0, 32000, 65535, 65535, 0),
    colors: new Uint8Array(8).fill(255),
    trims: new Uint16Array(8),
    clips: new Float32Array(8),
    metadata: Float32Array.of(0, 0, 1, 1, 2, 3),
    metaItemSize: 3,
    runMotion: null,
    bounds: computeInstanceBounds(12.5, 14.2, 2, -1, 1),
  },
}

describe('fixed R8 layouts', () => {
  it('round-trips one odd-width plane, optional attributes, empty layouts and sliced buffers', () => {
    const motion: BakedSdfLayout = {
      width: 1,
      height: 2,
      glyphs: {
        ...line.glyphs,
        trims: null,
        clips: null,
        metadata: null,
        metaItemSize: 2,
        uniformZ: -1.5,
        runMotion: new Float32Array(6),
      },
    }
    const layouts = [line, motion]
    const bytes = encodeBakedSdf(atlas, layouts)
    const decoded = decodeBakedSdf(bytes)
    expect(decoded).toEqual({ atlas, layouts })
    expect(decoded.atlas.data.buffer).toBe(bytes.buffer)
    expect(decoded.layouts[1]!.glyphs.colors.buffer).toBe(bytes.buffer)
    for (const pad of [1, 4]) {
      const container = new Uint8Array(bytes.length + pad + 3)
      container.set(bytes, pad)
      expect(decodeBakedSdf(container.subarray(pad, pad + bytes.length))).toEqual(decoded)
    }
    expect(decodeBakedSdf(encodeBakedSdf(atlas, []).buffer)).toEqual({
      atlas,
      layouts: [],
    })
  })

  it('rejects missing pixels, invalid dimensions, attribute lengths and nonmonotone maps', () => {
    for (const bad of [
      { width: 0 },
      { pxRange: NaN },
      { bakeSize: Infinity },
      { data: undefined },
      { data: new Uint8Array(4) },
    ]) {
      expect(() => encodeBakedSdf({ ...atlas, ...bad }, [])).toThrow(RangeError)
    }
    // The message names the options that give an atlas it can write.
    for (const bad of [{ data: undefined }, { colorLayer: {} as never }]) {
      expect(() => encodeBakedSdf({ ...atlas, ...bad }, [])).toThrow(
        /atlasMode: 'cpu', colorGlyphs: 'none'/,
      )
    }
    for (const bad of [
      { width: -1 },
      { height: NaN },
      { reveal: Uint32Array.of(2, 1) },
      { reveal: Uint32Array.of(1) },
      { glyphs: { ...line.glyphs, count: 3 } },
      { glyphs: { ...line.glyphs, clips: new Float32Array(8).fill(Infinity) } },
    ]) {
      expect(() => encodeBakedSdf(atlas, [{ ...line, ...bad }])).toThrow(RangeError)
    }
  })

  it('rejects bad versions, lengths, flags, NaNs and trailing bytes before using malformed views', () => {
    const valid = encodeBakedSdf(atlas, [line])
    for (const size of [0, 1, 31, 32, 36, 155, valid.length - 1]) {
      expect(() => decodeBakedSdf(valid.subarray(0, size))).toThrow(RangeError)
    }
    for (const offset of [0, 4, 8, 12, 36, 44, 48, 156, valid.length - 8]) {
      const copy = valid.slice()
      new DataView(copy.buffer).setUint32(offset, 0xffffffff, true)
      expect(() => decodeBakedSdf(copy)).toThrow(RangeError)
    }
    const padded = new Uint8Array(valid.length + 1)
    padded.set(valid)
    expect(() => decodeBakedSdf(padded)).toThrow(RangeError)
  })
})
