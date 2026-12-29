import { describe, expect, it, vi } from 'vitest'
import { computeInstanceBounds, type VanillaGlyphInstances } from '../src/atlas/vanillaBounds.js'
import {
  createGlyphReveal,
  createTextReveal,
  createVanillaSdfPipeline,
  createVanillaSdfPipelineAsync,
  type VanillaSdfDevice,
} from '../src/sdf.js'

function gpu() {
  const queue = {
    writeTexture: vi.fn(),
    writeBuffer: vi.fn<VanillaSdfDevice['queue']['writeBuffer']>(),
  }
  const pipeline = { getBindGroupLayout: vi.fn() }
  const buffers: { destroy: () => void }[] = []
  const textures: { destroy: () => void }[] = []
  const createBuffer = vi.fn(() => {
    const buffer = { destroy: vi.fn() }
    buffers.push(buffer)
    return buffer
  })
  const createTexture = vi.fn(() => {
    const texture = { destroy: vi.fn(), createView: vi.fn() }
    textures.push(texture)
    return texture
  })
  const device = {
    queue,
    createBuffer,
    createTexture,
    createShaderModule: vi.fn(),
    createSampler: vi.fn(),
    createRenderPipeline: vi.fn((_descriptor: object) => pipeline),
    createBindGroup: vi.fn(),
  } satisfies VanillaSdfDevice
  const pass = {
    draw: vi.fn(),
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    setVertexBuffer: vi.fn(),
  }
  return { device, pass, pipeline, buffers, textures }
}

const atlas = { width: 4, height: 2, pxRange: 2, data: new Uint8Array(8) }
const transform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

function glyphs(count = 1): VanillaGlyphInstances {
  const repeat = (v: number[]) => Array.from({ length: count }, () => v).flat()
  return {
    count,
    maxSequence: count,
    rects: new Float32Array(repeat([10, 20, 30, 60])),
    uvRects: new Uint16Array(repeat([1000, 50000, 41000, 10000])),
    trims: null,
    clips: null,
    colors: new Uint8Array(repeat([55, 66, 77, 128])),
    metadata: null,
    metaItemSize: 2,
    uniformZ: 0.25,
    runMotion: null,
    bounds: computeInstanceBounds(64, 64),
  }
}

describe('createTextReveal', () => {
  it('provides DOM Range offsets for source steps, including empty lines and whitespace', () => {
    expect([...createTextReveal('')]).toEqual([0])
    expect([...createTextReveal('A B\nC')]).toEqual([0, 1, 2, 3, 4, 5])
    expect([...createTextReveal('A\r\nB')]).toEqual([0, 1, 1, 3, 4])
  })
  it('counts Han and kana directly while preserving joined marks and supplementary glyphs', () => {
    const text = '清晨，花園。朝の庭にカタカナ！'
    expect([...createTextReveal(text)]).toEqual(
      Array.from({ length: text.length + 1 }, (_, i) => i),
    )
    expect([...createTextReveal('か\u3099木\ufe00𠮷')]).toEqual([0, 0, 2, 2, 4, 6])
    expect([...createTextReveal('นี้')]).toEqual([0, 0, 0, 3])
  })
  it('keeps combining marks, emoji modifiers and joined emoji intact', () => {
    const text = 'a\u0301👋🏽👩‍💻!'
    const offsets = createTextReveal(text)
    expect([...offsets]).toEqual([0, 0, 2, 2, 6, 6, 6, 11, 12])
    expect(text.slice(0, offsets[6])).toBe('a\u0301👋🏽')
  })
})

describe('createGlyphReveal', () => {
  const keys = ['A', '😀', 'B', '\u0301', 'fi']
  const lookup = { glyphs: new Map(keys.map((character) => [character, { character }])) }
  const snapshot = { glyphs: keys.map((glyphKey) => ({ glyphKey })) }
  it('counts whitespace and code points across wrapped lines, tying split graphemes', () => {
    expect([...createGlyphReveal(' A  😀 \nB\u0301\tfi ', snapshot, lookup)]).toEqual([
      2, 5, 9, 9, 12,
    ])
    expect(createGlyphReveal(' \n', { glyphs: [] }, lookup)).toHaveLength(0)
  })
  it('preserves whitespace steps and multi-character slots for Chinese and Japanese lines', () => {
    const chars = ['花園', '。', '朝', 'の', '庭']
    const source = { glyphs: chars.map((glyphKey) => ({ glyphKey })) }
    const data = { glyphs: new Map(chars.map((character) => [character, { character }])) }
    expect([...createGlyphReveal(' 花園。\n朝の庭', source, data)]).toEqual([3, 4, 6, 7, 8])
  })
  it('steps over characters that draw nothing and accepts vertical punctuation', () => {
    const draw = (chars: string[]) =>
      [
        { glyphs: chars.map((glyphKey) => ({ glyphKey })) },
        { glyphs: new Map(chars.map((character) => [character, { character }])) },
      ] as const
    // Soft hyphen, zero-width space, right-to-left mark, word joiner.
    expect([...createGlyphReveal('A\u00adB\u200bA\u200f\u2060', ...draw(['A', 'B', 'A']))]).toEqual(
      [1, 3, 5],
    )
    // A soft hyphen that breaks its line is drawn.
    expect([...createGlyphReveal('A\u00adB', ...draw(['A', '\u00ad', 'B']))]).toEqual([1, 2, 3])
    expect([
      ...createGlyphReveal('春、夏。，', ...draw(['春', '\ufe11', '夏', '\ufe12', '\ufe10'])),
    ]).toEqual([1, 2, 3, 4, 5])
    expect(() => createGlyphReveal('春、', ...draw(['春', '\ufe12']))).toThrow(/differ/)
  })
  it('rejects missing slots, missing source characters, and leftover ink', () => {
    expect(() => createGlyphReveal('A', snapshot, lookup)).toThrow(/differ/)
    expect(() => createGlyphReveal('A', { glyphs: [] }, lookup)).toThrow(/differ/)
    expect(() => createGlyphReveal('A', snapshot, { glyphs: new Map() })).toThrow(/differ/)
  })
})

describe('caller-owned SDF pass', () => {
  it('draws ordered prefixes and rewinds without uploads or pass ownership', () => {
    const { device, pass, pipeline } = gpu()
    const renderer = createVanillaSdfPipeline(device)
    const reveal = new Uint32Array([1, 3, 3, 5])
    const batch = renderer.prepare(atlas, glyphs(4), { transform, reveal })
    reveal.fill(0)
    for (const n of [0, 1, 2, 3, 4, 5, NaN, 1]) batch.draw(pass, n)
    batch.draw(pass)
    expect(pass.draw.mock.calls).toEqual([
      [4, 1],
      [4, 1],
      [4, 3],
      [4, 3],
      [4, 4],
      [4, 1],
      [4, 4],
    ])
    expect(pass.setPipeline).toHaveBeenCalledWith(pipeline)
    expect(device.queue.writeTexture).toHaveBeenCalledTimes(1)
    expect(device.queue.writeBuffer).toHaveBeenCalledTimes(2)
    batch.setTransform(new Float32Array(transform))
    batch.dispose()
    batch.setTransform(transform)
    batch.draw(pass)
    expect(device.queue.writeBuffer).toHaveBeenCalledTimes(3)
    expect(pass.draw).toHaveBeenCalledTimes(7)
  })
  it('bakes clip boxes, support trims, inverted V, color and depth into one static buffer', () => {
    const { device } = gpu()
    const layout = glyphs()
    layout.clips = new Float32Array([15, 20, 40, 50])
    layout.trims = new Uint16Array([6000, 45000, 31000, 15000])
    layout.metadata = new Float32Array([7, 0.5, 32])
    layout.metaItemSize = 3
    const batch = createVanillaSdfPipeline(device).prepare(atlas, layout, { transform })
    const [uniforms, geometry] = device.queue.writeBuffer.mock.calls.map((call) => call[2])
    expect(uniforms).toEqual(new Float32Array([...transform, 0.5, 1, 0, 0]))
    const packed = new Float32Array(geometry!.buffer)
    expect(packed.slice(0, 4)).toEqual(new Float32Array([15, 25, 25, 50]))
    expect(packed.slice(4, 8)).toEqual(
      new Float32Array([11000, 45000, 31000, 20000].map((n) => n / 65535)),
    )
    expect(new Uint8Array(packed.buffer, 32, 4)).toEqual(layout.colors)
    expect(packed[9]).toBe(0.5)
    batch.dispose()
  })
  it('shares CPU uploads until the last batch is gone and borrows GPU textures', () => {
    const { device, pass, buffers, textures } = gpu()
    const renderer = createVanillaSdfPipeline(device)
    const a = renderer.prepare(atlas, glyphs(2), { transform })
    const b = renderer.prepare(atlas, glyphs(0), { transform })
    const texture = textures[0]!
    expect(device.createTexture).toHaveBeenCalledTimes(1)
    b.draw(pass)
    a.draw(pass, 1.8)
    expect(pass.draw.mock.calls).toEqual([[4, 1]])
    a.dispose()
    a.dispose()
    expect(texture.destroy).not.toHaveBeenCalled()
    b.dispose()
    expect(texture.destroy).toHaveBeenCalledTimes(1)
    const borrowed = { destroy: vi.fn(), createView: vi.fn() }
    renderer.prepare({ ...atlas, gpuTexture: borrowed }, glyphs(), { transform }).dispose()
    expect(device.createTexture).toHaveBeenCalledTimes(1)
    expect(borrowed.destroy).not.toHaveBeenCalled()
    for (const result of buffers) expect(result.destroy).toHaveBeenCalledTimes(1)
  })
  it('validates reveal maps and releases partially allocated batches on failure', () => {
    const { device, textures, buffers } = gpu()
    const renderer = createVanillaSdfPipeline(device)
    for (const cutoffs of [[1], [3, 2]]) {
      expect(() =>
        renderer.prepare(atlas, glyphs(2), { transform, reveal: new Uint32Array(cutoffs) }),
      ).toThrow(/ordered/)
    }
    expect(() => renderer.prepare({ ...atlas, width: 5 }, glyphs(), { transform })).toThrow(/atlas/)
    expect(device.createTexture).not.toHaveBeenCalled()
    expect(() => renderer.prepare(atlas, glyphs(), { transform: [] })).toThrow(/16/)
    device.createBindGroup.mockImplementationOnce(() => {
      throw new Error('test')
    })
    expect(() => renderer.prepare(atlas, glyphs(), { transform })).toThrow('test')
    expect(device.createTexture).toHaveBeenCalledTimes(2)
    for (const result of textures) expect(result.destroy).toHaveBeenCalledTimes(1)
    for (const result of buffers) expect(result.destroy).toHaveBeenCalledTimes(1)
  })
  it('honors format, depth and sample count and falls back on synchronous devices', async () => {
    const { device, pipeline } = gpu()
    const createRenderPipelineAsync = vi.fn().mockResolvedValue(pipeline)
    await createVanillaSdfPipelineAsync(
      { ...device, createRenderPipelineAsync },
      { format: 'rgba8unorm-srgb', depthFormat: 'depth24plus', sampleCount: 4 },
    )
    expect(createRenderPipelineAsync.mock.calls[0]![0]).toMatchObject({
      multisample: { count: 4 },
      depthStencil: {
        format: 'depth24plus',
        depthCompare: 'less-equal',
        depthWriteEnabled: false,
      },
      vertex: { constants: { linearize: 1 } },
    })
    expect(device.createRenderPipeline).not.toHaveBeenCalled()
    await createVanillaSdfPipelineAsync(device)
    expect(device.createRenderPipeline).toHaveBeenCalledTimes(1)
  })
})
