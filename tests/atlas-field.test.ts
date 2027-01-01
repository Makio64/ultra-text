import { runInNewContext } from 'node:vm'
import {
  DataTexture,
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  OrthographicCamera,
  RedFormat,
  RGBAFormat,
  RepeatWrapping,
  FloatType,
  Scene,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
  type StorageBufferAttribute,
  type Texture,
  type Vector4,
} from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { applyDataTextureRuns } from '../src/atlas/appendAtlas.js'
import {
  atlasField,
  atlasVersion,
  fieldSource,
  offerGpuField,
  patchAtlasField,
} from '../src/atlas/atlasField.js'
import { TILED_MAX_TEXELS } from '../src/atlas/gpuCommon.js'
import { createGlyphGeometry } from '../src/text/geometry.js'
import { SdfTextMaterial } from '../src/text/SdfTextMaterial.js'
import type { DomLayoutSnapshot, SdfAtlas } from '../src/types.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const on = (platform: string) => vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform)

/** An atlas as the CPU encoder makes it: one byte per texel, level 0 only. */
function cpuField(width = 16, height = 8): DataTexture {
  const bytes = Uint8Array.from({ length: width * height }, (_, i) => i)
  return Object.assign(new DataTexture(bytes, width, height, RedFormat), {
    magFilter: LinearFilter,
    minFilter: LinearFilter,
  })
}

/** An atlas as the GPU encoder makes it, on a device that notes what it is asked to copy. */
function gpuField(width = 300, height = 40) {
  vi.stubGlobal('GPUBufferUsage', { COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 })
  const log: string[] = []
  const buffer = { destroy: vi.fn() }
  const copyTextureToBuffer = vi.fn(() => void log.push('copy'))
  const copyBufferToTexture = vi.fn(() => void log.push('refill'))
  const field = () => ({ mipLevelCount: 1, usage: 31, createView: vi.fn(), destroy: vi.fn() })
  const device = {
    createBuffer: vi.fn(() => buffer),
    createTexture: vi.fn(field),
    createCommandEncoder: () => ({
      copyTextureToBuffer,
      copyBufferToTexture,
      finish: () => 'commands',
    }),
    queue: { submit: vi.fn(() => void log.push('submit')) },
  }
  const data = new WeakMap<object, { buffer?: unknown }>()
  const get = (key: object) => data.get(key) ?? data.set(key, {}).get(key)!
  const texture = Object.assign(new ExternalTexture(null), {
    image: { width, height },
    format: RedFormat,
    magFilter: LinearFilter,
    minFilter: LinearFilter,
  }) as unknown as Texture
  const from = field()
  Object.assign(texture, { sourceTexture: from })
  const renderer = { backend: { device, get } } as unknown as WebGPURenderer
  offerGpuField(texture, renderer, from)
  const source = () => (texture as unknown as { sourceTexture: typeof from }).sourceTexture
  return {
    renderer,
    texture,
    from,
    source,
    device,
    buffer,
    copyTextureToBuffer,
    copyBufferToTexture,
    get,
    log,
  }
}

describe('fieldSource', () => {
  it('picks the buffer on Apple systems only', () => {
    const texture = cpuField()
    for (const platform of ['Win32', 'Linux x86_64', 'Linux armv81', 'Android', '']) {
      on(platform)
      expect(fieldSource(texture), platform).toBeUndefined()
      expect(atlasField(texture), platform).toBeUndefined()
    }
    for (const platform of ['MacIntel', 'iPhone', 'iPad']) {
      on(platform)
      expect(fieldSource(texture), platform).toBe(texture.image.data)
    }
    vi.stubGlobal('navigator', undefined)
    expect(fieldSource(texture)).toBeUndefined()
  })

  it('keeps the texture for fields that a buffer would not show the same way', () => {
    on('MacIntel')
    const change = (values: object, texture = cpuField()) => Object.assign(texture, values)
    const inner = new Uint8Array(4 + 16 * 8)
    for (const [name, texture] of Object.entries({
      'a texture of the app itself': new ExternalTexture(null),
      mipmaps: change({ minFilter: LinearMipmapLinearFilter }),
      colour: new DataTexture(new Uint8Array(16 * 8 * 4), 16, 8, RGBAFormat),
      'rows that end inside a word': cpuField(18, 8),
      'floating point texels': change({ type: FloatType }),
      'repeating texture': change({ wrapT: RepeatWrapping }),
      'bytes that start inside a word': change({
        image: { data: inner.subarray(1, 1 + 16 * 8), width: 16, height: 8 },
      }),
      'rows from the bottom up': change({ flipY: true }),
      'a very large one': cpuField(1024, TILED_MAX_TEXELS / 1024 + 1),
    }))
      expect(fieldSource(texture as Texture), name).toBeUndefined()
    expect(fieldSource(cpuField(1024, TILED_MAX_TEXELS / 1024))).toBeDefined()
    expect(fieldSource(gpuField(1024, TILED_MAX_TEXELS / 1024).texture)).toBeDefined()
    expect(fieldSource(gpuField(1024, TILED_MAX_TEXELS / 1024 + 1).texture)).toBeUndefined()
    const { texture } = gpuField()
    on('Win32')
    expect(fieldSource(texture)).toBeUndefined()
  })
})

describe('atlasField', () => {
  it('shares one buffer over the bytes of the texture', () => {
    on('MacIntel')
    const texture = cpuField()
    const { attribute, stride } = atlasField(texture)!
    expect(stride).toBe(16)
    expect(attribute.array).toBeInstanceOf(Uint32Array)
    expect(attribute.array.buffer).toBe((texture.image.data as Uint8Array).buffer)
    expect(attribute.count).toBe((16 * 8) / 4)
    expect(atlasField(texture)!.attribute).toBe(attribute)
    expect(atlasField(cpuField())!.attribute).not.toBe(attribute)

    // Other bytes in the same texture, as after a live edit that repacked the atlas.
    texture.image = { data: new Uint8Array(16 * 8), width: 16, height: 8 }
    texture.needsUpdate = true
    const next = atlasField(texture)!.attribute
    expect(next).not.toBe(attribute)
    expect(next.array.buffer).toBe((texture.image.data as Uint8Array).buffer)
  })

  it('uploads again with the texture, and after a patch', () => {
    on('MacIntel')
    const texture = cpuField()
    const { attribute } = atlasField(texture)!
    const uploads = attribute.version
    let version = atlasVersion(texture)

    patchAtlasField(texture)
    expect(attribute.version).toBe(uploads + 1)
    expect(atlasVersion(texture)).toBeGreaterThan(version)
    // The patch is on its way: the next draw asks for nothing more.
    expect(atlasField(texture)!.attribute).toBe(attribute)
    expect(attribute.version).toBe(uploads + 1)

    // The texture asked for its own upload of the same change.
    version = atlasVersion(texture)
    texture.needsUpdate = true
    patchAtlasField(texture, 1)
    atlasField(texture)
    expect(attribute.version).toBe(uploads + 2)
    expect(atlasVersion(texture)).toBeGreaterThan(version)

    // A texture that changed as a whole takes the whole buffer with it, once.
    texture.needsUpdate = true
    atlasField(texture)
    atlasField(texture)
    expect(attribute.version).toBe(uploads + 3)
    expect(attribute.updateRanges).toEqual([])

    // A texture that no text drew from a buffer has nothing to patch.
    const untouched = cpuField()
    patchAtlasField(untouched)
    expect(atlasVersion(untouched)).toBe(untouched.version)
  })

  it('frees the buffer with the texture, on an r187 without `dispose()` on attributes too', () => {
    on('MacIntel')
    for (const older of [false, true]) {
      const texture = cpuField()
      const attribute = atlasField(texture)!.attribute as StorageBufferAttribute & {
        dispose?(): void
      }
      const dispose = vi.fn()
      Object.assign(attribute, { dispose: older ? undefined : dispose })
      texture.dispose()
      expect(dispose).toHaveBeenCalledTimes(older ? 0 : 1)
      expect(atlasField(texture)!.attribute).not.toBe(attribute)
      texture.dispose()
      expect(dispose).toHaveBeenCalledTimes(older ? 0 : 1)
    }
  })

  it('takes the glyphs that a live edit adds', () => {
    on('MacIntel')
    const texture = cpuField(16, 16)
    const { attribute } = atlasField(texture)!
    const uploads = attribute.version
    const add = (renderer: object, y: number) =>
      applyDataTextureRuns(
        renderer as WebGPURenderer,
        texture,
        new Uint8Array(8 * 4).fill(200),
        8,
        4,
        [{ x: 4, y, top: 0, width: 8, height: 4, glyphs: [] }],
        1,
        0,
        16,
        16,
        0,
      )
    // Before the first draw the texture has no copy on the GPU, and uploads as a whole.
    expect(add({ backend: { get: () => undefined } }, 8)).toBe(true)
    expect((attribute.array as Uint32Array)[8 * 4 + 1]).toBe(0xc8c8c8c8)
    atlasField(texture)
    expect(attribute.version).toBe(uploads + 1)

    // Afterwards its rows are written in place. The buffer follows.
    const writeTexture = vi.fn()
    const drawn = {
      backend: { get: () => ({ texture: {} }), device: { queue: { writeTexture } } },
    }
    const version = texture.version
    expect(add(drawn, 2)).toBe(true)
    expect(writeTexture).toHaveBeenCalledOnce()
    expect(texture.version).toBe(version)
    atlasField(texture)
    expect(attribute.version).toBe(uploads + 2)
    expect((attribute.array as Uint32Array)[2 * 4 + 1]).toBe(0xc8c8c8c8)
    texture.dispose()
  })
})

describe('atlasField over a field that the GPU wrote', () => {
  it('copies the texture once, with the first text that draws with it', () => {
    on('MacIntel')
    const { renderer, texture, from, device, buffer, copyTextureToBuffer, get, log } = gpuField(
      300,
      40,
    )
    expect(log).toEqual([])
    const { attribute, stride } = atlasField(texture, renderer)!
    // Rows of a copy start at multiples of 256 bytes.
    expect(stride).toBe(512)
    expect(device.createBuffer).toHaveBeenCalledExactlyOnceWith({
      size: 512 * 40,
      usage: 128 | 8 | 4,
    })
    expect(copyTextureToBuffer).toHaveBeenCalledExactlyOnceWith(
      { texture: from },
      { buffer, bytesPerRow: 512 },
      [300, 40],
    )
    expect(log).toEqual(['copy', 'submit'])
    // The renderer binds that buffer, and has nothing of its own to upload into it.
    expect(get(attribute).buffer).toBe(buffer)
    expect(attribute.version).toBe(0)
    expect(atlasField(texture)!.attribute).toBe(attribute)
    texture.needsUpdate = true
    expect(atlasField(texture)!.attribute).toBe(attribute)
    expect(attribute.version).toBe(0)
    expect(log).toHaveLength(2)
    expect(atlasField(gpuField(256, 8).texture)!.stride).toBe(256)
  })

  it('holds the field once: the texture goes, and comes back filled for whoever asks', () => {
    on('MacIntel')
    const { texture, from, source, device, buffer, copyBufferToTexture, log } = gpuField(300, 40)
    expect(from.destroy).not.toHaveBeenCalled()
    atlasField(texture)
    // The copy is on its way to the GPU before its source goes.
    expect(log).toEqual(['copy', 'submit'])
    expect(from.destroy).toHaveBeenCalledOnce()
    expect(device.createTexture).not.toHaveBeenCalled()

    const again = source()
    expect(again).not.toBe(from)
    expect(device.createTexture).toHaveBeenCalledExactlyOnceWith({
      size: [300, 40],
      format: 'r8unorm',
      usage: from.usage,
    })
    expect(copyBufferToTexture).toHaveBeenCalledExactlyOnceWith(
      { buffer, bytesPerRow: 512 },
      { texture: again },
      [300, 40],
    )
    expect(log).toEqual(['copy', 'submit', 'refill', 'submit'])
    // From then on it stays: a renderer binds it, or live edits write into it.
    expect(source()).toBe(again)
    atlasField(texture)
    patchAtlasField(texture)
    expect(source()).toBe(again)
    expect(again.destroy).not.toHaveBeenCalled()
    expect(device.createTexture).toHaveBeenCalledOnce()

    texture.dispose()
    expect(again.destroy).toHaveBeenCalledOnce()
    expect(buffer.destroy).toHaveBeenCalledOnce()
  })

  it('keeps a texture that something asked for before the first text drew', () => {
    on('MacIntel')
    const { texture, from, source, device } = gpuField()
    expect(source()).toBe(from)
    atlasField(texture)
    expect(from.destroy).not.toHaveBeenCalled()
    expect(source()).toBe(from)
    expect(device.createTexture).not.toHaveBeenCalled()
  })

  it('leaves the texture alone where text reads it', () => {
    on('Win32')
    const { texture, from, source, log } = gpuField()
    expect(atlasField(texture)).toBeUndefined()
    patchAtlasField(texture)
    expect(from.destroy).not.toHaveBeenCalled()
    expect(source()).toBe(from)
    expect(log).toEqual([])
  })

  it('copies again after a live edit, and nothing before a text drew with it', () => {
    on('MacIntel')
    const { texture, from, source, buffer, copyTextureToBuffer, log } = gpuField(300, 40)
    patchAtlasField(texture)
    expect(log).toEqual([])
    atlasField(texture)
    // The edit asks for the texture that it writes into.
    const live = source()
    expect(live).not.toBe(from)
    copyTextureToBuffer.mockClear()
    patchAtlasField(texture)
    expect(copyTextureToBuffer).toHaveBeenCalledExactlyOnceWith(
      { texture: live },
      { buffer, bytesPerRow: 512 },
      [300, 40],
    )
    expect(log).toEqual(['copy', 'submit', 'refill', 'submit', 'copy', 'submit'])
  })

  it('releases partial GPU copies and allows a later retry', () => {
    on('MacIntel')
    const { texture, from, source, device, buffer } = gpuField()
    device.queue.submit.mockImplementationOnce(() => {
      throw new Error('copy')
    })
    expect(() => atlasField(texture)).toThrow('copy')
    expect(buffer.destroy).toHaveBeenCalledOnce()
    expect(from.destroy).not.toHaveBeenCalled()
    expect(source()).toBe(from)
    texture.dispose()
  })

  it('releases partial refills and never recreates them after disposal', () => {
    on('MacIntel')
    const { texture, source, device, from } = gpuField()
    atlasField(texture)
    const destroy = vi.fn()
    device.createTexture.mockReturnValueOnce({ ...from, destroy })
    device.queue.submit.mockImplementationOnce(() => {
      throw new Error('refill')
    })
    expect(source).toThrow('refill')
    expect(destroy).toHaveBeenCalledOnce()
    expect(source()).toBeTruthy()
    texture.dispose()
    expect(source()).toBeNull()
    expect(device.createTexture).toHaveBeenCalledTimes(2)
  })

  it('is one buffer for all renderers on its device', () => {
    on('MacIntel')
    const { renderer, texture, device, buffer, get } = gpuField()
    const data = new WeakMap<object, { buffer?: unknown }>()
    const own = (key: object) => data.get(key) ?? data.set(key, {}).get(key)!
    const second = { backend: { device, get: own } }
    const { attribute } = atlasField(texture, renderer)!
    expect(own(attribute).buffer).toBeUndefined()
    expect(atlasField(texture, second)!.attribute).toBe(attribute)
    expect(own(attribute).buffer).toBe(buffer)
    expect(get(attribute).buffer).toBe(buffer)
    expect(device.createBuffer).toHaveBeenCalledOnce()
    // A field from the CPU is uploaded by each renderer.
    const { attribute: bytes } = atlasField(cpuField(), second)!
    expect(own(bytes).buffer).toBeUndefined()
  })

  it('frees the buffer with the texture and forgets the texture', () => {
    on('MacIntel')
    const { texture, device, buffer } = gpuField()
    atlasField(texture)
    expect(buffer.destroy).not.toHaveBeenCalled()
    texture.dispose()
    texture.dispose()
    expect(buffer.destroy).toHaveBeenCalledOnce()
    expect(device.createTexture).not.toHaveBeenCalled()
    expect(atlasField(texture)).toBeUndefined()

    const unused = gpuField()
    unused.texture.dispose()
    expect(unused.buffer.destroy).not.toHaveBeenCalled()
  })
})

describe('SdfTextMaterial over a storage buffer', () => {
  const glyph = {
    key: 'A',
    character: 'A',
    fontKey: 'face',
    u0: 0,
    v0: 0,
    u1: 1,
    v1: 1,
    planeX0: 0,
    planeY0: 0,
    planeX1: 24,
    planeY1: 32,
    descent: 0,
    advance: 24,
  }
  const snapshot: DomLayoutSnapshot = {
    width: 64,
    height: 64,
    lineCount: 1,
    atlasSignature: 'A',
    glyphs: [
      {
        glyphKey: 'A',
        fontSize: 32,
        originX: 0,
        lineBottom: 0,
        advance: 24,
        block: 0,
        breakBefore: 'none',
        clip: [0, 0, 64, 64],
        color: [1, 1, 1, 1],
        sequence: 0,
        z: 0,
      },
    ],
    blocks: [],
    rects: [],
    requests: [],
  }
  const textOver = (atlas: Texture, width: number, height: number) =>
    new SdfTextMaterial({
      atlas,
      atlasWidth: width,
      atlasHeight: height,
      pxRange: 12,
      bakeSize: 32,
      motion: false,
      castShadow: false,
      tone: { model: 'macos', backdrop: '#ffffff' },
    })

  /** Builds the shaders of `material`, as the renderer does before its first draw. */
  function build(material: SdfTextMaterial, texture: Texture, storage = true) {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    const atlas: SdfAtlas = {
      texture,
      width: 64,
      height: 64,
      pxRange: 12,
      bakeSize: 32,
      mode: 'cpu',
      dispose: () => undefined,
      glyphs: new Map([['A', glyph]]),
    }
    const { geometry } = createGlyphGeometry(snapshot, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    const mesh = new Mesh(geometry, material)
    const scene = new Scene()
    scene.add(mesh)
    const camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    const builder = Object.assign(new WGSLNodeBuilder(mesh, renderer), { scene, camera, material })
    if (!storage)
      Object.assign(renderer.backend, {
        device: { limits: { maxStorageBuffersInFragmentStage: 0 } },
      })
    const built = builder as unknown as {
      context: { material: Material }
      build(): void
      vertexShader: string
      fragmentShader: string
      updateNodes: {
        updateType?: string
        isStorageBufferNode?: boolean
        value?: unknown
        update(frame: object): void
      }[]
      uniforms: Record<string, { node: { value?: unknown } }[]>
    }
    built.context.material = material
    built.build()
    const data = new WeakMap<object, object>()
    const get = (key: object) => data.get(key) ?? data.set(key, {}).get(key)!
    const frame = {
      object: mesh,
      camera,
      scene,
      renderer: {
        alpha: false,
        backend: { get },
        getClearAlpha: () => 1,
        getRenderTarget: () => null,
      },
    }
    return { built, frame, dispose: () => geometry.dispose() }
  }

  it('declares no texture type and no matrix, which are slow to compile on Metal', () => {
    on('MacIntel')
    const texture = cpuField(64, 64)
    const material = textOver(texture, 64, 64)
    const { built, dispose } = build(material, texture)
    expect(built.fragmentShader).toContain('sdfField')
    expect(built.fragmentShader).toMatch(/var<storage, ?read> /)
    expect(built.fragmentShader).not.toMatch(/texture_2d|textureSample|: sampler/)
    expect(built.vertexShader + built.fragmentShader).not.toMatch(/mat[234]x[234]/)
    dispose()

    on('Win32')
    const plain = cpuField(64, 64)
    const sampled = textOver(plain, 64, 64)
    const usual = build(sampled, plain)
    expect(usual.built.fragmentShader).toMatch(/textureSample\(/)
    expect(usual.built.fragmentShader).not.toContain('sdfField')
    usual.dispose()
    for (const thing of [material, sampled, texture, plain]) thing.dispose()
  })

  it('keeps the texture when the renderer has no storage buffers in the fragment stage', () => {
    on('MacIntel')
    for (const first of [true, false]) {
      const texture = cpuField(64, 64)
      const material = textOver(texture, 64, 64)
      for (const storage of [first, !first]) {
        const { built, dispose } = build(material, texture, storage)
        expect(built.fragmentShader.includes('sdfField')).toBe(storage)
        expect(built.fragmentShader.includes('textureSample(')).toBe(!storage)
        dispose()
      }
      material.dispose()
      texture.dispose()
    }
  })

  it('mixes the texels around a point as a linear sampler does', () => {
    on('MacIntel')
    const [width, height] = [40, 12]
    const texture = cpuField(width, height)
    const bytes = (texture.image as { data: Uint8Array }).data
    for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 151 + (i >> 3) * 67) & 255
    const material = textOver(texture, width, height)
    const { built, dispose } = build(material, texture)
    const code = built.fragmentShader
    const read = code.slice(
      code.indexOf('let fw='),
      code.indexOf('let d=mix(fa,fb,fr.y)/255.0;') + 'let d=mix(fa,fb,fr.y)/255.0;'.length,
    )
    expect(code).toContain('let fg=clamp(')
    const [, buffer] = /f32\(\((\S+?)\[fi.y\*/.exec(read)!
    const [, stride] = /let fw=(\S+?)>>2u/.exec(read)!
    // Run the shader's own addressing, unpacking and interpolation for both row pitches.
    const sample = runInNewContext(
      `(words, stride, fg, fs) => {
       const vec2u = ({ x, y }) => ({ x: Math.floor(x), y: Math.floor(y) })
       const fract = ({ x, y }) => ({ x: x - Math.floor(x), y: y - Math.floor(y) })
       const next = (i, s) => ({ x: Math.min(i.x+1, s.x-1), y: Math.min(i.y+1, s.y-1) })
       const f32 = Number
       const mix = (a, b, t) => a + (b - a) * t
       ${read
         .replaceAll(buffer!, 'words')
         .replaceAll(stride!, 'stride')
         .replace('min(fi+1u,vec2u(fs)-1u)', 'next(fi,fs)')
         .replaceAll('>>', '>>>')
         .replace(/\b(\d+)u\b/g, '$1')}
       return d
      }`,
    ) as (
      words: Uint32Array,
      stride: number,
      fg: { x: number; y: number },
      fs: { x: number; y: number },
    ) => number
    for (const row of [width, 64]) {
      const field = new Uint8Array(row * height)
      for (let y = 0; y < height; y++)
        field.set(bytes.subarray(y * width, (y + 1) * width), y * row)
      const words = new Uint32Array(field.buffer)
      const texel = (x: number, y: number) => field[y * row + x]! / 255
      for (let y = 0; y <= height - 1; y += 0.25)
        for (let x = 0; x <= width - 1; x += 0.1875) {
          const i = Math.floor(x),
            j = Math.floor(y)
          const u = x - i,
            v = y - j
          const right = Math.min(i + 1, width - 1)
          const below = Math.min(j + 1, height - 1)
          const linear =
            (texel(i, j) * (1 - u) + texel(right, j) * u) * (1 - v) +
            (texel(i, below) * (1 - u) + texel(right, below) * u) * v
          const got = sample(words, row, { x, y }, { x: width, y: height })
          expect(got, `${x} ${y} ${row}`).toBeCloseTo(linear, 6)
        }
    }
    dispose()
    material.dispose()
    texture.dispose()
  })

  it('has a program of its own, which each draw feeds with the buffer of its atlas', () => {
    on('MacIntel')
    const texture = cpuField(64, 64)
    const other = cpuField(128, 32)
    const mipmapped = Object.assign(cpuField(64, 64), { minFilter: LinearMipmapLinearFilter })
    const material = textOver(texture, 64, 64)
    const second = textOver(other, 128, 32)
    const sampled = textOver(mipmapped, 64, 64)
    const { texture: written } = gpuField(300, 40)
    const third = textOver(written, 300, 40)
    expect(second.customProgramCacheKey()).toBe(material.customProgramCacheKey())
    // The same program for an atlas from the GPU: a second visit has no other shader to compile.
    expect(third.customProgramCacheKey()).toBe(material.customProgramCacheKey())
    expect(sampled.customProgramCacheKey()).not.toBe(material.customProgramCacheKey())

    const { built, frame, dispose } = build(material, texture)
    const feed = built.updateNodes.find((n) => n.updateType === 'object' && n.isStorageBufferNode)!
    const values = () => built.uniforms['fragment']!.map(({ node }) => node.value)
    const has = (width: number, height: number, stride: number) => {
      expect(values().some((v) => (v as Vector4).x === width && (v as Vector4).y === height)).toBe(
        true,
      )
      expect(values()).toContain(stride)
    }
    feed.update({ ...frame, material })
    expect(feed.value).toBe(atlasField(texture)!.attribute)
    feed.update({ ...frame, material: second })
    expect(feed.value).toBe(atlasField(other)!.attribute)
    has(128, 32, 128)
    feed.update({ ...frame, material: third })
    expect(feed.value).toBe(atlasField(written)!.attribute)
    has(300, 40, 512)

    // `compileAsync()` can still come to a text whose atlas has gone meanwhile.
    written.dispose()
    expect(() => {
      feed.update({ ...frame, material: third })
    }).not.toThrow()

    // The renderer refreshes an object when the revision it reads from the material moves.
    const revision = () => (material as unknown as { shininess: number }).shininess
    const before = revision()
    expect(revision()).toBe(before)
    patchAtlasField(texture)
    expect(revision()).toBeGreaterThan(before)

    dispose()
    for (const thing of [material, second, third, sampled, texture, other, mipmapped])
      thing.dispose()
  })
})
