import {
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  WebGPUBackend,
  type WebGPURenderer,
} from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi, type Mock } from 'vitest'

import { appendGlyphs } from '../src/atlas/appendAtlas.js'
import { encodeColorBand } from '../src/atlas/colorGlyphs.js'
import { createColorLayer } from '../src/atlas/colorTexture.js'
import { buildSdfAtlas } from '../src/atlas/buildAtlas.js'
import { gpuAtlasDevices } from '../src/atlas/coldAtlas.js'
import { COLOR_BLEED_WGSL, encodeGpuColorBleed } from '../src/atlas/gpuColorBleed.js'
import { clearDeviceMipPipelines, prepareMipPipelineAsync } from '../src/atlas/gpuMipmaps.js'
import { buildGpuSdfAtlas, encodeGpuSdf } from '../src/atlas/gpuEncode.js'
import { encodeGpuAtlasPatch, encodeGpuSdfPatch } from '../src/atlas/gpuPatch.js'
import { prepareAtlasDevicePasses, prepareAtlasPasses } from '../src/atlas/gpuAtlas.js'
import {
  canUseGpuColorBleed,
  SEED_RING_BYTES,
  seedRing,
  getJfaDeviceCache,
  openErrorScopes,
  registerDeferredColorBleed,
  selectAtlasMode,
} from '../src/atlas/gpuCommon.js'
import {
  createGpuPool,
  destroyDeviceGpuPool,
  getDeviceGpuPool,
  getGpuPoolStats,
  POOL_IDLE_TRIM_MS,
  POOL_RING_BYTES,
  poolSizeClass,
  trimDeviceGpuPool,
} from '../src/atlas/gpuUpload.js'
import { buildSepWgsl, buildTiledWgsl } from '../src/atlas/jfaWgslCore.js'
import type { ShapeRows } from '../src/atlas/rasterize.js'
import type { RasterAtlas, SdfAtlas } from '../src/types.js'

const buildCpuSdfAtlas = vi.hoisted(() => vi.fn<() => Promise<SdfAtlas>>())
vi.mock('../src/atlas/cpuAtlas.js', () => ({ buildCpuSdfAtlas }))

const BUFFER_USAGE = { COPY_DST: 8, UNIFORM: 64, STORAGE: 128 }
const TEXTURE_USAGE = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 }

beforeEach(() => {
  vi.stubGlobal('GPUBufferUsage', BUFFER_USAGE)
  vi.stubGlobal('GPUTextureUsage', TEXTURE_USAGE)
})
afterEach(() => vi.unstubAllGlobals())

/** The 2D context of a test canvas: logs what an upload does to it, with the state it used. */
interface FakeContext2d {
  calls: string[]
  globalCompositeOperation: string
  fillStyle: string
  save(): void
  restore(): void
  resetTransform(): void
  fillRect(x: number, y: number, width: number, height: number): void
}

function fakeContext2d(): FakeContext2d {
  const calls: string[] = []
  const context: FakeContext2d = {
    calls,
    globalCompositeOperation: 'source-over',
    fillStyle: '#606060',
    save: () => void calls.push('save'),
    // As a real context does, `restore()` drops the state set since `save()`.
    restore: () => {
      context.globalCompositeOperation = 'source-over'
      context.fillStyle = '#606060'
      calls.push('restore')
    },
    resetTransform: () => void calls.push('resetTransform'),
    fillRect: (x, y, width, height) =>
      void calls.push(
        `fill ${context.globalCompositeOperation} ${context.fillStyle} ${x},${y} ${width}x${height}`,
      ),
  }
  return context
}

function raster(width: number, height: number, pxRange = 4): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = fakeContext2d()
  canvas.getContext = (() => context) as unknown as HTMLCanvasElement['getContext']
  return { canvas, width, height, bakeSize: 32, pxRange, glyphs: new Map() }
}

const context2dOf = (canvas: HTMLCanvasElement) =>
  canvas.getContext('2d') as unknown as FakeContext2d

// The WebGPU defaults of a device without 'core-features-and-limits' (Chrome 155 reports these).
const compatLimits = {
  maxBufferSize: 268435456,
  maxStorageBufferBindingSize: 134217728,
  maxComputeInvocationsPerWorkgroup: 128,
  maxComputeWorkgroupSizeX: 128,
  maxComputeWorkgroupSizeY: 128,
  maxStorageBuffersPerShaderStage: 8,
  maxStorageBuffersInFragmentStage: 4,
  maxTextureDimension2D: 4096,
}

interface FakeBuffer {
  size: number
  usage: number
  destroy: Mock<() => void>
}

interface FakeTexture {
  size: [number, number]
  format: string
  usage: number
  mipLevelCount: number
  createView: Mock<(descriptor?: object) => object>
  destroy: Mock<() => void>
}

interface FakeBindGroup {
  layout: string
  entries: { binding: number; resource: unknown }[]
}

type ErrorFilter = 'validation' | 'out-of-memory' | 'internal'

/**
 * A device that logs its calls in `events` and keeps what it made. Its error scopes answer
 * through `report`, which sees each filter as it is popped.
 */
function fakeDevice() {
  const events: string[] = []
  const buffers: FakeBuffer[] = []
  const textures: FakeTexture[] = []
  const bindGroups: FakeBindGroup[] = []
  const dispatches: [number, number][] = []
  const scissors: number[][] = []
  const loadOps: string[] = []
  const scopes: ErrorFilter[] = []
  const report = vi.fn<(filter: ErrorFilter) => Promise<{ message: string } | null>>(() =>
    Promise.resolve(null),
  )
  const pipeline = (entryPoint: string) => ({
    entryPoint,
    getBindGroupLayout: (index: number) => `${entryPoint} layout ${index}`,
  })
  const pass = () => ({
    setPipeline: (made: { getBindGroupLayout(index: number): unknown; entryPoint?: string }) =>
      void events.push(made.entryPoint ?? ''),
    setBindGroup: vi.fn(),
    dispatchWorkgroups: (x: number, y: number) => {
      dispatches.push([x, y])
      events.push('dispatch')
    },
    draw: () => void events.push('draw'),
    end: () => void events.push('end'),
  })
  const device = {
    limits: compatLimits as Partial<typeof compatLimits>,
    createSampler: vi.fn(() => ({})),
    createShaderModule: vi.fn((descriptor: { code: string }) => ({ code: descriptor.code })),
    createComputePipeline: vi.fn((descriptor: { compute: { entryPoint: string } }) =>
      pipeline(descriptor.compute.entryPoint),
    ),
    createRenderPipeline: vi.fn((descriptor: { fragment: { entryPoint: string } }) =>
      pipeline(descriptor.fragment.entryPoint),
    ),
    createBuffer: vi.fn((descriptor: { size: number; usage: number }) => {
      const buffer = { ...descriptor, destroy: vi.fn(() => void events.push('destroy buffer')) }
      buffers.push(buffer)
      return buffer
    }),
    createTexture: vi.fn(
      (descriptor: {
        size: [number, number]
        format: string
        usage: number
        mipLevelCount?: number
      }) => {
        const texture: FakeTexture = {
          ...descriptor,
          mipLevelCount: descriptor.mipLevelCount ?? 1,
          createView: vi.fn((view?: object) => ({ texture: descriptor.format, ...view })),
          destroy: vi.fn(() => void events.push(`destroy ${descriptor.format}`)),
        }
        textures.push(texture)
        return texture
      },
    ),
    createBindGroup: vi.fn((descriptor: FakeBindGroup) => {
      bindGroups.push(descriptor)
      return descriptor
    }),
    createCommandEncoder: vi.fn(() => ({
      copyTextureToBuffer: vi.fn(() => void events.push('copy to buffer')),
      copyTextureToTexture: vi.fn(() => void events.push('copy to texture')),
      beginComputePass: vi.fn(() => {
        events.push('compute pass')
        return pass()
      }),
      beginRenderPass: vi.fn((desc?: { colorAttachments: { loadOp: string }[] }) => {
        events.push('render pass')
        loadOps.push(...(desc?.colorAttachments ?? []).map(({ loadOp }) => loadOp))
        return {
          ...pass(),
          setScissorRect: (...rect: number[]) => void scissors.push(rect),
        }
      }),
      finish: () => 'commands',
    })),
    queue: {
      writeBuffer: vi.fn(
        (_buffer: unknown, _offset: number, _data: Int32Array) => void events.push('write params'),
      ),
      writeTexture: vi.fn(),
      copyExternalImageToTexture: vi.fn(() => void events.push('upload')),
      submit: vi.fn(() => void events.push('submit')),
    },
    pushErrorScope: vi.fn((filter: ErrorFilter) => {
      scopes.push(filter)
      events.push(`push ${filter}`)
    }),
    popErrorScope: vi.fn(() => {
      const filter = scopes.pop()
      if (!filter) return Promise.reject(new Error('empty error scope stack'))
      events.push(`pop ${filter}`)
      return report(filter)
    }),
  }
  return {
    device,
    events,
    buffers,
    textures,
    bindGroups,
    dispatches,
    scissors,
    loadOps,
    scopes,
    report,
  }
}

/** A WebGPU backend around a fake device, with three's mip pass mocked. */
function rendererHarness() {
  const fake = fakeDevice()
  const backend = Object.create(WebGPUBackend.prototype) as WebGPUBackend
  const generateMipmaps = vi.fn()
  Object.assign(backend, { isWebGPUBackend: true, device: fake.device, generateMipmaps })
  const initTexture = vi.fn()
  const renderer = {
    backend,
    getMaxAnisotropy: () => 16,
    init: vi.fn(() => Promise.resolve()),
    initTexture,
  } as unknown as WebGPURenderer
  return { renderer, generateMipmaps, initTexture, ...fake }
}

// Both the field and its upload have one channel. Only the field is ever copied from.
const output = (h: ReturnType<typeof rendererHarness>) =>
  h.textures.find(
    (texture) => texture.format === 'r8unorm' && texture.usage & TEXTURE_USAGE.COPY_SRC,
  )!

/** The upload textures a device made: one channel, bound to the passes, never copied from. */
const uploadsOf = (h: { textures: FakeTexture[] }) =>
  h.textures.filter(
    (texture) =>
      texture.format === 'r8unorm' &&
      (texture.usage & (TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_SRC)) ===
        TEXTURE_USAGE.TEXTURE_BINDING,
  )

describe('buildGpuSdfAtlas', () => {
  it('dispatches the 2-pass separable passes on compat limits with partial-tile coverage', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    // sepHorizMain dispatches 64x1 workgroups per row: [ceil(17 / 64), 33], then fullscreen resolveFrag.
    expect(h.dispatches).toEqual([[1, 33]])
    atlas.dispose()
  })

  it('uploads coverage as one channel: white inside the drawn alpha, then a premultiplied copy', async () => {
    // Text is drawn mid grey, so coverage is the canvas's alpha. The upload turns every colour
    // channel into that alpha (the canvas is premultiplied) and copies red alone: a quarter of
    // an RGBA upload, for the same bytes of coverage.
    const h = rendererHarness()
    const input = raster(17, 33)
    const context = context2dOf(input.canvas)
    const seen: string[][] = []
    h.device.queue.copyExternalImageToTexture.mockImplementation(() => {
      seen.push([...context.calls])
      h.events.push('upload')
    })
    const atlas = await buildGpuSdfAtlas(h.renderer, input)
    // The fill comes before the copy, at the canvas's own scale, and leaves the painter's state
    // (its fill colour and compositing) as it found it.
    expect(seen).toEqual([['save', 'resetTransform', 'fill source-atop #fff 0,0 17x33', 'restore']])
    expect([context.globalCompositeOperation, context.fillStyle]).toEqual([
      'source-over',
      '#606060',
    ])
    const [upload] = uploadsOf(h)
    expect(upload!.format).toBe('r8unorm')
    expect(upload!.usage).toBe(
      TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.RENDER_ATTACHMENT,
    )
    expect(h.device.queue.copyExternalImageToTexture).toHaveBeenCalledExactlyOnceWith(
      { source: input.canvas, flipY: false },
      { texture: upload, premultipliedAlpha: true },
      [17, 33],
    )
    // Every pass reads that channel.
    const codes = h.device.createShaderModule.mock.calls.map(([module]) => module.code)
    const readers = codes.filter((code) => code.includes('textureLoad(rt,'))
    expect(readers.length).toBeGreaterThan(0)
    for (const code of readers) {
      expect(code).toContain('textureLoad(rt,vec2i(x,y),0).r,255.0')
      expect(code).not.toContain('textureLoad(rt,vec2i(x,y),0).a')
    }
    destroyDeviceGpuPool(h.device)
    atlas.dispose()

    // Strips whiten what they copy, each before its own copy: the margins they share are
    // filled twice, which changes nothing (white inside the same alpha).
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const hWide = rendererHarness()
    hWide.device.limits = {
      ...compatLimits,
      maxComputeInvocationsPerWorkgroup: 256,
      maxStorageBuffersPerShaderStage: 0,
    }
    Object.assign(hWide.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const wide = raster(2048, 640, 12)
    const wideContext = context2dOf(wide.canvas)
    const fillsAtCopy: string[] = []
    hWide.device.queue.copyExternalImageToTexture.mockImplementation(() => {
      fillsAtCopy.push(wideContext.calls.filter((call) => call.startsWith('fill ')).at(-1)!)
      hWide.events.push('upload')
    })
    const wideAtlas = await buildGpuSdfAtlas(hWide.renderer, wide)
    expect(fillsAtCopy).toEqual([
      'fill source-atop #fff 0,0 520x640',
      'fill source-atop #fff 504,0 528x640',
      'fill source-atop #fff 1016,0 528x640',
      'fill source-atop #fff 1528,0 520x640',
    ])
    expect(wideContext.calls.filter((call) => call.startsWith('fill '))).toHaveLength(4)
    destroyDeviceGpuPool(hWide.device)
    wideAtlas.dispose()
  })

  it('uploads, runs horizontal separable pass and resolves in one submission, then releases transients', async () => {
    const h = rendererHarness()
    const input = raster(17, 33)
    const atlas = await buildGpuSdfAtlas(h.renderer, input)
    const upload = uploadsOf(h)[0]!
    expect(h.device.queue.copyExternalImageToTexture).toHaveBeenCalledWith(
      { source: input.canvas, flipY: false },
      { texture: upload, premultipliedAlpha: true },
      [17, 33],
    )
    expect(h.events.slice(h.events.indexOf('upload'))).toEqual([
      'upload',
      'write params',
      'compute pass',
      'sepHorizMain',
      'dispatch',
      'end',
      'render pass',
      'resolveFrag',
      'draw',
      'end',
      'submit',
      'pop internal',
      'pop out-of-memory',
      'pop validation',
      'destroy r8unorm',
      'destroy buffer',
      'destroy buffer',
    ])
    expect(h.events).not.toContain('copy to buffer')
    expect(h.device.queue.submit).toHaveBeenCalledOnce()
    // First (cold) build uses exact upload dimensions and destroys all transients immediately.
    expect(h.buffers.map((buffer) => [buffer.size, buffer.usage])).toEqual([
      [17 * 33 * 4, BUFFER_USAGE.STORAGE],
      [POOL_RING_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST],
    ])
    expect(upload.size).toEqual([17, 33])
    expect(upload.usage).toBe(
      TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.RENDER_ATTACHMENT,
    )
    expect(output(h).destroy).not.toHaveBeenCalled()
    expect(upload.destroy).toHaveBeenCalledOnce()
    for (const buffer of h.buffers) expect(buffer.destroy).toHaveBeenCalledOnce()
    expect(getGpuPoolStats(h.device)).toMatchObject({ live: 0, idle: 0 })
    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it.each([1, 64, 65, 2048])(
    'allocates exact seed buffer for %i-texel width on cold build without row padding or texture copy',
    async (width) => {
      const h = rendererHarness()
      const atlas = await buildGpuSdfAtlas(h.renderer, raster(width, 3))
      expect(h.events).not.toContain('copy to buffer')
      expect(h.buffers[0]!.size).toBe(Math.max(256, width * 3 * 4))
      expect(h.buffers[0]!.size).toBeGreaterThanOrEqual(width * 3 * 4)
      expect(h.buffers[1]!.size).toBe(POOL_RING_BYTES)
      const params = h.device.queue.writeBuffer.mock.calls[0]![2]
      // width, height, radius (ceil(4 * 0.5) + 1 = 3), then 1 / pxRange as f32.
      expect([...params.subarray(0, 3)]).toEqual([width, 3, 3])
      expect(new Float32Array(params.buffer, 12, 1)[0]).toBe(0.25)
      for (const buffer of h.buffers) expect(buffer.destroy).toHaveBeenCalledOnce()
      destroyDeviceGpuPool(h.device)
      atlas.dispose()
    },
  )

  it('wires the single intermediate seed buffer slice between sepHorizMain and resolveFrag', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(40, 20, 32))
    const params = h.device.queue.writeBuffer.mock.calls[0]![2]
    expect([...params.subarray(0, 3)]).toEqual([40, 20, 17])
    expect(new Float32Array(params.buffer, 12, 1)[0]).toBe(1 / 32)
    const [seed, uniforms] = h.buffers
    const [horiz, resolve] = h.bindGroups
    expect(horiz!.entries[0]!.resource).toEqual({ buffer: uniforms, offset: 0, size: 32 })
    expect(horiz!.entries[1]!.resource).toEqual({ texture: 'r8unorm' })
    expect(horiz!.entries[2]!.resource).toEqual({ buffer: seed, offset: 0, size: 40 * 20 * 4 })
    expect(resolve!.entries[0]!.resource).toEqual({ buffer: uniforms, offset: 0, size: 32 })
    expect(resolve!.entries[1]!.resource).toEqual({ buffer: seed, offset: 0, size: 40 * 20 * 4 })
    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('makes its shader module and pipelines once per device, whatever the atlas size', async () => {
    const h = rendererHarness()
    const atlases = await Promise.all([
      buildGpuSdfAtlas(h.renderer, raster(17, 33)),
      buildGpuSdfAtlas(h.renderer, raster(48, 35, 32)),
    ])
    atlases.push(await buildGpuSdfAtlas(h.renderer, raster(5, 7, 12)))
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    expect(h.device.createShaderModule.mock.calls[0]![0].code).toBe(buildSepWgsl(8, false, false))
    expect(h.device.createComputePipeline).toHaveBeenCalledTimes(1)
    expect(h.device.createRenderPipeline).toHaveBeenCalledOnce()
    for (const atlas of atlases) atlas.dispose()
    const other = rendererHarness()
    ;(await buildGpuSdfAtlas(other.renderer, raster(4, 4))).dispose()
    expect(other.device.createShaderModule).toHaveBeenCalledOnce()
  })

  it('wraps the field in an ExternalTexture that the atlas disposes once', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    const texture = atlas.texture as ExternalTexture
    expect(texture).toBeInstanceOf(ExternalTexture)
    expect(texture.sourceTexture).toBe(output(h))
    expect(texture.colorSpace).toBe(NoColorSpace)
    // The public texture metadata must describe the owned r8unorm field, so Three samples
    // one channel and preserves the atlas's scalar shader bindings across backends.
    expect(texture.format).toBe(RedFormat)
    expect([texture.minFilter, texture.magFilter, texture.generateMipmaps]).toEqual([
      LinearFilter,
      LinearFilter,
      false,
    ])
    expect(texture.image).toEqual({ width: 17, height: 33 })
    expect(atlas).toMatchObject({ width: 17, height: 33, pxRange: 4, bakeSize: 32, mode: 'gpu' })
    expect(output(h).mipLevelCount).toBe(1)
    expect(output(h).usage).toBe(
      TEXTURE_USAGE.RENDER_ATTACHMENT |
        TEXTURE_USAGE.TEXTURE_BINDING |
        TEXTURE_USAGE.COPY_SRC |
        TEXTURE_USAGE.COPY_DST,
    )
    const disposed = vi.fn()
    texture.addEventListener('dispose', disposed)
    atlas.dispose()
    atlas.dispose()
    expect(disposed).toHaveBeenCalledOnce()
    expect(output(h).destroy).toHaveBeenCalledOnce()
    expect(h.generateMipmaps).not.toHaveBeenCalled()
  })

  it("asks three's mip pass for the full chain when mipmaps are requested", async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(300, 40), {
      mipmaps: true,
      anisotropy: 32,
    })
    const texture = atlas.texture
    expect(output(h).mipLevelCount).toBe(9)
    // The material keeps whole quads over a texture that says it has mipmaps.
    expect(texture.generateMipmaps).toBe(true)
    expect(texture.minFilter).toBe(LinearMipmapLinearFilter)
    expect(texture.anisotropy).toBe(16)
    expect(h.initTexture).toHaveBeenCalledWith(texture)
    expect(h.generateMipmaps).toHaveBeenCalledWith(texture)
    // Level 0 only: the resolve writes one level and three fills the rest after it.
    expect(output(h).createView).toHaveBeenCalledWith({ mipLevelCount: 1 })
    atlas.dispose()
  })

  it.each(['initTexture', 'generateMipmaps'] as const)(
    'releases the texture when %s fails before the atlas is returned',
    async (method) => {
      const h = rendererHarness()
      let texture: SdfAtlas['texture'] | undefined
      const disposed = vi.fn()
      h.initTexture.mockImplementation((value: SdfAtlas['texture']) => {
        texture = value
        texture.addEventListener('dispose', disposed)
        if (method === 'initTexture') throw new Error('mip setup failed')
      })
      if (method === 'generateMipmaps') {
        h.generateMipmaps.mockImplementation(() => {
          throw new Error('mip setup failed')
        })
      }
      await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33), { mipmaps: true })).rejects.toThrow(
        'mip setup failed',
      )
      expect(texture).toBeInstanceOf(ExternalTexture)
      expect(disposed).toHaveBeenCalledOnce()
      expect(output(h).destroy).toHaveBeenCalledOnce()
      destroyDeviceGpuPool(h.device)
      for (const made of [...h.buffers, ...h.textures]) expect(made.destroy).toHaveBeenCalledOnce()
    },
  )

  it('rejects and releases a mipmapped atlas when the device rejects its mip pass', async () => {
    const h = rendererHarness()
    h.generateMipmaps.mockImplementation(() => {
      h.report.mockImplementationOnce(() => Promise.resolve({ message: 'mip pass failed' }))
    })
    await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33), { mipmaps: true })).rejects.toThrow(
      'mip pass failed',
    )
    expect(h.scopes).toEqual([])
    expect(output(h).destroy).toHaveBeenCalledOnce()
    destroyDeviceGpuPool(h.device)
    for (const made of [...h.buffers, ...h.textures]) expect(made.destroy).toHaveBeenCalledOnce()
  })

  it('carries the rows of monochrome shapes from the raster to the atlas', async () => {
    const h = rendererHarness()
    const shaped: RasterAtlas & ShapeRows = { ...raster(17, 33), shapeTop: 12 }
    const atlas = await buildGpuSdfAtlas(h.renderer, shaped)
    expect(atlas.shapeTop).toBe(12)
    atlas.dispose()
  })

  it('runs on the compatibility-mode default limits', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(2048, 2048, 12))
    expect(atlas.mode).toBe('gpu')
    atlas.dispose()
  })

  it('uses only a uniform buffer for the tiled path on devices with small storage limits', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = {
      ...compatLimits,
      maxBufferSize: 32,
      maxStorageBufferBindingSize: 32,
      maxStorageBuffersPerShaderStage: 0,
    }
    Object.assign(h.device, { features: new Set(['texture-formats-tier1']) })
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(129, 65, 12))
    expect(h.buffers.map((buffer) => buffer.size)).toEqual([32])
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
    await expect(buildGpuSdfAtlas(h.renderer, raster(129, 65, 24))).rejects.toThrow(
      'maxStorageBuffersPerShaderStage',
    )
  })

  it('starts no compute pass for a last band whose seeds are all in the ring already', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(1448, 1448, 24))
    const count = (name: string) => h.events.filter((event) => event === name).length
    expect(h.dispatches.length).toBeGreaterThan(1)
    expect(count('render pass')).toBe(h.dispatches.length + 1)
    expect(count('compute pass')).toBe(h.dispatches.length)
    atlas.dispose()
  })

  it('upgrades to 16x16 workgroups and single-dispatch tiledStoreMain when direct store and pxRange <= 32 apply', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = {
      ...compatLimits,
      maxComputeInvocationsPerWorkgroup: 256,
      maxStorageBuffersInFragmentStage: 0,
    }
    const tier1Features = { has: (name: string) => name === 'texture-formats-tier1' }
    Object.assign(h.device, {
      features: tier1Features,
    })
    // Small/medium tier-1 pxRange <= 12 uses single-dispatch tiledStoreMain with zero storage buffer.
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33, 12))
    expect(h.dispatches).toEqual([[2, 3]])
    expect(h.buffers.map((buffer) => [buffer.size, buffer.usage])).toEqual([
      [POOL_RING_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST],
    ])
    expect(h.bindGroups[0]!.entries[1]!.resource).toEqual({ texture: 'r8unorm' })
    expect(h.events).not.toContain('copy to buffer')
    expect(h.device.createComputePipeline).toHaveBeenCalledTimes(1)
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain'])
    expect(h.device.createRenderPipeline).not.toHaveBeenCalled()
    expect(h.events).toContain('tiledStoreMain')
    expect(h.events).not.toContain('render pass')
    expect(output(h).usage).toBe(
      TEXTURE_USAGE.RENDER_ATTACHMENT |
        TEXTURE_USAGE.TEXTURE_BINDING |
        TEXTURE_USAGE.COPY_SRC |
        TEXTURE_USAGE.COPY_DST |
        8,
    )
    atlas.dispose()

    // pxRange = 4 small atlas reuses tiledStoreMain.
    const a4 = await buildGpuSdfAtlas(h.renderer, raster(17, 33, 4))
    a4.dispose()
    expect(h.device.createComputePipeline).toHaveBeenCalledTimes(1)

    // Large tier-1 pxRange <= 12 (> 1_048_576 texels) upgrades to 2-pass sepHorizPx12 + sepVertPx12.
    const aLarge = await buildGpuSdfAtlas(h.renderer, raster(1024, 1088, 12))
    // 1024 rows of seeds in 4 MiB, 992 rows to a band: whole workgroups that leave room for the
    // rows read past each edge.
    expect(h.dispatches.slice(-4)).toEqual([
      [16, 250],
      [64, 62],
      [16, 22],
      [64, 6],
    ])
    aLarge.dispose()

    // pxRange = 24..40 uses the 2-pass wide separable pipelines on tier-1 when storage fits.
    for (const range of [24, 32, 40]) {
      const a = await buildGpuSdfAtlas(h.renderer, raster(17, 33, range))
      a.dispose()
    }
    expect(h.device.createShaderModule.mock.calls.map(([desc]) => desc.code)).toEqual([
      buildTiledWgsl(16),
      buildSepWgsl(16, true, true),
      buildSepWgsl(16, false, true),
    ])
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain', 'sepHorizPx12', 'sepVertPx12', 'sepHorizMain', 'sepVertStoreMain'])
    expect(h.events).toContain('sepVertStoreMain')

    const hWide = rendererHarness()
    hWide.device.limits = h.device.limits
    Object.assign(hWide.device, { features: tier1Features })
    const atlas40 = await buildGpuSdfAtlas(hWide.renderer, raster(17, 33, 40))
    expect(hWide.dispatches).toEqual([
      [1, 33],
      [2, 3],
    ])
    expect(hWide.buffers).toHaveLength(2)
    expect(
      hWide.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['sepHorizMain', 'sepVertStoreMain'])
    expect(hWide.events).toContain('sepVertStoreMain')
    atlas40.dispose()
  })

  it('unpacks seeds without a shift-pair sign extension, which Mali-G715 compiles to 0', () => {
    for (const dim of [8, 16] as const) {
      for (const directStore of [true, false]) {
        const wgsl = buildSepWgsl(dim, false, directStore) + buildTiledWgsl(dim)
        expect(wgsl).not.toMatch(/<<\s*\d+u?\s*\)\s*>>/)
        expect(wgsl).toContain('^0x4000)-0x4000')
      }
    }
    // mask, xor and subtract read the same 15-bit signed x as the shift pair did
    for (let low = 0; low < 0x10000; low++) {
      expect((((low >> 1) & 0x7fff) ^ 0x4000) - 0x4000).toBe((low << 16) >> 17)
    }
  })

  it('runs exact separable Gustavson EDT identically across 8x8/16x16 tiled and 2-pass modes under 16 KiB shared memory', () => {
    for (const dim of [8, 16] as const) {
      const wgsl =
        buildTiledWgsl(dim) + buildSepWgsl(dim, false, true) + buildSepWgsl(dim, true, true)
      expect(wgsl).toContain('fn sepHorizMain(')
      expect(wgsl).toContain('fn sepVertStoreMain(')
      expect(wgsl).toContain('fn tiledStoreMain(')
      expect(wgsl).toMatch(/texture_storage_2d<r8unorm, write>/)
      expect(wgsl).toMatch(/var rt:texture_2d<f32>/)
      expect(wgsl).toContain('textureLoad(rt,')
      expect(wgsl).not.toMatch(/textureSample|var<storage,read> rw/)
      // Verify workgroup storage stays under the 16 KiB WebGPU minimum for all tiled kernels.
      const arrSize = (name: string): number =>
        Number(new RegExp(`var<workgroup>\\s+${name}:array<u32,(\\d+)>`).exec(wgsl)![1])
      const tiled12Bytes = (arrSize('wb12') + arrSize('ws12')) * 4 + 192
      expect(tiled12Bytes).toBeLessThanOrEqual(8000)
      if (dim === 16) {
        const sepVertBytes = arrSize('vs') * 4 + 128
        const sepHoriz12Bytes = (arrSize('ha12') + arrSize('hs12')) * 4 + 16
        const sepVert12Bytes = arrSize('vs12') * 4 + 64
        expect(sepVertBytes).toBeLessThanOrEqual(4096)
        expect(sepHoriz12Bytes).toBeLessThanOrEqual(4096)
        expect(sepVert12Bytes).toBeLessThanOrEqual(4096)
      }
    }

    const UNSEEDED_OUT = 0x7ffffffe
    const UNSEEDED_IN = 0x7fffffff
    const packSeed = (qx: number, qy: number, inside: boolean): number =>
      (((qy & 0xffff) << 16) | ((qx & 0x7fff) << 1) | (inside ? 1 : 0)) >>> 0
    const decodeSigned15 = (raw: number): [number, number] => {
      const rs = raw | 0
      return [(((rs >> 1) & 0x7fff) ^ 0x4000) - 0x4000, rs >> 16]
    }
    const fmaClamp = (dist: number, invPxRange: number, inside: boolean): number => {
      const scale = invPxRange * (inside ? 0.0078125 : -0.0078125)
      const encoded = Math.min(1, Math.max(0, dist * scale + 0.5))
      return Math.round(encoded * 255)
    }
    const gustavsonDf = (a: number, gx: number, gy: number): number => {
      let ax = Math.abs(gx)
      let ay = Math.abs(gy)
      const l = Math.hypot(ax, ay)
      if (l < 1e-6) return 0.5 - a
      ax /= l
      ay /= l
      if (ax < ay) [ax, ay] = [ay, ax]
      const a1 = (0.5 * ay) / ax
      if (a < a1) return 0.5 * (ax + ay) - Math.sqrt(Math.max(0, 2 * ax * ay * a))
      if (a < 1 - a1) return (0.5 - a) * ax
      return -0.5 * (ax + ay) + Math.sqrt(Math.max(0, 2 * ax * ay * (1 - a)))
    }
    const mkSeed = (
      u: number,
      u00: number,
      u10: number,
      u20: number,
      u01: number,
      u21: number,
      u02: number,
      u12: number,
      u22: number,
    ): number => {
      if (u === 0) return UNSEEDED_OUT
      const ins = u >= 128
      const neighbors = [u00, u10, u20, u01, u21, u02, u12, u22]
      const hasAA = neighbors.some((n) => n > 0 && n < 255)
      const hasZero = neighbors.some((n) => n < 128)
      const hasOne = neighbors.some((n) => n >= 128)
      const gx = u20 - u00 + u22 - u02 + Math.SQRT2 * (u21 - u01)
      const gy = u02 - u00 + u22 - u20 + Math.SQRT2 * (u12 - u10)
      const l = Math.hypot(gx, gy)
      if (u === 255) {
        if (!hasZero || hasAA) return UNSEEDED_IN
        if (l < 1e-6) return packSeed(0, 0, true)
        const s = -64 / l
        return packSeed(Math.round(gx * s), Math.round(gy * s), true)
      }
      if (ins ? !hasZero : !hasOne) return ins ? UNSEEDED_IN : UNSEEDED_OUT
      if (l >= 102) {
        const s = (gustavsonDf(u / 255, gx, gy) * 128) / l
        return packSeed(Math.round(gx * s), Math.round(gy * s), ins)
      }
      if (ins && !hasAA) return packSeed(0, 0, true)
      return ins ? UNSEEDED_IN : UNSEEDED_OUT
    }

    const run2Pass = (alpha: Uint8Array, w: number, h: number, pxRange: number): Uint8Array => {
      const r = Math.ceil(pxRange * 0.5) + 1
      const getU = (x: number, y: number) =>
        alpha[Math.max(0, Math.min(h - 1, y)) * w + Math.max(0, Math.min(w - 1, x))]!
      const horiz = new Uint32Array(w * h)
      for (let y = 0; y < h; y++) {
        const rowSeeds = new Uint32Array(w)
        for (let x = 0; x < w; x++) {
          rowSeeds[x] = mkSeed(
            getU(x, y),
            getU(x - 1, y - 1),
            getU(x, y - 1),
            getU(x + 1, y - 1),
            getU(x - 1, y),
            getU(x + 1, y),
            getU(x - 1, y + 1),
            getU(x, y + 1),
            getU(x + 1, y + 1),
          )
        }
        for (let x = 0; x < w; x++) {
          const ins = (rowSeeds[x]! & 1) !== 0
          let bd = 0x7fffffff
          let best = ins ? UNSEEDED_IN : UNSEEDED_OUT
          for (let d = -r; d <= r; d++) {
            const nx = x + d
            if (nx < 0 || nx >= w) continue
            const raw = rowSeeds[nx]!
            if ((raw | 1) !== UNSEEDED_IN) {
              const [svx, svy] = decodeSigned15(raw)
              const vx = d * 128 + svx
              const d2 = vx * vx + svy * svy
              if (d2 < bd) {
                bd = d2
                best = packSeed(vx, svy, ins)
              }
            }
          }
          horiz[y * w + x] = best
        }
      }
      const out = new Uint8Array(w * h)
      const invPxRange = 1 / pxRange
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const raw0 = horiz[y * w + x]!
          const ins = (raw0 & 1) !== 0
          let bd = 0xffffffff
          for (let d = -r; d <= r; d++) {
            const ny = y + d
            if (ny < 0 || ny >= h) continue
            const raw = horiz[ny * w + x]!
            if ((raw | 1) !== UNSEEDED_IN) {
              const [hvx, hvy] = decodeSigned15(raw)
              const vy = d * 128 + hvy
              const d2 = (hvx * hvx + vy * vy) >>> 0
              if (d2 < bd) bd = d2
            }
          }
          out[y * w + x] =
            bd === 0xffffffff ? (ins ? 255 : 0) : fmaClamp(Math.sqrt(bd), invPxRange, ins)
        }
      }
      return out
    }

    const runTiled = (
      alpha: Uint8Array,
      w: number,
      h: number,
      pxRange: number,
      wg: 8 | 16,
    ): Uint8Array => {
      const r = Math.min(Math.ceil(pxRange * 0.5) + 1, 17)
      const pad = r + 1
      const sw = wg + 2 * r
      const aw = wg + 2 * pad
      const awWords = (aw + 3) >> 2
      const wb = new Uint32Array(Math.max(awWords * aw, wg * sw))
      const ws = new Uint32Array(sw * sw)
      const out = new Uint8Array(w * h)
      const invPxRange = 1 / pxRange
      const rwg = (lx: number, ly: number) =>
        (wb[ly * awWords + (lx >> 2)]! >>> ((lx & 3) * 8)) & 0xff
      for (let wy = 0; wy * wg < h; wy++) {
        for (let wx = 0; wx * wg < w; wx++) {
          const bx = wx * wg
          const by = wy * wg
          let lf = 0
          for (let ly = 0; ly < aw; ly++) {
            const gy = by + ly - pad
            const cy = Math.max(0, Math.min(h - 1, gy))
            const inY = gy >= 0 && gy < h && ly >= 1 && ly < aw - 1
            for (let wordX = 0; wordX < awWords; wordX++) {
              let packed = 0
              for (let k = 0; k < 4; k++) {
                const ax = wordX * 4 + k
                if (ax < aw) {
                  const gx = bx + ax - pad
                  const a = alpha[cy * w + Math.max(0, Math.min(w - 1, gx))]!
                  packed |= a << (k * 8)
                  if (inY && ax >= 1 && ax < aw - 1 && gx >= 0 && gx < w) {
                    lf |= a >= 128 ? 1 : 2
                  }
                }
              }
              wb[ly * awWords + wordX] = packed >>> 0
            }
          }
          if (lf !== 3) {
            const v = lf === 1 ? 255 : 0
            for (let ty = 0; ty < wg && by + ty < h; ty++) {
              for (let tx = 0; tx < wg && bx + tx < w; tx++) {
                out[(by + ty) * w + bx + tx] = v
              }
            }
            continue
          }
          for (let sy = 0; sy < sw; sy++) {
            for (let sx = 0; sx < sw; sx++) {
              const gx = bx + sx - r
              const gy = by + sy - r
              if (gx < 0 || gx >= w || gy < 0 || gy >= h) {
                ws[sy * sw + sx] = UNSEEDED_OUT
                continue
              }
              const ax = sx + 1
              const ay = sy + 1
              ws[sy * sw + sx] = mkSeed(
                rwg(ax, ay),
                rwg(ax - 1, ay - 1),
                rwg(ax, ay - 1),
                rwg(ax + 1, ay - 1),
                rwg(ax - 1, ay),
                rwg(ax + 1, ay),
                rwg(ax - 1, ay + 1),
                rwg(ax, ay + 1),
                rwg(ax + 1, ay + 1),
              )
            }
          }
          for (let sy = 0; sy < sw; sy++) {
            for (let tx = 0; tx < wg; tx++) {
              let bd = 0x7fffffff
              let best = UNSEEDED_OUT
              for (let d = -r; d <= r; d++) {
                const raw = ws[sy * sw + tx + r + d]!
                if ((raw | 1) !== UNSEEDED_IN) {
                  const [svx, svy] = decodeSigned15(raw)
                  const vx = d * 128 + svx
                  const d2 = vx * vx
                  if (d2 < bd) {
                    bd = d2
                    best = packSeed(vx, svy, false)
                  }
                }
              }
              wb[sy * wg + tx] = best
            }
          }
          for (let ty = 0; ty < wg && by + ty < h; ty++) {
            for (let tx = 0; tx < wg && bx + tx < w; tx++) {
              const ins = (ws[(ty + r) * sw + tx + r]! & 1) !== 0
              let bd = 0xffffffff
              for (let d = -r; d <= r; d++) {
                const raw = wb[(ty + r + d) * wg + tx]!
                if ((raw | 1) !== UNSEEDED_IN) {
                  const [hvx, hvy] = decodeSigned15(raw)
                  const vy = d * 128 + hvy
                  const d2 = (hvx * hvx + vy * vy) >>> 0
                  if (d2 < bd) bd = d2
                }
              }
              out[(by + ty) * w + bx + tx] =
                bd === 0xffffffff ? (ins ? 255 : 0) : fmaClamp(Math.sqrt(bd), invPxRange, ins)
            }
          }
        }
      }
      return out
    }

    for (const [w, h, pxRange] of [
      [1, 1, 12],
      [7, 9, 12],
      [16, 16, 12],
      [17, 33, 12],
      [31, 19, 8],
      [33, 65, 24],
      [48, 35, 32],
      [41, 29, 4],
    ] as const) {
      const mask = new Uint8Array(w * h)
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const distRing = Math.abs(Math.hypot(x - 16.3, y - 16.7) - 6.5) - 1.8
          const inBar = x >= w - 5 && y >= h - 7 ? -2.0 : 4.0
          const inSolid = x >= 2 && x <= 14 && y >= 36 && y <= 58 ? -4.0 : 4.0
          const sdf = Math.min(distRing, inBar, inSolid)
          mask[y * w + x] = Math.max(0, Math.min(255, Math.round((0.5 - sdf) * 255)))
        }
      }
      const ref = run2Pass(mask, w, h, pxRange)
      expect(runTiled(mask, w, h, pxRange, 16)).toEqual(ref)
      expect(runTiled(mask, w, h, pxRange, 8)).toEqual(ref)
    }
    // Also verify all-empty and all-solid multi-tile masks exercise both uniform flags fast-outs.
    const empty = new Uint8Array(33 * 33)
    expect(runTiled(empty, 33, 33, 24, 16)).toEqual(run2Pass(empty, 33, 33, 24))
    const solid = new Uint8Array(33 * 33).fill(255)
    expect(runTiled(solid, 33, 33, 32, 16)).toEqual(run2Pass(solid, 33, 33, 32))
  })

  it.each([
    ['maxComputeInvocationsPerWorkgroup', { maxComputeInvocationsPerWorkgroup: 32 }, 64, 64],
    ['maxStorageBuffersInFragmentStage', { maxStorageBuffersInFragmentStage: 0 }, 64, 64],
    ['maxTextureDimension2D', { maxTextureDimension2D: 1024 }, 1100, 64],
    ['storage-buffer', { maxStorageBufferBindingSize: 1 << 20 }, 1024, 512],
  ])('rejects before any GPU work past the %s limit', async (name, limits, width, height) => {
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, ...limits }
    await expect(buildGpuSdfAtlas(h.renderer, raster(width, height))).rejects.toThrow(
      new RegExp(name),
    )
    expect(h.device.createBuffer).not.toHaveBeenCalled()
    expect(h.device.createTexture).not.toHaveBeenCalled()
    expect(h.device.pushErrorScope).not.toHaveBeenCalled()
  })

  it.each(['createCommandEncoder', 'GPUBufferUsage'] as const)(
    'rejects before any GPU work without %s',
    async (missing) => {
      const h = rendererHarness()
      if (missing === 'GPUBufferUsage') vi.stubGlobal('GPUBufferUsage', undefined)
      else Object.assign(h.device, { createCommandEncoder: undefined })
      await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow(
        'cannot run the atlas passes',
      )
      expect(h.device.createBuffer).not.toHaveBeenCalled()
    },
  )

  it('rejects on a renderer without the WebGPU backend', async () => {
    const renderer = {
      backend: { isWebGLBackend: true },
      init: () => Promise.resolve(),
    } as unknown as WebGPURenderer
    await expect(buildGpuSdfAtlas(renderer, raster(17, 33))).rejects.toThrow(
      'requires the WebGPU backend',
    )
  })

  it.each(['validation', 'out-of-memory', 'internal'] as const)(
    'rejects and releases everything on a %s error, then makes its passes again',
    async (filter) => {
      const h = rendererHarness()
      h.report.mockImplementation((popped) =>
        Promise.resolve(popped === filter ? { message: `${filter} failure` } : null),
      )
      await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow(
        `the device rejected the atlas passes: ${filter} failure`,
      )
      for (const made of [...h.buffers, ...h.textures]) expect(made.destroy).toHaveBeenCalledOnce()
      expect(h.scopes).toEqual([])
      h.report.mockResolvedValue(null)
      ;(await buildGpuSdfAtlas(h.renderer, raster(17, 33))).dispose()
      expect(h.device.createShaderModule).toHaveBeenCalledTimes(2)
    },
  )

  it('keeps validation errors with their own atlas during concurrent pipeline compilation', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    vi.stubGlobal('ImageData', undefined)
    const h = rendererHarness()
    Object.assign(h.renderer, { initialized: true })
    let release!: () => void
    const compiling = new Promise<void>((resolve) => {
      release = resolve
    })
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipelineAsync: (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
        compiling.then(() => h.device.createComputePipeline(desc)),
    })
    // WebGPU reports the error when the scope active at the first copy is popped.
    let failedScope = -1
    h.device.queue.copyExternalImageToTexture.mockImplementationOnce(() => {
      failedScope = h.scopes.lastIndexOf('validation')
    })
    h.report.mockImplementation((filter) => {
      if (filter !== 'validation' || failedScope !== h.scopes.length) return Promise.resolve(null)
      failedScope = -1
      return Promise.resolve({ message: 'first upload failed' })
    })

    const first = buildGpuSdfAtlas(h.renderer, raster(17, 33))
    const second = buildGpuSdfAtlas(h.renderer, raster(18, 34))
    const activeScopes = h.scopes.length
    const copies = h.device.queue.copyExternalImageToTexture.mock.calls.length
    release()
    const [, atlas] = await Promise.all([
      expect(first).rejects.toThrow('first upload failed'),
      second,
    ])
    expect(atlas.width).toBe(18)
    expect(copies).toBe(2)
    expect(activeScopes).toBe(0)
    expect(h.scopes).toEqual([])
    expect(output(h).destroy).toHaveBeenCalledOnce()
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })

  it('compiles its passes again after a rejected compile', async () => {
    const h = rendererHarness()
    let fails = true
    const compile =
      <T>(make: (descriptor: never) => T) =>
      (descriptor: never): Promise<T> =>
        fails ? Promise.reject(new Error('no compile')) : Promise.resolve(make(descriptor))
    Object.assign(h.device, {
      createComputePipelineAsync: compile(h.device.createComputePipeline),
      createRenderPipelineAsync: compile(h.device.createRenderPipeline),
    })
    await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow(
      'the device rejected the atlas passes: no compile',
    )
    fails = false
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    expect(atlas.mode).toBe('gpu')
    atlas.dispose()
  })

  it('rejects when the device cannot report on the passes', async () => {
    const h = rendererHarness()
    h.report.mockRejectedValue(new Error('device lost'))
    await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow(
      'the device rejected the atlas passes: Error: device lost',
    )
    expect(output(h).destroy).toHaveBeenCalledOnce()
  })

  it('builds without error scopes on a device that has none', async () => {
    const h = rendererHarness()
    Object.assign(h.device, { pushErrorScope: undefined, popErrorScope: undefined })
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    expect(atlas.mode).toBe('gpu')
    atlas.dispose()
  })

  it('releases the separable seed buffer if the first uniform write fails', async () => {
    const h = rendererHarness()
    h.device.queue.writeBuffer.mockImplementationOnce(() => {
      throw new Error('failed to upload uniforms')
    })
    await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow(
      'failed to upload uniforms',
    )
    expect(h.scopes).toEqual([])
    expect(h.buffers[0]!.usage).toBe(BUFFER_USAGE.STORAGE)
    for (const made of [...h.buffers, ...h.textures]) expect(made.destroy).toHaveBeenCalledOnce()
    expect(h.device.queue.submit).not.toHaveBeenCalled()
  })

  it('closes its scopes and releases everything when a call throws', async () => {
    const h = rendererHarness()
    h.device.queue.copyExternalImageToTexture.mockImplementation(() => {
      throw new DOMException('The canvas is tainted', 'SecurityError')
    })
    await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow('tainted')
    expect(h.scopes).toEqual([])
    for (const made of [...h.buffers, ...h.textures]) expect(made.destroy).toHaveBeenCalledOnce()
    expect(h.device.queue.submit).not.toHaveBeenCalled()
  })
})

describe('prepareAtlasPasses', () => {
  it('makes the passes ahead of the first atlas, which reuses them', async () => {
    const h = rendererHarness()
    const startBlit = vi.fn()
    Object.defineProperty(h.device, Symbol.for('ultraTextBlitWarmed'), { set: startBlit })
    prepareAtlasPasses(h.renderer)
    prepareAtlasPasses(h.renderer)
    await vi.dynamicImportSettled()
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    expect(h.device.createComputePipeline).toHaveBeenCalledTimes(1)
    expect(h.device.createRenderPipeline).toHaveBeenCalledTimes(1)
    expect(startBlit).toHaveBeenCalledOnce()
    expect(h.device.createShaderModule).toHaveBeenCalledBefore(startBlit)
    expect(h.device.createComputePipeline).toHaveBeenCalledBefore(startBlit)
    expect(h.device.queue.submit).toHaveBeenCalledExactlyOnceWith([])
    ;(await buildGpuSdfAtlas(h.renderer, raster(17, 33))).dispose()
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
  })

  it('leaves passes the device rejected to fail the first atlas, which makes them again', async () => {
    const h = rendererHarness()
    prepareAtlasPasses(h.renderer)
    await vi.dynamicImportSettled()
    // The submission that used the rejected passes reports them.
    h.report.mockImplementationOnce(() => Promise.resolve({ message: 'invalid pipeline' }))
    await expect(buildGpuSdfAtlas(h.renderer, raster(17, 33))).rejects.toThrow('invalid pipeline')
    ;(await buildGpuSdfAtlas(h.renderer, raster(17, 33))).dispose()
    expect(h.device.createShaderModule).toHaveBeenCalledTimes(2)
  })

  it('does nothing without a WebGPU device', () => {
    expect(() => {
      prepareAtlasPasses({ backend: {} } as unknown as WebGPURenderer)
    }).not.toThrow()
  })

  it('compiles all atlas passes concurrently off the main thread when *PipelineAsync exists', async () => {
    const h = rendererHarness()
    let inFlight = 0
    let maxInFlight = 0
    const asyncDevice = Object.assign(h.device, {
      createComputePipelineAsync: vi.fn(
        async (descriptor: Parameters<typeof h.device.createComputePipeline>[0]) => {
          inFlight++
          maxInFlight = Math.max(maxInFlight, inFlight)
          await Promise.resolve()
          inFlight--
          return h.device.createComputePipeline(descriptor)
        },
      ),
      createRenderPipelineAsync: vi.fn(
        async (descriptor: Parameters<typeof h.device.createRenderPipeline>[0]) => {
          inFlight++
          maxInFlight = Math.max(maxInFlight, inFlight)
          await Promise.resolve()
          inFlight--
          return h.device.createRenderPipeline(descriptor)
        },
      ),
    })
    prepareAtlasPasses(h.renderer)
    await vi.dynamicImportSettled()
    expect(asyncDevice.createComputePipelineAsync).toHaveBeenCalledTimes(1)
    expect(asyncDevice.createRenderPipelineAsync).toHaveBeenCalledTimes(1)
    expect(maxInFlight).toBe(2)
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    atlas.dispose()
  })

  it('precompiles tiledStoreMain px12 pipeline on tier-1 devices and lazily compiles wide 2-pass for wider ranges', () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })

    prepareAtlasPasses(h.renderer)
    prepareAtlasPasses(h.renderer, 12)
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    expect(h.device.createShaderModule.mock.calls[0]![0].code).toBe(buildTiledWgsl(16))
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain'])

    prepareAtlasPasses(h.renderer, 30)
    prepareAtlasPasses(h.renderer, 30)
    expect(h.device.createShaderModule).toHaveBeenCalledTimes(2)
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain', 'sepHorizMain', 'sepVertStoreMain'])
    expect(h.device.queue.submit).toHaveBeenCalledTimes(2)
  })

  it('keeps each kind of kernel in a module of its own', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    for (const dim of [8, 16] as const) {
      const wgsl = buildTiledWgsl(dim)
      expect(wgsl).toContain('fn tiledStoreMain(')
      expect(wgsl).not.toContain('tiledStoreStripMain')
      const stripWgsl = buildTiledWgsl(dim, true)
      expect(stripWgsl).toContain('fn tiledStoreStripMain(')
      for (const code of [wgsl, stripWgsl]) expect(code).not.toMatch(/sepHoriz|sepVert|<storage/)
    }

    // A tiled module compiled by a page script written for an older version serves the tiled pass
    // alone: the two-pass kernels always match the parameters that this version writes.
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    const older = { getBindGroupLayout: () => ({}) }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      [Symbol.for('ultraTextPrewarmedAtlas')]: {
        tiled12: {
          workgroupDim: 16,
          promise: Promise.resolve(older),
        },
      },
    })
    prepareAtlasPasses(h.renderer, 12)
    await expect(getJfaDeviceCache(h.device).passes.tiled12!.pending).resolves.toEqual([older])
    expect(h.device.createShaderModule).not.toHaveBeenCalled()
    prepareAtlasPasses(h.renderer, 30)
    expect(h.device.createShaderModule.mock.calls.map(([desc]) => desc.code)).toEqual([
      buildSepWgsl(16, false, true),
    ])
  })

  it('prewarms raw GPUDevice via prepareAtlasDevicePasses and respects BLIT_WARMED_KEY deduplication', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    const createComputePipelineAsync = vi.fn(
      (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
        Promise.resolve(h.device.createComputePipeline(desc)),
    )
    Object.assign(h.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipelineAsync,
    })
    const fallbackMipWarm = vi.fn()
    const deviceArg = h.device as unknown as Parameters<typeof prepareAtlasDevicePasses>[0]
    prepareAtlasDevicePasses(deviceArg, 12, true, undefined, 650_000, fallbackMipWarm)
    await vi.dynamicImportSettled()
    expect(fallbackMipWarm).not.toHaveBeenCalled()
    expect(
      (h.device as unknown as Record<symbol, unknown>)[Symbol.for('ultraTextBlitWarmed')],
    ).toBe(true)
    expect(createComputePipelineAsync.mock.calls.map(([desc]) => desc.compute.entryPoint)).toEqual([
      'tiledStoreStripMain',
      'mipSpdMain',
    ])

    // Pre-tagged device triggers fallbackMipWarm when SPD is unavailable and skips re-warm of JFA.
    const hNoSpd = rendererHarness()
    Object.assign(hNoSpd.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 2,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      [Symbol.for('ultraTextBlitWarmed')]: true,
    })
    const noSpdFallback = vi.fn()
    prepareAtlasDevicePasses(
      hNoSpd.device as unknown as Parameters<typeof prepareAtlasDevicePasses>[0],
      12,
      true,
      undefined,
      0,
      noSpdFallback,
    )
    await vi.dynamicImportSettled()
    expect(noSpdFallback).toHaveBeenCalledOnce()
  })

  it('warms the browser copy pipeline with one one-texel copy per device, ahead of the first upload', () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    vi.stubGlobal(
      'ImageData',
      class {
        constructor(
          readonly width: number,
          readonly height: number,
        ) {}
      },
    )
    const h = rendererHarness()
    prepareAtlasPasses(h.renderer, 12)
    const copies = h.device.queue.copyExternalImageToTexture.mock.calls as unknown as [
      { source: { width: number; height: number } },
      { texture: FakeTexture; premultipliedAlpha: boolean },
      [number, number],
    ][]
    expect(copies).toHaveLength(1)
    const [source, destination, size] = copies[0]!
    expect([source.source.width, source.source.height, size]).toEqual([1, 1, [1, 1]])
    // The format the atlas upload goes to: the copy pipeline is made per destination format.
    expect(destination.texture.format).toBe('r8unorm')
    expect(destination.texture.usage & TEXTURE_USAGE.RENDER_ATTACHMENT).toBeTruthy()
    // ImageData is not premultiplied: a premultiplied destination makes the browser convert.
    expect(destination.premultipliedAlpha).toBe(true)
    expect(destination.texture.destroy).toHaveBeenCalledOnce()
    // A device that rejects the copy keeps its error inside a scope of its own.
    expect(h.events.filter((event) => /^(push|pop) /.test(event))).toEqual([
      'push validation',
      'pop validation',
    ])
    // The warm copy is flushed with the passes, and is not repeated for the device.
    expect(h.events.indexOf('upload')).toBeLessThan(h.events.lastIndexOf('submit'))
    prepareAtlasPasses(h.renderer, 12)
    expect(h.device.queue.copyExternalImageToTexture).toHaveBeenCalledOnce()
    destroyDeviceGpuPool(h.device)
  })

  it('keeps <= 1_048_576 texels on unified tiled12 and precompiles sep12 only above TILED_MAX_TEXELS', () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const makeTier1 = () => {
      const h = rendererHarness()
      h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
      Object.assign(h.device, {
        features: { has: (name: string) => name === 'texture-formats-tier1' },
      })
      return h
    }

    const withHeadroom = makeTier1()
    prepareAtlasPasses(withHeadroom.renderer, 12, true, undefined, 699_776)
    expect(
      withHeadroom.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreStripMain'])

    const withExpected = makeTier1()
    prepareAtlasPasses(withExpected.renderer, 12, true, undefined, 1_200_000)
    expect(
      withExpected.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['sepHorizPx12', 'sepVertPx12'])

    const withoutExpected = makeTier1()
    prepareAtlasPasses(withoutExpected.renderer, 12)
    expect(
      withoutExpected.device.createComputePipeline.mock.calls.map(
        ([desc]) => desc.compute.entryPoint,
      ),
    ).toEqual(['tiledStoreMain'])
  })

  it('keeps 699,776-texel headroom atlases on tiled12 strip without allocating a seed buffer', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(1988, 352, 12))
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreStripMain'])
    expect(h.buffers.map((b) => b.size)).toEqual([POOL_RING_BYTES])
    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('skips compilation when the caller aborts prepareAtlasPasses', () => {
    const h = rendererHarness()
    const controller = new AbortController()
    controller.abort()
    prepareAtlasPasses(h.renderer, 12, false, controller.signal)
    expect(h.device.createShaderModule).not.toHaveBeenCalled()
    expect(h.device.createComputePipeline).not.toHaveBeenCalled()
    expect(h.device.queue.submit).not.toHaveBeenCalled()
  })
})

describe('encodeGpuSdf', () => {
  it('lets a patch add commands that read the field before the submission', async () => {
    const h = rendererHarness()
    const finish = vi.fn(
      (encoder: { copyTextureToTexture(...args: unknown[]): void }, texture: unknown) => {
        encoder.copyTextureToTexture({ texture, origin: [0, 0] }, {}, [4, 4])
      },
    )
    const device = h.device as unknown as Parameters<typeof encodeGpuSdf>[0]
    const field = await encodeGpuSdf(device, raster(8, 8), 1, finish)
    expect(finish).toHaveBeenCalledWith(expect.anything(), field, expect.any(Array))
    expect(h.events.indexOf('copy to texture')).toBeGreaterThan(h.events.indexOf('draw'))
    expect(h.events.indexOf('copy to texture')).toBeLessThan(h.events.indexOf('submit'))
  })
})

describe('buildSdfAtlas on a device that cannot run the GPU passes', () => {
  const cpuAtlas = (): SdfAtlas => ({
    texture: {} as SdfAtlas['texture'],
    width: 17,
    height: 33,
    pxRange: 4,
    bakeSize: 32,
    glyphs: new Map(),
    mode: 'cpu',
    dispose: vi.fn(),
  })

  it('falls back to the CPU encoder in auto mode before any GPU work, and rethrows in gpu mode', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const h = rendererHarness()
    gpuAtlasDevices.add(h.device)
    // A device below even compatibility mode's limits for the workgroup.
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 32 }
    const fallback = cpuAtlas()
    buildCpuSdfAtlas.mockResolvedValueOnce(fallback)

    await expect(buildSdfAtlas(h.renderer, raster(17, 33))).resolves.toBe(fallback)
    await expect(buildSdfAtlas(h.renderer, raster(17, 33), { mode: 'gpu' })).rejects.toThrow(
      RangeError,
    )
    expect(h.device.queue.submit).not.toHaveBeenCalled()
    expect(warn.mock.calls.flat().some((value) => value instanceof RangeError)).toBe(true)
  })

  it('falls back to the CPU encoder when the device reports an error for the passes', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const h = rendererHarness()
    gpuAtlasDevices.add(h.device)
    // What a device reports at submission when a kernel failed to build (Chrome's wording).
    const invalid = { message: '[Invalid ComputePipeline (unlabeled)] is invalid.' }
    h.report.mockImplementation((filter) =>
      Promise.resolve(filter === 'validation' ? invalid : null),
    )
    const fallback = cpuAtlas()
    buildCpuSdfAtlas.mockResolvedValueOnce(fallback)

    await expect(buildSdfAtlas(h.renderer, raster(17, 33))).resolves.toBe(fallback)
    expect(output(h).destroy).toHaveBeenCalledOnce()
    await expect(buildSdfAtlas(h.renderer, raster(17, 33), { mode: 'gpu' })).rejects.toThrow(
      'the device rejected the atlas passes: [Invalid ComputePipeline (unlabeled)] is invalid.',
    )
  })

  it.each(['tainted', 'no encoder'] as const)(
    'falls back to the CPU encoder when the raster cannot reach the passes (%s)',
    async (failure) => {
      vi.spyOn(console, 'warn').mockImplementation(() => undefined)
      const h = rendererHarness()
      gpuAtlasDevices.add(h.device)
      if (failure === 'no encoder') Object.assign(h.device, { createCommandEncoder: undefined })
      else
        h.device.queue.copyExternalImageToTexture.mockImplementation(() => {
          throw new DOMException('The canvas is tainted', 'SecurityError')
        })
      const fallback = cpuAtlas()
      buildCpuSdfAtlas.mockResolvedValueOnce(fallback)
      await expect(buildSdfAtlas(h.renderer, raster(17, 33))).resolves.toBe(fallback)
      await expect(buildSdfAtlas(h.renderer, raster(17, 33), { mode: 'gpu' })).rejects.toThrow()
      expect(h.device.queue.submit).not.toHaveBeenCalled()
    },
  )
})

describe('two-pass atlases in bands', () => {
  /** The first rows of the two passes and the ring's mask, copied as each band writes them. */
  const bandsOf = (h: ReturnType<typeof rendererHarness>) => {
    const bands: number[][] = []
    h.device.queue.writeBuffer.mockImplementation((_buffer, _offset, data) => {
      bands.push([...data.subarray(4, 7)])
    })
    return bands
  }

  it('never overwrites a row of seeds before the second pass has read it', () => {
    for (const width of [1, 600, 1024, 1812, 2048, 4096, 8192]) {
      for (const height of [1, 255, 256, 1025, 1880, 2048, 5000]) {
        for (const radius of [3, 7, 17, 65]) {
          const { bytes, mask, band } = seedRing(width, height, radius)
          expect(bytes).toBeLessThanOrEqual(Math.max(SEED_RING_BYTES, width * 256 * 4))
          const rows = bytes / 4 / width
          let seeded = 0
          for (let top = 0; top < height; top += band) {
            const bottom = Math.min(height, top + band)
            seeded = Math.min(height, Math.ceil((bottom + radius) / 4) * 4)
            // Everything from the first row read to the last one written has a place of its own.
            const span = seeded - Math.max(0, top - radius)
            expect(span).toBeLessThanOrEqual(Math.min(rows, mask + 1))
            if (rows < height) expect(band % 16).toBe(0)
          }
          expect(seeded).toBe(height)
        }
      }
    }
  })

  it('keeps the scratch of a large atlas at 4 MiB of seeds, in one compute pass', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const bands = bandsOf(h)
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(2048, 1200, 12))
    expect(h.buffers[0]!.size).toBe(SEED_RING_BYTES)
    expect(h.events.filter((event) => event === 'compute pass')).toHaveLength(1)
    expect(bands).toEqual([
      [0, 0, 511],
      [488, 480, 511],
      [968, 960, 511],
    ])
    expect(h.dispatches).toEqual([
      [32, 122],
      [128, 30],
      [32, 120],
      [128, 30],
      [32, 58],
      [128, 15],
    ])
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })

  it('resolves each band under its own scissor and keeps the bands before it', async () => {
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(2048, 1000, 12))
    // Without tier-1 formats the 4-row kernel seeds text atlases of every size.
    expect(h.dispatches).toEqual([
      [32, 122],
      [32, 120],
      [32, 8],
    ])
    expect(h.scissors).toEqual([
      [0, 0, 2048, 480],
      [0, 480, 2048, 480],
      [0, 960, 2048, 40],
    ])
    expect(h.loadOps).toEqual(['clear', 'load', 'load'])
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })

  it('gives scratch above 1 MiB back with its build, made to size', async () => {
    const h = rendererHarness()
    // Two builds: from the second on, the pool keeps what it lends.
    for (let i = 0; i < 2; i++) (await buildGpuSdfAtlas(h.renderer, raster(17, 33))).dispose()
    const kept = getGpuPoolStats(h.device)!.idleBytes
    expect(kept).toBeGreaterThan(0)
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(1000, 1500))
    const uploads = uploadsOf(h)
    expect(uploads.at(-1)!.size).toEqual([1000, 1500])
    expect(h.buffers.map((buffer) => buffer.size)).toContain(1000 * 1024 * 4)
    expect(getGpuPoolStats(h.device)).toMatchObject({ live: 0, idleBytes: kept })
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })
})

describe('atlas GPU resource pool and explicit layouts', () => {
  it('computes power-of-two and sub-pow2 buffer size classes above 512 KiB', () => {
    expect(poolSizeClass(16)).toBe(256)
    expect(poolSizeClass(17 * 33 * 4)).toBe(4096)
    expect(poolSizeClass(512 * 1024)).toBe(512 * 1024)
    // 1 MiB class breaks at 11/16 (720,896) and 3/4 (786,432).
    expect(poolSizeClass(512 * 1024 + 4)).toBe((1024 * 1024 * 11) / 16)
    expect(poolSizeClass(750_000)).toBe((1024 * 1024 * 3) / 4)
    expect(poolSizeClass(800_000)).toBe(1024 * 1024)
  })

  it('frees cold first-build transients and reuses pooled scratch buffers, upload textures, and uniform ring slots on subsequent builds', async () => {
    const h = rendererHarness()
    const a1 = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    // Cold Build #1 destroys upload, seed, and uniform ring immediately leaving 0 resident scratch.
    expect(getGpuPoolStats(h.device)).toMatchObject({ idle: 0, live: 0 })
    // Seed and uniform ring.
    expect(h.buffers).toHaveLength(2)
    expect(uploadsOf(h)).toHaveLength(1)
    for (const b of h.buffers) expect(b.destroy).toHaveBeenCalledOnce()

    // Build #2 activates warm pooling and retains scratch buffers/textures.
    const a2 = await buildGpuSdfAtlas(h.renderer, raster(20, 40))
    expect(getGpuPoolStats(h.device)).toMatchObject({ idle: 2, live: 0 })
    expect(h.buffers).toHaveLength(4)
    expect(uploadsOf(h)).toHaveLength(2)

    // Build #3 reuses Build #2's pooled buffer, upload texture, and uniform ring buffer.
    const a3 = await buildGpuSdfAtlas(h.renderer, raster(22, 44))
    expect(getGpuPoolStats(h.device)).toMatchObject({ idle: 2, live: 0 })
    expect(h.buffers).toHaveLength(4)
    expect(uploadsOf(h)).toHaveLength(2)
    expect(h.device.queue.writeBuffer.mock.calls[1]![1]).toBe(0)
    expect(h.device.queue.writeBuffer.mock.calls[2]![1]).toBe(0)
    destroyDeviceGpuPool(h.device)
    a1.dispose()
    a2.dispose()
    a3.dispose()
  })

  it('evicts idle pool resources only after the 5-second idle timeout', () => {
    vi.useFakeTimers()
    onTestFinished(() => {
      vi.useRealTimers()
    })
    const h = fakeDevice()
    const pool = createGpuPool(h.device)
    const buf = pool.buffer(1024, BUFFER_USAGE.STORAGE)
    const tex = pool.uploadTexture(17, 33, 'rgba8unorm', TEXTURE_USAGE.COPY_DST)
    expect(pool.stats().live).toBe(2)
    pool.give(buf)
    vi.advanceTimersByTime(1)
    pool.give(tex)
    expect(pool.stats().idle).toBe(2)

    vi.advanceTimersByTime(POOL_IDLE_TRIM_MS - 2)
    expect(pool.stats().idle).toBe(2)
    expect(h.buffers[0]!.destroy).not.toHaveBeenCalled()

    // The timer the buffer started leaves the younger texture for the next one.
    vi.advanceTimersByTime(1)
    expect(pool.stats().idle).toBe(1)
    vi.advanceTimersByTime(POOL_IDLE_TRIM_MS)
    expect(pool.stats().idle).toBe(0)
    expect(h.buffers[0]!.destroy).toHaveBeenCalledOnce()
    expect(h.textures[0]!.destroy).toHaveBeenCalledOnce()

    // Warm build #2 resets back to cold build #1 after POOL_IDLE_TRIM_MS with ring destruction.
    expect(pool.beginBuild()).toBe(false)
    const coldBuf = pool.buffer(300, BUFFER_USAGE.STORAGE)
    pool.ringAlloc(16, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST)
    pool.endBuild([coldBuf], false, false)
    expect(h.buffers[1]!.destroy).toHaveBeenCalledOnce()
    expect(h.buffers[2]!.destroy).toHaveBeenCalledOnce()

    expect(pool.beginBuild()).toBe(true)
    const warmBuf = pool.buffer(300, BUFFER_USAGE.STORAGE)
    pool.ringAlloc(16, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST)
    pool.endBuild([warmBuf], true, false)
    expect(pool.stats().idle).toBe(1)
    expect(h.buffers[4]!.destroy).not.toHaveBeenCalled()

    vi.advanceTimersByTime(POOL_IDLE_TRIM_MS)
    expect(pool.stats().idle).toBe(0)
    expect(h.buffers[3]!.destroy).toHaveBeenCalledOnce()
    expect(h.buffers[4]!.destroy).toHaveBeenCalledOnce()
    expect(pool.beginBuild()).toBe(false)
    pool.destroy()
  })

  it('creates explicit GPUBindGroupLayouts when supported and falls back to auto otherwise', async () => {
    const hAuto = rendererHarness()
    ;(await buildGpuSdfAtlas(hAuto.renderer, raster(17, 33))).dispose()
    expect(hAuto.device.createComputePipeline.mock.calls[0]![0]).toMatchObject({ layout: 'auto' })
    destroyDeviceGpuPool(hAuto.device)

    const hExplicit = rendererHarness()
    const bglCalls: unknown[] = []
    const createBindGroupLayout = vi.fn((desc: unknown) => {
      const bgl = { desc }
      bglCalls.push(bgl)
      return bgl
    })
    const createPipelineLayout = vi.fn((desc: { bindGroupLayouts: unknown[] }) => ({
      pipelineLayoutFor: desc.bindGroupLayouts,
    }))
    Object.assign(hExplicit.device, { createBindGroupLayout, createPipelineLayout })

    ;(await buildGpuSdfAtlas(hExplicit.renderer, raster(17, 33))).dispose()
    expect(createBindGroupLayout).toHaveBeenCalledTimes(2)
    expect(createPipelineLayout).toHaveBeenCalledTimes(2)
    const computeLayout = hExplicit.device.createComputePipeline.mock.calls[0]![0]
    expect(computeLayout).not.toMatchObject({ layout: 'auto' })
    expect(bglCalls).toContain(hExplicit.bindGroups[0]!.layout)
    expect(getDeviceGpuPool(hExplicit.device).stats().idle).toBe(0)
    ;(await buildGpuSdfAtlas(hExplicit.renderer, raster(17, 33))).dispose()
    expect(getDeviceGpuPool(hExplicit.device).stats().idle).toBeGreaterThan(0)
    trimDeviceGpuPool(hExplicit.device)
    expect(getDeviceGpuPool(hExplicit.device).stats().idle).toBe(0)
    destroyDeviceGpuPool(hExplicit.device)
  })

  it.each(['the build aborts', 'wrapping fails'] as const)(
    'releases a deferred GPU colour texture when %s before attachment',
    async (failure) => {
      const h = rendererHarness()
      const controller = new AbortController()
      const reason = new Error('capture interrupted')
      if (failure === 'the build aborts') {
        h.report.mockImplementationOnce(() => {
          controller.abort(reason)
          return Promise.resolve(null)
        })
      } else {
        vi.spyOn(h.renderer, 'getMaxAnisotropy').mockImplementation(() => {
          throw reason
        })
      }
      const data = new Uint8Array(16 * 8 * 4)
      registerDeferredColorBleed(data, {
        white: new Uint8ClampedArray(data.length),
        black: new Uint8ClampedArray(data.length),
        width: 16,
        height: 8,
        pxRange: 4,
        applyCpu: vi.fn(),
      })
      const mask = { ...raster(16, 16), colorBand: { top: 8, height: 8, data } }
      await expect(
        buildSdfAtlas(h.renderer, mask, { mode: 'gpu', signal: controller.signal }),
      ).rejects.toBe(reason)
      expect(output(h).destroy).toHaveBeenCalledOnce()
      expect(h.textures.find((t) => t.format === 'rgba8unorm-srgb')!.destroy).toHaveBeenCalledOnce()
      destroyDeviceGpuPool(h.device)
    },
  )

  it('encodes deferred colour-band bleed on GPU into an sRGB ExternalTexture and falls back cleanly on CPU', async () => {
    const h = rendererHarness()
    Object.assign(h.device.queue, { writeTexture: vi.fn() })
    const data = new Uint8Array(16 * 8 * 4)
    const white = new Uint8ClampedArray(16 * 8 * 4)
    const black = new Uint8ClampedArray(16 * 8 * 4)
    const applyCpu = vi.fn(() => {
      data.set(encodeColorBand(white, black, 16, 8, 4, []).data)
    })
    registerDeferredColorBleed(data, { white, black, width: 16, height: 8, pxRange: 4, applyCpu })

    const gpuRaster: RasterAtlas = {
      ...raster(16, 16),
      colorBand: { top: 8, height: 8, data },
    }
    const atlas = await buildGpuSdfAtlas(h.renderer, gpuRaster)
    expect(applyCpu).not.toHaveBeenCalled()
    expect(h.events).toContain('horizMain')
    expect(h.events).toContain('bleedResolveFrag')
    // The pass keeps one buffer beside its uniforms: 2 bytes of seed to a texel of the band.
    expect(h.buffers.map((buffer) => buffer.size)).toContain(256)
    expect(h.buffers.map((buffer) => buffer.size)).not.toContain(16 * 8 * 4)
    const colorTex = h.textures.find((t) => t.format === 'rgba8unorm-srgb')!
    expect(colorTex).toBeDefined()

    const layer = createColorLayer(gpuRaster.colorBand!, 16, {}, 4)
    expect(layer.texture).toBeInstanceOf(ExternalTexture)
    layer.texture.dispose()
    expect(colorTex.destroy).toHaveBeenCalledOnce()
    destroyDeviceGpuPool(h.device)
    atlas.dispose()

    // Without a GPU build, createColorLayer flushes the deferred CPU BFS fallback.
    const cpuData = new Uint8Array(4 * 2 * 4)
    const cpuApply = vi.fn(() => {
      cpuData[3] = 255
    })
    registerDeferredColorBleed(cpuData, {
      white: new Uint8ClampedArray(32),
      black: new Uint8ClampedArray(32),
      width: 4,
      height: 2,
      pxRange: 4,
      applyCpu: cpuApply,
    })
    const cpuLayer = createColorLayer({ top: 0, height: 2, data: cpuData }, 4, {}, 1)
    expect(cpuApply).toHaveBeenCalledOnce()
    expect(cpuData[3]).toBe(255)
    cpuLayer.texture.dispose()
  })

  it('warms Three.js r8unorm mipmap pipeline asynchronously without synchronous createRenderPipeline', async () => {
    for (const legacy of [true, false]) {
      const h = rendererHarness()
      const transferPipelines: Record<string, unknown> = {}
      const passUtils = legacy
        ? { mipmapShaderModule: { id: 'mip-shader' }, transferPipelines }
        : { transferShaderModule: { id: 'transfer-shader' }, transferPipelines }
      Object.assign(h.renderer.backend, {
        textureUtils: { _getPassUtils: () => passUtils },
      })
      const createRenderPipelineAsync = vi.fn(
        (desc: Parameters<typeof h.device.createRenderPipeline>[0]) =>
          Promise.resolve(h.device.createRenderPipeline(desc)),
      )
      Object.assign(h.device, {
        createComputePipelineAsync: vi.fn(
          (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
            Promise.resolve(h.device.createComputePipeline(desc)),
        ),
        createRenderPipelineAsync,
      })
      prepareAtlasPasses(h.renderer, undefined, true)
      await vi.dynamicImportSettled()
      const key = legacy ? 'r8unorm-2d-array' : 'r8unorm-2d-array-false'
      expect(transferPipelines[key]).toBeDefined()
      const asyncCallsBeforeMips = createRenderPipelineAsync.mock.calls.length
      // `buildGpuSdfAtlas` with mipmaps must reuse the warmed entry rather than compiling again.
      const atlas = await buildGpuSdfAtlas(h.renderer, raster(16, 16), { mipmaps: true })
      expect(createRenderPipelineAsync.mock.calls.length).toBe(asyncCallsBeforeMips)
      atlas.dispose()
      destroyDeviceGpuPool(h.device)
    }
  })

  it('compiles JFA and bleed pipelines asynchronously even on un-prewarmed mode switches', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    const syncComputeCalls: string[] = []
    const asyncComputeCalls: string[] = []
    const syncRenderCalls: string[] = []
    const asyncRenderCalls: string[] = []
    Object.assign(h.device, {
      limits: {
        ...h.device.limits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipeline: vi.fn((desc: { compute: { entryPoint: string } }) => {
        syncComputeCalls.push(desc.compute.entryPoint)
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
      createRenderPipeline: vi.fn((desc: { fragment: { entryPoint: string } }) => {
        syncRenderCalls.push(desc.fragment.entryPoint)
        return { entryPoint: desc.fragment.entryPoint, getBindGroupLayout: () => ({}) }
      }),
      createComputePipelineAsync: vi.fn(async (desc: { compute: { entryPoint: string } }) => {
        asyncComputeCalls.push(desc.compute.entryPoint)
        await Promise.resolve()
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
      createRenderPipelineAsync: vi.fn(async (desc: { fragment: { entryPoint: string } }) => {
        asyncRenderCalls.push(desc.fragment.entryPoint)
        await Promise.resolve()
        return { entryPoint: desc.fragment.entryPoint, getBindGroupLayout: () => ({}) }
      }),
    })
    Object.assign(h.device.queue, { writeTexture: vi.fn() })
    // Warm `tiled12` first, then run a >1_048_576 texel raster (`sep12`) + deferred bleed: both must compile async.
    prepareAtlasPasses(h.renderer, 12)
    await vi.dynamicImportSettled()
    const data = new Uint8Array(16 * 8 * 4)
    registerDeferredColorBleed(data, {
      white: new Uint8ClampedArray(16 * 8 * 4),
      black: new Uint8ClampedArray(16 * 8 * 4),
      width: 16,
      height: 8,
      pxRange: 4,
      applyCpu: vi.fn(),
    })
    const bigRaster: RasterAtlas = {
      ...raster(1024, 1088),
      colorBand: { top: 0, height: 8, data },
    }
    const atlas = await buildGpuSdfAtlas(h.renderer, bigRaster)
    expect(syncComputeCalls).toEqual([])
    expect(syncRenderCalls).toEqual([])
    expect(asyncComputeCalls).toEqual([
      'tiledStoreMain',
      'sepHorizPx12',
      'sepVertPx12',
      'horizMain',
    ])
    expect(asyncRenderCalls).toEqual(['bleedResolveFrag'])
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })

  it('skips speculative tiled12 compilation when sep12 is already prewarmed on the device', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    const computeCalls: string[] = []
    Object.assign(h.device, {
      limits: {
        ...h.device.limits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipelineAsync: vi.fn(async (desc: { compute: { entryPoint: string } }) => {
        computeCalls.push(desc.compute.entryPoint)
        await Promise.resolve()
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
    })
    // Prewarm sep12 (> 1_048_576 texels), then call prepareAtlasPasses with a smaller tiled12 estimate.
    prepareAtlasPasses(h.renderer, 8, false, undefined, 1_200_000)
    await vi.dynamicImportSettled()
    prepareAtlasPasses(h.renderer, 8, false, undefined, 200_000)
    await vi.dynamicImportSettled()
    expect(computeCalls).toEqual(['sepHorizPx12', 'sepVertPx12'])
    destroyDeviceGpuPool(h.device)
  })

  it('pops already-pushed error scopes if a later pushErrorScope throws', () => {
    const pushed: string[] = []
    let popped = 0
    const device = {
      pushErrorScope(filter: string) {
        if (filter === 'internal') throw new Error('push failed')
        pushed.push(filter)
      },
      popErrorScope: () => {
        popped++
        return Promise.resolve(null)
      },
    }
    expect(() => openErrorScopes(device)).toThrow('push failed')
    expect(popped).toBe(pushed.length)
  })

  it('matches outward color-bleed search parity against full-window scan', async () => {
    const { COLOR_BLEED_WGSL } = await import('../src/atlas/gpuColorBleed.js')
    expect(COLOR_BLEED_WGSL).toContain('if(d2min>=bestD2){break;}')

    // Verify outward horizontal & vertical search matches full-window scan over non-trivial masks.
    const w = 40
    const h = 24
    const r = 8
    const raw = new Uint32Array(w * h)
    for (const [x, y, val] of [
      [3, 5, 0xff112233],
      [15, 5, 2],
      [16, 5, 0xff445566],
      [35, 19, 0xff778899],
      [0, 0, 0xff010203],
      [39, 23, 0xff040506],
    ] as const) {
      raw[y * w + x] = val >>> 0
    }
    const hRef = new Uint32Array(w * h)
    const hOpt = new Uint32Array(w * h)
    for (let y = 0; y < h; y++) {
      const row = y * w
      for (let x = 0; x < w; x++) {
        const r0 = raw[row + x]!
        if (r0 !== 0) {
          const v = (x | ((r0 >>> 24 !== 0 ? 1 : 2) << 30)) >>> 0
          hRef[row + x] = v
          hOpt[row + x] = v
          continue
        }
        const xLo = x > r ? x - r : 0
        const xHiRef = Math.min(w - 1, x + r)
        let bestD = 0x7fffffff
        let bestV = 0
        for (let sx = xLo; sx <= xHiRef; sx++) {
          const rv = raw[row + sx]!
          if (rv !== 0) {
            const d = Math.abs(sx - x)
            if (d < bestD) {
              bestD = d
              bestV = (sx | ((rv >>> 24 !== 0 ? 1 : 2) << 30)) >>> 0
            }
          }
        }
        hRef[row + x] = bestV

        let optD = r + 1
        let optV = 0
        for (let sx = x - 1; sx >= xLo; sx--) {
          const rv = raw[row + sx]!
          if (rv !== 0) {
            optD = x - sx
            optV = (sx | ((rv >>> 24 !== 0 ? 1 : 2) << 30)) >>> 0
            break
          }
        }
        const xHiOpt = Math.min(w - 1, x + optD - 1)
        for (let rx = x + 1; rx <= xHiOpt; rx++) {
          const rv = raw[row + rx]!
          if (rv !== 0) {
            optV = (rx | ((rv >>> 24 !== 0 ? 1 : 2) << 30)) >>> 0
            break
          }
        }
        hOpt[row + x] = optV
      }
    }
    expect(hOpt).toEqual(hRef)

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x
        if (raw[idx] !== 0) continue
        const yLo = y > r ? y - r : 0
        const yHi = Math.min(h - 1, y + r)
        let refD2 = 0x7fffffff
        let refRgba = 0
        for (let sy = yLo; sy <= yHi; sy++) {
          const hs = hRef[sy * w + x]!
          if (hs !== 0) {
            const sx = hs & 0x3fffffff
            const dx = sx - x
            const dy = sy - y
            const d2 = dx * dx + dy * dy
            if (d2 < refD2) {
              refD2 = d2
              refRgba = hs >>> 30 === 1 ? raw[sy * w + sx]! : 0
            }
          }
        }
        let optD2 = 0x7fffffff
        let optRgba = 0
        const hs0 = hOpt[idx]!
        if (hs0 !== 0) {
          const sx = hs0 & 0x3fffffff
          const dx = sx - x
          optD2 = dx * dx
          optRgba = hs0 >>> 30 === 1 ? raw[y * w + sx]! : 0
        }
        for (let d = 1; d <= r; d++) {
          const d2min = d * d
          if (d2min >= optD2) break
          if (y >= d) {
            const sy = y - d
            const hs = hOpt[sy * w + x]!
            if (hs !== 0) {
              const sx = hs & 0x3fffffff
              const dx = sx - x
              const d2 = dx * dx + d2min
              if (d2 < optD2) {
                optD2 = d2
                optRgba = hs >>> 30 === 1 ? raw[sy * w + sx]! : 0
              }
            }
          }
          if (y + d < h) {
            const sy = y + d
            const hs = hOpt[sy * w + x]!
            if (hs !== 0) {
              const sx = hs & 0x3fffffff
              const dx = sx - x
              const d2 = dx * dx + d2min
              if (d2 < optD2) {
                optD2 = d2
                optRgba = hs >>> 30 === 1 ? raw[sy * w + sx]! : 0
              }
            }
          }
        }
        expect(optD2).toBe(refD2)
        if (optRgba !== refRgba) {
          // Equal-distance tie between (y - d2) and (y + d1): verify optRgba also sits at refD2.
          let foundAtMinDist = false
          for (let sy = yLo; sy <= yHi; sy++) {
            const hs = hRef[sy * w + x]!
            if (!hs) continue
            const sx = hs & 0x3fffffff
            const d2 = (sx - x) ** 2 + (sy - y) ** 2
            const rgba = hs >>> 30 === 1 ? raw[sy * w + sx]! : 0
            if (d2 === refD2 && rgba === optRgba) foundAtMinDist = true
          }
          expect(foundAtMinDist).toBe(true)
        }
      }
    }
  })

  it('pools r8unorm patch textures in encodeGpuSdfPatch and avoids blocking on popErrorScope once mode is proven', async () => {
    // 1. On an unproven device, encodeGpuSdfPatch still awaits popErrorScope and rejects on error.
    const hUnproven = rendererHarness()
    hUnproven.report.mockImplementation((filter) =>
      Promise.resolve(filter === 'validation' ? { message: 'patch invalid' } : null),
    )
    const unprovenDevice = hUnproven.device as unknown as Parameters<typeof encodeGpuSdfPatch>[0]
    await expect(
      encodeGpuSdfPatch(unprovenDevice, raster(16, 16), () => undefined),
    ).rejects.toThrow('patch invalid')
    expect(hUnproven.scopes).toEqual([])
    destroyDeviceGpuPool(hUnproven.device)

    // 2. Once buildGpuSdfAtlas proves mode on the device, subsequent encodeGpuSdfPatch calls
    // pool the transient r8unorm patch texture and skip redundant error scope IPC roundtrips.
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(3)

    const liveTex = output(h) as unknown as Parameters<Parameters<typeof encodeGpuSdfPatch>[2]>[1]
    const dev = h.device as unknown as Parameters<typeof encodeGpuSdfPatch>[0]
    const ok1 = await encodeGpuSdfPatch(dev, raster(24, 24), (encoder, patch) => {
      encoder.copyTextureToTexture(
        { texture: patch, origin: [0, 0] },
        { texture: liveTex, origin: [0, 0] },
        [24, 24],
      )
    })
    expect(ok1).toBe(true)
    expect(h.scopes).toEqual([])
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(3)
    // The field and one patch texture; uploads are pooled apart from them.
    expect(
      h.textures.filter((t) => t.format === 'r8unorm' && !uploadsOf(h).includes(t)),
    ).toHaveLength(2)

    // Second patch reuses both the pooled upload and the pooled patch textures.
    const ok2 = await encodeGpuSdfPatch(dev, raster(32, 32), (encoder, patch) => {
      encoder.copyTextureToTexture(
        { texture: patch, origin: [0, 0] },
        { texture: liveTex, origin: [0, 0] },
        [32, 32],
      )
    })
    expect(ok2).toBe(true)
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(3)
    expect(
      h.textures.filter((t) => t.format === 'r8unorm' && !uploadsOf(h).includes(t)),
    ).toHaveLength(2)
    // One upload texture of the atlas build, and one that both patches shared.
    expect(uploadsOf(h)).toHaveLength(2)

    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('skips redundant error scopes in generateAtlasMips after mip generation is proven on a device', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(32, 32), { mipmaps: true })
    // 3 shared scopes covering both encodeGpuSdf and initial generateMipmaps.
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(3)

    const { generateAtlasMips } = await import('../src/atlas/gpuEncode.js')
    await generateAtlasMips(h.renderer, atlas.texture)
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(3)
    expect(h.generateMipmaps).toHaveBeenCalledTimes(2)

    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('compiles JFA passes concurrently with warmThreeMipmapPipeline when SPD mips are unavailable', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    const transferPipelines: Record<string, unknown> = {}
    Object.assign(h.renderer.backend, {
      textureUtils: {
        _getPassUtils: () => ({
          transferShaderModule: { id: 'mip-shader' },
          transferPipelines,
        }),
      },
    })
    let resolveMipWarm!: (pipeline: unknown) => void
    const mipWarmGate = new Promise((resolve) => {
      resolveMipWarm = resolve
    })
    const syncComputeCalls: string[] = []
    const asyncComputeCalls: string[] = []
    Object.assign(h.device, {
      limits: {
        ...h.device.limits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxStorageTexturesPerShaderStage: 2,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipeline: vi.fn((desc: { compute: { entryPoint: string } }) => {
        syncComputeCalls.push(desc.compute.entryPoint)
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
      createComputePipelineAsync: vi.fn(async (desc: { compute: { entryPoint: string } }) => {
        asyncComputeCalls.push(desc.compute.entryPoint)
        await Promise.resolve()
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
      createRenderPipelineAsync: vi.fn(() => mipWarmGate),
    })

    const building = buildGpuSdfAtlas(h.renderer, raster(1024, 1088), { mipmaps: true })
    await vi.dynamicImportSettled()
    // JFA async compilation starts before warmThreeMipmapPipeline resolves.
    expect(asyncComputeCalls).toEqual(['sepHorizPx12', 'sepVertPx12'])

    resolveMipWarm({ getBindGroupLayout: () => ({}) })
    const atlas = await building
    expect(syncComputeCalls).toEqual([])
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(3)
    expect(h.generateMipmaps).toHaveBeenCalledOnce()

    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('encodes SPD compute mipmaps in the same encoder on directStore 16x16 devices and disables Three.js auto mipmaps', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    const syncComputeCalls: string[] = []
    const asyncComputeCalls: string[] = []
    Object.assign(h.device, {
      limits: {
        ...h.device.limits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipeline: vi.fn((desc: { compute: { entryPoint: string } }) => {
        syncComputeCalls.push(desc.compute.entryPoint)
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
      createComputePipelineAsync: vi.fn(async (desc: { compute: { entryPoint: string } }) => {
        asyncComputeCalls.push(desc.compute.entryPoint)
        await Promise.resolve()
        return { entryPoint: desc.compute.entryPoint, getBindGroupLayout: () => ({}) }
      }),
    })

    const atlas = await buildGpuSdfAtlas(h.renderer, raster(512, 512, 12), { mipmaps: true })
    expect(syncComputeCalls).toEqual([])
    expect(asyncComputeCalls).toEqual(['tiledStoreStripMain', 'mipSpdMain'])
    expect(h.events).toContain('mipSpdMain')
    expect(h.initTexture).not.toHaveBeenCalled()
    expect(h.generateMipmaps).not.toHaveBeenCalled()
    expect(atlas.texture.generateMipmaps).toBe(true)
    expect((atlas.texture as { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate).toBe(false)

    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('routes appendGlyphs mipmap regeneration through SPD compute on directStore 16x16 devices', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    Object.assign(h.device, {
      limits: {
        ...h.device.limits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })

    const mockCtx = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '',
      globalCompositeOperation: 'source-over',
      save: vi.fn(),
      restore: vi.fn(),
      resetTransform: vi.fn(),
      fillRect: vi.fn(),
      clearRect: vi.fn(),
      fillText: vi.fn(),
      measureText: vi.fn(() => ({
        width: 24,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 24,
        actualBoundingBoxAscent: 32,
        actualBoundingBoxDescent: 8,
        fontBoundingBoxAscent: 32,
        fontBoundingBoxDescent: 8,
      })),
    } as unknown as CanvasRenderingContext2D
    const spy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx)
    try {
      const { rasterizeGlyphAtlas } = await import('../src/atlas/rasterize.js')
      const req = (character: string) => ({
        key: `face\u0000${character}`,
        character,
        font: {
          key: 'face',
          canvasFont: '400 96px sans-serif',
          family: 'sans-serif',
          weight: '400',
          style: 'normal',
          stretch: '100%',
          variant: 'normal',
          kerning: 'auto',
          featureSettings: 'normal',
          variationSettings: 'normal',
          opticalSizing: 'auto',
          size: 48,
        },
      })
      const baseRaster = await rasterizeGlyphAtlas(document, [req('A')], {
        padding: 12,
        appendable: 'headroom',
        gpuUpload: true,
      })
      const liveAtlas = await buildGpuSdfAtlas(h.renderer, baseRaster, { mipmaps: true })
      h.events.length = 0
      const patched = await appendGlyphs(
        h.renderer,
        document,
        liveAtlas,
        [req('A'), req('B')],
        {},
        new AbortController().signal,
      )
      expect(patched).not.toBeNull()
      expect(h.events).toContain('copy to texture')
      expect(h.events).toContain('mipSpdMain')
      expect(h.generateMipmaps).not.toHaveBeenCalled()

      destroyDeviceGpuPool(h.device)
      liveAtlas.dispose()
    } finally {
      spy.mockRestore()
    }
  })

  it('incrementally appends colour glyphs via encodeGpuColorBleedPatch on ExternalTexture colour layers', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    Object.assign(h.device, {
      limits: {
        ...h.device.limits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })

    const drawn: { x: number; y: number }[] = []
    const mockCtx = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '',
      globalCompositeOperation: 'source-over',
      save: vi.fn(),
      restore: vi.fn(),
      resetTransform: vi.fn(),
      fillRect: vi.fn(),
      clearRect: vi.fn(() => {
        drawn.length = 0
      }),
      drawImage: vi.fn(),
      fillText: vi.fn((_text: string, x: number, y: number) => {
        drawn.push({ x: Math.round(x), y: Math.round(y) - 8 })
      }),
      getImageData: vi.fn((x: number, y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4)
        for (const pt of drawn) {
          const lx = pt.x - x
          const ly = pt.y - y
          if (lx >= 0 && lx < width && ly >= 0 && ly < height) {
            data.set([240, 110, 20, 255], (ly * width + lx) * 4)
          }
        }
        return { data }
      }),
      measureText: vi.fn(() => ({
        width: 240,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 240,
        actualBoundingBoxAscent: 240,
        actualBoundingBoxDescent: 40,
        fontBoundingBoxAscent: 240,
        fontBoundingBoxDescent: 40,
      })),
    } as unknown as CanvasRenderingContext2D
    const spy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx)
    try {
      const { rasterizeGlyphAtlas } = await import('../src/atlas/rasterize.js')
      const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
      const req = (character: string, key = `face\u0000${character}`) => ({
        key,
        character,
        font: {
          key: 'face',
          canvasFont: '400 96px sans-serif',
          family: 'sans-serif',
          weight: '400',
          style: 'normal',
          stretch: '100%',
          variant: 'normal',
          kerning: 'auto',
          featureSettings: 'normal',
          variationSettings: 'normal',
          opticalSizing: 'auto',
          size: 48,
        },
      })
      const emoji1 = req('😀', 'emoji\u0000😀')
      const emoji2 = req('🔥', 'emoji\u0000🔥')
      const baseRaster = await rasterizeGlyphAtlas(document, [req('A'), emoji1], {
        padding: 12,
        appendable: 'headroom',
        gpuUpload: true,
        deferColorBleed: true,
      })
      const liveAtlas = await buildSdfAtlas(h.renderer, baseRaster, { mode: 'gpu' })
      expect(liveAtlas.colorLayer).toBeDefined()
      h.events.length = 0

      const patched = await appendGlyphs(
        h.renderer,
        document,
        liveAtlas,
        [req('A'), emoji1, emoji2],
        {},
        new AbortController().signal,
      )
      expect(patched).not.toBeNull()
      expect(patched!.texture).toBe(liveAtlas.texture)
      expect(patched!.colorLayer).toBe(liveAtlas.colorLayer)
      expect(patched!.glyphs.get(emoji2.key)?.color).toBe(true)
      expect(h.events).toContain('horizMain')
      expect(h.events).toContain('bleedResolveFrag')
      expect(h.events).toContain('copy to texture')

      liveAtlas.dispose()
      destroyDeviceGpuPool(h.device)
    } finally {
      spy.mockRestore()
    }
  })

  it('uploads tiled12 atlases up to 1 Mi texels in one copy and chunks larger ones into overlapping strips with zero seam error', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    for (const dim of [8, 16] as const) {
      const wgsl = buildTiledWgsl(dim)
      const stripWgsl = buildTiledWgsl(dim, true)
      expect(wgsl).toContain('struct P{w:i32,h:i32,s:i32,r:f32}')
      expect(wgsl).toContain('fn tiledStoreMain(')
      expect(stripWgsl).toContain('struct P{w:i32,h:i32,s:i32,r:f32,dx:i32,dy:i32,ex:i32,ey:i32}')
      expect(stripWgsl).toContain('fn tiledStoreStripMain(')
      expect(stripWgsl).toContain('^0x4000)-0x4000')
      const arrSize = (name: string): number =>
        Number(new RegExp(`var<workgroup>\\s+${name}:array<u32,(\\d+)>`).exec(stripWgsl)![1])
      expect((arrSize('wb12') + arrSize('ws12')) * 4 + 192).toBeLessThanOrEqual(8000)
    }

    // 1. P-flat (1968x192 = 377,856 texels): one copy into a full-size upload texture. Every
    // copyExternalImageToTexture has a fixed cost (about 2 ms on the main thread in Safari), and
    // the one-channel upload is no larger than four RGBA strips were.
    const hFlat = rendererHarness()
    hFlat.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(hFlat.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    prepareAtlasPasses(hFlat.renderer, 12, false, undefined, 377_856)
    expect(
      hFlat.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreStripMain'])

    const flatAtlas = await buildGpuSdfAtlas(hFlat.renderer, raster(1968, 192, 12))
    const flatUpload = uploadsOf(hFlat)[0]!
    expect(flatUpload.size).toEqual([1968, 192])
    const flatUploads = hFlat.device.queue.copyExternalImageToTexture.mock.calls as unknown as [
      { source: HTMLCanvasElement; origin?: [number, number]; flipY: boolean },
      { texture: FakeTexture; premultipliedAlpha: boolean },
      [number, number],
    ][]
    expect(flatUploads.map(([src, , size]) => [src.origin, size])).toEqual([
      [
        [0, 0],
        [1968, 192],
      ],
    ])
    const flatTimeline = hFlat.events
      .slice(hFlat.events.indexOf('upload'))
      .filter((e) => e === 'upload' || e === 'submit')
    expect(flatTimeline).toEqual(['upload', 'submit'])
    expect(hFlat.dispatches).toEqual([[123, 12]])
    expect(hFlat.buffers.map((b) => b.size)).toEqual([POOL_RING_BYTES])

    // A follow-up U2 patch compiles tiledStoreMain on its first non-strip run, and a second U2 patch
    // reuses the exact same pipeline & shader module without compiling or awaiting validation scopes.
    await encodeGpuSdfPatch(
      hFlat.device as unknown as Parameters<typeof encodeGpuSdfPatch>[0],
      raster(48, 56, 12),
      () => undefined,
    )
    const shaderModulesBeforePatch = hFlat.device.createShaderModule.mock.calls.length
    const pipelinesBeforePatch = hFlat.device.createComputePipeline.mock.calls.length
    const scopesBeforePatch = hFlat.device.pushErrorScope.mock.calls.length
    await encodeGpuSdfPatch(
      hFlat.device as unknown as Parameters<typeof encodeGpuSdfPatch>[0],
      raster(48, 56, 12),
      () => undefined,
    )
    expect(hFlat.device.createShaderModule).toHaveBeenCalledTimes(shaderModulesBeforePatch)
    expect(hFlat.device.createComputePipeline).toHaveBeenCalledTimes(pipelinesBeforePatch)
    expect(hFlat.device.pushErrorScope).toHaveBeenCalledTimes(scopesBeforePatch)

    // encodeGpuAtlasPatch (used by U2 appendGlyphs) reuses an already-proven tiledStoreStripMain
    // pipeline on small <= 64 Ki patches in a single strip, skipping extra shader compiles & scopes.
    const hStripPatch = rendererHarness()
    hStripPatch.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(hStripPatch.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const stripAtlas = await buildGpuSdfAtlas(hStripPatch.renderer, raster(1992, 192, 12))
    const modsAfterCold = hStripPatch.device.createShaderModule.mock.calls.length
    const pipesAfterCold = hStripPatch.device.createComputePipeline.mock.calls.length
    const scopesAfterCold = hStripPatch.device.pushErrorScope.mock.calls.length
    const patchedOk = await encodeGpuAtlasPatch(
      hStripPatch.renderer,
      stripAtlas.texture,
      raster(86, 95, 12),
      1992,
      192,
      [{ x: 0, y: 0, top: 0, width: 86, height: 95 }],
      new AbortController().signal,
    )
    expect(patchedOk).toBe(true)
    expect(hStripPatch.device.createShaderModule).toHaveBeenCalledTimes(modsAfterCold)
    expect(hStripPatch.device.createComputePipeline).toHaveBeenCalledTimes(pipesAfterCold)
    expect(hStripPatch.device.pushErrorScope).toHaveBeenCalledTimes(scopesAfterCold)
    const lastUpload = hStripPatch.device.queue.copyExternalImageToTexture.mock.calls.at(
      -1,
    ) as unknown as [
      { origin?: [number, number]; flipY: boolean },
      { premultipliedAlpha: boolean },
      [number, number],
    ]
    expect(lastUpload[0].origin).toEqual([0, 0])
    expect(lastUpload[2]).toEqual([86, 95])
    destroyDeviceGpuPool(hStripPatch.device)
    stripAtlas.dispose()

    destroyDeviceGpuPool(hFlat.device)
    flatAtlas.dispose()

    // 2. L-hud (1136x376 = 427,136 texels): one copy as well.
    const hHud = rendererHarness()
    hHud.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(hHud.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const hudAtlas = await buildGpuSdfAtlas(hHud.renderer, raster(1136, 376, 12))
    expect(uploadsOf(hHud)[0]!.size).toEqual([1136, 376])
    expect(hHud.device.queue.copyExternalImageToTexture).toHaveBeenCalledTimes(1)
    expect(hHud.device.queue.submit).toHaveBeenCalledTimes(1)
    destroyDeviceGpuPool(hHud.device)
    hudAtlas.dispose()

    // 2b. A device with no storage buffer for the seed keeps tiled12 above 1 Mi texels. There
    // (2048x640 = 1,310,720 texels) four X-strips keep the upload texture at 528x640 (330 KiB
    // against 1.25 MiB), each copy followed by its compute pass and submit before the next copy.
    const hWide = rendererHarness()
    hWide.device.limits = {
      ...compatLimits,
      maxComputeInvocationsPerWorkgroup: 256,
      maxStorageBuffersPerShaderStage: 0,
    }
    Object.assign(hWide.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const wideAtlas = await buildGpuSdfAtlas(hWide.renderer, raster(2048, 640, 12))
    expect(
      hWide.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreStripMain'])
    expect(uploadsOf(hWide)[0]!.size).toEqual([528, 640])
    const wideUploads = hWide.device.queue.copyExternalImageToTexture.mock.calls as unknown as [
      { source: HTMLCanvasElement; origin?: [number, number]; flipY: boolean },
      { texture: FakeTexture; premultipliedAlpha: boolean },
      [number, number],
    ][]
    expect(wideUploads.map(([src, , size]) => [src.origin, size])).toEqual([
      [
        [0, 0],
        [520, 640],
      ],
      [
        [504, 0],
        [528, 640],
      ],
      [
        [1016, 0],
        [528, 640],
      ],
      [
        [1528, 0],
        [520, 640],
      ],
    ])
    expect(
      hWide.events
        .slice(hWide.events.indexOf('upload'))
        .filter((e) => e === 'upload' || e === 'submit'),
    ).toEqual(['upload', 'submit', 'upload', 'submit', 'upload', 'submit', 'upload', 'submit'])
    expect(hWide.dispatches).toEqual([
      [32, 40],
      [32, 40],
      [32, 40],
      [32, 40],
    ])
    destroyDeviceGpuPool(hWide.device)
    wideAtlas.dispose()

    // 3. Verify 0 SDF mismatches across strip seams (8 px overlap) on non-aligned sizes for 8x8 and 16x16.
    const UNSEEDED_OUT = 0x7ffffffe
    const UNSEEDED_IN = 0x7fffffff
    const packSeed = (qx: number, qy: number, inside: boolean): number =>
      (((qy & 0xffff) << 16) | ((qx & 0x7fff) << 1) | (inside ? 1 : 0)) >>> 0
    const decodeSigned15 = (raw: number): [number, number] => {
      const rs = raw | 0
      return [(((rs >> 1) & 0x7fff) ^ 0x4000) - 0x4000, rs >> 16]
    }
    const fmaClamp = (dist: number, invPxRange: number, inside: boolean): number => {
      const scale = invPxRange * (inside ? 0.0078125 : -0.0078125)
      return Math.round(Math.min(1, Math.max(0, dist * scale + 0.5)) * 255)
    }
    const gustavsonDf = (a: number, gx: number, gy: number): number => {
      let ax = Math.abs(gx)
      let ay = Math.abs(gy)
      const l = Math.hypot(ax, ay)
      if (l < 1e-6) return 0.5 - a
      ax /= l
      ay /= l
      if (ax < ay) [ax, ay] = [ay, ax]
      const a1 = (0.5 * ay) / ax
      if (a < a1) return 0.5 * (ax + ay) - Math.sqrt(Math.max(0, 2 * ax * ay * a))
      if (a < 1 - a1) return (0.5 - a) * ax
      return -0.5 * (ax + ay) + Math.sqrt(Math.max(0, 2 * ax * ay * (1 - a)))
    }
    const mkSeed = (
      u: number,
      u00: number,
      u10: number,
      u20: number,
      u01: number,
      u21: number,
      u02: number,
      u12: number,
      u22: number,
    ): number => {
      if (u === 0) return UNSEEDED_OUT
      const ins = u >= 128
      const neighbors = [u00, u10, u20, u01, u21, u02, u12, u22]
      const hasAA = neighbors.some((n) => n > 0 && n < 255)
      const hasZero = neighbors.some((n) => n < 128)
      const hasOne = neighbors.some((n) => n >= 128)
      const gx = u20 - u00 + u22 - u02 + Math.SQRT2 * (u21 - u01)
      const gy = u02 - u00 + u22 - u20 + Math.SQRT2 * (u12 - u10)
      const l = Math.hypot(gx, gy)
      if (u === 255) {
        if (!hasZero || hasAA) return UNSEEDED_IN
        if (l < 1e-6) return packSeed(0, 0, true)
        const s = -64 / l
        return packSeed(Math.round(gx * s), Math.round(gy * s), true)
      }
      if (ins ? !hasZero : !hasOne) return ins ? UNSEEDED_IN : UNSEEDED_OUT
      if (l >= 102) {
        const s = (gustavsonDf(u / 255, gx, gy) * 128) / l
        return packSeed(Math.round(gx * s), Math.round(gy * s), ins)
      }
      if (ins && !hasAA) return packSeed(0, 0, true)
      return ins ? UNSEEDED_IN : UNSEEDED_OUT
    }
    const runFullAndStrip = (
      alpha: Uint8Array,
      w: number,
      h: number,
      pxRange: number,
      wg: 8 | 16,
    ) => {
      const r = Math.ceil(pxRange * 0.5) + 1
      const pad = 8
      const sw = wg + 14
      const aw = wg + 16
      const runRegion = (
        src: Uint8Array,
        sx0: number,
        sy0: number,
        copyW: number,
        dx: number,
        dy: number,
        ex: number,
        ey: number,
        out: Uint8Array,
      ) => {
        const wb = new Uint32Array(aw * aw)
        const ws = new Uint32Array(sw * sw)
        const invPxRange = 1 / pxRange
        for (let by = dy; by < ey; by += wg) {
          for (let bx = dx; bx < ex; bx += wg) {
            let lf = 0
            for (let ly = 0; ly < aw; ly++) {
              const cy = Math.max(0, Math.min(h - 1, by + ly - pad))
              for (let lx = 0; lx < aw; lx++) {
                const cx = Math.max(0, Math.min(w - 1, bx + lx - pad))
                const a = src[(cy - sy0) * copyW + (cx - sx0)]!
                wb[ly * aw + lx] = a
                lf |= a >= 128 ? 1 : 2
              }
            }
            if (lf !== 3) {
              const v = lf === 1 ? 255 : 0
              for (let ty = 0; ty < wg && by + ty < ey; ty++)
                for (let tx = 0; tx < wg && bx + tx < ex; tx++) out[(by + ty) * w + bx + tx] = v
              continue
            }
            for (let sy = 0; sy < sw; sy++) {
              for (let sx = 0; sx < sw; sx++) {
                const gx = bx + sx - 7
                const gy = by + sy - 7
                if (gx < 0 || gx >= w || gy < 0 || gy >= h) {
                  ws[sy * sw + sx] = UNSEEDED_OUT
                  continue
                }
                const ax = sx + 1
                const ay = sy + 1
                ws[sy * sw + sx] = mkSeed(
                  wb[ay * aw + ax]!,
                  wb[(ay - 1) * aw + ax - 1]!,
                  wb[(ay - 1) * aw + ax]!,
                  wb[(ay - 1) * aw + ax + 1]!,
                  wb[ay * aw + ax - 1]!,
                  wb[ay * aw + ax + 1]!,
                  wb[(ay + 1) * aw + ax - 1]!,
                  wb[(ay + 1) * aw + ax]!,
                  wb[(ay + 1) * aw + ax + 1]!,
                )
              }
            }
            for (let sy = 0; sy < sw; sy++) {
              for (let tx = 0; tx < wg; tx++) {
                let bd = 0x7fffffff
                let best = UNSEEDED_OUT
                for (let d = -r; d <= r; d++) {
                  const raw = ws[sy * sw + tx + 7 + d]!
                  if ((raw | 1) !== UNSEEDED_IN) {
                    const [svx, svy] = decodeSigned15(raw)
                    const vx = d * 128 + svx
                    const d2 = vx * vx
                    if (d2 < bd) {
                      bd = d2
                      best = packSeed(vx, svy, false)
                    }
                  }
                }
                wb[sy * wg + tx] = best
              }
            }
            for (let ty = 0; ty < wg && by + ty < ey; ty++) {
              for (let tx = 0; tx < wg && bx + tx < ex; tx++) {
                const ins = (ws[(ty + 7) * sw + tx + 7]! & 1) !== 0
                let bd = 0xffffffff
                for (let d = -r; d <= r; d++) {
                  const raw = wb[(ty + 7 + d) * wg + tx]!
                  if ((raw | 1) !== UNSEEDED_IN) {
                    const [hvx, hvy] = decodeSigned15(raw)
                    const vy = d * 128 + hvy
                    const d2 = (hvx * hvx + vy * vy) >>> 0
                    if (d2 < bd) bd = d2
                  }
                }
                out[(by + ty) * w + bx + tx] =
                  bd === 0xffffffff ? (ins ? 255 : 0) : fmaClamp(Math.sqrt(bd), invPxRange, ins)
              }
            }
          }
        }
      }
      const fullOut = new Uint8Array(w * h)
      runRegion(alpha, 0, 0, w, 0, 0, w, h, fullOut)

      const stripOut = new Uint8Array(w * h)
      const alongX = w > h
      const axisLen = alongX ? w : h
      const tileSpan = Math.min(axisLen, Math.max(wg, Math.ceil(Math.ceil(axisLen / 4) / wg) * wg))
      for (let start = 0; start < axisLen; start += tileSpan) {
        const end = Math.min(axisLen, start + tileSpan)
        const dx = alongX ? start : 0
        const dy = alongX ? 0 : start
        const ex = alongX ? end : w
        const ey = alongX ? h : end
        const sx = Math.max(0, dx - 8)
        const sy = Math.max(0, dy - 8)
        const copyW = Math.min(w, ex + 8) - sx
        const copyH = Math.min(h, ey + 8) - sy
        const stripBuf = new Uint8Array(copyW * copyH)
        for (let row = 0; row < copyH; row++) {
          stripBuf.set(
            alpha.subarray((sy + row) * w + sx, (sy + row) * w + sx + copyW),
            row * copyW,
          )
        }
        runRegion(stripBuf, sx, sy, copyW, dx, dy, ex, ey, stripOut)
      }
      return { fullOut, stripOut }
    }

    for (const [w, h, pxRange, wg] of [
      [145, 73, 12, 16],
      [73, 145, 12, 16],
      [97, 65, 8, 8],
    ] as const) {
      const mask = new Uint8Array(w * h)
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          // Place edges directly on strip seams (x = 48, 96; y = 48, 96).
          const d1 = Math.abs(x - 47.6) - 6.2
          const d2 = Math.abs(y - 48.3) - 5.4
          const d3 = Math.hypot(x - 95.5, y - 36.2) - 9.5
          const sdf = Math.min(d1, d2, d3)
          mask[y * w + x] = Math.max(0, Math.min(255, Math.round((0.5 - sdf) * 255)))
        }
      }
      const { fullOut, stripOut } = runFullAndStrip(mask, w, h, pxRange, wg)
      expect(stripOut).toEqual(fullOut)
    }
  })

  it('builds tiled12 strips cleanly on devices with small storage buffer binding limits without loading fallback WGSL', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = {
      ...compatLimits,
      maxComputeInvocationsPerWorkgroup: 256,
      maxStorageBufferBindingSize: 32 * 1024 * 1024,
    }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(1024, 256, 12))
    expect(h.device.createComputePipeline).toHaveBeenCalledTimes(1)
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreStripMain'])
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })

  it('uploads a tall medium atlas in one copy and strips only above 1 Mi texels, along the long axis', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const tallAtlas = await buildGpuSdfAtlas(h.renderer, raster(404, 1596, 12))
    const tallUpload = uploadsOf(h)[0]!
    expect(tallUpload.size).toEqual([404, 1596])
    expect(h.device.queue.copyExternalImageToTexture).toHaveBeenCalledTimes(1)
    expect(h.device.queue.submit).toHaveBeenCalledTimes(1)
    tallAtlas.dispose()
    destroyDeviceGpuPool(h.device)

    // Without a seed storage buffer the device keeps tiled12 above 1 Mi texels: 4 Y-strips.
    const hBig = rendererHarness()
    hBig.device.limits = {
      ...compatLimits,
      maxComputeInvocationsPerWorkgroup: 256,
      maxStorageBuffersPerShaderStage: 0,
    }
    Object.assign(hBig.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    const bigAtlas = await buildGpuSdfAtlas(hBig.renderer, raster(404, 2800, 12))
    expect(uploadsOf(hBig)[0]!.size).toEqual([404, 720])
    expect(hBig.device.queue.copyExternalImageToTexture).toHaveBeenCalledTimes(4)
    expect(hBig.device.queue.submit).toHaveBeenCalledTimes(4)
    bigAtlas.dispose()
    destroyDeviceGpuPool(hBig.device)
  })

  it('adopts prewarmed tiledStrip, tiled12, and spd pipelines from Symbol.for(ultraTextPrewarmedAtlas) and falls back on rejection', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const PREWARMED_KEY = Symbol.for('ultraTextPrewarmedAtlas')
    const h = rendererHarness()
    const createBindGroupLayout = vi.fn((desc: unknown) => ({ desc }))
    const createPipelineLayout = vi.fn((desc: unknown) => ({ desc }))
    const createComputePipelineAsync = vi.fn(
      (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
        Promise.resolve(h.device.createComputePipeline(desc)),
    )
    Object.assign(h.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createBindGroupLayout,
      createPipelineLayout,
      createComputePipelineAsync,
    })

    const preTiledGroupLayout = { id: 'prewarmed-tiled-bgl' }
    const preTiledPipelineLayout = { id: 'prewarmed-tiled-pl' }
    const preTiledModule = { id: 'prewarmed-tiled-mod' }
    const preTiledPipeline = {
      entryPoint: 'tiledStoreMain',
      getBindGroupLayout: vi.fn(() => preTiledGroupLayout),
    }
    const preStripGroupLayout = { id: 'prewarmed-strip-bgl' }
    const preStripPipelineLayout = { id: 'prewarmed-strip-pl' }
    const preStripModule = { id: 'prewarmed-strip-mod' }
    const preStripPipeline = {
      entryPoint: 'tiledStoreStripMain',
      getBindGroupLayout: vi.fn(() => preStripGroupLayout),
    }
    const preSpdGroupLayout = { id: 'prewarmed-spd-bgl' }
    const preSpdPipelineLayout = { id: 'prewarmed-spd-pl' }
    const preSpdPipeline = {
      entryPoint: 'mipSpdMain',
      getBindGroupLayout: vi.fn(() => preSpdGroupLayout),
    }
    ;(h.device as unknown as Record<symbol, unknown>)[PREWARMED_KEY] = {
      tiled12: {
        workgroupDim: 16,
        groupLayout: preTiledGroupLayout,
        pipelineLayout: preTiledPipelineLayout,
        module: preTiledModule,
        promise: Promise.resolve(preTiledPipeline),
      },
      tiledStrip: {
        workgroupDim: 16,
        groupLayout: preStripGroupLayout,
        pipelineLayout: preStripPipelineLayout,
        module: preStripModule,
        promise: Promise.resolve(preStripPipeline),
      },
      spd: {
        groupLayout: preSpdGroupLayout,
        pipelineLayout: preSpdPipelineLayout,
        promise: Promise.resolve(preSpdPipeline),
      },
    }

    const atlas = await buildGpuSdfAtlas(h.renderer, raster(128, 128, 12), { mipmaps: true })
    expect(h.device.createShaderModule).not.toHaveBeenCalled()
    expect(createComputePipelineAsync).not.toHaveBeenCalled()
    expect(h.device.createComputePipeline).not.toHaveBeenCalled()
    expect(createBindGroupLayout).not.toHaveBeenCalled()
    expect(createPipelineLayout).not.toHaveBeenCalled()
    expect(h.bindGroups[0]!.layout).toBe(preTiledGroupLayout)
    expect(h.bindGroups[1]!.layout).toBe(preSpdGroupLayout)
    expect((atlas.texture as { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate).toBe(false)
    expect(
      h.textures.some((t) => t.size[0] === 8 && t.size[1] === 8 && t.mipLevelCount === 4),
    ).toBe(true)
    atlas.dispose()

    const stripAtlas = await buildGpuSdfAtlas(h.renderer, raster(404, 1596, 12), { mipmaps: true })
    expect(h.device.createShaderModule).not.toHaveBeenCalled()
    expect(createComputePipelineAsync).not.toHaveBeenCalled()
    expect(h.bindGroups.some((bg) => (bg.layout as unknown) === preStripGroupLayout)).toBe(true)
    stripAtlas.dispose()

    const { clearDeviceMipPipelines } = await import('../src/atlas/gpuMipmaps.js')
    clearDeviceMipPipelines(h.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
    destroyDeviceGpuPool(h.device)

    // Workgroup dimension mismatch ignores prewarmed tiled12 and compiles normally.
    const hMismatch = rendererHarness()
    const mismatchAsync = vi.fn(
      (desc: Parameters<typeof hMismatch.device.createComputePipeline>[0]) =>
        Promise.resolve(hMismatch.device.createComputePipeline(desc)),
    )
    Object.assign(hMismatch.device, {
      limits: { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipelineAsync: mismatchAsync,
    })
    ;(hMismatch.device as unknown as Record<symbol, unknown>)[PREWARMED_KEY] = {
      tiled12: {
        workgroupDim: 8,
        groupLayout: preTiledGroupLayout,
        pipelineLayout: preTiledPipelineLayout,
        module: preTiledModule,
        promise: Promise.resolve(preTiledPipeline),
      },
    }
    const mismatchAtlas = await buildGpuSdfAtlas(hMismatch.renderer, raster(32, 32, 12))
    expect(hMismatch.device.createShaderModule).toHaveBeenCalledOnce()
    expect(mismatchAsync).toHaveBeenCalledOnce()
    mismatchAtlas.dispose()
    destroyDeviceGpuPool(hMismatch.device)

    // Rejected prewarmed tiled12 & spd promises fall back cleanly to normal async compile.
    const hReject = rendererHarness()
    const rejectAsync = vi.fn((desc: Parameters<typeof hReject.device.createComputePipeline>[0]) =>
      Promise.resolve(hReject.device.createComputePipeline(desc)),
    )
    Object.assign(hReject.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipelineAsync: rejectAsync,
    })
    ;(hReject.device as unknown as Record<symbol, unknown>)[PREWARMED_KEY] = {
      tiled12: {
        workgroupDim: 16,
        groupLayout: preTiledGroupLayout,
        pipelineLayout: preTiledPipelineLayout,
        module: preTiledModule,
        promise: Promise.reject(new Error('prewarmed tiled12 failed')),
      },
      spd: {
        groupLayout: preSpdGroupLayout,
        pipelineLayout: preSpdPipelineLayout,
        promise: Promise.reject(new Error('prewarmed spd failed')),
      },
    }
    const fallbackAtlas = await buildGpuSdfAtlas(hReject.renderer, raster(128, 128, 12), {
      mipmaps: true,
    })
    expect(rejectAsync.mock.calls.map(([desc]) => desc.compute.entryPoint)).toEqual([
      'tiledStoreMain',
      'mipSpdMain',
    ])
    fallbackAtlas.dispose()
    clearDeviceMipPipelines(
      hReject.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0],
    )
    destroyDeviceGpuPool(hReject.device)
  })

  it('invokes onProvisional with mipmaps: true when SPD mips are used and cleans up on error', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    Object.assign(h.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })

    let resolveErrorScope!: (v: null | { message: string }) => void
    h.report.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveErrorScope = resolve
        }),
    )

    let staged: SdfAtlas | undefined
    const building = buildGpuSdfAtlas(h.renderer, raster(128, 128, 12), { mipmaps: true }, (a) => {
      staged = a
    })

    await vi.waitFor(() => {
      expect(staged).toBeDefined()
    })
    expect(staged!.texture.generateMipmaps).toBe(true)
    expect((staged!.texture as { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate).toBe(false)
    resolveErrorScope(null)
    const finished = await building
    expect(finished).toBe(staged)
    finished.dispose()

    // On popErrorScope rejection after provisional staging, both ExternalTexture and GPU texture are disposed.
    const hErr = rendererHarness()
    Object.assign(hErr.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
    })
    hErr.report.mockImplementation((filter) =>
      Promise.resolve(filter === 'validation' ? { message: 'spd validation failed' } : null),
    )
    let errStaged: SdfAtlas | undefined
    const disposedSpy = vi.fn()
    await expect(
      buildGpuSdfAtlas(hErr.renderer, raster(128, 128, 12), { mipmaps: true }, (a) => {
        errStaged = a
        a.texture.addEventListener('dispose', disposedSpy)
      }),
    ).rejects.toThrow('spd validation failed')
    expect(errStaged).toBeDefined()
    expect(disposedSpy).toHaveBeenCalledOnce()
    expect(output(hErr).destroy).toHaveBeenCalledOnce()

    const { clearDeviceMipPipelines } = await import('../src/atlas/gpuMipmaps.js')
    clearDeviceMipPipelines(h.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
    clearDeviceMipPipelines(hErr.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
    destroyDeviceGpuPool(h.device)
    destroyDeviceGpuPool(hErr.device)
  })

  it('skips error scopes on pre-proven tiledStrip + spd (sync and async) up to 2M texels and overlaps strip-0 upload', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const PREWARMED_KEY = Symbol.for('ultraTextPrewarmedAtlas')
    const setupHarness = (
      stripProven: boolean | Promise<boolean>,
      spdProven: boolean | Promise<boolean>,
    ) => {
      const h = rendererHarness()
      Object.assign(h.device, {
        limits: {
          ...compatLimits,
          maxComputeInvocationsPerWorkgroup: 256,
          maxStorageTexturesPerShaderStage: 4,
        },
        features: { has: (name: string) => name === 'texture-formats-tier1' },
        createBindGroupLayout: vi.fn((desc: unknown) => ({ desc })),
        createPipelineLayout: vi.fn((desc: unknown) => ({ desc })),
        createComputePipelineAsync: vi.fn(
          (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
            Promise.resolve(h.device.createComputePipeline(desc)),
        ),
      })
      const stripLayout = { id: 'strip-bgl' }
      const spdLayout = { id: 'spd-bgl' }
      let releaseSpd!: () => void
      const spdGate = new Promise<void>((resolve) => {
        releaseSpd = resolve
      })
      ;(h.device as unknown as Record<symbol, unknown>)[PREWARMED_KEY] = {
        tiledStrip: {
          workgroupDim: 16,
          groupLayout: stripLayout,
          pipelineLayout: { id: 'strip-pl' },
          module: { id: 'strip-mod' },
          promise: Promise.resolve({
            entryPoint: 'tiledStoreStripMain',
            getBindGroupLayout: () => stripLayout,
          }),
          proven: stripProven,
        },
        spd: {
          groupLayout: spdLayout,
          pipelineLayout: { id: 'spd-pl' },
          promise: spdGate.then(() => ({
            entryPoint: 'mipSpdMain',
            getBindGroupLayout: () => spdLayout,
          })),
          proven: spdProven,
        },
      }
      return { h, releaseSpd }
    }

    const syncCase = setupHarness(true, true)
    const provisionalSync = vi.fn()
    let sawUploadBeforeSpd = false
    // Release SPD on a macrotask so strip-0 upload runs while SPD pipeline promise is still pending.
    setTimeout(() => {
      sawUploadBeforeSpd = syncCase.h.events.includes('upload')
      syncCase.releaseSpd()
    }, 0)
    const syncAtlas = await buildGpuSdfAtlas(
      syncCase.h.renderer,
      raster(404, 1596, 12),
      { mipmaps: true },
      provisionalSync,
    )
    expect(sawUploadBeforeSpd).toBe(true)
    expect(provisionalSync).toHaveBeenCalledTimes(1)
    expect(syncCase.h.device.pushErrorScope).not.toHaveBeenCalled()
    expect(syncCase.h.device.popErrorScope).not.toHaveBeenCalled()
    syncAtlas.dispose()

    const asyncCase = setupHarness(Promise.resolve(true), Promise.resolve(true))
    asyncCase.releaseSpd()
    const provisionalAsync = vi.fn()
    const asyncAtlas = await buildGpuSdfAtlas(
      asyncCase.h.renderer,
      raster(404, 1596, 12),
      { mipmaps: true },
      provisionalAsync,
    )
    expect(provisionalAsync).toHaveBeenCalledTimes(1)
    expect(asyncCase.h.device.pushErrorScope).not.toHaveBeenCalled()
    expect(asyncCase.h.device.popErrorScope).not.toHaveBeenCalled()
    asyncAtlas.dispose()

    const { clearDeviceMipPipelines } = await import('../src/atlas/gpuMipmaps.js')
    clearDeviceMipPipelines(
      syncCase.h.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0],
    )
    clearDeviceMipPipelines(
      asyncCase.h.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0],
    )
    destroyDeviceGpuPool(syncCase.h.device)
    destroyDeviceGpuPool(asyncCase.h.device)
  })

  it('keeps 3 error scopes and rejects on error when proven is false, rejects, or texels exceed 2M', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const PREWARMED_KEY = Symbol.for('ultraTextPrewarmedAtlas')
    const setupFailingHarness = (
      stripProven: boolean | Promise<boolean>,
      spdProven: boolean | Promise<boolean>,
    ) => {
      const h = rendererHarness()
      Object.assign(h.device, {
        limits: {
          ...compatLimits,
          maxComputeInvocationsPerWorkgroup: 256,
          maxStorageTexturesPerShaderStage: 4,
        },
        features: { has: (name: string) => name === 'texture-formats-tier1' },
        createBindGroupLayout: vi.fn((desc: unknown) => ({ desc })),
        createPipelineLayout: vi.fn((desc: unknown) => ({ desc })),
        createComputePipelineAsync: vi.fn(
          (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
            Promise.resolve(h.device.createComputePipeline(desc)),
        ),
      })
      h.report.mockImplementation((filter) =>
        Promise.resolve(filter === 'validation' ? { message: 'injected scope error' } : null),
      )
      const stripLayout = { id: 'strip-bgl' }
      const spdLayout = { id: 'spd-bgl' }
      ;(h.device as unknown as Record<symbol, unknown>)[PREWARMED_KEY] = {
        tiledStrip: {
          workgroupDim: 16,
          groupLayout: stripLayout,
          pipelineLayout: { id: 'strip-pl' },
          module: { id: 'strip-mod' },
          promise: Promise.resolve({
            entryPoint: 'tiledStoreStripMain',
            getBindGroupLayout: () => stripLayout,
          }),
          proven: stripProven,
        },
        spd: {
          groupLayout: spdLayout,
          pipelineLayout: { id: 'spd-pl' },
          promise: Promise.resolve({
            entryPoint: 'mipSpdMain',
            getBindGroupLayout: () => spdLayout,
          }),
          proven: spdProven,
        },
      }
      return h
    }

    const falseH = setupFailingHarness(false, false)
    await expect(
      buildGpuSdfAtlas(falseH.renderer, raster(404, 1596, 12), { mipmaps: true }),
    ).rejects.toThrow(/injected scope error/)
    expect(falseH.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(falseH.device.popErrorScope).toHaveBeenCalledTimes(3)

    const rejH = setupFailingHarness(
      Promise.reject(new Error('strip prove error')),
      Promise.reject(new Error('spd prove error')),
    )
    await expect(
      buildGpuSdfAtlas(rejH.renderer, raster(404, 1596, 12), { mipmaps: true }),
    ).rejects.toThrow(/injected scope error/)
    expect(rejH.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(rejH.device.popErrorScope).toHaveBeenCalledTimes(3)

    const bigH = setupFailingHarness(true, true)
    await expect(
      buildGpuSdfAtlas(bigH.renderer, raster(1536, 1536, 12), { mipmaps: true }),
    ).rejects.toThrow(/injected scope error/)
    expect(bigH.device.pushErrorScope).toHaveBeenCalledTimes(3)
    expect(bigH.device.popErrorScope).toHaveBeenCalledTimes(3)

    const { clearDeviceMipPipelines } = await import('../src/atlas/gpuMipmaps.js')
    clearDeviceMipPipelines(
      falseH.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0],
    )
    clearDeviceMipPipelines(rejH.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
    clearDeviceMipPipelines(bigH.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
    destroyDeviceGpuPool(falseH.device)
    destroyDeviceGpuPool(rejH.device)
    destroyDeviceGpuPool(bigH.device)
  })

  it('submits GPU commands synchronously without awaiting loadMipMod when SPD and JFA are cached and proven', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const PREWARMED_KEY = Symbol.for('ultraTextPrewarmedAtlas')
    const h = rendererHarness()
    ;(h.renderer as unknown as { initialized: boolean }).initialized = true
    Object.assign(h.device, {
      limits: {
        ...compatLimits,
        maxComputeInvocationsPerWorkgroup: 256,
        maxStorageTexturesPerShaderStage: 4,
      },
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createBindGroupLayout: vi.fn((desc: unknown) => ({ desc })),
      createPipelineLayout: vi.fn((desc: unknown) => ({ desc })),
      createComputePipelineAsync: vi.fn(
        (desc: Parameters<typeof h.device.createComputePipeline>[0]) =>
          Promise.resolve(h.device.createComputePipeline(desc)),
      ),
    })
    const stripLayout = { id: 'sync-strip-bgl' }
    const spdLayout = { id: 'sync-spd-bgl' }
    ;(h.device as unknown as Record<symbol, unknown>)[PREWARMED_KEY] = {
      tiledStrip: {
        workgroupDim: 16,
        groupLayout: stripLayout,
        pipelineLayout: { id: 'sync-strip-pl' },
        module: { id: 'sync-strip-mod' },
        promise: Promise.resolve({
          entryPoint: 'tiledStoreStripMain',
          getBindGroupLayout: () => stripLayout,
        }),
        proven: true,
      },
      spd: {
        groupLayout: spdLayout,
        pipelineLayout: { id: 'sync-spd-pl' },
        promise: Promise.resolve({
          entryPoint: 'mipSpdMain',
          getBindGroupLayout: () => spdLayout,
        }),
        proven: true,
      },
    }

    // 1. Prewarm ahead of first build: once prewarm settles, first buildGpuSdfAtlas submits synchronously.
    prepareAtlasPasses(h.renderer, 12, true, undefined, 404 * 1596)
    await vi.dynamicImportSettled()
    await new Promise((resolve) => setTimeout(resolve, 0))

    let microtaskRan = false
    void Promise.resolve().then(() => {
      microtaskRan = true
    })
    const submitsBeforeFirst = h.device.queue.submit.mock.calls.length
    const firstBuilding = buildGpuSdfAtlas(h.renderer, raster(404, 1596, 12), { mipmaps: true })
    expect(h.device.queue.submit.mock.calls.length).toBe(submitsBeforeFirst + 1)
    expect(microtaskRan).toBe(false)
    const firstAtlas = await firstBuilding
    expect(h.device.pushErrorScope).not.toHaveBeenCalled()
    firstAtlas.dispose()

    // 2. Subsequent warm buildGpuSdfAtlas also submits synchronously with zero error scopes.
    let secondMicrotaskRan = false
    void Promise.resolve().then(() => {
      secondMicrotaskRan = true
    })
    const submitsBeforeSecond = h.device.queue.submit.mock.calls.length
    const secondBuilding = buildGpuSdfAtlas(h.renderer, raster(404, 1596, 12), { mipmaps: true })
    expect(h.device.queue.submit.mock.calls.length).toBe(submitsBeforeSecond + 1)
    expect(secondMicrotaskRan).toBe(false)
    const secondAtlas = await secondBuilding
    expect(h.device.pushErrorScope).not.toHaveBeenCalled()
    secondAtlas.dispose()

    const { clearDeviceMipPipelines } = await import('../src/atlas/gpuMipmaps.js')
    clearDeviceMipPipelines(h.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
    destroyDeviceGpuPool(h.device)
  })

  it('gates GPU color bleed on fragment storage buffers and workgroup limits, falling back to CPU bleed', async () => {
    expect(canUseGpuColorBleed(undefined, 64, 16)).toBe(true)
    expect(canUseGpuColorBleed({ maxStorageBuffersInFragmentStage: 4 }, 64, 16)).toBe(true)
    expect(canUseGpuColorBleed({ maxStorageBuffersInFragmentStage: 0 }, 64, 16)).toBe(false)
    expect(canUseGpuColorBleed({ maxStorageBuffersInFragmentStage: 1 }, 64, 16)).toBe(false)
    expect(canUseGpuColorBleed({ maxStorageBuffersPerShaderStage: 1 }, 64, 16)).toBe(false)
    expect(canUseGpuColorBleed({ maxComputeWorkgroupSizeX: 32 }, 64, 16)).toBe(false)
    expect(canUseGpuColorBleed({ maxComputeInvocationsPerWorkgroup: 32 }, 64, 16)).toBe(false)
    expect(canUseGpuColorBleed({ maxStorageBufferBindingSize: 1024 }, 64, 16)).toBe(false)

    expect(selectAtlasMode(true, 12, { maxComputeWorkgroupSizeX: 32 }, 1024, 1024)).toBe('tiled12')
    expect(
      selectAtlasMode(
        true,
        24,
        { maxStorageBufferBindingSize: 64, maxComputeWorkgroupStorageSize: 8192 },
        1024,
        1024,
      ),
    ).toBe('multi')

    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    const h = rendererHarness()
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      limits: {
        ...h.device.limits,
        maxStorageBuffersInFragmentStage: 0,
      },
    })
    const colorBand = new Uint8Array(32 * 8 * 4)
    const applyCpu = vi.fn()
    const input: RasterAtlas = {
      ...raster(32, 32),
      colorBand: { data: colorBand, top: 24, height: 8 },
    }
    registerDeferredColorBleed(colorBand, {
      white: new Uint8ClampedArray(32 * 8 * 4),
      black: new Uint8ClampedArray(32 * 8 * 4),
      width: 32,
      height: 8,
      pxRange: 4,
      applyCpu,
    })

    const atlas = await buildSdfAtlas(h.renderer, input, { mode: 'gpu' })
    expect(applyCpu).toHaveBeenCalledTimes(1)
    expect(h.device.createRenderPipeline).not.toHaveBeenCalled()
    expect(atlas.colorLayer).toBeTruthy()
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })

  it('warms the copy pipeline and flushes async JFA compile before the first strip upload on un-prewarmed buildGpuSdfAtlas', async () => {
    vi.stubGlobal('GPUTextureUsage', { ...TEXTURE_USAGE, STORAGE_BINDING: 8 })
    vi.stubGlobal(
      'ImageData',
      class {
        constructor(
          readonly width: number,
          readonly height: number,
        ) {}
      },
    )
    const h = rendererHarness()
    h.device.limits = { ...compatLimits, maxComputeInvocationsPerWorkgroup: 256 }
    Object.assign(h.device, {
      features: { has: (name: string) => name === 'texture-formats-tier1' },
      createComputePipelineAsync: vi.fn(
        (desc: Parameters<typeof h.device.createComputePipeline>[0]) => {
          h.events.push(`async:${desc.compute.entryPoint}`)
          return Promise.resolve(h.device.createComputePipeline(desc))
        },
      ),
    })
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(508, 860, 12))
    const firstSubmit = h.events.indexOf('submit')
    const firstAsync = h.events.indexOf('async:tiledStoreStripMain')
    const firstBlit = h.events.indexOf('upload')
    const stripUpload = h.events.indexOf('upload', firstBlit + 1)
    expect(firstAsync).toBeGreaterThanOrEqual(0)
    expect(firstBlit).toBeGreaterThan(firstAsync)
    expect(firstSubmit).toBeGreaterThan(firstBlit)
    expect(stripUpload).toBeGreaterThan(firstSubmit)
    expect(h.device.queue.submit.mock.calls[0]).toEqual([[]])
    atlas.dispose()
    destroyDeviceGpuPool(h.device)
  })
})

describe('gpuColorBleed full-band shader and headroom dispatch', () => {
  it('includes full-band cooperative horizontal scan, hLim uniform cutoff, and barrier preservation', () => {
    expect(COLOR_BLEED_WGSL).toContain('struct BleedParams{w:u32,h:u32,r:u32,hLim:u32}')
    // Classes are read from the uploads where they are needed, so no pass stores them.
    expect(COLOR_BLEED_WGSL).not.toMatch(/classifyMain|rawOut|rawIn/)
    expect(COLOR_BLEED_WGSL).toContain('fn horizMain(')
    expect(COLOR_BLEED_WGSL).toContain('fn bleedVert(')
    expect(COLOR_BLEED_WGSL).toContain('fn bleedResolveFrag(')
    expect(COLOR_BLEED_WGSL).toContain('workgroupUniformLoad')
    expect(COLOR_BLEED_WGSL).toContain('let tileHasInk=(bm0|bm1)!=0u')
    expect(COLOR_BLEED_WGSL).toContain('if(x>=B.w||y>=B.hLim){return vec4f(0.0);}')
    expect(COLOR_BLEED_WGSL).toContain('if(d2min>=bestD2){break;}')
  })

  it('matches brute-force row nearest-seed across 64-tile boundaries, barriers, ties, and arbitrary widths', () => {
    const firstTrailingBit = (v: number): number => {
      const u = v >>> 0
      if (u === 0) return 0
      return 31 - Math.clz32(u & -u)
    }
    const firstLeadingBit = (v: number): number => {
      const u = v >>> 0
      if (u === 0) return 0
      return 31 - Math.clz32(u)
    }

    const horizMirror = (rowRaw: Uint32Array): Uint32Array => {
      const w = rowRaw.length
      const out = new Uint32Array(w)
      const tiles = Math.ceil(w / 64)
      for (let t = 0; t < tiles; t++) {
        const bx = t * 64
        let bm0 = 0
        let bm1 = 0
        const hwRaw = new Uint32Array(64)
        for (let lid = 0; lid < 64; lid++) {
          const x = bx + lid
          const r0 = x < w ? rowRaw[x]! : 0
          hwRaw[lid] = r0
          if (r0 !== 0) {
            if (lid < 32) bm0 = (bm0 | (1 << lid)) >>> 0
            else bm1 = (bm1 | (1 << (lid - 32))) >>> 0
          }
        }
        const tileHasInk = (bm0 | bm1) !== 0
        let leftSeed = 0
        if (bx > 0 && (bm0 & 1) === 0) {
          const firstInk = tileHasInk
            ? bm0 !== 0
              ? firstTrailingBit(bm0)
              : 32 + firstTrailingBit(bm1)
            : 0
          const minSx = tileHasInk ? Math.max(0, bx - firstInk) : 0
          let foundLeft = false
          for (let sb = bx - 64; !foundLeft && sb + 63 >= minSx; sb -= 64) {
            let c0 = 0
            let c1 = 0
            for (let lid = 0; lid < 64; lid++) {
              const sx = sb + lid
              if (sx >= minSx && rowRaw[sx]! !== 0) {
                if (lid < 32) c0 = (c0 | (1 << lid)) >>> 0
                else c1 = (c1 | (1 << (lid - 32))) >>> 0
              }
            }
            if ((c0 | c1) !== 0) {
              const bestLid = c1 !== 0 ? 32 + firstLeadingBit(c1) : firstLeadingBit(c0)
              const sxu = sb + bestLid
              const rv = rowRaw[sxu]!
              const tag = (rv >>> 24 !== 0 ? 1 : 2) << 30
              leftSeed = (sxu | tag) >>> 0
              foundLeft = true
            }
          }
        }
        let rightSeed = 0
        const lastInk = tileHasInk
          ? bm1 !== 0
            ? 32 + firstLeadingBit(bm1)
            : firstLeadingBit(bm0)
          : 0
        if (bx + 64 < w && (bm1 & 0x80000000) === 0 && (!tileHasInk || lastInk < 62)) {
          const maxRx = tileHasInk ? Math.min(w - 1, bx + 125 - lastInk) : w - 1
          let foundRight = false
          for (let sb = bx + 64; !foundRight && sb <= maxRx; sb += 64) {
            let c0 = 0
            let c1 = 0
            for (let lid = 0; lid < 64; lid++) {
              const rx = sb + lid
              if (rx <= maxRx && rowRaw[rx]! !== 0) {
                if (lid < 32) c0 = (c0 | (1 << lid)) >>> 0
                else c1 = (c1 | (1 << (lid - 32))) >>> 0
              }
            }
            if ((c0 | c1) !== 0) {
              const bestLid = c0 !== 0 ? firstTrailingBit(c0) : 32 + firstTrailingBit(c1)
              const rxu = sb + bestLid
              const rv = rowRaw[rxu]!
              const tag = (rv >>> 24 !== 0 ? 1 : 2) << 30
              rightSeed = (rxu | tag) >>> 0
              foundRight = true
            }
          }
        }
        for (let lid = 0; lid < 64; lid++) {
          const x = bx + lid
          if (x >= w) continue
          const r0 = hwRaw[lid]!
          if (r0 !== 0) {
            const tag = (r0 >>> 24 !== 0 ? 1 : 2) << 30
            out[x] = (x | tag) >>> 0
            continue
          }
          const loL = lid < 32 ? (bm0 & (((1 << lid) - 1) >>> 0)) >>> 0 : bm0
          const hiL = lid < 32 ? 0 : (bm1 & (((1 << (lid - 32)) - 1) >>> 0)) >>> 0
          const loR = lid < 32 ? (bm0 & (lid === 31 ? 0 : (~1 << lid) >>> 0)) >>> 0 : 0
          const hiR =
            lid < 32 ? bm1 : (bm1 & (lid - 32 === 31 ? 0 : (~1 << (lid - 32)) >>> 0)) >>> 0
          let leftV = leftSeed
          if ((loL | hiL) !== 0) {
            const llid = hiL !== 0 ? 32 + firstLeadingBit(hiL) : firstLeadingBit(loL)
            const rv = hwRaw[llid]!
            const tag = (rv >>> 24 !== 0 ? 1 : 2) << 30
            leftV = ((bx + llid) | tag) >>> 0
          }
          let rightV = rightSeed
          if ((loR | hiR) !== 0) {
            const rlid = loR !== 0 ? firstTrailingBit(loR) : 32 + firstTrailingBit(hiR)
            const rv = hwRaw[rlid]!
            const tag = (rv >>> 24 !== 0 ? 1 : 2) << 30
            rightV = ((bx + rlid) | tag) >>> 0
          }
          const dL = leftV !== 0 ? (x - (leftV & 0x3fffffff)) >>> 0 : 0xffffffff
          const dR = rightV !== 0 ? ((rightV & 0x3fffffff) - x) >>> 0 : 0xffffffff
          out[x] = dL <= dR ? leftV : rightV
        }
      }
      return out
    }

    const horizOracle = (rowRaw: Uint32Array): Uint32Array => {
      const w = rowRaw.length
      const out = new Uint32Array(w)
      for (let x = 0; x < w; x++) {
        let bestD = Infinity
        let bestSeed = 0
        for (let sx = 0; sx < w; sx++) {
          const rv = rowRaw[sx]!
          if (rv === 0) continue
          const d = Math.abs(sx - x)
          if (d < bestD) {
            bestD = d
            const tag = (rv >>> 24 !== 0 ? 1 : 2) << 30
            bestSeed = (sx | tag) >>> 0
          }
        }
        out[x] = bestSeed
      }
      return out
    }

    let seed = 0x13579bdf
    const next = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0
      return seed
    }
    for (const w of [1, 17, 63, 64, 65, 127, 128, 129, 200]) {
      for (let t = 0; t < 8; t++) {
        const row = new Uint32Array(w)
        if (t > 0) {
          const count = 1 + (next() % Math.min(w, 6))
          for (let k = 0; k < count; k++) {
            const pos = next() % w
            row[pos] = k % 2 === 0 ? 2 : 0xff112233
          }
          if (w >= 97 && t === 1) {
            row[32] = 0xffaa0000
            row[96] = 2 // exact tie at x=64 across tile boundary -> left color must win!
          }
        }
        expect(Array.from(horizMirror(row))).toEqual(Array.from(horizOracle(row)))
      }
    }
  })

  it('encodes full-band radius and tight activeBleedHeight headroom on GPU dispatch', () => {
    const runWith = (w: number, h: number, pxRange: number, lastInkRow: number | null) => {
      const noop = (): void => undefined
      const uniforms: number[][] = []
      const uploads: number[] = []
      const dispatches: [number, number][] = []
      const device = {
        createShaderModule: () => ({}),
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createBindGroup: () => ({}),
        createTexture: (desc: { size: [number, number] }) => ({
          createView: () => ({}),
          destroy: noop,
          _size: desc.size,
        }),
        queue: {
          writeBuffer(_b: unknown, _o: number, data: ArrayBufferView) {
            const view = new Uint32Array(data.buffer, data.byteOffset, 4)
            uniforms.push(Array.from(view))
          },
          writeTexture(
            _d: unknown,
            _data: unknown,
            layout: { rowsPerImage?: number },
            size: [number, number],
          ) {
            uploads.push(layout.rowsPerImage ?? size[1])
          },
        },
      }
      const encoder = {
        beginComputePass: () => ({
          setPipeline: noop,
          setBindGroup: noop,
          dispatchWorkgroups(x: number, y = 1) {
            dispatches.push([x, y])
          },
          end: noop,
        }),
        beginRenderPass: () => ({
          setPipeline: noop,
          setBindGroup: noop,
          draw: noop,
          end: noop,
        }),
      }
      const pool = {
        uploadTexture: (tw: number, th: number) => ({
          createView: () => ({}),
          destroy: noop,
          _size: [tw, th],
        }),
        buffer: () => ({ destroy: noop }),
        ringAlloc: () => ({ buffer: {}, offset: 0 }),
      }
      const white = new Uint8ClampedArray(w * h * 4)
      const black = new Uint8ClampedArray(w * h * 4)
      if (lastInkRow !== null) {
        const i = (lastInkRow * w + 10) * 4
        white[i] = 240
        white[i + 1] = 120
        white[i + 2] = 40
        white[i + 3] = 255
        black[i] = 240
        black[i + 1] = 120
        black[i + 2] = 40
        black[i + 3] = 255
      }
      const bleed = {
        white,
        black,
        width: w,
        height: h,
        pxRange,
        bandTop: 0,
        data: new Uint8Array(w * h * 4),
        applyCpu: noop,
      }
      encodeGpuColorBleed(device as never, encoder, bleed, pool as never, [], undefined)
      return { uniforms: uniforms[0], uploads, dispatches }
    }

    // Standard <=512 band uses full height and full max(w, hLim) radius (not capped at 32)
    expect(runWith(128, 128, 4, 10)).toEqual({
      uniforms: [128, 128, 128, 128],
      uploads: [128, 128],
      dispatches: [[2, 128]],
    })

    // Tall headroom band (>512 height, >256 empty trailing rows) trims hLim to lastRow + 1 + max(pxRange*4, 128)
    expect(runWith(600, 1800, 12, 100)).toEqual({
      uniforms: [600, 1800, 600, 229],
      uploads: [229, 229],
      dispatches: [[10, 229]],
    })
    expect(runWith(600, 1200, 48, 50)).toEqual({
      uniforms: [600, 1200, 600, 243],
      uploads: [243, 243],
      dispatches: [[10, 243]],
    })

    // Empty band sets hLim = 0 and skips writeTexture uploads
    expect(runWith(600, 800, 12, null)).toEqual({
      uniforms: [600, 800, 600, 0],
      uploads: [],
      dispatches: [[10, 1]],
    })
  })
})

describe('Wave 4 GPU atlas resource-leak and correctness fixes', () => {
  it('destroys allocated colour texture when encodeGpuColorBleed throws in mipmap encoding', () => {
    const h = rendererHarness()
    const encoder = h.device.createCommandEncoder() as never
    const pool = createGpuPool(h.device)
    const transient: { destroy(): void }[] = []
    const white = new Uint8ClampedArray(4 * 4 * 4)
    const black = new Uint8ClampedArray(4 * 4 * 4)
    const bleed = {
      white,
      black,
      width: 4,
      height: 4,
      pxRange: 2,
      bandTop: 0,
      data: new Uint8Array(4 * 4 * 4),
      applyCpu: () => undefined,
    }
    const mipMod = {
      encodeMipmapChain: () => {
        throw new Error('mip encode boom')
      },
    }

    expect(() =>
      encodeGpuColorBleed(h.device as never, encoder, bleed, pool, transient, mipMod as never),
    ).toThrow('mip encode boom')

    const srgbTex = h.textures.find((t) => t.format === 'rgba8unorm-srgb')
    expect(srgbTex?.destroy).toHaveBeenCalledOnce()
    for (const r of transient) r.destroy()
    destroyDeviceGpuPool(h.device)
  })

  it('releases the scratch of finish when it throws inside encodeGpuSdf', async () => {
    const h = rendererHarness()
    const extraDestroy = vi.fn()

    await expect(
      encodeGpuSdf(h.device as never, raster(8, 8), 1, (_encoder, _texture, transient) => {
        transient.push({ destroy: extraDestroy })
        throw new Error('finish callback boom')
      }),
    ).rejects.toThrow('finish callback boom')

    expect(extraDestroy).toHaveBeenCalledOnce()
    expect(getGpuPoolStats(h.device)?.live).toBe(0)
    destroyDeviceGpuPool(h.device)
  })

  it('returns false when encodeGpuAtlasPatch falls back to CPU colour upload without queue.writeTexture or when generateAtlasMips rejects', async () => {
    const hNoWrite = rendererHarness()
    hNoWrite.device.limits = { ...hNoWrite.device.limits, maxStorageBuffersInFragmentStage: 1 }
    delete (hNoWrite.device.queue as { writeTexture?: unknown }).writeTexture
    const targetNoWrite = {
      sourceTexture: { mipLevelCount: 1, destroy: vi.fn() },
    } as never
    const colorPatch = {
      target: { mipLevelCount: 1 } as never,
      white: new Uint8ClampedArray(16),
      black: new Uint8ClampedArray(16),
      width: 2,
      height: 2,
      pxRange: 4,
      bandTop: 0,
      colorPatchTop: 0,
      runs: [{ x: 0, y: 0, top: 0, width: 2, height: 2 }],
      encodeCpu: () => new Uint8Array(16),
    }

    const okWithoutWrite = await encodeGpuAtlasPatch(
      hNoWrite.renderer,
      targetNoWrite,
      raster(16, 16),
      16,
      16,
      [{ x: 0, y: 0, top: 0, width: 8, height: 8 }],
      new AbortController().signal,
      colorPatch,
    )
    expect(okWithoutWrite).toBe(false)
    destroyDeviceGpuPool(hNoWrite.device)

    const hMipFail = rendererHarness()
    hMipFail.generateMipmaps.mockImplementationOnce(() => {
      throw new Error('mip regen fail')
    })
    const targetMipFail = {
      sourceTexture: { mipLevelCount: 2, destroy: vi.fn() },
    } as never

    const okAfterMipFail = await encodeGpuAtlasPatch(
      hMipFail.renderer,
      targetMipFail,
      raster(16, 16),
      16,
      16,
      [{ x: 0, y: 0, top: 0, width: 8, height: 8 }],
      new AbortController().signal,
    )
    expect(okAfterMipFail).toBe(false)
    destroyDeviceGpuPool(hMipFail.device)
  })

  it('isolates oversized uniform allocations from ringBuffers and destroys both on discardRing', () => {
    const h = rendererHarness()
    const pool = createGpuPool(h.device)
    const oversized = pool.ringAlloc(POOL_RING_BYTES + 256, 4)
    const normal = pool.ringAlloc(64, 4)

    expect(oversized.offset).toBe(0)
    expect(normal.offset).toBe(0)
    expect(normal.buffer).not.toBe(oversized.buffer)
    expect(h.buffers).toHaveLength(2)

    pool.discardRing()
    expect(h.buffers[0]!.destroy).toHaveBeenCalledOnce()
    expect(h.buffers[1]!.destroy).toHaveBeenCalledOnce()
    destroyDeviceGpuPool(h.device)
  })

  it('clears the pending promise cache on fulfillment in prepareMipPipelineAsync', async () => {
    const h = rendererHarness()
    const createRenderPipelineAsync = vi
      .fn()
      .mockResolvedValueOnce(undefined)
      .mockResolvedValueOnce({ label: 'mip-pipeline' })
    Object.assign(h.device, {
      createRenderPipelineAsync,
      createSampler: vi.fn(() => ({})),
      createBindGroupLayout: vi.fn(() => ({})),
      createPipelineLayout: vi.fn(() => ({})),
    })

    await prepareMipPipelineAsync(h.device, 'r8unorm')
    await prepareMipPipelineAsync(h.device, 'r8unorm')
    expect(createRenderPipelineAsync).toHaveBeenCalledTimes(2)

    // Subsequent call sees cached pipeline immediately without calling createRenderPipelineAsync again
    await prepareMipPipelineAsync(h.device, 'r8unorm')
    expect(createRenderPipelineAsync).toHaveBeenCalledTimes(2)
    clearDeviceMipPipelines(h.device as unknown as Parameters<typeof clearDeviceMipPipelines>[0])
  })

  it('throws AbortError in appendGlyphs when aborted during encodeGpuAtlasPatch', async () => {
    const h = rendererHarness()
    const mockCtx = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '',
      globalCompositeOperation: 'source-over',
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      fillText: vi.fn(),
      drawImage: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      resetTransform: vi.fn(),
      scale: vi.fn(),
      translate: vi.fn(),
      setTransform: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(Math.max(1, width) * Math.max(1, height) * 4),
      })),
      measureText: vi.fn(() => ({
        width: 30,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 30,
        actualBoundingBoxAscent: 30,
        actualBoundingBoxDescent: 10,
        fontBoundingBoxAscent: 40,
        fontBoundingBoxDescent: 10,
      })),
    } as unknown as CanvasRenderingContext2D
    const spy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx)
    try {
      const { rasterizeGlyphAtlas } = await import('../src/atlas/rasterize.js')
      const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
      const req = (character: string) => ({
        key: `face\u0000${character}`,
        character,
        font: {
          key: 'face',
          canvasFont: '400 48px sans-serif',
          family: 'sans-serif',
          weight: '400',
          style: 'normal',
          stretch: '100%',
          variant: 'normal',
          kerning: 'auto',
          featureSettings: 'normal',
          variationSettings: 'normal',
          opticalSizing: 'auto',
          size: 48,
        },
      })
      const baseRaster = await rasterizeGlyphAtlas(document, [req('A')], {
        padding: 12,
        appendable: 'headroom',
        gpuUpload: true,
      })
      const liveAtlas = await buildSdfAtlas(h.renderer, baseRaster, { mode: 'gpu' })
      const controller = new AbortController()
      h.device.queue.submit.mockImplementationOnce(() => {
        controller.abort()
      })

      await expect(
        appendGlyphs(h.renderer, document, liveAtlas, [req('A'), req('B')], {}, controller.signal),
      ).rejects.toMatchObject({ name: 'AbortError' })

      liveAtlas.dispose()
      destroyDeviceGpuPool(h.device)
    } finally {
      spy.mockRestore()
    }
  })
})
