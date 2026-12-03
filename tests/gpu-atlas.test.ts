import {
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  WebGPUBackend,
  type WebGPURenderer,
} from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from 'vitest'

import { encodeColorBand } from '../src/atlas/colorGlyphs.js'
import { createColorLayer } from '../src/atlas/colorTexture.js'
import { buildSdfAtlas } from '../src/atlas/buildAtlas.js'
import {
  buildGpuSdfAtlas,
  encodeGpuSdf,
  encodeGpuSdfPatch,
  prepareAtlasPasses,
} from '../src/atlas/gpuAtlas.js'
import {
  createGpuPool,
  destroyDeviceGpuPool,
  getDeviceGpuPool,
  getGpuPoolStats,
  openErrorScopes,
  POOL_IDLE_TRIM_MS,
  POOL_RING_BYTES,
  poolSizeClass,
  registerDeferredColorBleed,
  trimDeviceGpuPool,
} from '../src/atlas/gpuCommon.js'
import { buildFallbackJfaWgsl as buildJfaWgsl } from '../src/atlas/jfaWgslFallback.js'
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

function raster(width: number, height: number, pxRange = 4): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  return { canvas, width, height, bakeSize: 32, pxRange, glyphs: new Map() }
}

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
  const scopes: ErrorFilter[] = []
  const report = vi.fn<(filter: ErrorFilter) => Promise<{ message: string } | null>>(() =>
    Promise.resolve(null),
  )
  const pipeline = (entryPoint: string) => ({
    entryPoint,
    getBindGroupLayout: (index: number) => `${entryPoint} layout ${index}`,
  })
  const pass = () => ({
    setPipeline: (made: { entryPoint: string }) => void events.push(made.entryPoint),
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
      beginRenderPass: vi.fn(() => {
        events.push('render pass')
        return pass()
      }),
      finish: () => 'commands',
    })),
    queue: {
      writeBuffer: vi.fn(
        (_buffer: unknown, _offset: number, _data: Int32Array) => void events.push('write params'),
      ),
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
  return { device, events, buffers, textures, bindGroups, dispatches, scopes, report }
}

/** A WebGPU backend around a fake device, with three's mip pass mocked. */
function rendererHarness() {
  const fake = fakeDevice()
  const backend = Object.create(WebGPUBackend.prototype) as WebGPUBackend
  const generateMipmaps = vi.fn()
  Object.assign(backend, { device: fake.device, generateMipmaps })
  const initTexture = vi.fn()
  const renderer = {
    backend,
    getMaxAnisotropy: () => 16,
    init: vi.fn(() => Promise.resolve()),
    initTexture,
  } as unknown as WebGPURenderer
  return { renderer, generateMipmaps, initTexture, ...fake }
}

const output = (h: ReturnType<typeof rendererHarness>) =>
  h.textures.find((texture) => texture.format === 'r8unorm')!

describe('buildGpuSdfAtlas', () => {
  it('dispatches the 2-pass separable passes on compat limits with partial-tile coverage', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    // sepHorizMain dispatches 64x1 workgroups per row: [ceil(17 / 64), 33], then fullscreen resolveFrag.
    expect(h.dispatches).toEqual([[1, 33]])
    atlas.dispose()
  })

  it('uploads, runs horizontal separable pass and resolves in one submission, then releases transients', async () => {
    const h = rendererHarness()
    const input = raster(17, 33)
    const atlas = await buildGpuSdfAtlas(h.renderer, input)
    const upload = h.textures.find((texture) => texture.format === 'rgba8unorm')!
    expect(h.device.queue.copyExternalImageToTexture).toHaveBeenCalledWith(
      { source: input.canvas, flipY: false },
      { texture: upload, premultipliedAlpha: false },
      [17, 33],
    )
    expect(h.events.slice(h.events.indexOf('upload'))).toEqual([
      'upload',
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
      'destroy rgba8unorm',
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
    expect(horiz!.entries[0]!.resource).toEqual({ buffer: uniforms, offset: 0, size: 16 })
    expect(horiz!.entries[1]!.resource).toEqual({ texture: 'rgba8unorm' })
    expect(horiz!.entries[2]!.resource).toEqual({ buffer: seed, offset: 0, size: 40 * 20 * 4 })
    expect(resolve!.entries[0]!.resource).toEqual({ buffer: uniforms, offset: 0, size: 16 })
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
    expect(h.device.createShaderModule.mock.calls[0]![0].code).toBe(buildJfaWgsl(8, false))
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
      maxBufferSize: 16,
      maxStorageBufferBindingSize: 16,
      maxStorageBuffersPerShaderStage: 0,
    }
    Object.assign(h.device, { features: new Set(['texture-formats-tier1']) })
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(129, 65, 12))
    expect(h.buffers.map((buffer) => buffer.size)).toEqual([16])
    atlas.dispose()
    const wide = await buildGpuSdfAtlas(h.renderer, raster(129, 65, 24))
    expect(h.buffers.map((buffer) => buffer.size)).toEqual([16, 16])
    wide.dispose()
    destroyDeviceGpuPool(h.device)
    await expect(buildGpuSdfAtlas(h.renderer, raster(129, 65, 40))).rejects.toThrow(
      'maxStorageBuffersPerShaderStage',
    )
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
    expect(h.bindGroups[0]!.entries[1]!.resource).toEqual({ texture: 'rgba8unorm' })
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

    // Large tier-1 pxRange <= 12 (> 450k texels) upgrades to 2-pass sepHorizPx12 + sepVertPx12.
    const aLarge = await buildGpuSdfAtlas(h.renderer, raster(1024, 512, 12))
    expect(h.dispatches.slice(-2)).toEqual([
      [16, 128],
      [64, 32],
    ])
    aLarge.dispose()

    // pxRange = 24..40 uses the 2-pass wide separable pipelines on tier-1 when storage fits.
    for (const range of [24, 32, 40]) {
      const a = await buildGpuSdfAtlas(h.renderer, raster(17, 33, range))
      a.dispose()
    }
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain', 'sepHorizPx12', 'sepVertPx12', 'sepHorizMain', 'sepVertStoreMain'])
    expect(h.events).toContain('sepVertStoreMain')

    // When storage buffer limits are tighter than the atlas buffer, <= 12 uses single-pass tiledStoreMain and <= 32 uses tiledStoreWideMain.
    const hTightStorage = rendererHarness()
    hTightStorage.device.limits = { ...h.device.limits, maxStorageBufferBindingSize: 1024 }
    Object.assign(hTightStorage.device, { features: tier1Features })
    ;(await buildGpuSdfAtlas(hTightStorage.renderer, raster(17, 33, 12))).dispose()
    expect(hTightStorage.buffers[0]!.destroy).toHaveBeenCalledOnce()
    const atlasWideTiled = await buildGpuSdfAtlas(hTightStorage.renderer, raster(17, 33, 32))
    expect(hTightStorage.buffers.map((buffer) => [buffer.size, buffer.usage])).toEqual([
      [POOL_RING_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST],
      [POOL_RING_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST],
    ])
    expect(
      hTightStorage.device.createComputePipeline.mock.calls.map(
        ([desc]) => desc.compute.entryPoint,
      ),
    ).toEqual(['tiledStoreMain', 'tiledStoreWideMain'])
    atlasWideTiled.dispose()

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
        const wgsl = buildJfaWgsl(dim, directStore)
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
      const wgsl = buildJfaWgsl(dim, true)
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
      const tiled32Bytes = (arrSize('wb32') + arrSize('ws32')) * 4 + 16
      expect(tiled12Bytes).toBeLessThanOrEqual(8000)
      expect(tiled32Bytes).toBeLessThanOrEqual(16384)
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
    prepareAtlasPasses(h.renderer)
    prepareAtlasPasses(h.renderer)
    await vi.dynamicImportSettled()
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    expect(h.device.createComputePipeline).toHaveBeenCalledTimes(1)
    expect(h.device.createRenderPipeline).toHaveBeenCalledTimes(1)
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
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain'])

    prepareAtlasPasses(h.renderer, 30)
    prepareAtlasPasses(h.renderer, 30)
    expect(h.device.createShaderModule).toHaveBeenCalledOnce()
    expect(
      h.device.createComputePipeline.mock.calls.map(([desc]) => desc.compute.entryPoint),
    ).toEqual(['tiledStoreMain', 'sepHorizMain', 'sepVertStoreMain'])
    expect(h.device.queue.submit).toHaveBeenCalledTimes(2)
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
    expect(finish).toHaveBeenCalledWith(expect.anything(), field)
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

describe('atlas GPU resource pool and explicit layouts', () => {
  it('computes power-of-two and sub-pow2 buffer size classes above 512 KiB', () => {
    expect(poolSizeClass(16)).toBe(256)
    expect(poolSizeClass(17 * 33 * 4)).toBe(4096)
    expect(poolSizeClass(512 * 1024)).toBe(512 * 1024)
    // 1 MiB class breaks at 11/16 (720,896) and 3/4 (786,432).
    expect(poolSizeClass(512 * 1024 + 4)).toBe((1024 * 1024 * 11) / 16)
    expect(poolSizeClass(750_000)).toBe((1024 * 1024 * 3) / 4)
    expect(poolSizeClass(800_000)).toBe(1024 * 1024)
    expect(poolSizeClass(1000, 1500)).toBe(1024)
    expect(poolSizeClass(1600, 1500)).toBe(1600)
  })

  it('frees cold first-build transients and reuses pooled scratch buffers, upload textures, and uniform ring slots on subsequent builds', async () => {
    const h = rendererHarness()
    const a1 = await buildGpuSdfAtlas(h.renderer, raster(17, 33))
    // Cold Build #1 destroys upload, seed, and uniform ring immediately leaving 0 resident scratch.
    expect(getGpuPoolStats(h.device)).toMatchObject({
      createdBuffers: 1,
      createdTextures: 1,
      reused: 0,
      idle: 0,
      live: 0,
    })
    for (const b of h.buffers) expect(b.destroy).toHaveBeenCalledOnce()

    // Build #2 activates warm pooling and retains scratch buffers/textures.
    const a2 = await buildGpuSdfAtlas(h.renderer, raster(20, 40))
    expect(getGpuPoolStats(h.device)).toMatchObject({
      createdBuffers: 2,
      createdTextures: 2,
      reused: 0,
      idle: 2,
      live: 0,
    })

    // Build #3 reuses Build #2's pooled buffer, upload texture, and uniform ring buffer.
    const a3 = await buildGpuSdfAtlas(h.renderer, raster(22, 44))
    const stats = getGpuPoolStats(h.device)
    expect(stats).toMatchObject({
      createdBuffers: 2,
      createdTextures: 2,
      reused: 2,
      idle: 2,
      live: 0,
    })
    expect(h.buffers).toHaveLength(4)
    expect(h.textures.filter((t) => t.format === 'rgba8unorm')).toHaveLength(2)
    expect(h.device.queue.writeBuffer.mock.calls[1]![1]).toBe(0)
    expect(h.device.queue.writeBuffer.mock.calls[2]![1]).toBe(0)
    destroyDeviceGpuPool(h.device)
    a1.dispose()
    a2.dispose()
    a3.dispose()
  })

  it('evicts idle pool resources only after the 5-second idle timeout', () => {
    const h = fakeDevice()
    let clock = 100
    let scheduled: (() => void) | undefined
    let scheduledMs = 0
    const pool = createGpuPool(h.device, {
      now: () => clock,
      setTimer: (fn, ms) => {
        scheduled = fn
        scheduledMs = ms
        return 42
      },
      clearTimer: vi.fn(),
    })
    const buf = pool.buffer(1024, BUFFER_USAGE.STORAGE)
    const tex = pool.uploadTexture(17, 33, 'rgba8unorm', TEXTURE_USAGE.COPY_DST)
    expect(pool.stats().live).toBe(2)
    pool.give(buf)
    pool.give(tex)
    expect(scheduledMs).toBe(POOL_IDLE_TRIM_MS)
    expect(pool.stats().idle).toBe(2)

    clock += POOL_IDLE_TRIM_MS - 1
    scheduled?.()
    expect(pool.stats().idle).toBe(2)
    expect(h.buffers[0]!.destroy).not.toHaveBeenCalled()

    clock += 1
    scheduled?.()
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

    clock += POOL_IDLE_TRIM_MS
    scheduled?.()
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
    expect(h.events).toContain('classifyMain')
    expect(h.events).toContain('horizMain')
    expect(h.events).toContain('bleedResolveFrag')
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
    // Warm `tiled12` first, then run a >450k raster (`sep12`) + deferred bleed: both must compile async.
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
      ...raster(1024, 512),
      colorBand: { top: 0, height: 8, data },
    }
    const atlas = await buildGpuSdfAtlas(h.renderer, bigRaster)
    expect(syncComputeCalls).toEqual([])
    expect(syncRenderCalls).toEqual([])
    expect(asyncComputeCalls).toEqual([
      'tiledStoreMain',
      'classifyMain',
      'horizMain',
      'sepHorizPx12',
      'sepVertPx12',
    ])
    expect(asyncRenderCalls).toEqual(['bleedResolveFrag'])
    atlas.dispose()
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
    expect(h.textures.filter((t) => t.format === 'r8unorm')).toHaveLength(2)

    // Second patch reuses both pooled rgba8unorm upload and pooled r8unorm patch textures.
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
    expect(h.textures.filter((t) => t.format === 'r8unorm')).toHaveLength(2)
    expect(getGpuPoolStats(h.device)!.reused).toBeGreaterThanOrEqual(2)

    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })

  it('skips redundant error scopes in generateAtlasMips after mip generation is proven on a device', async () => {
    const h = rendererHarness()
    const atlas = await buildGpuSdfAtlas(h.renderer, raster(32, 32), { mipmaps: true })
    // 3 from encodeGpuSdf + 3 from initial generateAtlasMips.
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(6)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(6)

    const { generateAtlasMips } = await import('../src/atlas/gpuAtlas.js')
    await generateAtlasMips(h.renderer, atlas.texture)
    expect(h.device.pushErrorScope).toHaveBeenCalledTimes(6)
    expect(h.device.popErrorScope).toHaveBeenCalledTimes(6)
    expect(h.generateMipmaps).toHaveBeenCalledTimes(2)

    destroyDeviceGpuPool(h.device)
    atlas.dispose()
  })
})
