import { Texture, type WebGPURenderer } from 'three/webgpu'
import { afterEach, expect, it, vi } from 'vitest'
import type { AtlasDevice } from '../src/atlas/gpuAtlas.js'
import type { RasterAtlas, SdfAtlas } from '../src/types.js'

const mocks = vi.hoisted(() => ({ gpu: vi.fn() }))
vi.mock('../src/atlas/gpuEncode.js', () => ({ buildGpuSdfAtlas: mocks.gpu }))
const raster: RasterAtlas = {
  width: 4,
  height: 4,
  pxRange: 2,
  bakeSize: 32,
  glyphs: new Map(),
  canvas: document.createElement('canvas'),
}
const renderer = { getMaxAnisotropy: () => 1 } as WebGPURenderer
const colorRaster = { ...raster, colorBand: { top: 0, height: 4, data: new Uint8Array(64) } }
const base = (): Omit<SdfAtlas, 'dispose'> & { dispose: ReturnType<typeof vi.fn<() => void>> } => ({
  ...raster,
  texture: new Texture(),
  mode: 'gpu',
  dispose: vi.fn<() => void>(),
})

afterEach(() => {
  vi.doUnmock('../src/atlas/colorTexture.js')
  vi.resetModules()
})

it('never loads the colour module for an atlas without a colour band', async () => {
  vi.resetModules()
  const load = vi.fn(() => {
    throw new Error('unexpected colour import')
  })
  vi.doMock('../src/atlas/colorTexture.js', load)
  const atlas = base()
  mocks.gpu.mockResolvedValue(atlas)
  const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
  await expect(buildSdfAtlas(renderer, raster, { mode: 'gpu' })).resolves.toBe(atlas)
  expect(load).not.toHaveBeenCalled()
})

it('releases the SDF if cancellation arrives while the colour module is loading', async () => {
  vi.resetModules()
  const controller = new AbortController()
  const createColorLayer = vi.fn()
  vi.doMock('../src/atlas/colorTexture.js', () => {
    controller.abort(new Error('cancel lazy colour'))
    return { createColorLayer }
  })
  const atlas = base()
  mocks.gpu.mockResolvedValue(atlas)
  const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
  await expect(
    buildSdfAtlas(renderer, colorRaster, { mode: 'gpu', signal: controller.signal }),
  ).rejects.toThrow('cancel lazy colour')
  expect(atlas.dispose).toHaveBeenCalledOnce()
  expect(createColorLayer).not.toHaveBeenCalled()
})

it('releases both textures once if cancellation arrives during colour texture creation', async () => {
  vi.resetModules()
  const controller = new AbortController()
  const texture = new Texture()
  const dispose = vi.spyOn(texture, 'dispose')
  vi.doMock('../src/atlas/colorTexture.js', () => ({
    createColorLayer: () => {
      controller.abort(new Error('cancel colour texture'))
      return { texture, top: 0, height: 4 }
    },
  }))
  const atlas = base()
  mocks.gpu.mockResolvedValue(atlas)
  const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
  await expect(
    buildSdfAtlas(renderer, colorRaster, { mode: 'gpu', signal: controller.signal }),
  ).rejects.toThrow('cancel colour texture')
  expect(atlas.dispose).toHaveBeenCalledOnce()
  expect(dispose).toHaveBeenCalledOnce()
})

it('loads the GPU encoder only when needed and starts the build once it arrives', async () => {
  const atlas = base()
  mocks.gpu.mockReset().mockResolvedValue(atlas)
  const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
  const pending = buildSdfAtlas(renderer, raster, { mode: 'auto' })
  expect(mocks.gpu).not.toHaveBeenCalled()
  await expect(pending).resolves.toBe(atlas)
  expect(mocks.gpu).toHaveBeenCalledOnce()
})

it('stops before GPU dispatch when cancellation arrives during colour module loading', async () => {
  const controller = new AbortController()
  vi.doMock('../src/atlas/colorTexture.js', () => {
    controller.abort(new Error('cancel GPU build'))
    return { createColorLayer: vi.fn() }
  })
  mocks.gpu.mockClear()
  const { buildSdfAtlas } = await import('../src/atlas/buildAtlas.js')
  const provisional = { stage: vi.fn(), rollback: vi.fn() }
  await expect(
    buildSdfAtlas(renderer, colorRaster, { mode: 'auto', signal: controller.signal }, provisional),
  ).rejects.toThrow('cancel GPU build')
  expect(mocks.gpu).not.toHaveBeenCalled()
  expect(provisional.stage).not.toHaveBeenCalled()
  expect(provisional.rollback).toHaveBeenCalledOnce()
})

it('prepares a device without direct atlas storage in the same turn, unless cancelled', async () => {
  const gpu = await import('../src/atlas/gpuAtlas.js')
  const createShaderModule = vi.fn(() => ({}))
  const device = {
    createShaderModule,
    createComputePipeline: vi.fn(() => ({})),
    createRenderPipeline: vi.fn(() => ({})),
    queue: { submit: vi.fn() },
  } as unknown as AtlasDevice
  gpu.prepareAtlasDevicePasses(device, 12, false, AbortSignal.abort())
  expect(createShaderModule).not.toHaveBeenCalled()
  // Every kernel ships with the encoder: no second file to wait for.
  gpu.prepareAtlasDevicePasses(device, 12)
  expect(createShaderModule).toHaveBeenCalledOnce()
})

it('loads the Three.js mipmap helper only for fallback mipmaps and respects cancellation', async () => {
  const warm = vi.fn()
  const load = vi.fn(() => ({ warmThreeMipmapPipeline: warm }))
  vi.doMock('../src/atlas/threeMips.js', load)
  try {
    const gpu = await import('../src/atlas/gpuAtlas.js')
    const device = {
      createShaderModule: () => ({}),
      createRenderPipelineAsync: vi.fn(),
      createComputePipeline: vi.fn(),
      createRenderPipeline: vi.fn(),
      queue: { submit: vi.fn() },
    }
    const target = { backend: { device } } as unknown as WebGPURenderer
    gpu.prepareAtlasPasses(target)
    await vi.dynamicImportSettled()
    expect(load).not.toHaveBeenCalled()
    const controller = new AbortController()
    gpu.prepareAtlasPasses(target, 12, true, controller.signal)
    controller.abort()
    await vi.dynamicImportSettled()
    expect(load).toHaveBeenCalledOnce()
    expect(warm).not.toHaveBeenCalled()
    gpu.prepareAtlasPasses(target, 12, true)
    expect(warm).toHaveBeenCalledWith(target, device)
  } finally {
    vi.doUnmock('../src/atlas/threeMips.js')
  }
})

it('honours prewarming before the GPU module arrives, and cancels deferred work', async () => {
  const { prepareGpuAtlas, prepareGpuAtlasDevice } = await import('../src/atlas/gpuLoader.js')
  const { gpuAtlasDevices } = await import('../src/atlas/coldAtlas.js')
  const prepare = vi.fn()
  const prepareDevice = vi.fn()
  vi.doMock('../src/atlas/gpuAtlas.js', () => ({
    prepareAtlasPasses: prepare,
    prepareAtlasDevicePasses: prepareDevice,
  }))
  try {
    const device = {} as AtlasDevice
    const renderer = { backend: { device } } as unknown as WebGPURenderer
    const controller = new AbortController()
    prepareGpuAtlas(renderer, 12, false, controller.signal)
    expect(gpuAtlasDevices.has(device)).toBe(true)
    controller.abort()
    await vi.dynamicImportSettled()
    expect(prepare).not.toHaveBeenCalled()
    prepareGpuAtlasDevice(device, 6, true, undefined, 100)
    expect(prepareDevice).toHaveBeenCalledWith(device, 6, true, undefined, 100)
    const cancelled = {} as AtlasDevice
    prepareGpuAtlasDevice(cancelled, 6, true, AbortSignal.abort())
    expect(gpuAtlasDevices.has(cancelled)).toBe(false)
    expect(prepareDevice).toHaveBeenCalledOnce()
  } finally {
    vi.doUnmock('../src/atlas/gpuAtlas.js')
  }
})
