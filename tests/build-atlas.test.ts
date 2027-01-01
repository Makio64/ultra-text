import { DataTexture } from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RasterAtlas, SdfAtlas } from '../src/types.js'

const atlasMocks = vi.hoisted(() => ({
  cpu: vi.fn(),
  gpu: vi.fn(),
}))

vi.mock('../src/atlas/cpuAtlas.js', () => ({
  buildCpuSdfAtlas: atlasMocks.cpu,
}))

vi.mock('../src/atlas/gpuEncode.js', () => ({
  buildGpuSdfAtlas: atlasMocks.gpu,
}))

import { buildSdfAtlas } from '../src/atlas/buildAtlas.js'
import { encodeGustavsonSdfPatch } from '../src/atlas/appendAtlas.js'
import * as gpuAtlasModule from '../src/atlas/gpuAtlas.js'
import { rasterRgbaCache } from '../src/atlas/rasterize.js'
import { gpuAtlasDevices } from '../src/atlas/coldAtlas.js'
import {
  registerDeferredColorBleed,
  takeDeferredColorBleed,
  TILED_MAX_TEXELS,
} from '../src/atlas/gpuCommon.js'

const renderer = {} as Parameters<typeof buildSdfAtlas>[0]
const raster = {
  width: 4,
  height: 4,
  pxRange: 2,
  bakeSize: 32,
  glyphs: new Map(),
  canvas: document.createElement('canvas'),
} satisfies RasterAtlas

type TestAtlas = Omit<SdfAtlas, 'dispose'> & { dispose: ReturnType<typeof vi.fn> }

function atlas(mode: 'gpu' | 'cpu'): TestAtlas {
  return {
    texture: {} as SdfAtlas['texture'],
    width: 4,
    height: 4,
    pxRange: 2,
    bakeSize: 32,
    glyphs: new Map(),
    mode,
    dispose: vi.fn(),
  }
}

describe('buildSdfAtlas', () => {
  beforeEach(() => {
    atlasMocks.cpu.mockReset()
    atlasMocks.gpu.mockReset()
  })

  it('uses the CPU implementation directly when requested', async () => {
    const cpuAtlas = atlas('cpu')
    atlasMocks.cpu.mockReturnValue(cpuAtlas)

    await expect(buildSdfAtlas(renderer, raster, { mode: 'cpu' })).resolves.toBe(cpuAtlas)
    expect(atlasMocks.gpu).not.toHaveBeenCalled()
    expect(atlasMocks.cpu).toHaveBeenCalledOnce()
  })

  it('uses GPU mode and propagates a forced GPU failure', async () => {
    const gpuAtlas = atlas('gpu')
    atlasMocks.gpu.mockResolvedValueOnce(gpuAtlas)
    await expect(buildSdfAtlas(renderer, raster, { mode: 'gpu' })).resolves.toBe(gpuAtlas)

    atlasMocks.gpu.mockRejectedValueOnce(new Error('WebGPU unavailable'))
    await expect(buildSdfAtlas(renderer, raster, { mode: 'gpu' })).rejects.toThrow(
      'WebGPU unavailable',
    )
    expect(atlasMocks.cpu).not.toHaveBeenCalled()
  })

  it('returns the rows of monochrome shapes on the atlas, and repeats them on its texture', async () => {
    for (const mode of ['cpu', 'gpu'] as const) {
      const built = {
        ...atlas(mode),
        shapeTop: 12,
        texture: { userData: {} } as SdfAtlas['texture'],
      }
      atlasMocks[mode].mockResolvedValueOnce(built)
      const result = await buildSdfAtlas(renderer, raster, { mode })
      expect(result).toBe(built)
      expect(result.shapeTop).toBe(12)
      // For a material that is handed the texture without the field.
      expect(built.texture.userData).toEqual({ ultraShapeTop: 12 })

      const plain = { ...atlas(mode), texture: { userData: {} } as SdfAtlas['texture'] }
      atlasMocks[mode].mockResolvedValueOnce(plain)
      const none = await buildSdfAtlas(renderer, raster, { mode })
      expect('shapeTop' in none).toBe(false)
      expect(plain.texture.userData).toEqual({})
    }
  })

  it('forwards opt-in mip and anisotropy settings to the selected builder', async () => {
    const gpuAtlas = atlas('gpu')
    atlasMocks.gpu.mockResolvedValueOnce(gpuAtlas)

    await expect(
      buildSdfAtlas(renderer, raster, {
        mode: 'gpu',
        mipmaps: true,
        anisotropy: 4,
      }),
    ).resolves.toBe(gpuAtlas)
    expect(atlasMocks.gpu).toHaveBeenCalledWith(renderer, raster, {
      mode: 'gpu',
      mipmaps: true,
      anisotropy: 4,
    })
  })

  it('falls back to the exact CPU transform in auto mode and warns once per page', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const cpuAtlas = atlas('cpu')
    atlasMocks.gpu.mockRejectedValueOnce(new Error('WebGPU unavailable'))
    atlasMocks.cpu.mockReturnValueOnce(cpuAtlas)

    await expect(buildSdfAtlas(renderer, raster)).resolves.toBe(cpuAtlas)
    expect(atlasMocks.cpu).toHaveBeenCalledWith(raster, {})
    // The 10-100× slower path must be diagnosable, but not spam every rebuild.
    expect(warn).toHaveBeenCalledOnce()
    expect(warn.mock.calls[0]![0]).toContain('falling back')

    atlasMocks.gpu.mockRejectedValueOnce(new Error('still unavailable'))
    atlasMocks.cpu.mockReturnValueOnce(atlas('cpu'))
    await buildSdfAtlas(renderer, raster)
    expect(warn).toHaveBeenCalledOnce()
  })

  it('honors aborts before work and disposes a completed GPU atlas after a late abort', async () => {
    const early = new AbortController()
    early.abort(new DOMException('early', 'AbortError'))
    await expect(buildSdfAtlas(renderer, raster, { signal: early.signal })).rejects.toThrow('early')
    expect(atlasMocks.gpu).not.toHaveBeenCalled()

    const late = new AbortController()
    const gpuAtlas = atlas('gpu')
    atlasMocks.gpu.mockImplementationOnce(() => {
      late.abort(new DOMException('late', 'AbortError'))
      return Promise.resolve(gpuAtlas)
    })
    await expect(buildSdfAtlas(renderer, raster, { signal: late.signal })).rejects.toThrow('late')
    expect(gpuAtlas.dispose).toHaveBeenCalledOnce()
    expect(atlasMocks.cpu).not.toHaveBeenCalled()
  })

  it('disposes a completed CPU atlas if the signal aborts at its asynchronous boundary', async () => {
    const controller = new AbortController()
    const cpuAtlas = atlas('cpu')
    atlasMocks.cpu.mockImplementationOnce(() => {
      controller.abort(new DOMException('late CPU cancellation', 'AbortError'))
      return Promise.resolve(cpuAtlas)
    })
    await expect(
      buildSdfAtlas(renderer, raster, { mode: 'cpu', signal: controller.signal }),
    ).rejects.toThrow('late CPU cancellation')
    expect(cpuAtlas.dispose).toHaveBeenCalledOnce()
  })
})

describe('the first atlas of a device', () => {
  const nvidia = { vendor: 'nvidia', architecture: 'blackwell', device: '', description: '' }
  function native(info: Partial<typeof nvidia> = nvidia) {
    const device = { adapterInfo: { ...nvidia, ...info } }
    const gpu = { initialized: true, backend: { isWebGPUBackend: true, device } }
    return { device, renderer: gpu as unknown as typeof renderer }
  }
  beforeEach(() => {
    atlasMocks.cpu.mockReset().mockResolvedValue(atlas('cpu'))
    atlasMocks.gpu.mockReset().mockResolvedValue(atlas('gpu'))
  })
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it.each([
    ['Win32', { vendor: 'nvidia' }],
    ['Win32', { vendor: 'amd', architecture: 'rdna-3' }],
    ['Win32', { vendor: 'intel', architecture: 'xe-2lpg' }],
    ['MacIntel', { vendor: 'apple', architecture: 'metal-3' }],
    ['Linux armv81', { vendor: 'qualcomm', architecture: 'adreno-8xx' }],
  ])('comes from the CPU on %s with %o, under the worker size policy', async (platform, info) => {
    vi.stubGlobal('WebAssembly', undefined)
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform)
    const prepare = vi
      .spyOn(gpuAtlasModule, 'prepareAtlasPasses')
      .mockImplementation(() => undefined)
    const gpu = native(info).renderer
    expect((await buildSdfAtlas(gpu, raster)).mode).toBe('cpu')
    expect(atlasMocks.cpu).toHaveBeenCalledWith(raster, {}, undefined, true)
    // It does not start the GPU encoder either, whose compile would hold up the text's own shader.
    expect(prepare).not.toHaveBeenCalled()
    expect((await buildSdfAtlas(gpu, raster, { mode: 'gpu' })).mode).toBe('gpu')
  })
  it('stays on the GPU when large, wide, mipmapped, or with shapes or colour', async () => {
    vi.stubGlobal('WebAssembly', undefined)
    const gpu = native().renderer
    const withShape = { ...raster, shapeTop: 0 }
    const withColor = { ...raster, colorBand: { top: 0, height: 4, data: new Uint8Array(64) } }
    const colorRenderer = Object.assign(gpu, { getMaxAnisotropy: () => 1 })
    expect((await buildSdfAtlas(gpu, { ...raster, width: 1024, height: 1024 })).mode).toBe('cpu')
    for (const mask of [
      { ...raster, width: TILED_MAX_TEXELS + 1, height: 1 },
      { ...raster, pxRange: 13 },
      withShape,
      withColor,
    ]) {
      expect((await buildSdfAtlas(colorRenderer, mask)).mode).toBe('gpu')
    }
    expect((await buildSdfAtlas(gpu, raster, { mipmaps: true })).mode).toBe('gpu')
  })
  it('comes from the GPU once other text has needed its encoder, or where the page prepared one', async () => {
    const { device, renderer: gpu } = native()
    gpuAtlasDevices.add(device)
    expect((await buildSdfAtlas(gpu, raster)).mode).toBe('gpu')
    const early = native()
    Object.assign(early.device, { [Symbol.for('ultraTextPrewarmedAtlas')]: {} })
    expect((await buildSdfAtlas(early.renderer, raster)).mode).toBe('gpu')
  })
  it('follows the encoder that the controller drew the raster for', async () => {
    vi.stubGlobal('WebAssembly', undefined)
    const prepare = vi
      .spyOn(gpuAtlasModule, 'prepareAtlasPasses')
      .mockImplementation(() => undefined)
    const { device, renderer: gpu } = native()
    const drawnFor = (gpuUpload: boolean) => ({ ...raster, gpuUpload }) as RasterAtlas
    expect((await buildSdfAtlas(gpu, drawnFor(true))).mode).toBe('gpu')
    // The encoder compiled after the glyphs were drawn on a canvas for the CPU.
    gpuAtlasDevices.add(device)
    expect((await buildSdfAtlas(gpu, drawnFor(false))).mode).toBe('cpu')
    expect(prepare).not.toHaveBeenCalled()
  })
  it('comes from the GPU when a sign drawn for the CPU turns out to have colours of its own', async () => {
    const gpu = Object.assign(native().renderer, { getMaxAnisotropy: () => 1 })
    const colorBand = { top: 0, height: 4, data: new Uint8Array(64) }
    const drawn = { ...raster, colorBand, gpuUpload: false } as RasterAtlas
    expect((await buildSdfAtlas(gpu, drawn)).mode).toBe('gpu')
    expect(atlasMocks.gpu.mock.calls[0]![1]).toBe(drawn)
    expect(atlasMocks.cpu).not.toHaveBeenCalled()
  })
  it('recovers from a CPU encoding failure on GPU, and propagates aborts before a retry', async () => {
    vi.stubGlobal('WebAssembly', undefined)
    const gpu = native().renderer
    atlasMocks.cpu.mockRejectedValueOnce(new Error('CPU unavailable'))
    expect((await buildSdfAtlas(gpu, raster)).mode).toBe('gpu')
    // A raster that a controller drew for the CPU gets one attempt there too.
    atlasMocks.cpu.mockRejectedValueOnce(new Error('CPU unavailable'))
    const drawnForCpu = { ...raster, gpuUpload: false } as RasterAtlas
    expect((await buildSdfAtlas(gpu, drawnForCpu)).mode).toBe('gpu')
    expect(atlasMocks.cpu).toHaveBeenCalledTimes(2)
    const controller = new AbortController()
    atlasMocks.cpu.mockImplementationOnce(() => {
      controller.abort(new Error('Cancelled'))
      throw controller.signal.reason
    })
    await expect(buildSdfAtlas(gpu, raster, { signal: controller.signal })).rejects.toThrow(
      'Cancelled',
    )
    expect(atlasMocks.gpu).toHaveBeenCalledTimes(2)
  })
  it.each([
    [{ vendor: 'nvidia', architecture: 'blackwell' }, true],
    [{ vendor: 'nvidia', architecture: 'blackwell', device: '0x2d59' }, true],
    [{ vendor: 'amd', architecture: 'rdna-3' }, true],
    [{ vendor: 'amd', description: 'AMD Radeon(TM) 780M Graphics' }, true],
    [{ vendor: 'nvidia', architecture: 'blackwell', device: '0x2b85' }, false],
    [{ vendor: 'amd', architecture: 'rdna-3', description: 'Radeon RX 7700 XT' }, false],
    [{ vendor: 'intel', architecture: 'xe-2lpg' }, false],
  ])(
    'keeps the original Windows CPU distance transform for %o where previously used',
    async (info, original) => {
      vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
      const { device, renderer: gpu } = native(info)
      const mask = {
        ...raster,
        pxRange: 12,
        canvas: document.createElement('canvas'),
        gpuUpload: false,
      }
      rasterRgbaCache.set(mask.canvas, new Uint8ClampedArray(64))
      // Starting another build after drawing for the CPU must not change the choice of CPU kernel.
      gpuAtlasDevices.add(device)
      const result = await buildSdfAtlas(gpu, mask)
      expect(atlasMocks.cpu).toHaveBeenCalledTimes(original ? 1 : 0)
      expect('encodeSmall' in result.texture).toBe(!original)
      result.dispose()
    },
  )

  it.each([{ isWebGLBackend: true }, { isWebGPUBackend: true, device: undefined }])(
    'keeps the original CPU distance transform without a WebGPU device on %o',
    async (backend) => {
      const renderer = { initialized: true, backend } as unknown as Parameters<
        typeof buildSdfAtlas
      >[0]
      const mask = {
        ...raster,
        pxRange: 12,
        canvas: document.createElement('canvas'),
        gpuUpload: false,
      }
      const pixels = new Uint8ClampedArray(64)
      rasterRgbaCache.set(mask.canvas, pixels)
      const built = await buildSdfAtlas(renderer, mask)
      expect(atlasMocks.cpu).toHaveBeenCalledOnce()
      if ('isWebGLBackend' in backend) expect(atlasMocks.cpu).toHaveBeenCalledWith(mask, {})
      expect('encodeSmall' in built.texture).toBe(false)
      expect(rasterRgbaCache.get(mask.canvas)).toBe(pixels)
      expect(atlasMocks.gpu).not.toHaveBeenCalled()
      built.dispose()
    },
  )

  it('keeps explicit CPU and worker requests on their original encoders', async () => {
    const gpu = native().renderer
    const mask = { ...raster, pxRange: 12, canvas: document.createElement('canvas') }
    const pixels = new Uint8ClampedArray(mask.width * mask.height * 4)
    rasterRgbaCache.set(mask.canvas, pixels)
    await buildSdfAtlas(gpu, mask, { mode: 'cpu', cpuWorker: false }, undefined, null, true)
    expect(atlasMocks.cpu).toHaveBeenCalledWith(
      mask,
      { mode: 'cpu', cpuWorker: false },
      undefined,
      true,
    )
    vi.stubGlobal('Worker', vi.fn())
    await buildSdfAtlas(gpu, mask, { cpuWorker: true })
    expect(atlasMocks.cpu).toHaveBeenLastCalledWith(mask, { cpuWorker: true }, undefined, true)
    expect(rasterRgbaCache.get(mask.canvas)).toBe(pixels)
    expect(atlasMocks.gpu).not.toHaveBeenCalled()
  })

  it('disposes the small atlas when aborted before the caller receives it', async () => {
    const mask = { ...raster, pxRange: 12, canvas: document.createElement('canvas') }
    rasterRgbaCache.set(mask.canvas, new Uint8ClampedArray(mask.width * mask.height * 4))
    const dispose = vi.spyOn(DataTexture.prototype, 'dispose')
    const controller = new AbortController()
    const pending = buildSdfAtlas(native().renderer, mask, { signal: controller.signal })
    controller.abort(new Error('cancel small atlas'))
    await expect(pending).rejects.toThrow('cancel small atlas')
    expect(dispose).toHaveBeenCalledOnce()
    expect(atlasMocks.cpu).not.toHaveBeenCalled()
    expect(atlasMocks.gpu).not.toHaveBeenCalled()
  })
  it('encodes a small raster on this thread, without the optional CPU module', async () => {
    const width = 32
    const height = 32
    const rgba = new Uint8ClampedArray(width * height * 4)
    for (let y = 8; y < 24; y++) rgba.fill(255, (y * width + 8) * 4, (y * width + 24) * 4)
    const canvas = document.createElement('canvas')
    rasterRgbaCache.set(canvas, rgba)
    const mask = { ...raster, width, height, pxRange: 12, canvas }
    const built = await buildSdfAtlas(native().renderer, mask)
    expect(atlasMocks.cpu).not.toHaveBeenCalled()
    expect(built).toMatchObject({ mode: 'cpu', width, height, pxRange: 12 })
    expect(built.texture.image).toMatchObject({ width, height })
    expect((built.texture.image as { data: Uint8Array }).data).toEqual(
      encodeGustavsonSdfPatch(rgba, width, height, 12),
    )
    const disposed = vi.fn()
    built.texture.addEventListener('dispose', disposed)
    built.dispose()
    built.dispose()
    expect(disposed).toHaveBeenCalledOnce()
  })
})

describe('colour atlas ownership', () => {
  const colorRaster = { ...raster, colorBand: { top: 0, height: 4, data: new Uint8Array(64) } }
  const colorRenderer = { getMaxAnisotropy: () => 2 } as Parameters<typeof buildSdfAtlas>[0]
  it.each(['gpu', 'cpu', 'auto'] as const)(
    'attaches and disposes both textures in %s mode',
    async (mode) => {
      const base = {
        ...atlas(mode === 'gpu' ? 'gpu' : 'cpu'),
        shapeTop: 8,
        texture: { userData: {} } as SdfAtlas['texture'],
      }
      atlasMocks.cpu.mockResolvedValue(base)
      atlasMocks.gpu.mockImplementation(() =>
        mode === 'auto' ? Promise.reject(new Error('CPU fallback')) : Promise.resolve(base),
      )
      const result = await buildSdfAtlas(colorRenderer, colorRaster, {
        mode,
        mipmaps: true,
        anisotropy: 4,
      })
      expect(result.colorLayer!.texture.anisotropy).toBe(2)
      expect(result.colorLayer!.texture.generateMipmaps).toBe(true)
      // The copy that carries the colour layer keeps every other field of the atlas.
      expect(result.shapeTop).toBe(8)
      const dispose = vi.spyOn(result.colorLayer!.texture, 'dispose')
      result.dispose()
      result.dispose()
      expect(base.dispose).toHaveBeenCalledOnce()
      expect(dispose).toHaveBeenCalledOnce()
    },
  )
  it('disposes the finished SDF when attaching the colour texture fails', async () => {
    const base = atlas('gpu')
    atlasMocks.gpu.mockResolvedValue(base)
    const renderer = {
      getMaxAnisotropy() {
        throw new Error('device lost')
      },
    } as unknown as Parameters<typeof buildSdfAtlas>[0]
    await expect(buildSdfAtlas(renderer, colorRaster, { mode: 'gpu' })).rejects.toThrow(
      'device lost',
    )
    expect(base.dispose).toHaveBeenCalledOnce()
  })

  it('stages provisional atlas with mipmaps and synchronous colorBand, reusing colorLayer on return', async () => {
    const base = {
      ...atlas('gpu'),
      shapeTop: 6,
      texture: { userData: {} } as SdfAtlas['texture'],
    }
    let staged: SdfAtlas | undefined
    const stage = vi.fn((candidate: SdfAtlas) => {
      staged = candidate
    })
    const rollback = vi.fn()
    atlasMocks.gpu.mockImplementationOnce(
      (_r, _ras, _opts, onProvisional?: (atlas: SdfAtlas) => void) => {
        onProvisional?.(base as unknown as SdfAtlas)
        return Promise.resolve(base)
      },
    )

    const result = await buildSdfAtlas(
      colorRenderer,
      colorRaster,
      { mode: 'gpu', mipmaps: true, anisotropy: 4 },
      { stage, rollback },
    )
    expect(stage).toHaveBeenCalledOnce()
    expect(rollback).not.toHaveBeenCalled()
    expect(staged).toBeDefined()
    expect(staged!.colorLayer).toBeDefined()
    expect(result).toBe(staged)
    expect(result.colorLayer!.texture.anisotropy).toBe(2)
    expect(result.shapeTop).toBe(6)

    const colorDispose = vi.spyOn(result.colorLayer!.texture, 'dispose')
    result.dispose()
    result.dispose()
    expect(base.dispose).toHaveBeenCalledOnce()
    expect(colorDispose).toHaveBeenCalledOnce()
  })

  it('skips provisional staging when deferred GPU color bleed is pending', async () => {
    const deferredData = new Uint8Array(64)
    registerDeferredColorBleed(deferredData, {
      white: new Uint8ClampedArray(64),
      black: new Uint8ClampedArray(64),
      width: 4,
      height: 4,
      pxRange: 2,
      applyCpu: vi.fn(),
    })
    const deferredRaster = {
      ...raster,
      colorBand: { top: 0, height: 4, data: deferredData },
    }
    const base = atlas('gpu')
    atlasMocks.gpu.mockResolvedValueOnce(base)
    const stage = vi.fn()
    const rollback = vi.fn()

    try {
      const result = await buildSdfAtlas(
        colorRenderer,
        deferredRaster,
        { mode: 'gpu', mipmaps: true },
        { stage, rollback },
      )
      expect(atlasMocks.gpu).toHaveBeenCalledWith(colorRenderer, deferredRaster, {
        mode: 'gpu',
        mipmaps: true,
      })
      expect(stage).not.toHaveBeenCalled()
      expect(rollback).not.toHaveBeenCalled()
      result.dispose()
    } finally {
      takeDeferredColorBleed(deferredData)
    }
  })

  it('rolls back and disposes staged colorLayer on GPU rejection or late abort', async () => {
    const base = atlas('gpu')
    let staged: SdfAtlas | undefined
    const stage = vi.fn((candidate: SdfAtlas) => {
      staged = candidate
    })
    const rollback = vi.fn()

    atlasMocks.gpu.mockImplementationOnce(
      (_r, _ras, _opts, onProvisional?: (atlas: SdfAtlas) => void) => {
        onProvisional?.(base as unknown as SdfAtlas)
        return Promise.reject(new Error('GPU rejected'))
      },
    )
    await expect(
      buildSdfAtlas(
        colorRenderer,
        colorRaster,
        { mode: 'gpu', mipmaps: true },
        { stage, rollback },
      ),
    ).rejects.toThrow('GPU rejected')
    expect(rollback).toHaveBeenCalledOnce()
    expect(staged?.colorLayer).toBeDefined()
    expect(base.dispose).toHaveBeenCalledOnce()

    // Late abort after GPU resolves also rolls back and disposes both base + colorLayer.
    const late = new AbortController()
    const lateBase = atlas('gpu')
    let lateStaged: SdfAtlas | undefined
    const lateStage = vi.fn((candidate: SdfAtlas) => {
      lateStaged = candidate
    })
    const lateRollback = vi.fn()
    atlasMocks.gpu.mockImplementationOnce(
      (_r, _ras, _opts, onProvisional?: (atlas: SdfAtlas) => void) => {
        onProvisional?.(lateBase as unknown as SdfAtlas)
        late.abort(new DOMException('aborted late', 'AbortError'))
        return Promise.resolve(lateBase)
      },
    )
    await expect(
      buildSdfAtlas(
        colorRenderer,
        colorRaster,
        { mode: 'gpu', mipmaps: true, signal: late.signal },
        { stage: lateStage, rollback: lateRollback },
      ),
    ).rejects.toThrow('aborted late')
    expect(lateRollback).toHaveBeenCalledOnce()
    expect(lateBase.dispose).toHaveBeenCalledOnce()
    expect(lateStaged?.colorLayer).toBeDefined()
  })

  it('disposes a prepared CPU worker if the signal aborts while awaiting preparation', async () => {
    const controller = new AbortController()
    const dispose = vi.fn()
    const workerPromise = Promise.resolve().then(() => {
      controller.abort(new DOMException('aborted while preparing', 'AbortError'))
      return { error: undefined, take: vi.fn(), dispose }
    })

    await expect(
      buildSdfAtlas(
        renderer,
        raster,
        { mode: 'cpu', signal: controller.signal },
        undefined,
        workerPromise as never,
      ),
    ).rejects.toThrow('aborted while preparing')
    expect(dispose).toHaveBeenCalledOnce()
    expect(atlasMocks.cpu).not.toHaveBeenCalled()
  })
})
