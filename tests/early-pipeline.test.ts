import {
  Mesh,
  MeshBasicMaterial,
  RenderTarget,
  type Object3D,
  type WebGPURenderer,
} from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { startBatchPipeline, startTextPipeline } from '../src/dom/earlyPipeline.js'
import { needsGpuEncoder } from '../src/dom/fontCanvas.js'
import type { DomLayoutSnapshot, GlyphRequest, SdfAtlas } from '../src/types.js'

function setup() {
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
  const original = new RenderTarget(400, 200)
  const temporary = new RenderTarget(400, 200)
  const dispose = vi.spyOn(temporary, 'dispose')
  vi.spyOn(original, 'clone').mockReturnValue(temporary)
  const draw = vi.fn()
  const target = vi.fn()
  const limits = { maxStorageBuffersInVertexStage: 4 }
  const renderer = {
    initialized: true,
    backend: { isWebGPUBackend: true, device: { limits } },
    getMRT: () => null,
    xr: { isPresenting: false },
    getRenderTarget: () => original,
    getActiveCubeFace: () => 2,
    getActiveMipmapLevel: () => 3,
    setRenderTarget: target,
    _getFrameBufferTarget: () => null,
    _renderScene: draw,
  } as unknown as WebGPURenderer
  const cache = new WeakMap<WebGPURenderer, Object3D>()
  const release = vi.fn()
  const create = vi.fn((_layout: DomLayoutSnapshot, atlas: SdfAtlas) => {
    const mesh = new Mesh(undefined, new MeshBasicMaterial())
    mesh.geometry.addEventListener('dispose', release)
    mesh.material.addEventListener('dispose', release)
    atlas.texture.addEventListener('dispose', release)
    return mesh
  })
  return { renderer, original, temporary, dispose, target, draw, cache, release, create, limits }
}

afterEach(() => vi.restoreAllMocks())

describe('first text pipeline', () => {
  it('draws once on a private one-pixel target and restores the face and mip level', () => {
    const { renderer, original, temporary, dispose, target, draw, cache, release, create } = setup()
    startTextPipeline(renderer, cache, {}, create)
    startTextPipeline(renderer, cache, {}, create)
    expect(create).toHaveBeenCalledOnce()
    const [layout, atlas] = create.mock.calls[0]!
    expect(layout.glyphs).toHaveLength(0)
    expect(atlas.glyphs.size).toBe(0)
    expect(atlas.texture.image).toMatchObject({ width: 1, height: 1 })
    expect(draw).toHaveBeenCalledOnce()
    expect(draw.mock.calls[0]![0]).toBe(cache.get(renderer))
    expect(target.mock.calls).toEqual([[temporary], [original, 2, 3]])
    expect(temporary.width).toBe(1)
    expect(original.width).toBe(400)
    expect(dispose).toHaveBeenCalled()
    expect(release).not.toHaveBeenCalled()
  })

  it('disposes failed speculative work, restores the renderer and allows a retry', () => {
    const { renderer, original, target, draw, cache, release, create } = setup()
    draw.mockImplementationOnce(() => {
      throw new Error('unsupported')
    })
    startTextPipeline(renderer, cache, {}, create)
    expect(cache.has(renderer)).toBe(false)
    expect(release).toHaveBeenCalledTimes(3)
    expect(target).toHaveBeenLastCalledWith(original, 2, 3)
    startTextPipeline(renderer, cache, {}, create)
    expect(draw).toHaveBeenCalledTimes(2)
  })

  it('avoids custom effects, Metal, incompatible renderers and callbacks on an aborted batch', () => {
    const { renderer, cache, create, limits } = setup()
    for (const key of ['vertex', 'fill', 'outline', 'dropShadow'])
      startTextPipeline(renderer, cache, { [key]: true }, create)
    const material = vi.fn()
    const pack = vi.fn()
    startBatchPipeline(renderer, {}, AbortSignal.abort(), pack, material)
    limits.maxStorageBuffersInVertexStage = 0
    startBatchPipeline(renderer, {}, new AbortController().signal, pack, material)
    expect(pack).not.toHaveBeenCalled()
    startTextPipeline({ initialized: false } as WebGPURenderer, cache, {}, create)
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel')
    startTextPipeline(renderer, cache, {}, create)
    expect(create).not.toHaveBeenCalled()
  })
})

it('predicts real emoji and explicit color without forcing ordinary symbols off the CPU path', () => {
  const request = (character: string) => [{ character } as GlyphRequest]
  expect(needsGpuEncoder(request('©'))).toBe(false)
  expect(needsGpuEncoder(request('©️'))).toBe(true)
  expect(needsGpuEncoder(request('😀'))).toBe(true)
  expect(needsGpuEncoder(request('😀'), 'none')).toBe(false)
  expect(needsGpuEncoder(request('A'), 'all')).toBe(true)
  expect(needsGpuEncoder([{ shape: {} } as GlyphRequest], 'none')).toBe(true)
})
