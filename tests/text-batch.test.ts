import { vec4 } from 'three/tsl'
import {
  BundleGroup,
  Group,
  InstancedBufferGeometry,
  Mesh,
  MeshBasicNodeMaterial,
  OrthographicCamera,
  PerspectiveCamera,
  Scene,
  Texture,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
  type StorageBufferAttribute,
} from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as AppendAtlasModule from '../src/atlas/appendAtlas.js'
import type * as BuildAtlasModule from '../src/atlas/buildAtlas.js'
import * as gpuAtlas from '../src/atlas/gpuAtlas.js'
import type * as RasterModule from '../src/atlas/rasterize.js'
import type { RasterizeOptions } from '../src/atlas/rasterize.js'
import * as glyphGeometry from '../src/text/glyphGeometry.js'
import type {
  BuildSdfAtlasOptions,
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphLayout,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
  SdfAtlas,
} from '../src/types.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

const mocks = vi.hoisted(() => ({
  snapshot:
    vi.fn<
      (root: HTMLElement, options?: DomSdfOptions) => DomLayoutSnapshot | Promise<DomLayoutSnapshot>
    >(),
  rasterize:
    vi.fn<
      (
        document: Document,
        requests: readonly GlyphRequest[],
        options?: RasterizeOptions,
      ) => Promise<RasterAtlas>
    >(),
  buildAtlas:
    vi.fn<
      (
        renderer: WebGPURenderer,
        raster: RasterAtlas,
        options?: BuildSdfAtlasOptions,
        hook?: BuildAtlasModule.ProvisionalAtlasHook,
      ) => Promise<SdfAtlas>
    >(),
  appendGlyphs: vi.fn<typeof AppendAtlasModule.appendGlyphs>(),
}))

vi.mock('../src/dom/snapshot.js', () => ({
  collectDomSnapshot: mocks.snapshot,
}))

vi.mock('../src/atlas/rasterize.js', async (importOriginal) => ({
  ...(await importOriginal<typeof RasterModule>()),
  rasterizeGlyphAtlas: mocks.rasterize,
}))

vi.mock('../src/atlas/buildAtlas.js', async (importOriginal) => ({
  ...(await importOriginal<typeof BuildAtlasModule>()),
  buildSdfAtlas: mocks.buildAtlas,
}))

vi.mock('../src/atlas/appendAtlas.js', () => ({
  appendGlyphs: mocks.appendGlyphs,
}))

import { SdfTextMaterial, TextBatch } from '../src/index.js'

const font = {
  key: 'face',
  canvasFont: '16px sans-serif',
  family: 'sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 16,
}

function makeSlot(character: string): GlyphSlot {
  return {
    key: `face\u0000${character}`,
    character,
    fontKey: 'face',
    u0: 0,
    v0: 0,
    u1: 1,
    v1: 1,
    planeX0: 0,
    planeY0: 0,
    planeX1: 10,
    planeY1: 16,
    descent: 0,
    advance: 10,
  }
}

function makeSnapshot(text: string, width = text.length * 10, height = 20): DomLayoutSnapshot {
  const uniqueChars = [...new Set(Array.from(text).filter((ch) => !/^\s$/u.test(ch)))].sort()
  const requests: GlyphRequest[] = uniqueChars.map((character) => ({
    key: `face\u0000${character}`,
    character,
    font,
  }))
  const glyphs: GlyphLayout[] = Array.from(text).map((character, index) => ({
    glyphKey: `face\u0000${character}`,
    fontSize: 16,
    originX: index * 10,
    lineBottom: 2,
    advance: 10,
    block: 0,
    breakBefore: 'none',
    clip: [0, 0, width, height],
    color: [1, 1, 1, 1],
    sequence: index,
    z: 1,
  }))
  return {
    width,
    height,
    glyphs,
    rects: [],
    blocks: [{ left: 0, firstBaseline: 2, linePitch: 20, width, clip: [0, 0, width, height] }],
    requests,
    atlasSignature: requests.map((r) => r.key).join('\u0001'),
    lineCount: text.length > 0 ? 1 : 0,
  }
}

function makeAtlas(chars: string[] = ['A', 'B', 'C', 'D']): SdfAtlas & {
  glyphs: Map<string, GlyphSlot>
  dispose: ReturnType<typeof vi.fn<() => void>>
} {
  const glyphs = new Map<string, GlyphSlot>()
  for (const ch of chars) glyphs.set(`face\u0000${ch}`, makeSlot(ch))
  return {
    texture: new Texture(),
    width: 64,
    height: 64,
    pxRange: 8,
    bakeSize: 32,
    glyphs,
    mode: 'cpu',
    dispose: vi.fn<() => void>(),
  }
}

function makeRaster(requests: readonly GlyphRequest[] = []): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = 4
  canvas.height = 4
  const glyphs = new Map<string, GlyphSlot>()
  for (const r of requests) glyphs.set(r.key, makeSlot(r.character))
  return {
    canvas,
    width: 64,
    height: 64,
    bakeSize: 32,
    pxRange: 8,
    glyphs,
  }
}

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

function makeRenderer(): WebGPURenderer {
  return {
    initialized: true,
    backend: { isWebGPUBackend: true },
    getMaxAnisotropy: () => 1,
  } as unknown as WebGPURenderer
}

function transformAt(batch: TextBatch, index: number): number[] {
  const attr = batch.mesh.geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
  const arr = attr.array as Float32Array
  const at = index * 8
  return Array.from(arr.subarray(at, at + 8))
}

function redeclared(shader: string): string[] {
  const scopes = [new Set<string>()]
  const duplicates: string[] = []
  for (const token of shader.matchAll(/[{}]|\blet\s+([A-Za-z_]\w*)/g)) {
    if (token[0] === '{') scopes.push(new Set())
    else if (token[0] === '}') scopes.pop()
    else {
      const scope = scopes.at(-1)!
      if (scope.has(token[1]!)) duplicates.push(token[1]!)
      scope.add(token[1]!)
    }
  }
  return duplicates
}

beforeEach(() => {
  Object.defineProperty(document, 'fonts', { configurable: true, value: undefined })
  mocks.snapshot.mockReset().mockImplementation((el) => {
    const text = el.textContent
    return makeSnapshot(text, Math.max(text.length * 10, 10), 20)
  })
  mocks.rasterize
    .mockReset()
    .mockImplementation((_doc, requests) => Promise.resolve(makeRaster(requests)))
  mocks.buildAtlas.mockReset().mockImplementation((_renderer, raster) => {
    const atlas = makeAtlas([])
    for (const [k, v] of raster.glyphs) atlas.glyphs.set(k, v)
    return Promise.resolve(atlas)
  })
  mocks.appendGlyphs.mockReset().mockResolvedValue(null)
})

afterEach(() => {
  document.body.replaceChildren()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('TextBatch', () => {
  it('starts GPU preparation before capture, respecting CPU and cold Windows auto choices', async () => {
    const prepare = vi.spyOn(gpuAtlas, 'prepareAtlasPasses').mockImplementation(() => undefined)
    const renderer = makeRenderer()
    const entries = [{ text: 'A' }]
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    Object.assign(renderer.backend, {
      device: { adapterInfo: { vendor: 'nvidia', architecture: 'blackwell' } },
    })
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'auto' })).dispose()
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'cpu', quality: 'high' })).dispose()
    expect(prepare).not.toHaveBeenCalled()

    mocks.snapshot.mockClear()
    const pending = TextBatch.create(renderer, entries, { quality: 'high', padding: 10 })
    expect(prepare).toHaveBeenCalledOnce()
    expect(prepare).toHaveBeenCalledWith(
      renderer,
      10,
      true,
      expect.any(AbortSignal),
      expect.any(Number),
    )
    expect(mocks.snapshot).not.toHaveBeenCalled()
    ;(await pending).dispose()
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'gpu' })).dispose()
    expect(prepare).toHaveBeenCalledTimes(2)
    Object.assign(renderer, { initialized: false })
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'gpu' })).dispose()
    expect(prepare).toHaveBeenCalledTimes(2)
  })

  it('adopts staged geometry only after its GPU atlas validates', async () => {
    const pack = vi.spyOn(glyphGeometry, 'createBatchedGlyphGeometry')
    const candidate = { ...makeAtlas(), mode: 'gpu' as const }
    const onChange = vi.fn()
    mocks.buildAtlas.mockImplementationOnce((_renderer, _raster, _options, hook) => {
      hook?.stage(candidate)
      expect(pack).toHaveBeenCalledOnce()
      expect(onChange).not.toHaveBeenCalled()
      return Promise.resolve(candidate)
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }], { onChange })
    expect(pack).toHaveBeenCalledOnce()
    expect(pack).toHaveReturnedWith(expect.objectContaining({ geometry: batch.mesh.geometry }))
    expect(onChange).toHaveBeenCalledOnce()
    batch.dispose()
  })

  it('releases staged geometry on rollback and repacks against the fallback atlas', async () => {
    const pack = vi.spyOn(glyphGeometry, 'createBatchedGlyphGeometry')
    const dispose = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
    const fallback = makeAtlas(['A'])
    mocks.buildAtlas.mockImplementationOnce((_renderer, _raster, _options, hook) => {
      hook?.stage({ ...makeAtlas(), mode: 'gpu' })
      hook?.rollback()
      expect(dispose).toHaveBeenCalledOnce()
      return Promise.resolve(fallback)
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }])
    expect(pack).toHaveBeenCalledTimes(2)
    expect(batch.mesh.geometry.instanceCount).toBe(1)
    expect(batch.atlasTexture).toBe(fallback.texture)
    batch.dispose()
  })

  it('cleans up both staged geometry and the returned atlas when creation aborts', async () => {
    const controller = new AbortController()
    const dispose = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
    const candidate = { ...makeAtlas(), mode: 'gpu' as const }
    mocks.buildAtlas.mockImplementationOnce((_renderer, _raster, _options, hook) => {
      hook?.stage(candidate)
      controller.abort(new Error('cancel validation'))
      return Promise.resolve(candidate)
    })
    await expect(
      TextBatch.create(makeRenderer(), [{ text: 'A' }], { signal: controller.signal }),
    ).rejects.toThrow('cancel validation')
    expect(candidate.dispose).toHaveBeenCalledOnce()
    expect(dispose).toHaveBeenCalledOnce()
    expect(document.querySelector('[data-ultra-text-host]')).toBeNull()
  })

  it('builds a single-draw-call Group with clipped DOM host, literal text, and static motion defaults', async () => {
    const renderer = makeRenderer()
    const onChange = vi.fn()
    const batch = await TextBatch.create(
      renderer,
      [
        { text: '<b>AB</b>', position: [10, 20, 30] },
        { text: 'CD', position: [-5, 5, 0], css: { color: '#ff0000' }, cssClass: 'accent' },
      ],
      {
        css: { fontSize: 14, color: '#222222' },
        cssClass: 'label',
        onChange,
      },
    )
    expect(batch).toBeInstanceOf(Group)
    expect(batch.count).toBe(2)
    expect(batch.stats.items).toBe(2)
    expect(batch.stats.visibleItems).toBe(2)
    expect(batch.stats.draws).toBe(1)
    expect(batch.stats.glyphs).toBe(11)
    expect(batch.mesh).toBeInstanceOf(Mesh)
    expect(batch.mesh.castShadow).toBe(false)
    expect(batch.mesh.frustumCulled).toBe(false)
    expect(batch.mesh.material.animated).toBe(false)
    expect(onChange).toHaveBeenCalledWith(batch, 'init')

    const host = document.body.querySelector<HTMLElement>('[data-ultra-text-host]')!
    expect(host).not.toBeNull()
    expect(host.style.clipPath).toBe('inset(100%)')
    const blocks = host.querySelectorAll('[data-text-block]')
    expect(blocks).toHaveLength(2)
    expect(blocks[0]!.textContent).toBe('<b>AB</b>')
    expect(blocks[0]!.children).toHaveLength(0)
    expect(blocks[0]!.classList.contains('label')).toBe(true)
    expect(blocks[1]!.classList.contains('label')).toBe(true)
    expect(blocks[1]!.classList.contains('accent')).toBe(true)
    expect((blocks[1] as HTMLElement).style.color).toBe('rgb(255, 0, 0)')

    expect(transformAt(batch, 0)).toEqual([10, 20, 30, 1, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([-5, 5, 0, 1, 0, 0, 0, 1])

    batch.dispose()
    batch.dispose()
    expect(host.isConnected).toBe(false)
    expect(batch.atlasTexture).toBeNull()
    expect(batch.stats.items).toBe(0)
  })

  it('applies per-item and default anchor offsets around (0, 0)', async () => {
    const renderer = makeRenderer()
    const batch = await TextBatch.create(
      renderer,
      [
        { text: 'A', position: [0, 0, 0] }, // default 'center' on 10x20 -> dx=-5, dy=-10
        { text: 'B', position: [0, 0, 0], anchor: 'bottom-left' }, // dx=0, dy=0
        { text: 'C', position: [0, 0, 0], anchor: 'top-right' }, // dx=-10, dy=-20
        { text: 'D', position: [0, 0, 0], anchor: [0.25, 0.5] }, // dx=-2.5, dy=-10
      ],
      { anchor: 'center' },
    )
    const rects = batch.mesh.geometry.getAttribute('sdfRect').array as Float32Array
    // Glyph slot is plane [0, 0, 10, 16] at scale 16/32 = 0.5 -> glyph box [0..5, 0..8],
    // snapshot originX=0, lineBottom=2 -> unanchored rect [0, 2, 5, 10].
    expect(Array.from(rects.subarray(0, 4))).toEqual([-5, -8, 0, 0])
    expect(Array.from(rects.subarray(4, 8))).toEqual([0, 2, 5, 10])
    expect(Array.from(rects.subarray(8, 12))).toEqual([-10, -18, -5, -10])
    expect(Array.from(rects.subarray(12, 16))).toEqual([-2.5, -8, 2.5, 0])
    batch.dispose()
  })

  it('performs zero DOM reads on setPosition, setPlacement, setPositions, setVisible, and refitBounds', async () => {
    const renderer = makeRenderer()
    const batch = await TextBatch.create(renderer, [
      { text: 'AA', position: [0, 0, 0] },
      { text: 'BB', position: [10, 0, 0], scale: 2 },
      { text: 'CC', position: [20, 0, 0], visible: false, scale: 3 },
    ])

    expect(batch.stats.visibleItems).toBe(2)
    expect(transformAt(batch, 2)).toEqual([20, 0, 0, 0, 0, 0, 0, 1])

    mocks.snapshot.mockClear()
    const rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect')

    batch.setPosition(0, 100, 200, 300)
    expect(transformAt(batch, 0)).toEqual([100, 200, 300, 1, 0, 0, 0, 1])

    // Moving a hidden item updates its position while keeping GPU scale 0.
    batch.setPosition(2, 50, 60, 70)
    expect(transformAt(batch, 2)).toEqual([50, 60, 70, 0, 0, 0, 0, 1])

    // Showing restores stored scale (3).
    batch.setVisible(2, true)
    expect(transformAt(batch, 2)).toEqual([50, 60, 70, 3, 0, 0, 0, 1])
    expect(batch.stats.visibleItems).toBe(3)

    // Hiding sets GPU scale to 0 without losing stored scale (2).
    batch.setVisible(1, false)
    expect(transformAt(batch, 1)).toEqual([10, 0, 0, 0, 0, 0, 0, 1])
    expect(batch.stats.visibleItems).toBe(2)

    // Bulk positions preserve hidden items at scale 0 and custom scales.
    batch.setPositions(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]))
    expect(transformAt(batch, 0)).toEqual([1, 2, 3, 1, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([4, 5, 6, 0, 0, 0, 0, 1])
    expect(transformAt(batch, 2)).toEqual([7, 8, 9, 3, 0, 0, 0, 1])

    batch.setVisible(1, true)
    expect(transformAt(batch, 1)).toEqual([4, 5, 6, 2, 0, 0, 0, 1])

    batch.setPlacement(0, { position: [9, 8, 7], scale: 1.5, quaternion: [0, 0, 0, 2] })
    expect(transformAt(batch, 0)).toEqual([9, 8, 7, 1.5, 0, 0, 0, 1])
    batch.refitBounds()

    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect(rectSpy).not.toHaveBeenCalled()
    batch.dispose()
  })

  it('updates text via setText using lazy appendGlyphs or full rebuild while preserving transforms', async () => {
    const renderer = makeRenderer()
    const onChange = vi.fn()
    const batch = await TextBatch.create(
      renderer,
      [
        { text: 'AB', position: [10, 20, 30], scale: 2 },
        { text: 'CD', position: [40, 50, 60], visible: false },
      ],
      { onChange },
    )
    const initialAtlas = batch.atlasTexture
    const initialMaterial = batch.mesh.material

    // 1. Seen glyphs: zero atlas build or append calls, only 1 snapshot call.
    mocks.snapshot.mockClear()
    await batch.setText(0, 'BA')
    expect(mocks.snapshot).toHaveBeenCalledTimes(1)
    expect(mocks.appendGlyphs).not.toHaveBeenCalled()
    expect(mocks.buildAtlas).toHaveBeenCalledTimes(1)
    expect(batch.atlasTexture).toBe(initialAtlas)
    expect(batch.mesh.material).toBe(initialMaterial)
    expect(transformAt(batch, 0)).toEqual([10, 20, 30, 2, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([40, 50, 60, 0, 0, 0, 0, 1])
    expect(onChange).toHaveBeenLastCalledWith(batch, 'setText')

    // 2. Unseen glyph patched via lazy appendGlyphs keeps the same texture and material.
    mocks.appendGlyphs.mockImplementationOnce((_r, _d, atlas, reqs) => {
      const nextGlyphs = new Map(atlas.glyphs)
      for (const req of reqs) nextGlyphs.set(req.key, makeSlot(req.character))
      return Promise.resolve({ ...atlas, glyphs: nextGlyphs })
    })
    await batch.setText(0, 'AΩ')
    expect(mocks.appendGlyphs).toHaveBeenCalledTimes(1)
    expect(mocks.buildAtlas).toHaveBeenCalledTimes(1)
    expect(batch.atlasTexture).toBe(initialAtlas)
    expect(batch.mesh.material).toBe(initialMaterial)

    // 3. Overflow / null from appendGlyphs triggers full atlas rebuild + old disposal.
    const oldDispose = vi.spyOn(initialMaterial, 'dispose')
    mocks.appendGlyphs.mockResolvedValueOnce(null)
    await batch.setText(0, 'AΨ')
    expect(mocks.buildAtlas).toHaveBeenCalledTimes(2)
    expect(batch.atlasTexture).not.toBe(initialAtlas)
    expect(batch.mesh.material).not.toBe(initialMaterial)
    expect(oldDispose).toHaveBeenCalledOnce()
    expect(transformAt(batch, 0)).toEqual([10, 20, 30, 2, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([40, 50, 60, 0, 0, 0, 0, 1])

    batch.dispose()
  })

  it.each(['setText', 'add'] as const)(
    'retains placements changed by a replacement fill during %s',
    async (method) => {
      const fill = vi.fn(() => vec4(1))
      const batch = await TextBatch.create(
        makeRenderer(),
        [{ text: 'A' }, { text: '', scale: 2 }],
        {
          motion: method === 'add' ? { mode: 'slide-up' } : false,
          fill,
        },
      )
      const original = batch.mesh.material
      fill.mockImplementationOnce(() => {
        batch.setPosition(0, 9, 7, 2)
        batch.setPosition(1, 42, 5, 0)
        return vec4(1)
      })
      if (method === 'add') await batch.add({ text: 'BBB', position: [3, 4, 5] })
      else await batch.setText(1, 'BBB')

      expect(batch.mesh.material).not.toBe(original)
      expect(transformAt(batch, 0)).toEqual([9, 7, 2, 1, 0, 0, 0, 1])
      expect(transformAt(batch, 1)).toEqual([42, 5, 0, 2, 0, 0, 0, 1])
      if (method === 'add') {
        expect(transformAt(batch, 2).slice(0, 3)).toEqual([3, 4, 5])
        expect(batch.mesh.material.maxSequence.value).toBe(2)
      }
      batch.dispose()
    },
  )

  it('batches DOM writes, keeps the last edit per index, and snapshots caller input', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      onChange,
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    const edits: [number, string][] = [
      [1, 'Ω'],
      [0, 'BB'],
      [1, 'AA'],
    ]
    mocks.snapshot.mockClear().mockImplementation((el) => {
      expect(host.textContent).toBe('BBAA')
      return makeSnapshot(el.textContent)
    })
    onChange.mockClear()
    const pending = batch.setTexts(edits)
    edits[1]![1] = 'wrong'
    edits.length = 0
    expect(await pending).toBe(batch)
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    expect(mocks.appendGlyphs).not.toHaveBeenCalled()
    expect(batch.stats.glyphs).toBe(4)
    expect(onChange).toHaveBeenCalledExactlyOnceWith(batch, 'setText')
    await batch.setTexts([])
    expect(onChange).toHaveBeenCalledOnce()
    batch.dispose()
    await expect(batch.setTexts([])).rejects.toThrow('disposed')
  })

  it('validates the queued batch before writing and restores every item on capture failure', async () => {
    const batch = await TextBatch.create(makeRenderer(), [
      { text: 'A' },
      { text: 'B' },
      { text: 'C' },
    ])
    const host = document.querySelector('[data-ultra-text-host]')!
    const removal = batch.remove(2)
    const invalid = batch.setTexts([
      [0, 'wrong'],
      [2, 'removed'],
    ])
    await removal
    await expect(invalid).rejects.toThrow('removed')
    await expect(
      batch.setTexts([
        [1, 'wrong'],
        [1.2, 'bad'],
      ]),
    ).rejects.toThrow(RangeError)
    expect(host.textContent).toBe('AB')
    const original = batch.mesh.geometry
    mocks.snapshot
      .mockImplementationOnce(() => makeSnapshot('B'))
      .mockImplementationOnce(() => {
        throw Error('read failed')
      })
    await expect(
      batch.setTexts([
        [0, 'B'],
        [1, 'A'],
      ]),
    ).rejects.toThrow('read failed')
    expect(host.textContent).toBe('AB')
    expect(batch.mesh.geometry).toBe(original)
    await batch.setTexts([
      [0, ''],
      [1, 'A'],
    ])
    expect(batch.stats.glyphs).toBe(1)
    batch.dispose()
  })

  it('grows the atlas in edit order, publishing only after all replacements are ready', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      onChange,
    })
    const prev = batch.atlasTexture
    const tmp = makeAtlas(['C', 'B'])
    const started = deferred<undefined>()
    const last = deferred<SdfAtlas>()
    mocks.buildAtlas.mockResolvedValueOnce(tmp).mockImplementationOnce(() => {
      started.resolve(undefined)
      return last.promise
    })
    const pending = batch.setTexts([
      [0, 'discarded'],
      [1, 'D'],
      [0, 'CC'],
    ])
    await started.promise
    const keys = mocks.rasterize.mock.calls.map(([, reqs]) => reqs.map((r) => r.character))
    expect(keys).toEqual([
      ['A', 'B'],
      ['C', 'B'],
      ['C', 'D'],
    ])
    expect(batch.atlasTexture).toBe(prev)
    expect(onChange).toHaveBeenCalledOnce()
    batch.setMotion({ mode: 'slide-up' })
    expect(batch.mesh.geometry.instanceCount).toBe(2)
    batch.setPosition(1, 4, 5, 6)
    last.resolve(makeAtlas(['C', 'D']))
    await pending
    expect(tmp.dispose.mock.calls).toHaveLength(1)
    expect(batch.mesh.geometry.instanceCount).toBe(3)
    expect(transformAt(batch, 1).slice(0, 3)).toEqual([4, 5, 6])
    expect(onChange).toHaveBeenCalledTimes(2)
    batch.dispose()
  })

  it('releases provisional atlases and keeps the old batch when the last edit fails', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }])
    const prev = batch.atlasTexture
    const tmp = makeAtlas(['C', 'B'])
    mocks.buildAtlas.mockResolvedValueOnce(tmp).mockRejectedValueOnce(Error('overflow'))
    await expect(
      batch.setTexts([
        [0, 'C'],
        [1, 'D'],
      ]),
    ).rejects.toThrow('overflow')
    expect(tmp.dispose.mock.calls).toHaveLength(1)
    expect(batch.atlasTexture).toBe(prev)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('AB')
    await batch.setText(0, 'B')
    expect(batch.atlasTexture).toBe(prev)
    batch.dispose()
  })

  it.each(['setText', 'setTexts', 'add'] as const)(
    'notifies %s subscribers before disposal queued during capture',
    async (method) => {
      const events: [string, number][] = []
      const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }], {
        onChange: (current, reason) => events.push([reason, current.stats.glyphs]),
      })
      mocks.snapshot.mockImplementationOnce((el) => {
        queueMicrotask(() => batch.dispose())
        return makeSnapshot(el.textContent)
      })
      if (method === 'add') await batch.add({ text: 'A' })
      else if (method === 'setText') await batch.setText(0, 'BA')
      else await batch.setTexts([[0, 'B']])
      expect(events).toEqual([
        ['init', 2],
        method === 'add' ? ['add', 3] : ['setText', method === 'setText' ? 2 : 1],
      ])
      expect(batch.atlasTexture).toBeNull()
    },
  )

  it('leaves the published replacement intact if onChange throws', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }], { onChange })
    const next = makeAtlas(['B'])
    mocks.buildAtlas.mockResolvedValueOnce(next)
    onChange.mockImplementationOnce(() => {
      throw Error('consumer')
    })
    await expect(batch.setTexts([[0, 'BB']])).rejects.toThrow('consumer')
    expect(batch.atlasTexture).toBe(next.texture)
    expect(batch.stats.glyphs).toBe(2)
    expect(next.dispose.mock.calls).toHaveLength(0)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('BB')
    batch.dispose()
    expect(next.dispose.mock.calls).toHaveLength(1)
  })

  it('aborts a group waiting on fonts without swapping live content', async () => {
    const controller = new AbortController()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      signal: controller.signal,
    })
    const previous = batch.mesh.geometry
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: { ready: deferred<undefined>().promise },
    })
    const pending = batch.setTexts([
      [0, 'B'],
      [1, 'A'],
    ])
    await Promise.resolve()
    controller.abort()
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    expect(batch.mesh.geometry).toBe(previous)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('AB')
    batch.dispose()
  })

  it('retains compatible buffers, preserving pending edits and moving only changed glyphs', async () => {
    const atlas = makeAtlas()
    atlas.glyphs.set('face\u0000B', { ...makeSlot('B'), u0: 0.5, planeX0: 2 })
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const batch = await TextBatch.create(
      makeRenderer(),
      Array.from({ length: 100 }, () => ({ text: 'A' })),
    )
    const geometry = batch.mesh.geometry
    const disposed = vi.spyOn(geometry, 'dispose')
    const transforms = geometry.getAttribute('sdfGroupTransforms')
    const rects = geometry.getAttribute('sdfRect') as StorageBufferAttribute
    const uv = geometry.getAttribute('sdfUvRect') as StorageBufferAttribute
    const before = rects.array.slice()
    batch.setPosition(15, 1, 2, 3)
    await batch.setTexts([
      [99, 'B'],
      [0, 'B'],
    ])
    await batch.setText(98, 'B')
    expect(batch.mesh.geometry).toBe(geometry)
    expect(geometry.getAttribute('sdfGroupTransforms')).toBe(transforms)
    expect(transformAt(batch, 15).slice(0, 3)).toEqual([1, 2, 3])
    expect(rects.array[0]).toBe(before[0]! + 1)
    expect(rects.array.slice(4, 98 * 4)).toEqual(before.slice(4, 98 * 4))
    expect(rects.array[99 * 4]).toBe(before[99 * 4]! + 1)
    for (const attr of [rects, uv]) {
      expect(attr.updateRanges).toEqual(
        expect.arrayContaining([
          { start: 392, count: 8 },
          { start: 0, count: 4 },
        ]),
      )
    }
    expect(disposed).not.toHaveBeenCalled()
    await batch.setTexts([
      [0, 'AA'],
      [99, 'A'],
    ])
    expect(batch.mesh.geometry).not.toBe(geometry)
    expect(disposed).toHaveBeenCalledOnce()
    expect(batch.stats.glyphs).toBe(101)
    batch.dispose()
  })

  it('falls back before touching the geometry when a packed attribute is missing', async () => {
    const atlas = makeAtlas()
    atlas.glyphs.set('face\u0000B', { ...makeSlot('B'), planeX0: 2 })
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }])
    const old = batch.mesh.geometry
    const rects = old.getAttribute('sdfRect').array.slice()
    old.deleteAttribute('sdfColor')
    await batch.setText(0, 'B')
    expect(batch.mesh.geometry).not.toBe(old)
    expect(old.getAttribute('sdfRect').array).toEqual(rects)
    expect(batch.mesh.geometry.hasAttribute('sdfColor')).toBe(true)
    batch.dispose()
  })

  it('keeps a published replacement alive when an old geometry disposal listener throws', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }])
    const next = makeAtlas(['B'])
    mocks.buildAtlas.mockResolvedValueOnce(next)
    batch.mesh.geometry.addEventListener('dispose', () => {
      throw Error('listener')
    })
    await expect(batch.setText(0, 'BB')).rejects.toThrow('listener')
    expect(batch.atlasTexture).toBe(next.texture)
    expect(next.dispose.mock.calls).toHaveLength(0)
    expect(batch.stats.glyphs).toBe(2)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('BB')
    batch.dispose()
    expect(next.dispose.mock.calls).toHaveLength(1)
  })

  it('preflights every label before a changed depth forces a full rebuild', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }])
    const original = batch.mesh.geometry
    const oldRects = original.getAttribute('sdfRect').array.slice()
    mocks.snapshot.mockImplementation((el) => {
      const s = makeSnapshot(el.textContent)
      return {
        ...s,
        glyphs: s.glyphs.map((g) => ({
          ...g,
          originX: g.originX + 1,
          z: el.textContent === 'A' ? 2 : 1,
        })),
      }
    })
    await batch.setTexts([
      [0, 'B'],
      [1, 'A'],
    ])
    expect(batch.mesh.geometry).not.toBe(original)
    expect(original.getAttribute('sdfRect').array).toEqual(oldRects)
    expect(batch.mesh.geometry.hasAttribute('sdfMeta')).toBe(true)
    batch.dispose()
  })

  it('supports add(), remove(), concurrent setText(), empty batches, extraGlyphs, and renderBundle', async () => {
    const renderer = makeRenderer()
    const empty = await TextBatch.create(renderer, [], { extraGlyphs: '012', renderBundle: true })
    expect(empty.count).toBe(0)
    expect(empty.stats.draws).toBe(0)
    expect(empty.mesh.visible).toBe(false)
    expect(empty.children[0]).toBeInstanceOf(BundleGroup)

    const idx0 = await empty.add({ text: '01', position: [1, 2, 3] })
    const idx1 = await empty.add({ text: '2', position: [4, 5, 6] })
    expect(idx0).toBe(0)
    expect(idx1).toBe(1)
    expect(empty.count).toBe(2)
    expect(empty.stats.draws).toBe(1)
    expect(empty.mesh.visible).toBe(true)

    await Promise.all([empty.setText(0, '10'), empty.setText(1, '02')])
    const host = document.body.querySelector('[data-ultra-text-host]')!
    expect(host.children[0]!.textContent).toBe('10')
    expect(host.children[1]!.textContent).toBe('02')

    expect(await empty.remove(0)).toBe(true)
    expect(await empty.remove(0)).toBe(false)
    expect(await empty.remove(99)).toBe(false)
    expect(empty.count).toBe(1)
    expect(transformAt(empty, 1)).toEqual([4, 5, 6, 1, 0, 0, 0, 1])

    empty.dispose()
  })

  it('serializes item CSS once per insertion and rejects invalid styles before mounting', async () => {
    const renderer = makeRenderer()
    const badItem = { text: 'B', css: { fontSize: Number.NaN } }
    await expect(TextBatch.create(renderer, [{ text: 'A' }, badItem])).rejects.toThrow('finite')
    expect(document.body.children).toHaveLength(0)
    const fontSize = vi.fn(() => 18)
    const item = {
      text: 'AB',
      css: {
        get fontSize() {
          return fontSize()
        },
      },
    }
    const batch = await TextBatch.create(renderer, [{ text: 'A' }, item], {
      css: { color: 'red', fontSize: 14 },
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    expect(fontSize).toHaveBeenCalledOnce()
    expect((host.children[0] as HTMLElement).style.fontSize).toBe('14px')
    expect((host.children[1] as HTMLElement).style.fontSize).toBe('18px')
    await expect(batch.add(badItem)).rejects.toThrow('finite')
    expect(host.children).toHaveLength(2)
    await batch.add(item)
    expect(fontSize).toHaveBeenCalledTimes(2)
    expect((host.children[2] as HTMLElement).style.color).toBe('red')
    batch.dispose()
  })

  it('rejects invalid input and cleans up on abort or disposal', async () => {
    const renderer = makeRenderer()
    const detached = document.createElement('div')
    await expect(TextBatch.create(renderer, [], { parent: detached })).rejects.toThrow(
      'parent must be connected',
    )
    await expect(TextBatch.create(renderer, [], { pixelsPerUnit: 0 })).rejects.toThrow(RangeError)
    await expect(TextBatch.create(renderer, [], { anchor: [Number.NaN, 0] })).rejects.toThrow(
      RangeError,
    )
    expect(document.body.children).toHaveLength(0)

    const controller = new AbortController()
    controller.abort(new Error('cancelled'))
    await expect(
      TextBatch.create(renderer, [{ text: 'A' }], { signal: controller.signal }),
    ).rejects.toThrow('cancelled')
    expect(document.body.children).toHaveLength(0)

    const batch = await TextBatch.create(renderer, [{ text: 'A' }])
    batch.dispose()
    expect(() => batch.setPosition(0, 1, 2, 3)).toThrow('disposed')
    expect(() => batch.setVisible(0, false)).toThrow('disposed')
    await expect(batch.setText(0, 'B')).rejects.toThrow('disposed')
    await expect(batch.add({ text: 'C' })).rejects.toThrow('disposed')
    await expect(batch.remove(0)).rejects.toThrow('disposed')
  })

  it('compiles billboard and sizeAttenuation: false WGSL shaders across Perspective and Orthographic cameras', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    vi.spyOn(renderer, 'getPixelRatio').mockReturnValue(2)

    const batch = await TextBatch.create(
      renderer,
      [{ text: 'AB', position: [10, 20, 30], quaternion: [0, 0, 0.3826834, 0.9238795] }],
      { billboard: true, sizeAttenuation: false },
    )
    const geometry = batch.mesh.geometry

    const compileShader = (
      opts: { billboard?: boolean | 'y'; sizeAttenuation?: boolean; castShadow?: boolean },
      options: { ortho?: boolean; shadowPass?: boolean } = {},
    ) => {
      const mat = new SdfTextMaterial({
        atlas: batch.atlasTexture!,
        atlasWidth: 64,
        atlasHeight: 64,
        pxRange: 8,
        motion: false,
        ...opts,
      })
      let target: Material = mat
      if (options.shadowPass) {
        const nodes = (
          renderer as unknown as {
            _getShadowNodes(m: Material): { colorNode: Material; positionNode: Material }
          }
        )._getShadowNodes(mat)
        const pass = new MeshBasicNodeMaterial()
        ;(pass as { isShadowPassMaterial?: boolean }).isShadowPassMaterial = true
        pass.colorNode = nodes.colorNode as never
        pass.positionNode = nodes.positionNode as never
        target = pass
      }
      const mesh = new Mesh(geometry, target)
      const scene = new Scene()
      scene.add(mesh)
      const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera | PerspectiveCamera
        material: Material
        context: { material: Material }
        build(): void
        vertexShader: string
        fragmentShader: string
        updateNodes: {
          updateType?: string
          isUniformNode?: boolean
          value?: unknown
          update?(frame: unknown): void
        }[]
      }
      builder.scene = scene
      builder.camera = options.ortho
        ? new OrthographicCamera(-400, 400, 300, -300, 0.1, 1000)
        : new PerspectiveCamera(35, 1.6, 1, 10000)
      builder.material = target
      builder.context.material = target
      builder.build()
      return { mat, target, builder, mesh, scene }
    }

    const keys = new Set<string>()
    for (const opts of [
      { billboard: false as const, sizeAttenuation: true },
      { billboard: true as const, sizeAttenuation: true },
      { billboard: 'y' as const, sizeAttenuation: true },
      { billboard: false as const, sizeAttenuation: false },
      { billboard: true as const, sizeAttenuation: false },
      { billboard: 'y' as const, sizeAttenuation: false },
    ]) {
      for (const ortho of [false, true]) {
        const { mat, builder, mesh } = compileShader(opts, { ortho })
        expect(redeclared(builder.vertexShader)).toEqual([])
        expect(redeclared(builder.fragmentShader)).toEqual([])
        if (opts.billboard || !opts.sizeAttenuation) {
          expect(builder.vertexShader).toContain('sdfGroupTransforms')
        }
        if (!opts.sizeAttenuation) {
          for (const node of builder.updateNodes) {
            if (node.updateType === 'object' && node.isUniformNode) {
              node.update?.({
                object: mesh,
                camera: builder.camera,
                scene: builder.scene,
                renderer,
              })
            }
          }
          const dprNode = builder.updateNodes.find(
            (n) => n.updateType === 'object' && n.isUniformNode && n.value === 2,
          )
          expect(dprNode).toBeDefined()
        }
        if (!ortho) keys.add(mat.customProgramCacheKey())
        mat.dispose()
      }
    }
    expect(keys.size).toBe(6)

    // Shadow passes with billboard: true/'y' + sizeAttenuation: false compile cleanly without errors.
    for (const shadowOpts of [
      { billboard: true as const, castShadow: true },
      { billboard: 'y' as const, castShadow: true },
      { billboard: true as const, sizeAttenuation: false, castShadow: true },
    ]) {
      const shadowRes = compileShader(shadowOpts, { shadowPass: true })
      expect(redeclared(shadowRes.builder.vertexShader)).toEqual([])
      expect(redeclared(shadowRes.builder.fragmentShader)).toEqual([])
      shadowRes.mat.dispose()
      shadowRes.target.dispose()
    }

    batch.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  })
})
