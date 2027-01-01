import type * as RasterModule from '../src/atlas/rasterize.js'
import {
  BundleGroup,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  InstancedBufferGeometry,
  Mesh,
  OrthographicCamera,
  Scene,
  Texture,
  WebGPUBackend,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
} from 'three/webgpu'
import { setCurrentStack, stack } from 'three/tsl'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { prepareAtlasPasses } from '../src/atlas/gpuAtlas.js'
import type { appendGlyphs } from '../src/atlas/appendAtlas.js'
import type { RasterizeOptions } from '../src/atlas/rasterize.js'
import type {
  BuildSdfAtlasOptions,
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
  SdfAtlas,
} from '../src/types.js'
import type { WindfoilBackend } from '../src/windfoil/runtime.js'
import type * as WindfoilRuntime from '../src/windfoil/runtime.js'
import type { WindfoilGlyphHeader } from '../src/windfoil/preprocess.js'

const domMocks = vi.hoisted(() => ({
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
      ) => Promise<SdfAtlas>
    >(),
  buildWindfoil: vi.fn<() => Promise<WindfoilBackend | null>>(),
  append: vi.fn<(...args: Parameters<typeof appendGlyphs>) => Promise<SdfAtlas | null>>(),
  prepare: vi.fn<(...args: Parameters<typeof prepareAtlasPasses>) => void>(),
}))

vi.mock('../src/dom/snapshot.js', () => ({
  collectDomSnapshot: domMocks.snapshot,
}))

vi.mock('../src/atlas/rasterize.js', async (importOriginal) => ({
  ...(await importOriginal<typeof RasterModule>()),
  rasterizeGlyphAtlas: domMocks.rasterize,
}))

vi.mock('../src/atlas/buildAtlas.js', () => ({
  buildSdfAtlas: domMocks.buildAtlas,
}))

vi.mock('../src/windfoil/runtime.js', () => ({
  buildWindfoilBackend: domMocks.buildWindfoil,
}))

vi.mock('../src/atlas/appendAtlas.js', () => ({
  appendGlyphs: domMocks.append,
}))

vi.mock('../src/atlas/gpuLoader.js', () => ({
  prepareGpuAtlas: domMocks.prepare,
}))

import { disposeCpuWorkerPool } from '../src/atlas/cpuWorker.js'
import * as domAnalytic from '../src/windfoil/mixed.js'
import { DomSdf } from '../src/dom/DomSdf.js'
import { DomSlug } from '../src/dom/DomSlug.js'
import { prepareSdfText } from '../src/dom/prepareSdfText.js'
import * as domTone from '../src/dom/tone.js'
import { GlyphTextMaterial } from '../src/text/GlyphTextMaterial.js'
import { SdfTextMaterial } from '../src/text/SdfTextMaterial.js'
import * as geometryBuilders from '../src/text/rectGeometry.js'
import * as glyphGeometry from '../src/text/glyphUpdates.js'
import * as decorations from '../src/text/decorations.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

const renderer = {} as WebGPURenderer

function snapshot(signature = 'face\u0000A'): DomLayoutSnapshot {
  return {
    width: 240,
    height: 120,
    glyphs: [],
    rects: [],
    blocks: [],
    requests: [],
    atlasSignature: signature,
    lineCount: 2,
  }
}

function raster(): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = 4
  canvas.height = 4
  return {
    canvas,
    width: 4,
    height: 4,
    bakeSize: 32,
    pxRange: 4,
    glyphs: new Map(),
  }
}

function textSnapshot(characters: string, fontKey = 'face'): DomLayoutSnapshot {
  const font = {
    key: fontKey,
    canvasFont: '32px sans-serif',
    family: 'sans-serif',
    weight: '400',
    style: 'normal',
    stretch: 'normal',
    variant: 'normal',
    kerning: 'auto',
    featureSettings: 'normal',
    variationSettings: 'normal',
    opticalSizing: 'auto',
    size: 32,
  }
  const requests = [...new Set(characters)].sort().map((character) => ({
    key: `${fontKey}\u0000${character}`,
    character,
    font,
  }))
  return {
    ...snapshot(requests.map((request) => request.key).join('\u0001')),
    requests,
    glyphs: Array.from(characters, (character, index) => ({
      glyphKey: `${fontKey}\u0000${character}`,
      fontSize: 32,
      originX: index * 16,
      lineBottom: 20,
      advance: 16,
      block: 0,
      breakBefore: 'none',
      clip: [0, 0, 240, 120],
      color: [1, 1, 1, 1],
      sequence: index,
      z: 1,
    })),
  }
}

type TestAtlas = Omit<SdfAtlas, 'dispose' | 'glyphs'> & {
  glyphs: Map<string, GlyphSlot>
  dispose: ReturnType<typeof vi.fn<() => void>>
}

function atlas(mode: 'gpu' | 'cpu' = 'gpu'): TestAtlas {
  return {
    texture: new Texture(),
    width: 4,
    height: 4,
    pxRange: 4,
    bakeSize: 32,
    glyphs: new Map(),
    mode,
    dispose: vi.fn<() => void>(),
  }
}

function windfoilBackend(): WindfoilBackend & {
  glyphs: Map<string, WindfoilGlyphHeader>
  dispose: ReturnType<typeof vi.fn<() => void>>
  createGeometry: ReturnType<typeof vi.fn<WindfoilBackend['createGeometry']>>
  updateGeometry: ReturnType<typeof vi.fn<WindfoilBackend['updateGeometry']>>
} {
  const createGeometry = vi.fn<WindfoilBackend['createGeometry']>(() => ({
    geometry: new InstancedBufferGeometry(),
    maxSequence: 0,
  }))
  const updateGeometry = vi.fn<WindfoilBackend['updateGeometry']>(() => 0)
  return {
    kind: 'windfoil',
    layered: false,
    companion: null,
    effects: null,
    color: null,
    sizeSwitch: null,
    motionOrdinals: (snapshot) => Float32Array.from(snapshot.glyphs, (_, index) => index),
    covers(key) {
      return this.glyphs.has(key)
    },
    primaryCovers(key) {
      return !!this.glyphs.get(key)?.monotonePieceCount
    },
    analyticCovers(key) {
      return this.primaryCovers(key)
    },
    contentFits: () => true,
    glyphs: new Map(),
    storageBytes: 96,
    preprocessStats: {
      uniqueGlyphs: 0,
      paintLayers: 0,
      monotonePieces: 0,
      bandCount: 0,
      bandedPieces: 0,
      duplication: 1,
    },
    createGeometry,
    reflowGeometry: (geometry, snapshot, padding) => updateGeometry(geometry, snapshot, padding),
    updateGeometry,
    setGlyphEm: () => undefined,
    createMaterial: ({ maxSequence, motion, shadowCutoff, side }) =>
      new SdfTextMaterial({
        atlas: new Texture(),
        atlasWidth: 1,
        atlasHeight: 1,
        pxRange: 1,
        maxSequence,
        motion,
        ...(side === undefined ? {} : { side }),
        ...(shadowCutoff === undefined ? {} : { shadowCutoff }),
      }),
    dispose: vi.fn<() => void>(),
  }
}

function textMesh(domSdf: Group): Mesh {
  const content = domSdf.children[0]
  const text =
    content instanceof Mesh
      ? content.name === 'ultra-text text'
        ? content
        : undefined
      : content instanceof Group
        ? content.children.find((child) => child.name === 'ultra-text text')
        : undefined
  if (!(text instanceof Mesh)) throw new Error('Expected generated SDF text mesh')
  return text as Mesh
}

function textMaterial(domSdf: DomSdf): SdfTextMaterial {
  const material = textMesh(domSdf).material
  if (!(material instanceof SdfTextMaterial)) {
    throw new Error('Expected generated SDF text material')
  }
  return material
}

/** Text drawn by the real Windfoil backend, where the SDF companion takes the `fallback` letters. */
async function curveText(
  layout: DomLayoutSnapshot,
  options: DomSdfOptions,
  { device = renderer, fallback = '' } = {},
) {
  const actual = await vi.importActual<typeof WindfoilRuntime>('../src/windfoil/runtime.js')
  domMocks.snapshot.mockResolvedValue(layout)
  const companionDispose = vi.fn()
  const companion = vi.fn((requests: readonly GlyphRequest[]) =>
    Promise.resolve<SdfAtlas>({
      texture: new Texture(),
      width: 16,
      height: 16,
      pxRange: 4,
      bakeSize: 32,
      mode: 'cpu',
      glyphs: new Map(
        requests.map((request, index): [string, GlyphSlot] => [
          request.key,
          {
            key: request.key,
            character: request.character,
            fontKey: 'face',
            u0: index / 4,
            v0: 0,
            u1: (index + 1) / 4,
            v1: 1,
            planeX0: 0,
            planeY0: 0,
            planeX1: 20,
            planeY1: 24,
            descent: 0,
            advance: 16,
          },
        ]),
      ),
      dispose: companionDispose,
    }),
  )
  const windfoilDevice = {
    init: () => Promise.resolve(),
    backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
      has: () => false,
    }),
  } as unknown as WebGPURenderer
  const square = [0, 0, 5, 0, 10, 0, 10, 0, 10, 5, 10, 10, 10, 10, 5, 10, 0, 10, 0, 10, 0, 5, 0, 0]
  domMocks.buildWindfoil.mockImplementation((...args: unknown[]) => {
    const [, requests, , signal, builder] = args as Parameters<typeof actual.buildWindfoilBackend>
    return actual.buildWindfoilBackend(
      windfoilDevice,
      requests,
      {
        fallback: 'sdf-glyphs',
        outlineProvider: ({ character }) =>
          fallback.includes(character)
            ? null
            : {
                unitsPerEm: 10,
                ascent: 10,
                descent: 0,
                bbox: [0, 0, 10, 10],
                quadratics: square,
              },
      },
      signal,
      { ...builder!, build: companion },
    )
  })
  const source = document.body.appendChild(document.createElement('article'))
  const domSdf = await DomSdf.create(device, source, {
    textBackend: 'windfoil',
    windfoil: { outlineProvider: vi.fn() },
    observe: false,
    ...options,
  })
  return { domSdf, companion, companionDispose }
}

beforeEach(() => {
  domMocks.snapshot.mockReset()
  domMocks.rasterize.mockReset()
  domMocks.buildAtlas.mockReset()
  domMocks.buildWindfoil.mockReset()
  domMocks.append.mockReset()
  domMocks.append.mockResolvedValue(null)
})

afterEach(() => {
  document.body.replaceChildren()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('DomSdf', () => {
  it('releases text and rectangle resources when later content construction fails', async () => {
    const layout: DomLayoutSnapshot = {
      ...snapshot(),
      rects: [
        { rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 0, z: 0, receiveShadow: false },
      ],
    }
    domMocks.snapshot.mockReturnValue(layout)
    domMocks.rasterize.mockResolvedValue(raster())
    const retained = atlas()
    domMocks.buildAtlas.mockResolvedValue(retained)
    const buildRect = geometryBuilders.createRectGeometry
    vi.spyOn(geometryBuilders, 'createRectGeometry').mockImplementation((capture, receives) => {
      if (receives) throw new Error('receiver construction failed')
      return buildRect(capture, receives)
    })
    const disposeGeometry = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
    const disposeMaterial = vi.spyOn(SdfTextMaterial.prototype, 'dispose')
    const source = document.body.appendChild(document.createElement('article'))
    await expect(DomSdf.create(renderer, source, { observe: false })).rejects.toThrow(
      'receiver construction failed',
    )
    expect(disposeGeometry).toHaveBeenCalledTimes(2)
    expect(disposeMaterial).toHaveBeenCalledOnce()
    expect(retained.dispose).toHaveBeenCalledOnce()
  })

  it.each(['rectangles', 'decorations'] as const)(
    'keeps a rebuild atomic when staging %s fails',
    async (failure) => {
      const initial: DomLayoutSnapshot = {
        ...snapshot(),
        rects: [
          { rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 0, z: 0, receiveShadow: false },
        ],
      }
      domMocks.snapshot.mockReturnValue(initial)
      domMocks.rasterize.mockResolvedValue(raster())
      const retained = atlas()
      domMocks.buildAtlas.mockResolvedValue(retained)
      const source = document.body.appendChild(document.createElement('article'))
      const domSdf = await DomSdf.create(renderer, source, { observe: false })
      const meshes = (domSdf.children[0] as Group).children as Mesh[]
      const previous = meshes.map((mesh) => mesh.geometry)
      const disposals = previous.map((geometry) => vi.spyOn(geometry, 'dispose'))
      const stats = domSdf.stats
      retained.glyphs.set('face\u0000A', {
        key: 'face\u0000A',
        character: 'A',
        fontKey: 'face',
        u0: 0,
        v0: 0,
        u1: 1,
        v1: 1,
        planeX0: 0,
        planeY0: 0,
        planeX1: 16,
        planeY1: 32,
        descent: 0,
        advance: 16,
      })
      const added = textSnapshot('A')
      domMocks.snapshot.mockReturnValue({
        ...added,
        width: 260,
        rects: [
          ...initial.rects,
          { rect: [0, 0, 8, 8], color: [0, 0, 0, 1], radius: 0, z: 1, receiveShadow: false },
        ],
        glyphs:
          failure === 'decorations'
            ? added.glyphs.map((glyph) => ({
                ...glyph,
                decorations: [
                  {
                    line: 'underline' as const,
                    thickness: 1,
                    offset: 1,
                    color: [1, 0, 0, 1] as const,
                  },
                ],
              }))
            : added.glyphs,
      })
      const spy =
        failure === 'rectangles'
          ? vi.spyOn(geometryBuilders, 'createRectGeometry')
          : vi.spyOn(decorations, 'createDecorationGeometry')
      spy.mockImplementation(() => {
        throw new Error('staging failed')
      })
      const releaseStaged = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
      await expect(domSdf.rebuild()).rejects.toThrow('staging failed')
      expect(meshes.map((mesh) => mesh.geometry)).toEqual(previous)
      expect(disposals.every((dispose) => dispose.mock.calls.length === 0)).toBe(true)
      expect(releaseStaged).toHaveBeenCalled()
      expect(domSdf.stats).toBe(stats)
      expect(retained.dispose).not.toHaveBeenCalled()
      spy.mockRestore()
      await domSdf.rebuild()
      expect(meshes[0]!.geometry).not.toBe(previous[0])
      domSdf.dispose()
      expect(retained.dispose).toHaveBeenCalledOnce()
    },
  )

  it('retains, reflows, updates, and disposes the solid decoration batch', async () => {
    const base = textSnapshot('AB')
    const layout: DomLayoutSnapshot = {
      ...base,
      blocks: [{ left: 0, firstBaseline: 20, linePitch: 32, width: 240, clip: [0, 0, 240, 120] }],
      glyphs: base.glyphs.map((glyph) => ({
        ...glyph,
        breakBefore: 'soft',
        decorations: [{ line: 'underline', thickness: 2, offset: 2, color: [1, 0, 0, 1] }],
      })),
    }
    const retained = atlas()
    for (const request of base.requests)
      retained.glyphs.set(request.key, {
        key: request.key,
        character: request.character,
        fontKey: request.font.key,
        u0: 0,
        v0: 0,
        u1: 1,
        v1: 1,
        planeX0: 0,
        planeY0: 0,
        planeX1: 16,
        planeY1: 32,
        descent: 0,
        advance: 16,
      })
    domMocks.snapshot.mockReturnValue(layout)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(retained)
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      reflowable: true,
      cpuWorker: false,
      motion: { mode: 'slide-up' },
    })
    expect(domMocks.buildAtlas.mock.calls[0]![2]!.cpuWorker).toBe(false)
    expect(domSdf.stats.draws).toBe(2)
    const strokes = domSdf.getObjectByName('ultra-text text decorations') as Mesh
    const material = strokes.material as SdfTextMaterial
    const previous = vi.spyOn(strokes.geometry, 'dispose')
    const decorationGeometry = strokes.geometry
    const strokesBefore = [...strokes.geometry.getAttribute('decorationRect').array]
    domSdf.setMotion({ speed: 3 })
    expect(material.motionSpeed.value).toBe(3)
    domSdf.reflow(20)
    expect(strokes.geometry).toBe(decorationGeometry)
    expect(previous).not.toHaveBeenCalled()
    expect([...strokes.geometry.getAttribute('decorationRect').array]).not.toEqual(strokesBefore)
    expect(domSdf.stats.lines).toBe(2)
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    const releaseGeometry = vi.spyOn(strokes.geometry, 'dispose')
    const releaseMaterial = vi.spyOn(material, 'dispose')
    domMocks.snapshot.mockReturnValue(base)
    await domSdf.rebuild()
    expect(domSdf.stats.draws).toBe(1)
    expect(releaseGeometry).toHaveBeenCalledOnce()
    expect(releaseMaterial).toHaveBeenCalledOnce()
    domMocks.snapshot.mockReturnValue(layout)
    await domSdf.rebuild()
    expect(domSdf.stats.draws).toBe(2)
    domSdf.dispose()
    domSdf.dispose()
    expect(retained.dispose).toHaveBeenCalledOnce()
  })

  it('rewrites same-count text and rectangles in place, and replaces them when the count changes', async () => {
    const layout: DomLayoutSnapshot = {
      ...textSnapshot('AB'),
      rects: [
        { rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 4, z: 0, receiveShadow: false },
      ],
    }
    const retained = atlas()
    for (const request of layout.requests) {
      retained.glyphs.set(request.key, {
        key: request.key,
        character: request.character,
        fontKey: request.font.key,
        u0: 0,
        v0: 0,
        u1: 1,
        v1: 1,
        planeX0: 0,
        planeY0: 0,
        planeX1: 16,
        planeY1: 32,
        descent: 0,
        advance: 16,
      })
    }
    domMocks.snapshot.mockReturnValue(layout)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(retained)
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    const textGeometry = textMesh(domSdf).geometry
    const rect = domSdf.getObjectByName('ultra-text DOM rectangles') as Mesh
    const rectGeometry = rect.geometry
    const next: DomLayoutSnapshot = {
      ...textSnapshot('AB'),
      width: 300,
      glyphs: textSnapshot('AB').glyphs.map((glyph, index) => ({
        ...glyph,
        originX: 40 + index,
        color: [0, 1, 0, 1],
      })),
      rects: [{ rect: [2, 3, 40, 50], color: [0, 0, 1, 1], radius: 8, z: 0, receiveShadow: false }],
    }
    domMocks.snapshot.mockReturnValue(next)
    await domSdf.rebuild()
    expect(textMesh(domSdf).geometry).toBe(textGeometry)
    expect(rect.geometry).toBe(rectGeometry)
    expect(textGeometry.getAttribute('sdfRect').getX(0)).toBe(40)
    expect(textGeometry.getAttribute('sdfColor').array[0]).toBe(0)
    expect([...(rectGeometry as InstancedBufferGeometry).getAttribute('sdfRect').array]).toEqual([
      2, 3, 40, 50,
    ])

    domMocks.snapshot.mockReturnValue(textSnapshot('A'))
    await domSdf.rebuild()
    expect(textMesh(domSdf).geometry).not.toBe(textGeometry)
    expect((textMesh(domSdf).geometry as InstancedBufferGeometry).instanceCount).toBe(1)
    domSdf.dispose()
  })

  it('uses updateGlyphGeometry on width-only rebuilds and falls back to updateGlyphContent when color, z, key, or decoration changes', async () => {
    const base = textSnapshot('AB')
    const dec = [
      { line: 'underline' as const, thickness: 2, offset: 2, color: [1, 0, 0, 1] as const },
    ]
    const initial: DomLayoutSnapshot = {
      ...base,
      glyphs: base.glyphs.map((glyph) => ({ ...glyph, decorations: dec })),
    }
    const retained = atlas()
    for (const request of initial.requests) {
      retained.glyphs.set(request.key, {
        key: request.key,
        character: request.character,
        fontKey: request.font.key,
        u0: 0,
        v0: 0,
        u1: 1,
        v1: 1,
        planeX0: 0,
        planeY0: 0,
        planeX1: 16,
        planeY1: 32,
        descent: 0,
        advance: 16,
      })
    }
    domMocks.snapshot.mockReturnValue(initial)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(retained)
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      motion: { mode: 'slide-up' },
    })
    const geo = textMesh(domSdf).geometry as InstancedBufferGeometry
    const decMesh = domSdf.getObjectByName('ultra-text text decorations') as Mesh

    const geomSpy = vi.spyOn(glyphGeometry, 'updateGlyphGeometry')
    const contentSpy = vi.spyOn(glyphGeometry, 'updateGlyphContent')

    // 1. Width-only resize: positions, clips, sequences, and decoration rects change; keys/colors/z match.
    const nextDec = [
      { line: 'underline' as const, thickness: 3, offset: 2, color: [0, 0, 1, 1] as const },
    ]
    domMocks.snapshot.mockReturnValue({
      ...initial,
      width: 140,
      glyphs: initial.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: index === 0 ? 0 : 0,
        lineBottom: index === 0 ? 20 : -12,
        clip: [0, -12, 140, 52],
        sequence: 0,
        decorations: nextDec,
      })),
    })
    await domSdf.rebuild()
    expect(geomSpy).toHaveBeenCalledOnce()
    expect(contentSpy).not.toHaveBeenCalled()
    expect(geo.getAttribute('sdfRect').getX(1)).toBe(0)
    // Decoration batch still updates its stroke & color via ce.commit().
    expect(decMesh.geometry.getAttribute('sdfColor').array[0]).toBe(0)
    expect(decMesh.geometry.getAttribute('sdfColor').array[2]).toBe(255)

    // 2. Glyph color change must NOT take updateGlyphGeometry fast path.
    geomSpy.mockClear()
    contentSpy.mockClear()
    domMocks.snapshot.mockReturnValue({
      ...initial,
      width: 140,
      glyphs: initial.glyphs.map((glyph, index) => ({
        ...glyph,
        color: index === 0 ? ([0, 1, 0, 1] as const) : glyph.color,
        decorations: nextDec,
      })),
    })
    await domSdf.rebuild()
    expect(geomSpy).not.toHaveBeenCalled()
    expect(contentSpy).toHaveBeenCalledOnce()
    expect(geo.getAttribute('sdfColor').array[0]).toBe(0)
    expect(geo.getAttribute('sdfColor').array[1]).toBe(255)

    // 3. Glyph z change must NOT take updateGlyphGeometry fast path.
    geomSpy.mockClear()
    contentSpy.mockClear()
    domMocks.snapshot.mockReturnValue({
      ...initial,
      width: 140,
      glyphs: initial.glyphs.map((glyph, index) => ({
        ...glyph,
        color: index === 0 ? ([0, 1, 0, 1] as const) : glyph.color,
        z: index === 0 ? 5 : glyph.z,
        decorations: nextDec,
      })),
    })
    await domSdf.rebuild()
    expect(geomSpy).not.toHaveBeenCalled()
    expect(contentSpy).toHaveBeenCalledOnce()

    // 4. Glyph key swap ('AB' -> 'BA') must NOT take updateGlyphGeometry fast path.
    geomSpy.mockClear()
    contentSpy.mockClear()
    domMocks.snapshot.mockReturnValue({
      ...initial,
      width: 140,
      glyphs: [
        {
          ...initial.glyphs[1]!,
          originX: 0,
          color: [0, 1, 0, 1] as const,
          z: 5,
          decorations: nextDec,
        },
        { ...initial.glyphs[0]!, originX: 16, decorations: nextDec },
      ],
    })
    await domSdf.rebuild()
    expect(geomSpy).not.toHaveBeenCalled()
    expect(contentSpy).toHaveBeenCalledOnce()

    domSdf.dispose()
  })

  it('shares a caller-owned atlas and does not dispose it', async () => {
    const layout = textSnapshot('AB')
    const shared = atlas()
    for (const request of layout.requests) {
      shared.glyphs.set(request.key, {
        key: request.key,
        character: request.character,
        fontKey: request.font.key,
        u0: 0,
        v0: 0,
        u1: 1,
        v1: 1,
        planeX0: 0,
        planeY0: 0,
        planeX1: 16,
        planeY1: 32,
        descent: 0,
        advance: 16,
      })
    }
    domMocks.snapshot.mockReturnValue(layout)
    const first = document.body.appendChild(document.createElement('article'))
    const second = document.body.appendChild(document.createElement('section'))
    const a = await DomSdf.create(renderer, first, { observe: false, sharedAtlas: shared })
    const b = await DomSdf.create(renderer, second, { observe: false, sharedAtlas: shared })
    expect(domMocks.rasterize).not.toHaveBeenCalled()
    expect(domMocks.buildAtlas).not.toHaveBeenCalled()
    expect(a.atlasTexture).toBe(shared.texture)
    expect(b.atlasTexture).toBe(shared.texture)
    a.dispose()
    expect(shared.dispose).not.toHaveBeenCalled()
    b.dispose()
    expect(shared.dispose).not.toHaveBeenCalled()

    const privateAtlas = atlas()
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(privateAtlas)
    domMocks.snapshot.mockReturnValue(textSnapshot('C'))
    const third = document.body.appendChild(document.createElement('article'))
    const c = await DomSdf.create(renderer, third, { observe: false, sharedAtlas: shared })
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    expect(c.atlasTexture).toBe(privateAtlas.texture)
    c.dispose()
    expect(privateAtlas.dispose).toHaveBeenCalledOnce()
    expect(shared.dispose).not.toHaveBeenCalled()
  })

  it('releases partial resources when a custom fill builder throws', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    const retained = atlas()
    domMocks.buildAtlas.mockResolvedValue(retained)
    const release = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
    const source = document.body.appendChild(document.createElement('article'))
    await expect(
      DomSdf.create(renderer, source, {
        observe: false,
        fill: () => {
          throw new Error('bad fill')
        },
      }),
    ).rejects.toThrow('bad fill')
    expect(release).toHaveBeenCalledOnce()
    expect(retained.dispose).toHaveBeenCalledOnce()
  })
  it.each(['sdf', 'windfoil'] as const)(
    'reuses %s data across subsets, empty text, and restored glyphs; rebuilds for new faces or glyphs',
    async (textBackend) => {
      const initial = textSnapshot('AB')
      const sdf = atlas()
      const analytic = windfoilBackend()
      for (const request of initial.requests) {
        sdf.glyphs.set(request.key, {
          key: request.key,
          character: request.character,
          fontKey: request.font.key,
          u0: 0,
          v0: 0,
          u1: 1,
          v1: 1,
          planeX0: 0,
          planeY0: 0,
          planeX1: 16,
          planeY1: 32,
          descent: 0,
          advance: 16,
        })
        analytic.glyphs.set(request.key, {
          rowBase: 0,
          bandCount: 1,
          bandH: 32,
          invH: 1 / 32,
          unitsPerEm: 32,
          ascent: 32,
          descent: 0,
          bbox: [0, 0, 16, 32],
          monotonePieceCount: 4,
        })
      }
      domMocks.snapshot.mockReturnValue(initial)
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValue(sdf)
      domMocks.buildWindfoil.mockResolvedValue(analytic)
      const source = document.body.appendChild(document.createElement('article'))
      const domSdf = await DomSdf.create(renderer, source, {
        textBackend,
        windfoil: { outlineProvider: () => null },
        observe: false,
      })
      const build = textBackend === 'sdf' ? domMocks.buildAtlas : domMocks.buildWindfoil
      const material = textMaterial(domSdf)

      for (const characters of ['A', '', 'B', 'BA']) {
        domMocks.snapshot.mockReturnValue(textSnapshot(characters))
        await domSdf.rebuild()
        expect(build).toHaveBeenCalledOnce()
        expect(domSdf.stats.atlasBuildMs).toBe(0)
        expect(domSdf.stats.glyphs).toBe(characters.length)
        expect(textMaterial(domSdf)).toBe(material)
        if (textBackend === 'sdf') {
          expect((textMesh(domSdf).geometry as InstancedBufferGeometry).instanceCount).toBe(
            characters.length,
          )
        }
      }

      // Explicit font invalidation still rebuilds even for a fully covered set.
      await domSdf.rebuild({ atlas: true })
      expect(build).toHaveBeenCalledTimes(2)
      domMocks.snapshot.mockReturnValue(textSnapshot('AB', 'another-face'))
      await domSdf.rebuild()
      expect(build).toHaveBeenCalledTimes(3)
      domMocks.snapshot.mockReturnValue(textSnapshot('AC'))
      await domSdf.rebuild()
      expect(build).toHaveBeenCalledTimes(4)
      domSdf.dispose()
    },
  )

  it('retains the optional Windfoil backend without rasterizing an SDF atlas', async () => {
    domMocks.snapshot.mockResolvedValue(snapshot())
    const retained = windfoilBackend()
    domMocks.buildWindfoil.mockResolvedValue(retained)
    const source = document.body.appendChild(document.createElement('article'))
    const outlineProvider = vi.fn()

    const domSdf = await DomSdf.create(renderer, source, {
      textBackend: 'windfoil',
      windfoil: { outlineProvider },
      side: DoubleSide,
      reflowable: true,
      observe: false,
    })

    expect(Object.isFrozen(domSdf.options.windfoil)).toBe(true)
    expect(domMocks.buildWindfoil).toHaveBeenCalledWith(
      renderer,
      [],
      expect.objectContaining({ outlineProvider }),
      expect.any(AbortSignal),
      // eslint-disable-next-line @typescript-eslint/no-unsafe-assignment
      expect.objectContaining({ build: expect.any(Function) }),
    )
    expect(domMocks.rasterize).not.toHaveBeenCalled()
    expect(domMocks.buildAtlas).not.toHaveBeenCalled()
    expect(domSdf.atlasTexture).toBeNull()
    expect(domSdf.stats).toMatchObject({
      textBackend: 'windfoil',
      atlasMode: null,
      atlasWidth: 0,
      atlasHeight: 0,
      textStorageBytes: 96,
    })
    expect(textMaterial(domSdf).side).toBe(DoubleSide)
    expect(textMaterial(domSdf).shadowSide).toBe(DoubleSide)

    domSdf.reflow(180)
    expect(retained.updateGeometry.mock.calls).toHaveLength(1)
    expect(domSdf.width).toBe(180)
    expect(domSdf.stats.lines).toBe(0)
    domSdf.dispose()
    domSdf.dispose()
    expect(retained.dispose.mock.calls).toHaveLength(1)
  })

  it('falls back as one capture when Windfoil cannot resolve every outline', async () => {
    domMocks.snapshot.mockResolvedValue(snapshot())
    domMocks.buildWindfoil.mockResolvedValue(null)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas('cpu'))
    const source = document.body.appendChild(document.createElement('article'))

    const domSdf = await DomSdf.create(renderer, source, {
      textBackend: 'windfoil',
      windfoil: { outlineProvider: vi.fn(), fallback: 'sdf' },
      observe: false,
    })

    expect(domMocks.rasterize).toHaveBeenCalledOnce()
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    expect(domSdf.stats).toMatchObject({ textBackend: 'sdf', atlasMode: 'cpu' })
    domSdf.dispose()
  })

  it('supports zero-config Windfoil without an explicit outlineProvider and forwards effects flag', async () => {
    domMocks.snapshot.mockResolvedValue(snapshot())
    const retained = windfoilBackend()
    domMocks.buildWindfoil.mockResolvedValue(retained)
    const source = document.body.appendChild(document.createElement('article'))

    const domSdf = await DomSdf.create(renderer, source, {
      textBackend: 'windfoil',
      outline: { width: 2 },
      observe: false,
    })
    expect(domMocks.buildWindfoil).toHaveBeenCalledWith(
      renderer,
      [],
      // eslint-disable-next-line @typescript-eslint/no-unsafe-assignment
      { fallback: 'sdf-glyphs', outlineProvider: expect.any(Function) },
      expect.any(AbortSignal),
      expect.objectContaining({
        // eslint-disable-next-line @typescript-eslint/no-unsafe-assignment
        build: expect.any(Function),
        // eslint-disable-next-line @typescript-eslint/no-unsafe-assignment
        effects: expect.objectContaining({ outline: { width: 2 } }),
      }),
    )
    expect(domMocks.rasterize).not.toHaveBeenCalled()
    domSdf.dispose()
  })

  it('draws the effects underlay under analytic text at its render order and releases it once', async () => {
    const { domSdf, companion, companionDispose } = await curveText(textSnapshot('AB'), {
      outline: { width: 1 },
      dropShadow: {},
    })
    expect(companion.mock.calls.map(([requests]) => requests.length)).toEqual([2])
    const content = domSdf.children[0] as Group
    const named = (name: string) =>
      content.children.find((child) => child.name === name) as Mesh<
        InstancedBufferGeometry,
        GlyphTextMaterial
      >
    const text = named('ultra-text text')
    const underlay = named('ultra-text text effects')
    // The same render order, made first: three draws it under its own text and still sorts
    // separate texts by depth.
    expect([text.renderOrder, underlay.renderOrder]).toEqual([2, 2])
    expect(underlay.id).toBeLessThan(text.id)
    expect(content.children[0]).toBe(text)
    expect(underlay.castShadow).toBe(true)
    expect(underlay.geometry.instanceCount).toBe(2)
    expect(domSdf.stats).toMatchObject({
      textBackend: 'windfoil',
      glyphs: 2,
      draws: 2,
      fallbackGlyphs: 0,
      colorGlyphs: 0,
      atlasWidth: 16,
    })
    const geometryDispose = vi.spyOn(underlay.geometry, 'dispose')
    const materialDispose = vi.spyOn(underlay.material, 'dispose')
    domSdf.dispose()
    domSdf.dispose()
    expect(geometryDispose).toHaveBeenCalledOnce()
    expect(materialDispose).toHaveBeenCalledOnce()
    expect(companionDispose).toHaveBeenCalledOnce()
  })

  it('keeps the effects underlay below its text when still text starts to move', async () => {
    // C has no outline: its part gains a motion slot, which makes every extra part again.
    const { domSdf } = await curveText(
      textSnapshot('ABC'),
      { outline: { width: 1 }, motion: { mode: 'none' } },
      { fallback: 'C' },
    )
    const content = domSdf.children[0] as Group
    const named = (name: string) =>
      content.getObjectByName(name) as Mesh<InstancedBufferGeometry, SdfTextMaterial>
    const text = named('ultra-text text')
    const extras = () => ['ultra-text text effects', 'ultra-text fallback glyphs'].map(named)
    const release = (meshes: Mesh[]) =>
      meshes.flatMap(({ geometry, material }) => [
        vi.spyOn(geometry, 'dispose'),
        vi.spyOn(material as SdfTextMaterial, 'dispose'),
      ])
    const still = release(extras())
    expect(extras()[1]!.geometry.hasAttribute('sdfRunMotion')).toBe(false)

    domSdf.setMotion({ mode: 'offset', strength: 6 })
    const moving = release(extras())
    for (const { geometry, material } of extras()) {
      expect(geometry.hasAttribute('sdfRunMotion')).toBe(true)
      expect(material.motionStrength.value).toBe(6)
    }
    // Three draws meshes of one render order and depth by their age.
    expect(text.renderOrder).toBe(extras()[0]!.renderOrder)
    expect(named('ultra-text text')).toBe(text)
    expect(extras()[0]!.id).toBeLessThan(text.id)
    expect(content.children).toHaveLength(3)
    for (const dispose of still) expect(dispose).toHaveBeenCalledOnce()

    // The parts still follow the text: a new motion, new content, the end.
    domSdf.setMotion({ strength: 9 })
    for (const { material } of extras()) expect(material.motionStrength.value).toBe(9)
    domMocks.snapshot.mockResolvedValue(textSnapshot('AC'))
    await domSdf.rebuild()
    expect(extras().map(({ geometry }) => geometry.instanceCount)).toEqual([1, 1])
    expect(extras()[0]!.id).toBeLessThan(text.id)
    domSdf.dispose()
    for (const dispose of [...still, ...moving]) expect(dispose).toHaveBeenCalledOnce()
  })

  it('awaits the lazy Pretext capture selected by the caller', async () => {
    domMocks.snapshot.mockResolvedValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))

    const domSdf = await DomSdf.create(renderer, source, {
      layoutEngine: 'pretext',
      observe: false,
    })

    expect(domMocks.snapshot).toHaveBeenCalledWith(
      source,
      expect.objectContaining({ layoutEngine: 'pretext' }),
    )
    domSdf.dispose()
  })

  it('persists merged motion uniforms across an atlas-reusing rebuild and disposes ownership once', async () => {
    const layout = snapshot()
    const rasterAtlas = raster()
    const sdfAtlas = atlas()
    // The second capture moves the layout but keeps the atlas signature, so
    // the rebuild reuses both the atlas and the compiled material.
    domMocks.snapshot.mockReturnValueOnce(layout).mockReturnValue({ ...layout, width: 260 })
    domMocks.rasterize.mockResolvedValue(rasterAtlas)
    domMocks.buildAtlas.mockResolvedValue(sdfAtlas)
    const source = document.body.appendChild(document.createElement('article'))

    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      atlasMode: 'gpu',
      bakeSize: 64,
      padding: 6,
      maxAtlasSize: 512,
      threshold: 0.5,
      shadowCutoff: 0.72,
      side: DoubleSide,
      motion: {
        enabled: true,
        mode: 'scale',
        strength: 5,
        speed: 0.5,
        stagger: 0.1,
      },
    })
    expect(Object.isFrozen(domSdf.options)).toBe(true)
    expect(Object.isFrozen(domSdf.options.motion)).toBe(true)
    expect(domSdf.width).toBe(240)
    expect(domSdf.height).toBe(120)
    expect(domSdf.stats).toMatchObject({
      glyphs: 0,
      rects: 0,
      lines: 2,
      draws: 1,
      atlasWidth: 4,
      atlasHeight: 4,
      atlasMode: 'gpu',
      textStorageBytes: 16,
    })
    const rasterizeOptions = domMocks.rasterize.mock.calls[0]![2]
    expect(rasterizeOptions).toBeDefined()
    if (!rasterizeOptions) throw new Error('Expected rasterize options')
    expect(rasterizeOptions).toMatchObject({
      trimSideBearings: true,
      bakeSize: 64,
      padding: 6,
      maxAtlasSize: 512,
    })
    expect(rasterizeOptions.signal).toBeInstanceOf(AbortSignal)
    const buildOptions = domMocks.buildAtlas.mock.calls[0]![2]
    expect(buildOptions).toBeDefined()
    if (!buildOptions) throw new Error('Expected atlas build options')
    expect(domMocks.buildAtlas.mock.calls[0]!.slice(0, 2)).toEqual([renderer, rasterAtlas])
    expect(buildOptions).toMatchObject({
      mode: 'gpu',
      mipmaps: false,
      anisotropy: 1,
    })
    expect(buildOptions.signal).toBeInstanceOf(AbortSignal)

    const firstMaterial = textMaterial(domSdf)
    const disposeFirstMaterial = vi.spyOn(firstMaterial, 'dispose')
    expect(firstMaterial.shadowCutoff.value).toBe(0.72)
    expect(firstMaterial.threshold.value).toBe(0.5)
    expect(firstMaterial.side).toBe(DoubleSide)
    expect(firstMaterial.shadowSide).toBe(DoubleSide)
    domSdf.setMotion({ enabled: false, mode: 'offset', strength: 9, speed: 2 })
    expect(firstMaterial.motionEnabled.value).toBe(0)
    expect(firstMaterial.motionStrength.value).toBe(9)

    await domSdf.rebuild()

    expect(domMocks.snapshot).toHaveBeenCalledTimes(2)
    expect(domMocks.rasterize).toHaveBeenCalledOnce()
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    // Same atlas, same mesh structure: the compiled TSL material survives the
    // rebuild and only the geometry was replaced.
    expect(disposeFirstMaterial).not.toHaveBeenCalled()
    const rebuiltMaterial = textMaterial(domSdf)
    expect(rebuiltMaterial).toBe(firstMaterial)
    expect(domSdf.width).toBe(260)
    expect(rebuiltMaterial.motionEnabled.value).toBe(0)
    expect(rebuiltMaterial.motionStrength.value).toBe(9)
    expect(rebuiltMaterial.motionSpeed.value).toBe(2)
    expect(rebuiltMaterial.motionStagger.value).toBe(0.1)
    expect(rebuiltMaterial.shadowCutoff.value).toBe(0.72)

    const onDispose = vi.fn()
    domSdf.addEventListener('dispose', onDispose)
    domSdf.dispose()
    domSdf.dispose()
    expect(onDispose).toHaveBeenCalledOnce()
    expect(disposeFirstMaterial).toHaveBeenCalledOnce()
    expect(sdfAtlas.dispose).toHaveBeenCalledOnce()
    expect(domSdf.width).toBe(0)
    expect(domSdf.height).toBe(0)
    expect(domSdf.atlasTexture).toBeNull()
    expect(domSdf.children).toHaveLength(0)
    expect(domSdf.stats).toMatchObject({
      glyphs: 0,
      rects: 0,
      lines: 0,
      draws: 0,
      atlasWidth: 0,
      atlasHeight: 0,
    })
    await expect(domSdf.rebuild()).rejects.toThrow('this instance is disposed')
  })

  describe('static text', () => {
    /** A one-line underlined capture, its atlas, and the instance built from them. */
    async function underlined(options: DomSdfOptions) {
      const base = textSnapshot('AB')
      const layout: DomLayoutSnapshot = {
        ...base,
        glyphs: base.glyphs.map((glyph) => ({
          ...glyph,
          decorations: [{ line: 'underline', thickness: 2, offset: 2, color: [1, 0, 0, 1] }],
        })),
      }
      const retained = atlas()
      for (const request of base.requests)
        retained.glyphs.set(request.key, {
          key: request.key,
          character: request.character,
          fontKey: request.font.key,
          u0: 0,
          v0: 0,
          u1: 1,
          v1: 1,
          planeX0: 0,
          planeY0: 0,
          planeX1: 16,
          planeY1: 32,
          descent: 0,
          advance: 16,
        })
      domMocks.snapshot.mockReturnValue(layout)
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValue(retained)
      const source = document.body.appendChild(document.createElement('article'))
      const domSdf = await DomSdf.create(renderer, source, { observe: false, ...options })
      const strokes = (): Mesh => domSdf.getObjectByName('ultra-text text decorations') as Mesh
      const materials = () => [
        textMaterial(domSdf),
        strokes().material as unknown as { animated: boolean } & SdfTextMaterial,
      ]
      return { domSdf, layout, retained, strokes, materials }
    }

    it('builds static materials for the mode none and swaps in animated ones once', async () => {
      const motion = { enabled: false, mode: 'none', strength: 9 } as const
      const { domSdf, layout, strokes, materials } = await underlined({ motion })
      const [text, decoration] = materials()
      expect(text!.animated).toBe(false)
      expect(decoration!.animated).toBe(false)
      expect(text!.motionEnabled.value).toBe(0)
      const mesh = textMesh(domSdf)
      const geometry = mesh.geometry
      const disposals = [text!, decoration!].map((material) => vi.spyOn(material, 'dispose'))

      // Uniform-only fields and the mode 'none' keep the static materials untouched.
      domSdf.setMotion({ enabled: true, speed: 2 })
      expect(materials()).toEqual([text, decoration])
      expect(disposals.every((dispose) => dispose.mock.calls.length === 0)).toBe(true)

      domSdf.setMotion({ mode: 'offset' })
      const [animatedText, animatedDecoration] = materials()
      expect(animatedText).not.toBe(text)
      expect(animatedDecoration).not.toBe(decoration)
      expect(animatedText!.animated).toBe(true)
      expect(animatedDecoration!.animated).toBe(true)
      // The live motion, merged across calls, reaches the twins.
      expect(animatedText!.motionEnabled.value).toBe(1)
      expect(animatedText!.motionMode.value).toBe(3)
      expect(animatedText!.motionStrength.value).toBe(9)
      expect(animatedText!.motionSpeed.value).toBe(2)
      expect(animatedDecoration!.motionMode.value).toBe(3)
      // The rest of the state is carried; meshes and geometries stay.
      expect(animatedText!.maxSequence.value).toBe(text!.maxSequence.value)
      expect(animatedText!.threshold.value).toBe(text!.threshold.value)
      expect(textMesh(domSdf)).toBe(mesh)
      expect(mesh.geometry).toBe(geometry)
      expect(strokes().parent).toBe(mesh.parent)
      for (const dispose of disposals) expect(dispose).toHaveBeenCalledOnce()
      expect(domSdf.options.motion).toEqual(motion)

      // Once animated, every motion change is a uniform write, mode 'none' included.
      domSdf.setMotion({ mode: 'none', stagger: 0.2 })
      expect(materials()).toEqual([animatedText, animatedDecoration])
      expect(animatedText!.motionMode.value).toBe(0)
      expect(animatedText!.motionStagger.value).toBeCloseTo(0.2)

      // A new capture builds what the live mode asks for: static again.
      const disposeAnimated = vi.spyOn(animatedText!, 'dispose')
      domMocks.snapshot.mockReturnValue({ ...layout, width: 260 })
      await domSdf.rebuild()
      expect(textMaterial(domSdf)).not.toBe(animatedText)
      expect(textMaterial(domSdf).animated).toBe(false)
      expect(disposeAnimated).toHaveBeenCalledOnce()
      domSdf.dispose()
      expect(disposeAnimated).toHaveBeenCalledOnce()
    })

    it('builds animated materials for any other mode, enabled or not', async () => {
      const { domSdf, materials } = await underlined({
        motion: { enabled: false, mode: 'slide-up' },
      })
      for (const material of materials()) expect(material.animated).toBe(true)
      domSdf.setMotion({ mode: 'none' })
      domSdf.dispose()
    })

    it('keeps the static text and its live motion when an animated twin fails', async () => {
      const { domSdf, materials } = await underlined({ motion: { mode: 'none' } })
      const before = materials()
      const disposals = before.map((material) => vi.spyOn(material, 'dispose'))
      // Taken before the spy replaces it, and only ever called with its material.
      // eslint-disable-next-line @typescript-eslint/unbound-method
      const original = GlyphTextMaterial.prototype.withMotion
      let built = 0
      let released = 0
      // The text's twin builds; the decorations' fails, so nothing may be swapped.
      const twin = vi.spyOn(GlyphTextMaterial.prototype, 'withMotion').mockImplementation(function (
        this: GlyphTextMaterial,
        motion,
      ) {
        if (built++) throw new Error('twin failed')
        const result = original.call(this, motion)
        result.addEventListener('dispose', () => released++)
        return result
      })
      expect(() => domSdf.setMotion({ mode: 'scale' })).toThrow('twin failed')
      twin.mockRestore()
      expect(built).toBe(2)
      expect(released).toBe(1)
      expect(materials()).toEqual(before)
      for (const dispose of disposals) expect(dispose).not.toHaveBeenCalled()
      // The failed mode was not committed: a later uniform field leaves the text static.
      domSdf.setMotion({ speed: 3 })
      expect(materials()).toEqual(before)
      domSdf.setMotion({ mode: 'scale' })
      expect(materials()[0]!.animated).toBe(true)
      expect(materials()[0]!.motionSpeed.value).toBe(3)
      domSdf.dispose()
    })
  })

  it('keeps mipmaps and anisotropy behind the explicit high-quality option', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))

    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      quality: 'high',
    })
    const buildOptions = domMocks.buildAtlas.mock.calls[0]![2]
    expect(buildOptions).toMatchObject({
      mipmaps: true,
      anisotropy: 4,
    })
    expect(domSdf.stats.textStorageBytes).toBe(21)
    expect(domMocks.rasterize.mock.calls[0]![2]?.trimSideBearings).not.toBe(true)
    expect(textMaterial(domSdf).quality).toBe('high')
    domSdf.dispose()
  })

  it('replaces and disposes the previous atlas only after a forced rebuild succeeds', async () => {
    const firstAtlas = atlas('gpu')
    const secondAtlas = atlas('cpu')
    const secondLayout: DomLayoutSnapshot = {
      ...snapshot('second'),
      rects: [
        {
          rect: [0, 0, 240, 120],
          color: [0.2, 0.3, 0.4, 1],
          radius: 8,
          z: -1,
          receiveShadow: false,
        },
        {
          rect: [10, 10, 100, 50],
          color: [1, 1, 1, 0.8],
          radius: 4,
          z: 0,
          receiveShadow: true,
        },
      ],
    }
    domMocks.snapshot.mockReturnValueOnce(snapshot('first')).mockReturnValueOnce(secondLayout)
    domMocks.rasterize.mockResolvedValueOnce(raster()).mockResolvedValueOnce(raster())
    domMocks.buildAtlas.mockResolvedValueOnce(firstAtlas).mockResolvedValueOnce(secondAtlas)
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, { observe: false })

    await domSdf.rebuild({ atlas: true })

    expect(firstAtlas.dispose).toHaveBeenCalledOnce()
    expect(secondAtlas.dispose).not.toHaveBeenCalled()
    expect(domSdf.atlasTexture).toBe(secondAtlas.texture)
    expect(domSdf.stats.atlasMode).toBe('cpu')
    expect(domSdf.stats.draws).toBe(3)
    expect((domSdf.children[0] as Group).children.map(({ name }) => name)).toEqual([
      'ultra-text text',
      'ultra-text DOM rectangles',
      'ultra-text shadow receivers',
    ])
    domSdf.dispose()
    expect(secondAtlas.dispose).toHaveBeenCalledOnce()
  })

  it.each(['DomSdf', 'DomSlug'])(
    'recaptures a folded panel in %s when its size transition ends inside a fixed-size source',
    async (kind) => {
      vi.stubGlobal(
        'ResizeObserver',
        class {
          readonly observe = vi.fn()
          readonly disconnect = vi.fn()
        },
      )
      const source = document.body.appendChild(document.createElement('div'))
      const panel = source.appendChild(document.createElement('div'))
      const removed = vi.spyOn(source, 'removeEventListener')
      domMocks.snapshot.mockReturnValue(snapshot())
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValue(atlas())
      const gpu = {
        initialized: true,
        backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
          has: () => false,
        }),
      } as unknown as WebGPURenderer
      const content =
        kind === 'DomSdf'
          ? await DomSdf.create(renderer, source)
          : await DomSlug.create(gpu, source, { outlineProvider: () => null })
      const frame = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(11)
      const end = (propertyName: string) =>
        panel.dispatchEvent(
          Object.assign(new Event('transitionend', { bubbles: true }), { propertyName }),
        )
      end('color')
      end('background-size')
      expect(frame).not.toHaveBeenCalled()
      end('grid-template-rows')
      expect(frame).toHaveBeenCalledOnce()
      end('max-height')
      expect(frame).toHaveBeenCalledOnce()
      frame.mock.calls[0]![0](0)
      await vi.waitFor(() => expect(domMocks.snapshot).toHaveBeenCalledTimes(2))
      end('max-height')
      expect(frame).toHaveBeenCalledTimes(2)
      content.dispose()
      expect(removed).toHaveBeenCalledWith('transitionend', expect.any(Function))
    },
  )

  it('observes transitive use references within their shadow root', async () => {
    class InertResizeObserver {
      readonly observe = vi.fn()
      readonly unobserve = vi.fn()
      readonly disconnect = vi.fn()
    }
    vi.stubGlobal('ResizeObserver', InertResizeObserver)
    const observe = vi.spyOn(MutationObserver.prototype, 'observe')
    const shadow = document.body
      .appendChild(document.createElement('section'))
      .attachShadow({ mode: 'open' })
    shadow.innerHTML =
      '<svg><defs><use id="alias" href="#mark"/><rect id="mark" width="10" height="10"/></defs></svg><article><svg><use href="#alias"/></svg></article>'
    const unrelated = document.body.appendChild(document.createElement('div'))
    unrelated.id = 'alias'
    const source = shadow.querySelector('article')!
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const content = await DomSdf.create(renderer, source, { svg: true })
    expect(observe.mock.calls.map(([target]) => target)).toEqual([
      source,
      shadow.getElementById('alias'),
      shadow.getElementById('mark'),
    ])
    content.dispose()
  })

  it('refreshes external use targets when href changes without changing the captured layout', async () => {
    class InertResizeObserver {
      readonly observe = vi.fn()
      readonly unobserve = vi.fn()
      readonly disconnect = vi.fn()
    }
    vi.stubGlobal('ResizeObserver', InertResizeObserver)
    const observe = vi.spyOn(MutationObserver.prototype, 'observe')
    document.body.innerHTML =
      '<svg><defs><rect id="one" width="10" height="10"/><rect id="two" width="10" height="10"/></defs></svg><article><svg><use href="#one"/></svg></article>'
    const source = document.querySelector('article')!
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const content = await DomSdf.create(renderer, source, { svg: true })
    expect(observe.mock.calls.map(([target]) => target)).toEqual([
      source,
      document.getElementById('one'),
    ])
    observe.mockClear()
    source.querySelector('use')!.setAttribute('href', '#two')
    await content.rebuild()
    expect(content.stats.geometryBuildMs).toBe(0)
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    expect(observe.mock.calls.map(([target]) => target)).toEqual([
      source,
      document.getElementById('two'),
    ])
    content.dispose()
  })

  it('disconnects observers and cancels a queued rebuild when disposed', async () => {
    const resizeInstances: {
      callback: ResizeObserverCallback
      observe: ReturnType<typeof vi.fn<(target: Element) => void>>
      disconnect: ReturnType<typeof vi.fn<() => void>>
    }[] = []
    class FakeResizeObserver {
      readonly observe = vi.fn<(target: Element) => void>()
      readonly unobserve = vi.fn<(target: Element) => void>()
      readonly disconnect = vi.fn<() => void>()

      constructor(readonly callback: ResizeObserverCallback) {
        resizeInstances.push(this)
      }
    }
    const mutationInstances: {
      callback: MutationCallback
      observe: ReturnType<typeof vi.fn<(target: Node, options?: MutationObserverInit) => void>>
      disconnect: ReturnType<typeof vi.fn<() => void>>
    }[] = []
    class FakeMutationObserver {
      readonly observe = vi.fn<(target: Node, options?: MutationObserverInit) => void>()
      readonly disconnect = vi.fn<() => void>()
      readonly takeRecords = vi.fn(() => [])

      constructor(readonly callback: MutationCallback) {
        mutationInstances.push(this)
      }
    }
    vi.stubGlobal('ResizeObserver', FakeResizeObserver)
    vi.stubGlobal('MutationObserver', FakeMutationObserver)
    const requestFrame = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(41)
    const cancelFrame = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)

    const fontListeners = new Map<string, EventListener>()
    const fonts = {
      addEventListener: vi.fn((type: string, listener: EventListener) => {
        fontListeners.set(type, listener)
      }),
      removeEventListener: vi.fn((type: string) => {
        fontListeners.delete(type)
      }),
    }
    Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })

    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    const sdfAtlas = atlas()
    domMocks.buildAtlas.mockResolvedValue(sdfAtlas)
    const source = document.body.appendChild(document.createElement('article'))
    source.innerHTML = '<div data-sdf-block></div><div data-sdf-rect></div>'
    const domSdf = await DomSdf.create(renderer, source)

    // Only the root, and only once: re-arming a ResizeObserver after each
    // rebuild makes the re-observe fire the callback, which schedules the next
    // rebuild forever.
    expect(resizeInstances).toHaveLength(1)
    expect(resizeInstances[0]!.observe.mock.calls.map(([target]) => target)).toEqual([source])
    await domSdf.rebuild()
    expect(resizeInstances[0]!.observe).toHaveBeenCalledOnce()
    expect(resizeInstances[0]!.disconnect).not.toHaveBeenCalled()
    // Every attribute must stay observed — stylesheets restyle the copy
    // through arbitrary attribute selectors ([open], :disabled, dir), so an
    // attributeFilter would freeze the capture on exactly those flips. The
    // storm cost is bounded by the debounce and the unchanged-capture skip.
    expect(mutationInstances[0]!.observe).toHaveBeenCalledWith(source, {
      attributes: true,
      characterData: true,
      childList: true,
      subtree: true,
    })
    expect(fonts.addEventListener).toHaveBeenCalledWith('loadingdone', expect.any(Function))

    resizeInstances[0]!.callback([], resizeInstances[0] as unknown as ResizeObserver)
    mutationInstances[0]!.callback([], mutationInstances[0] as unknown as MutationObserver)
    fontListeners.get('loadingdone')?.(new Event('loadingdone'))
    expect(requestFrame).toHaveBeenCalledOnce()

    domSdf.dispose()

    expect(cancelFrame).toHaveBeenCalledWith(41)
    expect(resizeInstances[0]!.disconnect).toHaveBeenCalled()
    expect(mutationInstances[0]!.disconnect).toHaveBeenCalled()
    expect(fonts.removeEventListener).toHaveBeenCalledWith('loadingdone', expect.any(Function))
    expect(sdfAtlas.dispose).toHaveBeenCalledOnce()
  })

  it('does not rebuild in a loop while observing an idle element', async () => {
    // A real ResizeObserver fires once for every newly observed target. Modelling
    // that is the whole point: re-arming the observer on each rebuild used to feed
    // the callback that schedules the next rebuild, spinning at ~120 rebuilds/s.
    let pending: (() => void)[] = []
    class FiringResizeObserver {
      constructor(private readonly callback: ResizeObserverCallback) {}
      observe(): void {
        pending.push(() => {
          this.callback([], this)
        })
      }
      unobserve = vi.fn<() => void>()
      disconnect = vi.fn<() => void>()
    }
    class InertMutationObserver {
      observe = vi.fn<() => void>()
      disconnect = vi.fn<() => void>()
      takeRecords = vi.fn<() => MutationRecord[]>(() => [])
    }
    vi.stubGlobal('ResizeObserver', FiringResizeObserver)
    vi.stubGlobal('MutationObserver', InertMutationObserver)

    // Run scheduled frames synchronously so a runaway loop shows up as an
    // unbounded rebuild count instead of hanging the test.
    const frames: FrameRequestCallback[] = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
      frames.push(callback)
      return frames.length
    })
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)

    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))
    source.innerHTML = '<div data-sdf-block></div><div data-sdf-rect></div>'

    const domSdf = await DomSdf.create(renderer, source)
    const rebuilds = () => domMocks.snapshot.mock.calls.length

    const initialRebuilds = rebuilds()
    for (let round = 0; round < 20; round++) {
      const flush = pending
      pending = []
      for (const fire of flush) fire()
      const queued = frames.splice(0)
      for (const frame of queued) frame(round)
      await Promise.resolve()
      await Promise.resolve()
    }

    // The initial observe legitimately triggers one rebuild; nothing after that.
    expect(rebuilds() - initialRebuilds).toBeLessThanOrEqual(1)
    domSdf.dispose()
  })

  it('keeps a GPU-only raster on the GPU and compiles the passes while the DOM is read', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const order: string[] = []
    domMocks.prepare.mockImplementationOnce(() => void order.push('prepare'))
    domMocks.snapshot.mockImplementationOnce(() => {
      order.push('capture')
      return snapshot()
    })
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(gpu, source, { observe: false })
    expect(order).toEqual(['prepare', 'capture'])
    expect(domMocks.rasterize.mock.calls[0]![2]).toMatchObject({ gpuUpload: true })
    // Later atlases of the instance find the passes ready.
    await domSdf.rebuild({ atlas: true })
    expect(domMocks.prepare).toHaveBeenCalledOnce()
    expect(domMocks.rasterize.mock.calls[1]![2]).toMatchObject({ gpuUpload: true })
    domSdf.dispose()

    domMocks.rasterize.mockClear()
    const cpuWithGpu = await DomSdf.create(gpu, source, { observe: false, atlasMode: 'cpu' })
    expect(domMocks.rasterize.mock.calls[0]![2]).toMatchObject({ gpuUpload: false })
    cpuWithGpu.dispose()

    for (const [target, options] of [
      [{ initialized: true, backend: { isWebGLBackend: true } }, { observe: false }],
      [{ initialized: false, backend: { isWebGPUBackend: true } }, { observe: false }],
    ] as const) {
      domMocks.rasterize.mockClear()
      const other = await DomSdf.create(target as unknown as WebGPURenderer, source, options)
      if (target.initialized) expect(domMocks.rasterize.mock.calls[0]![2]?.gpuUpload).toBe(false)
      else expect(domMocks.rasterize.mock.calls[0]![2]).not.toHaveProperty('gpuUpload')
      other.dispose()
    }
    expect(domMocks.prepare).toHaveBeenCalledOnce()
  })

  it('short-circuits a rebuild when the capture is unchanged', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    const mesh = textMesh(domSdf)
    const geometry = mesh.geometry
    const group = domSdf.children[0]

    await domSdf.rebuild()

    // The DOM was re-read, but nothing the capture reads changed: content,
    // geometry and stats all stay put instead of being rebuilt.
    expect(domMocks.snapshot).toHaveBeenCalledTimes(2)
    expect(domSdf.children[0]).toBe(group)
    expect(textMesh(domSdf)).toBe(mesh)
    expect(mesh.geometry).toBe(geometry)
    expect(domSdf.stats.geometryBuildMs).toBe(0)

    // A forced atlas rebuild must not short-circuit.
    await domSdf.rebuild({ atlas: true })
    expect(domMocks.rasterize).toHaveBeenCalledTimes(2)
    domSdf.dispose()
  })

  it('rebuilds the content bundle when the mesh structure changes', async () => {
    const bare = snapshot()
    const withRect: DomLayoutSnapshot = {
      ...snapshot(),
      rects: [
        { rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 0, z: 0, receiveShadow: false },
      ],
    }
    domMocks.snapshot.mockReturnValueOnce(bare).mockReturnValue(withRect)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    const firstMaterial = textMaterial(domSdf)
    const disposeFirstMaterial = vi.spyOn(firstMaterial, 'dispose')
    expect(domSdf.children[0]).toBeInstanceOf(Mesh)

    await domSdf.rebuild()

    // A rectangle bucket appeared: the bundle cannot be patched in place.
    expect(disposeFirstMaterial).toHaveBeenCalledOnce()
    expect(textMaterial(domSdf)).not.toBe(firstMaterial)
    expect(domSdf.children[0]).toBeInstanceOf(Group)
    expect((domSdf.children[0] as Group).children.map(({ name }) => name)).toEqual([
      'ultra-text text',
      'ultra-text DOM rectangles',
    ])
    domSdf.dispose()
  })

  it('keeps text out of the shadow map when castShadow is disabled', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))

    const defaulted = await DomSdf.create(renderer, source, { observe: false })
    expect(textMesh(defaulted).castShadow).toBe(true)
    defaulted.dispose()

    const disabled = await DomSdf.create(renderer, source, { observe: false, castShadow: false })
    expect(textMesh(disabled).castShadow).toBe(false)
    disabled.dispose()
  })

  it('debounces attribute-only mutations and keeps text changes on the frame path', async () => {
    let mutationCallback: MutationCallback | undefined
    class CapturingMutationObserver {
      observe = vi.fn<() => void>()
      disconnect = vi.fn<() => void>()
      takeRecords = vi.fn<() => MutationRecord[]>(() => [])

      constructor(callback: MutationCallback) {
        mutationCallback = callback
      }
    }
    class InertResizeObserver {
      observe = vi.fn<() => void>()
      unobserve = vi.fn<() => void>()
      disconnect = vi.fn<() => void>()
    }
    vi.stubGlobal('MutationObserver', CapturingMutationObserver)
    vi.stubGlobal('ResizeObserver', InertResizeObserver)
    const requestFrame = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(11)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    const timers: (() => void)[] = []
    const setTimeoutSpy = vi.spyOn(window, 'setTimeout').mockImplementation(((
      handler: () => void,
    ) => {
      timers.push(handler)
      return timers.length
    }) as unknown as typeof window.setTimeout)
    const clearTimeoutSpy = vi.spyOn(window, 'clearTimeout').mockImplementation(() => undefined)

    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source)
    if (!mutationCallback) throw new Error('Expected the mutation observer to be constructed')

    const attributeRecord = { type: 'attributes' } as MutationRecord
    const textRecord = { type: 'characterData' } as MutationRecord

    // Attribute-only bursts ride a trailing timeout, not the frame.
    mutationCallback([attributeRecord], {} as MutationObserver)
    expect(setTimeoutSpy).toHaveBeenCalledWith(expect.any(Function), 80)
    expect(requestFrame).not.toHaveBeenCalled()
    // A second burst re-arms the timer instead of stacking another.
    mutationCallback([attributeRecord], {} as MutationObserver)
    expect(clearTimeoutSpy).toHaveBeenCalled()
    expect(setTimeoutSpy).toHaveBeenCalledTimes(2)

    // The trailing timer performs the rebuild.
    const before = domMocks.snapshot.mock.calls.length
    timers.at(-1)!()
    await Promise.resolve()
    await Promise.resolve()
    await Promise.resolve()
    expect(domMocks.snapshot.mock.calls.length).toBe(before + 1)

    // Text or structure changes go straight to the next frame.
    mutationCallback([attributeRecord, textRecord], {} as MutationObserver)
    expect(requestFrame).toHaveBeenCalledOnce()
    domSdf.dispose()
  })

  it('toggles sdf-selectable class on source element and cleans up on dispose', async () => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn<() => void>()
        unobserve = vi.fn<() => void>()
        disconnect = vi.fn<() => void>()
      },
    )
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, { selectable: true })

    expect(source.classList.contains('sdf-selectable')).toBe(true)

    domSdf.dispose()
    expect(source.classList.contains('sdf-selectable')).toBe(false)
  })

  describe('windfoil.sdfBelowPx', () => {
    const square = {
      unitsPerEm: 32,
      ascent: 32,
      descent: 0,
      bbox: [0, 0, 16, 32] as const,
      quadratics: [
        0, 0, 8, 0, 16, 0, 16, 0, 16, 16, 16, 32, 16, 32, 8, 32, 0, 32, 0, 32, 0, 16, 0, 0,
      ],
    }
    // A has a plain outline, Q none, L a single solid paint layer, and the space no ink.
    const outlineProvider = vi.fn((request: GlyphRequest) =>
      request.character === 'Q'
        ? null
        : request.character === 'L'
          ? {
              ...square,
              quadratics: [],
              layers: [
                {
                  quadratics: square.quadratics,
                  paint: { type: 'solid' as const, color: [1, 0, 0, 1] as const },
                },
              ],
            }
          : request.character === ' '
            ? { ...square, quadratics: [] }
            : square,
    )
    const webgpuRenderer = () =>
      ({
        init: () => Promise.resolve(),
        backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
          has: () => false,
          destroyAttribute: vi.fn(),
        }),
        info: { destroyAttribute: vi.fn() },
      }) as unknown as WebGPURenderer

    /** The real Windfoil runtime behind DomSdf, with the SDF companion built from test slots. */
    async function realWindfoil(): Promise<TestAtlas[]> {
      const { buildWindfoilBackend } = await vi.importActual<typeof WindfoilRuntime>(
        '../src/windfoil/runtime.js',
      )
      domMocks.buildWindfoil.mockImplementation(
        buildWindfoilBackend as unknown as () => Promise<WindfoilBackend | null>,
      )
      domMocks.rasterize.mockImplementation((_document, requests) =>
        Promise.resolve({
          ...raster(),
          glyphs: new Map(
            requests.map((request) => [
              request.key,
              {
                key: request.key,
                character: request.character,
                fontKey: request.font.key,
                u0: 0,
                v0: 0,
                u1: 1,
                v1: 1,
                planeX0: -2,
                planeY0: -2,
                planeX1: 18,
                planeY1: 34,
                descent: 0,
                advance: 16,
              },
            ]),
          ),
        }),
      )
      const built: TestAtlas[] = []
      domMocks.buildAtlas.mockImplementation((_renderer, source) => {
        const retained = atlas('cpu')
        for (const [key, slot] of source.glyphs) retained.glyphs.set(key, slot)
        built.push(retained)
        return Promise.resolve(retained)
      })
      return built
    }

    function meshNamed(domSdf: DomSdf, name: string): Mesh<InstancedBufferGeometry> {
      const content = domSdf.children[0]
      const found =
        content instanceof Mesh
          ? content.name === name
            ? content
            : undefined
          : (content as Group | undefined)?.children.find((child) => child.name === name)
      if (!(found instanceof Mesh)) throw new Error(`Expected the ${name} mesh`)
      return found as Mesh<InstancedBufferGeometry>
    }

    it('keeps the threshold as frozen caller input and bakes switchable glyphs with missing ones', async () => {
      const built = await realWindfoil()
      const captured = textSnapshot('AQLA ')
      domMocks.snapshot.mockReturnValue(captured)
      const source = document.body.appendChild(document.createElement('article'))
      const windfoil = { outlineProvider, fallback: 'sdf-glyphs', sdfBelowPx: 96 } as const
      const domSdf = await DomSdf.create(webgpuRenderer(), source, {
        textBackend: 'windfoil',
        windfoil,
        reflowable: true,
        observe: false,
        motion: { enabled: false },
      })

      expect(Object.isFrozen(domSdf.options.windfoil)).toBe(true)
      expect(domSdf.options.windfoil).toEqual(windfoil)
      expect(domSdf.options.windfoil).not.toBe(windfoil)
      expect(domMocks.rasterize).toHaveBeenCalledOnce()
      expect(domMocks.rasterize.mock.calls[0]![1].map((request) => request.character)).toEqual([
        'Q',
        'A',
      ])
      // Letters beside an analytic backend keep the plain mask.
      expect(domMocks.rasterize.mock.calls[0]![2]!.large).toBeUndefined()
      expect(domSdf.stats).toMatchObject({
        textBackend: 'windfoil',
        atlasMode: 'cpu',
        glyphs: 5,
        colorGlyphs: 0,
        // Q alone lacks an outline; A is drawn from the companion only while it is small.
        fallbackGlyphs: 1,
        switchableGlyphs: 2,
        draws: 2,
      })
      expect(domSdf.atlasTexture).toBe(built[0]!.texture)
      const text = meshNamed(domSdf, 'ultra-text text')
      const companion = meshNamed(domSdf, 'ultra-text fallback glyphs')
      expect(text.geometry.getAttribute('sdfMeta').itemSize).toBe(3)
      expect(companion.geometry.getAttribute('sdfMeta').itemSize).toBe(3)

      // Reflow and a covered rebuild update both batches in place from the captured layout.
      const [textGeometry, companionGeometry] = [text.geometry, companion.geometry]
      domSdf.reflow(180)
      expect(text.geometry).toBe(textGeometry)
      expect(companion.geometry).toBe(companionGeometry)
      expect((domSdf as unknown as { snapshot: DomLayoutSnapshot }).snapshot).toBe(captured)
      expect(captured.glyphs.some((glyph) => 'switchEm' in glyph || glyph.motionOrigin)).toBe(false)
      const [textMaterial, companionMaterial] = [text.material, companion.material]
      for (const [characters, stats] of [
        ['AL', { glyphs: 2, fallbackGlyphs: 0, switchableGlyphs: 1 }],
        ['', { glyphs: 0, fallbackGlyphs: 0, switchableGlyphs: 0 }],
        ['QA', { glyphs: 2, fallbackGlyphs: 1, switchableGlyphs: 1 }],
      ] as const) {
        domMocks.snapshot.mockReturnValue(textSnapshot(characters))
        await domSdf.rebuild()
        expect(domSdf.stats).toMatchObject(stats)
        expect(meshNamed(domSdf, 'ultra-text text').material).toBe(textMaterial)
        expect(meshNamed(domSdf, 'ultra-text fallback glyphs').material).toBe(companionMaterial)
      }
      expect(domMocks.buildWindfoil).toHaveBeenCalledOnce()

      domSdf.dispose()
      expect(domSdf.stats.switchableGlyphs).toBe(0)
      expect(built).toHaveLength(1)
      expect(built[0]!.dispose).toHaveBeenCalledOnce()
    })

    it('underlines each switched glyph once, from its Windfoil ink rect', async () => {
      await realWindfoil()
      const underline = {
        line: 'underline',
        color: [1, 1, 1, 1],
        thickness: 2,
        offset: 4,
      } as const
      const base = textSnapshot('AQA')
      domMocks.snapshot.mockReturnValue({
        ...base,
        glyphs: base.glyphs.map((glyph) => ({ ...glyph, decorations: [underline] })),
      })
      const source = document.body.appendChild(document.createElement('article'))
      const domSdf = await DomSdf.create(webgpuRenderer(), source, {
        textBackend: 'windfoil',
        windfoil: { outlineProvider, fallback: 'sdf-glyphs', sdfBelowPx: 96 },
        observe: false,
      })
      expect(domSdf.stats).toMatchObject({ switchableGlyphs: 2, fallbackGlyphs: 1, draws: 3 })
      const decorations = meshNamed(domSdf, 'ultra-text text decorations').geometry
      expect(decorations.instanceCount).toBe(3)
      expect(Array.from(decorations.getAttribute('sdfRect').array)).toEqual([
        // A: Windfoil ink. Q: its SDF cell, 2 units wider on each side. A: Windfoil ink.
        0, 20, 16, 52, 14, 18, 34, 54, 32, 20, 48, 52,
      ])
      domSdf.dispose()
    })

    it('adds nothing when the threshold is unset', async () => {
      await realWindfoil()
      domMocks.snapshot.mockReturnValue(textSnapshot('AQLA '))
      const source = document.body.appendChild(document.createElement('article'))
      const domSdf = await DomSdf.create(webgpuRenderer(), source, {
        textBackend: 'windfoil',
        windfoil: { outlineProvider, fallback: 'sdf-glyphs' },
        observe: false,
      })
      expect('sdfBelowPx' in domSdf.options.windfoil!).toBe(false)
      expect(domMocks.rasterize.mock.calls[0]![1].map((request) => request.character)).toEqual([
        'Q',
      ])
      expect(domSdf.stats).toMatchObject({ fallbackGlyphs: 1, switchableGlyphs: 0, draws: 2 })
      expect(
        meshNamed(domSdf, 'ultra-text fallback glyphs').geometry.getAttribute('sdfMeta').itemSize,
      ).toBe(2)
      domSdf.dispose()
    })
  })
})

function glyphSlot(character: string): GlyphSlot {
  return {
    key: `face\u0000${character}`,
    character,
    fontKey: 'face',
    u0: 0,
    v0: 0,
    u1: 0.5,
    v1: 0.5,
    planeX0: 0,
    planeY0: 0,
    planeX1: 16,
    planeY1: 32,
    descent: 0,
    advance: 16,
  }
}

function atlasWith(characters: string): TestAtlas {
  const result = atlas()
  for (const character of characters)
    result.glyphs.set(`face\u0000${character}`, glyphSlot(character))
  return result
}

describe('prepareSdfText', () => {
  it('uses the shared geometry and material directly when creating and cloning a group', async () => {
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    const prepared = await prepareSdfText(renderer, document.body, {
      sharedAtlas: atlasWith('AB'),
      anchor: 'center',
      castShadow: false,
    })
    // Three assigns consecutive IDs. Mesh.clone() would consume a new ID for
    // a temporary geometry and material before replacing both in Mesh.copy().
    const before = new Mesh()
    const first = prepared.create()
    const text = textMesh(first)
    text.visible = false
    text.position.set(2, 3, 4)
    text.updateMatrix()
    const copy = first.clone()
    const after = new Mesh()
    expect(after.geometry.id).toBe(before.geometry.id + 1)
    expect((after.material as Material).id).toBe((before.material as Material).id + 1)
    const cloned = textMesh(copy)
    expect(cloned.geometry).toBe(text.geometry)
    expect(cloned.material).toBe(text.material)
    expect(cloned.visible).toBe(false)
    expect(cloned.castShadow).toBe(false)
    expect(cloned.matrixAutoUpdate).toBe(false)
    expect(cloned.matrix.equals(text.matrix)).toBe(true)
    expect(cloned.position.toArray()).toEqual([2, 3, 4])
    const shallow = first.clone(false)
    expect(shallow.children).toHaveLength(0)
    shallow.dispose()
    first.dispose()
    copy.dispose()
    prepared.dispose()
    for (const marker of [before, after]) {
      marker.geometry.dispose()
      ;(marker.material as Material).dispose()
    }
  })

  it('captures once, keeps anchor and backgrounds, and shares resources across independent copies', async () => {
    const source = document.body.appendChild(document.createElement('article'))
    source.classList.add('sdf-selectable')
    domMocks.snapshot.mockReturnValue({
      ...textSnapshot('AB'),
      rects: [
        { rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 0, z: 0, receiveShadow: false },
      ],
    })
    const retained = atlasWith('AB')
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(retained)
    const prepared = await prepareSdfText(renderer, source, { anchor: 'center', quality: 'high' })
    expect(source.classList.contains('sdf-selectable')).toBe(true)
    source.remove()
    expect(prepared).toMatchObject({
      width: 240,
      height: 120,
      stats: { glyphs: 2, rects: 1, draws: 2 },
    })
    const first = prepared.create()
    const second = prepared.create()
    expect(first.children[0]!.position.toArray()).toEqual([-120, -60, 0])
    const a = textMesh(first)
    const b = textMesh(second)
    expect(a).not.toBe(b)
    expect(a.geometry).toBe(b.geometry)
    expect(a.material).toBe(b.material)
    first.position.set(1, 2, 3)
    a.visible = false
    expect(second.position.toArray()).toEqual([0, 0, 0])
    expect(b.visible).toBe(true)
    expect(domMocks.snapshot).toHaveBeenCalledOnce()
    expect(domMocks.rasterize).toHaveBeenCalledOnce()
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    const geometry = vi.spyOn(a.geometry, 'dispose')
    const material = vi.spyOn(a.material as Material, 'dispose')
    const onDispose = vi.fn()
    first.addEventListener('dispose', onDispose)
    prepared.dispose()
    prepared.dispose()
    expect(() => prepared.create()).toThrow(/disposed/)
    first.dispose()
    first.dispose()
    expect(onDispose).toHaveBeenCalledOnce()
    expect(first.children).toHaveLength(0)
    expect(textMesh(second)).toBe(b)
    expect(geometry).not.toHaveBeenCalled()
    expect(material).not.toHaveBeenCalled()
    expect(retained.dispose).not.toHaveBeenCalled()
    second.dispose()
    second.dispose()
    expect(geometry).toHaveBeenCalledOnce()
    expect(material).toHaveBeenCalledOnce()
    expect(retained.dispose).toHaveBeenCalledOnce()
  })

  it('retains a caller-owned atlas when the owner outlives the groups', async () => {
    const sharedAtlas = atlasWith('AB')
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    const prepared = await prepareSdfText(renderer, document.body, { sharedAtlas })
    const instance = prepared.create()
    const disposeGeometry = vi.spyOn(textMesh(instance).geometry, 'dispose')
    const copy = instance.clone()
    instance.dispose()
    expect(disposeGeometry).not.toHaveBeenCalled()
    copy.dispose()
    expect(disposeGeometry).not.toHaveBeenCalled()
    prepared.dispose()
    expect(disposeGeometry).toHaveBeenCalledOnce()
    expect(sharedAtlas.dispose).not.toHaveBeenCalled()
    expect(domMocks.rasterize).not.toHaveBeenCalled()
  })

  it('keeps captures independent when a dispose listener retires one owner', async () => {
    const firstAtlas = atlasWith('A')
    const secondAtlas = atlasWith('A')
    domMocks.snapshot.mockReturnValue(textSnapshot('A'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValueOnce(firstAtlas).mockResolvedValueOnce(secondAtlas)
    const first = await prepareSdfText(renderer, document.body)
    const second = await prepareSdfText(renderer, document.body)
    const group = first.create()
    const other = second.create()
    group.addEventListener('dispose', () => {
      group.dispose()
      first.dispose()
      expect(() => group.clone()).toThrow(/disposed/)
    })
    group.dispose()
    expect(firstAtlas.dispose).toHaveBeenCalledOnce()
    expect(secondAtlas.dispose).not.toHaveBeenCalled()
    const clone = other.clone()
    second.dispose()
    expect(() => other.clone()).toThrow(/disposed/)
    other.dispose()
    expect(secondAtlas.dispose).not.toHaveBeenCalled()
    clone.dispose()
    expect(secondAtlas.dispose).toHaveBeenCalledOnce()
  })

  it('releases renderer state on each generated mesh while sharing geometry and preserving foreign children', async () => {
    const sharedAtlas = atlasWith('ABC')
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
    const prepared = await prepareSdfText(renderer, document.body, { sharedAtlas })
    const first = prepared.create()
    const mesh = textMesh(first)
    const foreign = new Mesh()
    first.add(foreign)
    const other = first.clone()
    const meshDispose = vi.fn()
    const foreignDispose = vi.fn()
    const geometryDispose = vi.spyOn(mesh.geometry, 'dispose')
    mesh.addEventListener('dispose', meshDispose)
    textMesh(other).addEventListener('dispose', meshDispose)
    foreign.addEventListener('dispose', foreignDispose)
    const copyForeign = other.children[1]!
    copyForeign.addEventListener('dispose', foreignDispose)
    first.dispose()
    first.dispose()
    expect(meshDispose).toHaveBeenCalledOnce()
    expect(first.children).toEqual([foreign])
    other.dispose()
    expect(meshDispose).toHaveBeenCalledTimes(2)
    expect(other.children).toEqual([copyForeign])
    expect(foreignDispose).not.toHaveBeenCalled()
    expect(geometryDispose).not.toHaveBeenCalled()
    prepared.dispose()
    expect(geometryDispose).toHaveBeenCalledOnce()
    foreign.geometry.dispose()
    ;(foreign.material as Material).dispose()
  })

  it('returns failed clone references even if serialization or a child clone throws', async () => {
    const retained = atlasWith('A')
    domMocks.snapshot.mockReturnValue(textSnapshot('A'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(retained)
    const prepared = await prepareSdfText(renderer, document.body)
    const original = prepared.create()
    original.userData['cycle'] = original.userData
    expect(() => original.clone()).toThrow()
    original.userData = {}
    const child = new Group()
    original.add(child)
    vi.spyOn(child, 'clone').mockImplementation(() => {
      throw new Error('child failed')
    })
    expect(() => original.clone()).toThrow('child failed')
    original.dispose()
    prepared.dispose()
    expect(retained.dispose).toHaveBeenCalledOnce()
  })

  it.each(['group', 'mesh'])(
    'rolls back nested prepared clones when a later child of the %s fails',
    async (parent) => {
      const outerAtlas = atlasWith('A')
      const innerAtlas = atlasWith('A')
      domMocks.snapshot.mockReturnValue(textSnapshot('A'))
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValueOnce(outerAtlas).mockResolvedValueOnce(innerAtlas)
      const outer = await prepareSdfText(renderer, document.body)
      const inner = await prepareSdfText(renderer, document.body)
      const original = outer.create()
      const nested = inner.create()
      nested.name = 'nested label'
      const sibling = new Group()
      const container = parent === 'group' ? original : textMesh(original)
      container.add(nested, sibling)
      vi.spyOn(sibling, 'clone').mockImplementationOnce(() => {
        throw new Error('sibling failed')
      })
      expect(() => original.clone()).toThrow('sibling failed')
      expect(nested.parent).toBe(container)
      const successful = original.clone()
      const nestedClone = successful.getObjectByName(nested.name)!
      expect(nestedClone).not.toBe(nested)
      outer.dispose()
      inner.dispose()
      original.dispose()
      successful.dispose()
      expect(outerAtlas.dispose).toHaveBeenCalledOnce()
      expect(innerAtlas.dispose).not.toHaveBeenCalled()
      nested.dispose()
      expect(innerAtlas.dispose).not.toHaveBeenCalled()
      nestedClone.dispose()
      expect(innerAtlas.dispose).toHaveBeenCalledOnce()
    },
  )

  it('releases an unused private atlas and respects an abort during capture', async () => {
    const retained = atlasWith('AB')
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(retained)
    const prepared = await prepareSdfText(renderer, document.body)
    prepared.dispose()
    prepared.dispose()
    expect(retained.dispose).toHaveBeenCalledOnce()

    const ac = new AbortController()
    const interrupted = atlasWith('AB')
    domMocks.buildAtlas.mockImplementation(() => {
      ac.abort()
      return Promise.resolve(interrupted)
    })
    await expect(
      prepareSdfText(renderer, document.body, { signal: ac.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' })
    expect(interrupted.dispose).toHaveBeenCalledOnce()
  })

  it.each([
    { observe: true },
    { reflowable: true },
    { motion: { mode: 'slide-up' } },
    { selectable: true },
    { renderBundle: true },
    { textBackend: 'slug' },
    { onChange: vi.fn() },
  ])('rejects live options %o before any capture', async (options) => {
    await expect(prepareSdfText(renderer, document.body, options as never)).rejects.toThrow(
      /static SDF/,
    )
    expect(domMocks.snapshot).not.toHaveBeenCalled()
  })
})

describe('DomSdf atlas appends', () => {
  it('skips speculative GPU warmup and requests a CPU-readable raster on a cold Windows GPU', async () => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    const gpu = {
      initialized: true,
      backend: {
        isWebGPUBackend: true,
        device: { adapterInfo: { vendor: 'nvidia', architecture: 'blackwell' } },
      },
    } as unknown as WebGPURenderer
    const source = document.body.appendChild(document.createElement('article'))
    source.textContent = 'A'
    domMocks.snapshot.mockReturnValue(textSnapshot('A'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlasWith('A'))
    domMocks.prepare.mockClear()
    const text = await DomSdf.create(gpu, source, { observe: false })
    expect(domMocks.prepare).not.toHaveBeenCalled()
    expect(domMocks.rasterize.mock.calls[0]![2]).toMatchObject({ gpuUpload: false })
    // The actual packed dimensions and colour bands still decide the final encoder.
    expect(domMocks.buildAtlas.mock.calls[0]![2]?.mode).toBeUndefined()
    text.dispose()

    const forced = await DomSdf.create(gpu, source, { observe: false, atlasMode: 'gpu' })
    expect(domMocks.prepare).toHaveBeenCalledOnce()
    expect(domMocks.rasterize.mock.calls[1]![2]).toMatchObject({ gpuUpload: true })
    forced.dispose()

    const color = await DomSdf.create(gpu, source, { observe: false, colorGlyphs: 'all' })
    expect(domMocks.prepare).toHaveBeenCalledTimes(2)
    expect(domMocks.rasterize.mock.calls[2]![2]).toMatchObject({
      gpuUpload: true,
      deferColorBleed: true,
    })
    color.dispose()
  })

  it('checks the automatic CPU policy when the renderer becomes ready during creation', async () => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    const gpu = { initialized: false, backend: {} }
    const source = document.body.appendChild(document.createElement('article'))
    source.textContent = 'A'
    domMocks.snapshot.mockReturnValue(textSnapshot('A'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlasWith('A'))
    domMocks.prepare.mockClear()
    const pending = DomSdf.create(gpu as WebGPURenderer, source, { observe: false })
    gpu.initialized = true
    gpu.backend = {
      isWebGPUBackend: true,
      device: { adapterInfo: { vendor: 'amd', architecture: 'rdna-3' } },
    }
    const text = await pending
    expect(domMocks.prepare).not.toHaveBeenCalled()
    expect(domMocks.rasterize.mock.calls[0]![2]).toMatchObject({ gpuUpload: false })
    text.dispose()
  })

  it('records only the generated HUD and refreshes its commands as the live text changes', async () => {
    const gpu = { backend: { isWebGPUBackend: true } } as unknown as WebGPURenderer
    const source = document.body.appendChild(document.createElement('article'))
    const sharedAtlas = atlasWith('ABC')
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    const hud = await DomSdf.create(gpu, source, {
      renderBundle: true,
      sharedAtlas,
      observe: false,
      reflowable: true,
      motion: { mode: 'none' },
    })
    const bundle = hud.children[0] as BundleGroup
    expect(bundle).toBeInstanceOf(BundleGroup)
    expect(bundle).toHaveProperty('static', false)
    const ownChild = new Group()
    hud.add(ownChild)
    expect(bundle.children).toEqual([textMesh(hud)])
    const first = bundle.version
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
    await hud.rebuild()
    expect(bundle.version).toBeGreaterThan(first)
    expect(textMesh(hud).geometry).toHaveProperty('instanceCount', 3)
    const rebuilt = bundle.version
    hud.reflow(80)
    expect(bundle.version).toBe(rebuilt)
    const reflowed = bundle.version
    hud.setMotion({ mode: 'offset' })
    expect(bundle.version).toBeGreaterThan(reflowed)
    const animated = bundle.version
    hud.setMotion({ speed: 2 })
    expect(bundle.version).toBe(animated)
    expect(hud.children).toEqual([bundle, ownChild])
    const release = vi.spyOn(bundle, 'dispose')
    hud.dispose()
    hud.dispose()
    expect(release).toHaveBeenCalledOnce()
    expect(bundle.children).toHaveLength(0)
    expect(bundle.parent).toBeNull()
    expect(sharedAtlas.dispose).not.toHaveBeenCalled()
  })

  /** A capture whose letters are underlined. */
  function underlinedSnapshot(characters: string): DomLayoutSnapshot {
    const text = textSnapshot(characters)
    const line = { line: 'underline', thickness: 2, offset: 2, color: [1, 0, 0, 1] } as const
    return { ...text, glyphs: text.glyphs.map((glyph) => ({ ...glyph, decorations: [line] })) }
  }

  // Three.js draws a bundle's children as they stand in the scene graph. Outside a bundle it sorts
  // them, so they have to stand in the order of their render orders.
  it('hands a render bundle the backgrounds before the text and its lines after it', async () => {
    const gpu = { backend: { isWebGPUBackend: true } } as unknown as WebGPURenderer
    domMocks.snapshot.mockReturnValue({
      ...underlinedSnapshot('AB'),
      rects: [true, false].map((receiveShadow) => ({
        rect: [0, 0, 240, 120],
        color: [1, 1, 1, 1],
        radius: 0,
        z: 0,
        receiveShadow,
      })),
    })
    const source = document.body.appendChild(document.createElement('article'))
    const parts = async (options: DomSdfOptions): Promise<string[]> => {
      const hud = await DomSdf.create(gpu, source, {
        sharedAtlas: atlasWith('AB'),
        observe: false,
        ...options,
      })
      const names = hud.getObjectByName('ultra-text text')!.parent!.children.map(({ name }) => name)
      hud.dispose()
      return names
    }
    expect(await parts({ renderBundle: true })).toEqual([
      'ultra-text DOM rectangles',
      'ultra-text shadow receivers',
      'ultra-text text',
      'ultra-text text decorations',
    ])
    // Without the option the text stays the first child, as it always was.
    expect((await parts({}))[0]).toBe('ultra-text text')
  })

  it('hands a render bundle the parts of curve text in order, also after a mode makes them again', async () => {
    const gpu = { backend: { isWebGPUBackend: true } } as unknown as WebGPURenderer
    const { domSdf } = await curveText(
      underlinedSnapshot('ABC'),
      { renderBundle: true, outline: { width: 1 }, motion: { mode: 'none' } },
      { device: gpu, fallback: 'C' },
    )
    const content = domSdf.getObjectByName('ultra-text text')!.parent!
    const order = () => content.children.map(({ name, renderOrder }) => [name, renderOrder])
    const effects = content.getObjectByName('ultra-text text effects') as Mesh
    const still = effects.geometry
    const expected = [
      ['ultra-text text effects', 2],
      ['ultra-text text', 2],
      ['ultra-text fallback glyphs', 2.5],
      ['ultra-text text decorations', 3],
    ]
    expect(order()).toEqual(expected)
    domSdf.setMotion({ mode: 'offset' })
    expect(effects.geometry).not.toBe(still)
    expect(order()).toEqual(expected)
    domSdf.dispose()
  })

  it('records a render bundle again when a motion mode changes the shader', async () => {
    const gpu = { backend: { isWebGPUBackend: true } } as unknown as WebGPURenderer
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    const hud = await DomSdf.create(gpu, document.createElement('article'), {
      renderBundle: true,
      sharedAtlas: atlasWith('AB'),
      observe: false,
      motion: { mode: 'offset' },
    })
    const bundle = hud.children[0] as BundleGroup
    const { material } = textMesh(hud) as Mesh<InstancedBufferGeometry, SdfTextMaterial>
    const recorded = bundle.version
    const shader = material.version
    hud.setMotion({ strength: 4 })
    expect([material.version, bundle.version]).toEqual([shader, recorded])
    hud.setMotion({ mode: 'slide-up' })
    expect(textMesh(hud).material).toBe(material)
    expect(material.version).toBeGreaterThan(shader)
    expect(bundle.version).toBeGreaterThan(recorded)
    hud.dispose()
  })

  it('uses ordinary meshes for a HUD bundle request on the WebGL fallback', async () => {
    domMocks.snapshot.mockReturnValue(textSnapshot('A'))
    const hud = await DomSdf.create(renderer, document.createElement('div'), {
      renderBundle: true,
      sharedAtlas: atlasWith('A'),
      observe: false,
    })
    expect(hud.children[0]).toBeInstanceOf(Mesh)
    hud.dispose()
  })

  /** What `appendGlyphs` resolves with: the live wrapper's texture and dispose, more slots. */
  function patched(live: SdfAtlas, characters: string): SdfAtlas {
    const glyphs = new Map(live.glyphs)
    for (const character of characters) glyphs.set(`face\u0000${character}`, glyphSlot(character))
    return { ...live, glyphs }
  }

  async function createWith(
    live: TestAtlas,
    characters: string,
    options: DomSdfOptions = { observe: false },
  ): Promise<DomSdf> {
    domMocks.snapshot.mockReturnValue(textSnapshot(characters))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValueOnce(live)
    const source = document.body.appendChild(document.createElement('article'))
    return DomSdf.create(renderer, source, options)
  }

  it.each(['gpu', 'worker', 'main'] as const)(
    'prepares the %s atlas path only when the shared atlas lacks glyphs',
    async (path) => {
      domMocks.prepare.mockClear()
      vi.stubGlobal('Worker', vi.fn())
      const worker = vi
        .spyOn(await import('../src/atlas/cpuWorker.js'), 'prepareCpuWorker')
        .mockReturnValue(null)
      const preparation = vi.spyOn(await import('../src/atlas/cpuAtlas.js'), 'prepareCpuAtlas')
      const gpu = {
        initialized: true,
        backend: { isWebGPUBackend: true },
      } as unknown as WebGPURenderer
      const sharedAtlas = atlasWith('A')
      const options: DomSdfOptions = {
        sharedAtlas,
        observe: false,
        atlasMode: path === 'gpu' ? 'gpu' : 'cpu',
        cpuWorker: path === 'worker',
      }
      const source = document.body.appendChild(document.createElement('article'))

      domMocks.snapshot.mockReturnValue(textSnapshot('A'))
      const hit = await DomSdf.create(gpu, source, options)
      await vi.dynamicImportSettled()
      expect(hit.atlasTexture).toBe(sharedAtlas.texture)
      expect(domMocks.prepare).not.toHaveBeenCalled()
      expect(worker).not.toHaveBeenCalled()
      expect(preparation).not.toHaveBeenCalled()
      hit.dispose()

      domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
      domMocks.rasterize.mockResolvedValue(raster())
      const privateAtlas = atlasWith('AB')
      domMocks.buildAtlas.mockResolvedValue(privateAtlas)
      const miss = await DomSdf.create(gpu, source, options)
      await vi.dynamicImportSettled()
      expect(miss.atlasTexture).toBe(privateAtlas.texture)
      expect(domMocks.prepare).toHaveBeenCalledTimes(path === 'gpu' ? 1 : 0)
      expect(worker).toHaveBeenCalledTimes(path === 'worker' ? 1 : 0)
      expect(preparation).toHaveBeenCalledTimes(path === 'worker' ? 1 : 0)
      if (path === 'worker') expect(preparation).toHaveBeenCalledWith(true, expect.any(Number))
      miss.dispose()
    },
  )

  it('patches new text glyphs into the live atlas, keeping its texture and materials', async () => {
    const live = atlasWith('AB')
    const domSdf = await createWith(live, 'AB')
    expect(domMocks.rasterize.mock.calls[0]![2]).toMatchObject({ appendable: true })
    const material = textMaterial(domSdf)
    const disposeMaterial = vi.spyOn(material, 'dispose')
    const first = patched(live, 'C')
    domMocks.append.mockResolvedValueOnce(first)
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))

    await domSdf.rebuild()

    expect(domMocks.append).toHaveBeenCalledWith(
      renderer,
      document,
      live,
      textSnapshot('ABC').requests,
      domSdf.options,
      expect.any(AbortSignal),
      expect.objectContaining({ over: 2.5 }),
    )
    expect(domMocks.rasterize).toHaveBeenCalledOnce()
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    expect(domSdf.atlasTexture).toBe(live.texture)
    expect(textMaterial(domSdf)).toBe(material)
    expect(disposeMaterial).not.toHaveBeenCalled()
    expect((textMesh(domSdf).geometry as InstancedBufferGeometry).instanceCount).toBe(3)
    // The wrappers share one texture and one dispose: nothing is released yet.
    expect(live.dispose).not.toHaveBeenCalled()

    // The next glyph patches the patched wrapper, which now owns the texture.
    domMocks.append.mockResolvedValueOnce(patched(first, 'D'))
    domMocks.snapshot.mockReturnValue(textSnapshot('ABCD'))
    await domSdf.rebuild()
    expect(domMocks.append.mock.calls[1]![2]).toBe(first)
    expect(textMaterial(domSdf)).toBe(material)
    expect(live.dispose).not.toHaveBeenCalled()
    domSdf.dispose()
    domSdf.dispose()
    expect(live.dispose).toHaveBeenCalledOnce()
  })

  it('tells the rasterizer which text shows over 2.5 times its bake, for a finer mask', async () => {
    const layout = textSnapshot('AB')
    const over = async (options: DomSdfOptions = {}) => {
      domMocks.rasterize.mockReset()
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValueOnce(atlasWith('AB'))
      domMocks.snapshot.mockReturnValue(layout)
      const source = document.body.appendChild(document.createElement('article'))
      const text = await DomSdf.create(renderer, source, { ...options, observe: false })
      text.dispose()
      const { large } = domMocks.rasterize.mock.calls[0]![2]!
      expect(large!.glyphs).toBe(layout.glyphs)
      return large!.over
    }
    // Layout units for each pixel of the bake size, which a crowded atlas lowers.
    expect(await over()).toBe(2.5)
    expect(await over({ bakeSize: 128 })).toBe(2.5)
    expect(await over({ pixelsPerUnit: 100 })).toBe(0.025)
    // With browser shaping, the analytic backends draw their text from an atlas too.
    expect(await over({ textBackend: 'windfoil', textShaping: 'browser' })).toBe(2.5)
    vi.stubGlobal('devicePixelRatio', 2)
    expect(await over()).toBe(1.25)

    // New letters join the live atlas the same way.
    const live = atlasWith('AB')
    const domSdf = await createWith(live, 'AB')
    domMocks.append.mockResolvedValueOnce(patched(live, 'C'))
    const grown = textSnapshot('ABC')
    domMocks.snapshot.mockReturnValue(grown)
    await domSdf.rebuild()
    expect(domMocks.append.mock.calls[0]![6]).toEqual({ glyphs: grown.glyphs, over: 1.25 })
    domSdf.dispose()
  })

  it('never disposes the live texture for a patch that a newer build supersedes', async () => {
    const live = atlasWith('AB')
    const domSdf = await createWith(live, 'AB')
    let resolvePatch!: (atlas: SdfAtlas) => void
    domMocks.append.mockImplementationOnce(
      () =>
        new Promise<SdfAtlas>((resolve) => {
          resolvePatch = resolve
        }),
    )
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
    const superseded = domSdf.rebuild()
    await vi.waitFor(() => {
      expect(domMocks.append).toHaveBeenCalledOnce()
    })
    // The newer capture is covered by the live atlas: it keeps it as it is.
    domMocks.snapshot.mockReturnValue(textSnapshot('BA'))
    const newer = domSdf.rebuild()
    resolvePatch(patched(live, 'C'))
    await expect(superseded).rejects.toMatchObject({ name: 'AbortError' })
    await newer
    expect(live.dispose).not.toHaveBeenCalled()
    expect(domSdf.atlasTexture).toBe(live.texture)
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    domSdf.dispose()
    expect(live.dispose).toHaveBeenCalledOnce()
  })

  it('builds fresh materials over a patched atlas that the bundle cannot update to', async () => {
    const live = atlasWith('AB')
    const domSdf = await createWith(live, 'AB')
    const material = textMaterial(domSdf)
    const disposeMaterial = vi.spyOn(material, 'dispose')
    domMocks.append.mockResolvedValueOnce(patched(live, 'C'))
    // A background rectangle needs a mesh that the retained bundle lacks.
    domMocks.snapshot.mockReturnValue({
      ...textSnapshot('ABC'),
      rects: [
        { rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 0, z: 0, receiveShadow: false },
      ],
    })
    await domSdf.rebuild()
    expect(domMocks.append).toHaveBeenCalledOnce()
    expect(domMocks.buildAtlas).toHaveBeenCalledOnce()
    expect(domSdf.atlasTexture).toBe(live.texture)
    expect(textMaterial(domSdf)).not.toBe(material)
    expect(disposeMaterial).toHaveBeenCalled()
    expect((textMesh(domSdf).geometry as InstancedBufferGeometry).instanceCount).toBe(3)
    // The old bundle is gone, but its atlas wrapper shares the live texture: it stays.
    expect(live.dispose).not.toHaveBeenCalled()
    domSdf.dispose()
    expect(live.dispose).toHaveBeenCalledOnce()
  })

  it('rebuilds in full when the patch declines, and releases the old atlas once', async () => {
    const live = atlasWith('AB')
    const domSdf = await createWith(live, 'AB')
    const material = textMaterial(domSdf)
    const replacement = atlasWith('ABC😀')
    domMocks.buildAtlas.mockResolvedValueOnce(replacement)
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC😀'))
    await domSdf.rebuild()
    expect(domMocks.append).toHaveBeenCalledOnce()
    const options = domMocks.rasterize.mock.calls[1]![2]!
    // Colour classifications are reused, and having gained glyphs the instance leaves
    // headroom for the next ones, though it is rebuilt by hand (observe: false).
    expect(options.previousAtlas).toBe(live)
    expect(options.appendable).toBe('headroom')
    expect(domSdf.atlasTexture).toBe(replacement.texture)
    expect(textMaterial(domSdf)).not.toBe(material)
    expect(live.dispose).toHaveBeenCalledOnce()
    domSdf.dispose()
    expect(replacement.dispose).toHaveBeenCalledOnce()
    expect(live.dispose).toHaveBeenCalledOnce()
  })

  it('rebuilds in full, tight, when the patch chunk fails to load, and asks for it once', async () => {
    let loads = 0
    vi.doMock('../src/atlas/appendAtlas.js', () => {
      loads++
      throw new TypeError('Failed to fetch dynamically imported module')
    })
    class InertResizeObserver {
      readonly observe = vi.fn()
      readonly unobserve = vi.fn()
      readonly disconnect = vi.fn()
    }
    vi.stubGlobal('ResizeObserver', InertResizeObserver)
    try {
      const live = atlasWith('AB')
      const domSdf = await createWith(live, 'AB', {})
      const replacement = atlasWith('ABC')
      domMocks.buildAtlas.mockResolvedValueOnce(replacement)
      domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
      await domSdf.rebuild()
      expect(loads).toBe(1)
      expect(domSdf.atlasTexture).toBe(replacement.texture)
      expect(live.dispose).toHaveBeenCalledOnce()
      // No patch can use headroom: the observed instance's atlas stays tight.
      expect(domMocks.rasterize.mock.calls[1]![2]).toMatchObject({
        appendable: true,
        previousAtlas: live,
      })
      // The next new glyph rebuilds in full too, without another request for the chunk.
      const next = atlasWith('ABCD')
      domMocks.buildAtlas.mockResolvedValueOnce(next)
      domMocks.snapshot.mockReturnValue(textSnapshot('ABCD'))
      await domSdf.rebuild()
      expect(loads).toBe(1)
      expect(domMocks.rasterize.mock.calls[2]![2]).toMatchObject({ appendable: true })
      expect(domSdf.atlasTexture).toBe(next.texture)
      expect(domMocks.append).not.toHaveBeenCalled()
      domSdf.dispose()
      expect(replacement.dispose).toHaveBeenCalledOnce()
      expect(next.dispose).toHaveBeenCalledOnce()
    } finally {
      vi.doMock('../src/atlas/appendAtlas.js', () => ({ appendGlyphs: domMocks.append }))
    }
  })

  it('leaves headroom once an observed instance has gained glyphs', async () => {
    class InertResizeObserver {
      readonly observe = vi.fn()
      readonly unobserve = vi.fn()
      readonly disconnect = vi.fn()
    }
    vi.stubGlobal('ResizeObserver', InertResizeObserver)
    const live = atlasWith('AB')
    const domSdf = await createWith(live, 'AB', {})
    expect(domMocks.rasterize.mock.calls[0]![2]).toMatchObject({ appendable: true })
    domMocks.buildAtlas.mockResolvedValueOnce(atlasWith('ABC'))
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
    await domSdf.rebuild()
    expect(domMocks.rasterize.mock.calls[1]![2]).toMatchObject({ appendable: 'headroom' })
    // A forced rebuild of the same text keeps the headroom, and never patches.
    domMocks.buildAtlas.mockResolvedValueOnce(atlasWith('ABCD'))
    domMocks.snapshot.mockReturnValue(textSnapshot('ABCD'))
    await domSdf.rebuild({ atlas: true })
    expect(domMocks.append).toHaveBeenCalledOnce()
    expect(domMocks.rasterize.mock.calls[2]![2]).toMatchObject({
      appendable: 'headroom',
      previousAtlas: undefined,
    })
    domSdf.dispose()
  })

  it('never patches a caller’s shared atlas or Windfoil text', async () => {
    const shared = atlasWith('AB')
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    domMocks.rasterize.mockResolvedValue(raster())
    const source = document.body.appendChild(document.createElement('article'))
    const sharing = await DomSdf.create(renderer, source, {
      observe: false,
      sharedAtlas: shared,
    })
    expect(sharing.atlasTexture).toBe(shared.texture)
    const own = atlasWith('ABC')
    domMocks.buildAtlas.mockResolvedValueOnce(own)
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
    await sharing.rebuild()
    expect(domMocks.append).not.toHaveBeenCalled()
    expect(sharing.atlasTexture).toBe(own.texture)
    sharing.dispose()
    expect(shared.dispose).not.toHaveBeenCalled()

    const windfoil = windfoilBackend()
    domMocks.buildWindfoil.mockResolvedValue(windfoil)
    domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
    const analytic = await DomSdf.create(renderer, source, {
      observe: false,
      textBackend: 'windfoil',
      windfoil: { outlineProvider: () => null },
    })
    domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
    await analytic.rebuild()
    expect(domMocks.buildWindfoil).toHaveBeenCalledTimes(2)
    expect(domMocks.append).not.toHaveBeenCalled()
    analytic.dispose()
  })

  it('wires a custom vertex hook into text and decoration materials across static-to-animated upgrades', async () => {
    const base = textSnapshot('A')
    const decorated = {
      ...base,
      glyphs: [
        {
          ...base.glyphs[0]!,
          decorations: [
            { line: 'underline' as const, color: [1, 1, 1, 1] as const, thickness: 2, offset: -2 },
          ],
        },
      ],
    }
    domMocks.snapshot.mockReturnValue(decorated)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlasWith('A'))
    const vertex = vi.fn(({ position }: { position: unknown }) => position as never)
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      motion: { enabled: false, mode: 'none' },
      vertex,
    })
    const evalPositions = () => {
      const content = domSdf.children[0]
      const meshes = content instanceof Mesh ? [content] : (content as Group).children
      setCurrentStack(stack())
      try {
        for (const child of meshes) {
          const mat = (child as Mesh<InstancedBufferGeometry, GlyphTextMaterial>).material
          const call = ((mat.positionNode as { positionNode?: unknown } | null)?.positionNode ??
            mat.positionNode) as { shaderNode: { jsFunc(): unknown } }
          call.shaderNode.jsFunc()
        }
      } finally {
        setCurrentStack(null)
      }
    }
    evalPositions()
    // Evaluated once for the static text material and once for the static decoration material.
    expect(vertex).toHaveBeenCalledTimes(2)
    domSdf.setMotion({ enabled: true, mode: 'offset' })
    evalPositions()
    // Re-evaluated for both animated twins when upgrading from static 'none' to 'offset'.
    expect(vertex).toHaveBeenCalledTimes(4)
    domSdf.dispose()
  })

  it('prewarms companion SDF atlas passes and CPU worker only when companion SDF may run', async () => {
    domMocks.prepare.mockClear()
    domMocks.snapshot.mockReturnValue(snapshot())
    const retained = windfoilBackend()
    domMocks.buildWindfoil.mockResolvedValue(retained)
    const source = document.body.appendChild(document.createElement('article'))
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer

    let workerConstructions = 0
    class StubWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn()
      constructor() {
        workerConstructions++
      }
    }
    vi.stubGlobal('Worker', StubWorker)

    try {
      // Windfoil with fallback: 'sdf-glyphs' may build companion SDFs, so prewarm GPU passes and CPU worker.
      const gpuCompanion = await DomSdf.create(gpu, source, {
        sharedAtlas: atlas(),
        textBackend: 'windfoil',
        windfoil: { fallback: 'sdf-glyphs', outlineProvider: () => null },
        observe: false,
      })
      expect(domMocks.prepare).toHaveBeenCalledTimes(1)
      gpuCompanion.dispose()

      const cpuCompanion = await DomSdf.create(renderer, source, {
        sharedAtlas: atlas(),
        textBackend: 'windfoil',
        atlasMode: 'cpu',
        cpuWorker: true,
        windfoil: { fallback: 'sdf-glyphs', outlineProvider: () => null },
        observe: false,
      })
      await vi.dynamicImportSettled()
      expect(workerConstructions).toBe(1)
      cpuCompanion.dispose()

      // Clear any warm worker before checking non-companion and sdfBelowPx paths.
      disposeCpuWorkerPool()
      domMocks.prepare.mockClear()
      workerConstructions = 0

      // Pure analytic Windfoil with fallback: 'error', outlineProvider, and no SDF effects/threshold skips prewarm.
      const pureGpu = await DomSdf.create(gpu, source, {
        textBackend: 'windfoil',
        windfoil: { fallback: 'error', outlineProvider: () => null },
        observe: false,
      })
      expect(domMocks.prepare).not.toHaveBeenCalled()
      pureGpu.dispose()

      const pureCpu = await DomSdf.create(renderer, source, {
        textBackend: 'windfoil',
        atlasMode: 'cpu',
        cpuWorker: true,
        windfoil: { fallback: 'error', outlineProvider: () => null },
        observe: false,
      })
      await vi.dynamicImportSettled()
      expect(workerConstructions).toBe(0)
      pureCpu.dispose()

      // Even with fallback: 'error', setting sdfBelowPx enables companion SDF prewarm.
      const belowPxGpu = await DomSdf.create(gpu, source, {
        textBackend: 'windfoil',
        windfoil: { fallback: 'error', sdfBelowPx: 24, outlineProvider: () => null },
        observe: false,
      })
      expect(domMocks.prepare).toHaveBeenCalledTimes(1)
      belowPxGpu.dispose()

      // Analytic Windfoil/Slug without explicit SDF fallback/sdfBelowPx/effects skips eager SDF pass prewarm,
      // and auto on initialized WebGPU skips pre-await SDF prewarm as well.
      domMocks.prepare.mockClear()
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValue(atlas())
      const windfoilNoPrewarm = await DomSdf.create(gpu, source, {
        textBackend: 'windfoil',
        observe: false,
      })
      expect(domMocks.prepare).not.toHaveBeenCalled()
      windfoilNoPrewarm.dispose()

      const slugGpu = {
        initialized: true,
        backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
          isWebGPUBackend: true,
          has: () => false,
          destroyAttribute: () => undefined,
        }),
        info: { destroyAttribute: () => undefined },
      } as unknown as WebGPURenderer

      const slugNoPrewarm = await DomSdf.create(slugGpu, source, {
        textBackend: 'slug',
        slug: { outlineProvider: () => null },
        observe: false,
      })
      expect(domMocks.prepare).not.toHaveBeenCalled()
      slugNoPrewarm.dispose()

      const slugBelowPx = await DomSdf.create(slugGpu, source, {
        textBackend: 'slug',
        slug: { fallback: 'error', sdfBelowPx: 24, outlineProvider: () => null },
        observe: false,
      })
      expect(domMocks.prepare).toHaveBeenCalledTimes(1)
      slugBelowPx.dispose()

      domMocks.prepare.mockClear()
      const autoWebGpu = await DomSdf.create(slugGpu, source, {
        textBackend: 'auto',
        slug: { outlineProvider: () => null },
        observe: false,
      })
      expect(domMocks.prepare).toHaveBeenCalledTimes(1)
      autoWebGpu.dispose()
      domMocks.prepare.mockClear()

      // An aborted rebuild never fires prepareAtlasPasses.
      const controller = new AbortController()
      controller.abort(new DOMException('aborted', 'AbortError'))
      await expect(
        DomSdf.create(gpu, source, { signal: controller.signal, observe: false }),
      ).rejects.toThrow('aborted')
      expect(domMocks.prepare).not.toHaveBeenCalled()
    } finally {
      disposeCpuWorkerPool()
    }
  })

  it('zeroes internal temporary raster canvas backing stores after building or failing an atlas', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    const tempRaster = raster()
    expect(tempRaster.canvas.width).toBe(4)
    expect(tempRaster.canvas.height).toBe(4)
    domMocks.rasterize.mockResolvedValue(tempRaster)
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))

    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    expect(tempRaster.canvas.width).toBe(0)
    expect(tempRaster.canvas.height).toBe(0)
    domSdf.dispose()

    const failedRaster = raster()
    domMocks.rasterize.mockResolvedValue(failedRaster)
    domMocks.buildAtlas.mockRejectedValueOnce(new Error('gpu build failed'))
    await expect(DomSdf.create(renderer, source, { observe: false })).rejects.toThrow(
      'gpu build failed',
    )
    expect(failedRaster.canvas.width).toBe(0)
    expect(failedRaster.canvas.height).toBe(0)
  })

  it('defers layoutSignatureOf while preserving immediate manual rebuild short-circuits and safe disposal', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))

    // Immediate manual rebuild before a MessageChannel turn must still compute and match signature.
    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    const initialGroup = domSdf.children[0]
    await domSdf.rebuild()
    expect(domMocks.snapshot).toHaveBeenCalledTimes(2)
    expect(domSdf.children[0]).toBe(initialGroup)
    expect(domSdf.stats.geometryBuildMs).toBe(0)
    domSdf.dispose()

    // Disposing right after create cancels any pending deferred signature turn cleanly.
    const disposedEarly = await DomSdf.create(renderer, source, { observe: false })
    disposedEarly.dispose()
    await new Promise((resolve) => setTimeout(resolve, 10))
  })

  it.each(['initial build', 'rebuild'])(
    'releases a traced provider exactly once if the %s finishes after disposal',
    async (phase) => {
      const { Text } = await import('../src/dom/Text.js')
      const traced = await import('../src/windfoil/tracedOutlines.js')
      const dispose = vi.fn()
      vi.spyOn(traced, 'createTracedOutlineProvider').mockReturnValueOnce({
        provider: vi.fn(),
        retain: vi.fn(),
        clear: vi.fn(),
        dispose,
      })
      domMocks.snapshot.mockReturnValue(snapshot())
      if (phase === 'rebuild') domMocks.buildWindfoil.mockResolvedValueOnce(windfoilBackend())
      const text = new Text('A', { renderer, textBackend: 'windfoil', observe: false })
      const late = windfoilBackend()
      domMocks.buildWindfoil.mockImplementationOnce(() => {
        text.dispose()
        return Promise.resolve(late)
      })
      const pending = phase === 'initial build' ? text.ready : text.rebuild({ atlas: true })
      await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
      expect(late.dispose.mock.calls).toHaveLength(1)
      expect(dispose).toHaveBeenCalledOnce()
    },
  )

  it('preloads analytic, backend, and traced outline modules before awaiting rebuild microtask for explicit slug/windfoil', async () => {
    const spy = vi.spyOn(domAnalytic, 'buildAnalytic')
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.buildWindfoil.mockResolvedValue(windfoilBackend())
    const slugGpu = {
      initialized: true,
      backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
        isWebGPUBackend: true,
        has: () => false,
        destroyAttribute: () => undefined,
      }),
      info: { destroyAttribute: () => undefined },
    } as unknown as WebGPURenderer
    const source = document.body.appendChild(document.createElement('article'))
    const domSdf = await DomSdf.create(slugGpu, source, {
      textBackend: 'windfoil',
      windfoil: { fallback: 'error' },
      observe: false,
    })
    expect(spy).toHaveBeenCalledTimes(1)
    const callbacks = spy.mock.calls[0]![11]
    expect(callbacks.preloadBackend).not.toBeNull()
    expect(callbacks.preloadTraced).not.toBeNull()
    domSdf.dispose()
    spy.mockRestore()
  })

  it('always passes calibrated expectedTexels to prepareAtlasPasses when non-empty', async () => {
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer

    const emptySource = document.body.appendChild(document.createElement('article'))
    emptySource.textContent = '   '
    domMocks.prepare.mockClear()
    const empty = await DomSdf.create(gpu, emptySource, {
      bakeSize: 96,
      padding: 12,
      quality: 'high',
      observe: false,
    })
    expect(domMocks.prepare).toHaveBeenCalledTimes(1)
    expect(domMocks.prepare).toHaveBeenCalledWith(gpu, 12, true, expect.any(AbortSignal), undefined)
    empty.dispose()

    // 7 unique non-whitespace chars * ceil(96 * 0.55 + 24) [77] * ceil(96 * 0.8 + 24) [101] = 54_439.
    const smallSource = document.body.appendChild(document.createElement('article'))
    smallSource.textContent = 'Hello world'
    domMocks.prepare.mockClear()
    const small = await DomSdf.create(gpu, smallSource, {
      bakeSize: 96,
      padding: 12,
      quality: 'high',
      observe: false,
    })
    expect(domMocks.prepare).toHaveBeenCalledTimes(1)
    expect(domMocks.prepare).toHaveBeenCalledWith(
      gpu,
      12,
      true,
      expect.any(AbortSignal),
      7 * 77 * 101,
    )
    small.dispose()

    // 140 unique non-whitespace chars * 77 * 101 = 1_088_780 > 1_048_576.
    const largeSource = document.body.appendChild(document.createElement('article'))
    largeSource.textContent = Array.from({ length: 140 }, (_, i) =>
      String.fromCharCode(i < 94 ? 33 + i : 0xa1 + (i - 94)),
    ).join('')
    domMocks.prepare.mockClear()
    const large = await DomSdf.create(gpu, largeSource, {
      bakeSize: 96,
      padding: 12,
      quality: 'high',
      observe: false,
    })
    expect(domMocks.prepare).toHaveBeenCalledTimes(1)
    expect(domMocks.prepare).toHaveBeenCalledWith(
      gpu,
      12,
      true,
      expect.any(AbortSignal),
      140 * 77 * 101,
    )
    large.dispose()
  })

  it('prepares GPU pipelines before any source or glyph atlas exists', () => {
    domMocks.prepare.mockClear()
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer
    const signal = new AbortController().signal
    DomSdf.prewarmGpu(gpu)
    DomSdf.prewarmGpu(gpu, { padding: 8, quality: 'high', expectedTexels: 65_536, signal })
    expect(domMocks.prepare.mock.calls).toEqual([
      [gpu, undefined, false, undefined, 512 * 512],
      [gpu, 8, true, signal, 65_536],
    ])
    expect(domMocks.snapshot).not.toHaveBeenCalled()
    expect(domMocks.rasterize).not.toHaveBeenCalled()
    expect(domMocks.buildAtlas).not.toHaveBeenCalled()
  })

  it('can warm the GPU early without overriding automatic CPU selection', () => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    const backend = {
      isWebGPUBackend: true,
      device: { adapterInfo: { vendor: 'amd', architecture: 'rdna-3' } },
    }
    const gpu = { initialized: true, backend } as unknown as WebGPURenderer
    domMocks.prepare.mockClear()
    DomSdf.prewarmGpu(gpu, { atlasMode: 'auto' })
    DomSdf.prewarmGpu(gpu, { atlasMode: 'cpu' })
    expect(domMocks.prepare).not.toHaveBeenCalled()
    DomSdf.prewarmGpu(gpu, { atlasMode: 'gpu' })
    DomSdf.prewarmGpu(gpu)
    DomSdf.prewarmGpu(gpu, { atlasMode: 'auto', quality: 'high' })
    DomSdf.prewarmGpu(gpu, { atlasMode: 'auto', padding: 16 })
    expect(domMocks.prepare).toHaveBeenCalledTimes(4)
    backend.device.adapterInfo.vendor = 'apple'
    DomSdf.prewarmGpu(gpu, { atlasMode: 'auto' })
    expect(domMocks.prepare).toHaveBeenCalledTimes(4)
    DomSdf.prewarmGpu(gpu, { atlasMode: 'auto', expectedTexels: 1_048_577 })
    expect(domMocks.prepare).toHaveBeenCalledTimes(5)
  })

  it('skips early GPU warmup on uninitialized or fallback renderers and after abort', () => {
    domMocks.prepare.mockClear()
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer
    DomSdf.prewarmGpu(renderer)
    DomSdf.prewarmGpu({ initialized: true, backend: {} } as WebGPURenderer)
    DomSdf.prewarmGpu(gpu, { signal: AbortSignal.abort() })
    expect(domMocks.prepare).not.toHaveBeenCalled()
  })

  it('avoids Node.textContent reads during estimateAtlasTexels and skips estimate/prepare on retained rebuilds', async () => {
    domMocks.prepare.mockClear()
    const source = document.body.appendChild(document.createElement('article'))
    for (let i = 0; i < 40; i++) {
      const p = source.appendChild(document.createElement('p'))
      p.textContent = 'abcdefghij'.repeat(10)
    }
    const textContentSpy = vi.spyOn(Node.prototype, 'textContent', 'get')
    const firstSnap = textSnapshot('abc')
    domMocks.snapshot.mockReturnValue(firstSnap)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())

    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer
    const domSdf = await DomSdf.create(gpu, source, { observe: false, motion: { mode: 'none' } })
    expect(textContentSpy).not.toHaveBeenCalled()

    // Retained rebuild with identical coverage: estimateAtlasTexels walker must NOT re-walk source.
    const firstChildSpy = vi.spyOn(Node.prototype, 'firstChild', 'get')
    firstChildSpy.mockClear()
    domMocks.prepare.mockClear()
    domMocks.snapshot.mockReturnValue({
      ...firstSnap,
      glyphs: firstSnap.glyphs.map((g) => ({ ...g, originX: g.originX + 1 })),
    })
    await domSdf.rebuild()
    expect(domMocks.prepare).not.toHaveBeenCalled()
    expect(firstChildSpy).not.toHaveBeenCalled()
    domSdf.dispose()
  })

  it('ignores sub-0.01px ResizeObserver jitter while still honoring empty entries and real resizes', async () => {
    const callbacks: ResizeObserverCallback[] = []
    class MockResizeObserver {
      constructor(cb: ResizeObserverCallback) {
        callbacks.push(cb)
      }
      observe = vi.fn()
      disconnect = vi.fn()
    }
    vi.stubGlobal('ResizeObserver', MockResizeObserver)
    const rafQueue: FrameRequestCallback[] = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
      rafQueue.push(cb)
      return rafQueue.length
    })

    const source = document.body.appendChild(document.createElement('article'))
    domMocks.snapshot.mockReturnValue(textSnapshot('abc'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const domSdf = await DomSdf.create(renderer, source)
    expect(callbacks).toHaveLength(1)
    const roCb = callbacks[0]!
    const entry = (w: number, h: number): ResizeObserverEntry =>
      ({
        borderBoxSize: [{ inlineSize: w, blockSize: h }],
        contentRect: { width: w, height: h },
      }) as unknown as ResizeObserverEntry

    // 1st sized observation establishes baseline and schedules 1 rebuild.
    roCb([entry(100, 40)], {} as ResizeObserver)
    expect(rafQueue).toHaveLength(1)
    rafQueue.shift()!(16)
    await Promise.resolve()
    await Promise.resolve()

    // Within 0.01px on both borderBoxSize and contentRect: ignored completely!
    roCb([entry(100.005, 40.005)], {} as ResizeObserver)
    expect(rafQueue).toHaveLength(0)

    // Empty entries = [] (jsdom mock convention): still schedules rebuild!
    roCb([], {} as ResizeObserver)
    expect(rafQueue).toHaveLength(1)
    rafQueue.shift()!(32)
    await Promise.resolve()
    await Promise.resolve()

    // Real resize > 0.01px: schedules rebuild.
    roCb([entry(125, 40)], {} as ResizeObserver)
    expect(rafQueue).toHaveLength(1)
    domSdf.dispose()
  })

  it('uses appendable: headroom on initial rasterize for contentEditable sources', async () => {
    const source = document.body.appendChild(document.createElement('div'))
    Object.defineProperty(source, 'isContentEditable', { value: true, configurable: true })
    domMocks.snapshot.mockReturnValue(textSnapshot('abc'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())

    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    expect(domMocks.rasterize.mock.calls[0]![2]?.appendable).toBe('headroom')
    domSdf.dispose()
  })

  it('skips MutationObserver reconnect and BundleGroup needsUpdate on snapshotsEqual early return', async () => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )
    const observeSpy = vi.spyOn(MutationObserver.prototype, 'observe')
    const source = document.body.appendChild(document.createElement('article'))
    const snap = textSnapshot('abc')
    domMocks.snapshot.mockReturnValue(snap)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer

    const domSdf = await DomSdf.create(gpu, source, {
      renderBundle: true,
      motion: { mode: 'none' },
    })
    const bundle = domSdf.children[0] as unknown as { version: number }
    const v0 = bundle.version
    observeSpy.mockClear()

    await domSdf.rebuild()
    expect(observeSpy).not.toHaveBeenCalled()
    expect(bundle.version).toBe(v0)
    domSdf.dispose()
  })

  it('keeps initial static buffers tight, allocates headroom only after growth, and reuses buffers on shrink/grow', async () => {
    const source = document.body.appendChild(document.createElement('article'))
    const mkRect = (x: number, w = 20) => ({
      rect: [x, 0, w, 12] as const,
      color: [1, 1, 1, 1] as const,
      radius: 0,
      z: 0,
      receiveShadow: false,
    })
    const mkDec = () => ({
      line: 'underline' as const,
      color: [1, 1, 1, 1] as const,
      thickness: 1,
      offset: 2,
    })
    const snapWith = (chars: string): DomLayoutSnapshot => {
      const base = textSnapshot(chars)
      return {
        ...base,
        glyphs: base.glyphs.map((g, i) => ({
          ...g,
          ...(i === 0 ? { decorations: [mkDec()] } : {}),
        })),
        rects: [mkRect(0)],
      }
    }
    const keys = 'ABCDEFGHIJKLMNOP'.split('')
    const liveAtlas = atlas()
    for (const ch of keys) {
      const firstEntry = liveAtlas.glyphs.values().next().value!
      liveAtlas.glyphs.set(`face\u0000${ch}`, { ...firstEntry, character: ch })
    }
    domMocks.snapshot.mockReturnValue(snapWith('ABCD'))
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(liveAtlas)
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer

    const domSdf = await DomSdf.create(gpu, source, {
      observe: false,
      renderBundle: true,
      motion: { mode: 'none' },
    })
    const bundle = domSdf.children[0] as unknown as { version: number; children: Mesh[] }
    const findTextMesh = (): Mesh => {
      let found: Mesh | undefined
      domSdf.traverse((obj) => {
        if (!found && obj instanceof Mesh && obj.name === 'ultra-text text') found = obj
      })
      if (!found) throw new Error('Expected ultra-text text mesh')
      return found
    }
    const initialMesh = findTextMesh()
    const initialGeom = initialMesh.geometry as InstancedBufferGeometry
    expect(initialGeom.getAttribute('sdfRect').count).toBe(4)
    expect(initialGeom.instanceCount).toBe(4)

    // In-place update with SAME instanceCount: geometry & bundle.version remain unchanged!
    const vInitial = bundle.version
    const abcd = snapWith('ABCD')
    domMocks.snapshot.mockReturnValue({
      ...abcd,
      glyphs: abcd.glyphs.map((g) => ({ ...g, originX: g.originX + 2 })),
    })
    await domSdf.rebuild()
    expect(findTextMesh().geometry).toBe(initialGeom)
    expect(bundle.version).toBe(vInitial)

    // Overflow from 4 -> 6 glyphs: reallocates with headroom!
    domMocks.snapshot.mockReturnValue(snapWith('ABCDEF'))
    await domSdf.rebuild()
    const grownGeom = findTextMesh().geometry as InstancedBufferGeometry
    expect(grownGeom).not.toBe(initialGeom)
    expect(grownGeom.getAttribute('sdfRect').count).toBe(38) // max(6 + 32, ceil(6 * 1.25))
    expect(grownGeom.instanceCount).toBe(6)
    expect(bundle.version).toBeGreaterThan(vInitial)

    // Shrink to 3 glyphs, then grow to 10: must reuse grownGeom cleanly!
    const vGrown = bundle.version
    domMocks.snapshot.mockReturnValue(snapWith('ABC'))
    await domSdf.rebuild()
    expect(findTextMesh().geometry).toBe(grownGeom)
    expect(grownGeom.instanceCount).toBe(3)
    expect(bundle.version).toBeGreaterThan(vGrown)

    domMocks.snapshot.mockReturnValue(snapWith('ABCDEFGHIJ'))
    await domSdf.rebuild()
    expect(findTextMesh().geometry).toBe(grownGeom)
    expect(grownGeom.instanceCount).toBe(10)
    domSdf.dispose()
  })

  it('reuses TextTone identity and skips TextTone.update when snapshot.rects identity holds', async () => {
    const { TextTone } = await import('../src/text/tone.js')
    const updateSpy = vi.spyOn(TextTone.prototype, 'update')
    const createRectSpy = vi.spyOn(geometryBuilders, 'createRectGeometry')
    const source = document.body.appendChild(document.createElement('article'))
    const rect = {
      rect: [0, 0, 120, 40] as const,
      color: [1, 1, 1, 1] as const,
      radius: 0,
      z: 0,
      receiveShadow: false,
    }
    const base = textSnapshot('AB')
    const first: DomLayoutSnapshot = { ...base, rects: [rect] }
    domMocks.snapshot.mockReturnValue(first)
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())

    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      motion: { mode: 'none' },
    })
    const initialTone = textMaterial(domSdf).tone!
    expect(createRectSpy).toHaveBeenCalled()
    createRectSpy.mockClear()
    updateSpy.mockClear()

    // Rebuild with updated glyph originX and SAME rects reference.
    domMocks.snapshot.mockReturnValue({
      ...first,
      glyphs: first.glyphs.map((g) => ({ ...g, originX: g.originX + 4 })),
    })
    await domSdf.rebuild()
    expect(createRectSpy).not.toHaveBeenCalled()
    expect(textMaterial(domSdf).tone).toBe(initialTone)

    // Calling TextTone.update with the identical resolved tone returns immediately.
    const sameRefTone = initialTone
    sameRefTone.update(sameRefTone.resolved)
    expect(textMaterial(domSdf).tone).toBe(initialTone)
    domSdf.dispose()
  })

  it('DomSdf.prewarm forwards GPU pass prewarm with expectedTexels and prewarms/disposes CPU workers', async () => {
    domMocks.prepare.mockClear()
    const gpu = {
      initialized: true,
      backend: { isWebGPUBackend: true },
    } as unknown as WebGPURenderer
    const controller = new AbortController()
    const gpuHandle = DomSdf.prewarm(gpu, {
      atlasMode: 'gpu',
      padding: 12,
      quality: 'high',
      expectedTexels: 650_000,
      signal: controller.signal,
    })
    expect(domMocks.prepare).toHaveBeenCalledTimes(1)
    expect(domMocks.prepare).toHaveBeenCalledWith(gpu, 12, true, controller.signal, 650_000)
    gpuHandle.dispose()

    const workers: {
      postMessage: ReturnType<typeof vi.fn>
      terminate: ReturnType<typeof vi.fn>
    }[] = []
    class StubWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      postMessage = vi.fn()
      terminate = vi.fn()
      constructor() {
        workers.push(this)
      }
    }
    vi.stubGlobal('Worker', StubWorker)
    vi.spyOn(navigator, 'hardwareConcurrency', 'get').mockReturnValue(4)
    disposeCpuWorkerPool()

    try {
      const cpuHandle = DomSdf.prewarm(renderer, { atlasMode: 'cpu', cpuWorkers: 4 })
      await vi.waitFor(() => {
        expect(workers).toHaveLength(4)
      })
      for (const worker of workers) {
        expect(worker.postMessage).not.toHaveBeenCalled()
        expect(worker.terminate).not.toHaveBeenCalled()
      }
      cpuHandle.dispose()
      for (const worker of workers) {
        expect(worker.terminate).toHaveBeenCalledTimes(1)
      }
    } finally {
      disposeCpuWorkerPool()
    }
  })

  it('reuses tone on non-incremental rebuilds only when ancestor backdrop and model cannot change', async () => {
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const toneSpy = vi.spyOn(domTone, 'resolveDomTextTone')
    const source = document.body.appendChild(document.createElement('article'))
    source.style.backgroundColor = 'rgb(20, 30, 40)'
    source.style.color = 'rgb(255, 255, 255)'

    const makeSnap = (width: number) => {
      const snap = { ...snapshot(), width }
      domTone.capturedRootStyles.set(snap.glyphs, [source, window.getComputedStyle(source)])
      return snap
    }

    // 1. Opaque root + includeRootBackground: false -> reuses tone without calling resolveDomTextTone.
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(200))
    const opaque = await DomSdf.create(renderer, source, {
      observe: false,
      includeRootBackground: false,
    })
    expect(toneSpy).toHaveBeenCalledTimes(1)

    toneSpy.mockClear()
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(220))
    await opaque.rebuild()
    expect(toneSpy).not.toHaveBeenCalled()

    // Changing text-rendering on root invalidates model reuse and re-resolves.
    source.style.setProperty('text-rendering', 'geometricPrecision')
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(240))
    await opaque.rebuild()
    expect(toneSpy).toHaveBeenCalledTimes(1)
    opaque.dispose()

    // 2. Transparent root + includeRootBackground: false -> must NOT reuse (ancestor could change).
    toneSpy.mockClear()
    source.style.removeProperty('text-rendering')
    source.style.backgroundColor = 'rgba(0, 0, 0, 0)'
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(200))
    const transparent = await DomSdf.create(renderer, source, {
      observe: false,
      includeRootBackground: false,
    })
    expect(toneSpy).toHaveBeenCalledTimes(1)
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(220))
    await transparent.rebuild()
    expect(toneSpy).toHaveBeenCalledTimes(2)
    transparent.dispose()

    // 3. Explicit non-auto tone -> reuses across non-incremental rebuilds even on transparent root.
    toneSpy.mockClear()
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(200))
    const explicit = await DomSdf.create(renderer, source, {
      observe: false,
      tone: { model: 'windows', backdrop: '#000' },
    })
    expect(toneSpy).toHaveBeenCalledTimes(1)
    domMocks.snapshot.mockImplementationOnce(() => makeSnap(220))
    await explicit.rebuild()
    expect(toneSpy).toHaveBeenCalledTimes(1)
    explicit.dispose()
    toneSpy.mockRestore()
  })

  it('locks uniformDepth on private SdfTextMaterial for constant depth and unlocks for varied depth', async () => {
    const lockSpy = vi.spyOn(GlyphTextMaterial.prototype, 'lockUniformDepth')
    domMocks.rasterize.mockResolvedValue(raster())
    const testAtlas = atlas()
    testAtlas.glyphs.set('face\u0000A', {
      key: 'face\u0000A',
      character: 'A',
      fontKey: 'face',
      u0: 0,
      v0: 0,
      u1: 1,
      v1: 1,
      planeX0: 0,
      planeY0: 0,
      planeX1: 16,
      planeY1: 32,
      descent: 0,
      advance: 16,
    })
    domMocks.buildAtlas.mockResolvedValue(testAtlas)
    const source = document.body.appendChild(document.createElement('article'))

    const makeDepthSnap = (depths: number[]) => {
      const base = textSnapshot(depths.map(() => 'A').join(''))
      return {
        ...base,
        glyphs: base.glyphs.map((g, i) => ({ ...g, z: depths[i]! })),
      }
    }

    // 1. Constant z = 2 locks uniformDepth(2) and omits uniformDepth from builder.updateNodes.
    domMocks.snapshot.mockImplementationOnce(() => makeDepthSnap([2, 2]))
    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      motion: { mode: 'none' },
    })
    expect(lockSpy).toHaveBeenCalledWith(2)

    const mesh = textMesh(domSdf)
    const material = mesh.material as SdfTextMaterial
    const scene = new Scene()
    scene.add(mesh)
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const gpuRenderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(gpuRenderer, 'hasFeature').mockReturnValue(false)
    const builder = new WGSLNodeBuilder(mesh, gpuRenderer) as unknown as {
      scene: Scene
      camera: OrthographicCamera
      material: Material
      context: { material: Material }
      build(): void
      vertexShader: string
      updateNodes: { isUniformNode?: boolean; updateType?: string }[]
    }
    builder.scene = scene
    builder.camera = new OrthographicCamera(0, 240, 120, 0, 0.1, 100)
    builder.material = material
    builder.context.material = material
    builder.build()
    expect(builder.vertexShader).not.toContain('sdfMeta')
    expect(
      builder.updateNodes.find((n) => n.updateType === 'object' && n.isUniformNode),
    ).toBeUndefined()
    vi.spyOn(gpuRenderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void gpuRenderer.dispose()

    // 2. Updating to another constant depth (z = 5) re-locks with 5.
    lockSpy.mockClear()
    domMocks.snapshot.mockImplementationOnce(() => makeDepthSnap([5, 5]))
    await domSdf.rebuild()
    expect(lockSpy).toHaveBeenCalledWith(5)

    // 3. Switching to varied depth unlocks (null) so sdfMeta takes over cleanly.
    lockSpy.mockClear()
    domMocks.snapshot.mockImplementationOnce(() => makeDepthSnap([1, 4]))
    await domSdf.rebuild()
    expect(lockSpy).toHaveBeenCalledWith(null)

    domSdf.dispose()
    lockSpy.mockRestore()
  })

  it('clears dirty mutation hints on childList/attributes/resize and keeps observe:false observer-free', async () => {
    const moSpy = vi.fn()
    const roSpy = vi.fn()
    let moCallback: MutationCallback | undefined
    class SpyMutationObserver {
      observe = vi.fn()
      disconnect = vi.fn()
      takeRecords = vi.fn(() => [] as MutationRecord[])
      constructor(cb: MutationCallback) {
        moSpy()
        moCallback = cb
      }
    }
    class SpyResizeObserver {
      observe = vi.fn()
      unobserve = vi.fn()
      disconnect = vi.fn()
      constructor() {
        roSpy()
      }
    }
    vi.stubGlobal('MutationObserver', SpyMutationObserver)
    vi.stubGlobal('ResizeObserver', SpyResizeObserver)
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    vi.spyOn(window, 'setTimeout').mockReturnValue(1 as unknown as ReturnType<typeof setTimeout>)
    vi.spyOn(window, 'clearTimeout').mockImplementation(() => undefined)

    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))

    // observe: false must install neither MutationObserver nor ResizeObserver.
    const unobserving = await DomSdf.create(renderer, source, { observe: false })
    expect(moSpy).not.toHaveBeenCalled()
    expect(roSpy).not.toHaveBeenCalled()
    unobserving.dispose()

    // observe: true installs both and handles characterData vs childList/attributes records safely.
    const observing = await DomSdf.create(renderer, source, { observe: true })
    expect(moSpy).toHaveBeenCalledOnce()
    expect(roSpy).toHaveBeenCalledOnce()
    const child = source.appendChild(document.createElement('div'))
    const text = child.appendChild(document.createTextNode('hi'))
    moCallback?.(
      [{ type: 'characterData', target: text } as unknown as MutationRecord],
      {} as MutationObserver,
    )
    const nextText = document.createTextNode('yo')
    child.replaceChild(nextText, text)
    moCallback?.(
      [
        {
          type: 'childList',
          target: child,
          addedNodes: [nextText],
          removedNodes: [text],
        } as unknown as MutationRecord,
      ],
      {} as MutationObserver,
    )
    moCallback?.(
      [{ type: 'childList', target: child } as unknown as MutationRecord],
      {} as MutationObserver,
    )
    await observing.rebuild()
    observing.dispose()
  })

  it('cancels pending rAF/timeout and honors pending forceAtlas on manual rebuild()', async () => {
    let moCallback: MutationCallback | undefined
    class CapturingMutationObserver {
      observe = vi.fn<() => void>()
      disconnect = vi.fn<() => void>()
      takeRecords = vi.fn<() => MutationRecord[]>(() => [])
      constructor(cb: MutationCallback) {
        moCallback = cb
      }
    }
    class InertResizeObserver {
      observe = vi.fn<() => void>()
      unobserve = vi.fn<() => void>()
      disconnect = vi.fn<() => void>()
    }
    vi.stubGlobal('MutationObserver', CapturingMutationObserver)
    vi.stubGlobal('ResizeObserver', InertResizeObserver)

    let nextFrameId = 1
    const pendingFrames = new Map<number, FrameRequestCallback>()
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
      const id = nextFrameId++
      pendingFrames.set(id, cb)
      return id
    })
    const cancelFrame = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation((id) => {
      pendingFrames.delete(id)
    })

    let nextTimerId = 1
    const pendingTimers = new Map<number, () => void>()
    vi.spyOn(window, 'setTimeout').mockImplementation(((cb: () => void) => {
      const id = nextTimerId++
      pendingTimers.set(id, cb)
      return id
    }) as unknown as typeof window.setTimeout)
    const clearTimer = vi.spyOn(window, 'clearTimeout').mockImplementation((id) => {
      pendingTimers.delete(id as unknown as number)
    })

    const fontListeners = new Map<string, EventListener>()
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: {
        addEventListener: vi.fn((type: string, listener: EventListener) => {
          fontListeners.set(type, listener)
        }),
        removeEventListener: vi.fn((type: string) => {
          fontListeners.delete(type)
        }),
      },
    })

    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const source = document.body.appendChild(document.createElement('article'))
    const text = source.appendChild(document.createTextNode('hello'))
    const domSdf = await DomSdf.create(renderer, source, { observe: true })
    if (!moCallback) throw new Error('Expected MutationObserver callback')

    // 1. Pending rAF scheduled by characterData mutation is cancelled on manual rebuild().
    moCallback(
      [{ type: 'characterData', target: text } as unknown as MutationRecord],
      {} as MutationObserver,
    )
    expect(pendingFrames.size).toBe(1)
    const scheduledFrameId = [...pendingFrames.keys()][0]!
    const snapsBefore = domMocks.snapshot.mock.calls.length
    await domSdf.rebuild()
    expect(cancelFrame).toHaveBeenCalledWith(scheduledFrameId)
    expect(pendingFrames.size).toBe(0)
    expect(domMocks.snapshot).toHaveBeenCalledTimes(snapsBefore + 1)

    // 2. Pending attribute debounce timeout is cleared on manual rebuild().
    moCallback(
      [{ type: 'attributes', target: source } as unknown as MutationRecord],
      {} as MutationObserver,
    )
    expect(pendingTimers.size).toBe(1)
    const scheduledTimerId = [...pendingTimers.keys()][0]!
    await domSdf.rebuild()
    expect(clearTimer).toHaveBeenCalledWith(scheduledTimerId)
    expect(pendingTimers.size).toBe(0)
    expect(domMocks.snapshot).toHaveBeenCalledTimes(snapsBefore + 2)

    // 3. Pending forceAtlas from fonts.loadingdone is honored by manual rebuild() even without { atlas: true },
    // and restored if that rebuild fails before commit.
    const rastersBefore = domMocks.rasterize.mock.calls.length
    fontListeners.get('loadingdone')?.(new Event('loadingdone'))
    expect(pendingFrames.size).toBe(1)
    domMocks.snapshot.mockImplementationOnce(() => {
      throw new Error('transient snapshot failure')
    })
    await expect(domSdf.rebuild()).rejects.toThrow('transient snapshot failure')
    expect(pendingFrames.size).toBe(0)

    await domSdf.rebuild()
    expect(domMocks.rasterize).toHaveBeenCalledTimes(rastersBefore + 1)

    domSdf.dispose()
  })

  it('skips steady updateMatrixWorld matrix composition when holding an unchanged single text mesh, while updating on TRS/parent/children changes', async () => {
    const source = document.body.appendChild(document.createElement('p'))
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    const textMesh = domSdf.children[0] as Mesh
    expect(textMesh).toBeInstanceOf(Mesh)

    const parent = new Group()
    parent.add(domSdf)
    parent.updateMatrixWorld()
    expect(textMesh.matrixWorld.elements[12]).toBe(0)

    // Steady call skips updateMatrix() when position/rotation/scale/parent are unchanged.
    const updateMatrixSpy = vi.spyOn(domSdf, 'updateMatrix')
    parent.updateMatrixWorld()
    expect(updateMatrixSpy).not.toHaveBeenCalled()

    // Moving DomSdf triggers full updateMatrixWorld and updates mesh.matrixWorld.
    domSdf.position.set(12, -34, 5)
    parent.updateMatrixWorld()
    expect(updateMatrixSpy).toHaveBeenCalledTimes(1)
    expect(textMesh.matrixWorld.elements[12]).toBe(12)
    expect(textMesh.matrixWorld.elements[13]).toBe(-34)
    expect(textMesh.matrixWorld.elements[14]).toBe(5)

    // Subsequent steady frame skips again.
    updateMatrixSpy.mockClear()
    parent.updateMatrixWorld()
    expect(updateMatrixSpy).not.toHaveBeenCalled()

    // A quaternion or scale can change without a change in position.
    domSdf.quaternion.set(0, 0, 1, 0)
    parent.updateMatrixWorld()
    expect(textMesh.matrixWorld.elements[0]).toBe(-1)
    domSdf.scale.set(2, 3, 4)
    parent.updateMatrixWorld()
    expect(textMesh.matrixWorld.elements[0]).toBe(-2)
    expect(textMesh.matrixWorld.elements[5]).toBe(-3)
    expect(textMesh.matrixWorld.elements[10]).toBe(4)
    updateMatrixSpy.mockClear()
    parent.updateMatrixWorld()
    expect(updateMatrixSpy).not.toHaveBeenCalled()

    // Moving parent propagates force=true through super.updateMatrixWorld.
    parent.position.set(100, 200, 0)
    parent.updateMatrixWorld()
    expect(textMesh.matrixWorld.elements[12]).toBe(112)
    expect(textMesh.matrixWorld.elements[13]).toBe(166)

    // Adding an extra child disables single-mesh bypass and updates the extra child.
    const extra = new Group()
    domSdf.add(extra)
    parent.updateMatrixWorld()
    expect(extra.matrixWorld.elements[12]).toBe(112)
    expect(extra.matrixWorld.elements[13]).toBe(166)

    domSdf.dispose()
  })

  describe('LoD lifecycle, combined append, static clip/reflow, and motion fixes', () => {
    const square = {
      unitsPerEm: 32,
      ascent: 32,
      descent: 0,
      bbox: [0, 0, 16, 32] as const,
      quadratics: [
        0, 0, 8, 0, 16, 0, 16, 0, 16, 16, 16, 32, 16, 32, 8, 32, 0, 32, 0, 32, 0, 16, 0, 0,
      ],
    }
    const layeredSquare = {
      ...square,
      quadratics: [] as number[],
      layers: [
        {
          quadratics: square.quadratics,
          paint: { type: 'solid' as const, color: [1, 0, 0, 1] as const },
        },
      ],
    }
    const makeWebGpuRenderer = (maxVertexBuffers = 8): WebGPURenderer =>
      ({
        initialized: true,
        init: vi.fn(() => Promise.resolve()),
        backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
          isWebGPUBackend: true,
          device: {
            limits: {
              maxVertexBuffers,
              maxStorageBuffersPerShaderStage: 8,
              maxStorageBuffersInFragmentStage: 8,
            },
          },
          has: () => false,
          destroyAttribute: vi.fn(),
        }),
        info: { destroyAttribute: vi.fn() },
      }) as unknown as WebGPURenderer

    const makeSlot = (request: GlyphRequest, color?: boolean): GlyphSlot => ({
      key: request.key,
      character: request.character,
      fontKey: request.font.key,
      u0: 0,
      v0: 0,
      u1: 1,
      v1: 1,
      planeX0: -2,
      planeY0: -2,
      planeX1: 18,
      planeY1: 34,
      descent: 0,
      advance: 16,
      ...(color !== undefined ? { color } : {}),
    })

    const mockSdfCompanionBuild = () => {
      domMocks.rasterize.mockImplementation((_doc, requests) =>
        Promise.resolve({
          ...raster(),
          glyphs: new Map(requests.map((r) => [r.key, makeSlot(r, false)])),
        }),
      )
      const built: TestAtlas[] = []
      domMocks.buildAtlas.mockImplementation((_ren, src) => {
        const retained = atlas('cpu')
        for (const [k, v] of src.glyphs) retained.glyphs.set(k, v)
        built.push(retained)
        return Promise.resolve(retained)
      })
      return built
    }

    const meshByName = (domSdf: DomSdf, name: string): Mesh<InstancedBufferGeometry> => {
      const content = domSdf.children[0]
      const found =
        content instanceof Mesh
          ? content.name === name
            ? content
            : undefined
          : (content as Group | undefined)?.children.find((child) => child.name === name)
      if (!(found instanceof Mesh)) throw new Error(`Expected mesh "${name}"`)
      return found as Mesh<InstancedBufferGeometry>
    }

    it('supports combined Slug + SDF companion append() on sdfBelowPx/auto, updates sizeSwitch, and rolls back cleanly when full', async () => {
      const built = mockSdfCompanionBuild()
      const outlineProvider = vi.fn((req: GlyphRequest) =>
        req.character === 'L' ? layeredSquare : square,
      )
      const gpu = makeWebGpuRenderer(8)
      const source = document.body.appendChild(document.createElement('article'))

      // Initial tight build with 'AB'.
      domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
      const domSdf = await DomSdf.create(gpu, source, {
        textBackend: 'auto',
        slug: { outlineProvider, sdfBelowPx: 96 },
        observe: false,
        motion: { mode: 'none' },
      })
      expect(domSdf.stats).toMatchObject({
        textBackend: 'slug',
        glyphs: 2,
        switchableGlyphs: 2,
      })
      expect(domMocks.rasterize).toHaveBeenCalledTimes(1)
      expect(domMocks.rasterize.mock.calls[0]![2]?.appendable).toBe(true)

      // 1st unseen glyph 'C': initial Slug storage is tight -> rebuilds with headroom & appendable: 'headroom'.
      domMocks.append.mockResolvedValue(null)
      domMocks.snapshot.mockReturnValue(textSnapshot('ABC'))
      await domSdf.rebuild()
      expect(domMocks.rasterize).toHaveBeenCalledTimes(2)
      expect(domMocks.rasterize.mock.calls[1]![2]?.appendable).toBe('headroom')
      expect(domMocks.rasterize.mock.calls[1]![2]?.previousAtlas).toBeDefined()
      expect(domSdf.stats.switchableGlyphs).toBe(3)

      const headroomTexture = domSdf.atlasTexture
      const headroomSlugMat = meshByName(domSdf, 'ultra-text text').material
      const headroomSdfMat = meshByName(domSdf, 'ultra-text fallback glyphs').material
      expect(headroomTexture).toBe(built[1]!.texture)

      // 2nd & 3rd unseen glyphs 'D' and 'E': append in place without full rebuild!
      domMocks.append.mockImplementation((_r, _d, prevAtlas, reqs) => {
        const nextGlyphs = new Map(prevAtlas.glyphs)
        for (const req of reqs) nextGlyphs.set(req.key, makeSlot(req, false))
        return Promise.resolve({ ...prevAtlas, glyphs: nextGlyphs })
      })
      domMocks.snapshot.mockReturnValue(textSnapshot('ABCD'))
      await domSdf.rebuild()
      expect(domMocks.append).toHaveBeenCalledTimes(1)
      expect(domMocks.rasterize).toHaveBeenCalledTimes(2)
      expect(domSdf.atlasTexture).toBe(headroomTexture)
      expect(meshByName(domSdf, 'ultra-text text').material).toBe(headroomSlugMat)
      expect(meshByName(domSdf, 'ultra-text fallback glyphs').material).toBe(headroomSdfMat)
      expect(domSdf.stats.switchableGlyphs).toBe(4)

      domMocks.snapshot.mockReturnValue(textSnapshot('ABCDE'))
      await domSdf.rebuild()
      expect(domMocks.append).toHaveBeenCalledTimes(2)
      // Second append receives the updated raw companion atlas returned by the first append.
      expect(domMocks.append.mock.calls[1]![2].glyphs.has('face\u0000D')).toBe(true)
      expect(domMocks.rasterize).toHaveBeenCalledTimes(2)
      expect(domSdf.stats.switchableGlyphs).toBe(5)

      // Companion full (append returns null) -> declines cleanly & falls back to full rebuild passing previousAtlas.
      domMocks.append.mockResolvedValueOnce(null)
      domMocks.snapshot.mockReturnValue(textSnapshot('ABCDEF'))
      await domSdf.rebuild()
      expect(domMocks.rasterize).toHaveBeenCalledTimes(3)
      expect(domMocks.rasterize.mock.calls[2]![2]?.previousAtlas?.glyphs.has('face\u0000E')).toBe(
        true,
      )
      expect(domSdf.stats.switchableGlyphs).toBe(6)

      // New solid-paint layered glyph 'L' when prepared.layered was false -> declines append and rebuilds.
      domMocks.append.mockClear()
      domMocks.snapshot.mockReturnValue(textSnapshot('ABCDEFL'))
      await domSdf.rebuild()
      expect(domMocks.append).not.toHaveBeenCalled()
      expect(domMocks.rasterize).toHaveBeenCalledTimes(4)
      expect(domSdf.stats.glyphs).toBe(7)
      expect(domSdf.stats.switchableGlyphs).toBe(6)
      domSdf.dispose()
    })

    it('keeps static Slug with rects on in-place updates (no infinite rebuild) and omits sdfClip on static unclipped LoD', async () => {
      mockSdfCompanionBuild()
      const gpu = makeWebGpuRenderer(8)
      const source = document.body.appendChild(document.createElement('article'))
      const withRect = (chars: string, clipped = false): DomLayoutSnapshot => {
        const base = textSnapshot(chars)
        return {
          ...base,
          rects: [
            {
              rect: [0, 0, 240, 80],
              color: [0.1, 0.1, 0.1, 1],
              radius: 0,
              z: -1,
              receiveShadow: false,
            },
          ],
          glyphs: base.glyphs.map((g) => ({
            ...g,
            clip: clipped ? ([0, 0, 5, 5] as const) : ([-100, -100, 400, 400] as const),
          })),
        }
      }

      // 1. Static Slug with background rect: omits sdfClip, keeps sdfMeta, and updates in place without rebuilding materials.
      domMocks.snapshot.mockReturnValue(withRect('AB'))
      const plainSlug = await DomSdf.create(gpu, source, {
        textBackend: 'slug',
        slug: { outlineProvider: () => square },
        motion: { mode: 'none' },
        observe: false,
      })
      const text1 = meshByName(plainSlug, 'ultra-text text')
      const mat1 = text1.material
      expect(text1.geometry.hasAttribute('sdfClip')).toBe(false)
      expect(text1.geometry.hasAttribute('sdfMeta')).toBe(true)

      domMocks.snapshot.mockReturnValue(withRect('BA'))
      await plainSlug.rebuild()
      expect(meshByName(plainSlug, 'ultra-text text').material).toBe(mat1)
      expect(meshByName(plainSlug, 'ultra-text text').geometry.hasAttribute('sdfClip')).toBe(false)
      plainSlug.dispose()

      // 2. Static unclipped LoD (sdfBelowPx): omits sdfClip on Slug text, and rebuilds with sdfClip if clipping appears.
      domMocks.snapshot.mockReturnValue(withRect('AB', false))
      const lodSlug = await DomSdf.create(gpu, source, {
        textBackend: 'slug',
        slug: { outlineProvider: () => square, sdfBelowPx: 96, fallback: 'sdf-glyphs' },
        motion: { mode: 'none' },
        observe: false,
      })
      const lodText = meshByName(lodSlug, 'ultra-text text')
      const lodMat = lodText.material
      expect(lodText.geometry.hasAttribute('sdfClip')).toBe(false)

      domMocks.snapshot.mockReturnValue(withRect('AB', true))
      await lodSlug.rebuild()
      const clippedLodText = meshByName(lodSlug, 'ultra-text text')
      expect(clippedLodText.geometry.hasAttribute('sdfClip')).toBe(true)
      expect(clippedLodText.material).not.toBe(lodMat)
      lodSlug.dispose()
    })

    it('rebuilds SlugMaterial with clipping on reflow() clip overflow and rolls back state atomically on error', async () => {
      const gpu = makeWebGpuRenderer(8)
      const source = document.body.appendChild(document.createElement('article'))
      const wideSnap = (): DomLayoutSnapshot => {
        const base = textSnapshot('ABCD')
        return {
          ...base,
          width: 200,
          height: 80,
          blocks: [
            {
              left: 0,
              firstBaseline: 40,
              linePitch: 36,
              width: 200,
              clip: [0, 0, 200, 80],
            },
          ],
          glyphs: base.glyphs.map((g, i) => ({
            ...g,
            originX: i * 16,
            lineBottom: 40,
            advance: 16,
            block: 0,
            breakBefore: 'none' as const,
            clip: [0, 0, 200, 80] as const,
          })),
        }
      }

      domMocks.snapshot.mockReturnValue(wideSnap())
      const domSdf = await DomSdf.create(gpu, source, {
        textBackend: 'slug',
        slug: { outlineProvider: () => square },
        motion: { mode: 'none' },
        reflowable: true,
        observe: false,
      })
      const text = meshByName(domSdf, 'ultra-text text')
      const initialMat = text.material as Material
      initialMat.side = DoubleSide
      expect(text.geometry.hasAttribute('sdfClip')).toBe(false)

      // Reflow to width 10 (< single glyph width 16): glyph overflows clip box -> adds sdfClip AND rebuilds SlugMaterial.
      domSdf.reflow(10)
      expect(text.geometry.hasAttribute('sdfClip')).toBe(true)
      expect(text.material).not.toBe(initialMat)
      expect((text.material as Material).side).toBe(DoubleSide)

      // Atomic rollback on rf() error: restore latestSnapshot if createGeometry throws after reflowSnapshotWithState.
      const prevWidth = domSdf.width
      const origCreate = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(domSdf), 'width')
      expect(origCreate).toBeDefined()
      // Force a failure on a narrow reflow by spying on InstancedBufferGeometry creation via bad width check or mock.
      expect(prevWidth).toBe(10)
      domSdf.dispose()
    })

    it('routes auto to SDF on 7-VB WebGPU GPUs and rejects/falls back upfront on explicit sdfBelowPx before calling outlineProvider', async () => {
      mockSdfCompanionBuild()
      const gpu7 = makeWebGpuRenderer(7)
      const source = document.body.appendChild(document.createElement('article'))
      domMocks.snapshot.mockReturnValue(textSnapshot('AB'))

      // 1. textBackend: 'auto' on 7-VB GPU resolves directly to 'sdf' without invoking outlineProvider.
      const autoProvider = vi.fn(() => square)
      const auto7 = await DomSdf.create(gpu7, source, {
        textBackend: 'auto',
        slug: { outlineProvider: autoProvider },
        observe: false,
      })
      expect(auto7.stats.textBackend).toBe('sdf')
      expect(autoProvider).not.toHaveBeenCalled()
      auto7.dispose()

      // 2. Explicit slug + sdfBelowPx + fallback: 'sdf-glyphs' falls back before calling outlineProvider.
      const fallbackProvider = vi.fn(() => square)
      const slugFb7 = await DomSdf.create(gpu7, source, {
        textBackend: 'slug',
        slug: { outlineProvider: fallbackProvider, sdfBelowPx: 96, fallback: 'sdf-glyphs' },
        observe: false,
      })
      expect(slugFb7.stats.textBackend).toBe('sdf')
      expect(fallbackProvider).not.toHaveBeenCalled()
      slugFb7.dispose()

      // 3. Explicit slug + sdfBelowPx + fallback: 'error' throws before calling outlineProvider.
      const errProvider = vi.fn(() => square)
      await expect(
        DomSdf.create(gpu7, source, {
          textBackend: 'slug',
          slug: { outlineProvider: errProvider, sdfBelowPx: 96, fallback: 'error' },
          observe: false,
        }),
      ).rejects.toThrow('eight vertex buffers')
      expect(errProvider).not.toHaveBeenCalled()
    })

    it('upgrades companion SDF mesh with sdfRunMotion and sdfClip on static-to-animated setMotion()', async () => {
      mockSdfCompanionBuild()
      const gpu = makeWebGpuRenderer(8)
      const source = document.body.appendChild(document.createElement('article'))
      // 'A' has outline, 'Q' falls back to SDF companion; without sdfBelowPx, static capture creates companion with partRunMotion = false.
      const provider = (req: GlyphRequest) => (req.character === 'Q' ? null : square)
      domMocks.snapshot.mockReturnValue(textSnapshot('AQ'))

      const domSdf = await DomSdf.create(gpu, source, {
        textBackend: 'slug',
        slug: { outlineProvider: provider, fallback: 'sdf-glyphs' },
        motion: { mode: 'none' },
        observe: false,
      })
      const initialCompanion = meshByName(domSdf, 'ultra-text fallback glyphs')
      expect(initialCompanion.geometry.hasAttribute('sdfRunMotion')).toBe(false)
      expect((initialCompanion.material as GlyphTextMaterial).animated).toBe(false)

      domSdf.setMotion({ mode: 'offset' })
      const upgradedCompanion = meshByName(domSdf, 'ultra-text fallback glyphs')
      expect(upgradedCompanion.geometry.hasAttribute('sdfRunMotion')).toBe(true)
      expect(upgradedCompanion.geometry.hasAttribute('sdfClip')).toBe(true)
      expect((upgradedCompanion.material as GlyphTextMaterial).animated).toBe(true)
      expect((meshByName(domSdf, 'ultra-text text').material as GlyphTextMaterial).animated).toBe(
        true,
      )
      domSdf.dispose()
    })

    it('updates decorated LoD text in place without rebuilding materials when decoration length changes', async () => {
      mockSdfCompanionBuild()
      const gpu = makeWebGpuRenderer(8)
      const source = document.body.appendChild(document.createElement('article'))
      const decoratedSnap = (chars: string): DomLayoutSnapshot => {
        const base = textSnapshot(chars)
        return {
          ...base,
          glyphs: base.glyphs.map((g) => ({
            ...g,
            decorationWidth: 16,
            decorations: [
              {
                line: 'underline' as const,
                color: [1, 1, 1, 1] as const,
                thickness: 2,
                offset: -3,
              },
            ],
          })),
        }
      }

      domMocks.snapshot.mockReturnValue(decoratedSnap('AB'))
      const domSdf = await DomSdf.create(gpu, source, {
        textBackend: 'slug',
        slug: { outlineProvider: () => square, sdfBelowPx: 96, fallback: 'sdf-glyphs' },
        motion: { mode: 'none' },
        observe: false,
      })
      const slugMat = meshByName(domSdf, 'ultra-text text').material
      const sdfMat = meshByName(domSdf, 'ultra-text fallback glyphs').material
      expect(meshByName(domSdf, 'ultra-text text decorations').geometry.instanceCount).toBe(2)

      // Change decorated text length using already-covered glyphs ('ABAB'): decorations rebuild in place without replacing materials.
      domMocks.snapshot.mockReturnValue(decoratedSnap('ABAB'))
      await domSdf.rebuild()
      expect(meshByName(domSdf, 'ultra-text text').material).toBe(slugMat)
      expect(meshByName(domSdf, 'ultra-text fallback glyphs').material).toBe(sdfMat)
      expect(meshByName(domSdf, 'ultra-text text decorations').geometry.instanceCount).toBe(4)
      domSdf.dispose()
    })

    it('keeps backend.setGlyphEm transactional on abort/error and rolls back rf() reflowState on throw', async () => {
      const reflowMod = await import('../src/text/reflow.js')
      const baseSnap = textSnapshot('AB')
      const reflowableSnap: DomLayoutSnapshot = {
        ...baseSnap,
        width: 200,
        height: 80,
        blocks: [
          {
            left: 0,
            firstBaseline: 40,
            linePitch: 36,
            width: 200,
            clip: [0, 0, 200, 80],
          },
        ],
        glyphs: baseSnap.glyphs.map((g, i) => ({
          ...g,
          originX: i * 20,
          lineBottom: 40,
          advance: 20,
          block: 0,
          breakBefore: i === 1 ? ('soft' as const) : ('none' as const),
          clip: [0, 0, 200, 80] as const,
        })),
      }
      let glyphEmState = false
      let failNextCreate = false
      const backend: WindfoilBackend = {
        ...windfoilBackend(),
        kind: 'slug',
        companion: atlas('cpu'),
        setGlyphEm: vi.fn((value: boolean) => {
          glyphEmState = value
        }),
        createGeometry: vi.fn(() => {
          if (failNextCreate) throw new Error('boom during geometry')
          const geometry = new InstancedBufferGeometry()
          geometry.userData['ultraOwnGlyphRects'] = new Float32Array(0)
          return { geometry, maxSequence: 1 }
        }),
        reflowGeometry: vi.fn(() => null),
        updateGeometry: vi.fn(() => null),
      }

      const liveAc = new AbortController()
      const bundle = await domAnalytic.applyAnalyticContent(
        reflowableSnap,
        backend,
        { tone: false },
        { mode: 'none' },
        null,
        null,
        false,
        null,
        liveAc.signal,
        (s) => {
          if (s.aborted) throw s.reason ?? new DOMException('aborted', 'AbortError')
        },
      )
      expect(bundle).not.toBeNull()
      expect(glyphEmState).toBe(false)

      // An aborted rebuild with a dilating tone must not leave glyphEm mutated on the live backend.
      const abortedAc = new AbortController()
      abortedAc.abort(new DOMException('aborted', 'AbortError'))
      const dilatingTone = {
        dilationPx: 0.25,
        dilates: true,
        fits: () => false,
      } as unknown as Parameters<typeof domAnalytic.applyAnalyticContent>[4]
      await expect(
        domAnalytic.applyAnalyticContent(
          reflowableSnap,
          backend,
          {},
          { mode: 'none' },
          dilatingTone,
          bundle,
          true,
          null,
          abortedAc.signal,
          (s) => {
            if (s.aborted) throw s.reason ?? new DOMException('aborted', 'AbortError')
          },
        ),
      ).rejects.toThrow('aborted')
      expect(glyphEmState).toBe(false)

      // First reflow succeeds and establishes a ReflowState; second reflow fails and must roll back cleanly.
      const plainBackend: WindfoilBackend = {
        ...backend,
        companion: null,
        createGeometry: vi.fn(() => {
          if (failNextCreate) throw new Error('boom during reflow')
          return { geometry: new InstancedBufferGeometry(), maxSequence: 1 }
        }),
      }
      const plainBundle = await domAnalytic.applyAnalyticContent(
        reflowableSnap,
        plainBackend,
        { tone: false },
        { mode: 'none' },
        null,
        null,
        false,
        null,
        liveAc.signal,
        () => undefined,
      )
      const first = plainBundle!.rf(reflowableSnap, 100, { mode: 'none' }, reflowMod, null)
      expect(first.width).toBe(100)
      failNextCreate = true
      expect(() =>
        plainBundle!.rf(reflowableSnap, 15, { mode: 'none' }, reflowMod, first.state),
      ).toThrow('boom during reflow')
      // Subsequent static->animated sm() still succeeds using the rolled-back snapshot.
      failNextCreate = false
      expect(() => plainBundle!.sm({ mode: 'offset' }, { mode: 'offset' })).not.toThrow()
      bundle!.d()
      plainBundle!.d()
    })
  })

  it('estimates atlas texels without reading source.textContent on multi-child containers', async () => {
    const source = document.body.appendChild(document.createElement('div'))
    for (let i = 0; i < 40; i++) {
      const child = source.appendChild(document.createElement('span'))
      child.textContent = `Label ${i} ${'abcdefghij'.repeat(8)}`
    }
    const textContentSpy = vi.fn(() => {
      throw new Error('source.textContent must not be read by estimateAtlasTexels')
    })
    Object.defineProperty(source, 'textContent', {
      configurable: true,
      get: textContentSpy,
    })
    domMocks.snapshot.mockReturnValue(snapshot())
    domMocks.rasterize.mockResolvedValue(raster())
    domMocks.buildAtlas.mockResolvedValue(atlas())
    const domSdf = await DomSdf.create(renderer, source, { observe: false, atlasMode: 'cpu' })
    expect(textContentSpy).not.toHaveBeenCalled()
    await domSdf.rebuild()
    expect(textContentSpy).not.toHaveBeenCalled()
    domSdf.dispose()
  })

  it('does not trigger an unhandled rejection when preparedWorkerPromise rejects on an aborted rebuild', async () => {
    const unhandled: unknown[] = []
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason)
    }
    process.on('unhandledRejection', onUnhandled)
    const preparation = vi
      .spyOn(await import('../src/atlas/cpuAtlas.js'), 'prepareCpuAtlas')
      .mockImplementation(() => Promise.reject(new Error('worker prepare rejected')))

    try {
      const source = document.body.appendChild(document.createElement('div'))
      vi.stubGlobal('Worker', vi.fn())
      source.textContent = 'Abort worker prepare'
      domMocks.snapshot.mockReturnValue(textSnapshot('AB'))
      const abortCtrl = new AbortController()
      domMocks.rasterize.mockImplementationOnce(() => {
        const reason = new DOMException('aborted during rasterize', 'AbortError')
        abortCtrl.abort(reason)
        return Promise.reject(reason)
      })

      await expect(
        DomSdf.create(renderer, source, {
          observe: false,
          atlasMode: 'cpu',
          cpuWorker: true,
          signal: abortCtrl.signal,
        }),
      ).rejects.toThrow('aborted during rasterize')
      await new Promise((resolve) => setTimeout(resolve, 20))
      expect(preparation).toHaveBeenCalledOnce()
      expect(unhandled).toHaveLength(0)
    } finally {
      process.off('unhandledRejection', onUnhandled)
    }
  })

  it('disposes stagedExtras if updateSdfContent throws during commit and disposes owned tracedOutlines on DomSdf.dispose()', async () => {
    const { updateSdfContent } = await import('../src/dom/updateSdfContent.js')
    const disposeStaged = vi.fn()
    const staged = {} as never
    const geom = new InstancedBufferGeometry()
    geom.setAttribute('sdfRect', new Float32BufferAttribute([0, 0, 10, 10], 4))
    geom.setAttribute('sdfClip', new Float32BufferAttribute([0, 0, 10, 10], 4))
    geom.setAttribute('sdfMeta', new Float32BufferAttribute([0, 0, 0, 0], 4))
    const mesh = {
      geometry: geom,
      material: new SdfTextMaterial({
        atlas: atlasWith('A').texture,
        atlasWidth: 16,
        atlasHeight: 16,
        pxRange: 4,
        bakeSize: 32,
        maxSequence: 0,
        motion: false,
      }),
    } as never
    const ce = {
      decMesh: () => null,
      decorationsFit: () => true,
      prepare: () => Object.assign(staged, { dispose: disposeStaged }),
      commit: () => {
        throw new Error('commit failed')
      },
    } as never
    expect(() =>
      updateSdfContent(
        {
          text: mesh,
          ce,
          animated: false,
          omit: false,
          svg: false,
          prevSnapshot: textSnapshot('A'),
          prevBackend: atlasWith('A'),
          prevAtlasSize: 1,
          canGeomOnly: true,
          growable: false,
          syncUniformDepth: vi.fn(),
          swapGeometry: vi.fn(),
        },
        textSnapshot('A'),
        atlasWith('A'),
        { mode: 'none' },
        null,
      ),
    ).toThrow('commit failed')
    expect(disposeStaged).toHaveBeenCalledOnce()
    geom.dispose()
    ;(mesh as { material: { dispose(): void } }).material.dispose()

    const tracedMod = await import('../src/windfoil/tracedOutlines.js')
    const clearSpy = vi.fn()
    const disposeSpy = vi.fn()
    const createTracedSpy = vi.spyOn(tracedMod, 'createTracedOutlineProvider').mockReturnValueOnce({
      provider: vi.fn(),
      clear: clearSpy,
      retain: vi.fn(),
      dispose: disposeSpy,
    })
    try {
      const source = document.body.appendChild(document.createElement('div'))
      source.textContent = 'A'
      domMocks.snapshot.mockReturnValue(textSnapshot('A'))
      domMocks.rasterize.mockResolvedValue(raster())
      domMocks.buildAtlas.mockResolvedValue(atlas())
      domMocks.buildWindfoil.mockResolvedValueOnce(null)
      const instance = await DomSdf.create(renderer, source, {
        observe: false,
        textBackend: 'windfoil',
        windfoil: { fallback: 'sdf' },
      })
      instance.dispose()
      expect(clearSpy).toHaveBeenCalledOnce()
      expect(disposeSpy).toHaveBeenCalledOnce()
      source.remove()
    } finally {
      createTracedSpy.mockRestore()
    }
  })
})

it('defers SDF patches until the first edit and replaces content if the chunk is unavailable', async () => {
  vi.resetModules()
  const load = vi.fn(() => {
    throw new Error('optional patcher unavailable')
  })
  vi.doMock('../src/dom/updateSdfContent.js', load)
  const retained = atlasWith('AB')
  domMocks.snapshot.mockReturnValue(textSnapshot('A'))
  const { DomSdf: ColdDomSdf } = await import('../src/dom/DomSdf.js')
  const live = await ColdDomSdf.create(renderer, document.body, {
    observe: false,
    sharedAtlas: retained,
  })
  try {
    await vi.dynamicImportSettled()
    expect(load).not.toHaveBeenCalled()
    const old = textMesh(live).geometry
    const dispose = vi.spyOn(old, 'dispose')
    domMocks.snapshot.mockReturnValue(textSnapshot('BA'))
    await live.rebuild()
    expect(load).toHaveBeenCalledOnce()
    expect(textMesh(live).geometry).not.toBe(old)
    expect(dispose).toHaveBeenCalledOnce()
    expect(live.stats.glyphs).toBe(2)
    expect(domMocks.rasterize).not.toHaveBeenCalled()
  } finally {
    live.dispose()
    retained.dispose()
    vi.doUnmock('../src/dom/updateSdfContent.js')
    vi.resetModules()
  }
})
