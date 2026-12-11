import { type Mesh, Texture, WebGPUBackend, type WebGPURenderer } from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as BuildAtlasModule from '../src/atlas/buildAtlas.js'
import type * as RasterModule from '../src/atlas/rasterize.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomTextChangeReason,
  FontStyleSnapshot,
  GlyphRequest,
  RasterAtlas,
  SdfAtlas,
  TextAnchor,
  WindfoilGlyphOutline,
} from '../src/types.js'

const mocks = vi.hoisted(() => ({
  snapshot:
    vi.fn<
      (root: HTMLElement, options?: DomSdfOptions) => DomLayoutSnapshot | Promise<DomLayoutSnapshot>
    >(),
  rasterize: vi.fn<typeof RasterModule.rasterizeGlyphAtlas>(),
  buildAtlas: vi.fn<typeof BuildAtlasModule.buildSdfAtlas>(),
}))

vi.mock('../src/dom/snapshot.js', () => ({
  collectDomSnapshot: mocks.snapshot,
}))

vi.mock('../src/atlas/rasterize.js', async (importOriginal) => {
  const actual = await importOriginal<typeof RasterModule>()
  return {
    ...actual,
    rasterizeGlyphAtlas: mocks.rasterize,
  }
})

vi.mock('../src/atlas/buildAtlas.js', () => ({
  buildSdfAtlas: mocks.buildAtlas,
}))

import { DomSdf, DomText, SdfTextMaterial, Text } from '../src/index.js'
import { resolveAnchorFactor } from '../src/dom/markup.js'
import { DomSlug, type SlugMaterial, SlugText } from '../src/slug.js'
import { isAnimatedMotion } from '../src/text/GlyphTextMaterial.js'
import { DomText as VanillaDomText, Text as VanillaText } from '../src/vanilla.js'
import { DomSlug as VanillaDomSlug, SlugText as VanillaSlugText } from '../src/slug-vanilla.js'

const font: FontStyleSnapshot = {
  key: 'face',
  canvasFont: '32px Arial',
  family: 'Arial',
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

const squareOutline: WindfoilGlyphOutline = {
  unitsPerEm: 10,
  ascent: 10,
  descent: 0,
  bbox: [0, 0, 10, 10],
  quadratics: [0, 0, 5, 0, 10, 0, 10, 0, 10, 5, 10, 10, 10, 10, 5, 10, 0, 10, 0, 10, 0, 5, 0, 0],
}

function makeSnapshot(chars: readonly string[], width = 100, height = 40): DomLayoutSnapshot {
  const requests: GlyphRequest[] = []
  const seen = new Set<string>()
  for (const ch of chars) {
    const key = `face\u0000${ch}`
    if (seen.has(key)) continue
    seen.add(key)
    requests.push({ key, character: ch, font })
  }
  return {
    width,
    height,
    lineCount: 1,
    blocks: [{ left: 0, firstBaseline: 10, linePitch: 20, width, clip: [0, 0, width, height] }],
    rects: [],
    requests,
    atlasSignature: requests.map((r) => r.key).join('|'),
    glyphs: chars.map((ch, index) => ({
      glyphKey: `face\u0000${ch}`,
      fontSize: 20,
      originX: index * 20,
      lineBottom: 10,
      advance: 20,
      block: 0,
      breakBefore: index === 1 ? ('soft' as const) : ('none' as const),
      clip: [0, 0, width, height] as const,
      color: [1, 1, 1, 1] as const,
      sequence: 0,
      z: 0,
    })),
  }
}

function makeRaster(chars: readonly string[]): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = 4
  canvas.height = 4
  ;(canvas as unknown as { getContext: () => unknown }).getContext = () => ({
    getImageData: () => ({ data: new Uint8ClampedArray(4 * 4 * 4) }),
  })
  const glyphs = new Map<
    string,
    RasterAtlas['glyphs'] extends ReadonlyMap<string, infer V> ? V : never
  >()
  for (const ch of chars) {
    const key = `face\u0000${ch}`
    glyphs.set(key, {
      key,
      character: ch,
      fontKey: 'face',
      u0: 0,
      v0: 0,
      u1: 1,
      v1: 1,
      planeX0: 0,
      planeY0: 0,
      planeX1: 20,
      planeY1: 20,
      descent: 0,
      advance: 20,
    })
  }
  return { canvas, width: 4, height: 4, bakeSize: 32, pxRange: 4, glyphs }
}

function makeSdfAtlas(chars: readonly string[]): SdfAtlas {
  const glyphs = new Map<
    string,
    SdfAtlas['glyphs'] extends ReadonlyMap<string, infer V> ? V : never
  >()
  for (const ch of chars) {
    const key = `face\u0000${ch}`
    glyphs.set(key, {
      key,
      character: ch,
      fontKey: 'face',
      u0: 0,
      v0: 0,
      u1: 1,
      v1: 1,
      planeX0: 0,
      planeY0: 0,
      planeX1: 20,
      planeY1: 20,
      descent: 0,
      advance: 20,
    })
  }
  return {
    texture: new Texture(),
    width: 64,
    height: 64,
    bakeSize: 32,
    pxRange: 4,
    mode: 'cpu',
    glyphs,
    dispose: vi.fn(),
  }
}

function makeRenderer(): WebGPURenderer {
  const backend = Object.create(WebGPUBackend.prototype) as WebGPUBackend & {
    device: { limits: { maxStorageBufferBindingSize: number; maxBufferSize: number } }
    has: (object: object) => boolean
    destroyAttribute: (attribute: object) => void
  }
  backend.device = {
    limits: {
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxBufferSize: 64 * 1024 * 1024,
    },
  }
  backend.has = vi.fn(() => true)
  backend.destroyAttribute = vi.fn()
  return {
    init: vi.fn(() => Promise.resolve()),
    backend,
    info: { destroyAttribute: vi.fn() },
  } as unknown as WebGPURenderer
}

function setupSdfMocks(snap: DomLayoutSnapshot, chars: readonly string[] = ['A', 'B']) {
  mocks.snapshot.mockReturnValue(snap)
  mocks.rasterize.mockImplementation(() => Promise.resolve(makeRaster(chars)))
  mocks.buildAtlas.mockImplementation(() => Promise.resolve(makeSdfAtlas(chars)))
}

afterEach(() => {
  document.body.replaceChildren()
  vi.clearAllMocks()
})

describe('1.4.0 DX defaults: static motion ("none") across every entry', () => {
  it('resolves omitted motion and empty/enabled-only motion objects as static', () => {
    expect(isAnimatedMotion(undefined)).toBe(false)
    expect(isAnimatedMotion({})).toBe(false)
    expect(isAnimatedMotion({ enabled: true })).toBe(false)
    expect(isAnimatedMotion({ enabled: false })).toBe(false)
    expect(isAnimatedMotion({ mode: 'none' })).toBe(false)
    expect(isAnimatedMotion(false)).toBe(false)
    expect(isAnimatedMotion({ mode: 'slide-up' })).toBe(true)
    expect(isAnimatedMotion({ enabled: false, mode: 'slide-up' })).toBe(true)

    const staticDefault = new SdfTextMaterial({
      atlas: new Texture(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 8,
    })
    const explicitAnimated = new SdfTextMaterial({
      atlas: new Texture(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 8,
      motion: { mode: 'slide-up' },
    })
    expect(staticDefault.animated).toBe(false)
    expect(explicitAnimated.animated).toBe(true)
    staticDefault.dispose()
    explicitAnimated.dispose()
  })

  it('defaults DomSdf, DomText, Text, DomSlug, and SlugText to static materials and upgrades cleanly on animated mode', async () => {
    const renderer = makeRenderer()
    const snap = makeSnapshot(['A', 'B'], 100, 40)
    setupSdfMocks(snap)

    const source = document.body.appendChild(document.createElement('div'))
    const domSdf = await DomSdf.create(renderer, source, { observe: false })
    expect(DomText).toBe(DomSdf)
    const sdfMesh = domSdf.children[0] as Mesh
    expect((sdfMesh.material as SdfTextMaterial).animated).toBe(false)

    // Setting enabled without mode keeps static material; explicit animated mode swaps once.
    domSdf.setMotion({ enabled: true })
    expect((domSdf.children[0] as Mesh).material).toBe(sdfMesh.material)
    expect(((domSdf.children[0] as Mesh).material as SdfTextMaterial).animated).toBe(false)
    domSdf.setMotion({ mode: 'slide-up' })
    expect(((domSdf.children[0] as Mesh).material as SdfTextMaterial).animated).toBe(true)
    domSdf.dispose()

    const stringText = await Text.create('AB', { renderer, observe: false })
    expect(((stringText.children[0] as Mesh).material as SdfTextMaterial).animated).toBe(false)
    stringText.dispose()

    const domSlug = await DomSlug.create(renderer, source, {
      observe: false,
      outlineProvider: () => squareOutline,
    })
    const slugMat = (domSlug.children[0]!.children[0] as Mesh).material as SlugMaterial
    expect(slugMat.animated).toBe(false)
    domSlug.setMotion({ mode: 'slide-up' })
    expect(((domSlug.children[0]!.children[0] as Mesh).material as SlugMaterial).animated).toBe(
      true,
    )
    domSlug.dispose()

    const slugText = await SlugText.create('AB', {
      renderer,
      observe: false,
      outlineProvider: () => squareOutline,
    })
    expect(((slugText.children[0]!.children[0] as Mesh).material as SlugMaterial).animated).toBe(
      false,
    )
    slugText.dispose()

    const animatedSlug = await DomSlug.create(renderer, source, {
      observe: false,
      outlineProvider: () => squareOutline,
      motion: { mode: 'slide-up' },
    })
    expect(
      ((animatedSlug.children[0]!.children[0] as Mesh).material as SlugMaterial).animated,
    ).toBe(true)
    animatedSlug.dispose()
  })

  it('defaults ultra-text/vanilla and ultra-text/slug-vanilla classes to motion.mode = "none"', async () => {
    const snap = makeSnapshot(['A', 'B'], 100, 40)
    setupSdfMocks(snap)
    const el = document.body.appendChild(document.createElement('div'))

    const vDom = await VanillaDomText.create(el, null, { cpuWorker: false, observe: false })
    expect(vDom.motion.mode).toBe('none')
    vDom.dispose()

    const vText = await VanillaText.create('AB', { cpuWorker: false, observe: false })
    expect(vText.motion.mode).toBe('none')
    vText.dispose()

    const vTextAnimated = await VanillaText.create('AB', {
      cpuWorker: false,
      observe: false,
      motion: { mode: 'slide-up' },
    })
    expect(vTextAnimated.motion.mode).toBe('slide-up')
    vTextAnimated.dispose()

    const vSlug = await VanillaDomSlug.create(el, null, {
      observe: false,
      outlineProvider: () => squareOutline,
    })
    expect(vSlug.motion.mode).toBe('none')
    vSlug.dispose()

    const vSlugText = await VanillaSlugText.create('AB', {
      observe: false,
      outlineProvider: () => squareOutline,
    })
    expect(vSlugText.motion.mode).toBe('none')
    vSlugText.dispose()
  })
})

describe('anchor & onChange across DomSdf, Text, DomSlug, SlugText', () => {
  it('resolves all TextAnchor presets, numeric tuples, and rejects invalid inputs', () => {
    expect(resolveAnchorFactor(undefined)).toEqual([0, 0])
    expect(resolveAnchorFactor('bottom-left')).toEqual([0, 0])
    expect(resolveAnchorFactor('bottom-center')).toEqual([0.5, 0])
    expect(resolveAnchorFactor('bottom-right')).toEqual([1, 0])
    expect(resolveAnchorFactor('center-left')).toEqual([0, 0.5])
    expect(resolveAnchorFactor('center')).toEqual([0.5, 0.5])
    expect(resolveAnchorFactor('center-right')).toEqual([1, 0.5])
    expect(resolveAnchorFactor('top-left')).toEqual([0, 1])
    expect(resolveAnchorFactor('top-center')).toEqual([0.5, 1])
    expect(resolveAnchorFactor('top-right')).toEqual([1, 1])
    expect(resolveAnchorFactor([0.25, 0.75])).toEqual([0.25, 0.75])

    expect(() => resolveAnchorFactor('middle' as TextAnchor)).toThrow(RangeError)
    expect(() => resolveAnchorFactor('__proto__' as TextAnchor)).toThrow(RangeError)
    expect(() => resolveAnchorFactor([Number.NaN, 0])).toThrow(RangeError)
    expect(() => resolveAnchorFactor([0, Infinity])).toThrow(RangeError)
    expect(() => resolveAnchorFactor([0] as unknown as TextAnchor)).toThrow(RangeError)
  })

  it('positions bundle.g on init, rebuild (swap and in-place), and reflow while keeping instance.position at 0, and fires onChange safely', async () => {
    const renderer = makeRenderer()
    const source = document.body.appendChild(document.createElement('div'))
    const snap1 = makeSnapshot(['A', 'B'], 120, 40)
    const snap2 = makeSnapshot(['A', 'B'], 200, 60)
    const snap3 = makeSnapshot(['A', 'B', 'A'], 240, 80)
    setupSdfMocks(snap1, ['A', 'B'])

    const events: DomTextChangeReason[] = []
    const errors: unknown[] = []
    let throwInCallback = false
    const tuple: [number, number] = [0.25, 0.5]
    let createdSdf: DomSdf | null = null

    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      reflowable: true,
      anchor: tuple,
      onChange: (inst, reason) => {
        if (createdSdf) expect(inst).toBe(createdSdf)
        else expect(inst).toBeInstanceOf(DomSdf)
        events.push(reason)
        if (throwInCallback) throw new Error('callback boom')
      },
      onError: (err) => errors.push(err),
    })
    createdSdf = domSdf

    // Tuple is frozen defensively on frozen options.
    tuple[0] = 0.9
    expect(Object.isFrozen(domSdf.options.anchor)).toBe(true)
    expect(domSdf.options.anchor).toEqual([0.25, 0.5])

    expect(domSdf.position.toArray()).toEqual([0, 0, 0])
    expect(domSdf.children[0]!.position.toArray()).toEqual([-30, -20, 0])
    expect(domSdf.children[0]!.matrix.elements[12]).toBe(-30)
    expect(domSdf.children[0]!.matrix.elements[13]).toBe(-20)
    expect(events).toEqual(['init'])

    // No-op identical snapshot rebuild must NOT fire onChange.
    await domSdf.rebuild()
    expect(events).toEqual(['init'])

    // In-place size-changing rebuild updates anchor offset and fires 'rebuild'.
    mocks.snapshot.mockReturnValue(snap2)
    await domSdf.rebuild()
    expect(domSdf.children[0]!.position.toArray()).toEqual([-50, -30, 0])
    expect(domSdf.children[0]!.matrix.elements[12]).toBe(-50)
    expect(domSdf.children[0]!.matrix.elements[13]).toBe(-30)
    expect(events).toEqual(['init', 'rebuild'])

    // Count-growing content swap rebuild updates new bundle.g and forwards callback errors safely.
    throwInCallback = true
    mocks.snapshot.mockReturnValue(snap3)
    await domSdf.rebuild()
    expect(domSdf.children[0]!.position.toArray()).toEqual([-60, -40, 0])
    expect(events).toEqual(['init', 'rebuild', 'rebuild'])
    expect(errors).toHaveLength(1)
    throwInCallback = false

    // Reflow updates bundle.g to reflowed dimensions and fires 'reflow'.
    domSdf.reflow(20)
    expect(domSdf.children[0]!.position.toArray()).toEqual([
      domSdf.width === 0 ? 0 : -domSdf.width * 0.25,
      domSdf.height === 0 ? 0 : -domSdf.height * 0.5,
      0,
    ])
    expect(events).toEqual(['init', 'rebuild', 'rebuild', 'reflow'])
    expect(domSdf.position.toArray()).toEqual([0, 0, 0])
    domSdf.dispose()

    // Bottom-left produces clean +0 (no -0).
    setupSdfMocks(snap1)
    const defaultAnchor = await DomSdf.create(renderer, source, { observe: false })
    expect(Object.is(defaultAnchor.children[0]!.position.x, 0)).toBe(true)
    expect(Object.is(defaultAnchor.children[0]!.position.y, 0)).toBe(true)
    defaultAnchor.dispose()

    // Constructor rejects invalid anchor immediately.
    await expect(
      DomSdf.create(renderer, source, { observe: false, anchor: [Number.NaN, 0] }),
    ).rejects.toThrow(RangeError)
  })

  it('supports anchor and onChange on DomSlug and SlugText across init, rebuild, and reflow', async () => {
    const renderer = makeRenderer()
    const source = document.body.appendChild(document.createElement('div'))
    const snap1 = makeSnapshot(['A', 'B'], 120, 40)
    const snap2 = makeSnapshot(['A', 'B'], 200, 80)
    mocks.snapshot.mockReturnValue(snap1)

    const events: DomTextChangeReason[] = []
    const errors: unknown[] = []
    let createdSlug: DomSlug | null = null
    const domSlug = await DomSlug.create(renderer, source, {
      observe: false,
      reflowable: true,
      anchor: 'center',
      outlineProvider: () => squareOutline,
      onChange: (inst, reason) => {
        if (createdSlug) expect(inst).toBe(createdSlug)
        else expect(inst).toBeInstanceOf(DomSlug)
        events.push(reason)
        if (reason === 'reflow') throw new Error('reflow hook error')
      },
      onError: (err) => errors.push(err),
    })
    createdSlug = domSlug

    expect(domSlug.position.toArray()).toEqual([0, 0, 0])
    expect(domSlug.children[0]!.position.toArray()).toEqual([-60, -20, 0])
    expect(domSlug.children[0]!.matrix.elements[12]).toBe(-60)
    expect(domSlug.children[0]!.matrix.elements[13]).toBe(-20)
    expect(events).toEqual(['init'])

    // No-op rebuild skips onChange.
    await domSlug.rebuild()
    expect(events).toEqual(['init'])

    // Changed rebuild updates anchor and fires 'rebuild'.
    mocks.snapshot.mockReturnValue(snap2)
    await domSlug.rebuild()
    expect(domSlug.children[0]!.position.toArray()).toEqual([-100, -40, 0])
    expect(events).toEqual(['init', 'rebuild'])

    // Reflow updates anchor and safely forwards any callback error to onError.
    domSlug.reflow(20)
    expect(domSlug.children[0]!.position.toArray()).toEqual([
      domSlug.width === 0 ? 0 : -domSlug.width * 0.5,
      domSlug.height === 0 ? 0 : -domSlug.height * 0.5,
      0,
    ])
    expect(events).toEqual(['init', 'rebuild', 'reflow'])
    expect(errors).toHaveLength(1)
    domSlug.dispose()

    const slugTextEvents: DomTextChangeReason[] = []
    const slugText = await SlugText.create('AB', {
      renderer,
      observe: false,
      anchor: 'top-right',
      outlineProvider: () => squareOutline,
      onChange: (_inst, reason) => slugTextEvents.push(reason),
    })
    expect(slugText.children[0]!.position.toArray()).toEqual([-200, -80, 0])
    expect(slugTextEvents).toEqual(['init'])
    slugText.dispose()
  })
})
