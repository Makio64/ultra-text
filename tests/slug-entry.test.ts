import { existsSync, readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'

import {
  Group,
  type InstancedBufferGeometry,
  Mesh,
  WebGPUBackend,
  type WebGPURenderer,
} from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  FontStyleSnapshot,
  GlyphRequest,
} from '../src/types.js'
import { installFakeFonts, installFakeGlyphCanvas } from './helpers/fake-glyph-canvas.js'

const domMocks = vi.hoisted(() => ({
  snapshot:
    vi.fn<
      (root: HTMLElement, options?: DomSdfOptions) => DomLayoutSnapshot | Promise<DomLayoutSnapshot>
    >(),
}))

vi.mock('../src/dom/snapshot.js', () => ({
  collectDomSnapshot: domMocks.snapshot,
}))

import { SNAPSHOT_FLAG_IMMUTABLE_DOM, snapshotFlags } from '../src/dom/markup.js'
import * as slugApi from '../src/slug.js'
import {
  createTrueTypeOutlineProvider,
  DomSlug,
  DomText,
  parseTrueTypeFont,
  SlugMaterial,
  SlugText,
  Text,
} from '../src/slug.js'

const font: FontStyleSnapshot = {
  key: 'face',
  canvasFont: '32px "Noto Sans"',
  family: '"Noto Sans", sans-serif',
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

function makeRenderer(maxStorage = 128 * 1024 * 1024): WebGPURenderer {
  const backend = Object.create(WebGPUBackend.prototype) as WebGPUBackend & {
    device: { limits: { maxStorageBufferBindingSize: number; maxBufferSize: number } }
    has(object: object): boolean
    destroyAttribute(attribute: object): void
  }
  backend.device = {
    limits: {
      maxStorageBufferBindingSize: maxStorage,
      maxBufferSize: maxStorage,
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

function makeSnapshot(chars = ['A', 'B']): DomLayoutSnapshot {
  const requests: GlyphRequest[] = []
  const seen = new Set<string>()
  for (const ch of chars) {
    const key = `face\u0000${ch}`
    if (seen.has(key)) continue
    seen.add(key)
    requests.push({ key, character: ch, font })
  }
  return {
    width: 240,
    height: 80,
    rects: [
      {
        rect: [0, 0, 240, 80],
        radius: 6,
        color: [0.1, 0.12, 0.16, 1],
        z: -1,
        receiveShadow: false,
      },
    ],
    blocks: [
      {
        left: 10,
        firstBaseline: 48,
        linePitch: 36,
        width: 220,
        clip: [0, 0, 240, 80],
      },
    ],
    glyphs: chars.map((ch, index) => ({
      glyphKey: `face\u0000${ch}`,
      fontSize: 32,
      originX: 10 + index * 22,
      lineBottom: 42,
      baselineOffset: 6,
      advance: 20,
      decorationWidth: 20,
      ...(index === 0
        ? {
            decorations: [
              {
                line: 'underline' as const,
                color: [1, 1, 1, 1] as const,
                thickness: 2,
                offset: -4,
              },
            ],
          }
        : {}),
      block: 0,
      breakBefore: index === 1 ? ('soft' as const) : ('none' as const),
      clip: [0, 0, 240, 80] as const,
      color: [1, 1, 1, 1] as const,
      sequence: 0,
      z: 1,
    })),
    requests,
    atlasSignature: requests.map((r) => r.key).join('|'),
    lineCount: 1,
  }
}

function walkStaticImports(entryPath: string, extension: '.ts' | '.js'): Set<string> {
  const visited = new Set<string>()
  const visit = (filePath: string): void => {
    if (visited.has(filePath)) return
    visited.add(filePath)
    const source = readFileSync(filePath, 'utf8')
    for (const match of source.matchAll(
      /(?:import|export)\s+(?!type\b)[\s\S]*?from\s*['"]([^'"]+)['"]|import\s*['"]([^'"]+)['"]/g,
    )) {
      const spec = match[1] ?? match[2]
      if (!spec?.startsWith('.')) continue
      const target =
        extension === '.ts'
          ? resolve(dirname(filePath), spec.replace(/\.js$/, '.ts'))
          : resolve(dirname(filePath), spec)
      if (existsSync(target)) visit(target)
    }
  }
  visit(resolve(entryPath))
  return visited
}

describe('ultra-text/slug static import isolation', () => {
  it('excludes all SDF atlas, JFA/EDT, SDF material, and Windfoil evaluator modules from its static graph', () => {
    const forbidden =
      /(?:[\\/]atlas[\\/](?:buildAtlas|gpu\w+|jfaWgsl\w*|cpuAtlas|cpuSdf|cpuWorker|rasterize|appendAtlas|shapeRaster)|[\\/]text[\\/]SdfTextMaterial|[\\/]windfoil[\\/](?:WindfoilMaterial|WindfoilCompositeMaterial|preprocessCore|coverage|sizeSwitch|mixed|shapes))\.(?:ts|js)$/

    const tsGraph = walkStaticImports('src/slug.ts', '.ts')
    expect(tsGraph.has(resolve('src/dom/DomSlug.ts'))).toBe(true)
    expect(tsGraph.has(resolve('src/slug/SlugMaterial.ts'))).toBe(true)
    expect(tsGraph.has(resolve('src/windfoil/tracedOutlines.ts'))).toBe(true)
    expect(tsGraph.has(resolve('src/slug/truetype.ts'))).toBe(true)
    for (const mod of tsGraph) {
      expect(mod).not.toMatch(forbidden)
    }

    if (existsSync(resolve('dist/slug.js'))) {
      const distGraph = walkStaticImports('dist/slug.js', '.js')
      for (const mod of distGraph) {
        expect(mod).not.toMatch(forbidden)
      }
    }
  })

  it('exports the expected Slug-only public runtime surface and aliases', () => {
    expect(DomText).toBe(DomSlug)
    expect(Text).toBe(SlugText)
    expect(typeof slugApi.SlugMaterial).toBe('function')
    expect(typeof slugApi.preprocessSlugGlyphs).toBe('function')
    expect(typeof slugApi.buildStandaloneSlugBackend).toBe('function')
    expect(typeof slugApi.createTrueTypeOutlineProvider).toBe('function')
    expect(typeof slugApi.parseTrueTypeFont).toBe('function')
    expect(typeof slugApi.createTracedOutlineProvider).toBe('function')
    expect(typeof slugApi.createSlugGlyphGeometry).toBe('function')
    expect(typeof slugApi.createSlugStorage).toBe('function')
    expect(typeof slugApi.svgToWindfoilOutlines).toBe('function')
    expect('SdfTextMaterial' in slugApi).toBe(false)
    expect('buildSdfAtlas' in slugApi).toBe(false)
    expect('rasterizeGlyphAtlas' in slugApi).toBe(false)
  })
})

describe('parseTrueTypeFont and createTrueTypeOutlineProvider', () => {
  const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
  const latinBuffer = latinBytes.buffer.slice(
    latinBytes.byteOffset,
    latinBytes.byteOffset + latinBytes.byteLength,
  )

  it('parses real TrueType outlines with valid metrics, closed contours, and winding holes', () => {
    const parsed = parseTrueTypeFont(latinBuffer)
    expect(parsed.unitsPerEm).toBe(1000)
    expect(parsed.ascent).toBeGreaterThan(0)
    expect(parsed.descent).toBeLessThan(0)

    const contourAreas = (q: ArrayLike<number>): number[] => {
      const areas: number[] = []
      let startX = 0
      let startY = 0
      let curX = 0
      let curY = 0
      let open = false
      let acc = 0
      for (let i = 0; i + 5 < q.length; i += 6) {
        const x0 = q[i]!
        const y0 = q[i + 1]!
        const cx = q[i + 2]!
        const cy = q[i + 3]!
        const x1 = q[i + 4]!
        const y1 = q[i + 5]!
        if (!open || Math.abs(x0 - curX) > 1e-6 || Math.abs(y0 - curY) > 1e-6) {
          startX = x0
          startY = y0
          acc = 0
          open = true
        }
        acc += (x0 * y1 - x1 * y0) / 2 - ((x0 - cx) * (y1 - cy) - (x1 - cx) * (y0 - cy)) / 3
        curX = x1
        curY = y1
        if (Math.abs(curX - startX) <= 1e-6 && Math.abs(curY - startY) <= 1e-6) {
          areas.push(acc)
          open = false
        }
      }
      expect(open).toBe(false)
      return areas
    }

    for (const ch of ['A', 'g', 'Q', '8', '&', '%']) {
      const cp = ch.codePointAt(0)!
      const outline = parsed.outlineForCodePoint(cp)
      expect(outline, ch).not.toBeNull()
      expect(outline!.unitsPerEm).toBe(parsed.unitsPerEm)
      expect(outline!.ascent).toBe(parsed.ascent)
      expect(outline!.descent).toBe(parsed.descent)
      expect(outline!.quadratics.length % 6).toBe(0)
      expect(outline!.quadratics.length).toBeGreaterThan(0)
      expect(outline!.bbox[2]).toBeGreaterThan(outline!.bbox[0])
      expect(outline!.bbox[3]).toBeGreaterThan(outline!.bbox[1])

      const areas = contourAreas(outline!.quadratics)
      expect(areas.length, ch).toBeGreaterThanOrEqual(2)
      // Multi-contour glyphs with counters ('A', '8', 'Q', '&', '%', 'g') contain both outer and inner winding signs.
      expect(
        areas.some((a) => a < 0),
        ch,
      ).toBe(true)
      expect(
        areas.some((a) => a > 0),
        ch,
      ).toBe(true)

      // Cached outline instance is returned on subsequent lookups.
      expect(parsed.outlineForCodePoint(cp)).toBe(outline)
      expect(parsed.outline(ch)).toBe(outline)
    }

    // Space has an empty contour outline; missing PUA code point returns null.
    expect(parsed.outlineForCodePoint(' '.codePointAt(0)!)?.quadratics).toHaveLength(0)
    expect(parsed.outlineForCodePoint(0xf8ff)).toBeNull()
  })

  it('keeps sparse format 12 glyph mappings distinct across Unicode pages', () => {
    const buffer = latinBuffer.slice(0)
    const view = new DataView(buffer)
    // Replace the fixture's cmap with one Unicode format 12 subtable.
    const cmap = view.getUint32(latinBytes.indexOf('cmap') + 8)
    view.setUint16(cmap + 2, 1)
    view.setUint16(cmap + 4, 3)
    view.setUint16(cmap + 6, 10)
    view.setUint32(cmap + 8, 12)
    const sub = cmap + 12
    const groups = [
      [0xff, 0x101, 0],
      [0x100ff, 0x10101, 0],
      [0x20000, 0x20000, 0x10001],
    ] as const
    view.setUint16(sub, 12)
    view.setUint16(sub + 2, 0)
    view.setUint32(sub + 4, 16 + groups.length * 12)
    view.setUint32(sub + 8, 0)
    view.setUint32(sub + 12, groups.length)
    groups.forEach(([first, last, glyph], i) => {
      const at = sub + 16 + i * 12
      view.setUint32(at, first)
      view.setUint32(at + 4, last)
      view.setUint32(at + 8, glyph)
    })

    const parsed = parseTrueTypeFont(buffer)
    expect(parsed.outlineForCodePoint(0x100)).not.toBeNull()
    expect(parsed.outlineForCodePoint(0x10100)).toBe(parsed.outlineForCodePoint(0x100))
    expect(parsed.has(0x10101)).toBe(true)
    for (const missing of [0xff, 0x102, 0x100ff, -1, 256.5, NaN, 2 ** 32 + 256]) {
      expect(parsed.has(missing)).toBe(false)
      expect(parsed.outlineForCodePoint(missing)).toBeNull()
    }
    expect(parsed.has(0x20000)).toBe(true)
    expect(parsed.outlineForCodePoint(0x20000)).toBeNull()
  })

  it('resolves CSS font-family lists, wildcard fallbacks, Uint8Array views, and AbortSignals', () => {
    const provider = createTrueTypeOutlineProvider({
      'Noto Sans': new Uint8Array(latinBuffer),
      '*': latinBuffer,
    })

    const liveSignal = new AbortController().signal
    const direct = provider(
      {
        key: 'face\u0000A',
        character: 'A',
        font,
      },
      liveSignal,
    )
    expect(direct).not.toBeNull()
    expect(direct && 'quadratics' in direct ? direct.quadratics.length : 0).toBeGreaterThan(0)

    const fallback = provider(
      {
        key: 'other\u0000B',
        character: 'B',
        font: { ...font, family: '"Unknown Serif", serif' },
      },
      liveSignal,
    )
    expect(fallback).not.toBeNull()

    // Multi-code-point ZWJ cluster returns null cleanly so callers can skip or supply SVG emoji.
    expect(
      provider(
        {
          key: 'face\u0000👨‍👩‍👧',
          character: '👨‍👩‍👧',
          font,
        },
        liveSignal,
      ),
    ).toBeNull()

    const controller = new AbortController()
    controller.abort()
    expect(() => provider({ key: 'face\u0000A', character: 'A', font }, controller.signal)).toThrow(
      /abort/i,
    )
  })

  it('retains callback order across family switches, repeated names, and wildcard misses', () => {
    const parsed = parseTrueTypeFont(latinBuffer)
    const outline = parsed.outline('A')
    const calls: string[] = []
    let winner = ''
    const customFont = (name: string) => ({
      ...parsed,
      outline: (character: string) => {
        calls.push(name + character)
        return winner === name ? outline : null
      },
    })
    const provider = createTrueTypeOutlineProvider({
      First: customFont('1'),
      Second: customFont('2'),
      '*': customFont('*'),
    })
    const controller = new AbortController()
    const request = {
      key: 'A',
      character: 'A',
      font: { ...font, family: '"FIRST", First, Second, *' },
    }
    expect(provider(request, controller.signal)).toBeNull()
    expect(calls.splice(0)).toEqual(['1A', '1A', '2A', '*A', '*A'])

    winner = '2'
    expect(provider(request, controller.signal)).toBe(outline)
    expect(calls.splice(0)).toEqual(['1A', '1A', '2A'])
    for (let i = 0; i < 40; i++) {
      const switched = { ...request, font: { ...font, family: `unknown ${i}, Second` } }
      expect(provider(switched, controller.signal)).toBe(outline)
    }
    expect(calls.splice(0)).toEqual(Array<string>(40).fill('2A'))
    winner = '1'
    expect(provider(request, controller.signal)).toBe(outline)
    expect(calls.splice(0)).toEqual(['1A'])
    controller.abort()
    expect(() => provider(request, controller.signal)).toThrow(/abort/i)
    expect(calls).toEqual([])
  })

  it('rejects WOFF, WOFF2, CFF OpenType, and truncated buffers with actionable errors', () => {
    const headerWithTag = (tag: string): ArrayBuffer => {
      const buf = new ArrayBuffer(32)
      const view = new DataView(buf)
      for (let i = 0; i < 4; i++) view.setUint8(i, tag.charCodeAt(i))
      return buf
    }
    expect(() => parseTrueTypeFont(headerWithTag('wOF2'))).toThrow(/WOFF2/)
    expect(() => parseTrueTypeFont(headerWithTag('wOFF'))).toThrow(/WOFF/)
    expect(() => parseTrueTypeFont(headerWithTag('OTTO'))).toThrow(/CFF/)
    expect(() => parseTrueTypeFont(new ArrayBuffer(4))).toThrow(/too short/)
  })
})

describe('DomSlug and SlugText lifecycle', () => {
  const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
  const latinBuffer = latinBytes.buffer.slice(
    latinBytes.byteOffset,
    latinBytes.byteOffset + latinBytes.byteLength,
  )

  beforeEach(() => {
    domMocks.snapshot.mockReset()
    installFakeFonts()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    document.body.innerHTML = ''
  })

  it('builds a retained Group from TrueType outlines, supports reflow & setMotion, and disposes cleanly', async () => {
    const root = document.createElement('div')
    document.body.append(root)
    domMocks.snapshot.mockImplementation(() => makeSnapshot(['A', 'B']))

    const instance = await DomSlug.create(makeRenderer(), root, {
      observe: false,
      reflowable: true,
      motion: { mode: 'none' },
      slug: { outlineProvider: createTrueTypeOutlineProvider(latinBuffer) },
    })

    expect(instance).toBeInstanceOf(Group)
    expect(Object.isFrozen(instance.options)).toBe(true)
    expect(instance.atlasTexture).toBeNull()
    expect(instance.width).toBe(240)
    expect(instance.height).toBe(80)
    expect(instance.stats.textBackend).toBe('slug')
    expect(instance.stats.atlasMode).toBeNull()
    expect(instance.stats.glyphs).toBe(2)
    expect(instance.stats.rects).toBe(1)
    expect(instance.stats.draws).toBe(3)
    expect(instance.stats.textStorageBytes).toBeGreaterThan(0)

    let textMesh: Mesh | undefined
    instance.traverse((child) => {
      if (child instanceof Mesh && child.material instanceof SlugMaterial) {
        textMesh = child
      }
    })
    expect(textMesh).toBeDefined()
    expect((textMesh!.material as SlugMaterial).animated).toBe(false)

    // Upgrade static material to animated on first non-'none' setMotion()
    instance.setMotion({ enabled: true, mode: 'slide-up', strength: 4 })
    expect((textMesh!.material as SlugMaterial).animated).toBe(true)

    // Fast width-only reflow updates geometry in place without reading DOM again
    instance.reflow(120)
    expect(instance.width).toBe(120)
    expect(domMocks.snapshot).toHaveBeenCalledTimes(1)

    instance.dispose()
    instance.dispose() // Idempotent
    expect(instance.children).toHaveLength(0)
    expect(instance.width).toBe(0)
  })

  it('traces outlines eagerly via Canvas 2D when no outlineProvider is passed and skips unrenderable glyphs', async () => {
    installFakeGlyphCanvas({
      A: { boxes: [[0.08, 0, 0.56, 0.72]], advance: 0.64 },
      '🎉': { boxes: [[0.05, 0, 0.85, 0.8]], advance: 0.9, color: [255, 80, 40] },
    })
    const root = document.createElement('div')
    document.body.append(root)
    domMocks.snapshot.mockImplementation(() => makeSnapshot(['A', '🎉']))

    const instance = await DomText.create(makeRenderer(), root, { observe: false })
    expect(instance.stats.textBackend).toBe('slug')
    expect(instance.stats.glyphs).toBe(2)
    // Colour emoji returns null from tracedOutlines and is skipped cleanly without throwing
    expect(instance.stats.fallbackGlyphs).toBe(1)
    instance.dispose()
  })

  it('drives SlugText (Text alias) string updates, CSS helpers, and transactional rebuild cancellation', async () => {
    let callCount = 0
    domMocks.snapshot.mockImplementation(() =>
      makeSnapshot(callCount++ === 0 ? ['A', 'B'] : ['C', 'D', 'E']),
    )

    const text = new Text('AB', {
      renderer: makeRenderer(),
      observe: false,
      slug: { outlineProvider: createTrueTypeOutlineProvider(latinBuffer) },
      css: { fontSize: 32, color: '#ffffff' },
      cssClass: { hero: true, active: true, hidden: false },
    })

    await text.ready
    expect(text.source.isConnected).toBe(true)
    expect(text.source.classList.contains('hero')).toBe(true)
    expect(text.source.classList.contains('active')).toBe(true)
    expect(text.stats.glyphs).toBe(2)

    text.text = 'CDE'
    text.setCss({ fontSize: 40, color: '#ffcc00' })
    text.setClass('updated')
    await text.rebuild()
    expect(text.text).toBe('CDE')
    expect(text.source.className).toBe('updated')
    expect(text.stats.glyphs).toBe(3)

    text.dispose()
    expect(text.source.isConnected).toBe(false)
  })

  it('aborts superseded rebuilds transactionally without swapping stale outlines', async () => {
    const baseProvider = createTrueTypeOutlineProvider(latinBuffer)
    let releaseSlow!: () => void
    const slowGate = new Promise<void>((resolveGate) => {
      releaseSlow = resolveGate
    })
    let markEnteredSlow!: () => void
    const enteredSlow = new Promise<void>((resolveEntered) => {
      markEnteredSlow = resolveEntered
    })
    const seenSignals: AbortSignal[] = []

    const root = document.createElement('div')
    document.body.append(root)
    let phase = 0
    domMocks.snapshot.mockImplementation(() => {
      phase++
      if (phase === 1) return makeSnapshot(['A'])
      if (phase === 2) return makeSnapshot(['B', 'C'])
      return makeSnapshot(['D', 'E', 'F'])
    })

    const instance = await DomSlug.create(makeRenderer(), root, {
      observe: false,
      slug: {
        outlineProvider: async (request, signal) => {
          seenSignals.push(signal)
          if (request.character === 'B') {
            markEnteredSlow()
            await slowGate
            signal.throwIfAborted()
          }
          return baseProvider(request, signal)
        },
      },
    })
    expect(instance.stats.glyphs).toBe(1)

    // Start a slow rebuild (phase 2: ['B', 'C']), wait until it enters outlineProvider, then supersede with phase 3.
    const slowRebuild = instance.rebuild({ outlines: true })
    await enteredSlow
    const latestRebuild = instance.rebuild({ outlines: true })
    releaseSlow()

    await expect(slowRebuild).rejects.toMatchObject({ name: 'AbortError' })
    await latestRebuild

    expect(seenSignals.some((s) => s.aborted)).toBe(true)
    expect(instance.stats.glyphs).toBe(3)
    instance.dispose()
  })

  it('starts tight on initial create, allocates headroom on first unseen glyph, and appends subsequent glyphs in place', async () => {
    const baseProvider = createTrueTypeOutlineProvider(latinBuffer)
    const outlineProvider = vi.fn((req: GlyphRequest, signal: AbortSignal) =>
      baseProvider(req, signal),
    )
    const root = document.createElement('div')
    document.body.append(root)
    let step = 0
    domMocks.snapshot.mockImplementation(() => {
      if (step === 0) return makeSnapshot(['A', 'B'])
      if (step === 1) return makeSnapshot(['A', 'B', 'C'])
      return makeSnapshot(['A', 'B', 'C', 'D'])
    })
    const renderer = makeRenderer()
    const instance = await DomSlug.create(renderer, root, {
      observe: false,
      outlineProvider,
    })
    expect(outlineProvider).toHaveBeenCalledTimes(2)
    const tightStorage = instance.stats.textStorageBytes

    step = 1
    await instance.rebuild()
    expect(instance.stats.glyphs).toBe(3)
    const headroomStorage = instance.stats.textStorageBytes
    expect(headroomStorage).toBeGreaterThan(tightStorage)
    let headroomMaterial: SlugMaterial | undefined
    instance.traverse((child) => {
      if (child instanceof Mesh && child.material instanceof SlugMaterial) {
        headroomMaterial = child.material
      }
    })
    expect(headroomMaterial).toBeDefined()
    const callsAfterFirstAppend = outlineProvider.mock.calls.length

    step = 2
    await instance.rebuild()
    expect(outlineProvider).toHaveBeenCalledTimes(callsAfterFirstAppend + 1)
    expect(outlineProvider.mock.calls.at(-1)![0].character).toBe('D')
    expect(instance.stats.glyphs).toBe(4)
    expect(instance.stats.textStorageBytes).toBe(headroomStorage)
    let updatedMaterial: SlugMaterial | undefined
    instance.traverse((child) => {
      if (child instanceof Mesh && child.material instanceof SlugMaterial) {
        updatedMaterial = child.material
      }
    })
    expect(updatedMaterial).toBe(headroomMaterial)
    instance.dispose()
  })

  it('skips renderer.init() when initialized and handles fast contentFits on DOM snapshots with zero-piece fallbacks', async () => {
    const provider = createTrueTypeOutlineProvider(latinBuffer)
    const root = document.createElement('div')
    document.body.append(root)
    const renderer = makeRenderer()
    const initSpy = vi.fn(() => Promise.resolve(renderer))
    Object.assign(renderer, { initialized: true, init: initSpy })

    const stripExtras = (snap: DomLayoutSnapshot): DomLayoutSnapshot => ({
      ...snap,
      rects: [],
      glyphs: snap.glyphs.map(({ decorations: _decorations, ...rest }) => rest),
    })

    let phase = 0
    domMocks.snapshot.mockImplementation(() => {
      const snap =
        phase === 0
          ? stripExtras(makeSnapshot(['A', 'B', ' ']))
          : phase === 1
            ? stripExtras(makeSnapshot(['B', 'A', ' ']))
            : stripExtras(makeSnapshot(['B', 'A', 'A']))
      snapshotFlags.set(snap, SNAPSHOT_FLAG_IMMUTABLE_DOM)
      return snap
    })

    const instance = await DomSlug.create(renderer, root, {
      observe: false,
      tone: false,
      slug: { outlineProvider: provider },
    })
    expect(initSpy).not.toHaveBeenCalled()

    const currentMesh = (): Mesh<InstancedBufferGeometry> => {
      let found: Mesh<InstancedBufferGeometry> | undefined
      instance.traverse((child) => {
        if (child instanceof Mesh) found = child as Mesh<InstancedBufferGeometry>
      })
      return found!
    }
    const initialGeometry = currentMesh().geometry
    expect(initialGeometry.instanceCount).toBe(2)

    // Phase 1: zero-piece space (' ') triggers windfoilContentFits fallback and reuses geometry
    phase = 1
    await instance.rebuild()
    expect(currentMesh().geometry).toBe(initialGeometry)
    expect(instance.stats.glyphs).toBe(3)

    // Phase 2: replacing space with drawable 'A' misses fast path (2 -> 3 instances) and rebuilds geometry
    phase = 2
    await instance.rebuild()
    expect(currentMesh().geometry).not.toBe(initialGeometry)
    expect(currentMesh().geometry.instanceCount).toBe(3)
    instance.dispose()
  })

  it('registers ultraTextSlugPrecompute in buildVanillaSlugAtlas and clears internal tracer cache on dispose', async () => {
    const { buildVanillaSlugAtlas } = await import('../src/slug/vanillaCore.js')
    const baseProvider = createTrueTypeOutlineProvider(latinBuffer)
    const precomputeCalls: (number | null)[] = []
    const wrappedProvider = ((req: GlyphRequest, signal: AbortSignal) =>
      baseProvider(req, signal)) as typeof baseProvider
    Object.defineProperty(wrappedProvider, Symbol.for('ultraTextSlugPrecompute'), {
      value: (_signal: AbortSignal, target: number | null) => {
        precomputeCalls.push(target)
      },
    })

    const snap = makeSnapshot(['A', 'B'])
    const atlas = await buildVanillaSlugAtlas(null, snap.requests, {
      outlineProvider: wrappedProvider,
      targetPiecesPerBand: 5,
    })
    expect(precomputeCalls).toEqual([5, null])
    expect(atlas.glyphs.size).toBe(2)
    atlas.dispose()

    // Without outlineProvider, buildVanillaSlugAtlas creates a traced provider and clears it on dispose().
    installFakeGlyphCanvas({
      A: { boxes: [[0.08, 0, 0.56, 0.72]], advance: 0.64 },
      B: { boxes: [[0.08, 0, 0.56, 0.72]], advance: 0.64 },
    })
    const tracedAtlas = await buildVanillaSlugAtlas(null, snap.requests, {
      document,
      traceSize: 64,
    })
    expect(tracedAtlas.glyphs.size).toBe(2)
    tracedAtlas.dispose()
    tracedAtlas.dispose()
  })
})
