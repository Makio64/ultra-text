import { InstancedBufferGeometry, Texture, type WebGPURenderer } from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as BuildAtlasModule from '../src/atlas/buildAtlas.js'
import type * as RasterModule from '../src/atlas/rasterize.js'
import type * as SnapshotModule from '../src/dom/snapshot.js'
import type * as SlugRuntimeModule from '../src/slug/standaloneRuntime.js'
import type { DomLayoutSnapshot, GlyphRequest, GlyphSlot, SdfAtlas } from '../src/types.js'
import { FakeFontSet } from './helpers/fake-fonts.js'

const mocks = vi.hoisted(() => ({
  snapshot: vi.fn<(root: HTMLElement) => DomLayoutSnapshot>(),
  rasterize: vi.fn<typeof RasterModule.rasterizeGlyphAtlas>(),
  buildAtlas: vi.fn<() => Promise<SdfAtlas>>(),
  buildSlug: vi.fn<(...args: unknown[]) => Promise<unknown>>(),
}))

vi.mock('../src/dom/snapshot.js', async (importOriginal) => ({
  ...(await importOriginal<typeof SnapshotModule>()),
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
  appendGlyphs: vi.fn(() => Promise.resolve(null)),
}))
vi.mock('../src/slug/standaloneRuntime.js', async (importOriginal) => ({
  ...(await importOriginal<typeof SlugRuntimeModule>()),
  buildStandaloneSlugBackend: mocks.buildSlug,
}))

import { waitForFonts } from '../src/dom/fontCanvas.js'
import { DomSdf, Text, TextBatch } from '../src/index.js'
import { DomSlug } from '../src/slug.js'

const renderer = {
  initialized: true,
  backend: { isWebGPUBackend: true },
  getMaxAnisotropy: () => 1,
} as unknown as WebGPURenderer

let family = 'Web'

function requestOf(character: string): GlyphRequest {
  return {
    key: `face\u0000${character}`,
    character,
    font: {
      key: 'face',
      canvasFont: `400 96px ${family}, serif`,
      family: `${family}, serif`,
      weight: '400',
      style: 'normal',
      stretch: 'normal',
      variant: 'normal',
      kerning: 'auto',
      featureSettings: 'normal',
      variationSettings: 'normal',
      opticalSizing: 'auto',
      size: 16,
    },
  }
}

function slotOf({ key, character }: GlyphRequest): GlyphSlot {
  const box = { u0: 0, v0: 0, u1: 1, v1: 1, planeX0: 0, planeY0: 0, planeX1: 10, planeY1: 16 }
  return { key, character, fontKey: 'face', descent: 0, advance: 10, ...box }
}

function snapshotOf(text: string): DomLayoutSnapshot {
  const requests = [...new Set(text)].map(requestOf)
  const width = text.length * 10
  return {
    width,
    height: 20,
    glyphs: Array.from(text, (character, sequence) => ({
      glyphKey: `face\u0000${character}`,
      fontSize: 16,
      originX: sequence * 10,
      lineBottom: 2,
      advance: 10,
      block: 0,
      breakBefore: 'none',
      clip: [0, 0, width, 20],
      color: [1, 1, 1, 1],
      sequence,
      z: 1,
    })),
    rects: [],
    blocks: [{ left: 0, firstBaseline: 2, linePitch: 20, width, clip: [0, 0, width, 20] }],
    requests,
    atlasSignature: requests.map((request) => request.key).join(),
    lineCount: 1,
  }
}

function atlasOf(text = 'AB'): SdfAtlas {
  return {
    texture: new Texture(),
    width: 64,
    height: 64,
    pxRange: 8,
    bakeSize: 96,
    glyphs: new Map(Array.from(text, (ch) => [`face\u0000${ch}`, slotOf(requestOf(ch))])),
    mode: 'cpu',
    dispose: vi.fn<() => void>(),
  }
}

function slugBackend() {
  return {
    glyphs: new Map(),
    skippedKeys: new Set(),
    storageBytes: 0,
    covers: () => true,
    setGlyphEm: vi.fn(),
    createGeometry: () => ({ geometry: new InstancedBufferGeometry(), maxSequence: 0 }),
    createMaterial: () => ({
      tone: null,
      maxSequence: { value: 0 },
      setTone: () => true,
      setMotion: vi.fn(),
      setOpacity: vi.fn(),
      setClip: vi.fn(),
      dispose: vi.fn(),
    }),
    dispose: vi.fn(),
  }
}

/** Lets time pass on the page, and the lazy chunks it asks for load. */
async function pass(ms: number): Promise<void> {
  await vi.advanceTimersByTimeAsync(ms)
  for (let i = 0; i < 3; i++) {
    await vi.dynamicImportSettled()
    await vi.advanceTimersByTimeAsync(20)
  }
}

let resize: () => void
let warn: ReturnType<typeof vi.spyOn>
let source: HTMLElement

beforeEach((context) => {
  vi.useFakeTimers()
  // Warnings are given once per family and page.
  family = `Web${context.task.id}`
  warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  vi.spyOn(window, 'requestAnimationFrame').mockImplementation((run) =>
    window.setTimeout(() => {
      run(0)
    }, 16),
  )
  vi.spyOn(window, 'cancelAnimationFrame').mockImplementation((id) => {
    window.clearTimeout(id)
  })
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: ResizeObserverCallback) {
        resize = () => {
          callback([], this as unknown as ResizeObserver)
        }
      }
      observe = vi.fn()
      disconnect = vi.fn()
    },
  )
  mocks.snapshot.mockReset().mockImplementation((root) => snapshotOf(root.textContent || 'AB'))
  mocks.rasterize.mockReset().mockImplementation(async (doc, requests, options) => {
    await waitForFonts(doc, requests, options?.signal)
    const canvas = document.createElement('canvas')
    const glyphs = new Map(requests.map((request) => [request.key, slotOf(request)]))
    return { canvas, width: 64, height: 64, bakeSize: 96, pxRange: 8, glyphs }
  })
  mocks.buildAtlas.mockReset().mockImplementation(() => Promise.resolve(atlasOf()))
  mocks.buildSlug.mockReset().mockImplementation(async (_renderer, requests) => {
    await waitForFonts(document, requests as readonly GlyphRequest[])
    return slugBackend()
  })
  source = document.body.appendChild(document.createElement('p'))
  source.textContent = 'AB'
})

afterEach(() => {
  Reflect.deleteProperty(document, 'fonts')
  document.body.replaceChildren()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('waiting for web fonts', () => {
  it('settles for the fallback of a font that fails, with one warning per family', async () => {
    const fonts = FakeFontSet.install()
    const wait = waitForFonts(document, [requestOf('A'), requestOf('B')])
    fonts.settle(fonts.request(family), 'error')
    await wait
    await waitForFonts(document, [requestOf('C')])
    expect(warn).toHaveBeenCalledOnce()
    expect(warn).toHaveBeenCalledWith(expect.stringContaining(`${family}, serif`))
    expect(vi.getTimerCount()).toBe(0)
  })

  it('waits 3 s for a font that does not answer, once, and still waits for the next one', async () => {
    const fonts = FakeFontSet.install()
    fonts.request(family)
    const done = vi.fn()
    void waitForFonts(document, [requestOf('A')]).then(done)
    await vi.advanceTimersByTimeAsync(2999)
    expect(done).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(1)
    expect(done).toHaveBeenCalledOnce()
    expect(warn).toHaveBeenCalledOnce()

    // The text drawn or edited after that does not wait for it again.
    void waitForFonts(document, [requestOf('B')]).then(done)
    await vi.advanceTimersByTimeAsync(0)
    expect(done).toHaveBeenCalledTimes(2)

    family = 'Next'
    const next = fonts.request(family)
    void waitForFonts(document, [requestOf('A')]).then(done)
    await vi.advanceTimersByTimeAsync(2000)
    expect(done).toHaveBeenCalledTimes(2)
    fonts.settle(next, 'loaded')
    await vi.advanceTimersByTimeAsync(0)
    expect(done).toHaveBeenCalledTimes(3)
    expect(warn).toHaveBeenCalledOnce()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('rejects at once on abort and leaves no timer and no listener', async () => {
    FakeFontSet.install().request(family)
    const controller = new AbortController()
    const added = vi.spyOn(controller.signal, 'addEventListener')
    const removed = vi.spyOn(controller.signal, 'removeEventListener')
    const wait = waitForFonts(document, [requestOf('A')], controller.signal)
    const reason = new Error('no longer needed')
    const rejected = expect(wait).rejects.toBe(reason)
    controller.abort(reason)
    await rejected
    expect(added).toHaveBeenCalledOnce()
    expect(removed.mock.calls).toEqual(added.mock.calls)
    expect(vi.getTimerCount()).toBe(0)
    expect(warn).not.toHaveBeenCalled()
  })
})

describe('text whose web font fails or is late', () => {
  const kinds = {
    DomSdf: {
      create: () => DomSdf.create(renderer, source),
      builds: () => mocks.rasterize.mock.calls.length,
      hold: (until: Promise<void>) => {
        mocks.buildAtlas.mockImplementationOnce(() => until.then(() => atlasOf()))
      },
    },
    Text: {
      create: () => Text.create('AB', { renderer }),
      builds: () => mocks.rasterize.mock.calls.length,
      hold: (until: Promise<void>) => {
        mocks.buildAtlas.mockImplementationOnce(() => until.then(() => atlasOf()))
      },
    },
    DomSlug: {
      create: () => DomSlug.create(renderer, source, { outlineProvider: () => null }),
      builds: () => mocks.buildSlug.mock.calls.length,
      hold: (until: Promise<void>) => {
        mocks.buildSlug.mockImplementationOnce(async (_renderer, requests) => {
          await waitForFonts(document, requests as readonly GlyphRequest[])
          await until
          return slugBackend()
        })
      },
    },
  }

  describe.each(Object.entries(kinds))('%s', (_name, { create, builds, hold }) => {
    it('is drawn in the fallback font when the font fails', async () => {
      const fonts = FakeFontSet.install()
      const face = fonts.request(family)
      const created = create()
      await pass(10)
      fonts.settle(face, 'error')
      await pass(0)
      const text = await created
      expect(builds()).toBe(1)
      expect(text.children.length).toBeGreaterThan(0)
      text.dispose()
    })

    it('is drawn after 3 s without an answer and again when the font arrives', async () => {
      const fonts = FakeFontSet.install()
      const face = fonts.request(family)
      const created = create()
      await pass(3100)
      const text = await created
      expect(builds()).toBe(1)
      fonts.settle(face, 'loaded')
      await pass(100)
      expect(builds()).toBe(2)
      text.dispose()
    })

    it('is drawn again when the font arrives before the first build has ended', async () => {
      const fonts = FakeFontSet.install()
      const face = fonts.request(family)
      let release!: () => void
      hold(new Promise((resolve) => (release = resolve)))
      const created = create()
      await pass(3100)
      fonts.settle(face, 'loaded')
      release()
      await pass(0)
      const text = await created
      await pass(100)
      expect(builds()).toBe(2)
      text.dispose()
    })

    it('is drawn again although the resize for the font supersedes that build', async () => {
      const fonts = FakeFontSet.install()
      const text = await create()
      expect(builds()).toBe(1)
      let release!: () => void
      hold(new Promise((resolve) => (release = resolve)))
      fonts.settle(fonts.request(family), 'loaded')
      await pass(20)
      expect(builds()).toBe(2)
      resize()
      await pass(20)
      release()
      await pass(100)
      expect(builds()).toBe(3)
      // Drawn: the next edit needs no new glyphs.
      await text.rebuild()
      expect(builds()).toBe(3)
      text.dispose()
    })
  })

  describe.each([
    ['DomSdf', kinds.DomSdf.builds, () => DomSdf.create(renderer, source, { observe: false })],
    [
      'DomSlug',
      kinds.DomSlug.builds,
      () => DomSlug.create(renderer, source, { observe: false, outlineProvider: () => null }),
    ],
  ])('the first layout of a %s, which asks for the font', (_name, builds, create) => {
    /** The fallback font is 20 wide, the web font 30. */
    const start = () => {
      const fonts = FakeFontSet.install()
      const asked: ReturnType<FakeFontSet['request']>[] = []
      mocks.snapshot
        .mockImplementation(() => snapshotOf('ABB'))
        .mockImplementationOnce(() => {
          asked.push(fonts.request(family))
          return snapshotOf('AB')
        })
      const created = create()
      return { created, end: (as: 'loaded' | 'error') => fonts.settle(asked[0]!, as) }
    }

    it('is read again when the font arrives', async () => {
      const { created, end } = start()
      await pass(10)
      expect(mocks.snapshot).toHaveBeenCalledOnce()
      expect(builds()).toBe(0)
      end('loaded')
      await pass(0)
      const text = await created
      expect(mocks.snapshot).toHaveBeenCalledTimes(2)
      expect(builds()).toBe(1)
      expect(text.width).toBe(30)
      text.dispose()
    })

    it('is kept when the font fails', async () => {
      const { created, end } = start()
      await pass(10)
      end('error')
      await pass(0)
      const text = await created
      expect(mocks.snapshot).toHaveBeenCalledOnce()
      expect(text.width).toBe(20)
      text.dispose()
    })

    it('is kept when the element has left the page by then', async () => {
      const { created, end } = start()
      await pass(10)
      source.remove()
      end('loaded')
      await pass(0)
      const text = await created
      expect(mocks.snapshot).toHaveBeenCalledOnce()
      expect(text.width).toBe(20)
      text.dispose()
    })
  })

  it('redraws every item of a TextBatch once when the font arrives', async () => {
    const fonts = FakeFontSet.install()
    const face = fonts.request(family)
    const onChange = vi.fn()
    const created = TextBatch.create(renderer, [{ text: 'A' }, { text: 'B' }, { text: 'AB' }], {
      onChange,
    })
    await pass(3100)
    const batch = await created
    const first = batch.atlasTexture
    expect(batch.stats.glyphs).toBe(4)
    // An edit in the meantime does not wait again, and is part of the redraw.
    void batch.setText(1, 'BB')
    await pass(10)
    mocks.snapshot.mockClear()
    mocks.rasterize.mockClear()
    onChange.mockClear()

    fonts.settle(face, 'loaded')
    await pass(100)
    expect(mocks.snapshot.mock.calls.map(([el]) => el.textContent)).toEqual(['A', 'BB', 'AB'])
    expect(mocks.rasterize).toHaveBeenCalledOnce()
    expect(mocks.rasterize.mock.calls[0]![1].map((request) => request.character)).toEqual([
      'A',
      'B',
    ])
    expect(mocks.rasterize.mock.calls[0]![2]?.previousAtlas).toBeUndefined()
    expect(batch.atlasTexture).not.toBe(first)
    expect(batch.stats.glyphs).toBe(5)
    expect(onChange.mock.calls).toEqual([[batch, 'setText']])

    fonts.settle(fonts.request('Another'), 'loaded')
    await pass(100)
    expect(mocks.rasterize).toHaveBeenCalledOnce()
    batch.dispose()
  })

  it('draws every label of a batch at rest again in a late font', async () => {
    const fonts = FakeFontSet.install()
    const face = fonts.request(family)
    const created = TextBatch.create(renderer, [{ text: 'A' }, { text: 'B' }, { text: 'AB' }])
    await pass(3100)
    const batch = await created
    await pass(3100)
    await vi.dynamicImportSettled()
    await pass(100)
    mocks.snapshot.mockClear()
    fonts.settle(face, 'loaded')
    await pass(100)
    expect(mocks.snapshot.mock.calls.map(([el]) => el.textContent)).toEqual(['A', 'B', 'AB'])
    expect(batch.stats.glyphs).toBe(4)
    batch.dispose()
  })

  it('redraws a TextBatch whose font arrives before its first build has ended', async () => {
    const fonts = FakeFontSet.install()
    const face = fonts.request(family)
    let release!: () => void
    const until = new Promise<void>((resolve) => (release = resolve))
    mocks.buildAtlas.mockImplementationOnce(() => until.then(() => atlasOf()))
    const created = TextBatch.create(renderer, [{ text: 'AB' }])
    await pass(3100)
    fonts.settle(face, 'loaded')
    release()
    await pass(100)
    const batch = await created
    expect(mocks.rasterize).toHaveBeenCalledTimes(2)
    batch.dispose()
  })

  it.each([
    ['Text', () => Text.create('AB', { renderer })],
    ['TextBatch', () => TextBatch.create(renderer, [{ text: 'AB' }])],
  ])('redraws a %s whose font arrives between its wait and its first bake', async (_, create) => {
    const fonts = FakeFontSet.install()
    const face = fonts.request(family)
    const rasterize = mocks.rasterize.getMockImplementation()!
    // The layout was read in the fallback font.
    mocks.rasterize.mockImplementationOnce((...args) => {
      fonts.settle(face, 'loaded')
      return rasterize(...args)
    })
    const created = create()
    await pass(3100)
    const text = await created
    await pass(100)
    expect(mocks.rasterize).toHaveBeenCalledTimes(2)
    text.dispose()
  })

  it('redraws a TextBatch whose edit did not wait for a new font, once it arrives', async () => {
    const fonts = FakeFontSet.install()
    const batch = await TextBatch.create(renderer, [{ text: 'AB' }])
    expect(mocks.rasterize).toHaveBeenCalledOnce()
    const face = fonts.request(family)
    // The edit has all its glyphs, so nothing is baked for it.
    const edited = batch.setText(0, 'BA')
    await pass(3100)
    await edited
    expect(mocks.rasterize).toHaveBeenCalledOnce()
    fonts.settle(face, 'loaded')
    await pass(100)
    expect(mocks.rasterize).toHaveBeenCalledTimes(2)
    batch.dispose()
  })

  it('forgets the late font of a disposed TextBatch', async () => {
    const fonts = FakeFontSet.install()
    const face = fonts.request(family)
    const created = TextBatch.create(renderer, [{ text: 'AB' }])
    await pass(3100)
    const batch = await created
    batch.dispose()
    mocks.snapshot.mockClear()
    fonts.settle(face, 'loaded')
    await pass(100)
    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('stops a TextBatch that waits for a font as soon as its signal aborts', async () => {
    FakeFontSet.install().request(family)
    const controller = new AbortController()
    const created = TextBatch.create(renderer, [{ text: 'AB' }], { signal: controller.signal })
    const reason = new Error('left the page')
    const rejected = expect(created).rejects.toBe(reason)
    await pass(10)
    controller.abort(reason)
    await rejected
    expect(document.querySelector('[data-ultra-text-host]')).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
  })
})
