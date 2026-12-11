import { InstancedBufferGeometry, Texture, type WebGPURenderer } from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as RasterModule from '../src/atlas/rasterize.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  WindfoilOptions,
  WindfoilOutlineProvider,
} from '../src/types.js'
import type { WindfoilBackend } from '../src/windfoil/runtime.js'
import type * as TracedOutlinesModule from '../src/windfoil/tracedOutlines.js'

const mocks = vi.hoisted(() => ({
  snapshot: vi.fn<() => Promise<DomLayoutSnapshot>>(),
  rasterize: vi.fn(),
  buildAtlas: vi.fn(),
  buildWindfoil: vi.fn<(...args: unknown[]) => Promise<WindfoilBackend | null>>(),
  buildSlug: vi.fn<(...args: unknown[]) => Promise<WindfoilBackend | null>>(),
  tracers: [] as {
    provider: ReturnType<typeof vi.fn<WindfoilOutlineProvider>>
    clear: ReturnType<typeof vi.fn<() => void>>
    retain: ReturnType<typeof vi.fn<(keys: Iterable<string>) => void>>
  }[],
  trace: vi.fn(),
}))

vi.mock('../src/dom/snapshot.js', () => ({ collectDomSnapshot: mocks.snapshot }))
vi.mock('../src/atlas/rasterize.js', async (importOriginal) => ({
  ...(await importOriginal<typeof RasterModule>()),
  rasterizeGlyphAtlas: mocks.rasterize,
}))
vi.mock('../src/atlas/buildAtlas.js', () => ({ buildSdfAtlas: mocks.buildAtlas }))
vi.mock('../src/windfoil/runtime.js', () => ({ buildWindfoilBackend: mocks.buildWindfoil }))
vi.mock('../src/slug/runtime.js', () => ({ buildSlugBackend: mocks.buildSlug }))
vi.mock('../src/windfoil/tracedOutlines.js', () => ({ createTracedOutlineProvider: mocks.trace }))

import { DomSdf } from '../src/dom/DomSdf.js'
import { SdfTextMaterial } from '../src/text/SdfTextMaterial.js'

const renderer = {} as WebGPURenderer
const font = {
  key: 'face',
  canvasFont: '96px Test',
  family: 'Test',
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

function snapshot(characters = 'AB'): DomLayoutSnapshot {
  const requests = Array.from(characters, (character) => ({
    key: `face\u0000${character}`,
    character,
    font,
  }))
  return {
    width: 240,
    height: 120,
    glyphs: [],
    rects: [],
    blocks: [],
    requests,
    atlasSignature: requests.map((request) => request.key).join('\u0001'),
    lineCount: 1,
  }
}

function windfoilBackend(): WindfoilBackend {
  return {
    kind: 'windfoil',
    layered: false,
    companion: null,
    effects: null,
    color: null,
    sizeSwitch: null,
    motionOrdinals: () => new Float32Array(0),
    covers: () => false,
    primaryCovers: () => false,
    analyticCovers: () => false,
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
    createGeometry: () => ({ geometry: new InstancedBufferGeometry(), maxSequence: 0 }),
    reflowGeometry: () => 0,
    updateGeometry: () => 0,
    setGlyphEm: () => undefined,
    createMaterial: ({ maxSequence, motion }) =>
      new SdfTextMaterial({
        atlas: new Texture(),
        atlasWidth: 1,
        atlasHeight: 1,
        pxRange: 1,
        maxSequence,
        motion,
      }),
    dispose: vi.fn(),
  }
}

/** The options DomSdf handed the Windfoil runtime in its `call`-th build. */
function analyticOptions(call = 0): Record<string, unknown> {
  return mocks.buildWindfoil.mock.calls[call]![2] as Record<string, unknown>
}

function create(options: DomSdfOptions): Promise<DomSdf> {
  const source = document.body.appendChild(document.createElement('article'))
  return DomSdf.create(renderer, source, { observe: false, ...options })
}

beforeEach(() => {
  mocks.tracers.length = 0
  mocks.snapshot.mockReset()
  mocks.snapshot.mockImplementation(() => Promise.resolve(snapshot()))
  mocks.buildWindfoil.mockReset()
  mocks.buildWindfoil.mockImplementation(() => Promise.resolve(windfoilBackend()))
  mocks.buildSlug.mockReset()
  mocks.buildSlug.mockImplementation(() => Promise.resolve({ ...windfoilBackend(), kind: 'slug' }))
  mocks.trace.mockReset()
  mocks.trace.mockImplementation(() => {
    const tracer = {
      provider: vi.fn<WindfoilOutlineProvider>(() => null),
      clear: vi.fn<() => void>(),
      retain: vi.fn<(keys: Iterable<string>) => void>(),
    }
    mocks.tracers.push(tracer)
    return tracer
  })
})

afterEach(() => {
  document.body.replaceChildren()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('DomSdf without an outline provider', () => {
  it.each([['nope'], [42], [null], [{}]])(
    'rejects a provider that is not a function (%s) before allocating text resources',
    async (outlineProvider) => {
      await expect(
        create({
          textBackend: 'windfoil',
          windfoil: { outlineProvider } as unknown as WindfoilOptions,
        }),
      ).rejects.toThrow(
        new TypeError('DomSdf: textBackend "windfoil" requires windfoil.outlineProvider'),
      )
      await expect(
        create({
          textBackend: 'slug',
          slug: { outlineProvider } as unknown as WindfoilOptions,
        }),
      ).rejects.toThrow('DomSdf: textBackend "slug" requires slug.outlineProvider')
      expect(mocks.buildWindfoil).not.toHaveBeenCalled()
      expect(mocks.buildSlug).not.toHaveBeenCalled()
      expect(mocks.trace).not.toHaveBeenCalled()
      expect(mocks.rasterize).not.toHaveBeenCalled()
      expect(mocks.buildAtlas).not.toHaveBeenCalled()
    },
  )

  it('traces through one tracer per instance, from the source document, with sdf-glyphs by default', async () => {
    const domSdf = await create({ textBackend: 'windfoil', colorGlyphs: 'all' })
    expect(mocks.trace).toHaveBeenCalledExactlyOnceWith(document, { colorGlyphs: 'all' })
    const tracer = mocks.tracers[0]!
    expect(analyticOptions()).toEqual({ fallback: 'sdf-glyphs', outlineProvider: tracer.provider })
    // The frozen caller input stays as given.
    expect(domSdf.options.windfoil).toBeUndefined()

    await domSdf.rebuild({ atlas: true })
    expect(mocks.trace).toHaveBeenCalledOnce()
    expect(analyticOptions(1)).toEqual({ fallback: 'sdf-glyphs', outlineProvider: tracer.provider })
    domSdf.dispose()

    const kept = await create({
      textBackend: 'windfoil',
      windfoil: { fallback: 'sdf', sdfBelowPx: 12 },
    })
    expect(analyticOptions(2)).toEqual({
      fallback: 'sdf',
      sdfBelowPx: 12,
      outlineProvider: mocks.tracers[1]!.provider,
    })
    kept.dispose()
  })

  it('traces in the document that owns the source, as for a same-origin iframe', async () => {
    const frame = document.body.appendChild(document.createElement('iframe'))
    const owner = frame.contentDocument!
    expect(owner).not.toBe(document)
    const source = owner.body.appendChild(owner.createElement('article'))
    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      textBackend: 'windfoil',
    })
    expect(mocks.trace).toHaveBeenCalledExactlyOnceWith(owner, {})
    domSdf.dispose()
  })

  it('traces Slug text too, from the Slug options or else the Windfoil ones', async () => {
    const domSdf = await create({ textBackend: 'slug', windfoil: { fallback: 'sdf' } })
    expect(mocks.buildSlug.mock.calls[0]![2]).toEqual({
      fallback: 'sdf',
      outlineProvider: mocks.tracers[0]!.provider,
    })
    expect(domSdf.stats.textBackend).toBe('slug')
    domSdf.dispose()
    expect(mocks.tracers[0]!.clear).toHaveBeenCalledOnce()
  })

  it('leaves an explicit provider and its error fallback to the caller', async () => {
    const outlineProvider = vi.fn<WindfoilOutlineProvider>(() => null)
    const domSdf = await create({ textBackend: 'windfoil', windfoil: { outlineProvider } })
    expect(mocks.trace).not.toHaveBeenCalled()
    expect(analyticOptions()).toEqual({ outlineProvider })
    domSdf.dispose()
  })

  it('keeps traced outlines of the glyphs each committed capture shows', async () => {
    const domSdf = await create({ textBackend: 'windfoil' })
    const tracer = mocks.tracers[0]!
    expect(tracer.retain).toHaveBeenCalledOnce()
    expect([...tracer.retain.mock.calls[0]![0]]).toEqual(['face\u0000A', 'face\u0000B'])

    mocks.snapshot.mockImplementation(() => Promise.resolve(snapshot('BC')))
    await domSdf.rebuild()
    expect([...tracer.retain.mock.calls[1]![0]]).toEqual(['face\u0000B', 'face\u0000C'])

    // A failed build commits nothing and keeps what the cache holds.
    mocks.buildWindfoil.mockRejectedValueOnce(new Error('device lost'))
    mocks.snapshot.mockImplementation(() => Promise.resolve(snapshot('D')))
    await expect(domSdf.rebuild()).rejects.toThrow('device lost')
    expect(tracer.retain).toHaveBeenCalledTimes(2)
    domSdf.dispose()
  })

  it('traces again on a forced atlas rebuild, as after a webfont is replaced in place', async () => {
    const domSdf = await create({ textBackend: 'windfoil' })
    const tracer = mocks.tracers[0]!
    // A new glyph rebuilds the text data, and the outlines already traced stay cached.
    mocks.snapshot.mockImplementation(() => Promise.resolve(snapshot('ABC')))
    await domSdf.rebuild()
    expect(mocks.buildWindfoil).toHaveBeenCalledTimes(2)
    expect(tracer.clear).not.toHaveBeenCalled()

    // `atlas: true` promises fresh text data: nothing traced from the old face is reused.
    await domSdf.rebuild({ atlas: true })
    expect(mocks.buildWindfoil).toHaveBeenCalledTimes(3)
    expect(tracer.clear).toHaveBeenCalledOnce()
    expect(tracer.clear.mock.invocationCallOrder[0]).toBeLessThan(
      mocks.buildWindfoil.mock.invocationCallOrder[2]!,
    )
    domSdf.dispose()
  })

  it('clears the traced outlines when a font loads and when the instance is disposed', async () => {
    class FakeObserver {
      readonly observe = vi.fn()
      readonly disconnect = vi.fn()
    }
    vi.stubGlobal('ResizeObserver', FakeObserver)
    vi.stubGlobal('MutationObserver', FakeObserver)
    const requestFrame = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(7)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    const listeners = new Map<string, EventListener>()
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: {
        addEventListener: (type: string, listener: EventListener) => listeners.set(type, listener),
        removeEventListener: (type: string) => listeners.delete(type),
      },
    })

    const domSdf = await create({ textBackend: 'windfoil', observe: true })
    const tracer = mocks.tracers[0]!
    listeners.get('loadingdone')?.(new Event('loadingdone'))
    expect(tracer.clear).toHaveBeenCalledOnce()
    expect(requestFrame).toHaveBeenCalled()
    domSdf.dispose()
    expect(tracer.clear).toHaveBeenCalledTimes(2)
    domSdf.dispose()
    expect(tracer.clear).toHaveBeenCalledTimes(2)
    Reflect.deleteProperty(document, 'fonts')
  })

  it('allows TracedOutlines implementations with optional dispose alongside clear on Slug dispose', async () => {
    const dispose = vi.fn()
    mocks.trace.mockImplementationOnce(() => {
      const tracer = {
        provider: vi.fn<WindfoilOutlineProvider>(() => null),
        clear: vi.fn<() => void>(),
        retain: vi.fn<(keys: Iterable<string>) => void>(),
        dispose,
      }
      mocks.tracers.push(tracer)
      return tracer
    })
    const domSdf = await create({ textBackend: 'slug' })
    expect(mocks.tracers[0]!.clear).not.toHaveBeenCalled()
    domSdf.dispose()
    expect(mocks.tracers[0]!.clear).toHaveBeenCalledOnce()
  })

  it('terminates unclaimed prewarmed trace workers after idle timeout and compacts pinned sheet buffers on retain()', async () => {
    const actualTraced = await vi.importActual<typeof TracedOutlinesModule>(
      '../src/windfoil/tracedOutlines.js',
    )
    const { disposeTraceWorkerPool } = await import('../src/windfoil/trace/traceWorker.js')
    const terminated: number[] = []
    class IdleStubWorker {
      static count = 0
      readonly id = ++IdleStubWorker.count
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      postMessage = vi.fn(
        (req: { tiles: readonly unknown[]; slugTargetPiecesPerBand?: number }) => {
          const n = req.tiles.length
          const perGlyph = 600 // 2400 bytes per glyph -> >= 4096 bytes for 4 glyphs
          const pq = new Float32Array(n * perGlyph)
          const pb = new Float32Array(n * 4)
          const pc = new Int32Array(n)
          const slugC = new Float32Array(n * perGlyph)
          const slugR = new Uint32Array(n * 256)
          const slugM = new Int32Array(n * 6)
          const slugS = new Float64Array(n * 2)
          for (let i = 0; i < n; i++) {
            pc[i] = perGlyph
            pb[i * 4 + 2] = 10
            pb[i * 4 + 3] = 10
            slugM[i * 6] = perGlyph
            slugM[i * 6 + 1] = 256
            slugM[i * 6 + 2] = 1
            slugM[i * 6 + 3] = 1
            slugM[i * 6 + 4] = 1
            slugM[i * 6 + 5] = 1
          }
          queueMicrotask(() => {
            this.onmessage?.(
              new MessageEvent('message', {
                data: {
                  quadratics: pq,
                  bboxes: pb,
                  counts: pc,
                  ...(req.slugTargetPiecesPerBand
                    ? { slug: { c: slugC, r: slugR, m: slugM, s: slugS } }
                    : {}),
                },
              }),
            )
          })
        },
      )
      terminate = vi.fn(() => {
        terminated.push(this.id)
      })
    }

    const originalGetContext = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )
    const fakeCtx = {
      font: '64px Test',
      fillStyle: '#606060',
      textRendering: 'geometricPrecision',
      measureText: () => ({
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 20,
        actualBoundingBoxAscent: 20,
        actualBoundingBoxDescent: 4,
        fontBoundingBoxAscent: 24,
        fontBoundingBoxDescent: 6,
        width: 20,
      }),
      clearRect: () => undefined,
      fillText: () => undefined,
      getImageData: (_x: number, _y: number, w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
      }),
      save: () => undefined,
      translate: () => undefined,
      rotate: () => undefined,
      restore: () => undefined,
    }
    // Non-mocked descriptor so canUseWorkers(document) returns true.
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      value() {
        return fakeCtx
      },
    })
    vi.stubGlobal('Worker', IdleStubWorker)
    vi.useFakeTimers()
    try {
      // 1. Unclaimed prewarmed workers terminate automatically after 10s idle timeout.
      const handle = actualTraced.prewarmTraceWorkers(document, 2)
      expect(IdleStubWorker.count).toBe(2)
      expect(terminated).toEqual([])
      vi.advanceTimersByTime(10_000)
      expect(terminated).toHaveLength(2)
      handle.dispose()
      expect(terminated).toHaveLength(2)

      // 2. retain() compacts surviving views via .slice() when evicting most of a shared sheet buffer.
      const tracer = actualTraced.createTracedOutlineProvider(document, { size: 64 })
      const slugPrecompute = (tracer.provider as unknown as Record<symbol, unknown>)[
        Symbol.for('ultraTextSlugPrecompute')
      ] as (s: AbortSignal, t: number | null) => void
      const earlyMissing = (tracer.provider as unknown as Record<symbol, unknown>)[
        Symbol.for('ultraTextEarlyMissing')
      ] as (
        s: AbortSignal,
        cb:
          | ((
              missing: readonly { key: string }[],
              plain?: readonly { key: string }[],
              batchSize?: number,
            ) => void)
          | null,
      ) => void
      const ac = new AbortController()
      slugPrecompute(ac.signal, 4)
      let observedPlainCount = 0
      let observedBatchSize = 0
      earlyMissing(ac.signal, (_m, plain, batchSize) => {
        observedPlainCount = plain?.length ?? 0
        observedBatchSize = batchSize ?? 0
      })
      const reqs = ['A', 'B', 'C', 'D'].map((ch) => ({
        key: `face\u0000${ch}`,
        character: ch,
        font,
      }))
      const outlines = await Promise.all(
        reqs.map((r) => Promise.resolve(tracer.provider(r, ac.signal))),
      )
      expect(observedPlainCount).toBe(4)
      expect(observedBatchSize).toBe(4)

      const firstBefore = outlines[0]!
      const sharedQBuf = (firstBefore.quadratics as Float32Array).buffer
      expect(sharedQBuf.byteLength).toBe(4 * 600 * 4)
      const slugMap = (
        globalThis as Record<
          symbol,
          WeakMap<object, readonly [number, Float32Array, Uint32Array, ...unknown[]]> | undefined
        >
      )[Symbol.for('ultraTextPrecomputedSlugMap')]!
      const bandsBefore = slugMap.get(firstBefore)!
      expect(bandsBefore[1].buffer.byteLength).toBe(4 * 600 * 4)
      expect(bandsBefore[2].buffer.byteLength).toBe(4 * 256 * 4)

      // Retain only 1 of 4 glyphs (< 50% of >= 4096 B buffers) -> compacted onto detached slices.
      tracer.retain([reqs[0]!.key])
      const firstAfter = tracer.provider(reqs[0]!, ac.signal) as typeof firstBefore
      expect((firstAfter.quadratics as Float32Array).buffer).not.toBe(sharedQBuf)
      expect((firstAfter.quadratics as Float32Array).buffer.byteLength).toBe(600 * 4)
      const bandsAfter = slugMap.get(firstAfter)!
      expect(bandsAfter[1].buffer).not.toBe(bandsBefore[1].buffer)
      expect(bandsAfter[1].buffer.byteLength).toBe(600 * 4)
      expect(bandsAfter[2].buffer).not.toBe(bandsBefore[2].buffer)
      expect(bandsAfter[2].buffer.byteLength).toBe(256 * 4)
      tracer.clear()
    } finally {
      disposeTraceWorkerPool()
      vi.useRealTimers()
      if (originalGetContext) {
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalGetContext)
      }
    }
  })
})
