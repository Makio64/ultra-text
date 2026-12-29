import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { rasterizeGlyphAtlas } from '../src/atlas/rasterize.js'
import { precomputeVec4SlugGlyphBands, preprocessSlugGlyphs } from '../src/slug/preprocessCore.js'
import type { FontStyleSnapshot, GlyphRequest } from '../src/types.js'
import type * as OutlineModule from '../src/windfoil/trace/outline.js'
import {
  disposeTraceWorkerPool,
  prepareTraceWorker,
  traceSheetInWorker,
  warmTraceWorkerCount,
  type TraceWorkerPackedResult,
  type TraceWorkerRequest,
} from '../src/windfoil/trace/traceWorker.js'
import { createTracedOutlineProvider, prewarmTraceWorkers } from '../src/windfoil/tracedOutlines.js'
import {
  installFakeFonts,
  installFakeGlyphCanvas,
  type FakeGlyph,
} from './helpers/fake-glyph-canvas.js'

/** The working memory each trace was given, held weakly so it can be collected. */
const scratches = vi.hoisted(() => [] as WeakRef<object>[])

vi.mock('../src/windfoil/trace/outline.js', async (importOriginal) => {
  const actual = await importOriginal<typeof OutlineModule>()
  return {
    ...actual,
    traceCoverage(...args: Parameters<typeof actual.traceCoverage>) {
      if (args[2]) scratches.push(new WeakRef(args[2]))
      return actual.traceCoverage(...args)
    },
  }
})

const font: FontStyleSnapshot = {
  key: 'face',
  canvasFont: '600 96px Test',
  family: 'Test',
  weight: '600',
  style: 'normal',
  stretch: '75%',
  variant: 'normal',
  kerning: 'none',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 32,
}

const glyphs: Record<string, FakeGlyph> = {
  H: {
    boxes: [
      [0.1, 0, 0.2, 0.7],
      [0.2, 0.3, 0.5, 0.4],
      [0.5, 0, 0.6, 0.7],
    ],
    advance: 0.7,
  },
  I: { boxes: [[0.1, 0, 0.2, 0.7]], advance: 0.3 },
  '😀': { boxes: [[0.05, -0.1, 0.95, 0.8]], advance: 1, color: [250, 200, 40] },
  '©': { boxes: [[0.1, 0, 0.8, 0.7]], advance: 0.9 },
  '⠀': { boxes: [], advance: 0.5 },
  // Metrics that miss ink right of a 0.4 em advance: 0.4 em of it, then 1.1 em.
  J: { boxes: [[0, 0, 0.8, 0.7]], advance: 0.4, reported: [0, 0, 0.4, 0.7] },
  Q: { boxes: [[0, 0, 1.5, 0.7]], advance: 0.4, reported: [0, 0, 0.4, 0.7] },
}

function request(character: string, face: FontStyleSnapshot = font): GlyphRequest {
  return { key: `${face.key}\u0000${character}`, character, font: face }
}

function signal(): AbortSignal {
  return new AbortController().signal
}

/** Signed area of a closed quadratic chain, Y up: negative for clockwise. */
function areaOf(q: ArrayLike<number>): number {
  let area = 0
  for (let o = 0; o < q.length; o += 6) {
    const [x0, y0, cx, cy, x1, y1] = [q[o]!, q[o + 1]!, q[o + 2]!, q[o + 3]!, q[o + 4]!, q[o + 5]!]
    area += (x0 * y1 - x1 * y0) / 2 - ((x0 - cx) * (y1 - cy) - (x1 - cx) * (y0 - cy)) / 3
  }
  return area
}

function contourCount(q: ArrayLike<number>): number {
  let count = 0
  for (let o = 0; o < q.length; o += 6) {
    if (o === 0 || q[o] !== q[o - 2] || q[o + 1] !== q[o - 1]) count++
  }
  return count
}

let fonts: ReturnType<typeof installFakeFonts>

beforeEach(() => {
  fonts = installFakeFonts()
})

afterEach(() => {
  disposeTraceWorkerPool()
  fonts.restore()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('traced outline provider', () => {
  it('draws with the captured canvas font at the trace size, its stretch and kerning, once loaded', async () => {
    const canvas = installFakeGlyphCanvas(glyphs)
    let drawsAtLoad = -1
    fonts.fonts.load.mockImplementation((face: string, text: string) => {
      fonts.loads.push([face, text])
      drawsAtLoad = canvas.draws.length
      return Promise.resolve([])
    })
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const traced = await Promise.all([provider(request('H'), scope), provider(request('I'), scope)])

    expect(traced.every((outline) => outline !== null)).toBe(true)
    // One batch: one load per font, with every character of the batch, before any drawing.
    expect(fonts.loads).toEqual([['600 256px Test', 'HI']])
    expect(drawsAtLoad).toBe(0)
    expect(canvas.draws.map(({ text }) => text)).toEqual(['H', 'I'])
    for (const draw of canvas.draws) {
      expect(draw).toMatchObject({
        font: '600 256px Test',
        stretch: 'condensed',
        kerning: 'none',
        fill: '#606060',
        rendering: 'geometricPrecision',
      })
    }
    // The bake canvas leaves the document with its batch.
    expect(document.documentElement.querySelector('canvas')).toBeNull()
  })

  it('keeps localized CJK forms apart across fonts, clusters and reused canvases', async () => {
    const canvas = installFakeGlyphCanvas({ ...glyphs, 骨: glyphs['H']!, นี้: glyphs['I']! })
    const { provider } = createTracedOutlineProvider(document)
    const local = (language: string) => request('骨', { ...font, key: language, language })
    const thai: GlyphRequest = {
      ...request('นี้'),
      shaping: { direction: 'ltr', language: 'th', letterSpacing: 0, wordSpacing: 0 },
    }
    for (const list of [
      [local('ja'), local('zh-Hant')],
      [thai, local('zh-Hans')],
      [request('H')],
    ]) {
      const scope = signal()
      await Promise.all(list.map((r) => Promise.resolve(provider(r, scope))))
    }
    expect(canvas.draws.map(({ text, language }) => [text, language]).sort()).toEqual(
      [
        ['骨', 'ja'],
        ['骨', 'zh-Hant'],
        ['นี้', 'th'],
        ['骨', 'zh-Hans'],
        ['H', 'und'],
      ].sort(),
    )
  })

  it('isolates concurrent language batches and returns one empty canvas for reuse', async () => {
    const log = installFakeGlyphCanvas({ 直: glyphs['H']!, 花: glyphs['I']!, 骨: glyphs['H']! })
    const seen = new Set<HTMLCanvasElement>()
    log.onDraw = () => document.querySelectorAll('canvas').forEach((c) => seen.add(c))
    const tracer = createTracedOutlineProvider(document, { size: 64, sliceMs: 0 })
    const ja = { ...font, key: 'ja', language: 'ja' }
    const scope = signal()
    await Promise.all([
      tracer.provider(request('直', ja), scope),
      tracer.provider(request('花', ja), scope),
      tracer.provider(request('骨', { ...font, key: 'zh-Hant', language: 'zh-Hant' }), signal()),
    ])
    expect(log.draws.filter((d) => d.language === 'ja').map((d) => d.text)).toEqual(['直', '花'])
    expect(seen.size).toBe(2)
    tracer.clear()
    await tracer.provider(request('花', ja), signal())
    expect(seen.size).toBe(2)
    for (const canvas of seen) {
      expect(canvas).toMatchObject({ width: 0, height: 0, isConnected: false })
    }
  })

  it('releases its canvas when context creation throws and allows a later retry', async () => {
    const { provider } = createTracedOutlineProvider(document)
    const failed: HTMLCanvasElement[] = []
    const getContext = vi
      .spyOn(HTMLCanvasElement.prototype, 'getContext')
      .mockImplementationOnce(function (this: HTMLCanvasElement) {
        failed.push(this)
        throw new Error('context allocation failed')
      })
    await expect(provider(request('H'), signal())).rejects.toThrow('context allocation failed')
    expect(failed[0]).toMatchObject({ width: 0, height: 0, isConnected: false })
    getContext.mockRestore()
    installFakeGlyphCanvas(glyphs)
    expect((await provider(request('H'), signal()))?.quadratics.length).toBeGreaterThan(0)
  })

  it('draws a shaped cluster with its direction, language and spacing, and leaves line slices to SDF', async () => {
    const canvas = installFakeGlyphCanvas({
      ...glyphs,
      سلا: { boxes: [[0.05, 0, 1.2, 0.6]], advance: 1.25 },
    })
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const shaping = {
      direction: 'rtl',
      language: 'ar',
      letterSpacing: 0.125,
      wordSpacing: 0,
    } as const
    const cluster: GlyphRequest = {
      key: 'face\u0000\u0001rtl\u0001ar\u00010.125\u00010\u0001سلا',
      character: 'سلا',
      font,
      shaping,
    }
    const slice: GlyphRequest = {
      ...cluster,
      key: `${cluster.key}\u0002`,
      shaping: { ...shaping, slice: [0, 0.5] },
    }
    const [plain, shaped, tile] = await Promise.all([
      provider(request('H'), scope),
      provider(cluster, scope),
      provider(slice, scope),
    ])

    expect(plain).not.toBeNull()
    expect(shaped?.quadratics.length).toBeGreaterThan(0)
    expect(tile).toBeNull()
    const draws = canvas.draws.filter(({ text }) => text === 'سلا')
    expect(draws.length).toBeGreaterThan(0)
    for (const draw of draws) {
      // An eighth of an em at the 256 px trace size.
      expect(draw).toMatchObject({
        direction: 'rtl',
        language: 'ar',
        letterSpacing: '32px',
        wordSpacing: '0px',
      })
    }
    for (const draw of canvas.draws.filter(({ text }) => text === 'H')) {
      expect(draw).toMatchObject({ direction: 'inherit', language: 'und', letterSpacing: '0px' })
    }
  })

  it('traces the glyph in the SDF slot metrics, TrueType winding and the exact area', async () => {
    installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const outline = (await provider(request('H'), signal()))!

    expect(outline.unitsPerEm).toBe(256)
    // The descent rasterizeGlyphAtlas gives the slot of the same glyph, in em.
    const atlas = await rasterizeGlyphAtlas(document, [request('H')], { bakeSize: 96 })
    const slot = atlas.glyphs.get(request('H').key)!
    expect(outline.descent / outline.unitsPerEm).toBeCloseTo(-slot.descent / 96, 12)
    expect(outline.ascent).toBeCloseTo((Math.round(1.07 * 96) * 256) / 96, 9)
    expect(contourCount(outline.quadratics)).toBe(1)
    const area = areaOf(outline.quadratics)
    expect(area).toBeLessThan(0)
    expect(Math.abs(-area / (0.17 * 256 * 256) - 1)).toBeLessThan(0.005)
    const expected = [0.1, 0, 0.6, 0.7].map((value) => value * 256)
    for (const [index, value] of expected.entries()) {
      expect(outline.bbox[index]).toBeCloseTo(value, 1)
    }
  })

  it('sends colour ink to the SDF companion and traces candidates drawn in the fill', async () => {
    const canvas = installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const [emoji, copyright] = await Promise.all([
      provider(request('😀'), scope),
      provider(request('©'), scope),
    ])
    expect(emoji).toBeNull()
    expect(copyright?.quadratics.length).toBeGreaterThan(0)
    // Both candidates are drawn in white and in black; only the monochrome one is traced.
    expect(canvas.draws.map(({ text, fill }) => `${text}${fill}`)).toEqual([
      '😀#ffffff',
      '😀#000000',
      '©#ffffff',
      '©#000000',
      '©#606060',
    ])

    const none = installFakeGlyphCanvas(glyphs)
    const traced = createTracedOutlineProvider(document, { colorGlyphs: 'none' })
    expect((await traced.provider(request('😀'), signal()))?.quadratics.length).toBeGreaterThan(0)
    expect(none.draws.map(({ fill }) => fill)).toEqual(['#606060'])
  })

  it('gives a glyph without ink an empty outline, never a box', async () => {
    installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const [blank, letter] = await Promise.all([
      provider(request('⠀'), scope),
      provider(request('I'), scope),
    ])
    expect(blank).toEqual({
      unitsPerEm: 256,
      ascent: letter!.ascent,
      descent: letter!.descent,
      bbox: [0, 0, 0, 0],
      quadratics: new Float32Array(0),
    })
  })

  it('draws a glyph again with half an em more room when its metrics miss some ink', async () => {
    const canvas = installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const outline = (await provider(request('J'), signal()))!

    // Clipped in the box its metrics gave, then whole with 128 trace px more all round.
    expect(canvas.draws.map(({ text, x }) => `${text}@${x}`)).toEqual(['J@8', 'J@136'])
    expect(contourCount(outline.quadratics)).toBe(1)
    expect(Math.abs(-areaOf(outline.quadratics) / (0.56 * 256 * 256) - 1)).toBeLessThan(0.005)
    const expected = [0, 0, 0.8, 0.7].map((value) => value * 256)
    for (const [index, value] of expected.entries()) {
      expect(outline.bbox[index]).toBeCloseTo(value, 1)
    }
  })

  it('resolves null for ink past even the retried box, for the SDF companion, never clipped', async () => {
    const canvas = installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const [clipped, letter] = await Promise.all([
      provider(request('Q'), scope),
      provider(request('I'), scope),
    ])
    expect(clipped).toBeNull()
    expect(letter?.quadratics.length).toBeGreaterThan(0)
    expect(canvas.draws.map(({ text }) => text)).toEqual(['Q', 'Q', 'I'])
  })

  it('resolves null for a font the canvas rejects, and for every glyph without a 2D canvas', async () => {
    const canvas = installFakeGlyphCanvas(glyphs, { accepts: (face) => !face.includes('Broken') })
    const broken = { ...font, key: 'broken', canvasFont: '400 96px Broken' }
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const [rejected, kept] = await Promise.all([
      provider(request('H', broken), scope),
      provider(request('H'), scope),
    ])
    expect(rejected).toBeNull()
    expect(kept).not.toBeNull()
    expect(canvas.draws.every((draw) => draw.font === '600 256px Test')).toBe(true)

    const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    const calls = getContext.mock.calls.length
    const blind = createTracedOutlineProvider(document)
    expect(await blind.provider(request('H'), signal())).toBeNull()
    // Not cached: a later build tries again.
    expect(await blind.provider(request('H'), signal())).toBeNull()
    expect(getContext.mock.calls.length - calls).toBe(2)
    expect(document.documentElement.querySelector('canvas')).toBeNull()
  })

  it('caches per key until clear() or retain(), but not what it traced before the font was ready', async () => {
    const canvas = installFakeGlyphCanvas(glyphs)
    const traced = createTracedOutlineProvider(document)
    const scope = signal()
    const [first] = await Promise.all([
      traced.provider(request('H'), scope),
      traced.provider(request('I'), scope),
    ])
    // Cached results return synchronously, as the same objects.
    expect(traced.provider(request('H'), scope)).toBe(first)
    expect(canvas.draws).toHaveLength(2)

    traced.retain([request('I').key])
    expect(traced.provider(request('I'), scope)).not.toBeInstanceOf(Promise)
    const again = traced.provider(request('H'), scope)
    expect(again).toBeInstanceOf(Promise)
    expect(await again).not.toBe(first)

    traced.clear()
    expect(traced.provider(request('I'), scope)).toBeInstanceOf(Promise)

    fonts.fonts.check.mockReturnValue(false)
    const loading = createTracedOutlineProvider(document)
    await loading.provider(request('H'), scope)
    expect(loading.provider(request('H'), scope)).toBeInstanceOf(Promise)
  })

  it('drops results traced before clear() from the cache', async () => {
    installFakeGlyphCanvas(glyphs)
    const traced = createTracedOutlineProvider(document)
    const pending = traced.provider(request('H'), signal())
    // A font load lands while the batch is in flight.
    traced.clear()
    expect(await pending).not.toBeNull()
    expect(traced.provider(request('H'), signal())).toBeInstanceOf(Promise)
  })

  it('traces one batch per task and signal', async () => {
    installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    await Promise.all([
      provider(request('H'), scope),
      provider(request('I'), signal()),
      provider(request('©'), scope),
    ])
    expect(fonts.loads).toEqual([
      ['600 256px Test', 'H©'],
      ['600 256px Test', 'I'],
    ])
  })

  it('gives each batch its own working memory, shared by its glyphs and released after it', async () => {
    installFakeGlyphCanvas(glyphs)
    setFlagsFromString('--expose-gc')
    const gc = runInNewContext('gc') as () => void
    scratches.length = 0
    const traced = createTracedOutlineProvider(document)
    const scope = signal()
    const [first] = await Promise.all([
      traced.provider(request('H'), scope),
      traced.provider(request('I'), scope),
    ])
    await traced.provider(request('©'), signal())
    const same = (a: number, b: number): boolean => scratches[a]!.deref() === scratches[b]!.deref()
    expect(scratches).toHaveLength(3)
    // The glyphs of a batch reuse its scratch; the next batch grows its own.
    expect(same(0, 1)).toBe(true)
    expect(same(1, 2)).toBe(false)

    // Once its batches are done, the tracer keeps none of it while it lives on.
    await new Promise((resolve) => setTimeout(resolve, 0))
    gc()
    expect(scratches.map((scratch) => scratch.deref() === undefined)).toEqual([true, true, true])
    expect(traced.provider(request('H'), scope)).toBe(first)
  })

  it('throws for an aborted signal and stops between glyphs when aborted mid-batch', async () => {
    const canvas = installFakeGlyphCanvas(glyphs)
    const { provider } = createTracedOutlineProvider(document)
    const aborted = new AbortController()
    aborted.abort(new Error('superseded'))
    expect(() => provider(request('H'), aborted.signal)).toThrow('superseded')

    const controller = new AbortController()
    canvas.onDraw = () => {
      controller.abort(new Error('rebuilt'))
    }
    const batch = Promise.all([
      provider(request('H'), controller.signal),
      provider(request('I'), controller.signal),
    ])
    await expect(batch).rejects.toThrow('rebuilt')
    // The glyph being traced finishes; the next one is never drawn.
    expect(canvas.draws.map(({ text }) => text)).toEqual(['H'])
    expect(document.documentElement.querySelector('canvas')).toBeNull()
  })

  it('yields to the page between glyphs once a slice has run for 8 ms', async () => {
    installFakeGlyphCanvas(glyphs)
    let now = 0
    vi.spyOn(performance, 'now').mockImplementation(() => (now += 10))
    let yields = 0
    const Channel = globalThis.MessageChannel
    vi.stubGlobal(
      'MessageChannel',
      class extends Channel {
        constructor() {
          super()
          yields++
        }
      },
    )
    const { provider } = createTracedOutlineProvider(document)
    const scope = signal()
    const outlines = await Promise.all([
      provider(request('H'), scope),
      provider(request('I'), scope),
    ])
    expect(outlines.every((outline) => outline !== null)).toBe(true)
    // One yield after each glyph that ended a slice.
    expect(yields).toBe(2)
  })

  it('disables MessageChannel yields when sliceMs is non-finite or non-positive', async () => {
    installFakeGlyphCanvas(glyphs)
    let now = 0
    vi.spyOn(performance, 'now').mockImplementation(() => (now += 10))
    let yields = 0
    const Channel = globalThis.MessageChannel
    vi.stubGlobal(
      'MessageChannel',
      class extends Channel {
        constructor() {
          super()
          yields++
        }
      },
    )
    for (const sliceMs of [Infinity, 0, -1]) {
      const { provider } = createTracedOutlineProvider(document, { sliceMs })
      const scope = signal()
      const outlines = await Promise.all([
        provider(request('H'), scope),
        provider(request('I'), scope),
      ])
      expect(outlines.every((outline) => outline !== null)).toBe(true)
    }
    expect(yields).toBe(0)
  })
})

class FakeTraceWorker {
  static instances: FakeTraceWorker[] = []
  onmessage: ((event: MessageEvent<unknown>) => void) | null = null
  onerror: ((event: ErrorEvent) => void) | null = null
  onmessageerror: (() => void) | null = null
  terminate = vi.fn()
  postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
    structuredClone(data, { transfer })
  })
  constructor() {
    FakeTraceWorker.instances.push(this)
  }
}

describe('outline trace worker pool & sharding', () => {
  it('pools up to 4 warm workers, handles idle timeout, and cleans up on abort/error', async () => {
    vi.useFakeTimers()
    FakeTraceWorker.instances = []
    vi.stubGlobal('Worker', FakeTraceWorker)

    const mask = new Uint8ClampedArray(16 * 16 * 4)
    const req = (rgba: Uint8ClampedArray): TraceWorkerRequest => ({
      rgba,
      rowStride: 64,
      tolerance: 0.25,
      tiles: [{ x: 0, y: 0, originX: 2, baselineY: 14, width: 16, height: 16 }],
    })
    const expected = [
      { quadratics: new Float32Array([0, 0, 1, 1, 2, 2]), bbox: [0, 0, 2, 2] as const },
    ]

    const p1 = traceSheetInWorker(req(mask))
    expect(mask.byteLength).toBe(0)
    const w1 = FakeTraceWorker.instances[0]!
    w1.onmessage!(new MessageEvent('message', { data: expected }))
    await expect(p1).resolves.toEqual(expected)
    expect(w1.terminate).not.toHaveBeenCalled()

    // Sequential call reuses warm worker without spawning another.
    const mask2 = new Uint8ClampedArray(16 * 16 * 4)
    const p2 = traceSheetInWorker(req(mask2))
    expect(FakeTraceWorker.instances).toHaveLength(1)
    w1.onmessage!(new MessageEvent('message', { data: expected }))
    await expect(p2).resolves.toEqual(expected)

    // Idle timeout terminates pooled worker.
    vi.advanceTimersByTime(10_000)
    expect(w1.terminate).toHaveBeenCalledOnce()

    // Abort terminates immediately with exact reason.
    const ac = new AbortController()
    const p3 = traceSheetInWorker(req(new Uint8ClampedArray(16 * 16 * 4)), ac.signal)
    const w2 = FakeTraceWorker.instances[1]!
    const reason = new DOMException('cancelled', 'AbortError')
    ac.abort(reason)
    await expect(p3).rejects.toBe(reason)
    expect(w2.terminate).toHaveBeenCalledOnce()

    // Invalid response terminates rather than repooling.
    const p4 = traceSheetInWorker(req(new Uint8ClampedArray(16 * 16 * 4)))
    const w3 = FakeTraceWorker.instances[2]!
    w3.onmessage!(
      new MessageEvent('message', { data: [{ quadratics: 'bad', bbox: [0, 0, 1, 1] }] }),
    )
    await expect(p4).rejects.toThrow(/Invalid outline trace worker result/)
    expect(w3.terminate).toHaveBeenCalledOnce()

    // Prepared worker surfaces early error cleanly.
    const prepared = prepareTraceWorker()!
    const w4 = FakeTraceWorker.instances[3]!
    w4.onerror!(new ErrorEvent('error', { message: 'CSP blocked', cancelable: true }))
    const kept = new Uint8ClampedArray(16 * 16 * 4)
    await expect(traceSheetInWorker(req(kept), undefined, prepared)).rejects.toThrow('CSP blocked')
    expect(kept.byteLength).toBe(1024)
    expect(w4.terminate).toHaveBeenCalledOnce()
  })

  it('executes traceOutline.worker module with exact traceCoverage parity', async () => {
    const { traceCoverage } = await import('../src/windfoil/trace/outline.js')
    const posted: {
      value: { quadratics: Float32Array; bboxes: Float32Array; counts: Int32Array }
      transfer: ArrayBuffer[]
    }[] = []
    vi.stubGlobal('onmessage', null)
    vi.stubGlobal(
      'postMessage',
      (
        value: { quadratics: Float32Array; bboxes: Float32Array; counts: Int32Array },
        transfer: ArrayBuffer[],
      ) => posted.push({ value, transfer }),
    )
    vi.resetModules()
    await import('../src/windfoil/trace/traceOutline.worker.js')
    const handler = (
      globalThis as unknown as { onmessage: (event: { data: TraceWorkerRequest }) => void }
    ).onmessage

    const sheetW = 64
    const sheetH = 32
    const rgba = new Uint8ClampedArray(sheetW * sheetH * 4)
    for (let y = 4; y < 20; y++) {
      for (let x = 6; x < 18; x++) rgba[(y * sheetW + x) * 4 + 3] = 255
    }
    const expected = traceCoverage(
      {
        alpha: rgba,
        width: 24,
        height: 24,
        stride: 4,
        offset: (2 * sheetW + 2) * 4 + 3,
        rowStride: sheetW * 4,
        originX: 4,
        baselineY: 20,
      },
      0.25,
    )

    rgba[(2 * sheetW + 30) * 4 + 3] = 255
    handler({
      data: {
        rgba,
        rowStride: sheetW * 4,
        tolerance: 0.25,
        tiles: [
          { x: 2, y: 2, originX: 4, baselineY: 20, width: 24, height: 24 },
          { x: 30, y: 2, originX: 4, baselineY: 20, width: 24, height: 24 },
        ],
      },
    })
    expect(posted).toHaveLength(1)
    const res = posted[0]!.value
    expect(Array.from(res.bboxes)).toEqual([...expected.bbox, 0, 0, 0, 0])
    expect(Array.from(res.counts)).toEqual([expected.quadratics.length, -1])
    expect(res.quadratics).toEqual(expected.quadratics)
    expect(posted[0]!.transfer).toEqual([
      res.bboxes.buffer,
      res.counts.buffer,
      res.quadratics.buffer,
    ])
  })

  it('shards cold batches across workers with 0 quad difference vs main thread, respects worker: false, and falls back on worker failure', async () => {
    const { traceCoverage } = await import('../src/windfoil/trace/outline.js')
    // Build a 16-glyph batch so sharding activates across min(4, hardwareConcurrency) workers.
    const batchGlyphs: Record<string, FakeGlyph> = {}
    const chars = 'ABCDEFGHIJKLMNOP'.split('')
    for (let i = 0; i < chars.length; i++) {
      const pad = 0.05 + (i % 4) * 0.03
      batchGlyphs[chars[i]!] = {
        boxes: [[pad, 0, 0.55 + (i % 3) * 0.05, 0.68]],
        advance: 0.7,
      }
    }

    // Install a non-spied getContext so sheet packing + worker sharding runs.
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const installUnspiedCanvas = () => {
      const log = installFakeGlyphCanvas(batchGlyphs)
      const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
        this: HTMLCanvasElement,
        ...args: unknown[]
      ) => unknown
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        writable: true,
        value: function (this: HTMLCanvasElement, ...args: unknown[]) {
          return spiedGetContext.apply(this, args)
        },
      })
      return log
    }

    try {
      vi.stubGlobal('navigator', { hardwareConcurrency: 4 })

      // 1. Main-thread baseline (`worker: false`), never constructs Worker.
      const ctorCalls: number[] = []
      class CountingRunnerWorker extends FakeTraceWorker {
        constructor() {
          super()
          ctorCalls.push(1)
        }
        override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
          const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
          queueMicrotask(() => {
            const out = cloned.tiles.map((tile) =>
              traceCoverage(
                {
                  alpha: cloned.rgba,
                  width: tile.width,
                  height: tile.height,
                  stride: 4,
                  offset: tile.y * cloned.rowStride + tile.x * 4 + 3,
                  rowStride: cloned.rowStride,
                  originX: tile.originX,
                  baselineY: tile.baselineY,
                },
                cloned.tolerance,
              ),
            )
            const outTransfers = out
              .filter((o) => o.quadratics.byteLength > 0)
              .map((o) => o.quadratics.buffer)
            const msgData = structuredClone(out, { transfer: outTransfers })
            this.onmessage?.(new MessageEvent('message', { data: msgData }))
          })
        })
      }
      vi.stubGlobal('Worker', CountingRunnerWorker)
      installUnspiedCanvas()

      const mainTracer = createTracedOutlineProvider(document, { size: 64, worker: false })
      const mainScope = signal()
      const mainOutlines = await Promise.all(
        chars.map((ch) => Promise.resolve(mainTracer.provider(request(ch), mainScope))),
      )
      expect(ctorCalls).toHaveLength(0)

      // 2. Worker-sharded (`worker: true`, default): spawns up to 4 workers (16 / 6 = 2 shards; 24+ -> 4)
      FakeTraceWorker.instances = []
      const workerTracer = createTracedOutlineProvider(document, { size: 64 })
      const workerScope = signal()
      const workerOutlines = await Promise.all(
        chars.map((ch) => Promise.resolve(workerTracer.provider(request(ch), workerScope))),
      )
      expect(ctorCalls.length).toBeGreaterThanOrEqual(2)
      expect(ctorCalls.length).toBeLessThanOrEqual(4)
      for (let i = 0; i < chars.length; i++) {
        expect(workerOutlines[i]).toEqual(mainOutlines[i])
      }

      // 3. Worker failure after pixel transfer triggers clean redraw fallback with exact parity.
      disposeTraceWorkerPool()
      class FailingWorker extends FakeTraceWorker {
        override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
          structuredClone(data, { transfer })
          queueMicrotask(() => {
            this.onerror?.(new ErrorEvent('error', { message: 'worker crashed' }))
          })
        })
      }
      vi.stubGlobal('Worker', FailingWorker)
      const fallbackTracer = createTracedOutlineProvider(document, { size: 64 })
      const fallbackScope = signal()
      const fallbackOutlines = await Promise.all(
        chars.map((ch) => Promise.resolve(fallbackTracer.provider(request(ch), fallbackScope))),
      )
      for (let i = 0; i < chars.length; i++) {
        expect(fallbackOutlines[i]).toEqual(mainOutlines[i])
      }

      // 4. Abort while workers are running terminates workers without falling back to main thread.
      disposeTraceWorkerPool()
      FakeTraceWorker.instances = []
      let mainTraceCalls = 0
      class HangingWorker extends FakeTraceWorker {
        override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
          structuredClone(data, { transfer })
        })
      }
      vi.stubGlobal('Worker', HangingWorker)
      const abortTracer = createTracedOutlineProvider(document, { size: 64 })
      const controller = new AbortController()
      const beforeScratches = scratches.length
      const pending = Promise.all(
        chars.map((ch) => Promise.resolve(abortTracer.provider(request(ch), controller.signal))),
      )
      // Wait one microtask for sheet rasterization + postMessage to start workers.
      await Promise.resolve()
      await Promise.resolve()
      controller.abort(new DOMException('superseded', 'AbortError'))
      await expect(pending).rejects.toThrow('superseded')
      mainTraceCalls = scratches.length - beforeScratches
      expect(mainTraceCalls).toBe(0)
      expect(FakeTraceWorker.instances.every((w) => w.terminate.mock.calls.length === 1)).toBe(true)
    } finally {
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('sends full trace sheets before short spills and reuses the workers without yielding', async () => {
    const original = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')!
    // Four equally sized glyphs fit on each 2048-square sheet. Two shards cover 17 glyphs.
    const context = {
      measureText: () => ({
        actualBoundingBoxRight: 900,
        actualBoundingBoxAscent: 900,
        fontBoundingBoxAscent: 900,
        fontBoundingBoxDescent: 124,
      }),
      clearRect: vi.fn(),
      fillText: vi.fn(),
      getImageData: () => ({ data: new Uint8ClampedArray(4) }),
    }
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      ...original,
      value: () => context,
    })
    const posted: number[] = []
    class SheetWorker extends FakeTraceWorker {
      override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const { tiles } = structuredClone(data, { transfer }) as TraceWorkerRequest
        posted.push(tiles.length)
        const reply: TraceWorkerPackedResult = {
          counts: new Int32Array(tiles.length),
          quadratics: new Float32Array(0),
          bboxes: new Float32Array(tiles.length * 4),
        }
        queueMicrotask(() => this.onmessage?.(new MessageEvent('message', { data: reply })))
      })
    }
    try {
      FakeTraceWorker.instances = []
      vi.stubGlobal('Worker', SheetWorker)
      vi.stubGlobal('navigator', { hardwareConcurrency: 2 })
      const { provider } = createTracedOutlineProvider(document, { size: 1024, sliceMs: 0 })
      const scope = signal()
      const batch = Array.from({ length: 17 }, (_, i) => request(String.fromCharCode(0x4e00 + i)))
      await Promise.all(batch.map((r) => Promise.resolve(provider(r, scope))))
      expect(posted).toEqual([4, 4, 4, 4, 1])
      expect(FakeTraceWorker.instances).toHaveLength(2)
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', original)
    }
  })

  it('retries clipped glyphs after the worker replies and caches the final outlines', async () => {
    const original = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')!
    const canvas = installFakeGlyphCanvas(glyphs)
    const getContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      ...original,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return getContext.apply(this, args)
      },
    })
    class ClippedWorker extends FakeTraceWorker {
      override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const { tiles } = structuredClone(data, { transfer }) as TraceWorkerRequest
        const reply: TraceWorkerPackedResult = {
          quadratics: new Float32Array(0),
          counts: new Int32Array(tiles.length).fill(-1),
          bboxes: new Float32Array(tiles.length * 4),
        }
        queueMicrotask(() => this.onmessage?.(new MessageEvent('message', { data: reply })))
      })
    }

    try {
      vi.stubGlobal('Worker', ClippedWorker)
      const { provider } = createTracedOutlineProvider(document, { size: 64 })
      const scope = signal()
      const [recovered, missing] = await Promise.all([
        provider(request('J'), scope),
        provider(request('Q'), scope),
      ])
      expect(recovered?.bbox[2]).toBeCloseTo(0.8 * 64, 1)
      expect(missing).toBeNull()
      expect(provider(request('J'), signal())).toBe(recovered)
      expect(provider(request('Q'), signal())).toBeNull()
      expect(canvas.draws.map(({ text }) => text)).toEqual(['J', 'Q', 'J', 'Q'])
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', original)
    }
  })

  it('prewarms trace workers on demand, reuses them in run(), and disposes unclaimed workers', async () => {
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const chars = Array.from({ length: 16 }, (_, i) => String.fromCharCode(65 + i))
    const batchGlyphs: Record<string, FakeGlyph> = {}
    for (const ch of chars) batchGlyphs[ch] = { boxes: [[0.1, 0, 0.7, 0.7]], advance: 0.8 }
    const log = installFakeGlyphCanvas(batchGlyphs)
    const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return spiedGetContext.apply(this, args)
      },
    })
    expect(log).toBeDefined()

    const spawned: { terminate: ReturnType<typeof vi.fn> }[] = []
    class FakePrewarmWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: ((event: MessageEvent<unknown>) => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
        queueMicrotask(() => {
          const out = cloned.tiles.map((tile) => ({
            quadratics: new Float32Array(0),
            bbox: [0, 0, tile.width, tile.height] as [number, number, number, number],
          }))
          this.onmessage?.(new MessageEvent('message', { data: out }))
        })
      })
      constructor() {
        spawned.push(this)
      }
    }

    try {
      vi.stubGlobal('navigator', { hardwareConcurrency: 4 })
      vi.stubGlobal('Worker', FakePrewarmWorker)

      // 1. Prewarm and immediately dispose without tracing -> terminates unclaimed workers.
      const unused = prewarmTraceWorkers(document, 2)
      expect(spawned).toHaveLength(2)
      unused.dispose()
      expect(spawned.every((w) => w.terminate.mock.calls.length === 1)).toBe(true)

      // 2. Prewarm and then trace -> claims the prewarmed workers without extra spawns.
      spawned.length = 0
      const active = prewarmTraceWorkers(document, 2)
      expect(spawned).toHaveLength(2)
      const tracer = createTracedOutlineProvider(document, { size: 64 })
      const scope = signal()
      await Promise.all(chars.map((ch) => Promise.resolve(tracer.provider(request(ch), scope))))
      expect(spawned).toHaveLength(2)
      // Calling dispose() after workers were claimed does not terminate warm pooled workers.
      active.dispose()
      expect(spawned.every((w) => w.terminate.mock.calls.length === 0)).toBe(true)
    } finally {
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('batches multi-glyph colour-candidate probes into two sheet reads and groups sheet draws by font face', async () => {
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const faceA: FontStyleSnapshot = { ...font, key: 'faceA', canvasFont: '600 96px FaceA' }
    const faceB: FontStyleSnapshot = { ...font, key: 'faceB', canvasFont: '600 96px FaceB' }
    const multiGlyphs: Record<string, FakeGlyph> = {
      ...glyphs,
      '🚀': { boxes: [[0.05, -0.1, 0.95, 0.8]], advance: 1, color: [220, 60, 40] },
      '®': { boxes: [[0.1, 0, 0.8, 0.7]], advance: 0.9 },
      A: { boxes: [[0.1, 0, 0.6, 0.9]], advance: 0.7 },
      B: { boxes: [[0.1, 0, 0.6, 0.7]], advance: 0.7 },
      C: { boxes: [[0.1, 0, 0.6, 0.5]], advance: 0.7 },
      D: { boxes: [[0.1, 0, 0.6, 0.3]], advance: 0.7 },
    }
    const log = installFakeGlyphCanvas(multiGlyphs)
    let getImageDataCalls = 0
    const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => CanvasRenderingContext2D | null
    const wrapped = new WeakSet<object>()
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        const ctx = spiedGetContext.apply(this, args)
        if (ctx && !wrapped.has(ctx)) {
          wrapped.add(ctx)
          const origGetImageData = ctx.getImageData.bind(ctx)
          ctx.getImageData = (x: number, y: number, w: number, h: number) => {
            getImageDataCalls++
            return origGetImageData(x, y, w, h)
          }
        }
        return ctx
      },
    })

    try {
      // 1. Batched color-candidate probing: 4 candidates + 1 plain -> 2 probe reads + 1 trace read.
      const colorTracer = createTracedOutlineProvider(document, { size: 64, worker: false })
      const scope1 = signal()
      const probed = await Promise.all([
        colorTracer.provider(request('😀'), scope1),
        colorTracer.provider(request('🚀'), scope1),
        colorTracer.provider(request('©'), scope1),
        colorTracer.provider(request('®'), scope1),
        colorTracer.provider(request('H'), scope1),
      ])
      expect(probed[0]).toBeNull()
      expect(probed[1]).toBeNull()
      expect(probed[2]?.quadratics.length).toBeGreaterThan(0)
      expect(probed[3]?.quadratics.length).toBeGreaterThan(0)
      expect(probed[4]?.quadratics.length).toBeGreaterThan(0)
      expect(getImageDataCalls).toBe(3)

      // 2. Font-grouped sheet draws + cached use() sentinel skip.
      log.draws.length = 0
      log.fonts.length = 0
      const fontTracer = createTracedOutlineProvider(document, { size: 64, worker: false })
      const scope2 = signal()
      const outlines = await Promise.all([
        fontTracer.provider(request('A', faceA), scope2),
        fontTracer.provider(request('B', faceB), scope2),
        fontTracer.provider(request('C', faceA), scope2),
        fontTracer.provider(request('D', faceB), scope2),
      ])
      expect(outlines.every((o) => o !== null)).toBe(true)
      const drawFonts = log.draws.map((d) => d.font)
      expect(drawFonts).toHaveLength(4)
      let fontSwitches = 0
      for (let i = 1; i < drawFonts.length; i++) {
        if (drawFonts[i] !== drawFonts[i - 1]) fontSwitches++
      }
      // Height-interleaved [A, B, C, D] groups into contiguous faces -> only 1 font switch.
      expect(fontSwitches).toBe(1)
      // Sentinel '1px serif' runs once per uncached snapshot during measurement (2 per face), never in drawSheet.
      expect(log.fonts.filter((f) => f === '1px serif')).toHaveLength(4)

      // 3. Color probes downscale to 32px while monochrome candidates still trace at full size (96px).
      log.draws.length = 0
      const scaledTracer = createTracedOutlineProvider(document, {
        size: 96,
        worker: false,
        sliceMs: Infinity,
      })
      const scope3 = signal()
      const [monoCandidate, plainGlyph] = await Promise.all([
        scaledTracer.provider(request('©'), scope3),
        scaledTracer.provider(request('H'), scope3),
      ])
      expect(monoCandidate?.unitsPerEm).toBe(96)
      expect(monoCandidate?.quadratics.length).toBeGreaterThan(0)
      expect(Math.abs(-areaOf(monoCandidate!.quadratics) / (0.49 * 96 * 96) - 1)).toBeLessThan(0.01)
      expect(plainGlyph?.unitsPerEm).toBe(96)
      const probeDraws = log.draws.filter((d) => d.fill === '#ffffff' || d.fill === '#000000')
      const traceDraws = log.draws.filter((d) => d.fill === '#606060')
      expect(probeDraws.map((d) => `${d.text}:${d.font}`)).toEqual([
        '©:600 32px Test',
        '©:600 32px Test',
      ])
      expect(traceDraws.map((d) => `${d.text}:${d.font}`)).toEqual([
        '©:600 96px Test',
        'H:600 96px Test',
      ])

      // 4. Multi-candidate batch at 96px probes at 32px, classifies color vs monochrome, and skips final-tile yields.
      log.draws.length = 0
      let now = 0
      vi.spyOn(performance, 'now').mockImplementation(() => (now += 20))
      let yields = 0
      const Channel = globalThis.MessageChannel
      vi.stubGlobal(
        'MessageChannel',
        class extends Channel {
          constructor() {
            super()
            yields++
          }
        },
      )
      const batchProbeTracer = createTracedOutlineProvider(document, { size: 96, worker: false })
      const scope4 = signal()
      const batchRes = await Promise.all([
        batchProbeTracer.provider(request('😀'), scope4),
        batchProbeTracer.provider(request('©'), scope4),
        batchProbeTracer.provider(request('H'), scope4),
      ])
      expect(batchRes[0]).toBeNull()
      expect(batchRes[1]?.unitsPerEm).toBe(96)
      expect(batchRes[1]?.quadratics.length).toBeGreaterThan(0)
      expect(batchRes[2]?.unitsPerEm).toBe(96)
      expect(
        log.draws
          .filter((d) => d.fill === '#ffffff' || d.fill === '#000000')
          .every((d) => d.font === '600 32px Test'),
      ).toBe(true)
      expect(
        log.draws.filter((d) => d.fill === '#606060').every((d) => d.font === '600 96px Test'),
      ).toBe(true)
      // 1 probe sheet (no yield after final sheet) + 2 plain tiles (1 yield between tile 0 and 1, 0 after tile 1).
      expect(yields).toBe(1)

      log.draws.length = 0
      yields = 0
      const noYieldTracer = createTracedOutlineProvider(document, {
        size: 96,
        worker: false,
        sliceMs: Infinity,
      })
      const scope5 = signal()
      const noYieldRes = await Promise.all([
        noYieldTracer.provider(request('😀'), scope5),
        noYieldTracer.provider(request('©'), scope5),
        noYieldTracer.provider(request('H'), scope5),
      ])
      expect(noYieldRes[0]).toBeNull()
      expect(noYieldRes[1]?.quadratics.length).toBeGreaterThan(0)
      expect(noYieldRes[2]?.quadratics.length).toBeGreaterThan(0)
      expect(yields).toBe(0)
    } finally {
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('prewarms trace workers via options.prewarm, claims them in run(), and disposes unclaimed workers in clear() and dispose()', async () => {
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const chars = Array.from({ length: 16 }, (_, i) => String.fromCharCode(65 + i))
    const batchGlyphs: Record<string, FakeGlyph> = {}
    for (const ch of chars) batchGlyphs[ch] = { boxes: [[0.1, 0, 0.7, 0.7]], advance: 0.8 }
    installFakeGlyphCanvas(batchGlyphs)
    const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return spiedGetContext.apply(this, args)
      },
    })

    const spawned: { terminate: ReturnType<typeof vi.fn> }[] = []
    class FakePrewarmWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: ((event: MessageEvent<unknown>) => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
        queueMicrotask(() => {
          const out = cloned.tiles.map((tile) => ({
            quadratics: new Float32Array(0),
            bbox: [0, 0, tile.width, tile.height] as [number, number, number, number],
          }))
          this.onmessage?.(new MessageEvent('message', { data: out }))
        })
      })
      constructor() {
        spawned.push(this)
      }
    }

    try {
      vi.stubGlobal('navigator', { hardwareConcurrency: 4 })
      vi.stubGlobal('Worker', FakePrewarmWorker)

      // 1. Numeric prewarm + dispose() terminates unclaimed workers idempotently.
      const numeric = createTracedOutlineProvider(document, { size: 64, prewarm: 2 })
      expect(spawned).toHaveLength(2)
      numeric.dispose?.()
      numeric.dispose?.()
      expect(spawned.every((w) => w.terminate.mock.calls.length === 1)).toBe(true)

      // 2. Boolean prewarm (4) + clear() terminates unclaimed workers.
      spawned.length = 0
      const boolPrewarm = createTracedOutlineProvider(document, { size: 64, prewarm: true })
      expect(spawned).toHaveLength(4)
      boolPrewarm.clear()
      expect(spawned.every((w) => w.terminate.mock.calls.length === 1)).toBe(true)

      // 3. worker: false never prewarms.
      spawned.length = 0
      const disabled = createTracedOutlineProvider(document, {
        size: 64,
        worker: false,
        prewarm: 4,
      })
      expect(spawned).toHaveLength(0)
      disabled.dispose?.()

      // 4. Prewarmed workers are claimed by run() without extra spawns; dispose() leaves pooled ones alive.
      spawned.length = 0
      const active = createTracedOutlineProvider(document, { size: 64, prewarm: 2 })
      expect(spawned).toHaveLength(2)
      const scope = signal()
      await Promise.all(chars.map((ch) => Promise.resolve(active.provider(request(ch), scope))))
      expect(spawned).toHaveLength(2)
      active.dispose?.()
      expect(spawned.every((w) => w.terminate.mock.calls.length === 0)).toBe(true)
    } finally {
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('fires the early-missing hook with null requests while trace workers are still in flight', async () => {
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const chars = Array.from({ length: 16 }, (_, i) => String.fromCharCode(65 + i))
    const batchGlyphs: Record<string, FakeGlyph> = {
      '😀': { boxes: [[0.05, -0.1, 0.95, 0.8]], advance: 1, color: [250, 200, 40] },
    }
    for (const ch of chars) batchGlyphs[ch] = { boxes: [[0.1, 0, 0.7, 0.7]], advance: 0.8 }
    installFakeGlyphCanvas(batchGlyphs)
    const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return spiedGetContext.apply(this, args)
      },
    })

    const pendingWorkers: (() => void)[] = []
    class DeferredTraceWorker extends FakeTraceWorker {
      override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
        pendingWorkers.push(() => {
          const out = cloned.tiles.map((tile) => ({
            quadratics: new Float32Array([0, 0, 1, 1, 2, 2, 2, 2, 1, 0, 0, 0]),
            bbox: [0, 0, tile.width, tile.height] as [number, number, number, number],
          }))
          this.onmessage?.(new MessageEvent('message', { data: out }))
        })
      })
    }

    try {
      vi.stubGlobal('navigator', { hardwareConcurrency: 4 })
      vi.stubGlobal('Worker', DeferredTraceWorker)

      const traced = createTracedOutlineProvider(document, { size: 64 })
      const registerEarlyMissing = (traced.provider as unknown as Record<symbol, unknown>)[
        Symbol.for('ultraTextEarlyMissing')
      ] as (s: AbortSignal, cb: ((missing: readonly GlyphRequest[]) => void) | null) => void
      expect(typeof registerEarlyMissing).toBe('function')

      const scope = signal()
      const earlyCalls: (readonly GlyphRequest[])[] = []
      registerEarlyMissing(scope, (missing) => {
        earlyCalls.push(missing)
        throw new Error('listener boom should not fail trace')
      })

      const emojiReq = request('😀')
      const allReqs = [...chars.map((ch) => request(ch)), emojiReq]
      const batch = Promise.all(allReqs.map((r) => Promise.resolve(traced.provider(r, scope))))

      // Flush macrotasks until worker sheets have been posted and are in flight.
      for (let i = 0; i < 20 && pendingWorkers.length < 2; i++) {
        await new Promise((resolve) => setTimeout(resolve, 0))
      }
      expect(pendingWorkers.length).toBeGreaterThan(0)
      // Early-missing hook fired BEFORE any worker completed.
      expect(earlyCalls).toHaveLength(1)
      expect(earlyCalls[0]).toEqual([emojiReq])

      // Now finish the workers and confirm the full batch settles cleanly.
      while (pendingWorkers.length > 0) pendingWorkers.shift()!()
      const outlines = await batch
      expect(outlines[outlines.length - 1]).toBeNull()
      expect(outlines.slice(0, chars.length).every((o) => o !== null)).toBe(true)

      // Unregistering before the batch runs skips the callback.
      const scope2 = signal()
      const skippedCalls: (readonly GlyphRequest[])[] = []
      registerEarlyMissing(scope2, (m) => skippedCalls.push(m))
      registerEarlyMissing(scope2, null)
      const batch2 = Promise.all(
        [...chars.map((ch) => request(ch)), request('🚀')].map((r) =>
          Promise.resolve(traced.provider(r, scope2)),
        ),
      )
      for (let i = 0; i < 20 && pendingWorkers.length < 2; i++) {
        await new Promise((resolve) => setTimeout(resolve, 0))
      }
      while (pendingWorkers.length > 0) pendingWorkers.shift()!()
      await batch2
      expect(skippedCalls).toHaveLength(0)
    } finally {
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('adopts early trace workers, scales to 4 balanced shards when 4+ early workers exist, and round-trips worker Slug bands', async () => {
    const earlySym = Symbol.for('ultraTextEarlyWorkers')
    const precomputedSym = Symbol.for('ultraTextPrecomputedSlugMap')
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    const { traceCoverageView, createTraceScratch } =
      await import('../src/windfoil/trace/outline.js')

    // 1. traceOutline.worker with slugTargetPiecesPerBand set vs omitted (plus clipped tile).
    const posted: { value: TraceWorkerPackedResult; transfer: ArrayBuffer[] }[] = []
    vi.stubGlobal('onmessage', null)
    vi.stubGlobal('postMessage', (value: TraceWorkerPackedResult, transfer: ArrayBuffer[]) =>
      posted.push({ value, transfer }),
    )
    vi.resetModules()
    await import('../src/windfoil/trace/traceOutline.worker.js')
    const workerHandler = (
      globalThis as unknown as {
        onmessage: (event: { data: TraceWorkerRequest | { readonly warmup: true } }) => void
      }
    ).onmessage

    workerHandler({
      data: { warmup: true },
    })
    expect(posted.map((entry) => entry.value)).toEqual([{ ready: true }])
    posted.length = 0

    const sheetW = 64
    const sheetH = 32
    const rgba = new Uint8ClampedArray(sheetW * sheetH * 4)
    for (let y = 4; y < 20; y++) {
      for (let x = 6; x < 18; x++) rgba[(y * sheetW + x) * 4 + 3] = 255
    }
    workerHandler({
      data: {
        rgba: rgba.slice(),
        rowStride: sheetW * 4,
        tolerance: 0.25,
        tiles: [{ x: 2, y: 2, originX: 4, baselineY: 20, width: 24, height: 24 }],
      },
    })
    expect(posted[0]!.value.slug).toBeUndefined()

    // Clipped tile (x:6 touches ink edge) followed by unclipped tile with slugTargetPiecesPerBand set.
    workerHandler({
      data: {
        rgba: rgba.slice(),
        rowStride: sheetW * 4,
        tolerance: 0.25,
        tiles: [
          { x: 6, y: 4, originX: 0, baselineY: 16, width: 16, height: 16 },
          { x: 2, y: 2, originX: 4, baselineY: 20, width: 24, height: 24 },
        ],
        slugTargetPiecesPerBand: 1.5,
      },
    })
    const slugRes = posted[1]!.value
    expect(slugRes.counts[0]).toBe(-1)
    expect(slugRes.slug).toBeDefined()
    expect(slugRes.slug!.c).toBeInstanceOf(Float32Array)
    expect(slugRes.slug!.r).toBeInstanceOf(Uint32Array)
    expect(slugRes.slug!.m).toBeInstanceOf(Int32Array)
    expect(slugRes.slug!.m.slice(0, 8)).toEqual(
      new Int32Array([0, 0, 0, 0, 0, 0, slugRes.slug!.c.length, slugRes.slug!.r.length]),
    )
    expect(slugRes.slug!.s).toBeInstanceOf(Float64Array)
    expect(posted[1]!.transfer).toContain(slugRes.slug!.c.buffer)
    expect(posted[1]!.transfer).toContain(slugRes.slug!.r.buffer)

    // 2. Early worker adoption + 6-shard scaling + Slug band WeakMap population.
    const batchGlyphs: Record<string, FakeGlyph> = {}
    const chars: string[] = []
    for (let i = 0; i < 48; i++) {
      const ch = String.fromCodePoint(0x4e00 + i)
      chars.push(ch)
      batchGlyphs[ch] = { boxes: [[0.1, 0, 0.7, 0.7]], advance: 0.8 }
    }
    installFakeGlyphCanvas(batchGlyphs)
    const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return spiedGetContext.apply(this, args)
      },
    })

    const workerRequests: TraceWorkerRequest[] = []
    class EarlyTraceWorker {
      static spawned = 0
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
        workerRequests.push(cloned)
        queueMicrotask(() => {
          const localScratch = createTraceScratch()
          const bboxes = new Float32Array(cloned.tiles.length * 4)
          const counts = new Int32Array(cloned.tiles.length)
          const quads: number[] = []
          const slugCurves: number[] = []
          const slugRows: number[] = []
          const slugMeta = new Int32Array(cloned.tiles.length * 6)
          const slugScales = new Float64Array(cloned.tiles.length * 2)
          for (let i = 0; i < cloned.tiles.length; i++) {
            const tile = cloned.tiles[i]!
            const traced = traceCoverageView(
              {
                alpha: cloned.rgba,
                width: tile.width,
                height: tile.height,
                stride: 4,
                offset: tile.y * cloned.rowStride + tile.x * 4 + 3,
                rowStride: cloned.rowStride,
                originX: tile.originX,
                baselineY: tile.baselineY,
              },
              cloned.tolerance,
              localScratch,
            )
            counts[i] = traced.quadratics.length
            for (const q of traced.quadratics) quads.push(q)
            const bo = i * 4
            bboxes[bo] = traced.bbox[0]
            bboxes[bo + 1] = traced.bbox[1]
            bboxes[bo + 2] = traced.bbox[2]
            bboxes[bo + 3] = traced.bbox[3]
            if (cloned.slugTargetPiecesPerBand) {
              const b = precomputeVec4SlugGlyphBands(
                traced.quadratics,
                [bboxes[bo], bboxes[bo + 1]!, bboxes[bo + 2]!, bboxes[bo + 3]!],
                cloned.slugTargetPiecesPerBand,
              )
              for (const c of b[1]) slugCurves.push(c)
              for (const r of b[2]) slugRows.push(r)
              const mo = i * 6
              slugMeta[mo] = b[1].length
              slugMeta[mo + 1] = b[2].length
              slugMeta[mo + 2] = b[3]
              slugMeta[mo + 3] = b[6]
              slugMeta[mo + 4] = b[7]
              slugMeta[mo + 5] = b[8]
              slugScales[i * 2] = b[4]
              slugScales[i * 2 + 1] = b[5]
            }
          }
          const msg: TraceWorkerPackedResult = cloned.slugTargetPiecesPerBand
            ? {
                quadratics: new Float32Array(quads),
                bboxes,
                counts,
                slug: {
                  c: new Float32Array(slugCurves),
                  r: new Uint32Array(slugRows),
                  m: slugMeta,
                  s: slugScales,
                },
              }
            : { quadratics: new Float32Array(quads), bboxes, counts }
          this.onmessage?.(new MessageEvent('message', { data: msg }))
        })
      })
      constructor() {
        EarlyTraceWorker.spawned++
      }
    }

    try {
      vi.stubGlobal('navigator', { hardwareConcurrency: 8 })
      vi.stubGlobal('Worker', EarlyTraceWorker)
      const earlyQueue = Array.from(
        { length: 6 },
        () => new EarlyTraceWorker() as unknown as Worker,
      )
      // Mix in a non-matching entry to confirm constructor === Worker filtering.
      const invalidStub = { terminate: vi.fn() } as unknown as Worker
      ;(globalThis as Record<symbol, unknown>)[earlySym] = {
        trace: [invalidStub, ...earlyQueue],
      }
      expect(warmTraceWorkerCount()).toBe(6)
      EarlyTraceWorker.spawned = 0

      const tracer = createTracedOutlineProvider(document, { size: 64 })
      const registerSlug = (tracer.provider as unknown as Record<symbol, unknown>)[
        Symbol.for('ultraTextSlugPrecompute')
      ] as (s: AbortSignal, t: number | null) => void
      const scope = signal()
      registerSlug(scope, 1.5)
      const reqs = chars.map((ch) => request(ch))
      const outlines = await Promise.all(
        reqs.map((r) => Promise.resolve(tracer.provider(r, scope))),
      )
      registerSlug(scope, null)

      // 4 shards ran using 4 of the 6 adopted early workers without spawning any new Worker.
      expect(workerRequests).toHaveLength(4)
      expect(EarlyTraceWorker.spawned).toBe(0)
      expect(workerRequests.every((r) => r.slugTargetPiecesPerBand === 1.5)).toBe(true)

      // 4 pooled in warmPool + 2 remaining in earlyTraceQueue = 6.
      expect(warmTraceWorkerCount()).toBe(6)

      // Every returned WindfoilGlyphOutline is registered in ultraTextPrecomputedSlugMap.
      const slugMap = (globalThis as Record<symbol, WeakMap<object, unknown> | undefined>)[
        precomputedSym
      ]
      expect(slugMap).toBeInstanceOf(WeakMap)
      for (const o of outlines) {
        expect(o).not.toBeNull()
        expect(slugMap!.has(o!)).toBe(true)
      }

      // Parity check against fresh Slug preprocessing without WeakMap (and within 1e-5 vs main-thread Float64 bbox).
      const fromWorker = preprocessSlugGlyphs(
        reqs.map((r, i) => ({ request: r, outline: outlines[i]! })),
        { targetPiecesPerBand: 1.5 },
      )
      const fromWorkerNoCache = preprocessSlugGlyphs(
        reqs.map((r, i) => ({ request: r, outline: { ...outlines[i]! } })),
        { targetPiecesPerBand: 1.5 },
      )
      expect(fromWorker.curves).toEqual(fromWorkerNoCache.curves)
      expect(fromWorker.rows).toEqual(fromWorkerNoCache.rows)
      expect(fromWorker.stats).toEqual(fromWorkerNoCache.stats)
      expect(fromWorker.glyphs).toEqual(fromWorkerNoCache.glyphs)

      const mainTracer = createTracedOutlineProvider(document, { size: 64, worker: false })
      const mainScope = signal()
      const mainOutlines = await Promise.all(
        reqs.map((r) => Promise.resolve(mainTracer.provider(r, mainScope))),
      )
      const fromMain = preprocessSlugGlyphs(
        reqs.map((r, i) => ({ request: r, outline: mainOutlines[i]! })),
        { targetPiecesPerBand: 1.5 },
      )
      expect(fromWorker.rows).toEqual(fromMain.rows)
      expect(fromWorker.curves.length).toBe(fromMain.curves.length)
      for (let i = 0; i < fromWorker.curves.length; i++) {
        expect(fromWorker.curves[i]).toBeCloseTo(fromMain.curves[i]!, 5)
      }
    } finally {
      Reflect.deleteProperty(globalThis, earlySym)
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('produces identical worker results between WASM-accelerated tracing and JS fallback', async () => {
    const sheetW = 72
    const sheetH = 64
    const rgba = new Uint8ClampedArray(sheetW * sheetH * 4)
    for (let y = 10; y < 54; y++) {
      for (let x = 10; x < 54; x++) {
        const hole = x >= 24 && x <= 38 && y >= 22 && y <= 36
        const lobe = Math.hypot((x - 36) / 16, (y - 32) / 14) <= 1
        if ((lobe || (x <= 24 && y >= 14 && y <= 50)) && !hole) {
          rgba[(y * sheetW + x) * 4 + 3] = 255
        }
      }
    }
    const req: TraceWorkerRequest = {
      rgba,
      rowStride: sheetW * 4,
      tolerance: 0.25,
      tiles: [{ x: 4, y: 4, originX: 6, baselineY: 50, width: 58, height: 54 }],
      slugTargetPiecesPerBand: 3,
    }

    const runWorker = async (disableWasm: boolean): Promise<TraceWorkerPackedResult> => {
      const posted: TraceWorkerPackedResult[] = []
      vi.stubGlobal('onmessage', null)
      vi.stubGlobal('postMessage', (value: TraceWorkerPackedResult) => posted.push(value))
      if (disableWasm) vi.stubGlobal('WebAssembly', undefined)
      vi.resetModules()
      await import('../src/windfoil/trace/traceOutline.worker.js')
      const handler = (
        globalThis as unknown as {
          onmessage: (event: { data: TraceWorkerRequest | { readonly warmup: true } }) => void
        }
      ).onmessage
      handler({ data: { warmup: true } })
      posted.length = 0
      handler({ data: { ...req, rgba: req.rgba.slice() } })
      await vi.waitFor(() => expect(posted).toHaveLength(1))
      return posted[0]!
    }

    const wasmOut = await runWorker(false)
    vi.unstubAllGlobals()
    const jsOut = await runWorker(true)
    expect(wasmOut.counts).toEqual(jsOut.counts)
    expect(wasmOut.bboxes).toEqual(jsOut.bboxes)
    expect(wasmOut.quadratics).toEqual(jsOut.quadratics)
    expect(wasmOut.slug).toEqual(jsOut.slug)
  })

  it.each([
    ['WASM is blocked', true],
    ['a sheet is too large for WASM', false],
  ])('traces on the main thread if a worker lacks its lazy tracer and %s', async (_, blocked) => {
    const original = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')!
    installFakeGlyphCanvas(glyphs)
    // The tracer starts no worker while `getContext` is a spy.
    const spied = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      ...original,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return spied.apply(this, args)
      },
    })
    try {
      const trace = (characters: string, worker?: boolean) => {
        const tracer = createTracedOutlineProvider(document, worker === false ? { worker } : {})
        const scope = signal()
        return Promise.all(
          Array.from(characters, (ch) => Promise.resolve(tracer.provider(request(ch), scope))),
        )
      }
      const expected = await trace('HIJ©', false)

      // Bundlers copy the worker file without its lazy chunk.
      vi.doMock('../src/windfoil/trace/outline.js', () => {
        throw new Error('404')
      })
      if (blocked) vi.stubGlobal('WebAssembly', undefined)
      else
        vi.doMock('../src/windfoil/trace/traceWorkerWasm.js', () => ({
          createWorkerWasmTracer: () => ({ loadSheet: () => false }),
        }))
      vi.stubGlobal('onmessage', null)
      let reply: (value: unknown) => void = () => undefined
      vi.stubGlobal('postMessage', (value: unknown) => {
        reply(value)
      })
      vi.resetModules()
      await import('../src/windfoil/trace/traceOutline.worker.js')
      const handler = (globalThis as unknown as { onmessage: (event: { data: unknown }) => void })
        .onmessage
      class LoneWorker extends FakeTraceWorker {
        override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
          const copy = structuredClone(data, { transfer })
          // Where WASM is blocked, only the first worker answers.
          if (blocked && FakeTraceWorker.instances[0] !== this) return
          reply = (value) => this.onmessage?.(new MessageEvent('message', { data: value }))
          handler({ data: copy })
        })
      }
      FakeTraceWorker.instances = []
      vi.stubGlobal('Worker', LoneWorker)
      handler({ data: { warmup: true } })
      expect((await Promise.all([trace('HI'), trace('J©')])).flat()).toEqual(expected)
      expect(FakeTraceWorker.instances).toHaveLength(2)

      // Later texts start another worker unless none can trace.
      expect(await trace('J©')).toEqual(expected.slice(2))
      expect(FakeTraceWorker.instances).toHaveLength(blocked ? 2 : 3)
    } finally {
      vi.doUnmock('../src/windfoil/trace/traceWorkerWasm.js')
      vi.doUnmock('../src/windfoil/trace/outline.js')
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', original)
    }
  })

  it('skips loading outline.js on the worker WASM fast path and ignores ready acks while prioritizing ready workers', async () => {
    const outlineLoads: number[] = []
    vi.doMock('../src/windfoil/trace/outline.js', async (importOriginal) => {
      outlineLoads.push(1)
      return await importOriginal<typeof OutlineModule>()
    })
    const posted: unknown[] = []
    vi.stubGlobal('onmessage', null)
    vi.stubGlobal('postMessage', (value: unknown) => posted.push(value))
    vi.resetModules()
    await import('../src/windfoil/trace/traceOutline.worker.js')
    const handler = (
      globalThis as unknown as {
        onmessage: (event: { data: TraceWorkerRequest | { readonly warmup: true } }) => void
      }
    ).onmessage
    handler({ data: { warmup: true } })
    expect(posted).toEqual([{ ready: true }])

    const sheetW = 32
    const sheetH = 32
    const rgba = new Uint8ClampedArray(sheetW * sheetH * 4)
    for (let y = 6; y < 22; y++) {
      for (let x = 6; x < 22; x++) rgba[(y * sheetW + x) * 4 + 3] = 255
    }
    handler({
      data: {
        rgba,
        rowStride: sheetW * 4,
        tolerance: 0.25,
        tiles: [{ x: 2, y: 2, originX: 4, baselineY: 20, width: 24, height: 24 }],
      },
    })
    expect(posted).toHaveLength(2)
    expect(outlineLoads).toHaveLength(0)

    vi.doUnmock('../src/windfoil/trace/outline.js')
    vi.resetModules()

    const earlySym = Symbol.for('ultraTextEarlyWorkers')
    const sentTo: number[] = []
    class ReadyPrefWorker {
      id: number
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        sentTo.push(this.id)
        const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
        queueMicrotask(() => {
          this.onmessage?.(new MessageEvent('message', { data: { ready: true } }))
          const out = cloned.tiles.map((tile) => ({
            quadratics: new Float32Array(0),
            bbox: [0, 0, tile.width, tile.height] as [number, number, number, number],
          }))
          this.onmessage?.(new MessageEvent('message', { data: out }))
        })
      })
      constructor(id = 0) {
        this.id = id
      }
    }
    try {
      vi.stubGlobal('Worker', ReadyPrefWorker)
      const w0 = new ReadyPrefWorker(0)
      const w1 = new ReadyPrefWorker(1)
      ;(globalThis as Record<symbol, unknown>)[earlySym] = {
        trace: [w0, w1],
      }
      expect(warmTraceWorkerCount()).toBe(2)
      w1.onmessage?.(new MessageEvent('message', { data: { ready: true } }))

      const prepared = prepareTraceWorker()!
      const res = await traceSheetInWorker(
        {
          rgba: new Uint8ClampedArray(16 * 16 * 4),
          rowStride: 64,
          tolerance: 0.25,
          tiles: [{ x: 0, y: 0, originX: 2, baselineY: 14, width: 16, height: 16 }],
        },
        undefined,
        prepared,
      )
      expect(res).toHaveLength(1)
      expect(sentTo).toEqual([1])
    } finally {
      Reflect.deleteProperty(globalThis, earlySym)
    }
  })

  it('dispatches single-glyph batches to warm pooled workers when available and remembers confirmed color keys on document', async () => {
    const originalDesc = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')
    installFakeGlyphCanvas(glyphs)
    const spiedGetContext = Reflect.get(HTMLCanvasElement.prototype, 'getContext') as (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ) => unknown
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement, ...args: unknown[]) {
        return spiedGetContext.apply(this, args)
      },
    })

    const earlySym = Symbol.for('ultraTextEarlyWorkers')
    const { takeConfirmedColorKeys } = await import('../src/atlas/colorGlyphs.js')
    takeConfirmedColorKeys(document)

    const workerCalls: TraceWorkerRequest[] = []
    class WarmSingleWorker extends FakeTraceWorker {
      override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const cloned = structuredClone(data, { transfer }) as TraceWorkerRequest
        workerCalls.push(cloned)
        queueMicrotask(() => {
          const out = cloned.tiles.map((tile) => ({
            quadratics: new Float32Array([0, 0, 1, 1, 2, 2, 2, 2, 1, 0, 0, 0]),
            bbox: [0, 0, tile.width, tile.height] as [number, number, number, number],
          }))
          this.onmessage?.(new MessageEvent('message', { data: out }))
        })
      })
    }

    try {
      vi.stubGlobal('Worker', WarmSingleWorker)
      ;(globalThis as Record<symbol, unknown>)[earlySym] = {
        trace: [new WarmSingleWorker() as unknown as Worker],
      }

      // Single-glyph with worker: true claims the warm worker; worker: false stays on main thread.
      const warmSingle = createTracedOutlineProvider(document, { size: 64 })
      const singleOutline = await warmSingle.provider(request('H'), signal())
      expect(singleOutline?.quadratics.length).toBeGreaterThan(0)
      expect(workerCalls).toHaveLength(1)

      const noWorkerSingle = createTracedOutlineProvider(document, { size: 64, worker: false })
      const mainSingle = await noWorkerSingle.provider(request('H'), signal())
      expect(mainSingle?.quadratics.length).toBeGreaterThan(0)
      expect(workerCalls).toHaveLength(1)

      // Color probing remembers confirmed color keys (emoji) on document, omitting monochrome candidates (©).
      const colorTracer = createTracedOutlineProvider(document, { size: 64, worker: false })
      const scope = signal()
      const emojiReq = request('😀')
      const monoReq = request('©')
      const [emojiRes, monoRes] = await Promise.all([
        colorTracer.provider(emojiReq, scope),
        colorTracer.provider(monoReq, scope),
      ])
      expect(emojiRes).toBeNull()
      expect(monoRes?.quadratics.length).toBeGreaterThan(0)
      const confirmed = takeConfirmedColorKeys(document)
      expect(confirmed?.has(emojiReq.key)).toBe(true)
      expect(confirmed?.has(monoReq.key)).toBe(false)
    } finally {
      Reflect.deleteProperty(globalThis, earlySym)
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })

  it('terminates an idle prepared trace worker on onerror and disposes prepared on pre-abort', () => {
    FakeTraceWorker.instances = []
    vi.stubGlobal('Worker', FakeTraceWorker)
    try {
      const prepared = prepareTraceWorker()!
      const idleWorker = FakeTraceWorker.instances[0]!
      idleWorker.onerror!(new ErrorEvent('error', { message: 'trace worker died' }))
      expect(idleWorker.terminate).toHaveBeenCalledOnce()
      expect(prepared.error).toBeInstanceOf(Error)
      expect(prepared.take()).toBeNull()

      const preAborted = prepareTraceWorker()!
      const secondWorker = FakeTraceWorker.instances[1]!
      const ctrl = new AbortController()
      ctrl.abort(new DOMException('aborted trace', 'AbortError'))
      expect(() =>
        traceSheetInWorker(
          {
            rgba: new Uint8ClampedArray(16),
            rowStride: 8,
            tolerance: 0.25,
            tiles: [],
          },
          ctrl.signal,
          preAborted,
        ),
      ).toThrow('aborted trace')
      expect(secondWorker.terminate).toHaveBeenCalledOnce()
    } finally {
      disposeTraceWorkerPool()
      vi.unstubAllGlobals()
    }
  })
})
