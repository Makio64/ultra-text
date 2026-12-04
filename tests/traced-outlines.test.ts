import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { rasterizeGlyphAtlas } from '../src/atlas/rasterize.js'
import type { FontStyleSnapshot, GlyphRequest } from '../src/types.js'
import type * as OutlineModule from '../src/windfoil/trace/outline.js'
import {
  disposeTraceWorkerPool,
  prepareTraceWorker,
  traceSheetInWorker,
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

    handler({
      data: {
        rgba,
        rowStride: sheetW * 4,
        tolerance: 0.25,
        tiles: [{ x: 2, y: 2, originX: 4, baselineY: 20, width: 24, height: 24 }],
      },
    })
    expect(posted).toHaveLength(1)
    const res = posted[0]!.value
    expect(Array.from(res.bboxes)).toEqual(expected.bbox)
    expect(Array.from(res.counts)).toEqual([expected.quadratics.length])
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
    } finally {
      if (originalDesc)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', originalDesc)
    }
  })
})
