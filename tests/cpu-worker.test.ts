import type { DataTexture } from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { buildCpuSdfAtlas, loadCpuEncoder } from '../src/atlas/cpuAtlas.js'
import { alphaOfRgba, encodeSdfFromAlpha, encodeSdfFromRgba } from '../src/atlas/cpuSdf.js'
import {
  disposeCpuWorkerPool,
  encodeInWorker,
  prepareCpuWorker,
  prewarmCpuWorkers,
} from '../src/atlas/cpuWorker.js'
import { rasterRgbaCache } from '../src/atlas/rasterize.js'
import type { RasterAtlas } from '../src/types.js'

class FakeWorker {
  static latest: FakeWorker
  onmessage: ((event: MessageEvent<unknown>) => void) | null = null
  onerror: ((event: ErrorEvent) => void) | null = null
  onmessageerror: (() => void) | null = null
  terminate = vi.fn()
  postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
    // Actually detach the input, so fallback tests exercise the browser's ownership rule.
    structuredClone(data, transfer ? { transfer } : undefined)
  })
  constructor() {
    FakeWorker.latest = this
  }
}

/** RGBA pixels whose alpha is `alpha`, as getImageData returns them. */
function pixels(alpha: readonly number[]): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(alpha.length * 4)
  for (const [index, value] of alpha.entries()) rgba.set([96, 96, 96, value], index * 4)
  return rgba
}

function raster(): RasterAtlas {
  const canvas = document.createElement('canvas')
  const data = pixels([0, 0, 255, 0, 0])
  vi.spyOn(canvas, 'getContext').mockReturnValue({
    // A fresh copy per read, as a browser returns.
    getImageData: () => ({ data: data.slice() }),
  } as unknown as CanvasRenderingContext2D)
  return { canvas, width: 5, height: 1, bakeSize: 32, pxRange: 4, glyphs: new Map() }
}

afterEach(() => {
  disposeCpuWorkerPool()
  Reflect.deleteProperty(globalThis, Symbol.for('ultraTextEarlyWorkers'))
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('CPU worker baking', () => {
  it('transfers the pixels and keeps the worker warm for sequential reuse until idle timeout', async () => {
    vi.useFakeTimers()
    let constructions = 0
    vi.stubGlobal(
      'Worker',
      class extends FakeWorker {
        constructor() {
          super()
          constructions++
        }
      },
    )
    const input = pixels([0, 255, 0])
    const expected = encodeSdfFromAlpha(new Uint8Array([0, 255, 0]), 3, 1, 4)
    const promise = encodeInWorker(input, 3, 1, 4)
    const worker = FakeWorker.latest
    expect(worker.postMessage.mock.calls[0]![0]).toMatchObject({ width: 3, height: 1, pxRange: 4 })
    expect(input.byteLength).toBe(0)
    worker.onmessage!(new MessageEvent('message', { data: expected }))
    await expect(promise).resolves.toEqual(expected)
    expect(worker.terminate).not.toHaveBeenCalled()

    // Second sequential call reuses the pooled worker without spawning another.
    const secondInput = pixels([255, 0, 255])
    const secondExpected = encodeSdfFromAlpha(new Uint8Array([255, 0, 255]), 3, 1, 4)
    const secondPromise = encodeInWorker(secondInput, 3, 1, 4)
    expect(constructions).toBe(1)
    expect(FakeWorker.latest).toBe(worker)
    worker.onmessage!(new MessageEvent('message', { data: secondExpected }))
    await expect(secondPromise).resolves.toEqual(secondExpected)
    expect(worker.terminate).not.toHaveBeenCalled()

    // Idle timeout terminates the warm worker so idle memory is released.
    vi.advanceTimersByTime(10_000)
    expect(worker.terminate).toHaveBeenCalledOnce()
  })

  it('terminates running work and preserves the exact abort reason', async () => {
    vi.stubGlobal('Worker', FakeWorker)
    const controller = new AbortController()
    const promise = encodeInWorker(pixels([0, 0, 0]), 3, 1, 4, controller.signal)
    const reason = new DOMException('superseded', 'AbortError')
    controller.abort(reason)
    await expect(promise).rejects.toBe(reason)
    expect(FakeWorker.latest.terminate).toHaveBeenCalledOnce()
    expect(() => encodeInWorker(pixels([0, 0, 0]), 3, 1, 4, controller.signal)).toThrow(reason)
  })

  it.each(['error', 'messageerror', 'invalid-result', 'postMessage'] as const)(
    'cleans up on %s',
    async (failure) => {
      vi.stubGlobal('Worker', FakeWorker)
      if (failure === 'postMessage') {
        vi.stubGlobal(
          'Worker',
          class extends FakeWorker {
            override postMessage = vi.fn(() => {
              throw new Error('transfer')
            })
          },
        )
      }
      const promise = encodeInWorker(pixels([0, 0, 0]), 3, 1, 4)
      const worker = FakeWorker.latest
      if (failure === 'error') worker.onerror!(new ErrorEvent('error', { message: 'load failed' }))
      if (failure === 'messageerror') worker.onmessageerror!()
      if (failure === 'invalid-result')
        worker.onmessage!(new MessageEvent('message', { data: new Uint8Array(1) }))
      await expect(promise).rejects.toBeInstanceOf(Error)
      expect(worker.terminate).toHaveBeenCalledOnce()
    },
  )

  it('recaptures detached pixels and falls back if the worker fails', async () => {
    vi.stubGlobal(
      'Worker',
      class extends FakeWorker {
        override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
          structuredClone(data, transfer ? { transfer } : undefined)
          queueMicrotask(() => this.onerror!(new ErrorEvent('error', { message: 'blocked' })))
        })
      },
    )
    const source = raster()
    const atlas = await buildCpuSdfAtlas(source, { cpuWorker: true })
    expect([...((atlas.texture as DataTexture).image.data as Uint8Array)]).toEqual([
      ...encodeSdfFromAlpha(new Uint8Array([0, 0, 255, 0, 0]), 5, 1, 4),
    ])
    expect(vi.mocked(source.canvas).getContext.mock.calls).toHaveLength(2)
    expect(FakeWorker.latest.terminate).toHaveBeenCalledOnce()
    atlas.dispose()

    // The colour band can live only in the split raster cache, not on the canvas.
    const mixed = { ...source, canvas: document.createElement('canvas'), height: 2 }
    const top = pixels([0, 0, 255, 0, 0])
    const bottom = pixels([0, 255, 255, 255, 0])
    vi.spyOn(mixed.canvas, 'getContext').mockReturnValue({
      getImageData: () => ({ data: pixels([0, 0, 255, 0, 0, 0, 0, 0, 0, 0]) }),
    } as unknown as CanvasRenderingContext2D)
    rasterRgbaCache.set(mixed.canvas, { top, bottom })
    const recovered = await buildCpuSdfAtlas(mixed, { cpuWorker: true })
    expect((recovered.texture as DataTexture).image.data).toEqual(
      encodeSdfFromRgba(new Uint8ClampedArray([...top, ...bottom]), 5, 2, 4),
    )
    recovered.dispose()
  })

  it('reuses still-attached pixels when the worker cannot start', async () => {
    vi.stubGlobal(
      'Worker',
      vi.fn(function () {
        throw new Error('CSP')
      }),
    )
    const source = raster()
    const atlas = await buildCpuSdfAtlas(source, { cpuWorker: true })
    expect([...((atlas.texture as DataTexture).image.data as Uint8Array)]).toEqual([
      ...encodeSdfFromAlpha(new Uint8Array([0, 0, 255, 0, 0]), 5, 1, 4),
    ])
    expect(vi.mocked(source.canvas).getContext.mock.calls).toHaveLength(1)
    atlas.dispose()
  })

  it('uses workers by default for direct callers and gates controller callers by pixel threshold', async () => {
    const Worker = vi.fn(function () {
      throw new Error('CSP')
    })
    vi.stubGlobal('Worker', Worker)
    const directDefault = await buildCpuSdfAtlas(raster())
    expect(Worker).toHaveBeenCalledOnce()
    Worker.mockClear()
    const smallPolicy = await buildCpuSdfAtlas(raster(), {}, undefined, true)
    expect(Worker).not.toHaveBeenCalled()
    const first = await buildCpuSdfAtlas(raster(), { cpuWorker: false })
    expect(Worker).not.toHaveBeenCalled()
    const second = await buildCpuSdfAtlas(raster(), { cpuWorker: true })
    expect(Worker).toHaveBeenCalledOnce()
    // Medium atlases (160_001 .. 999_999 px) skip cold worker spawn under controller policy,
    // use workers when warm/prewarmed, and >= 1_000_000 px spawns a cold worker.
    const mediumCanvas = document.createElement('canvas')
    vi.spyOn(mediumCanvas, 'getContext').mockReturnValue({
      getImageData: () => ({ data: new Uint8ClampedArray(401 * 400 * 4) }),
    } as unknown as CanvasRenderingContext2D)
    const mediumCold = await buildCpuSdfAtlas(
      {
        canvas: mediumCanvas,
        width: 401,
        height: 400,
        bakeSize: 32,
        pxRange: 4,
        glyphs: new Map(),
      },
      {},
      undefined,
      true,
    )
    expect(Worker).toHaveBeenCalledOnce()

    const hugeCanvas = document.createElement('canvas')
    vi.spyOn(hugeCanvas, 'getContext').mockReturnValue({
      getImageData: () => ({ data: new Uint8ClampedArray(1000 * 1000 * 4) }),
    } as unknown as CanvasRenderingContext2D)
    const huge = await buildCpuSdfAtlas(
      {
        canvas: hugeCanvas,
        width: 1000,
        height: 1000,
        bakeSize: 32,
        pxRange: 4,
        glyphs: new Map(),
      },
      {},
      undefined,
      true,
    )
    expect(Worker).toHaveBeenCalledTimes(2)
    directDefault.dispose()
    smallPolicy.dispose()
    first.dispose()
    second.dispose()
    mediumCold.dispose()
    huge.dispose()
  })

  it('uses warm/prewarmed workers above 160_000 px without paying cold spawn', async () => {
    let constructions = 0
    class WarmCheckWorker extends FakeWorker {
      override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
        const cloned = structuredClone(data, transfer ? { transfer } : undefined) as {
          width: number
          height: number
        }
        queueMicrotask(() => {
          this.onmessage?.(
            new MessageEvent('message', { data: new Uint8Array(cloned.width * cloned.height) }),
          )
        })
      })
      constructor() {
        super()
        constructions++
      }
    }
    vi.stubGlobal('Worker', WarmCheckWorker)
    const handle = prewarmCpuWorkers(1)
    expect(constructions).toBe(1)

    const mediumCanvas = document.createElement('canvas')
    vi.spyOn(mediumCanvas, 'getContext').mockReturnValue({
      getImageData: () => ({ data: new Uint8ClampedArray(401 * 400 * 4) }),
    } as unknown as CanvasRenderingContext2D)
    const mediumWarm = await buildCpuSdfAtlas(
      {
        canvas: mediumCanvas,
        width: 401,
        height: 400,
        bakeSize: 32,
        pxRange: 4,
        glyphs: new Map(),
      },
      {},
      undefined,
      true,
    )
    expect(constructions).toBe(1)
    mediumWarm.dispose()
    handle.dispose()
  })

  it('loads the page encoder only for a main-thread bake and checks cancellation after import', async () => {
    const controller = new AbortController()
    const encodeSdfFromRgba = vi.fn()
    const load = vi.fn(() => {
      controller.abort(new Error('cancelled while loading the page encoder'))
      return { encodeSdfFromRgba, encodeSdfFromRgbaSlices: vi.fn() }
    })
    const bytes = new Uint8Array(5)
    vi.resetModules()
    vi.doMock('../src/atlas/cpuSdf.js', load)
    vi.doMock('../src/atlas/cpuWorker.js', () => ({ encodeInWorker: () => Promise.resolve(bytes) }))
    vi.stubGlobal('Worker', FakeWorker)
    try {
      const { buildCpuSdfAtlas } = await import('../src/atlas/cpuAtlas.js')
      const atlas = await buildCpuSdfAtlas(raster(), { cpuWorker: true })
      expect((atlas.texture as DataTexture).image.data).toBe(bytes)
      atlas.dispose()
      expect(load).not.toHaveBeenCalled()
      await expect(
        buildCpuSdfAtlas(raster(), { cpuWorker: false, signal: controller.signal }),
      ).rejects.toThrow('cancelled while loading the page encoder')
      expect(load).toHaveBeenCalledOnce()
      expect(encodeSdfFromRgba).not.toHaveBeenCalled()
    } finally {
      vi.doUnmock('../src/atlas/cpuWorker.js')
      vi.doUnmock('../src/atlas/cpuSdf.js')
      vi.resetModules()
    }
  })

  it('does not fall back to synchronous work after cancellation', async () => {
    const controller = new AbortController()
    vi.stubGlobal(
      'Worker',
      class extends FakeWorker {
        override postMessage = vi.fn(() =>
          controller.abort(new DOMException('cancelled', 'AbortError')),
        )
      },
    )
    const source = raster()
    await expect(
      buildCpuSdfAtlas(source, { cpuWorker: true, signal: controller.signal }),
    ).rejects.toThrow('cancelled')
    expect(vi.mocked(source.canvas).getContext.mock.calls).toHaveLength(1)
    expect(FakeWorker.latest.terminate).toHaveBeenCalledOnce()
  })
})

describe('the CPU SDF worker module', () => {
  it('encodes the alpha of the pixels it is sent, exactly as the page would', async () => {
    const posted: { value: Uint8Array; transfer: ArrayBuffer[] }[] = []
    vi.stubGlobal('onmessage', null)
    vi.stubGlobal('postMessage', (value: Uint8Array, transfer: ArrayBuffer[]) =>
      posted.push({ value, transfer }),
    )
    vi.resetModules()
    await import('../src/atlas/cpuSdf.worker.js')
    const handler = (globalThis as unknown as { onmessage: (event: object) => void }).onmessage
    // Antialiased coverage on every channel, so only alpha may count.
    let seed = 41
    const width = 37
    const height = 23
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed >>> 24
    })
    const expected = encodeSdfFromAlpha(alphaOfRgba(rgba, width * height), width, height, 6)
    handler({ data: { rgba, width, height, pxRange: 6 } })
    expect(posted).toHaveLength(1)
    expect([...posted[0]!.value]).toEqual([...expected])
    expect(posted[0]!.transfer).toEqual([posted[0]!.value.buffer])
  })

  it('reuses a pre-warmed worker, suppresses early load errors without detaching input, and disposes idempotently', async () => {
    let constructions = 0
    vi.stubGlobal(
      'Worker',
      class extends FakeWorker {
        constructor() {
          super()
          constructions++
        }
      },
    )
    const prepared = prepareCpuWorker()!
    expect(prepared).not.toBeNull()
    expect(constructions).toBe(1)
    const worker = FakeWorker.latest

    const input = pixels([0, 255, 0])
    const expected = encodeSdfFromAlpha(new Uint8Array([0, 255, 0]), 3, 1, 4)
    const promise = encodeInWorker(input, 3, 1, 4, undefined, prepared)
    expect(constructions).toBe(1)
    expect(input.byteLength).toBe(0)
    worker.onmessage!(new MessageEvent('message', { data: expected }))
    await expect(promise).resolves.toEqual(expected)
    // Repeated dispose (e.g. from DomSdf finally) does not kill the now-pooled warm worker.
    prepared.dispose()
    expect(worker.terminate).not.toHaveBeenCalled()

    // Early error before encodeInWorker must not detach pixels or throw unhandled error.
    // Note prepareCpuWorker() claims the idle warm worker if available, so drain it via error.
    const failed = prepareCpuWorker()!
    expect(constructions).toBe(1)
    const failedWorker = FakeWorker.latest
    expect(failedWorker).toBe(worker)
    const earlyEvent = new ErrorEvent('error', { message: 'CSP blocked', cancelable: true })
    failedWorker.onerror!(earlyEvent)
    expect(earlyEvent.defaultPrevented).toBe(true)
    const kept = pixels([0, 255, 0])
    await expect(encodeInWorker(kept, 3, 1, 4, undefined, failed)).rejects.toThrow('CSP blocked')
    expect(kept.byteLength).toBe(12)
    expect(failedWorker.terminate).toHaveBeenCalledOnce()
  })

  it('spawns dedicated workers when busy, pools up to 6 idle workers, and terminates on overflow, abort, and error', async () => {
    const workers: FakeWorker[] = []
    vi.stubGlobal(
      'Worker',
      class extends FakeWorker {
        constructor() {
          super()
          workers.push(this)
        }
      },
    )

    // Start seven overlapping bakes: up to 6 return to the warm pool; the 7th terminates on overflow.
    const expected1 = encodeSdfFromAlpha(new Uint8Array([0, 255, 0]), 3, 1, 4)
    const expected2 = encodeSdfFromAlpha(new Uint8Array([255, 0, 0]), 3, 1, 4)
    const pending = Array.from({ length: 7 }, (_, i) =>
      encodeInWorker(pixels(i === 1 ? [255, 0, 0] : [0, 255, 0]), 3, 1, 4),
    )
    expect(workers).toHaveLength(7)

    for (let i = 0; i < 6; i++) {
      const exp = i === 1 ? expected2 : expected1
      workers[i]!.onmessage!(new MessageEvent('message', { data: exp }))
      await expect(pending[i]).resolves.toEqual(exp)
      expect(workers[i]!.terminate).not.toHaveBeenCalled()
    }
    workers[6]!.onmessage!(new MessageEvent('message', { data: expected1 }))
    await expect(pending[6]).resolves.toEqual(expected1)
    expect(workers[6]!.terminate).toHaveBeenCalledOnce()

    // LIFO reuse pops workers[5] from the warm pool; aborting terminates it rather than re-pooling.
    const controller = new AbortController()
    const aborted = encodeInWorker(pixels([0, 255, 0]), 3, 1, 4, controller.signal)
    expect(workers).toHaveLength(7)
    controller.abort(new DOMException('aborted', 'AbortError'))
    await expect(aborted).rejects.toThrow()
    expect(workers[5]!.terminate).toHaveBeenCalledOnce()

    // An invalid result on a pooled worker also terminates rather than re-pooling.
    const bad = encodeInWorker(pixels([0, 255, 0]), 3, 1, 4)
    expect(workers).toHaveLength(7)
    workers[4]!.onmessage!(new MessageEvent('message', { data: new Uint8Array([1]) }))
    await expect(bad).rejects.toThrow()
    expect(workers[4]!.terminate).toHaveBeenCalledOnce()

    // Unrefs idle timeout handle when the host timer returns an unref-capable object.
    const unref = vi.fn()
    vi.stubGlobal(
      'setTimeout',
      vi.fn(() => ({ unref }) as unknown as ReturnType<typeof setTimeout>),
    )
    vi.stubGlobal('clearTimeout', vi.fn())
    const reused = encodeInWorker(pixels([0, 255, 0]), 3, 1, 4)
    workers[3]!.onmessage!(new MessageEvent('message', { data: expected1 }))
    await expect(reused).resolves.toEqual(expected1)
    expect(unref).toHaveBeenCalledOnce()
  })

  it('offloads every strip when workers are explicitly requested after a CPU bake', async () => {
    // A prior main-thread bake leaves the hybrid encoder available for default callers.
    await loadCpuEncoder()
    const width = 512
    const height = 512
    const pxRange = 12
    const rgba = new Uint8ClampedArray(width * height * 4)
    rgba[(256 * width + 125) * 4 + 3] = 255 // Right at the strip boundary.
    const canvas = document.createElement('canvas')
    vi.spyOn(canvas, 'getContext').mockReturnValue({
      getImageData: () => ({ data: rgba.slice() }),
    } as unknown as CanvasRenderingContext2D)
    const source = { canvas, width, height, pxRange, bakeSize: 96, glyphs: new Map() }
    const starts: number[] = []
    class StripWorker extends FakeWorker {
      override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
        const strip = structuredClone(data, transfer ? { transfer } : undefined) as {
          rgba: Uint8ClampedArray
          height: number
          outStart: number
          outEnd: number
        }
        starts.push(strip.outStart)
        const result = encodeSdfFromRgba(
          new Uint8ClampedArray(strip.rgba),
          width,
          strip.height,
          pxRange,
          strip.outStart,
          strip.outEnd,
        )
        queueMicrotask(() => this.onmessage?.(new MessageEvent('message', { data: result })))
      })
    }
    vi.stubGlobal('Worker', StripWorker)
    vi.stubGlobal('navigator', { hardwareConcurrency: 4 })

    const expected = encodeSdfFromRgba(rgba, width, height, pxRange)
    for (const options of [{ cpuWorker: true }, {}]) {
      starts.length = 0
      const atlas = await buildCpuSdfAtlas(source, options)
      const output = (atlas.texture as DataTexture).image.data as Uint8Array
      atlas.dispose()
      // Only the first worker strip starts at zero. The second has a 7-row halo.
      expect(starts).toEqual(options.cpuWorker ? [0, 7] : [7])
      expect(output.every((value, index) => value === expected[index])).toBe(true)
    }
  })

  it('splits large atlases into haloed horizontal strips across pooled workers and cleans up on abort', async () => {
    const dispatches: {
      worker: FakeWorker
      payload: {
        rgba: Uint8ClampedArray
        width: number
        height: number
        pxRange: number
        outStart?: number
        outEnd?: number
      }
    }[] = []
    class StripWorker extends FakeWorker {
      override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
        const cloned = structuredClone(
          data,
          transfer ? { transfer } : undefined,
        ) as (typeof dispatches)[number]['payload']
        // Node's structuredClone returns a root-realm view; re-wrap in this realm like a worker does.
        cloned.rgba = new Uint8ClampedArray(cloned.rgba)
        dispatches.push({ worker: this, payload: cloned })
      })
    }
    vi.stubGlobal('Worker', StripWorker)

    const width = 512
    const height = 512
    const pxRange = 12
    const rgba = new Uint8ClampedArray(width * height * 4)
    for (let y = 200; y < 320; y++) {
      for (let x = 200; x < 320; x++) {
        rgba[(y * width + x) * 4 + 3] = 255
      }
    }
    const expected = encodeSdfFromRgba(rgba.slice(), width, height, pxRange)
    const promise = encodeInWorker(rgba, width, height, pxRange)
    expect(dispatches.length).toBeGreaterThanOrEqual(2)
    expect(rgba.byteLength).toBe(0)

    for (const { worker, payload } of dispatches) {
      const strip = encodeSdfFromRgba(
        payload.rgba,
        payload.width,
        payload.height,
        payload.pxRange,
        payload.outStart,
        payload.outEnd,
      )
      queueMicrotask(() => worker.onmessage?.(new MessageEvent('message', { data: strip })))
    }
    const result = await promise
    expect(result).toEqual(expected)

    // Aborting terminates every active strip worker.
    dispatches.length = 0
    const controller = new AbortController()
    const aborted = encodeInWorker(
      new Uint8ClampedArray(width * height * 4),
      width,
      height,
      pxRange,
      controller.signal,
    )
    expect(dispatches.length).toBeGreaterThanOrEqual(2)
    controller.abort(new DOMException('cancel strips', 'AbortError'))
    await expect(aborted).rejects.toThrow('cancel strips')
    for (const { worker } of dispatches) {
      expect(worker.terminate).toHaveBeenCalledOnce()
    }
  })

  it('prewarms pooled workers, claims them for >= 500_000 px 4-strip encodes, and disposes only idle owned workers', async () => {
    const workers: FakeWorker[] = []
    const dispatches: {
      worker: FakeWorker
      payload: {
        rgba: Uint8ClampedArray
        width: number
        height: number
        pxRange: number
        outStart?: number
        outEnd?: number
      }
    }[] = []
    class PrewarmWorker extends FakeWorker {
      override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
        const cloned = structuredClone(
          data,
          transfer ? { transfer } : undefined,
        ) as (typeof dispatches)[number]['payload']
        cloned.rgba = new Uint8ClampedArray(cloned.rgba)
        dispatches.push({ worker: this, payload: cloned })
      })
      constructor() {
        super()
        workers.push(this)
      }
    }
    vi.stubGlobal('Worker', PrewarmWorker)
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 })

    const handle = prewarmCpuWorkers(4)
    expect(workers).toHaveLength(4)
    for (const w of workers) {
      expect(w.postMessage).not.toHaveBeenCalled()
    }

    // A 404x1596 (644,784 px >= 500,000 px) atlas splits into 4 strips and claims all 4 prewarmed workers.
    const width = 404
    const height = 1596
    const pxRange = 12
    const rgba = new Uint8ClampedArray(width * height * 4)
    rgba[(800 * width + 200) * 4 + 3] = 255
    const promise = encodeInWorker(rgba, width, height, pxRange)
    expect(workers).toHaveLength(4)
    expect(dispatches).toHaveLength(4)

    for (const { worker, payload } of dispatches) {
      const strip = encodeSdfFromRgba(
        payload.rgba,
        payload.width,
        payload.height,
        payload.pxRange,
        payload.outStart,
        payload.outEnd,
      )
      queueMicrotask(() => worker.onmessage?.(new MessageEvent('message', { data: strip })))
    }
    const result = await promise
    expect(result).toHaveLength(width * height)
    for (const w of workers) expect(w.terminate).not.toHaveBeenCalled()

    // A 512x512 (262,144 px < 500,000 px) atlas stays at 2 strips while the other 2 remain idle in pool.
    dispatches.length = 0
    const halfPromise = encodeInWorker(new Uint8ClampedArray(512 * 512 * 4), 512, 512, 12)
    expect(dispatches).toHaveLength(2)

    // Disposing the prewarm handle terminates only the 2 still-idle owned workers, leaving the 2 active workers running.
    handle.dispose()
    const terminatedCount = workers.filter((w) => w.terminate.mock.calls.length === 1).length
    expect(terminatedCount).toBe(2)
    for (const { worker } of dispatches) {
      expect(worker.terminate).not.toHaveBeenCalled()
      queueMicrotask(() =>
        worker.onmessage?.(new MessageEvent('message', { data: new Uint8Array(512 * 256) })),
      )
    }
    await expect(halfPromise).resolves.toHaveLength(512 * 512)

    // No-op handle on count <= 0 or CSP Worker failure.
    prewarmCpuWorkers(0).dispose()
    vi.stubGlobal(
      'Worker',
      vi.fn(function () {
        throw new Error('CSP')
      }),
    )
    expect(() => prewarmCpuWorkers(4).dispose()).not.toThrow()
  })

  it('adopts early head workers, ignores foreign Worker instances, and avoids duplicate prewarm spawns', async () => {
    let constructions = 0
    const dispatches: {
      worker: FakeWorker
      payload: {
        rgba: Uint8ClampedArray
        width: number
        height: number
        pxRange: number
        outStart?: number
        outEnd?: number
      }
    }[] = []
    class EarlyWorker extends FakeWorker {
      override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
        const cloned = structuredClone(
          data,
          transfer ? { transfer } : undefined,
        ) as (typeof dispatches)[number]['payload']
        cloned.rgba = new Uint8ClampedArray(cloned.rgba)
        dispatches.push({ worker: this, payload: cloned })
      })
      constructor() {
        super()
        constructions++
      }
    }
    const foreignTerminate = vi.fn()
    const foreign = { constructor: () => undefined, terminate: foreignTerminate }
    vi.stubGlobal('Worker', EarlyWorker)
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 })

    const earlyPool = [
      foreign as unknown as Worker,
      new EarlyWorker() as unknown as Worker,
      new EarlyWorker() as unknown as Worker,
      new EarlyWorker() as unknown as Worker,
      new EarlyWorker() as unknown as Worker,
    ]
    constructions = 0
    ;(globalThis as Record<symbol, unknown>)[Symbol.for('ultraTextEarlyWorkers')] = {
      cpu: earlyPool,
    }

    // prewarmCpuWorkers(4) sees 4 matching early workers and spawns 0 extras.
    const handle = prewarmCpuWorkers(4)
    expect(constructions).toBe(0)
    handle.dispose()

    // prepareCpuWorker adopts the first valid early worker (skipping the foreign instance).
    const prepared = prepareCpuWorker()!
    expect(prepared).not.toBeNull()
    expect(constructions).toBe(0)
    expect(foreignTerminate).not.toHaveBeenCalled()

    const width = 404
    const height = 1596
    const pxRange = 12
    const rgba = new Uint8ClampedArray(width * height * 4)
    rgba[(400 * width + 100) * 4 + 3] = 255
    const expected = encodeSdfFromRgba(rgba.slice(), width, height, pxRange)

    const promise = encodeInWorker(rgba, width, height, pxRange, undefined, prepared)
    expect(constructions).toBe(0)
    expect(dispatches).toHaveLength(4)
    expect(earlyPool).toHaveLength(0)

    for (const { worker, payload } of dispatches) {
      const strip = encodeSdfFromRgba(
        payload.rgba,
        payload.width,
        payload.height,
        payload.pxRange,
        payload.outStart,
        payload.outEnd,
      )
      queueMicrotask(() => worker.onmessage?.(new MessageEvent('message', { data: strip })))
    }
    await expect(promise).resolves.toEqual(expected)
    expect(foreignTerminate).not.toHaveBeenCalled()
  })

  it('encodes strip 0 on the main thread when encodeStripSync is provided for multi-strip bakes', async () => {
    const workers: FakeWorker[] = []
    const dispatches: {
      worker: FakeWorker
      payload: {
        rgba: Uint8ClampedArray
        width: number
        height: number
        pxRange: number
        outStart?: number
        outEnd?: number
      }
    }[] = []
    class HybridWorker extends FakeWorker {
      override postMessage = vi.fn((data: unknown, transfer?: Transferable[]) => {
        const cloned = structuredClone(
          data,
          transfer ? { transfer } : undefined,
        ) as (typeof dispatches)[number]['payload']
        cloned.rgba = new Uint8ClampedArray(cloned.rgba)
        dispatches.push({ worker: this, payload: cloned })
      })
      constructor() {
        super()
        workers.push(this)
      }
    }
    vi.stubGlobal('Worker', HybridWorker)
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 })

    const width = 404
    const height = 1596
    const pxRange = 12
    const rgba = new Uint8ClampedArray(width * height * 4)
    rgba[(200 * width + 100) * 4 + 3] = 255
    rgba[(900 * width + 220) * 4 + 3] = 180
    const expected = encodeSdfFromRgba(rgba.slice(), width, height, pxRange)

    const syncCalls: number[][] = []
    const syncSpy = (
      buf: Uint8ClampedArray,
      w: number,
      h: number,
      r: number,
      outStart: number,
      outEnd: number,
    ): Uint8Array => {
      syncCalls.push([w, h, r, outStart, outEnd])
      return encodeSdfFromRgba(buf, w, h, r, outStart, outEnd)
    }

    const promise = encodeInWorker(rgba, width, height, pxRange, undefined, null, syncSpy)
    // 4 strips total: strip 0 on main thread, strips 1..3 across 3 workers; rgba stays attached.
    expect(workers).toHaveLength(3)
    expect(dispatches).toHaveLength(3)
    expect(syncCalls).toEqual([[width, height, pxRange, 0, Math.floor(height / 4)]])
    expect(rgba.byteLength).toBe(width * height * 4)

    for (const { worker, payload } of dispatches) {
      const strip = encodeSdfFromRgba(
        payload.rgba,
        payload.width,
        payload.height,
        payload.pxRange,
        payload.outStart,
        payload.outEnd,
      )
      queueMicrotask(() => worker.onmessage?.(new MessageEvent('message', { data: strip })))
    }
    await expect(promise).resolves.toEqual(expected)

    // Single-strip inputs (< STRIP_MIN_PIXELS) still transfer rgba directly.
    dispatches.length = 0
    syncCalls.length = 0
    const small = pixels([0, 255, 0])
    const smallExpected = encodeSdfFromAlpha(new Uint8Array([0, 255, 0]), 3, 1, 4)
    const smallPromise = encodeInWorker(small, 3, 1, 4, undefined, null, syncSpy)
    expect(syncCalls).toHaveLength(0)
    expect(small.byteLength).toBe(0)
    expect(dispatches).toHaveLength(1)
    dispatches[0]!.worker.onmessage?.(new MessageEvent('message', { data: smallExpected }))
    await expect(smallPromise).resolves.toEqual(smallExpected)

    // Synchronous error inside encodeStripSync settles active worker tasks and rejects cleanly.
    dispatches.length = 0
    const failing = encodeInWorker(rgba, width, height, pxRange, undefined, null, () => {
      throw new Error('sync strip failed')
    })
    for (const { worker } of dispatches) {
      queueMicrotask(() =>
        worker.onmessage?.(new MessageEvent('message', { data: new Uint8Array(width * 399) })),
      )
    }
    await expect(failing).rejects.toThrow('sync strip failed')
  })

  it('disposes prepared worker on pre-aborted entry and releases warm workers if strip slicing throws', async () => {
    const aborted = new AbortController()
    aborted.abort(new DOMException('already aborted', 'AbortError'))
    const prepared = { error: undefined, take: vi.fn(), dispose: vi.fn() }
    expect(() =>
      encodeInWorker(pixels([0, 255, 0]), 3, 1, 4, aborted.signal, prepared as never),
    ).toThrow('already aborted')
    expect(prepared.dispose).toHaveBeenCalledOnce()
    expect(prepared.take).not.toHaveBeenCalled()

    // Multi-strip slicing error on strip 2 leaves un-dispatched pooled workers reusable via warm pool.
    let constructions = 0
    const created: FakeWorker[] = []
    vi.stubGlobal(
      'Worker',
      class extends FakeWorker {
        override postMessage = vi.fn((data: unknown) => {
          const payload = data as { width: number; outStart?: number; outEnd?: number }
          const rows = (payload.outEnd ?? 0) - (payload.outStart ?? 0)
          queueMicrotask(() =>
            this.onmessage?.(
              new MessageEvent('message', { data: new Uint8Array(payload.width * rows) }),
            ),
          )
        })
        constructor() {
          super()
          constructions++
          created.push(this)
        }
      },
    )
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 })

    const width = 404
    const height = 1596
    const pxRange = 12
    const rgba = new Uint8ClampedArray(width * height * 4)
    let slices = 0
    const sliceSpy = vi.spyOn(rgba, 'slice').mockImplementation(function (
      this: Uint8ClampedArray,
      start?: number,
      end?: number,
    ) {
      slices++
      if (slices === 2) throw new Error('strip slice failed')
      return new Uint8ClampedArray(this.subarray(start, end))
    })

    try {
      await expect(encodeInWorker(rgba, width, height, pxRange)).rejects.toThrow(
        'strip slice failed',
      )
      expect(constructions).toBe(4)
      expect(created[0]!.postMessage).toHaveBeenCalledOnce()
      expect(created[1]!.postMessage).not.toHaveBeenCalled()
      expect(created[2]!.postMessage).not.toHaveBeenCalled()
      expect(created[3]!.postMessage).not.toHaveBeenCalled()

      sliceSpy.mockRestore()
      await expect(
        encodeInWorker(new Uint8ClampedArray(rgba), width, height, pxRange),
      ).resolves.toHaveLength(width * height)
      // All 4 workers came from the warm pool rather than constructing extra workers.
      expect(constructions).toBe(4)
    } finally {
      sliceSpy.mockRestore()
    }
  })
})
