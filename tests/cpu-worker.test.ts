import type { DataTexture } from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { buildCpuSdfAtlas } from '../src/atlas/cpuAtlas.js'
import { alphaOfRgba, encodeSdfFromAlpha, encodeSdfFromRgba } from '../src/atlas/cpuSdf.js'
import { disposeCpuWorkerPool, encodeInWorker, prepareCpuWorker } from '../src/atlas/cpuWorker.js'
import type { RasterAtlas } from '../src/types.js'

class FakeWorker {
  static latest: FakeWorker
  onmessage: ((event: MessageEvent<unknown>) => void) | null = null
  onerror: ((event: ErrorEvent) => void) | null = null
  onmessageerror: (() => void) | null = null
  terminate = vi.fn()
  postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
    // Actually detach the input, so fallback tests exercise the browser's ownership rule.
    structuredClone(data, { transfer })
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
        override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
          structuredClone(data, { transfer })
          queueMicrotask(() => this.onerror!(new ErrorEvent('error', { message: 'blocked' })))
        })
      },
    )
    const source = raster()
    const atlas = await buildCpuSdfAtlas(source)
    expect([...((atlas.texture as DataTexture).image.data as Uint8Array)]).toEqual([
      ...encodeSdfFromAlpha(new Uint8Array([0, 0, 255, 0, 0]), 5, 1, 4),
    ])
    expect(vi.mocked(source.canvas).getContext.mock.calls).toHaveLength(2)
    expect(FakeWorker.latest.terminate).toHaveBeenCalledOnce()
    atlas.dispose()
  })

  it('reuses still-attached pixels when the worker cannot start', async () => {
    vi.stubGlobal(
      'Worker',
      vi.fn(function () {
        throw new Error('CSP')
      }),
    )
    const source = raster()
    const atlas = await buildCpuSdfAtlas(source)
    expect([...((atlas.texture as DataTexture).image.data as Uint8Array)]).toEqual([
      ...encodeSdfFromAlpha(new Uint8Array([0, 0, 255, 0, 0]), 5, 1, 4),
    ])
    expect(vi.mocked(source.canvas).getContext.mock.calls).toHaveLength(1)
    atlas.dispose()
  })

  it('can explicitly skip workers and survives a blocked worker constructor', async () => {
    const Worker = vi.fn(function () {
      throw new Error('CSP')
    })
    vi.stubGlobal('Worker', Worker)
    const first = await buildCpuSdfAtlas(raster(), { cpuWorker: false })
    expect(Worker).not.toHaveBeenCalled()
    const second = await buildCpuSdfAtlas(raster())
    expect(Worker).toHaveBeenCalledOnce()
    first.dispose()
    second.dispose()
  })

  it('loads the page encoder only for a main-thread bake and checks cancellation after import', async () => {
    const controller = new AbortController()
    const encodeSdfFromRgba = vi.fn()
    const load = vi.fn(() => {
      controller.abort(new Error('cancelled while loading the page encoder'))
      return { encodeSdfFromRgba }
    })
    const bytes = new Uint8Array(5)
    vi.resetModules()
    vi.doMock('../src/atlas/cpuSdf.js', load)
    vi.doMock('../src/atlas/cpuWorker.js', () => ({ encodeInWorker: () => Promise.resolve(bytes) }))
    vi.stubGlobal('Worker', FakeWorker)
    try {
      const { buildCpuSdfAtlas } = await import('../src/atlas/cpuAtlas.js')
      const atlas = await buildCpuSdfAtlas(raster())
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
    await expect(buildCpuSdfAtlas(source, { signal: controller.signal })).rejects.toThrow(
      'cancelled',
    )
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
      override postMessage = vi.fn((data: unknown, transfer: Transferable[]) => {
        const cloned = structuredClone(data, { transfer }) as (typeof dispatches)[number]['payload']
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
})
