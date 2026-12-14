import { WebGPUBackend, type BufferAttribute, type WebGPURenderer } from 'three/webgpu'
import type * as ThreeTsl from 'three/tsl'
import { describe, expect, it, vi } from 'vitest'
const failures = vi.hoisted(() => ({ after: Infinity, calls: 0 }))
vi.mock('three/tsl', async (importOriginal) => {
  const actual = await importOriginal<typeof ThreeTsl>()
  const storage: typeof actual.storage = (...args: Parameters<typeof actual.storage>) => {
    if (++failures.calls === failures.after) throw new Error('storage failure')
    return actual.storage(...args)
  }
  return { ...actual, storage }
})
import {
  abortable,
  createRetainedWindfoilStorage,
  createWindfoilStorage,
} from '../src/windfoil/storage.js'
describe('Windfoil storage transactions', () => {
  it('releases partial storage when node creation fails', () => {
    const destroyAttribute = vi.fn<(attribute: BufferAttribute) => void>(),
      renderer = {
        backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
          has: () => true,
          destroyAttribute,
        }),
        info: { destroyAttribute: vi.fn() },
      } as unknown as WebGPURenderer
    failures.calls = 0
    failures.after = 2
    expect(() =>
      createWindfoilStorage(renderer, { curves: new Float32Array(2), rows: new Uint32Array(1) }),
    ).toThrow('storage failure')
    expect(destroyAttribute).toHaveBeenCalledTimes(2)
    failures.after = Infinity
  })
  it('preserves rejection reasons and abort listeners are removed on completion', async () => {
    const controller = new AbortController(),
      remove = vi.spyOn(controller.signal, 'removeEventListener')
    // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
    await expect(abortable(Promise.reject('provider failure'), controller.signal)).rejects.toBe(
      'provider failure',
    )
    expect(remove).toHaveBeenCalledOnce()
    await expect(abortable(Promise.resolve(42), controller.signal)).resolves.toBe(42)
    expect(remove).toHaveBeenCalledTimes(2)
    const abort = new AbortController(),
      promise = abortable(new Promise(() => undefined), abort.signal)
    abort.abort()
    await expect(promise).rejects.toMatchObject({ name: 'AbortError' })
  })
  it('returns false from grow() before reallocating curves if needRows exceeds maxRows', () => {
    const destroyAttribute = vi.fn<(attribute: BufferAttribute) => void>()
    const renderer = {
      backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
        device: { limits: { maxStorageBufferBindingSize: 256, maxBufferSize: 256 } },
        has: () => true,
        destroyAttribute,
      }),
      info: { destroyAttribute: vi.fn() },
    } as unknown as WebGPURenderer
    const headroom = { minCurveFloats: 16, minRowUints: 4, rowAlign: 1 }
    const storage = createRetainedWindfoilStorage(
      renderer,
      { curves: new Float32Array(4), rows: new Uint32Array(1) },
      headroom,
    )
    expect(storage.curveCapacityFloats).toBe(20)
    expect(storage.grow!(32, 80, 4, 1, headroom)).toBe(false)
    expect(destroyAttribute).not.toHaveBeenCalled()
    expect(storage.curveCapacityFloats).toBe(20)
    storage.dispose()
  })
})
