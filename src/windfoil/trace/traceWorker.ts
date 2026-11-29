import type {
  TraceWorkerGlyphResult,
  TraceWorkerPackedResult,
  TraceWorkerRequest,
} from './traceOutline.worker.js'

export type {
  TraceWorkerGlyphResult,
  TraceWorkerRequest,
  TraceWorkerTile,
} from './traceOutline.worker.js'

/** Pre-spawned outline trace module worker overlapped with font loading and canvas drawing. */
export interface PreparedTraceWorker {
  readonly error: unknown
  take(): Worker | null
  dispose(): void
}

const IDLE_TIMEOUT_MS = 10_000
const MAX_POOL = 4

interface PooledWorker {
  readonly worker: Worker
  readonly ctor: typeof Worker
  timer: ReturnType<typeof setTimeout> | null
}

const warmPool: PooledWorker[] = []

function removeEntry(entry: PooledWorker, terminate: boolean): void {
  const index = warmPool.indexOf(entry)
  if (index >= 0) warmPool.splice(index, 1)
  if (entry.timer !== null) {
    clearTimeout(entry.timer)
    entry.timer = null
  }
  entry.worker.onerror = null
  entry.worker.onmessage = null
  entry.worker.onmessageerror = null
  if (terminate) entry.worker.terminate()
}

function takeWarm(): Worker | null {
  while (warmPool.length > 0) {
    const entry = warmPool.pop()!
    if (typeof Worker === 'undefined' || entry.ctor !== Worker) {
      removeEntry(entry, true)
      continue
    }
    if (entry.timer !== null) {
      clearTimeout(entry.timer)
      entry.timer = null
    }
    entry.worker.onerror = null
    entry.worker.onmessage = null
    entry.worker.onmessageerror = null
    return entry.worker
  }
  return null
}

function releaseWarm(worker: Worker, ctor: typeof Worker): void {
  worker.onmessage = null
  worker.onmessageerror = null
  if (warmPool.length >= MAX_POOL || typeof Worker === 'undefined' || ctor !== Worker) {
    worker.onerror = null
    worker.terminate()
    return
  }
  const entry: PooledWorker = { worker, ctor, timer: null }
  const timer = setTimeout(() => {
    removeEntry(entry, true)
  }, IDLE_TIMEOUT_MS)
  ;(timer as { unref?: () => void }).unref?.()
  entry.timer = timer
  worker.onerror = (event) => {
    event.preventDefault()
    removeEntry(entry, true)
  }
  warmPool.push(entry)
}

/** @internal Returns the number of idle pooled outline trace workers. */
export function warmTraceWorkerCount(): number {
  return warmPool.length
}

/** @internal Terminates any idle pooled outline trace workers. */
export function disposeTraceWorkerPool(): void {
  while (warmPool.length > 0) {
    removeEntry(warmPool[warmPool.length - 1]!, true)
  }
}

function spawnWorker(): Worker {
  return new Worker(new URL('./traceOutline.worker.js', import.meta.url), { type: 'module' })
}

/** @internal Starts or claims a warm trace worker early so load/compile overlaps canvas drawing. */
export function prepareTraceWorker(): PreparedTraceWorker | null {
  if (typeof Worker === 'undefined') return null
  const pooled = takeWarm()
  try {
    const worker = pooled ?? spawnWorker()
    let closed = false
    let taken = false
    let earlyError: unknown
    worker.onerror = (event) => {
      event.preventDefault()
      earlyError = new Error(event.message || 'Outline trace worker failed')
    }
    return {
      get error() {
        return earlyError
      },
      take() {
        if (closed || taken || earlyError !== undefined) return null
        taken = true
        return worker
      },
      dispose() {
        if (closed || taken) return
        closed = true
        worker.onerror = null
        worker.terminate()
      },
    }
  } catch {
    return null
  }
}

function unpackResult(data: unknown, expectedCount: number): TraceWorkerGlyphResult[] | null {
  if (Array.isArray(data)) {
    if (data.length !== expectedCount) return null
    for (let i = 0; i < expectedCount; i++) {
      const item = data[i] as { quadratics?: unknown; bbox?: unknown } | undefined
      if (
        !item ||
        !(item.quadratics instanceof Float32Array) ||
        !Array.isArray(item.bbox) ||
        item.bbox.length !== 4
      ) {
        return null
      }
    }
    return data as TraceWorkerGlyphResult[]
  }
  if (!data || typeof data !== 'object') return null
  const packed = data as Partial<TraceWorkerPackedResult>
  if (
    !(packed.quadratics instanceof Float32Array) ||
    !(packed.bboxes instanceof Float32Array) ||
    !(packed.counts instanceof Int32Array) ||
    packed.counts.length !== expectedCount ||
    packed.bboxes.length !== expectedCount * 4
  ) {
    return null
  }
  const out = new Array<TraceWorkerGlyphResult>(expectedCount)
  let at = 0
  for (let i = 0; i < expectedCount; i++) {
    const len = packed.counts[i]!
    const next = at + len
    if (len < 0 || next > packed.quadratics.length) return null
    const bo = i * 4
    out[i] = {
      quadratics: packed.quadratics.subarray(at, next),
      bbox: [
        packed.bboxes[bo]!,
        packed.bboxes[bo + 1]!,
        packed.bboxes[bo + 2]!,
        packed.bboxes[bo + 3]!,
      ],
    }
    at = next
  }
  return out
}

/**
 * Traces a packed glyph sheet's coverage masks in a pooled Web Worker. The caller's `rgba` buffer
 * is transferred and detached on `postMessage`.
 */
export function traceSheetInWorker(
  request: TraceWorkerRequest,
  signal?: AbortSignal,
  prepared?: PreparedTraceWorker | null,
): Promise<TraceWorkerGlyphResult[]> {
  signal?.throwIfAborted()
  if (prepared?.error !== undefined) {
    const earlyError = prepared.error
    prepared.dispose()
    return Promise.reject(
      earlyError instanceof Error ? earlyError : new Error('Outline trace worker failed'),
    )
  }
  const owned = prepared?.take() ?? null
  const ctor = typeof Worker !== 'undefined' ? Worker : null
  if (!ctor && !owned) return Promise.reject(new Error('Worker is unavailable'))
  const pooled = owned ?? takeWarm()
  return new Promise((resolve, reject) => {
    let worker: Worker
    try {
      worker = pooled ?? spawnWorker()
    } catch (error) {
      // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
      reject(error)
      return
    }
    const workerCtor = ctor ?? (owned!.constructor as typeof Worker)
    let settled = false
    const finish = (error?: unknown, result?: TraceWorkerGlyphResult[]): void => {
      if (settled) return
      settled = true
      signal?.removeEventListener('abort', abort)
      if (result) {
        releaseWarm(worker, workerCtor)
        resolve(result)
      } else {
        worker.onmessage = null
        worker.onerror = null
        worker.onmessageerror = null
        worker.terminate()
        // AbortSignal.reason is caller-owned and can be any value.
        // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
        reject(error)
      }
    }
    const abort = (): void => finish(signal?.reason)
    signal?.addEventListener('abort', abort, { once: true })
    worker.onmessage = (event: MessageEvent<unknown>) => {
      const result = unpackResult(event.data, request.tiles.length)
      if (!result) {
        finish(new Error('Invalid outline trace worker result'))
      } else finish(undefined, result)
    }
    worker.onerror = (event) => {
      event.preventDefault()
      finish(new Error(event.message || 'Outline trace worker failed'))
    }
    worker.onmessageerror = () => finish(new Error('Outline trace worker transfer failed'))
    try {
      worker.postMessage(request, [request.rgba.buffer as ArrayBuffer])
    } catch (error) {
      finish(error)
    }
  })
}
