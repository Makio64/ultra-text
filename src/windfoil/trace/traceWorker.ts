import type {
  TraceWorkerGlyphResult,
  TraceWorkerPackedResult,
  TraceWorkerRequest,
} from './traceOutline.worker.js'

export type {
  TraceWorkerGlyphResult,
  TraceWorkerPackedResult,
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
const MAX_POOL = 6
const EARLY_WORKERS_SYM = Symbol.for('ultraTextEarlyWorkers')

function earlyTraceQueue(): (Worker | undefined)[] | undefined {
  return typeof Worker === 'undefined'
    ? undefined
    : (globalThis as Record<symbol, { trace?: (Worker | undefined)[] } | undefined>)[
        EARLY_WORKERS_SYM
      ]?.trace
}

const WORKER_FAILED = 'Outline trace worker failed'

type PooledWorker = [
  worker: Worker,
  ctor: typeof Worker,
  timer: ReturnType<typeof setTimeout> | null,
]

const warmPool: PooledWorker[] = []
const readyWorkers = new WeakSet<Worker>()
/** Set when a worker could load no tracer: the others cannot either. */
let tracerMissing = false
/** Ends the wait for each sheet that is with a worker. */
const waiting = new Set<(error: Error) => void>()

/** @internal Whether outlines can be traced in workers, as far as this page has seen. */
export const traceWorkersWork = (): boolean => typeof Worker !== 'undefined' && !tracerMissing

const isReady = (data: unknown): boolean =>
  Boolean(data && typeof data === 'object' && 'ready' in data)

function watchReady(worker: Worker): void {
  if (readyWorkers.has(worker) || worker.onmessage) return
  worker.onmessage = (event: MessageEvent<unknown>) => {
    if (isReady(event.data)) readyWorkers.add(worker)
  }
}

function clearHandlers(worker: Worker): void {
  worker.onerror = worker.onmessage = worker.onmessageerror = null
}

function removeEntry(entry: PooledWorker, terminate: boolean): void {
  const index = warmPool.indexOf(entry)
  if (index >= 0) warmPool.splice(index, 1)
  if (entry[2] !== null) clearTimeout(entry[2])
  entry[2] = null
  clearHandlers(entry[0])
  if (terminate) entry[0].terminate()
}

function takeWarm(): Worker | null {
  while (warmPool.length > 0) {
    const entry = warmPool.pop()!
    const valid = typeof Worker !== 'undefined' && entry[1] === Worker
    removeEntry(entry, !valid)
    if (valid) return entry[0]
  }
  const queue = earlyTraceQueue()
  if (queue?.length) {
    let pick = -1
    for (let i = 0; i < queue.length; i++) {
      const worker = queue[i]
      if (worker?.constructor !== Worker) continue
      watchReady(worker)
      if (readyWorkers.has(worker)) {
        pick = i
        break
      }
      if (pick < 0) pick = i
    }
    if (pick >= 0) {
      const worker = queue.splice(pick, 1)[0]!
      clearHandlers(worker)
      return worker
    }
  }
  return null
}

function releaseWarm(worker: Worker, ctor: typeof Worker): void {
  clearHandlers(worker)
  if (warmPool.length >= MAX_POOL || typeof Worker === 'undefined' || ctor !== Worker) {
    worker.terminate()
    return
  }
  const entry: PooledWorker = [worker, ctor, null]
  const timer = setTimeout(() => removeEntry(entry, true), IDLE_TIMEOUT_MS)
  ;(timer as { unref?: () => void }).unref?.()
  entry[2] = timer
  worker.onerror = (event) => {
    event.preventDefault()
    removeEntry(entry, true)
  }
  warmPool.push(entry)
}

/** @internal Returns the number of idle pooled outline trace workers. */
export function warmTraceWorkerCount(): number {
  let earlyCount = 0
  for (const w of earlyTraceQueue() ?? []) {
    if (w?.constructor === Worker) {
      watchReady(w)
      earlyCount++
    }
  }
  return warmPool.length + earlyCount
}

/** @internal Terminates any idle pooled outline trace workers. */
export function disposeTraceWorkerPool(): void {
  tracerMissing = false
  while (warmPool.length > 0) {
    removeEntry(warmPool[warmPool.length - 1]!, true)
  }
}

function spawnWorker(): Worker {
  return new Worker(new URL('./traceOutline.worker.js', import.meta.url), { type: 'module' })
}

/** @internal Starts or claims a warm trace worker early so load/compile overlaps canvas drawing. */
export function prepareTraceWorker(onIdle?: () => void): PreparedTraceWorker | null {
  if (typeof Worker === 'undefined') return null
  const pooled = takeWarm()
  try {
    const worker = pooled ?? spawnWorker()
    let closed = false
    let taken = false
    let earlyError: unknown
    let idleTimer: ReturnType<typeof setTimeout> | null = null
    const clearIdle = (): void => {
      if (idleTimer !== null) {
        clearTimeout(idleTimer)
        idleTimer = null
      }
    }
    const dispose = (): void => {
      if (closed || taken) return
      closed = true
      clearIdle()
      clearHandlers(worker)
      worker.terminate()
    }
    idleTimer = setTimeout(() => {
      idleTimer = null
      dispose()
      onIdle?.()
    }, IDLE_TIMEOUT_MS)
    ;(idleTimer as { unref?: () => void }).unref?.()
    worker.onerror = (event) => {
      event.preventDefault()
      earlyError = new Error(event.message || WORKER_FAILED)
      dispose()
    }
    return {
      get error() {
        return earlyError
      },
      take() {
        if (closed || taken || earlyError !== undefined) return null
        taken = true
        clearIdle()
        return worker
      },
      dispose,
    }
  } catch {
    return null
  }
}

const EMPTY_QUADS = new Float32Array(0)
const EMPTY_BBOX: [number, number, number, number] = [0, 0, 0, 0]

function unpackResult(
  data: unknown,
  expectedCount: number,
  slugTargetPiecesPerBand?: number,
): TraceWorkerGlyphResult[] | null {
  if (Array.isArray(data)) {
    return data.length === expectedCount &&
      data.every(
        (item: { quadratics?: unknown; bbox?: unknown } | undefined) =>
          item &&
          item.quadratics instanceof Float32Array &&
          Array.isArray(item.bbox) &&
          item.bbox.length === 4,
      )
      ? (data as TraceWorkerGlyphResult[])
      : null
  }
  if (!data || typeof data !== 'object') return null
  const {
    quadratics: pq,
    bboxes: pb,
    counts: pc,
    slug: rawSlug,
  } = data as Partial<TraceWorkerPackedResult>
  if (
    !(pq instanceof Float32Array) ||
    !(pb instanceof Float32Array) ||
    !(pc instanceof Int32Array) ||
    pc.length !== expectedCount ||
    pb.length !== expectedCount * 4
  ) {
    return null
  }
  const targetPieces =
    typeof slugTargetPiecesPerBand === 'number' && slugTargetPiecesPerBand > 0
      ? slugTargetPiecesPerBand
      : 0
  const slug = targetPieces > 0 ? rawSlug : undefined
  if (
    slug &&
    (!(slug.c instanceof Float32Array) ||
      !(slug.r instanceof Uint32Array) ||
      !(slug.m instanceof Int32Array) ||
      !(slug.s instanceof Float64Array) ||
      slug.m.length !== expectedCount * 6 ||
      slug.s.length !== expectedCount * 2)
  ) {
    return null
  }
  const out = new Array<TraceWorkerGlyphResult>(expectedCount)
  let at = 0
  let cAt = 0
  let rAt = 0
  for (let i = 0; i < expectedCount; i++) {
    const len = pc[i]!
    if (len === -1) {
      out[i] = { quadratics: EMPTY_QUADS, bbox: EMPTY_BBOX, clipped: true }
      continue
    }
    const next = at + len
    if (len < -1 || next > pq.length) return null
    const bo = i * 4
    let slugBands: TraceWorkerGlyphResult['slugBands']
    if (slug) {
      const mo = i * 6
      const cLen = slug.m[mo]!
      const rLen = slug.m[mo + 1]!
      const cNext = cAt + cLen
      const rNext = rAt + rLen
      if (cLen < 0 || rLen < 0 || cNext > slug.c.length || rNext > slug.r.length) return null
      const so = i * 2
      slugBands = [
        targetPieces,
        slug.c.subarray(cAt, cNext),
        slug.r.subarray(rAt, rNext),
        slug.m[mo + 2]!,
        slug.s[so]!,
        slug.s[so + 1]!,
        slug.m[mo + 3]!,
        slug.m[mo + 4]!,
        slug.m[mo + 5]!,
      ]
      cAt = cNext
      rAt = rNext
    }
    out[i] = {
      quadratics: pq.subarray(at, next),
      bbox: [pb[bo]!, pb[bo + 1]!, pb[bo + 2]!, pb[bo + 3]!],
      ...(slugBands ? { slugBands } : {}),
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
  if (signal?.aborted) {
    prepared?.dispose()
    signal.throwIfAborted()
  }
  if (prepared?.error !== undefined) {
    const earlyError = prepared.error
    prepared.dispose()
    return Promise.reject(earlyError instanceof Error ? earlyError : new Error(WORKER_FAILED))
  }
  const owned = tracerMissing ? null : (prepared?.take() ?? null)
  const ctor = traceWorkersWork() ? Worker : null
  if (!ctor && !owned) {
    prepared?.dispose()
    return Promise.reject(new Error('Worker is unavailable'))
  }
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
    const finish = (error?: unknown, result?: TraceWorkerGlyphResult[]): void => {
      if (!waiting.delete(finish)) return
      signal?.removeEventListener('abort', abort)
      if (result) {
        releaseWarm(worker, workerCtor)
        resolve(result)
      } else {
        clearHandlers(worker)
        worker.terminate()
        // AbortSignal.reason is caller-owned and can be any value.
        // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
        reject(error)
      }
    }
    waiting.add(finish)
    const abort = (): void => finish(signal?.reason)
    signal?.addEventListener('abort', abort, { once: true })
    worker.onmessage = (event: MessageEvent<unknown>) => {
      if (isReady(event.data)) return
      const result = unpackResult(event.data, request.tiles.length, request.slugTargetPiecesPerBand)
      if (result) finish(undefined, result)
      else {
        const error = new Error('Invalid outline trace worker result')
        tracerMissing ||= Array.isArray(event.data) && !event.data.length
        if (tracerMissing) for (const end of waiting) end(error)
        finish(error)
      }
    }
    worker.onerror = (event) => {
      event.preventDefault()
      finish(new Error(event.message || WORKER_FAILED))
    }
    worker.onmessageerror = () => finish(new Error('Outline trace worker transfer failed'))
    try {
      worker.postMessage(request, [request.rgba.buffer as ArrayBuffer])
    } catch (error) {
      finish(error)
    }
  })
}
