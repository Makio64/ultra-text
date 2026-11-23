/** @internal Pre-spawned CPU SDF module worker overlapped with DOM capture and rasterization. */
export interface PreparedCpuWorker {
  readonly error: unknown
  take(): Worker | null
  dispose(): void
}

const IDLE_TIMEOUT_MS = 10_000

interface PooledWorker {
  readonly worker: Worker
  readonly ctor: typeof Worker
  timer: ReturnType<typeof setTimeout> | null
}

let warm: PooledWorker | null = null

function clearWarm(terminate: boolean): void {
  const entry = warm
  if (!entry) return
  warm = null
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
  const entry = warm
  if (!entry) return null
  if (typeof Worker === 'undefined' || entry.ctor !== Worker) {
    clearWarm(true)
    return null
  }
  clearWarm(false)
  return entry.worker
}

function releaseWarm(worker: Worker, ctor: typeof Worker): void {
  worker.onmessage = null
  worker.onmessageerror = null
  if (warm !== null || typeof Worker === 'undefined' || ctor !== Worker) {
    worker.onerror = null
    worker.terminate()
    return
  }
  const timer = setTimeout(() => {
    if (warm?.worker === worker) clearWarm(true)
  }, IDLE_TIMEOUT_MS)
  ;(timer as { unref?: () => void }).unref?.()
  const entry: PooledWorker = { worker, ctor, timer }
  worker.onerror = (event) => {
    event.preventDefault()
    if (warm?.worker === worker) clearWarm(true)
  }
  warm = entry
}

/** @internal Terminates any idle pooled CPU SDF worker. */
export function disposeCpuWorkerPool(): void {
  clearWarm(true)
}

function spawnWorker(): Worker {
  return new Worker(new URL('./cpuSdf.worker.js', import.meta.url), { type: 'module' })
}

/** @internal Starts or claims a warm CPU SDF worker early so load/compile overlaps DOM capture. */
export function prepareCpuWorker(): PreparedCpuWorker | null {
  if (typeof Worker === 'undefined') return null
  const pooled = takeWarm()
  try {
    const worker = pooled ?? spawnWorker()
    let closed = false
    let taken = false
    let earlyError: unknown
    worker.onerror = (event) => {
      event.preventDefault()
      earlyError = new Error(event.message || 'CPU SDF worker failed')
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

/**
 * Encodes an SDF atlas in a dedicated worker, keeping one warm idle-timed worker across
 * sequential bakes while spawning a separate worker when busy and terminating on error or abort.
 * The canvas's RGBA pixels are transferred, so the caller no longer owns them; the worker takes
 * their alpha.
 */
export function encodeInWorker(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  pxRange: number,
  signal?: AbortSignal,
  prepared?: PreparedCpuWorker | null,
): Promise<Uint8Array> {
  signal?.throwIfAborted()
  if (prepared?.error !== undefined) {
    const earlyError = prepared.error
    prepared.dispose()
    return Promise.reject(
      earlyError instanceof Error ? earlyError : new Error('CPU SDF worker failed'),
    )
  }
  const owned = prepared?.take() ?? null
  const ctor = typeof Worker !== 'undefined' ? Worker : null
  if (!ctor && !owned) return Promise.reject(new Error('Worker is unavailable'))
  const pooled = owned ?? takeWarm()
  return new Promise((resolve, reject) => {
    const workerCtor = ctor ?? (owned!.constructor as typeof Worker)
    const worker = pooled ?? spawnWorker()
    let settled = false
    const finish = (error?: unknown, result?: Uint8Array): void => {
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
      const result = event.data
      if (!(result instanceof Uint8Array) || result.length !== width * height) {
        finish(new Error('Invalid CPU SDF worker result'))
      } else finish(undefined, result)
    }
    worker.onerror = (event) => {
      event.preventDefault()
      finish(new Error(event.message || 'CPU SDF worker failed'))
    }
    worker.onmessageerror = () => finish(new Error('CPU SDF worker transfer failed'))
    try {
      worker.postMessage({ rgba, width, height, pxRange }, [rgba.buffer as ArrayBuffer])
    } catch (error) {
      finish(error)
    }
  })
}
