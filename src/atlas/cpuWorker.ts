/** Pre-spawned CPU SDF module worker overlapped with DOM capture and rasterization. */
export interface PreparedCpuWorker {
  readonly error: unknown
  take(): Worker | null
  dispose(): void
}

const IDLE_TIMEOUT_MS = 10_000
const MAX_WARM_WORKERS = 6
const STRIP_MIN_PIXELS = 262_144

interface PooledWorker {
  readonly worker: Worker
  readonly ctor: typeof Worker
  timer: ReturnType<typeof setTimeout> | null
}

const warmPool: PooledWorker[] = []

function disposeEntry(entry: PooledWorker, terminate: boolean): void {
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
      disposeEntry(entry, true)
      continue
    }
    disposeEntry(entry, false)
    return entry.worker
  }
  return null
}

function releaseWarm(worker: Worker, ctor: typeof Worker): void {
  worker.onmessage = null
  worker.onmessageerror = null
  if (warmPool.length >= MAX_WARM_WORKERS || typeof Worker === 'undefined' || ctor !== Worker) {
    worker.onerror = null
    worker.terminate()
    return
  }
  const entry: PooledWorker = { worker, ctor, timer: null }
  const timer = setTimeout(() => {
    const idx = warmPool.indexOf(entry)
    if (idx >= 0) {
      warmPool.splice(idx, 1)
      disposeEntry(entry, true)
    }
  }, IDLE_TIMEOUT_MS)
  ;(timer as { unref?: () => void }).unref?.()
  entry.timer = timer
  worker.onerror = (event) => {
    event.preventDefault()
    const idx = warmPool.indexOf(entry)
    if (idx >= 0) {
      warmPool.splice(idx, 1)
      disposeEntry(entry, true)
    }
  }
  warmPool.push(entry)
}

/** @internal Terminates all idle pooled CPU SDF workers. */
export function disposeCpuWorkerPool(): void {
  while (warmPool.length > 0) disposeEntry(warmPool.pop()!, true)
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

function runWorkerTask(
  worker: Worker,
  workerCtor: typeof Worker,
  payload: {
    rgba: Uint8ClampedArray
    width: number
    height: number
    pxRange: number
    outStart?: number
    outEnd?: number
  },
  expectedLength: number,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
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
      if (!(result instanceof Uint8Array) || result.length !== expectedLength) {
        finish(new Error('Invalid CPU SDF worker result'))
      } else finish(undefined, result)
    }
    worker.onerror = (event) => {
      event.preventDefault()
      finish(new Error(event.message || 'CPU SDF worker failed'))
    }
    worker.onmessageerror = () => finish(new Error('CPU SDF worker transfer failed'))
    try {
      worker.postMessage(payload, [payload.rgba.buffer as ArrayBuffer])
    } catch (error) {
      finish(error)
    }
  })
}

function stripCountFor(width: number, height: number, pxRange: number): number {
  const pixelCount = width * height
  if (pixelCount < STRIP_MIN_PIXELS || 0.25 * pxRange * pxRange * (1 + 1e-6) > 1e20) return 1
  const hw =
    typeof navigator !== 'undefined' && Number.isFinite(navigator.hardwareConcurrency)
      ? navigator.hardwareConcurrency
      : 4
  const maxBySize = pixelCount >= 4_194_304 ? 6 : pixelCount >= 1_048_576 ? 4 : 2
  const count = Math.min(MAX_WARM_WORKERS, maxBySize, Math.max(1, hw | 0))
  return height >= count * 32 ? count : 1
}

/**
 * Encodes an SDF atlas in dedicated worker(s), splitting large atlases into horizontal strips
 * with `maxRadius` halo overlap across pooled workers and keeping up to 4 warm idle-timed
 * workers across sequential bakes. The canvas's RGBA pixels are transferred, so the caller no
 * longer owns them.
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
  const workerCtor = ctor ?? (owned!.constructor as typeof Worker)
  const strips = ctor ? stripCountFor(width, height, pxRange) : 1

  if (strips <= 1) {
    const worker = owned ?? takeWarm() ?? spawnWorker()
    return runWorkerTask(
      worker,
      workerCtor,
      { rgba, width, height, pxRange },
      width * height,
      signal,
    )
  }

  const halo = Math.ceil(0.5 * pxRange + 1)
  const rowBytes = width * 4
  const workers: Worker[] = []
  try {
    for (let i = 0; i < strips; i++) {
      workers.push((i === 0 ? owned : null) ?? takeWarm() ?? spawnWorker())
    }
  } catch (error) {
    for (const w of workers) releaseWarm(w, workerCtor)
    // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
    return Promise.reject(error)
  }

  const out = new Uint8Array(width * height)
  const tasks = new Array<Promise<void>>(strips)
  for (let i = 0; i < strips; i++) {
    const outY0 = Math.floor((i * height) / strips)
    const outY1 = Math.floor(((i + 1) * height) / strips)
    const srcY0 = Math.max(0, outY0 - halo)
    const srcY1 = Math.min(height, outY1 + halo)
    const srcHeight = srcY1 - srcY0
    const isLast = i === strips - 1
    const stripRgba = isLast
      ? new Uint8ClampedArray(rgba.buffer, rgba.byteOffset + srcY0 * rowBytes, srcHeight * rowBytes)
      : rgba.slice(srcY0 * rowBytes, srcY1 * rowBytes)
    const expectedLength = (outY1 - outY0) * width
    tasks[i] = runWorkerTask(
      workers[i]!,
      workerCtor,
      {
        rgba: stripRgba,
        width,
        height: srcHeight,
        pxRange,
        outStart: outY0 - srcY0,
        outEnd: outY1 - srcY0,
      },
      expectedLength,
      signal,
    ).then((stripSdf) => {
      out.set(stripSdf, outY0 * width)
    })
  }
  return Promise.all(tasks).then(() => out)
}
