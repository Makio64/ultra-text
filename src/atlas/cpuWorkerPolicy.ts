/** @internal Minimum pixel count to use an already-warm CPU SDF worker. */
export const CPU_WORKER_WARM_MIN_PIXELS = 160_000

/** @internal Minimum pixel count to justify spawning a cold CPU SDF worker on demand. */
export const CPU_WORKER_COLD_MIN_PIXELS = 1_000_000

export const EARLY_WORKERS_SYMBOL = Symbol.for('ultraTextEarlyWorkers')
export const WARM_WORKER_CHECK_SYMBOL = Symbol.for('ultraTextHasWarmCpuWorker')

interface EarlyWorkersBucket {
  cpu?: (Worker | undefined)[]
}

/** @internal True when a warm pooled or early-head CPU SDF worker is immediately available. */
export function hasWarmOrEarlyCpuWorker(): boolean {
  if (typeof Worker === 'undefined') return false
  const check = (globalThis as Record<symbol, unknown>)[WARM_WORKER_CHECK_SYMBOL]
  if (typeof check === 'function' && (check as () => boolean)()) return true
  const early = (globalThis as Record<symbol, unknown>)[EARLY_WORKERS_SYMBOL] as
    EarlyWorkersBucket | undefined
  if (!Array.isArray(early?.cpu)) return false
  for (const worker of early.cpu) {
    if (worker?.constructor === Worker) return true
  }
  return false
}

/** @internal True when CPU SDF encoding should run in a worker rather than synchronously. */
export function shouldUseCpuWorker(
  pixelCount: number,
  cpuWorker?: boolean,
  hasPreparedWorker?: boolean,
): boolean {
  if (cpuWorker === false || typeof Worker === 'undefined') return false
  if (cpuWorker === true || pixelCount >= CPU_WORKER_COLD_MIN_PIXELS) return true
  if (pixelCount <= CPU_WORKER_WARM_MIN_PIXELS) return false
  return Boolean(hasPreparedWorker) || hasWarmOrEarlyCpuWorker()
}
