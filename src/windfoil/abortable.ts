export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted)
    throw signal.reason ?? new DOMException('The Windfoil build was aborted', 'AbortError')
}

export function abortable<T>(promise: PromiseLike<T>, signal?: AbortSignal): Promise<T> {
  throwIfAborted(signal)
  if (!signal) return Promise.resolve(promise)
  return new Promise<T>((resolve, reject) => {
    const cleanup = (): void => signal.removeEventListener('abort', abort)
    const abort = (): void => {
      cleanup()
      // Caller-defined AbortSignal reasons propagate verbatim.
      // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
      reject(signal.reason ?? new DOMException('The Windfoil build was aborted', 'AbortError'))
    }
    signal.addEventListener('abort', abort, { once: true })
    void Promise.resolve(promise).then(
      (value) => {
        cleanup()
        resolve(value)
      },
      (error: unknown) => {
        cleanup()
        // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
        reject(error)
      },
    )
  })
}
