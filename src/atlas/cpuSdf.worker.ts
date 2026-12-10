import { encodeSdfFromRgba } from './cpuSdf.js'

interface WorkerMessage {
  rgba: Uint8ClampedArray
  width: number
  height: number
  pxRange: number
  outStart?: number
  outEnd?: number
}

const scope = globalThis as unknown as {
  onmessage: (event: MessageEvent<WorkerMessage>) => void
  postMessage: (value: Uint8Array, transfer: ArrayBuffer[]) => void
}

// The page reads the canvas and sends the RGBA pixels: encode directly without an alpha copy.
scope.onmessage = ({ data }) => {
  const result = encodeSdfFromRgba(
    data.rgba,
    data.width,
    data.height,
    data.pxRange,
    data.outStart,
    data.outEnd,
  )
  scope.postMessage(result, [result.buffer as ArrayBuffer])
}
