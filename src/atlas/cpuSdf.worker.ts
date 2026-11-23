import { encodeSdfFromRgba } from './cpuSdf.js'

const scope = globalThis as unknown as {
  onmessage: (
    event: MessageEvent<{
      rgba: Uint8ClampedArray
      width: number
      height: number
      pxRange: number
    }>,
  ) => void
  postMessage: (value: Uint8Array, transfer: ArrayBuffer[]) => void
}

// The page reads the canvas and sends the RGBA pixels: encode directly without an alpha copy.
scope.onmessage = ({ data }) => {
  const result = encodeSdfFromRgba(data.rgba, data.width, data.height, data.pxRange)
  scope.postMessage(result, [result.buffer as ArrayBuffer])
}
