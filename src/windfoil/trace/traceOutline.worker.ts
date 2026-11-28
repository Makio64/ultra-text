import type { WindfoilBoundingBox } from '../../types.js'
import { createTraceScratch, traceCoverage } from './outline.js'
import type { TraceScratch } from './types.js'

export interface TraceWorkerTile {
  readonly x: number
  readonly y: number
  readonly originX: number
  readonly baselineY: number
  readonly width: number
  readonly height: number
}

export interface TraceWorkerRequest {
  readonly rgba: Uint8ClampedArray
  readonly rowStride: number
  readonly tolerance: number
  readonly tiles: readonly TraceWorkerTile[]
}

export interface TraceWorkerGlyphResult {
  readonly quadratics: Float32Array
  readonly bbox: WindfoilBoundingBox
}

export interface TraceWorkerPackedResult {
  readonly quadratics: Float32Array
  readonly bboxes: Float32Array
  readonly counts: Int32Array
}

const scope = globalThis as unknown as {
  onmessage: (event: MessageEvent<TraceWorkerRequest>) => void
  postMessage: (
    value: TraceWorkerPackedResult | TraceWorkerGlyphResult[],
    transfer: ArrayBuffer[],
  ) => void
}

let scratch: TraceScratch | undefined

scope.onmessage = ({ data }) => {
  scratch ??= createTraceScratch()
  const { rgba, rowStride, tolerance, tiles } = data
  const tileCount = tiles.length
  const bboxes = new Float32Array(tileCount * 4)
  const counts = new Int32Array(tileCount)
  const parts: Float32Array[] = new Array<Float32Array>(tileCount)
  let totalFloats = 0
  for (let i = 0; i < tileCount; i++) {
    const tile = tiles[i]!
    const { quadratics, bbox } = traceCoverage(
      {
        alpha: rgba,
        width: tile.width,
        height: tile.height,
        stride: 4,
        offset: tile.y * rowStride + tile.x * 4 + 3,
        rowStride,
        originX: tile.originX,
        baselineY: tile.baselineY,
      },
      tolerance,
      scratch,
    )
    parts[i] = quadratics
    counts[i] = quadratics.length
    totalFloats += quadratics.length
    const bo = i * 4
    bboxes[bo] = bbox[0]
    bboxes[bo + 1] = bbox[1]
    bboxes[bo + 2] = bbox[2]
    bboxes[bo + 3] = bbox[3]
  }
  const packed = new Float32Array(totalFloats)
  for (let i = 0, at = 0; i < tileCount; i++) {
    const q = parts[i]!
    if (q.length > 0) {
      packed.set(q, at)
      at += q.length
    }
  }
  const transfer: ArrayBuffer[] = [bboxes.buffer, counts.buffer]
  if (packed.byteLength > 0) transfer.push(packed.buffer)
  scope.postMessage({ quadratics: packed, bboxes, counts }, transfer)
}
