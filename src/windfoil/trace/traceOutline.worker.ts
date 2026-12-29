import {
  precomputeVec4SlugGlyphBandsView,
  SLUG_TARGET_PIECES_PER_BAND,
  type PrecomputedSlugBands,
} from '../../slug/preprocessCore.js'
import type { WindfoilBoundingBox } from '../../types.js'
import type * as OutlineMod from './outline.js'
import { createWorkerWasmTracer, type WorkerWasmTracer } from './traceWorkerWasm.js'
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
  readonly slugTargetPiecesPerBand?: number | undefined
}

export interface TraceWorkerGlyphResult {
  readonly quadratics: Float32Array
  readonly bbox: WindfoilBoundingBox
  readonly clipped?: boolean
  readonly slugBands?: PrecomputedSlugBands
}

export interface TraceWorkerPackedSlug {
  readonly c: Float32Array
  readonly r: Uint32Array
  /** Per-tile `[cLen, rLen, bandCount, monotonePieceCount, bandRows, bandedPieces]`. */
  readonly m: Int32Array
  /** Per-tile `[bandH, invH]`. */
  readonly s: Float64Array
}

export interface TraceWorkerPackedResult {
  readonly quadratics: Float32Array
  readonly bboxes: Float32Array
  readonly counts: Int32Array
  readonly slug?: TraceWorkerPackedSlug
}

export interface TraceWorkerWarmupMessage {
  readonly warmup: true
}

export interface TraceWorkerReadyMessage {
  readonly ready: true
}

const scope = globalThis as unknown as {
  onmessage: (event: MessageEvent<TraceWorkerRequest | TraceWorkerWarmupMessage>) => void
  postMessage: (
    value: TraceWorkerPackedResult | TraceWorkerGlyphResult[] | TraceWorkerReadyMessage | null,
    transfer: ArrayBuffer[],
  ) => void
}

const ALPHA_MASK_U32 =
  new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04 ? 0xff000000 : 0x000000ff

function tileTouchesEdge(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  rowStride: number,
  baseOffset: number,
  pixels32?: Uint32Array,
): boolean {
  if (pixels32) {
    const rowWords = rowStride >>> 2
    const baseWord = baseOffset >>> 2
    const bottomWord = baseWord + (height - 1) * rowWords
    for (let x = 0; x < width; x++) {
      if (
        (pixels32[baseWord + x]! & ALPHA_MASK_U32) !== 0 ||
        (pixels32[bottomWord + x]! & ALPHA_MASK_U32) !== 0
      ) {
        return true
      }
    }
    const rightCol = width - 1
    for (let y = 0; y < height; y++) {
      const row = baseWord + y * rowWords
      if (
        (pixels32[row]! & ALPHA_MASK_U32) !== 0 ||
        (pixels32[row + rightCol]! & ALPHA_MASK_U32) !== 0
      ) {
        return true
      }
    }
    return false
  }
  for (let x = 0; x < width; x++) {
    if (
      rgba[baseOffset + x * 4 + 3]! > 0 ||
      rgba[baseOffset + (height - 1) * rowStride + x * 4 + 3]! > 0
    ) {
      return true
    }
  }
  const rightOff = (width - 1) * 4 + 3
  for (let y = 0; y < height; y++) {
    const row = baseOffset + y * rowStride
    if (rgba[row + 3]! > 0 || rgba[row + rightOff]! > 0) return true
  }
  return false
}

let scratch: TraceScratch | undefined
let outlineModPromise: Promise<typeof OutlineMod> | undefined
let wasmTracer: WorkerWasmTracer | null | undefined
let warmedUp = false

function loadOutlineMod(): Promise<typeof OutlineMod> {
  return (outlineModPromise ??= import('./outline.js'))
}

function getWasmTracer(): WorkerWasmTracer | null {
  if (wasmTracer === undefined) wasmTracer = createWorkerWasmTracer()
  return wasmTracer
}

function warmWorkerJit(postReady = false): void {
  if (!warmedUp) {
    warmedUp = true
    const wasm = getWasmTracer()
    const w0 = 20
    const rgba0 = new Uint8ClampedArray(w0 * w0 * 4)
    for (let y = 3; y < 17; y++) {
      for (let x = 3; x < 17; x++) {
        if (x <= 7 || y >= 13 || Math.hypot(x - 11, y - 8) <= 4.2) {
          rgba0[(y * w0 + x) * 4 + 3] = 255
        }
      }
    }
    processRequest(
      {
        rgba: rgba0,
        rowStride: w0 * 4,
        tolerance: 0.25,
        tiles: [{ x: 0, y: 0, originX: 3, baselineY: 16, width: w0, height: w0 }],
        slugTargetPiecesPerBand: SLUG_TARGET_PIECES_PER_BAND,
      },
      false,
    )
    if (wasm?.loadSheet(rgba0)) {
      const fitted = wasm.traceAndFitTile(3, w0, w0, w0 * 4, 3, 16, 0.25)
      if (fitted) {
        for (let i = 0; i < 24; i++) {
          precomputeVec4SlugGlyphBandsView(
            fitted.quadratics,
            fitted.bbox,
            SLUG_TARGET_PIECES_PER_BAND,
          )
        }
      }
    }
  }
  if (postReady) scope.postMessage({ ready: true }, [])
}

function processRequest(data: TraceWorkerRequest, post: boolean): void {
  const { rgba, rowStride, tolerance, tiles, slugTargetPiecesPerBand } = data
  const wasmRaw = getWasmTracer()
  const wasm = wasmRaw && tiles.length > 0 && wasmRaw.loadSheet(rgba) ? wasmRaw : null
  const doSlug =
    typeof slugTargetPiecesPerBand === 'number' &&
    Number.isFinite(slugTargetPiecesPerBand) &&
    slugTargetPiecesPerBand > 0
  const pixels32 =
    (rgba.byteOffset & 3) === 0 && (rgba.byteLength & 3) === 0 && (rowStride & 3) === 0
      ? new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.byteLength >>> 2)
      : undefined
  const tileCount = tiles.length
  const bboxes = new Float32Array(tileCount * 4)
  const counts = new Int32Array(tileCount)
  let packed = new Float32Array(Math.max(512, tileCount * 120))
  let totalFloats = 0
  let slugCurves = doSlug ? new Float32Array(Math.max(1024, tileCount * 256)) : null
  let slugRows = doSlug ? new Uint32Array(Math.max(128, tileCount * 16)) : null
  const slugMeta = doSlug ? new Int32Array(tileCount * 6) : null
  const slugScales = doSlug ? new Float64Array(tileCount * 2) : null
  let totalSlugCurves = 0
  let totalSlugRows = 0

  const appendTile = (i: number, quadratics: Float32Array, bbox: WindfoilBoundingBox): void => {
    const len = quadratics.length
    counts[i] = len
    if (len > 0) {
      if (totalFloats + len > packed.length) {
        const grown = new Float32Array(Math.max(packed.length * 2, totalFloats + len))
        grown.set(packed.subarray(0, totalFloats))
        packed = grown
      }
      packed.set(quadratics, totalFloats)
      totalFloats += len
    }
    const bo = i * 4
    bboxes[bo] = bbox[0]
    bboxes[bo + 1] = bbox[1]
    bboxes[bo + 2] = bbox[2]
    bboxes[bo + 3] = bbox[3]
    if (doSlug) {
      const bands = precomputeVec4SlugGlyphBandsView(quadratics, bbox, slugTargetPiecesPerBand)
      const cLen = bands[1].length
      const rLen = bands[2].length
      if (cLen > 0) {
        if (totalSlugCurves + cLen > slugCurves!.length) {
          const grown = new Float32Array(Math.max(slugCurves!.length * 2, totalSlugCurves + cLen))
          grown.set(slugCurves!.subarray(0, totalSlugCurves))
          slugCurves = grown
        }
        slugCurves!.set(bands[1], totalSlugCurves)
        totalSlugCurves += cLen
      }
      if (rLen > 0) {
        if (totalSlugRows + rLen > slugRows!.length) {
          const grown = new Uint32Array(Math.max(slugRows!.length * 2, totalSlugRows + rLen))
          grown.set(slugRows!.subarray(0, totalSlugRows))
          slugRows = grown
        }
        slugRows!.set(bands[2], totalSlugRows)
        totalSlugRows += rLen
      }
      const mo = i * 6
      slugMeta![mo] = cLen
      slugMeta![mo + 1] = rLen
      slugMeta![mo + 2] = bands[3]
      slugMeta![mo + 3] = bands[6]
      slugMeta![mo + 4] = bands[7]
      slugMeta![mo + 5] = bands[8]
      const so = i * 2
      slugScales![so] = bands[4]
      slugScales![so + 1] = bands[5]
    }
  }

  const finishPost = (): void => {
    if (!post) return
    const finalPacked =
      packed.byteLength === totalFloats * 4 ? packed : packed.slice(0, totalFloats)
    const transfer: ArrayBuffer[] = [bboxes.buffer, counts.buffer]
    if (finalPacked.byteLength > 0) transfer.push(finalPacked.buffer)
    if (!doSlug) {
      scope.postMessage({ quadratics: finalPacked, bboxes, counts }, transfer)
      return
    }
    const finalSlugCurves =
      slugCurves!.byteLength === totalSlugCurves * 4
        ? slugCurves!
        : slugCurves!.slice(0, totalSlugCurves)
    const finalSlugRows =
      slugRows!.byteLength === totalSlugRows * 4 ? slugRows! : slugRows!.slice(0, totalSlugRows)
    transfer.push(slugMeta!.buffer, slugScales!.buffer)
    if (finalSlugCurves.byteLength > 0) transfer.push(finalSlugCurves.buffer)
    if (finalSlugRows.byteLength > 0) transfer.push(finalSlugRows.buffer)
    scope.postMessage(
      {
        quadratics: finalPacked,
        bboxes,
        counts,
        slug: { c: finalSlugCurves, r: finalSlugRows, m: slugMeta!, s: slugScales! },
      },
      transfer,
    )
  }

  const finishJsFallback = async (startIndex: number): Promise<void> => {
    const outlineMod = await loadOutlineMod()
    const localScratch = (scratch ??= outlineMod.createTraceScratch())
    for (let i = startIndex; i < tileCount; i++) {
      const tile = tiles[i]!
      const offset = tile.y * rowStride + tile.x * 4
      if (tileTouchesEdge(rgba, tile.width, tile.height, rowStride, offset, pixels32)) {
        counts[i] = -1
        continue
      }
      const traced =
        wasm?.traceAndFitTile(
          offset + 3,
          tile.width,
          tile.height,
          rowStride,
          tile.originX,
          tile.baselineY,
          tolerance,
        ) ??
        outlineMod.traceCoverageView(
          {
            alpha: rgba,
            width: tile.width,
            height: tile.height,
            stride: 4,
            offset: offset + 3,
            rowStride,
            originX: tile.originX,
            baselineY: tile.baselineY,
          },
          tolerance,
          localScratch,
        )
      appendTile(i, traced.quadratics, traced.bbox)
    }
    finishPost()
  }

  for (let i = 0; i < tileCount; i++) {
    const tile = tiles[i]!
    const offset = tile.y * rowStride + tile.x * 4
    if (tileTouchesEdge(rgba, tile.width, tile.height, rowStride, offset, pixels32)) {
      counts[i] = -1
      continue
    }
    const fitted = wasm?.traceAndFitTile(
      offset + 3,
      tile.width,
      tile.height,
      rowStride,
      tile.originX,
      tile.baselineY,
      tolerance,
    )
    if (!fitted) {
      // Bundlers copy this file without its lazy fallback, which a sheet too large for WASM needs,
      // and every sheet if the page's CSP blocks WASM. The main thread traces the sheet then, and
      // all others too after an empty answer.
      finishJsFallback(i).catch(() => {
        if (post) scope.postMessage(wasmRaw ? null : [], [])
      })
      return
    }
    appendTile(i, fitted.quadratics, fitted.bbox)
  }
  finishPost()
}

scope.onmessage = ({ data }) => {
  if ('warmup' in data) {
    warmWorkerJit(true)
    return
  }
  warmedUp = true
  processRequest(data, true)
}
