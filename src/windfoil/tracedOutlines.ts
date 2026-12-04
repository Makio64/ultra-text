import {
  allFontsLoaded,
  createCanvas,
  isColorCandidate,
  setFontContext,
  waitForFonts,
} from '../dom/fontCanvas.js'
import type {
  ColorGlyphMode,
  FontStyleSnapshot,
  GlyphRequest,
  WindfoilGlyphOutline,
  WindfoilOutlineProvider,
} from '../types.js'
import type * as OutlineMod from './trace/outline.js'
import type { TraceScratch } from './trace/types.js'

let outlineModPromise: Promise<typeof OutlineMod> | null = null
const loadOutlineMod = (): Promise<typeof OutlineMod> =>
  (outlineModPromise ??= import('./trace/outline.js'))
import {
  prepareTraceWorker,
  traceSheetInWorker,
  warmTraceWorkerCount,
  type PreparedTraceWorker,
  type TraceWorkerTile,
} from './trace/traceWorker.js'

/** Options of the built-in Canvas 2D outline tracer. */
export interface TracedOutlineOptions {
  /** Trace resolution in pixels per em, also each outline's `unitsPerEm`. Defaults to `256`. */
  readonly size?: number
  /** Furthest, in trace pixels, a fitted curve may stray from its contour. Defaults to `0.25`. */
  readonly tolerance?: number
  /** Which glyphs to test for colour ink, as `DomSdfOptions.colorGlyphs`. Defaults to `'emoji'`. */
  readonly colorGlyphs?: ColorGlyphMode
  /** Run contour tracing and quadratic fitting in Web Workers when available. Defaults to `true`. */
  readonly worker?: boolean
}

/** Handle for early-spawned trace workers; disposes any not yet claimed by a trace batch. */
export interface PrewarmedTraceWorkers {
  dispose(): void
}

const pendingPrewarm: PreparedTraceWorker[] = []

function isMockedCanvas(document?: Document): boolean {
  const view = document?.defaultView
  const getContextFn = view
    ? (Object.getOwnPropertyDescriptor(view.HTMLCanvasElement.prototype, 'getContext')?.value as
        object | undefined)
    : undefined
  return !getContextFn || 'mock' in getContextFn
}

const NOOP_DISPOSE: PrewarmedTraceWorkers = {
  dispose: () => undefined,
}

/**
 * @internal Spawns trace module workers ahead of `collectDomSnapshot` so worker startup
 * overlaps DOM layout capture. Unclaimed workers are terminated when `dispose()` runs.
 */
export function prewarmTraceWorkers(document?: Document, count = 2): PrewarmedTraceWorkers {
  if (typeof Worker === 'undefined' || (document && isMockedCanvas(document))) {
    return NOOP_DISPOSE
  }
  const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 2
  const maxShards = Math.max(1, Math.min(4, hw))
  const target = Math.max(0, Math.min(count, maxShards))
  const owned: PreparedTraceWorker[] = []
  const already = warmTraceWorkerCount() + pendingPrewarm.length
  for (let i = already; i < target; i++) {
    const worker = prepareTraceWorker()
    if (!worker) break
    pendingPrewarm.push(worker)
    owned.push(worker)
  }
  let disposed = false
  return {
    dispose() {
      if (disposed) return
      disposed = true
      for (const worker of owned) {
        const index = pendingPrewarm.indexOf(worker)
        if (index >= 0) pendingPrewarm.splice(index, 1)
        worker.dispose()
      }
      owned.length = 0
    },
  }
}

/** A `WindfoilOutlineProvider` that traces the browser's own glyphs, and its cache. */
export interface TracedOutlines {
  readonly provider: WindfoilOutlineProvider
  /** Forgets every traced outline, as after a webfont load; work in flight is not kept. */
  clear(): void
  /** Forgets the outlines of every glyph key not listed. */
  retain(keys: Iterable<string>): void
}

/** A batch yields to the page once it has traced for this long. */
const SLICE_MS = 8
/** A font assignment the canvas rejects leaves this one in place. */
const SENTINEL_FONT = '1px serif'
const SIZE_TOKEN = /[\d.]+px/

/** The requests one task made with one signal, traced together. */
interface Batch {
  readonly signal: AbortSignal
  readonly requests: Map<string, GlyphRequest>
  readonly done: Promise<ReadonlyMap<string, WindfoilGlyphOutline | null>>
}

/** One glyph between measuring and tracing, in trace pixels; y grows downwards. */
interface Measured {
  readonly request: GlyphRequest
  readonly ascent: number
  readonly descent: number
  /** How far the ink box and the font box reach from the pen: left, right, up and down. */
  readonly reach: readonly [number, number, number, number]
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw signal.reason ?? new DOMException('The outline trace was aborted', 'AbortError')
  }
}

/**
 * A task after the page's own: a message is not clamped to 4 ms as a nested timer is, and it
 * does not run ahead of rendering as a `scheduler.yield()` continuation does, which held frames
 * back for 100 ms at a time in Chrome 156.
 */
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof MessageChannel !== 'function') {
      setTimeout(resolve, 0)
      return
    }
    const { port1, port2 } = new MessageChannel()
    port1.onmessage = () => {
      port1.close()
      resolve()
    }
    port2.postMessage(null)
  })
}

/** Canvas box of a glyph with `margin` pixels around its reach: pen position and size. */
function boxOf(
  reach: Measured['reach'],
  margin: number,
): [originX: number, baselineY: number, width: number, height: number] {
  const originX = margin + Math.ceil(reach[0])
  const baselineY = margin + Math.ceil(reach[2])
  return [
    originX,
    baselineY,
    originX + Math.ceil(reach[1]) + margin,
    baselineY + Math.ceil(reach[3]) + margin,
  ]
}

/** Whether any texel on the edge of a `width` x `height` RGBA read holds ink. */
const ALPHA_MASK_U32 =
  new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04 ? 0xff000000 : 0x000000ff

function touchesEdge(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  rowStride = width * 4,
  baseOffset = 0,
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
  for (let y = 0; y < height; y++) {
    const row = baseOffset + y * rowStride
    if (rgba[row + 3]! > 0 || rgba[row + (width - 1) * 4 + 3]! > 0) return true
  }
  return false
}

const MAX_SHEET = 2048

/**
 * The outline provider `DomSdf` and `DomSlug` use for Windfoil and Slug text when the caller gives
 * none. Each glyph is drawn as the SDF rasterizer draws it (the captured canvas font with its
 * stretch and kerning, an in-document canvas without font smoothing, exact geometry, a neutral
 * grey), at `size` pixels per em, then traced at half coverage and fitted with quadratics. The
 * outline follows that raster, not the font file: font-variation and feature settings are not
 * applied, as on any canvas. Colour glyphs, glyphs of a font the canvas rejects and shaped runs
 * resolve to `null`, for the SDF companion; a glyph without ink to an empty outline. Without a
 * 2D canvas every glyph is `null`, so the whole capture falls back to SDF. `descent` is the SDF
 * slot's, measured at the captured font's own size, so analytic and SDF glyphs share a baseline.
 * Ink the metrics miss is drawn again with half an em more room all round; a glyph whose ink
 * still reaches the edge of its box resolves to `null` too, rather than trace clipped.
 *
 * Calls made in one task with one signal trace as one batch, in slices of about 8 ms between
 * which the page runs and the signal is checked. Each batch has its own working memory, which
 * goes with it. Outlines stay cached per instance until `clear()` or `retain()` drops them; one
 * traced while `document.fonts.check()` still reported its font as not ready is never cached.
 */
export function createTracedOutlineProvider(
  document: Document,
  options: TracedOutlineOptions = {},
): TracedOutlines {
  const size = options.size ?? 256
  const tolerance = options.tolerance ?? 0.25
  const colorGlyphs = options.colorGlyphs ?? 'emoji'
  const workerEnabled = options.worker ?? true
  if (!workerEnabled) void loadOutlineMod().catch(() => undefined)
  const cache = new Map<string, WindfoilGlyphOutline | null>()
  let epoch = 0
  let cachedCanvas: HTMLCanvasElement | null = null
  let cachedContext: CanvasRenderingContext2D | null = null
  /** The batches still open to requests of this task, by signal. */
  const open = new Map<AbortSignal, Batch>()

  const run = async (
    signal: AbortSignal,
    requests: ReadonlyMap<string, GlyphRequest>,
    started: number,
  ): Promise<ReadonlyMap<string, WindfoilGlyphOutline | null>> => {
    const results = new Map<string, WindfoilGlyphOutline | null>()
    // Each font of the batch, as captured and as traced: the captured canvas font with only
    // its size rewritten, as an adaptive SDF bake does.
    const groups = new Map<string, [GlyphRequest[], GlyphRequest[], FontStyleSnapshot]>()
    const waitList: GlyphRequest[] = []
    let hasColorCandidate = false
    for (const request of requests.values()) {
      // Shapes resolve elsewhere; a shaped run is one tile of a line, which no outline covers.
      if (request.shape || request.shaping) {
        results.set(request.key, null)
        continue
      }
      if (!hasColorCandidate && isColorCandidate(request, colorGlyphs)) hasColorCandidate = true
      let group = groups.get(request.font.key)
      if (!group) {
        const font = request.font
        group = [[], [], { ...font, canvasFont: font.canvasFont.replace(SIZE_TOKEN, `${size}px`) }]
        groups.set(font.key, group)
      }
      const tracedReq: GlyphRequest = {
        key: request.key,
        character: request.character,
        font: group[2],
      }
      group[0].push(request)
      group[1].push(tracedReq)
      waitList.push(tracedReq)
    }
    const mockedCanvas = isMockedCanvas(document)
    const useWorker = workerEnabled && !mockedCanvas && typeof Worker !== 'undefined'
    if (!useWorker) void loadOutlineMod().catch(() => undefined)
    const colorModPromise = hasColorCandidate ? import('../atlas/colorGlyphs.js') : null
    void colorModPromise?.catch(() => undefined)
    const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 2
    const maxShards = useWorker ? Math.max(1, Math.min(4, hw)) : 1
    const earlyWarmCount = warmTraceWorkerCount() + pendingPrewarm.length
    const shardCountFor = (count: number): number =>
      useWorker && count >= 16 && maxShards > 1
        ? Math.min(
            maxShards,
            earlyWarmCount >= 3 ? Math.floor(count / 6) : Math.max(2, Math.floor(count / 28)),
          )
        : 1
    const preparedWorkers: PreparedTraceWorker[] = []
    if (useWorker && waitList.length >= 2) {
      const prewarmCount = shardCountFor(waitList.length)
      while (preparedWorkers.length < prewarmCount && pendingPrewarm.length > 0) {
        const claimed = pendingPrewarm.shift()!
        if (claimed.error !== undefined) {
          claimed.dispose()
          continue
        }
        preparedWorkers.push(claimed)
      }
      for (let i = preparedWorkers.length; i < prewarmCount; i++) {
        const worker = prepareTraceWorker()
        if (worker) preparedWorkers.push(worker)
      }
    }

    try {
      await waitForFonts(document, waitList, signal)
      throwIfAborted(signal)

      const preloaded = allFontsLoaded(document)
      const fonts = document.fonts as FontFaceSet | undefined
      const keep = (request: GlyphRequest, outline: WindfoilGlyphOutline | null): void => {
        results.set(request.key, outline)
        let ready = epoch === started
        if (ready && !preloaded) {
          try {
            ready =
              fonts?.check(groups.get(request.font.key)![2].canvasFont, request.character) ?? true
          } catch {
            ready = false
          }
        }
        if (ready) cache.set(request.key, outline)
      }

      let canvas: HTMLCanvasElement
      let context: CanvasRenderingContext2D | null
      if (cachedCanvas?.ownerDocument === document && cachedContext) {
        canvas = cachedCanvas
        canvas.width = 1
        canvas.height = 1
        document.documentElement.append(canvas)
        context = cachedContext
      } else {
        canvas = createCanvas(document)
        context = canvas.getContext('2d', { willReadFrequently: true })
        if (context) {
          cachedCanvas = canvas
          cachedContext = context
        }
      }
      try {
        if (!context) {
          // Not cached: the whole capture falls back to SDF, and a later build may try again.
          for (const [list] of groups.values())
            for (const request of list) results.set(request.key, null)
          return results
        }
        let current: FontStyleSnapshot | null = null
        const accepted = new Map<FontStyleSnapshot, boolean>()
        /** Applies a request's font as the rasterizer does; false when the canvas rejected it. */
        const use = (request: GlyphRequest): boolean => {
          if (current !== request.font) {
            const cached = accepted.get(request.font)
            if (cached !== undefined) {
              if (cached) current = setFontContext(context, request, undefined, current)
              return cached
            }
            context.font = SENTINEL_FONT
            const sentinel = context.font
            setFontContext(context, request, undefined, null)
            const ok = context.font !== sentinel
            accepted.set(request.font, ok)
            if (ok) current = request.font
            return ok
          }
          return true
        }

        // Measure every glyph first: sizing the canvas resets its context.
        const margin = Math.max(4, Math.ceil(size / 32))
        const measured: Measured[] = []
        for (const [list, tracedList] of groups.values()) {
          throwIfAborted(signal)
          const bake = Number.parseFloat(SIZE_TOKEN.exec(list[0]!.font.canvasFont)?.[0] ?? '')
          if (!(bake > 0) || !use(list[0]!)) {
            for (const request of list) keep(request, null)
            continue
          }
          // The SDF slot's metrics, measured at the captured font's own size.
          const scale = size / bake
          const firstSlot = list.length > 0 ? context.measureText(list[0]!.character) : null
          const sharedSlot =
            firstSlot && firstSlot.fontBoundingBoxAscent > 0 && firstSlot.fontBoundingBoxDescent > 0
              ? ([
                  Math.max(1, firstSlot.fontBoundingBoxAscent) * scale,
                  Math.max(1, firstSlot.fontBoundingBoxDescent) * scale,
                ] as const)
              : null
          const slots = sharedSlot
            ? list.map(() => sharedSlot)
            : list.map((request) => {
                const slot = context.measureText(request.character)
                return [
                  Math.max(1, slot.fontBoundingBoxAscent || slot.actualBoundingBoxAscent) * scale,
                  Math.max(1, slot.fontBoundingBoxDescent || slot.actualBoundingBoxDescent) * scale,
                ] as const
              })
          if (!use(tracedList[0]!)) {
            for (const request of list) keep(request, null)
            continue
          }
          for (let index = 0; index < list.length; index++) {
            const request = list[index]!
            const tracedReq = tracedList[index]!
            const [ascent, descent] = slots[index]!
            // Ink can only be found in the tight actual bounding box when reported, or the font box.
            const metrics = context.measureText(request.character)
            if (
              !mockedCanvas &&
              metrics.actualBoundingBoxLeft === 0 &&
              metrics.actualBoundingBoxRight === 0 &&
              metrics.actualBoundingBoxAscent === 0 &&
              metrics.actualBoundingBoxDescent === 0 &&
              /\s/.test(request.character)
            ) {
              keep(request, {
                unitsPerEm: size,
                ascent,
                descent: -descent,
                bbox: [0, 0, 0, 0],
                quadratics: new Float32Array(0),
              })
              continue
            }
            const hasHBox = metrics.actualBoundingBoxLeft > 0 || metrics.actualBoundingBoxRight > 0
            const hasVBox =
              metrics.actualBoundingBoxAscent > 0 || metrics.actualBoundingBoxDescent > 0
            const reach = [
              Math.max(0, metrics.actualBoundingBoxLeft || 0),
              Math.max(hasHBox ? 0 : metrics.width || 0, metrics.actualBoundingBoxRight || 0),
              Math.max(hasVBox ? 0 : ascent, metrics.actualBoundingBoxAscent || 0),
              Math.max(hasVBox ? 0 : descent, metrics.actualBoundingBoxDescent || 0),
            ] as const
            const [, , width, height] = boxOf(reach, margin)
            if (!(width <= 8 * size && height <= 8 * size)) {
              keep(request, null)
              continue
            }
            measured.push({ request: tracedReq, ascent, descent, reach })
          }
        }
        let canvasDirty = false
        const resize = (width: number, height: number): boolean => {
          if (width <= canvas.width && height <= canvas.height) return false
          canvas.width = Math.max(width, canvas.width)
          canvas.height = Math.max(height, canvas.height)
          current = null
          canvasDirty = false
          return true
        }

        const exact = 'textRendering' in context
        const draw = (
          glyph: Measured,
          [originX, baselineY, width, height]: ReturnType<typeof boxOf>,
          fill: string,
          rendering: CanvasTextRendering,
        ): Uint8ClampedArray => {
          const resized = resize(width, height)
          use(glyph.request)
          context.fillStyle = fill
          if (exact) context.textRendering = rendering
          if (!resized && canvasDirty) context.clearRect(0, 0, width, height)
          context.fillText(glyph.request.character, originX, baselineY)
          canvasDirty = true
          return context.getImageData(0, 0, width, height).data
        }
        const colorModule =
          colorModPromise && measured.some((glyph) => isColorCandidate(glyph.request, colorGlyphs))
            ? await colorModPromise
            : null
        throwIfAborted(signal)
        // This batch's working memory, allocated lazily only when the main thread traces.
        let scratch: TraceScratch | undefined
        let sliceStart = performance.now()
        // Candidates drawn entirely in the fill colour can be traced as monochrome outlines.
        const hasColor = (glyph: Measured, box: ReturnType<typeof boxOf>): boolean => {
          if (!colorModule || !isColorCandidate(glyph.request, colorGlyphs)) return false
          const [, , width, height] = box
          return colorModule.slotHasColor(
            draw(glyph, box, '#fff', 'auto'),
            draw(glyph, box, '#000', 'auto'),
            width,
            { x: 0, y: 0, width, height },
          )
        }
        const cropRetryRgba = (
          rgba: Uint8ClampedArray,
          box: readonly [number, number, number, number],
        ): {
          alpha: Uint8ClampedArray
          width: number
          height: number
          rowStride: number
          offset: number
          originX: number
          baselineY: number
        } | null => {
          const w = box[2]
          const h = box[3]
          const words = new Int32Array(rgba.buffer, rgba.byteOffset, rgba.byteLength >>> 2)
          let minX = w
          let maxX = -1
          let minY = h
          let maxY = -1
          for (let y = 0, row = 0; y < h; y++, row += w) {
            let rowHasInk = false
            for (let x = 0; x < w; x++) {
              if (words[row + x]! < 0) {
                if (!rowHasInk) {
                  rowHasInk = true
                  if (y < minY) minY = y
                  maxY = y
                }
                if (x < minX) minX = x
                if (x > maxX) maxX = x
              }
            }
          }
          if (maxX < minX || maxY < minY) return null
          const pad = 2
          const x0 = Math.max(0, minX - pad)
          const y0 = Math.max(0, minY - pad)
          const x1 = Math.min(w, maxX + pad + 1)
          const y1 = Math.min(h, maxY + pad + 1)
          return {
            alpha: rgba,
            width: x1 - x0,
            height: y1 - y0,
            rowStride: w * 4,
            offset: (y0 * w + x0) * 4 + 3,
            originX: box[0] - x0,
            baselineY: box[1] - y0,
          }
        }
        const finishGlyph = async (
          glyph: Measured,
          box: ReturnType<typeof boxOf>,
          retried: boolean,
        ): Promise<void> => {
          // The SDF bake's text rendering: exact geometry, the neutral middle of a contrast table.
          let currentBox = box
          let rgba = draw(glyph, currentBox, '#606060', 'geometricPrecision')
          let clipped = touchesEdge(rgba, currentBox[2], currentBox[3])
          if (clipped && !retried) {
            // The metrics missed some ink: once more with half an em of room all round.
            currentBox = boxOf(glyph.reach, margin + size / 2)
            rgba = draw(glyph, currentBox, '#606060', 'geometricPrecision')
            clipped = touchesEdge(rgba, currentBox[2], currentBox[3])
            retried = true
          }
          // Ink past even that room would trace clipped: the SDF companion draws the glyph.
          let outline: WindfoilGlyphOutline | null = null
          if (!clipped) {
            const { createTraceScratch, traceCoverage } = await loadOutlineMod()
            scratch ??= createTraceScratch()
            const cropped = !mockedCanvas && retried ? cropRetryRgba(rgba, currentBox) : null
            const { quadratics, bbox } = traceCoverage(
              cropped
                ? {
                    alpha: cropped.alpha,
                    width: cropped.width,
                    height: cropped.height,
                    stride: 4,
                    offset: cropped.offset,
                    rowStride: cropped.rowStride,
                    originX: cropped.originX,
                    baselineY: cropped.baselineY,
                  }
                : {
                    alpha: rgba,
                    width: currentBox[2],
                    height: currentBox[3],
                    stride: 4,
                    offset: 3,
                    originX: currentBox[0],
                    baselineY: currentBox[1],
                  },
              tolerance,
              scratch,
            )
            outline = {
              unitsPerEm: size,
              ascent: glyph.ascent,
              descent: -glyph.descent,
              bbox,
              quadratics,
            }
          }
          keep(requests.get(glyph.request.key)!, outline)
          if (performance.now() - sliceStart > SLICE_MS) {
            await nextTask()
            throwIfAborted(signal)
            sliceStart = performance.now()
          }
        }

        if (mockedCanvas || measured.length < 2) {
          for (const glyph of measured) {
            throwIfAborted(signal)
            const box = boxOf(glyph.reach, margin)
            if (hasColor(glyph, box)) {
              keep(requests.get(glyph.request.key)!, null)
              if (performance.now() - sliceStart > SLICE_MS) {
                await nextTask()
                throwIfAborted(signal)
                sliceStart = performance.now()
              }
              continue
            }
            await finishGlyph(glyph, box, false)
          }
        } else {
          interface Item {
            readonly glyph: Measured
            readonly box: ReturnType<typeof boxOf>
          }
          interface Tile extends Item {
            readonly x: number
            readonly y: number
          }
          interface PackedSheet {
            readonly tiles: Tile[]
            readonly sheetW: number
            readonly sheetH: number
          }
          const packSkyline = (items: readonly Item[]): PackedSheet[] => {
            let totalArea = 0
            let maxItemW = 0
            for (const { box } of items) {
              totalArea += box[2] * box[3]
              if (box[2] > maxItemW) maxItemW = box[2]
            }
            // Each placed glyph splits at most 2 segments, so 2 * items.length + 4 bounds skyLen.
            const segCap = Math.max(64, items.length * 2 + 4)
            let sky = new Int32Array(segCap * 3)
            let next = new Int32Array(segCap * 3)
            const packWithWidth = (targetW: number): PackedSheet[] => {
              const sheets: PackedSheet[] = []
              sky[0] = 0
              sky[1] = 0
              sky[2] = targetW
              let skyLen = 1
              let tiles: Tile[] = []
              let sheetW = 0
              let sheetH = 0
              const placeItem = (glyph: Measured, box: ReturnType<typeof boxOf>): boolean => {
                const width = box[2]
                const height = box[3]
                let bestY = 0x7fffffff
                let bestX = 0
                const skyEnd = skyLen * 3
                for (let off = 0; off < skyEnd; off += 3) {
                  const sx = sky[off]!
                  if (sx + width > targetW) break
                  let maxY = 0
                  let rem = width
                  let j = off
                  while (j < skyEnd && rem > 0) {
                    const sy = sky[j + 1]!
                    if (sy > maxY) maxY = sy
                    rem -= sky[j + 2]!
                    j += 3
                  }
                  if (maxY + height <= MAX_SHEET && maxY < bestY) {
                    bestY = maxY
                    bestX = sx
                  }
                }
                if (bestY === 0x7fffffff) return false
                tiles.push({ glyph, box, x: bestX, y: bestY })
                sheetW = Math.max(sheetW, bestX + width)
                sheetH = Math.max(sheetH, bestY + height)
                const nEnd = bestX + width
                const newY = bestY + height
                let nextLen = 0
                let inserted = false
                const pushSeg = (x: number, y: number, w: number): void => {
                  if (nextLen > 0) {
                    const prevOff = (nextLen - 1) * 3
                    if (next[prevOff + 1] === y) {
                      next[prevOff + 2] = next[prevOff + 2]! + w
                      return
                    }
                  }
                  const dst = nextLen * 3
                  next[dst] = x
                  next[dst + 1] = y
                  next[dst + 2] = w
                  nextLen++
                }
                for (let off = 0; off < skyEnd; off += 3) {
                  const sx = sky[off]!
                  const sy = sky[off + 1]!
                  const sw = sky[off + 2]!
                  const sEnd = sx + sw
                  if (sEnd <= bestX) {
                    pushSeg(sx, sy, sw)
                  } else if (sx >= nEnd) {
                    if (!inserted) {
                      pushSeg(bestX, newY, width)
                      inserted = true
                    }
                    pushSeg(sx, sy, sw)
                  } else {
                    if (sx < bestX) pushSeg(sx, sy, bestX - sx)
                    if (!inserted) {
                      pushSeg(bestX, newY, width)
                      inserted = true
                    }
                    if (sEnd > nEnd) pushSeg(nEnd, sy, sEnd - nEnd)
                  }
                }
                if (!inserted) pushSeg(bestX, newY, width)
                const tmp = sky
                sky = next
                next = tmp
                skyLen = nextLen
                return true
              }
              for (const { glyph, box } of items) {
                if (!placeItem(glyph, box)) {
                  if (tiles.length > 0) sheets.push({ tiles, sheetW, sheetH })
                  sky[0] = 0
                  sky[1] = 0
                  sky[2] = targetW
                  skyLen = 1
                  tiles = []
                  sheetW = 0
                  sheetH = 0
                  placeItem(glyph, box)
                }
              }
              if (tiles.length > 0) sheets.push({ tiles, sheetW, sheetH })
              return sheets
            }
            const areaOf = (sheets: PackedSheet[]): number => {
              let sum = 0
              for (const s of sheets) sum += s.sheetW * s.sheetH
              return sum
            }
            const w1 = Math.min(
              MAX_SHEET,
              Math.max(maxItemW, Math.ceil(Math.sqrt(totalArea * 0.96))),
            )
            const best = packWithWidth(w1)
            const w2 = Math.min(
              MAX_SHEET,
              Math.max(maxItemW, Math.ceil(Math.sqrt(totalArea * 1.12))),
            )
            if (w2 !== w1) {
              const cand = packWithWidth(w2)
              if (areaOf(cand) < areaOf(best)) return cand
            }
            return best
          }

          const groupTilesByFont = (tiles: readonly Tile[]): readonly Tile[] => {
            if (tiles.length <= 2) return tiles
            const firstFont = tiles[0]!.glyph.request.font
            let multiFont = false
            for (let i = 1; i < tiles.length; i++) {
              if (tiles[i]!.glyph.request.font !== firstFont) {
                multiFont = true
                break
              }
            }
            if (!multiFont) return tiles
            const byFont = new Map<FontStyleSnapshot, Tile[]>()
            for (const item of tiles) {
              const f = item.glyph.request.font
              let bucket = byFont.get(f)
              if (!bucket) byFont.set(f, (bucket = []))
              bucket.push(item)
            }
            const ordered: Tile[] = []
            for (const bucket of byFont.values()) {
              for (const item of bucket) ordered.push(item)
            }
            return ordered
          }

          const drawTiles = (
            tiles: readonly Tile[],
            fill: string,
            rendering: CanvasTextRendering,
          ): void => {
            context.fillStyle = fill
            if (exact) context.textRendering = rendering
            for (const item of tiles) {
              throwIfAborted(signal)
              use(item.glyph.request)
              context.fillText(
                item.glyph.request.character,
                item.x + item.box[0],
                item.y + item.box[1],
              )
            }
            canvasDirty = true
          }

          const plain: Item[] = []
          const oversized: Item[] = []
          const colorCandidates: Item[] = []
          const retries: Measured[] = []
          const sheetMargin = Math.max(2, Math.round(size / 128))
          for (const glyph of measured) {
            throwIfAborted(signal)
            const box = boxOf(glyph.reach, sheetMargin)
            const [, , width, height] = box
            const oversize = width > MAX_SHEET || height > MAX_SHEET
            if (colorModule && isColorCandidate(glyph.request, colorGlyphs)) {
              if (oversize) {
                if (hasColor(glyph, box)) {
                  keep(requests.get(glyph.request.key)!, null)
                  continue
                }
                oversized.push({ glyph, box })
              } else {
                colorCandidates.push({ glyph, box })
              }
              continue
            }
            if (oversize) oversized.push({ glyph, box })
            else plain.push({ glyph, box })
          }
          if (colorCandidates.length === 1) {
            const item = colorCandidates[0]!
            if (hasColor(item.glyph, item.box)) {
              keep(requests.get(item.glyph.request.key)!, null)
            } else {
              plain.push(item)
            }
          } else if (colorCandidates.length >= 2) {
            colorCandidates.sort((a, b) => b.box[3] - a.box[3] || b.box[2] - a.box[2])
            const probeSheets = packSkyline(colorCandidates)
            let maxProbeW = 0
            let maxProbeH = 0
            for (const sheet of probeSheets) {
              if (sheet.sheetW > maxProbeW) maxProbeW = sheet.sheetW
              if (sheet.sheetH > maxProbeH) maxProbeH = sheet.sheetH
            }
            const probeResized = resize(maxProbeW, maxProbeH)
            for (let sheetIndex = 0; sheetIndex < probeSheets.length; sheetIndex++) {
              const sheet = probeSheets[sheetIndex]!
              throwIfAborted(signal)
              const { tiles, sheetW, sheetH } = sheet
              const ordered = groupTilesByFont(tiles)
              if (sheetIndex > 0 || !probeResized) context.clearRect(0, 0, sheetW, sheetH)
              drawTiles(ordered, '#fff', 'auto')
              const light = context.getImageData(0, 0, sheetW, sheetH).data
              throwIfAborted(signal)
              context.clearRect(0, 0, sheetW, sheetH)
              drawTiles(ordered, '#000', 'auto')
              const dark = context.getImageData(0, 0, sheetW, sheetH).data
              for (const item of tiles) {
                if (
                  colorModule!.slotHasColor(light, dark, sheetW, {
                    x: item.x,
                    y: item.y,
                    width: item.box[2],
                    height: item.box[3],
                  })
                ) {
                  keep(requests.get(item.glyph.request.key)!, null)
                } else {
                  plain.push({ glyph: item.glyph, box: item.box })
                }
              }
              if (performance.now() - sliceStart > SLICE_MS) {
                await nextTask()
                throwIfAborted(signal)
                sliceStart = performance.now()
              }
            }
          }

          const shardCount = shardCountFor(plain.length)

          const drawSheet = (
            sheet: readonly Tile[],
            sheetW: number,
            sheetH: number,
          ): Uint8ClampedArray => {
            const resized = resize(sheetW, sheetH)
            if (!resized && canvasDirty) context.clearRect(0, 0, sheetW, sheetH)
            drawTiles(groupTilesByFont(sheet), '#606060', 'geometricPrecision')
            return context.getImageData(0, 0, sheetW, sheetH).data
          }

          const traceSheetMain = async (
            tiles: readonly Tile[],
            rgba: Uint8ClampedArray,
            rowStride: number,
          ): Promise<void> => {
            const { createTraceScratch, traceCoverage } = await loadOutlineMod()
            scratch ??= createTraceScratch()
            sliceStart = performance.now()
            for (const item of tiles) {
              throwIfAborted(signal)
              const [originX, baselineY, width, height] = item.box
              const tileOffset = (item.y * (rowStride >>> 2) + item.x) * 4
              const { quadratics, bbox } = traceCoverage(
                {
                  alpha: rgba,
                  width,
                  height,
                  stride: 4,
                  offset: tileOffset + 3,
                  rowStride,
                  originX,
                  baselineY,
                },
                tolerance,
                scratch,
              )
              keep(requests.get(item.glyph.request.key)!, {
                unitsPerEm: size,
                ascent: item.glyph.ascent,
                descent: -item.glyph.descent,
                bbox,
                quadratics,
              })
              if (performance.now() - sliceStart > SLICE_MS) {
                await nextTask()
                throwIfAborted(signal)
                sliceStart = performance.now()
              }
            }
          }

          const inFlight: Promise<void>[] = []

          const flushSheet = async (
            sheet: Tile[],
            sheetW: number,
            sheetH: number,
          ): Promise<void> => {
            const rgba = drawSheet(sheet, sheetW, sheetH)
            const rowStride = sheetW * 4
            const pixels32 =
              (rgba.byteOffset & 3) === 0 && (rgba.byteLength & 3) === 0 && (rowStride & 3) === 0
                ? new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.byteLength >>> 2)
                : undefined
            const validTiles: Tile[] = []
            const workerTiles: TraceWorkerTile[] = []
            for (const item of sheet) {
              throwIfAborted(signal)
              const [originX, baselineY, width, height] = item.box
              const tileOffset = (item.y * sheetW + item.x) * 4
              if (touchesEdge(rgba, width, height, rowStride, tileOffset, pixels32)) {
                retries.push(item.glyph)
                continue
              }
              validTiles.push(item)
              if (useWorker) {
                workerTiles.push({ x: item.x, y: item.y, originX, baselineY, width, height })
              }
            }
            if (validTiles.length === 0) return

            if (!useWorker) {
              await traceSheetMain(validTiles, rgba, rowStride)
              return
            }

            const transferRgba =
              rgba.byteOffset === 0 && rgba.byteLength === rgba.buffer.byteLength
                ? rgba
                : rgba.slice()
            const ownedPrepared = preparedWorkers.shift() ?? null
            inFlight.push(
              (async () => {
                try {
                  const traced = await traceSheetInWorker(
                    { rgba: transferRgba, rowStride, tolerance, tiles: workerTiles },
                    signal,
                    ownedPrepared,
                  )
                  throwIfAborted(signal)
                  for (let i = 0; i < validTiles.length; i++) {
                    const item = validTiles[i]!
                    const result = traced[i]!
                    keep(requests.get(item.glyph.request.key)!, {
                      unitsPerEm: size,
                      ascent: item.glyph.ascent,
                      descent: -item.glyph.descent,
                      bbox: result.bbox,
                      quadratics: result.quadratics,
                    })
                  }
                } catch (error) {
                  if (signal.aborted) throw error
                  const fallbackRgba =
                    transferRgba.byteLength > 0
                      ? transferRgba
                      : drawSheet(validTiles, sheetW, sheetH)
                  await traceSheetMain(validTiles, fallbackRgba, rowStride)
                }
              })(),
            )
          }

          try {
            if (plain.length < 2) {
              for (const item of plain) {
                throwIfAborted(signal)
                await finishGlyph(item.glyph, item.box, false)
              }
            } else {
              plain.sort((a, b) => b.box[3] - a.box[3] || b.box[2] - a.box[2])
              const packedSheets: PackedSheet[] = []
              if (shardCount === 1) {
                packedSheets.push(...packSkyline(plain))
              } else {
                // Front-load earlier shards (draw+post serially feeds workers 0..k-1), weighting
                // tile complexity by box perimeter so every worker finishes near the last sheet's draw.
                const shards = Array.from({ length: shardCount }, (): Item[] => [])
                const load = new Float64Array(shardCount)
                let totalWeight = 0
                for (const item of plain) totalWeight += item.box[2] + item.box[3]
                const target = new Float64Array(shardCount)
                let norm = 0
                for (let s = 0; s < shardCount; s++) {
                  const w = 1 + (shardCount - 1 - s) * 0.25
                  target[s] = w
                  norm += w
                }
                for (let s = 0; s < shardCount; s++) {
                  target[s] = Math.max(1, (target[s]! / norm) * totalWeight)
                }
                let cursor = 0
                for (const item of plain) {
                  const weight = item.box[2] + item.box[3]
                  // Rotate starting check round-robin so tall heavy glyphs spread evenly, while
                  // keeping earlier shards slightly fuller to overlap with later draws.
                  let best = cursor % shardCount
                  let bestRatio = load[best]! / target[best]!
                  for (let off = 1; off < shardCount; off++) {
                    const s = (cursor + off) % shardCount
                    const ratio = load[s]! / target[s]!
                    if (ratio < bestRatio) {
                      bestRatio = ratio
                      best = s
                    }
                  }
                  cursor = best + 1
                  shards[best]!.push(item)
                  load[best]! += weight
                }
                for (const shard of shards) {
                  if (shard.length > 0) packedSheets.push(...packSkyline(shard))
                }
              }
              let maxW = 0
              let maxH = 0
              for (const sheet of packedSheets) {
                if (sheet.sheetW > maxW) maxW = sheet.sheetW
                if (sheet.sheetH > maxH) maxH = sheet.sheetH
              }
              resize(maxW, maxH)
              for (const sheet of packedSheets) {
                await flushSheet(sheet.tiles, sheet.sheetW, sheet.sheetH)
              }
            }
            for (const item of oversized) {
              throwIfAborted(signal)
              await finishGlyph(item.glyph, item.box, false)
            }
            for (const glyph of retries) {
              throwIfAborted(signal)
              await finishGlyph(glyph, boxOf(glyph.reach, margin + size / 2), true)
            }
          } catch (error) {
            if (inFlight.length > 0) await Promise.allSettled(inFlight)
            throw error
          }
          for (const worker of preparedWorkers) worker.dispose()
          if (inFlight.length > 0) await Promise.all(inFlight)
        }
        return results
      } finally {
        // Release the backing store now: Safari counts a detached canvas against its canvas
        // memory until it is collected.
        canvas.width = 0
        canvas.height = 0
        canvas.remove()
      }
    } finally {
      for (const worker of preparedWorkers) worker.dispose()
    }
  }

  const provider: WindfoilOutlineProvider = (request, signal) => {
    throwIfAborted(signal)
    const cached = cache.get(request.key)
    if (cached !== undefined) return cached
    let batch = open.get(signal)
    if (!batch) {
      const requests = new Map<string, GlyphRequest>()
      // Everything this task asks for with this signal joins before the batch starts. What a
      // clear() before then would drop is not cached either.
      const started = epoch
      const next: Batch = {
        signal,
        requests,
        done: Promise.resolve().then(() => {
          if (open.get(signal) === next) open.delete(signal)
          return run(signal, requests, started)
        }),
      }
      open.set(signal, (batch = next))
    }
    batch.requests.set(request.key, request)
    return batch.done.then((results) => results.get(request.key) ?? null)
  }

  return {
    provider,
    clear() {
      epoch++
      cache.clear()
    },
    retain(keys) {
      const live = new Set(keys)
      for (const key of cache.keys()) if (!live.has(key)) cache.delete(key)
    },
  }
}
