import {
  allFontsLoaded,
  createCanvas,
  isColorCandidate,
  setFontContext,
  turnedMetrics,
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
import { throwIfAborted } from './abortable.js'
import type { PrecomputedSlugBands } from '../slug/preprocessCore.js'

let outlineModPromise: Promise<typeof OutlineMod> | null = null
const loadOutlineMod = (): Promise<typeof OutlineMod> =>
  (outlineModPromise ??= import('./trace/outline.js').catch((error: unknown) => {
    outlineModPromise = null
    throw error
  }))
import {
  prepareTraceWorker,
  traceSheetInWorker,
  traceWorkersWork,
  warmTraceWorkerCount,
  type PreparedTraceWorker,
} from './trace/traceWorker.js'

/** Options of the built-in Canvas 2D outline tracer. */
export interface TracedOutlineOptions {
  /** Trace resolution in pixels per em, also each outline's `unitsPerEm`. Defaults to `256`. */
  readonly size?: number | undefined
  /** Furthest, in trace pixels, a fitted curve may stray from its contour. Defaults to `0.25`. */
  readonly tolerance?: number | undefined
  /** Which glyphs to test for colour ink, as `DomSdfOptions.colorGlyphs`. Defaults to `'emoji'`. */
  readonly colorGlyphs?: ColorGlyphMode | undefined
  /** Run contour tracing and quadratic fitting in Web Workers when available. Defaults to `true`. */
  readonly worker?: boolean
  /** Pre-spawn up to this many trace workers upon provider creation to overlap startup. */
  readonly prewarm?: boolean | number
  /**
   * Maximum milliseconds per main-thread slice before yielding via `MessageChannel`.
   * Values `<= 0` or non-finite (e.g. `Infinity`) disable mid-batch yielding. Defaults to `8`.
   */
  readonly sliceMs?: number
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

const canUseWorkers = (document?: Document): boolean =>
  traceWorkersWork() && !(document && isMockedCanvas(document))

const maxTraceShards = (): number =>
  Math.max(
    1,
    Math.min(4, typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 2),
  )

const NOOP_DISPOSE: PrewarmedTraceWorkers = {
  dispose: () => undefined,
}

/**
 * @internal Spawns trace module workers ahead of `collectDomSnapshot` so worker startup
 * overlaps DOM layout capture. Unclaimed workers are terminated when `dispose()` runs.
 */
export function prewarmTraceWorkers(document?: Document, count = 2): PrewarmedTraceWorkers {
  if (!canUseWorkers(document)) {
    return NOOP_DISPOSE
  }
  const maxShards = maxTraceShards()
  const target = Math.max(0, Math.min(count, maxShards))
  const owned: PreparedTraceWorker[] = []
  const already = warmTraceWorkerCount() + pendingPrewarm.length
  for (let i = already; i < target; i++) {
    let worker: PreparedTraceWorker | null = null
    worker = prepareTraceWorker(() => {
      if (!worker) return
      const index = pendingPrewarm.indexOf(worker)
      if (index >= 0) pendingPrewarm.splice(index, 1)
      const ownedIndex = owned.indexOf(worker)
      if (ownedIndex >= 0) owned.splice(ownedIndex, 1)
    })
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
  /** Terminates any unclaimed prewarmed workers owned by this provider. */
  dispose?(): void
}

const EARLY_MISSING_HOOK = Symbol.for('ultraTextEarlyMissing')
type EarlyMissingListener = (
  missing: readonly GlyphRequest[],
  plain?: readonly GlyphRequest[],
  batchSize?: number,
) => void
type EarlyMissingHook = (signal: AbortSignal, listener: EarlyMissingListener | null) => void

const SLUG_PRECOMPUTE_HOOK = Symbol.for('ultraTextSlugPrecompute')
const PRECOMPUTED_SLUG_MAP = Symbol.for('ultraTextPrecomputedSlugMap')
type SlugPrecomputeHook = (signal: AbortSignal, target: number | null) => void

/** A batch yields to the page once it has traced for this long. */
const SLICE_MS = 8
/** A font assignment the canvas rejects leaves this one in place. */
const SENTINEL_FONT = '1px serif'
const SIZE_TOKEN = /[\d.]+px/
const withFontSize = (font: FontStyleSnapshot, px: number): FontStyleSnapshot => ({
  ...font,
  canvasFont: font.canvasFont.replace(SIZE_TOKEN, `${px}px`),
})

/** The requests one task made with one signal, traced together: `[signal, requests, done]`. */
type Batch = readonly [
  signal: AbortSignal,
  requests: Map<string, GlyphRequest>,
  done: Promise<ReadonlyMap<string, WindfoilGlyphOutline | null>>,
]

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
  reach: Measured[3],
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

function touchesEdge(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  rowStride = width * 4,
  baseOffset = 0,
): boolean {
  const bottom = baseOffset + (height - 1) * rowStride
  for (let off = 3, end = width * 4; off < end; off += 4) {
    if (rgba[baseOffset + off]! > 0 || rgba[bottom + off]! > 0) return true
  }
  const right = width * 4 - 1
  for (let y = 0; y < height; y++) {
    const row = baseOffset + y * rowStride
    if (rgba[row + 3]! > 0 || rgba[row + right]! > 0) return true
  }
  return false
}

const MAX_SHEET = 2048

type Measured = readonly [
  request: GlyphRequest,
  ascent: number,
  descent: number,
  reach: readonly [number, number, number, number],
]
type TraceBox = [originX: number, baselineY: number, width: number, height: number]
type TraceItem = readonly [glyph: Measured, box: TraceBox]
type TraceTile = readonly [glyph: Measured, box: TraceBox, x: number, y: number]
type PackedSheet = readonly [tiles: TraceTile[], sheetW: number, sheetH: number]

function packSkyline(items: readonly TraceItem[]): PackedSheet[] {
  let totalArea = 0
  let maxItemW = 0
  for (const [, box] of items) {
    totalArea += box[2] * box[3]
    if (box[2] > maxItemW) maxItemW = box[2]
  }
  const targetW = Math.min(MAX_SHEET, Math.max(maxItemW, Math.ceil(Math.sqrt(totalArea * 1.04))))
  const sheets: PackedSheet[] = []
  let tiles: TraceTile[] = []
  let x = 0
  let y = 0
  let rowH = 0
  let sheetW = 0
  for (const [glyph, box] of items) {
    const w = box[2]
    const h = box[3]
    if (x + w > targetW) {
      y += rowH
      x = 0
      rowH = 0
    }
    if (y + h > MAX_SHEET) {
      if (tiles.length > 0) sheets.push([tiles, sheetW, y + rowH])
      tiles = []
      x = 0
      y = 0
      rowH = 0
      sheetW = 0
    }
    tiles.push([glyph, box, x, y])
    x += w
    if (x > sheetW) sheetW = x
    if (h > rowH) rowH = h
  }
  if (tiles.length > 0) sheets.push([tiles, sheetW, y + rowH])
  return sheets
}

/**
 * The outline provider `DomSdf` and `DomSlug` use for Windfoil and Slug text when the caller gives
 * none. Each glyph is drawn as the SDF rasterizer draws it (the captured canvas font with its
 * stretch and kerning, an in-document canvas without font smoothing, exact geometry, a neutral
 * grey), at `size` pixels per em, then traced at half coverage and fitted with quadratics. The
 * outline follows that raster, not the font file: font-variation and feature settings are not
 * applied, as on any canvas. A shaped cluster is drawn with its direction, language and spacing,
 * as the SDF bake draws it. Colour glyphs, glyphs of a font the canvas rejects and slices of
 * shaped line runs resolve to `null`, for the SDF companion; a glyph without ink to an empty
 * outline. Without a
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
  const rawSliceMs = options.sliceMs ?? SLICE_MS
  const canYield = rawSliceMs > 0 && Number.isFinite(rawSliceMs)
  const sliceMs = canYield ? rawSliceMs : Infinity
  if (!workerEnabled) void loadOutlineMod().catch(() => undefined)
  const prewarmCount =
    options.prewarm === true
      ? 4
      : typeof options.prewarm === 'number'
        ? Math.max(0, options.prewarm | 0)
        : 0
  let prewarmed =
    prewarmCount > 0 && workerEnabled && canUseWorkers(document)
      ? prewarmTraceWorkers(document, prewarmCount)
      : null
  const cache = new Map<string, WindfoilGlyphOutline | null>()
  let epoch = 0
  let idle: { canvas: HTMLCanvasElement; context: CanvasRenderingContext2D } | null = null
  /** The batches still open to requests of this task, by signal. */
  const open = new Map<AbortSignal, Batch>()
  const earlyListeners = new Map<AbortSignal, EarlyMissingListener>()
  const slugTargets = new Map<AbortSignal, number>()

  const run = async (
    signal: AbortSignal,
    requests: ReadonlyMap<string, GlyphRequest>,
    started: number,
  ): Promise<ReadonlyMap<string, WindfoilGlyphOutline | null>> => {
    const slugTarget = slugTargets.get(signal)
    const results = new Map<string, WindfoilGlyphOutline | null>()
    // Each font of the batch, as captured and as traced: the captured canvas font with only
    // its size rewritten, as an adaptive SDF bake does.
    const groups = new Map<string, [GlyphRequest[], GlyphRequest[], FontStyleSnapshot]>()
    const waitList: GlyphRequest[] = []
    let hasColorCandidate = false
    let hasShaped = false
    for (const request of requests.values()) {
      // Shapes resolve elsewhere; a slice of a shaped line is one tile, which no outline covers.
      if (request.shape || request.shaping?.slice) {
        results.set(request.key, null)
        continue
      }
      if (request.shaping) hasShaped = true
      if (!hasColorCandidate && isColorCandidate(request, colorGlyphs)) hasColorCandidate = true
      let group = groups.get(request.font.key)
      if (!group) {
        const font = request.font
        group = [[], [], withFontSize(font, size)]
        groups.set(font.key, group)
      }
      const tracedReq: GlyphRequest = {
        key: request.key,
        character: request.character,
        font: group[2],
        ...(request.shaping ? { shaping: request.shaping } : {}),
        ...(request.rotation ? { rotation: request.rotation } : {}),
      }
      group[0].push(request)
      group[1].push(tracedReq)
      waitList.push(tracedReq)
    }
    const mockedCanvas = isMockedCanvas(document)
    const useWorker = workerEnabled && canUseWorkers(document)
    if (!useWorker) void loadOutlineMod().catch(() => undefined)
    const colorModPromise = hasColorCandidate ? import('../atlas/colorGlyphs.js') : null
    void colorModPromise?.catch(() => undefined)
    const shapingModPromise = hasShaped ? import('../dom/browserShaping.js') : null
    void shapingModPromise?.catch(() => undefined)
    const maxShards = useWorker ? maxTraceShards() : 1
    const earlyWarmCount = useWorker ? warmTraceWorkerCount() + pendingPrewarm.length : 0
    const shardCountFor = (count: number): number =>
      useWorker && count >= 16 && maxShards > 1
        ? Math.min(
            maxShards,
            earlyWarmCount >= 3 ? Math.floor(count / 8) : Math.max(2, Math.floor(count / 10)),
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
        if (!worker) break
        preparedWorkers.push(worker)
      }
    }

    try {
      await waitForFonts(document, waitList, signal)
      const setShaping = (await shapingModPromise)?.setShapingContext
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

      // Separate signals can overlap while tracing. Only a finished batch lends its canvas.
      let cached = idle?.canvas.ownerDocument === document ? idle : null
      idle = null
      const canvas = cached?.canvas ?? createCanvas(document)
      try {
        if (cached) {
          canvas.width = 1
          canvas.height = 1
          // An earlier batch's shaped language; the size reset cleared the rest.
          canvas.lang = ''
          document.documentElement.append(canvas)
        }
        const context = cached?.context ?? canvas.getContext('2d', { willReadFrequently: true })
        if (!context) {
          // Not cached: the whole capture falls back to SDF, and a later build may try again.
          for (const [list] of groups.values())
            for (const request of list) results.set(request.key, null)
          return results
        }
        cached ??= { canvas, context }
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
        // The context's shaping state, `undefined` once a resize may have reset it.
        let shapedAs: string | undefined
        /** Applies a request's direction, language and spacing, as the SDF bake does. */
        const shapeAs = (request: GlyphRequest): void => {
          if (!setShaping) return
          const s = request.shaping
          const state = s
            ? `${s.direction}\u0001${s.language}\u0001${s.letterSpacing}\u0001${s.wordSpacing}\u0001${request.font.canvasFont}`
            : ''
          if (state === shapedAs) return
          setShaping(context, request)
          shapedAs = state
        }

        const EMPTY_QUADS = new Float32Array(0)
        const EMPTY_BBOX = [0, 0, 0, 0] as const
        const toOutline = (
          g: Measured,
          bbox: readonly [number, number, number, number],
          quadratics: Float32Array,
        ): WindfoilGlyphOutline => ({
          unitsPerEm: size,
          ascent: g[1],
          descent: -g[2],
          bbox,
          quadratics,
        })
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
          shapeAs(list[0]!)
          const { fontBoundingBoxAscent: fa0, fontBoundingBoxDescent: fd0 } = context.measureText(
            list[0]!.character,
          )
          const sharedSlot =
            fa0 > 0 && fd0 > 0
              ? ([Math.max(1, fa0) * scale, Math.max(1, fd0) * scale] as const)
              : null
          if (!use(tracedList[0]!)) {
            for (const request of list) keep(request, null)
            continue
          }
          const maxBoxExtent = 8 * size
          for (let index = 0; index < list.length; index++) {
            const request = list[index]!
            const tracedReq = tracedList[index]!
            // Ink can only be found in the tight actual bounding box when reported, or the font box.
            shapeAs(tracedReq)
            const {
              actualBoundingBoxLeft: al,
              actualBoundingBoxRight: ar,
              actualBoundingBoxAscent: aa,
              actualBoundingBoxDescent: ad,
              fontBoundingBoxAscent: fa,
              fontBoundingBoxDescent: fd,
              width: mw,
            } = turnedMetrics(context.measureText(request.character), request.rotation)
            const ascent = sharedSlot ? sharedSlot[0] : Math.max(1, fa || aa) * scale
            const descent = sharedSlot ? sharedSlot[1] : Math.max(1, fd || ad) * scale
            if (
              !mockedCanvas &&
              al === 0 &&
              ar === 0 &&
              aa === 0 &&
              ad === 0 &&
              /\s/.test(request.character)
            ) {
              keep(
                request,
                toOutline([tracedReq, ascent, descent, EMPTY_BBOX], EMPTY_BBOX, EMPTY_QUADS),
              )
              continue
            }
            const hasHBox = al > 0 || ar > 0
            const hasVBox = aa > 0 || ad > 0
            const reach = [
              Math.max(0, al || 0),
              Math.max(hasHBox ? 0 : mw || 0, ar || 0),
              Math.max(hasVBox ? 0 : ascent, aa || 0),
              Math.max(hasVBox ? 0 : descent, ad || 0),
            ] as const
            if (!(
              Math.ceil(reach[0]) + Math.ceil(reach[1]) + margin * 2 <= maxBoxExtent &&
              Math.ceil(reach[2]) + Math.ceil(reach[3]) + margin * 2 <= maxBoxExtent
            )) {
              keep(request, null)
              continue
            }
            measured.push([tracedReq, ascent, descent, reach])
          }
        }
        let canvasDirty = false
        const resize = (width: number, height: number): boolean => {
          if (width <= canvas.width && height <= canvas.height) return false
          canvas.width = Math.max(width, canvas.width)
          canvas.height = Math.max(height, canvas.height)
          current = null
          shapedAs = undefined
          canvasDirty = false
          return true
        }

        const exact = 'textRendering' in context
        const paint = (req: GlyphRequest, ox: number, by: number): void => {
          use(req)
          shapeAs(req)
          if (req.rotation) {
            context.save()
            context.translate(ox, by)
            context.rotate((req.rotation * Math.PI) / 180)
            context.fillText(req.character, 0, 0)
            context.restore()
          } else context.fillText(req.character, ox, by)
        }
        const draw = (
          glyph: Measured,
          [originX, baselineY, width, height]: ReturnType<typeof boxOf>,
          fill: string,
          rendering: CanvasTextRendering,
        ): Uint8ClampedArray => {
          const resized = resize(width, height)
          context.fillStyle = fill
          if (exact) context.textRendering = rendering
          if (!resized && canvasDirty) context.clearRect(0, 0, width, height)
          paint(glyph[0], originX, baselineY)
          canvasDirty = true
          return context.getImageData(0, 0, width, height).data
        }
        const colorModule =
          colorModPromise && measured.some((glyph) => isColorCandidate(glyph[0], colorGlyphs))
            ? await colorModPromise
            : null
        throwIfAborted(signal)
        // This batch's working memory, allocated lazily only when the main thread traces.
        let outlineMod: typeof OutlineMod | null = null
        let scratch: TraceScratch | undefined
        let sliceStart = canYield ? performance.now() : 0
        const yieldSlice = async (): Promise<void> => {
          await nextTask()
          throwIfAborted(signal)
          sliceStart = performance.now()
        }
        const traceTileSync = (
          g: Measured,
          alpha: Uint8ClampedArray,
          width: number,
          height: number,
          offset: number,
          rowStride: number,
          originX: number,
          baselineY: number,
        ): WindfoilGlyphOutline => {
          const mod = outlineMod!
          scratch ??= mod.createTraceScratch()
          const { quadratics, bbox } = mod.traceCoverage(
            { alpha, width, height, stride: 4, offset, rowStride, originX, baselineY },
            tolerance,
            scratch,
          )
          return toOutline(g, bbox, quadratics)
        }
        // Candidates drawn entirely in the fill colour can be traced as monochrome outlines.
        const hasColor = (glyph: Measured, box: ReturnType<typeof boxOf>): boolean => {
          if (!colorModule || !isColorCandidate(glyph[0], colorGlyphs)) return false
          const [, , width, height] = box
          const colored = colorModule.slotHasColor(
            draw(glyph, box, '#fff', 'auto'),
            draw(glyph, box, '#000', 'auto'),
            width,
            { x: 0, y: 0, width, height },
          )
          if (colored) colorModule.rememberConfirmedColorKeys(document, [glyph[0].key])
          return colored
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
            currentBox = boxOf(glyph[3], margin + size / 2)
            rgba = draw(glyph, currentBox, '#606060', 'geometricPrecision')
            clipped = touchesEdge(rgba, currentBox[2], currentBox[3])
          }
          // Ink past even that room would trace clipped: the SDF companion draws the glyph.
          let outline: WindfoilGlyphOutline | null = null
          if (!clipped) {
            outlineMod ??= await loadOutlineMod()
            outline = traceTileSync(
              glyph,
              rgba,
              currentBox[2],
              currentBox[3],
              3,
              currentBox[2] * 4,
              currentBox[0],
              currentBox[1],
            )
          }
          keep(glyph[0], outline)
          if (canYield && performance.now() - sliceStart > sliceMs) await yieldSlice()
        }

        const useWarmSingle = !mockedCanvas && measured.length === 1 && earlyWarmCount > 0
        if (mockedCanvas || (measured.length < 2 && !useWarmSingle)) {
          for (const glyph of measured) {
            throwIfAborted(signal)
            const box = boxOf(glyph[3], margin)
            if (hasColor(glyph, box)) {
              keep(glyph[0], null)
              if (canYield && performance.now() - sliceStart > sliceMs) await yieldSlice()
              continue
            }
            await finishGlyph(glyph, box, false)
          }
        } else {
          const resizeSheets = (sheets: readonly PackedSheet[]): boolean => {
            let w = 0
            let h = 0
            for (const s of sheets) {
              if (s[1] > w) w = s[1]
              if (s[2] > h) h = s[2]
            }
            return resize(w, h)
          }

          const groupTilesByFont = (tiles: readonly TraceTile[]): readonly TraceTile[] => {
            const firstFont = tiles[0]?.[0][0].font
            if (tiles.length <= 2 || tiles.every((item) => item[0][0].font === firstFont))
              return tiles
            const byFont = new Map<FontStyleSnapshot, TraceTile[]>()
            for (const item of tiles) {
              const f = item[0][0].font
              let bucket = byFont.get(f)
              if (!bucket) byFont.set(f, (bucket = []))
              bucket.push(item)
            }
            return [...byFont.values()].flat()
          }

          const drawTiles = (
            tiles: readonly TraceTile[],
            fill: string,
            rendering: CanvasTextRendering,
          ): void => {
            context.fillStyle = fill
            if (exact) context.textRendering = rendering
            for (const item of tiles) {
              throwIfAborted(signal)
              paint(item[0][0], item[2] + item[1][0], item[3] + item[1][1])
            }
            canvasDirty = true
          }

          const plain: TraceItem[] = []
          const oversized: TraceItem[] = []
          const colorCandidates: TraceItem[] = []
          const retries: Measured[] = []
          const sheetMargin = Math.max(2, Math.round(size / 128))
          for (const glyph of measured) {
            throwIfAborted(signal)
            const box = boxOf(glyph[3], sheetMargin)
            const [, , width, height] = box
            const oversize = width > MAX_SHEET || height > MAX_SHEET
            if (colorModule && isColorCandidate(glyph[0], colorGlyphs)) {
              if (!oversize) {
                colorCandidates.push([glyph, box])
                continue
              }
              if (hasColor(glyph, box)) {
                keep(glyph[0], null)
                continue
              }
            }
            ;(oversize ? oversized : plain).push([glyph, box])
          }
          const sortBySize = (a: TraceItem, b: TraceItem): number =>
            b[1][3] - a[1][3] || b[1][2] - a[1][2]
          if (colorCandidates.length > 0) {
            const probeSize = Math.min(size, 32)
            const probeScale = probeSize / size
            const probeFonts = new Map<FontStyleSnapshot, FontStyleSnapshot>()
            const probeItems: TraceItem[] = []
            const probeByKey = new Map<string, TraceItem>()
            for (const item of colorCandidates) {
              const g = item[0]
              probeByKey.set(g[0].key, item)
              if (probeScale === 1) {
                probeItems.push(item)
                continue
              }
              let font = probeFonts.get(g[0].font)
              if (!font) {
                font = withFontSize(g[0].font, probeSize)
                probeFonts.set(g[0].font, font)
              }
              const r = g[3]
              probeItems.push([
                [{ ...g[0], font }, g[1], g[2], r],
                boxOf(
                  [r[0] * probeScale, r[1] * probeScale, r[2] * probeScale, r[3] * probeScale],
                  2,
                ),
              ])
            }
            if (probeItems.length > 1) probeItems.sort(sortBySize)
            const probeSheets = packSkyline(probeItems)
            const probeResized = resizeSheets(probeSheets)
            for (let sheetIndex = 0; sheetIndex < probeSheets.length; sheetIndex++) {
              const [tiles, sheetW, sheetH] = probeSheets[sheetIndex]!
              throwIfAborted(signal)
              const ordered = groupTilesByFont(tiles)
              if (sheetIndex > 0 || !probeResized) context.clearRect(0, 0, sheetW, sheetH)
              drawTiles(ordered, '#fff', 'auto')
              const light = context.getImageData(0, 0, sheetW, sheetH).data
              throwIfAborted(signal)
              context.clearRect(0, 0, sheetW, sheetH)
              drawTiles(ordered, '#000', 'auto')
              const dark = context.getImageData(0, 0, sheetW, sheetH).data
              const confirmedColorKeys: string[] = []
              for (const item of tiles) {
                const src = probeByKey.get(item[0][0].key)!
                if (
                  colorModule!.slotHasColor(light, dark, sheetW, {
                    x: item[2],
                    y: item[3],
                    width: item[1][2],
                    height: item[1][3],
                  })
                ) {
                  confirmedColorKeys.push(src[0][0].key)
                  keep(src[0][0], null)
                } else {
                  plain.push(src)
                }
              }
              colorModule!.rememberConfirmedColorKeys(document, confirmedColorKeys)
              if (
                canYield &&
                sheetIndex + 1 < probeSheets.length &&
                performance.now() - sliceStart > sliceMs
              ) {
                await yieldSlice()
              }
            }
          }

          const shardCount = shardCountFor(plain.length)

          const drawSheet = (
            sheet: readonly TraceTile[],
            sheetW: number,
            sheetH: number,
          ): Uint8ClampedArray => {
            const resized = resize(sheetW, sheetH)
            if (!resized && canvasDirty) context.clearRect(0, 0, sheetW, sheetH)
            drawTiles(groupTilesByFont(sheet), '#606060', 'geometricPrecision')
            return context.getImageData(0, 0, sheetW, sheetH).data
          }

          const traceSheetMain = async (
            tiles: readonly TraceTile[],
            rgba: Uint8ClampedArray,
            sheetW: number,
          ): Promise<void> => {
            const rowStride = sheetW * 4
            outlineMod ??= await loadOutlineMod()
            sliceStart = canYield ? performance.now() : 0
            for (let i = 0; i < tiles.length; i++) {
              const item = tiles[i]!
              throwIfAborted(signal)
              const [originX, baselineY, width, height] = item[1]
              const tileOffset = (item[3] * sheetW + item[2]) * 4
              if (touchesEdge(rgba, width, height, rowStride, tileOffset)) {
                retries.push(item[0])
                continue
              }
              keep(
                item[0][0],
                traceTileSync(
                  item[0],
                  rgba,
                  width,
                  height,
                  tileOffset + 3,
                  rowStride,
                  originX,
                  baselineY,
                ),
              )
              if (canYield && i + 1 < tiles.length && performance.now() - sliceStart > sliceMs)
                await yieldSlice()
            }
          }

          const inFlight: Promise<void>[] = []
          const slugMap =
            slugTarget !== undefined
              ? ((globalThis as Record<symbol, WeakMap<object, PrecomputedSlugBands> | undefined>)[
                  PRECOMPUTED_SLUG_MAP
                ] ??= new WeakMap())
              : null

          const flushSheet = (
            sheet: TraceTile[],
            sheetW: number,
            sheetH: number,
          ): Promise<void> | undefined => {
            const rgba = drawSheet(sheet, sheetW, sheetH)
            if (!useWorker) return traceSheetMain(sheet, rgba, sheetW)

            const transferRgba =
              rgba.byteOffset === 0 && rgba.byteLength === rgba.buffer.byteLength
                ? rgba
                : rgba.slice()
            const ownedPrepared = preparedWorkers.shift() ?? pendingPrewarm.shift() ?? null
            inFlight.push(
              (async () => {
                try {
                  const traced = await traceSheetInWorker(
                    {
                      rgba: transferRgba,
                      rowStride: sheetW * 4,
                      tolerance,
                      tiles: sheet.map((item) => ({
                        x: item[2],
                        y: item[3],
                        originX: item[1][0],
                        baselineY: item[1][1],
                        width: item[1][2],
                        height: item[1][3],
                      })),
                      slugTargetPiecesPerBand: slugTarget,
                    },
                    signal,
                    ownedPrepared,
                  )
                  throwIfAborted(signal)
                  for (let i = 0; i < sheet.length; i++) {
                    const item = sheet[i]!
                    const result = traced[i]!
                    if (result.clipped) {
                      retries.push(item[0])
                      continue
                    }
                    const outline = toOutline(item[0], result.bbox, result.quadratics)
                    if (slugMap && result.slugBands) slugMap.set(outline, result.slugBands)
                    keep(item[0][0], outline)
                  }
                } catch (error) {
                  if (signal.aborted) throw error
                  await traceSheetMain(
                    sheet,
                    transferRgba.byteLength > 0 ? transferRgba : drawSheet(sheet, sheetW, sheetH),
                    sheetW,
                  )
                }
              })(),
            )
            return undefined
          }

          const notifyEarlyMissing = (): void => {
            const earlyListener = earlyListeners.get(signal)
            if (!earlyListener) return
            earlyListeners.delete(signal)
            try {
              const earlyMissing: GlyphRequest[] = []
              const earlyPlain: GlyphRequest[] = []
              for (const req of requests.values()) {
                const res = results.get(req.key)
                if (res === null) earlyMissing.push(req)
                else if (res === undefined || res.quadratics.length > 0) earlyPlain.push(req)
              }
              earlyListener(earlyMissing, earlyPlain, requests.size)
            } catch {
              /* Ignore listener failures so worker tracing still settles cleanly. */
            }
          }

          try {
            for (const item of oversized) {
              throwIfAborted(signal)
              await finishGlyph(item[0], item[1], false)
            }
            if (plain.length > (useWarmSingle ? 0 : 1)) {
              if (plain.length > 1) plain.sort(sortBySize)
              const packedSheets: PackedSheet[] = []
              if (shardCount === 1) {
                packedSheets.push(...packSkyline(plain))
              } else {
                // Front-load earlier shards (draw+post serially feeds workers 0..k-1), weighting
                // tile complexity by box perimeter so every worker finishes near the last sheet's draw.
                const shards = Array.from({ length: shardCount }, (): TraceItem[] => [])
                const load = new Float64Array(shardCount)
                let cursor = 0
                for (const item of plain) {
                  let best = 0
                  let bestScore = Infinity
                  for (let off = 0, s = cursor; off < shardCount; off++, s = ++s % shardCount) {
                    const score = load[s]! / (1 + (shardCount - 1 - s) * 0.16)
                    if (score < bestScore) {
                      bestScore = score
                      best = s
                    }
                  }
                  cursor = (best + 1) % shardCount
                  shards[best]!.push(item)
                  load[best]! += item[1][2] + item[1][3]
                }
                for (const shard of shards)
                  if (shard.length > 0) packedSheets.push(...packSkyline(shard))
              }
              // A shard may spill into a short sheet. Start the heavier sheets first while
              // the main thread is still drawing. Leave the small spill sheets to the end.
              if (shardCount > 1 && packedSheets.length > shardCount) {
                packedSheets.sort((a, b) => b[1] * b[2] - a[1] * a[2])
              }
              resizeSheets(packedSheets)
              for (let sheetIndex = 0; sheetIndex < packedSheets.length; sheetIndex++) {
                // Spills reuse the prepared workers, including when the caller disables yields.
                if (shardCount > 1 && sheetIndex >= shardCount) {
                  await inFlight[sheetIndex - shardCount]
                  throwIfAborted(signal)
                }
                const sheet = packedSheets[sheetIndex]!
                const pending = flushSheet(sheet[0], sheet[1], sheet[2])
                if (pending) await pending
                if (canYield && useWorker && sheetIndex + 1 < packedSheets.length) {
                  await nextTask()
                  throwIfAborted(signal)
                }
              }
            } else {
              for (const item of plain) {
                throwIfAborted(signal)
                await finishGlyph(item[0], item[1], false)
              }
            }
          } catch (error) {
            if (inFlight.length > 0) await Promise.allSettled(inFlight)
            throw error
          }
          for (const worker of preparedWorkers) worker.dispose()
          if (inFlight.length > 0) {
            notifyEarlyMissing()
            await Promise.all(inFlight)
          }
          // Workers and their main-thread fallback can report clipping after the last post.
          for (const glyph of retries) {
            throwIfAborted(signal)
            await finishGlyph(glyph, boxOf(glyph[3], margin + size / 2), true)
          }
        }
        return results
      } finally {
        // Release the backing store now: Safari counts a detached canvas against its canvas
        // memory until it is collected.
        canvas.width = 0
        canvas.height = 0
        canvas.remove()
        if (cached) idle = cached
      }
    } finally {
      earlyListeners.delete(signal)
      slugTargets.delete(signal)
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
      const next: Batch = [
        signal,
        requests,
        Promise.resolve().then(() => {
          if (open.get(signal) === next) open.delete(signal)
          return run(signal, requests, started)
        }),
      ]
      open.set(signal, (batch = next))
    }
    batch[1].set(request.key, request)
    return batch[2].then((results) => results.get(request.key) ?? null)
  }

  Object.defineProperty(provider, EARLY_MISSING_HOOK, {
    value: ((signal, listener) => {
      if (listener) earlyListeners.set(signal, listener)
      else earlyListeners.delete(signal)
    }) satisfies EarlyMissingHook,
  })

  Object.defineProperty(provider, SLUG_PRECOMPUTE_HOOK, {
    value: ((signal, target) => {
      if (typeof target === 'number' && Number.isFinite(target) && target > 0) {
        slugTargets.set(signal, target)
      } else {
        slugTargets.delete(signal)
      }
    }) satisfies SlugPrecomputeHook,
  })

  const dispose = (): void => {
    prewarmed?.dispose()
    prewarmed = null
  }

  return {
    provider,
    clear() {
      epoch++
      cache.clear()
      dispose()
    },
    retain(keys) {
      const live = new Set(keys)
      let evicted = false
      for (const key of cache.keys()) {
        if (!live.has(key)) {
          cache.delete(key)
          evicted = true
        }
      }
      if (!evicted || !cache.size) return
      const slugMap = (
        globalThis as Record<symbol, WeakMap<object, PrecomputedSlugBands> | undefined>
      )[PRECOMPUTED_SLUG_MAP]
      const kept = new Map<ArrayBufferLike, number>()
      const isSlice = (v: ArrayBufferView): boolean =>
        v.byteLength > 0 && v.byteLength < v.buffer.byteLength
      const tally = (v: ArrayBufferView): void => {
        if (isSlice(v)) kept.set(v.buffer, (kept.get(v.buffer) ?? 0) + v.byteLength)
      }
      for (const o of cache.values()) {
        if (!o) continue
        if (o.quadratics instanceof Float32Array) tally(o.quadratics)
        const b = slugMap?.get(o)
        if (b) {
          tally(b[1])
          tally(b[2])
        }
      }
      const pin = (v: ArrayBufferView): boolean =>
        isSlice(v) &&
        v.buffer.byteLength >= 4096 &&
        (kept.get(v.buffer) ?? 0) * 2 < v.buffer.byteLength
      for (const [key, o] of cache) {
        if (!o) continue
        const q = o.quadratics
        const qc = q instanceof Float32Array && pin(q)
        const b = slugMap?.get(o)
        const cc = Boolean(b && pin(b[1]))
        const rc = Boolean(b && pin(b[2]))
        if (!qc && !cc && !rc) continue
        const next = qc ? { ...o, quadratics: q.slice() } : o
        if (qc) cache.set(key, next)
        if (b) {
          if (qc) slugMap!.delete(o)
          let nb = b
          if (cc || rc) {
            const copy = [...b] as [
              (typeof b)[0],
              Float32Array,
              Uint32Array,
              (typeof b)[3],
              (typeof b)[4],
              (typeof b)[5],
              (typeof b)[6],
              (typeof b)[7],
              (typeof b)[8],
            ]
            if (cc) copy[1] = b[1].slice()
            if (rc) copy[2] = b[2].slice()
            nb = copy
          }
          slugMap!.set(next, nb)
        }
      }
    },
    dispose,
  }
}
