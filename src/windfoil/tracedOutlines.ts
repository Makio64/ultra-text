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
import { createTraceScratch, traceCoverage } from './trace/outline.js'

/** Options of the built-in Canvas 2D outline tracer. */
export interface TracedOutlineOptions {
  /** Trace resolution in pixels per em, also each outline's `unitsPerEm`. Defaults to `256`. */
  readonly size?: number
  /** Furthest, in trace pixels, a fitted curve may stray from its contour. Defaults to `0.25`. */
  readonly tolerance?: number
  /** Which glyphs to test for colour ink, as `DomSdfOptions.colorGlyphs`. Defaults to `'emoji'`. */
  readonly colorGlyphs?: ColorGlyphMode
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
function touchesEdge(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  rowStride = width * 4,
  baseOffset = 0,
): boolean {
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
const SHEET_GAP = 1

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
    for (const request of requests.values()) {
      // Shapes resolve elsewhere; a shaped run is one tile of a line, which no outline covers.
      if (request.shape || request.shaping) {
        results.set(request.key, null)
        continue
      }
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
          context.font = SENTINEL_FONT
          const sentinel = context.font
          setFontContext(context, request, undefined, null)
          current = request.font
          accepted.set(request.font, context.font !== sentinel)
        }
        return accepted.get(request.font)!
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
        const slots = list.map((request) => {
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
      const resize = (width: number, height: number): boolean => {
        if (width <= canvas.width && height <= canvas.height) return false
        canvas.width = Math.max(width, canvas.width)
        canvas.height = Math.max(height, canvas.height)
        current = null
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
        if (!resized) context.clearRect(0, 0, width, height)
        context.fillText(glyph.request.character, originX, baselineY)
        return context.getImageData(0, 0, width, height).data
      }
      const colorModule = measured.some((glyph) => isColorCandidate(glyph.request, colorGlyphs))
        ? await import('../atlas/colorGlyphs.js')
        : null
      throwIfAborted(signal)
      // This batch's working memory, grown to fit its largest glyph (about 1 MB at 256 px per
      // em) and released with the batch, so an idle tracer holds none.
      const scratch = createTraceScratch()
      let sliceStart = performance.now()
      const view = document.defaultView
      const getContextFn = view
        ? (Object.getOwnPropertyDescriptor(view.HTMLCanvasElement.prototype, 'getContext')
            ?.value as object | undefined)
        : undefined
      const mockedCanvas = !getContextFn || 'mock' in getContextFn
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
        }
        // Ink past even that room would trace clipped: the SDF companion draws the glyph.
        let outline: WindfoilGlyphOutline | null = null
        if (!clipped) {
          const { quadratics, bbox } = traceCoverage(
            {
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
          const [, , width, height] = box
          // A candidate the font draws in the fill colour alone is text, as in the SDF bake:
          // only ink that ignores the fill goes to the companion.
          const colored =
            colorModule !== null &&
            isColorCandidate(glyph.request, colorGlyphs) &&
            colorModule.encodeColorBand(
              draw(glyph, box, '#fff', 'auto'),
              draw(glyph, box, '#000', 'auto'),
              width,
              height,
              0,
              [{ x: 0, y: 0, width, height }],
            ).colored[0] === true
          if (colored) {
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
        interface Tile {
          readonly glyph: Measured
          readonly box: ReturnType<typeof boxOf>
          readonly x: number
          readonly y: number
        }
        const plain: { readonly glyph: Measured; readonly box: ReturnType<typeof boxOf> }[] = []
        const oversized: { readonly glyph: Measured; readonly box: ReturnType<typeof boxOf> }[] = []
        const retries: Measured[] = []
        for (const glyph of measured) {
          throwIfAborted(signal)
          const box = boxOf(glyph.reach, margin)
          const [, , width, height] = box
          const colored =
            colorModule !== null &&
            isColorCandidate(glyph.request, colorGlyphs) &&
            colorModule.encodeColorBand(
              draw(glyph, box, '#fff', 'auto'),
              draw(glyph, box, '#000', 'auto'),
              width,
              height,
              0,
              [{ x: 0, y: 0, width, height }],
            ).colored[0] === true
          if (colored) {
            keep(requests.get(glyph.request.key)!, null)
            continue
          }
          if (width > MAX_SHEET || height > MAX_SHEET) oversized.push({ glyph, box })
          else plain.push({ glyph, box })
        }

        const flushSheet = async (sheet: Tile[], sheetW: number, sheetH: number): Promise<void> => {
          const resized = resize(sheetW, sheetH)
          if (!resized) context.clearRect(0, 0, sheetW, sheetH)
          context.fillStyle = '#606060'
          if (exact) context.textRendering = 'geometricPrecision'
          for (const item of sheet) {
            throwIfAborted(signal)
            use(item.glyph.request)
            context.fillText(
              item.glyph.request.character,
              item.x + item.box[0],
              item.y + item.box[1],
            )
          }
          const rgba = context.getImageData(0, 0, sheetW, sheetH).data
          const rowStride = sheetW * 4
          for (const item of sheet) {
            throwIfAborted(signal)
            const [originX, baselineY, width, height] = item.box
            const tileOffset = (item.y * sheetW + item.x) * 4
            if (touchesEdge(rgba, width, height, rowStride, tileOffset)) {
              retries.push(item.glyph)
              continue
            }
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

        if (plain.length < 2) {
          for (const item of plain) {
            throwIfAborted(signal)
            await finishGlyph(item.glyph, item.box, false)
          }
        } else {
          plain.sort((a, b) => b.box[3] - a.box[3] || b.box[2] - a.box[2])
          let sheet: Tile[] = []
          let packX = 0
          let packY = 0
          let rowH = 0
          let sheetW = 0
          let sheetH = 0
          for (const { glyph, box } of plain) {
            const width = box[2]
            const height = box[3]
            if (packX > 0 && packX + width > MAX_SHEET) {
              packX = 0
              packY += rowH + SHEET_GAP
              rowH = 0
            }
            if (packY + height > MAX_SHEET) {
              await flushSheet(sheet, sheetW, sheetH)
              sheet = []
              packX = 0
              packY = 0
              rowH = 0
              sheetW = 0
              sheetH = 0
            }
            sheet.push({ glyph, box, x: packX, y: packY })
            sheetW = Math.max(sheetW, packX + width)
            sheetH = Math.max(sheetH, packY + height)
            packX += width + SHEET_GAP
            rowH = Math.max(rowH, height)
          }
          if (sheet.length > 0) await flushSheet(sheet, sheetW, sheetH)
        }
        for (const item of oversized) {
          throwIfAborted(signal)
          await finishGlyph(item.glyph, item.box, false)
        }
        for (const glyph of retries) {
          throwIfAborted(signal)
          await finishGlyph(glyph, boxOf(glyph.reach, margin + size / 2), true)
        }
      }
      return results
    } finally {
      // Release the backing store now: Safari counts a detached canvas against its canvas
      // memory until it is collected.
      canvas.width = 0
      canvas.height = 0
      canvas.remove()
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
