import type {
  ColorGlyphMode,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
  RasterColorBand,
} from '../types.js'
import type * as BrowserShapingModule from '../dom/browserShaping.js'
import { isEmojiCandidate, isEmojiGrapheme } from '../dom/clusters.js'
import type * as ColorGlyphsModule from './colorGlyphs.js'
import { registerDeferredColorBleed } from './gpuCommon.js'
import type * as ShapeRasterModule from './shapeRaster.js'
import {
  allFontsLoaded,
  createCanvas,
  createSharedMeasureContext,
  isColorCandidate,
  setFontContext,
  waitForFonts,
  type ShapingContext,
  turnedMetrics,
} from '../dom/fontCanvas.js'

export { createCanvas, isColorCandidate, setFontContext, waitForFonts }

/** Shared measured slot used by the lazy shape rasterizer. */
export interface MeasuredGlyph {
  readonly request: GlyphRequest
  readonly width: number
  readonly height: number
  readonly planeX0: number
  readonly planeY0: number
  readonly planeX1: number
  readonly planeY1: number
  readonly descent: number
  readonly advance: number
  readonly drawOffsetX: number
  boxHeight?: number | undefined
  /**
   * The ink box of a text glyph in plane units (x0, y0, x1, y1, y up from the baseline), from
   * the canvas's own metrics; absent where the slot is drawn whole.
   */
  ink?: readonly [number, number, number, number] | undefined
  x: number
  y: number
  flags?: number
}

/**
 * @internal The first atlas row of the monochrome shapes, when the raster holds any. They are
 * packed below the text so that a material can tell them from text by their place in the atlas.
 */
export interface ShapeRows {
  readonly shapeTop?: number
}

/**
 * @internal Where later text glyphs fit in an atlas without moving any slot: a shelf cursor
 * over its text rows, which end at `bottom`, the first row of its shapes or colour band (or its
 * height). Every slot that reaches row `y` or below ends left of `x`; below `y + rowHeight`
 * the text rows are free.
 */
export interface AppendCursor {
  readonly width: number
  readonly height: number
  readonly bakeSize: number
  readonly pxRange: number
  readonly colorGlyphs: ColorGlyphMode
  readonly trimSideBearings: boolean
  readonly bottom: number
  readonly x: number
  readonly y: number
  readonly rowHeight: number
  readonly band?: {
    readonly top: number
    readonly bottom: number
    readonly x: number
    readonly y: number
    readonly rowHeight: number
  }
}

/**
 * @internal The cursors of the rasters built with `appendable`, keyed by their glyph map, which
 * every `SdfAtlas` built from the raster shares. A few numbers each: no canvas is kept.
 */
export const appendCursors = new WeakMap<ReadonlyMap<string, GlyphSlot>, AppendCursor>()

export interface RasterRgbaSlices {
  readonly top: Uint8ClampedArray
  readonly bottom: Uint8ClampedArray
}

const rasterRgbaCache = new WeakMap<HTMLCanvasElement, Uint8ClampedArray | RasterRgbaSlices>()

/** @internal Consumes and returns split top/bottom RGBA slices cached during rasterization. */
export function takeRasterSlices(canvas: HTMLCanvasElement): RasterRgbaSlices | undefined {
  const cached = rasterRgbaCache.get(canvas)
  if (!cached || cached instanceof Uint8ClampedArray) return undefined
  rasterRgbaCache.delete(canvas)
  return cached
}

/** @internal Consumes and returns any full-canvas RGBA buffer cached during rasterization. */
export function takeRasterRgba(canvas: HTMLCanvasElement): Uint8ClampedArray | undefined {
  const cached = rasterRgbaCache.get(canvas)
  if (cached === undefined) return undefined
  rasterRgbaCache.delete(canvas)
  if (cached instanceof Uint8ClampedArray) return cached
  const full = new Uint8ClampedArray(cached.top.length + cached.bottom.length)
  full.set(cached.top)
  full.set(cached.bottom, cached.top.length)
  return full
}

interface PackedGlyphs {
  width: number
  height: number
}

export interface RasterizeOptions {
  /** @internal Only for retained atlases sampled without mipmaps, whose alignment changes on repacking. */
  trimSideBearings?: boolean
  /** Colour-glyph detection; defaults to 'emoji'. */
  colorGlyphs?: ColorGlyphMode
  /** Canvas font raster size in pixels; must be at least `16`. Defaults to `96`. */
  bakeSize?: number
  /**
   * Retry overflowing atlases at a smaller bake size, down to 16px. Defaults to `false`, or to
   * `true` when a request has `shaping`. Fitting atlases keep their requested resolution.
   */
  adaptiveBakeSize?: boolean
  /**
   * Glyph slot padding in texels; must be at least `2`. Defaults to `12`. The
   * padding doubles as the SDF pixel range (`RasterAtlas.pxRange`).
   */
  padding?: number
  /**
   * Maximum atlas dimension in texels; must be an integer of at least `64`.
   * Defaults to `2048`. Glyphs that cannot pack reject instead of dropping. Text, monochrome
   * shapes and colour glyphs take rows of their own, one kind below the other.
   */
  maxAtlasSize?: number
  /** Aborts the rasterization between font waits and glyph draws. */
  signal?: AbortSignal
  /**
   * An atlas built earlier for the same fonts, with this `bakeSize` and `padding`
   * (`pxRange`): a colour candidate whose slot there already carries `GlyphSlot.color` keeps
   * that classification, instead of being drawn twice on a scratch canvas and read back.
   * Bitmap SVG shapes and glyphs it lacks are classified as usual, and every glyph is still
   * measured, packed and drawn: only the classification is reused. Omit it after a webfont
   * swap. `DomSdf` passes its retained atlas when a capture's new glyphs rebuild it in full.
   */
  previousAtlas?: Pick<RasterAtlas, 'glyphs' | 'bakeSize' | 'pxRange'> | undefined
  /**
   * @internal Set by `DomSdf` for its own SDF atlases. The raster then records its
   * `AppendCursor` in `appendCursors`, so that `appendAtlas.ts` can draw later text glyphs
   * into the live texture. `'headroom'` also leaves free text rows for them, within
   * `maxAtlasSize`: a tallest text slot, or a quarter of the text rows when more, between
   * the text and the shapes and colour band, which therefore keep their rows across appends,
   * in an atlas at least two of its widest text glyphs wide. DomSdf asks for it once an
   * instance has gained glyphs; a capture that never gains any stays tight.
   */
  appendable?: boolean | 'headroom' | undefined
  /**
   * @internal Set by `DomSdf` when only a WebGPU atlas uploads the raster. Without colour
   * candidates, which are read back, the bake canvas is then GPU-backed (no
   * `willReadFrequently`): its first draw on a page skips the software canvas's set-up, 7 to
   * 12 ms on an M3 Max, and the atlas copies it on the GPU. Reading such a canvas back takes
   * hundreds of milliseconds, which only the CPU fallback of a failed GPU build pays.
   */
  gpuUpload?: boolean | undefined
  /**
   * @internal Defer CPU BFS colour-band dilation so WebGPU callers can run GPU colour-band bleed.
   */
  deferColorBleed?: boolean | undefined
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw signal.reason ?? new DOMException('The atlas build was aborted', 'AbortError')
  }
}

function align4(value: number): number {
  return Math.max(4, Math.ceil(value / 4) * 4)
}

/** @internal Measures one text glyph's slot; `appendAtlas.ts` shares it with the cold build. */
export function measureGlyph(
  context: CanvasRenderingContext2D,
  request: GlyphRequest,
  padding: number,
  shaping: ShapingContext | undefined,
  candidate = false,
  lastFont: GlyphRequest['font'] | null = null,
  skipEmojiCheck = false,
  trimSideBearings = false,
): MeasuredGlyph {
  if (lastFont !== request.font || shaping) setFontContext(context, request, shaping, lastFont)
  const metrics = turnedMetrics(context.measureText(request.character), request.rotation)
  const slice = request.shaping?.slice
  const from = slice?.[0] ?? 0
  const to = slice?.[1] ?? 1
  const advance = metrics.width * (to - from)
  const inkBounds =
    request.shaping !== undefined ||
    request.rotation !== undefined ||
    candidate ||
    (!skipEmojiCheck && isEmojiCandidate(request.character))
  const al = metrics.actualBoundingBoxLeft
  const ar = metrics.actualBoundingBoxRight
  // Plain glyphs need the ink and its SDF padding. Side bearings affect layout through advance.
  const hasActualX = trimSideBearings && !inkBounds && Number.isFinite(al + ar) && al + ar > 0
  const left = hasActualX ? al : from === 0 ? Math.max(0, al || 0) : 0
  const right = hasActualX
    ? ar
    : slice
      ? advance + (to === 1 ? Math.max(0, (ar || 0) - metrics.width) : 0)
      : Math.max(metrics.width, ar || 0)
  const ascent = Math.max(1, metrics.fontBoundingBoxAscent || metrics.actualBoundingBoxAscent)
  const descent = Math.max(1, metrics.fontBoundingBoxDescent || metrics.actualBoundingBoxDescent)
  // A canvas draws text on a whole pixel row and, across, on a quarter pixel at best, whatever
  // origin it is given. The slot's origin is therefore a whole pixel: ink left of the origin
  // or taller than the font box was otherwise baked up to half a texel off, and the tiles of
  // a sliced run a quarter texel off each other.
  const drawOffsetX = metrics.width * from
  const planeX0 = -Math.ceil(left + padding - drawOffsetX) - drawOffsetX
  const planeX1 = right + padding
  const aa = metrics.actualBoundingBoxAscent
  const ad = metrics.actualBoundingBoxDescent
  const hasActualY = !inkBounds && Number.isFinite(aa + ad) && aa + ad >= 0
  const boxY0 = -Math.max(descent, inkBounds ? ad : 0) - padding
  const boxY1 = Math.ceil(Math.max(ascent, inkBounds ? aa : 0) + padding)
  const planeY0 = hasActualY ? Math.floor(-ad - padding) : boxY0
  const planeY1 = hasActualY ? Math.ceil(aa + padding) : boxY1
  // Only whole, plain text glyphs trim their quads: a tile of a shaped line is clipped to its
  // slice, and colour candidates are bitmaps whose ink the metrics need not bound.
  return {
    request,
    width: Math.max(2, Math.ceil(planeX1 - planeX0) + 2),
    height: Math.max(2, Math.ceil(planeY1 - planeY0) + 2),
    planeX0,
    planeY0,
    planeX1,
    planeY1,
    descent,
    advance,
    drawOffsetX,
    x: 0,
    y: 0,
    flags: candidate ? 4 : 0,
    boxHeight: hasActualY ? Math.max(2, Math.ceil(boxY1 - boxY0) + 2) : undefined,
    ink:
      !inkBounds && !slice && Number.isFinite(al + ad + ar + aa) ? [-al, -ad, ar, aa] : undefined,
  }
}

/**
 * @internal The slot of a glyph drawn at (glyph.x, glyph.y) of a `width`×`height` atlas. The
 * full build and an append patch both take their slots from here, so they cannot drift apart.
 * A `banded` glyph is a colour candidate in the band; an `uncoloured` one a candidate that
 * classified as text.
 */
export function slotOf(
  glyph: MeasuredGlyph,
  padding: number,
  bakeSize: number,
  width: number,
  height: number,
  banded: boolean,
  uncoloured: boolean,
  color?: boolean,
): GlyphSlot {
  // The sampled window must follow the drawn plane box, not the shelf slot:
  // the slot is `ceil(extent) + 2` texels wide and the glyph origin above is
  // offset by one, so the plane spans texels 1 .. 1 + extent. Both bounds move
  // inward by half a texel so bilinear filtering cannot reach a neighbour.
  const slice = glyph.request.shaping?.slice
  const planeX0 = glyph.planeX0 + (slice && slice[0] > 0 ? -glyph.planeX0 : 0.5)
  const planeY0 = glyph.planeY0 + 0.5
  const planeX1 = glyph.planeX1 - (slice && slice[1] < 1 ? glyph.planeX1 - glyph.advance : 0.5)
  const planeY1 = glyph.planeY1 - 0.5
  const baseU = glyph.x + 1 - glyph.planeX0
  const baseV = glyph.y + 1 + glyph.planeY1
  const invW = 1 / width
  const invH = 1 / height
  const ink = banded ? undefined : glyph.ink
  let support: GlyphSlot['support']
  if (ink) {
    const reach = padding / 2 + 0.75 + 0.006 * bakeSize
    const sx0 = Math.max(planeX0, ink[0] - reach)
    const sy0 = Math.max(planeY0, ink[1] - reach)
    const sx1 = Math.min(planeX1, ink[2] + reach)
    const sy1 = Math.min(planeY1, ink[3] + reach)
    if (sx1 > sx0 && sy1 > sy0) {
      support = {
        u0: (baseU + sx0) * invW,
        v0: (baseV - sy1) * invH,
        u1: (baseU + sx1) * invW,
        v1: (baseV - sy0) * invH,
      }
    }
  }
  const slot: GlyphSlot = {
    key: glyph.request.key,
    character: glyph.request.character,
    fontKey: glyph.request.font.key,
    u0: (baseU + planeX0) * invW,
    v0: (baseV - planeY1) * invH,
    u1: (baseU + planeX1) * invW,
    v1: (baseV - planeY0) * invH,
    planeX0,
    planeY0,
    planeX1,
    planeY1,
    descent: glyph.descent,
    advance: glyph.advance,
  }
  if (color !== undefined) (slot as { color?: boolean }).color = color
  else if (uncoloured) (slot as { color?: boolean }).color = false
  if (support) (slot as { support?: GlyphSlot['support'] }).support = support
  return slot
}

/**
 * @internal Draws glyphs into their slots of one canvas, by the rules of the full build and of
 * an append patch alike. `reset()` forgets the context state cached here: call it whenever
 * the canvas is resized, which resets that state.
 */
export function glyphPainter(
  context: CanvasRenderingContext2D,
  shaping: ShapingContext | undefined,
  signal: AbortSignal | undefined,
  drawShape?: (glyph: MeasuredGlyph) => void,
): {
  draw(glyph: MeasuredGlyph, text: boolean, fill?: string, offsetY?: number): void
  reset(): void
} {
  // A text mask must be the outline itself on every platform. The bake canvas has font
  // smoothing off; where the engine has the property, text also asks for exact geometry,
  // and it takes a mid grey fill, the neutral middle of a rasterizer's contrast table.
  // Colour glyphs keep the default rendering and the fills their classification compares;
  // shapes are paths, which none of this affects.
  const exactText = 'textRendering' in context
  let lastFont: GlyphRequest['font'] | null = null
  let lastFill = ''
  let lastTextRendering = ''
  return {
    reset() {
      lastFont = null
      lastFill = ''
      lastTextRendering = ''
    },
    draw(glyph, text, fill = '#fff', offsetY = 0) {
      if (signal?.aborted) throwIfAborted(signal)
      const targetFill = text ? '#606060' : fill
      if (lastFill !== targetFill) {
        context.fillStyle = targetFill
        lastFill = targetFill
      }
      if (glyph.request.shape) {
        drawShape!(glyph)
        lastFill = ''
        return
      }
      if (lastFont !== glyph.request.font || shaping) {
        lastFont = setFontContext(context, glyph.request, shaping, lastFont)
      }
      if (exactText) {
        const targetRendering = text ? 'geometricPrecision' : 'auto'
        if (lastTextRendering !== targetRendering) {
          context.textRendering = targetRendering
          lastTextRendering = targetRendering
        }
      }
      const gy = glyph.y + offsetY
      const originX = glyph.x - glyph.planeX0 + 1
      const baselineY = gy + glyph.planeY1 + 1
      if (glyph.request.shaping?.slice) {
        context.save()
        context.beginPath()
        context.rect(
          glyph.x + 1,
          gy + 1,
          glyph.planeX1 - glyph.planeX0,
          glyph.planeY1 - glyph.planeY0,
        )
        context.clip()
        context.fillText(glyph.request.character, originX - glyph.drawOffsetX, baselineY)
        context.restore()
      } else if (glyph.request.rotation) {
        context.save()
        context.translate(originX, baselineY)
        context.rotate((glyph.request.rotation * Math.PI) / 180)
        context.fillText(glyph.request.character, 0, 0)
        context.restore()
      } else context.fillText(glyph.request.character, originX, baselineY)
    },
  }
}

function rowCursor(
  rows: readonly MeasuredGlyph[],
  startY: number,
  limit: number,
): { x: number; y: number; rowHeight: number } {
  let x = 0
  let y = startY
  let rowHeight = 0
  for (const glyph of rows) if (glyph.y > y && glyph.y + glyph.height <= limit) y = glyph.y
  for (const glyph of rows) {
    const reach = glyph.y + glyph.height - y
    if (reach > 0) {
      if (glyph.x + glyph.width > x) x = glyph.x + glyph.width
      if (reach > rowHeight) rowHeight = reach
    }
  }
  return { x, y, rowHeight }
}

function groupByFont<T>(items: readonly T[], keyOf: (item: T) => string | null): readonly T[] {
  let single: string | null = null
  let multi = false
  for (const item of items) {
    const k = keyOf(item)
    if (k === null) continue
    if (single === null) single = k
    else if (single !== k) {
      multi = true
      break
    }
  }
  if (!multi) return items
  const byFont = new Map<string, T[]>()
  const out: T[] = []
  for (const item of items) {
    const k = keyOf(item)
    if (k === null) out.push(item)
    else {
      let group = byFont.get(k)
      if (!group) byFont.set(k, (group = []))
      group.push(item)
    }
  }
  for (const group of byFont.values()) out.push(...group)
  return out
}

/** The first row of a non-empty run of packed glyphs. */
function topOf(rows: readonly MeasuredGlyph[]): number {
  return rows.reduce((top, glyph) => (glyph.y < top ? glyph.y : top), rows[0]!.y)
}

let lastOverflowWidth = Infinity

const groupBox: PackedGlyphs = { width: 0, height: 0 }
const trialBox: PackedGlyphs = { width: 0, height: 0 }
let packTestedEpoch = 0
let packTestedMarks = new Int32Array(1024)
let colorGlyphsModule: typeof ColorGlyphsModule | undefined

/** @internal Preload and compile the optional colour-glyph WASM module. */
export async function prewarmColorGlyphs(): Promise<void> {
  ;(colorGlyphsModule ??= await import('./colorGlyphs.js')).prewarmColorGlyphsWasm()
}

function packShelvesInto(
  glyphs: MeasuredGlyph[],
  width: number,
  maxSize: number,
  out: PackedGlyphs,
): boolean {
  let x = 0
  let y = 0
  let rowHeight = 0
  let usedWidth = 0

  for (const glyph of glyphs) {
    const gw = glyph.width
    const gh = glyph.height
    if (gw > width) {
      if (gw < lastOverflowWidth) lastOverflowWidth = gw
      return false
    }
    if (gh > maxSize) return false
    if (x + gw > width) {
      if (x + gw < lastOverflowWidth) lastOverflowWidth = x + gw
      x = 0
      y += rowHeight
      rowHeight = 0
    }
    if (y + gh > maxSize) return false
    glyph.x = x
    glyph.y = y
    x += gw
    if (gh > rowHeight) rowHeight = gh
    if (x > usedWidth) usedWidth = x
  }

  out.width = align4(usedWidth)
  out.height = align4(y + rowHeight)
  return true
}

/** @internal Row-major shelf packing; also lays out the colour candidates of an append. */
export function packShelves(
  glyphs: MeasuredGlyph[],
  width: number,
  maxSize: number,
): { width: number; height: number } | null {
  const out = { width: 0, height: 0 }
  return packShelvesInto(glyphs, width, maxSize, out) ? out : null
}

interface PackingGroup {
  readonly glyphs: MeasuredGlyph[]
  readonly prefixWidths: Float64Array | null
  readonly area: number
  readonly sumW: number
}

const DIRECT_SHELF_LIMIT = 24

function preparePackingGroup(glyphs: MeasuredGlyph[]): PackingGroup {
  const first = glyphs[0]!
  const last = glyphs[glyphs.length - 1]!
  // Equal endpoints in height-then-width order imply a uniform grid.
  if (first.width === last.width && first.height === last.height) {
    return {
      glyphs,
      prefixWidths: null,
      area: first.width * first.height * glyphs.length,
      sumW: first.width * glyphs.length,
    }
  }
  // Direct shelf scans cost less than setting up row searches for short runs.
  const prefixWidths =
    glyphs.length > DIRECT_SHELF_LIMIT ? new Float64Array(glyphs.length + 1) : null
  let area = 0
  let sumW = 0
  for (let i = 0; i < glyphs.length; i++) {
    const g = glyphs[i]!
    if (prefixWidths) prefixWidths[i + 1] = prefixWidths[i]! + g.width
    sumW += g.width
    area += g.width * g.height
  }
  return { glyphs, prefixWidths, area, sumW }
}

/** Measures greedy shelves from their row ends. Groups are sorted tallest first. */
function measureShelves(
  group: PackingGroup,
  width: number,
  limit: number,
  out: PackedGlyphs,
): boolean {
  const { glyphs, prefixWidths } = group
  const count = glyphs.length
  if (!prefixWidths) {
    if (count <= DIRECT_SHELF_LIMIT) return packShelvesInto(glyphs, width, limit, out)
    const { width: gw, height: gh } = glyphs[0]!
    if (gw > width) {
      if (gw < lastOverflowWidth) lastOverflowWidth = gw
      return false
    }
    if (gh > limit) return false
    const columns = Math.floor(width / gw)
    if (count > columns) {
      const nextW = (columns + 1) * gw
      if (nextW < lastOverflowWidth) lastOverflowWidth = nextW
    }
    const height = Math.ceil(count / columns) * gh
    if (height > limit) return false
    out.width = align4((count < columns ? count : columns) * gw)
    out.height = align4(height)
    return true
  }

  let usedWidth = 0
  let height = 0
  for (let start = 0; start < count;) {
    const first = glyphs[start]!
    if (first.width > width) {
      if (first.width < lastOverflowWidth) lastOverflowWidth = first.width
      return false
    }
    height += first.height
    if (height > limit) return false
    const target = prefixWidths[start]! + width
    let lo = start + 1
    let hi = count
    while (lo < hi) {
      const mid = lo + ((hi - lo + 1) >>> 1)
      if (prefixWidths[mid]! <= target) lo = mid
      else hi = mid - 1
    }
    const used = prefixWidths[lo]! - prefixWidths[start]!
    if (used > usedWidth) usedWidth = used
    if (lo < count) {
      const nextWidth = glyphs[lo]!.width
      const overflow = nextWidth > width ? nextWidth : used + nextWidth
      if (overflow < lastOverflowWidth) lastOverflowWidth = overflow
    }
    start = lo
  }
  out.width = align4(usedWidth)
  out.height = align4(height)
  return true
}

// Consecutive x, y and width values let one overlap-safe copy move a run of skyline nodes.
let skylineNodes = new Int32Array(256 * 3)

function recordSkylineOverflow(width: number, maxSize: number, wasteBudget: number): false {
  const overflow = width + Math.ceil(-wasteBudget / maxSize)
  if (overflow < lastOverflowWidth) lastOverflowWidth = overflow
  return false
}

/** Bottom-left skyline packing fills the vertical gaps that fixed-height shelves leave behind. */
function packSkyline(
  { glyphs, area }: PackingGroup,
  width: number,
  maxSize: number,
  place: boolean,
  out: PackedGlyphs,
): boolean {
  const needed = (glyphs.length + 2) * 3
  if (skylineNodes.length < needed) skylineNodes = new Int32Array(needed)
  const nodes = skylineNodes
  let skylineEnd = 0
  let usedWidth = 0
  let usedHeight = glyphs[0]!.height

  const minH = glyphs[glyphs.length - 1]!.height
  let wasteBudget = width * maxSize - area
  if (wasteBudget < 0) return recordSkylineOverflow(width, maxSize, wasteBudget)

  if (usedHeight > maxSize) return false
  // Before the first wrap the unused tail is the only position at y=0.
  // Build that row directly, merging equal heights just as the skyline search does.
  let glyphIndex = 0
  for (; glyphIndex < glyphs.length; glyphIndex++) {
    const glyph = glyphs[glyphIndex]!
    const gw = glyph.width
    const gh = glyph.height
    if (usedWidth + gw > width) break
    if (gh > maxSize - minH && (wasteBudget -= gw * (maxSize - gh)) < 0)
      return recordSkylineOverflow(width, maxSize, wasteBudget)
    if (place) {
      glyph.x = usedWidth
      glyph.y = 0
    }
    if (skylineEnd && nodes[skylineEnd - 2] === gh)
      nodes[skylineEnd - 1] = nodes[skylineEnd - 1]! + gw
    else {
      nodes[skylineEnd] = usedWidth
      nodes[skylineEnd + 1] = gh
      nodes[skylineEnd + 2] = gw
      skylineEnd += 3
    }
    usedWidth += gw
  }
  if (usedWidth < width) {
    nodes[skylineEnd] = usedWidth
    nodes[skylineEnd + 1] = 0
    nodes[skylineEnd + 2] = width - usedWidth
    skylineEnd += 3
  }
  let skyMinY = usedWidth < width ? 0 : nodes[skylineEnd - 2]!

  for (; glyphIndex < glyphs.length; glyphIndex++) {
    const glyph = glyphs[glyphIndex]!
    const gw = glyph.width
    const gh = glyph.height
    let bestIndex = -1
    let bestBottom = Infinity
    let bestWaste = Infinity
    const tail = skylineEnd - 3
    const tailY = nodes[tail + 1]!
    let maxAllowedY = nodes[tail + 2]! >= gw ? Math.min(tailY, maxSize - gh) : maxSize - gh
    let scannedAll = true
    let minSeenY = Infinity

    for (let index = 0; index < skylineEnd; index += 3) {
      const firstY = nodes[index + 1]!
      if (firstY < minSeenY) minSeenY = firstY
      if (firstY > maxAllowedY) continue
      const x = nodes[index]!
      if (x + gw > width) {
        if (x + gw < lastOverflowWidth) lastOverflowWidth = x + gw
        scannedAll = false
        break
      }

      let remaining = gw - nodes[index + 2]!
      let y = firstY
      let waste = 0
      if (remaining > 0) {
        let coveredArea = nodes[index + 2]! * firstY
        for (let cursor = index + 3; ; cursor += 3) {
          const nodeY = nodes[cursor + 1]!
          if (nodeY > maxAllowedY) {
            index = cursor
            remaining = 1
            scannedAll = false
            break
          }
          if (nodeY > y) y = nodeY
          const nodeW = nodes[cursor + 2]!
          coveredArea += (remaining < nodeW ? remaining : nodeW) * nodeY
          if ((remaining -= nodeW) <= 0) break
        }
        if (remaining > 0) continue
        waste = y * gw - coveredArea
      }
      const bottom = y + gh
      if (bottom < bestBottom || waste < bestWaste) {
        bestIndex = index
        bestBottom = bottom
        bestWaste = waste
        maxAllowedY = waste === 0 ? y - 1 : y
        if (maxAllowedY < skyMinY) {
          scannedAll = false
          break
        }
      }
    }
    if (scannedAll && minSeenY > skyMinY) skyMinY = minSeenY
    if (maxAllowedY >= skyMinY && usedWidth + gw < lastOverflowWidth)
      lastOverflowWidth = usedWidth + gw

    if (
      bestIndex < 0 ||
      (wasteBudget -= bestWaste + (bestBottom > maxSize - minH ? gw * (maxSize - bestBottom) : 0)) <
        0
    )
      return bestIndex < 0 ? false : recordSkylineOverflow(width, maxSize, wasteBudget)
    const gx = nodes[bestIndex]!
    const right = gx + gw
    if (place) {
      glyph.x = gx
      glyph.y = bestBottom - gh
    }
    let cursor = bestIndex
    while (cursor < skylineEnd && nodes[cursor]! + nodes[cursor + 2]! <= right) cursor += 3
    if (cursor < skylineEnd && nodes[cursor]! < right) {
      nodes[cursor + 2] = nodes[cursor]! + nodes[cursor + 2]! - right
      nodes[cursor] = right
    }
    let insertLength = 3
    if (bestIndex > 0 && nodes[bestIndex - 2] === bestBottom) {
      nodes[bestIndex - 1] = nodes[bestIndex - 1]! + gw
      insertLength = 0
      if (cursor < skylineEnd && nodes[cursor + 1] === bestBottom) {
        nodes[bestIndex - 1] = nodes[bestIndex - 1]! + nodes[cursor + 2]!
        cursor += 3
      }
    } else if (cursor < skylineEnd && nodes[cursor + 1] === bestBottom) {
      nodes[cursor] = gx
      nodes[cursor + 2] = nodes[cursor + 2]! + gw
      insertLength = 0
    }
    const delta = insertLength - (cursor - bestIndex)
    if (delta !== 0 && cursor < skylineEnd) nodes.copyWithin(cursor + delta, cursor, skylineEnd)
    skylineEnd += delta
    if (insertLength) {
      nodes[bestIndex] = gx
      nodes[bestIndex + 1] = bestBottom
      nodes[bestIndex + 2] = gw
    }

    if (right > usedWidth) usedWidth = right
    if (bestBottom > usedHeight) usedHeight = bestBottom
  }

  out.width = align4(usedWidth)
  out.height = align4(usedHeight)
  return true
}

/** Packs each group into rows of its own, one group below the other. */
function packGroups(
  groups: PackingGroup[],
  width: number,
  limit: number,
  skyline: boolean,
  out: PackedGlyphs,
  place = false,
): boolean {
  if (!groups.length) {
    out.width = 4
    out.height = 4
    return true
  }
  let packedWidth = 0
  let height = 0
  for (const group of groups) {
    const available = limit - height
    const ok = skyline
      ? packSkyline(group, width, available, place, groupBox)
      : place
        ? packShelvesInto(group.glyphs, width, available, groupBox)
        : measureShelves(group, width, available, groupBox)
    if (!ok || (groups.length > 1 && height + groupBox.height > limit)) return false
    if (place && height) for (const glyph of group.glyphs) glyph.y += height
    if (groupBox.width > packedWidth) packedWidth = groupBox.width
    height += groupBox.height
  }
  out.width = packedWidth
  out.height = height
  return true
}

function isBetterPacking(
  candidate: Pick<PackedGlyphs, 'width' | 'height'>,
  current: PackedGlyphs,
): boolean {
  return (
    (candidate.width * candidate.height - current.width * current.height ||
      Math.max(candidate.width, candidate.height) - Math.max(current.width, current.height) ||
      candidate.width - current.width) < 0
  )
}

function searchPackingCandidates(
  packing: PackingGroup[],
  groups: MeasuredGlyph[][],
  measuredCount: number,
  totalArea: number,
  minWidthLimit: number,
  heightLimit: number,
  packingLimit: number,
  minRequiredLimit: number,
  signal: AbortSignal | undefined,
): PackedGlyphs | null {
  const best: PackedGlyphs = { width: 0, height: 0 }
  let bestArea = Infinity
  let bestWidth = 0
  let bestLimit = 0
  let bestSkyline = false
  const minimumWidth = Math.min(
    packingLimit,
    align4(Math.max(minWidthLimit, Math.ceil(totalArea / heightLimit))),
  )
  // Skip skyline when every group has uniform heights so shelf packing is already tight.
  const varyH = groups.some((g) => g[0]!.height !== g[g.length - 1]!.height)
  let shelfBestWidth = minimumWidth
  const markLen = (packingLimit >>> 2) + 1
  if (packTestedMarks.length < markLen) packTestedMarks = new Int32Array(markLen)
  const shelfEpoch = ++packTestedEpoch
  const skyEpoch = ++packTestedEpoch

  const tryOne = (w: number, skyline: boolean): number => {
    if (signal?.aborted) throwIfAborted(signal)
    const cw = align4(w)
    if (cw < minimumWidth || cw > packingLimit) return -2
    const maxH = Math.min(heightLimit, Math.floor(bestArea / cw))
    if (
      maxH < minRequiredLimit ||
      align4(Math.max(minRequiredLimit, Math.ceil(totalArea / cw))) > maxH
    )
      return -2
    const slot = cw >>> 2
    const epoch = skyline ? skyEpoch : shelfEpoch
    if (packTestedMarks[slot] === epoch) return -1
    packTestedMarks[slot] = epoch
    lastOverflowWidth = Infinity
    if (
      packGroups(packing, cw, maxH, skyline, trialBox) &&
      (!best.width || isBetterPacking(trialBox, best))
    ) {
      best.width = trialBox.width
      best.height = trialBox.height
      bestWidth = cw
      bestLimit = maxH
      bestSkyline = skyline
      bestArea = trialBox.width * trialBox.height
      if (!skyline) shelfBestWidth = trialBox.width
    }
    return lastOverflowWidth
  }

  const tryWidthRange = (start: number, end: number, step: number, skyline: boolean): void => {
    const hi = Math.min(packingLimit, align4(end))
    for (let width = Math.max(minimumWidth, align4(start)); width <= hi;) {
      const ov = tryOne(width, skyline)
      if (ov === -2 || (ov === Infinity && !skyline)) break
      const nextW = ov > 0 && ov < Infinity ? align4(ov) : 0
      width = nextW > width + step ? nextW : width + step
    }
  }

  let maxGroupSumW = 0
  let maxGroupCount = 1
  for (const g of packing) {
    if (g.sumW > maxGroupSumW) {
      maxGroupSumW = g.sumW
      maxGroupCount = g.glyphs.length
    }
  }
  const avgW = maxGroupSumW / maxGroupCount
  const maxUsefulW = Math.min(packingLimit, align4(maxGroupSumW))
  const sqrtW = Math.ceil(Math.sqrt(totalArea))
  const needSky = (ratio = 1.075) =>
    varyH && !(best.width && (best.height <= minRequiredLimit || bestArea <= totalArea * ratio))
  const tryRow = (r: number, pad: number, skyline: boolean): boolean => {
    const base = Math.ceil(maxGroupSumW / r)
    if (base > packingLimit) return true
    if (base < minimumWidth) return false
    const w = Math.min(packingLimit, align4(base + (r > 1 ? Math.ceil(avgW * pad) : 0)))
    const ov = tryOne(w, skyline)
    if (ov > w && ov < Infinity && (!skyline || (needSky() && ov <= w + Math.max(24, avgW)))) {
      tryOne(ov, skyline)
    }
    return true
  }

  const small = measuredCount <= DIRECT_SHELF_LIMIT || packingLimit - minimumWidth <= 128
  if (small) {
    tryWidthRange(minimumWidth, maxUsefulW, 4, false)
  } else {
    tryOne(sqrtW, false)
    const minRows = Math.max(1, Math.ceil(maxGroupSumW / packingLimit))
    for (let r = minRows; r <= Math.min(maxGroupCount, Math.max(minRows + 7, 10)); r++) {
      if (!tryRow(r, 0.35, false)) break
    }
    if (!best.width) tryWidthRange(minimumWidth, packingLimit, 4, false)
  }
  if (needSky(small ? 1.075 : 1.06)) {
    const maxValidW = align4(
      Math.min(packingLimit, Math.floor(bestArea / minRequiredLimit), maxUsefulW),
    )
    if (small && (!best.width || maxValidW - minimumWidth <= 64)) {
      tryWidthRange(minimumWidth, maxValidW, 8, true)
    } else {
      const minR = Math.max(1, Math.ceil(maxGroupSumW / (small ? maxValidW : packingLimit)))
      for (let r = minR; r <= Math.min(maxGroupCount, minR + (small ? 3 : 2)); r++) {
        if (r > minR && !needSky()) break
        if (!tryRow(r, 0.2, true)) break
        if (!small && r === minR && needSky(1.06)) tryRow(r, 0.4, true)
        if (!needSky(1.06)) break
      }
      if (needSky()) tryOne(shelfBestWidth, true)
      if (needSky()) tryOne(sqrtW, true)
      if (needSky(1.12)) {
        tryOne(sqrtW * 0.8, true)
        tryOne(sqrtW * 1.2, true)
      }
    }
  }
  if (!best.width) return null
  // Reproduce the winning trial with its original height limit and tie order.
  packGroups(packing, bestWidth, bestLimit, bestSkyline, trialBox, true)
  return best
}

const PROBE_BAKE_SIZE = 32

function copyBandPair(
  dark: Uint8ClampedArray,
  light: Uint8ClampedArray,
  scratchWidth: number,
  black: Uint8ClampedArray,
  white: Uint8ClampedArray,
  dstWidth: number,
  band: readonly MeasuredGlyph[],
  scratchPos: Int32Array,
  bandTop: number,
): void {
  if (
    (dark.byteOffset & 3) === 0 &&
    (light.byteOffset & 3) === 0 &&
    (black.byteOffset & 3) === 0 &&
    (white.byteOffset & 3) === 0
  ) {
    const dark32 = new Uint32Array(dark.buffer, dark.byteOffset, dark.byteLength >>> 2)
    const light32 = new Uint32Array(light.buffer, light.byteOffset, light.byteLength >>> 2)
    const black32 = new Uint32Array(black.buffer, black.byteOffset, black.byteLength >>> 2)
    const white32 = new Uint32Array(white.buffer, white.byteOffset, white.byteLength >>> 2)
    for (let i = 0; i < band.length; i++) {
      const g = band[i]!
      const gw = g.width
      let sOff = scratchPos[i * 2 + 1]! * scratchWidth + scratchPos[i * 2]!
      let dOff = (g.y - bandTop) * dstWidth + g.x
      for (let r = 0; r < g.height; r++) {
        black32.set(dark32.subarray(sOff, sOff + gw), dOff)
        white32.set(light32.subarray(sOff, sOff + gw), dOff)
        sOff += scratchWidth
        dOff += dstWidth
      }
    }
    return
  }
  const srcStride = scratchWidth * 4
  const dstStride = dstWidth * 4
  for (let i = 0; i < band.length; i++) {
    const g = band[i]!
    const rowBytes = g.width * 4
    let sOff = scratchPos[i * 2 + 1]! * srcStride + scratchPos[i * 2]! * 4
    let dOff = (g.y - bandTop) * dstStride + g.x * 4
    for (let r = 0; r < g.height; r++) {
      black.set(dark.subarray(sOff, sOff + rowBytes), dOff)
      white.set(light.subarray(sOff, sOff + rowBytes), dOff)
      sOff += srcStride
      dOff += dstStride
    }
  }
}

function packProbeShelves(
  probeGlyphs: MeasuredGlyph[],
  packingLimit: number,
): { width: number; height: number } | null {
  if (!probeGlyphs.length) return null
  if (probeGlyphs.length <= 4) return packShelves(probeGlyphs, packingLimit, packingLimit)
  let maxW = 4
  let area = 0
  for (const g of probeGlyphs) {
    if (g.width > maxW) maxW = g.width
    area += g.width * g.height
  }
  if (maxW > packingLimit || area > packingLimit * packingLimit) {
    return packShelves(probeGlyphs, packingLimit, packingLimit)
  }
  const group = preparePackingGroup(probeGlyphs)
  const minRequired = align4(probeGlyphs[0]!.height)
  if (minRequired > packingLimit) return null
  const minimumWidth = Math.min(
    packingLimit,
    align4(Math.max(maxW, Math.ceil(area / packingLimit))),
  )
  let bestArea = Infinity
  let bestW = -1
  const bestOut: PackedGlyphs = { width: 0, height: 0 }
  const trial: PackedGlyphs = { width: 0, height: 0 }
  const markLen = (packingLimit >>> 2) + 1
  if (packTestedMarks.length < markLen) packTestedMarks = new Int32Array(markLen)
  const epoch = ++packTestedEpoch
  const tryRange = (start: number, end: number, step: number): void => {
    const lo = Math.max(minimumWidth, align4(start))
    const hi = Math.min(packingLimit, align4(end))
    for (let width = lo; width <= hi;) {
      const maxH = Math.min(packingLimit, Math.floor(bestArea / width))
      if (maxH < minRequired) break
      const minH = align4(Math.max(minRequired, Math.ceil(area / width)))
      if (minH > maxH) break
      const slot = width >>> 2
      if (packTestedMarks[slot] === epoch) {
        width += step
        continue
      }
      packTestedMarks[slot] = epoch
      lastOverflowWidth = Infinity
      if (
        measureShelves(group, width, maxH, trial) &&
        (bestW < 0 || isBetterPacking(trial, bestOut))
      ) {
        bestOut.width = trial.width
        bestOut.height = trial.height
        bestArea = trial.width * trial.height
        bestW = width
      }
      if (lastOverflowWidth === Infinity) break
      const nextW = align4(lastOverflowWidth)
      width = nextW > width + step ? nextW : width + step
    }
  }
  if (probeGlyphs.length <= 24 || packingLimit - minimumWidth <= 128) {
    tryRange(minimumWidth, packingLimit, 4)
  } else {
    const sqrtW = Math.ceil(Math.sqrt(area))
    tryRange(sqrtW, sqrtW, 4)
    const denseEnd = Math.min(packingLimit, Math.max(minimumWidth + 256, align4(sqrtW * 1.5)))
    tryRange(minimumWidth, denseEnd, 64)
    if (denseEnd < packingLimit) tryRange(denseEnd + 128, packingLimit, 256)
    if (bestW < 0) tryRange(minimumWidth, packingLimit, 4)
    else if (bestArea > area * 1.03) tryRange(bestW - 8, bestW + 8, 4)
  }
  return packShelves(probeGlyphs, bestW > 0 ? bestW : packingLimit, packingLimit)
}

function isMockedCanvas(document: Document): boolean {
  const view = document.defaultView
  const getContextFn = view
    ? (Object.getOwnPropertyDescriptor(view.HTMLCanvasElement.prototype, 'getContext')?.value as
        object | undefined)
    : undefined
  return !getContextFn || 'mock' in getContextFn
}

function scaleFont(font: GlyphRequest['font'], mul: number, div = 1): GlyphRequest['font'] {
  return {
    ...font,
    canvasFont: font.canvasFont.replace(
      /[\d.]+px/,
      (size) => `${(Number.parseFloat(size) * mul) / div}px`,
    ),
  }
}

function scaleProbeGlyphs(tested: readonly MeasuredGlyph[], probeScale: number): MeasuredGlyph[] {
  const scaledFonts = new Map<GlyphRequest['font'], GlyphRequest['font']>()
  return tested.map((glyph) => {
    let font = scaledFonts.get(glyph.request.font)
    if (!font) {
      font = scaleFont(glyph.request.font, probeScale)
      scaledFonts.set(glyph.request.font, font)
    }
    const planeX0 = Math.floor(glyph.planeX0 * probeScale) - 1
    const planeY0 = Math.floor(glyph.planeY0 * probeScale) - 1
    const planeX1 = Math.ceil(glyph.planeX1 * probeScale) + 1
    const planeY1 = Math.ceil(glyph.planeY1 * probeScale) + 1
    return {
      ...glyph,
      request: { ...glyph.request, font },
      width: Math.max(2, planeX1 - planeX0 + 2),
      height: Math.max(2, planeY1 - planeY0 + 2),
      planeX0,
      planeY0,
      planeX1,
      planeY1,
      descent: glyph.descent * probeScale,
      advance: glyph.advance * probeScale,
      drawOffsetX: glyph.drawOffsetX * probeScale,
    }
  })
}

type RasterPainter = ReturnType<typeof glyphPainter>
type InitCanvasFn = (
  readBack: boolean,
  onShape?: (g: MeasuredGlyph) => void,
  width?: number,
  height?: number,
) => readonly [HTMLCanvasElement, CanvasRenderingContext2D, RasterPainter]

function probeColorCandidates(
  tested: MeasuredGlyph[],
  measuredCount: number,
  bakeSize: number,
  packingLimit: number,
  mockedCanvas: boolean,
  willReadFrequently: boolean,
  initCanvas: InitCanvasFn,
  ensureMainCanvas: () => void,
  getMain: () => readonly [
    HTMLCanvasElement | null,
    CanvasRenderingContext2D | null,
    RasterPainter | undefined,
  ],
  colorGlyphs: typeof ColorGlyphsModule,
): {
  downscaleProbe: boolean
  scratch: { width: number; height: number } | null
  dark: Uint8ClampedArray | undefined
  light: Uint8ClampedArray | undefined
  bandCanvas: HTMLCanvasElement | null
  bandContext: CanvasRenderingContext2D | null
  bandPainter: RasterPainter | undefined
  testedPassed: number
} {
  const downscaleProbe =
    tested.length > 0 &&
    measuredCount > tested.length &&
    bakeSize > PROBE_BAKE_SIZE &&
    !tested.some((g) => g.request.shaping !== undefined) &&
    !tested.every((g) => isEmojiGrapheme(g.request.character)) &&
    !mockedCanvas
  const probeGlyphs = downscaleProbe ? scaleProbeGlyphs(tested, PROBE_BAKE_SIZE / bakeSize) : tested
  const scratch = packProbeShelves(probeGlyphs, packingLimit)
  let dark: Uint8ClampedArray | undefined
  let light: Uint8ClampedArray | undefined
  let bandCanvas: HTMLCanvasElement | null = null
  let bandContext: CanvasRenderingContext2D | null = null
  let bandPainter: RasterPainter | undefined
  let testedPassed = 0
  if (scratch) {
    const sw = scratch.width
    const sh = scratch.height
    if (!willReadFrequently) {
      ;[bandCanvas, bandContext, bandPainter] = initCanvas(true)
    } else ensureMainCanvas()
    const [mainCanvas, mainContext, mainPainter] = getMain()
    const targetCanvas = bandCanvas ?? mainCanvas!
    const targetResized = targetCanvas.width !== sw || targetCanvas.height !== sh
    targetCanvas.width = sw
    targetCanvas.height = sh
    const targetContext = bandContext ?? mainContext!
    const targetPainter = bandPainter ?? mainPainter!
    targetPainter.reset()
    if (!targetResized) targetContext.clearRect(0, 0, sw, sh)
    const probePass = (fill: string) => {
      for (const glyph of probeGlyphs) targetPainter.draw(glyph, false, fill)
      return targetContext.getImageData(0, 0, sw, sh).data
    }
    dark = probePass('#000')
    targetContext.clearRect(0, 0, sw, sh)
    light = probePass('#fff')
    const probeColored = colorGlyphs.classifyColorBandSlots(light, dark, sw, probeGlyphs)
    for (let i = 0; i < probeGlyphs.length; i++) {
      if (probeColored[i]) testedPassed++
      else tested[i]!.flags = 2
    }
  }
  return {
    downscaleProbe,
    scratch,
    dark,
    light,
    bandCanvas,
    bandContext,
    bandPainter,
    testedPassed,
  }
}

function drawColorBandAndEncode(
  band: MeasuredGlyph[],
  options: RasterizeOptions,
  cw: number,
  ch: number,
  padding: number,
  bakeSize: number,
  willReadFrequently: boolean,
  gpuUpload: boolean,
  mockedCanvas: boolean,
  scratch: { width: number; height: number } | null,
  scratchPos: Int32Array | undefined,
  dark: Uint8ClampedArray | undefined,
  light: Uint8ClampedArray | undefined,
  reuseScratch: boolean,
  canvas: HTMLCanvasElement,
  context: CanvasRenderingContext2D,
  painter: RasterPainter,
  initCanvas: InitCanvasFn,
  bandState: {
    canvas: HTMLCanvasElement | null
    context: CanvasRenderingContext2D | null
    painter: RasterPainter | undefined
  },
  releaseBandCanvas: () => void,
  colorGlyphs: typeof ColorGlyphsModule,
  glyphSlots: Map<string, GlyphSlot>,
  drawMonochrome: (skipBand: boolean) => void,
): RasterColorBand | undefined {
  const bandTop = topOf(band)
  const bandHeight = ch - bandTop
  let bandUsed = bandHeight
  if (options.appendable === 'headroom') {
    let maxBandBottom = bandTop
    for (const glyph of band) {
      const b = glyph.y + glyph.height
      if (b > maxBandBottom) maxBandBottom = b
    }
    bandUsed = Math.min(bandHeight, Math.max(1, maxBandBottom - bandTop))
  }
  const deferBleed = options.deferColorBleed === true && padding > 0 && cw * bandUsed >= 131_072
  const bleedHeight = deferBleed ? bandHeight : bandUsed
  const cpuPixelRead = !gpuUpload && !deferBleed
  const useCopy = Boolean(scratchPos && dark && light && !mockedCanvas)
  const skipBandDraw = !willReadFrequently || (useCopy && cpuPixelRead)
  let black: Uint8ClampedArray | undefined
  let white: Uint8ClampedArray | undefined
  if (reuseScratch) {
    if (!willReadFrequently) {
      context.drawImage(bandState.canvas!, 0, bandTop)
      releaseBandCanvas()
    }
    black = dark
    white = light
  } else {
    if (!skipBandDraw) {
      for (const glyph of band) painter.draw(glyph, false, '#000')
      black = context.getImageData(0, bandTop, cw, bleedHeight).data
      context.clearRect(0, bandTop, cw, bleedHeight)
    }
    drawMonochrome(skipBandDraw)
    if (skipBandDraw) {
      if (!bandState.canvas && !(useCopy && cpuPixelRead)) {
        ;[bandState.canvas, bandState.context, bandState.painter] = initCanvas(true)
      }
      if (
        useCopy &&
        (cpuPixelRead ||
          (typeof ImageData === 'function' &&
            typeof bandState.context!.putImageData === 'function'))
      ) {
        black = new Uint8ClampedArray(cw * bleedHeight * 4)
        white = new Uint8ClampedArray(cw * bleedHeight * 4)
        copyBandPair(dark!, light!, scratch!.width, black, white, cw, band, scratchPos!, bandTop)
        if (!cpuPixelRead) {
          bandState.canvas!.width = cw
          bandState.canvas!.height = bleedHeight
          bandState.painter!.reset()
          bandState.context!.putImageData(
            new ImageData(white as Uint8ClampedArray<ArrayBuffer>, cw, bleedHeight),
            0,
            0,
          )
        }
      } else {
        const bandResized =
          bandState.canvas!.width !== cw || bandState.canvas!.height !== bleedHeight
        bandState.canvas!.width = cw
        bandState.canvas!.height = bleedHeight
        bandState.painter!.reset()
        if (!bandResized) bandState.context!.clearRect(0, 0, cw, bleedHeight)
        const drawBandPass = (fill: string): Uint8ClampedArray => {
          for (const glyph of band) bandState.painter!.draw(glyph, false, fill, -bandTop)
          return bandState.context!.getImageData(0, 0, cw, bleedHeight).data
        }
        black = drawBandPass('#000')
        bandState.context!.clearRect(0, 0, cw, bleedHeight)
        white = drawBandPass('#fff')
      }
      if (!cpuPixelRead) context.drawImage(bandState.canvas!, 0, bandTop)
      releaseBandCanvas()
    } else if (black) {
      if (cpuPixelRead) {
        const full = context.getImageData(0, 0, cw, ch).data
        white = bandTop === 0 && bleedHeight === ch ? full : full.subarray(bandTop * cw * 4)
        rasterRgbaCache.set(canvas, full)
      } else {
        white = context.getImageData(0, bandTop, cw, bleedHeight).data
      }
    }
  }
  if (!black || !white) return undefined
  const bandSlots = band.map((glyph) => ({
    x: glyph.x,
    y: glyph.y - bandTop,
    width: glyph.width,
    height: glyph.height,
  }))
  const encoded = deferBleed
    ? undefined
    : colorGlyphs.encodeColorBand(white, black, cw, bleedHeight, padding, bandSlots)
  const colored = encoded
    ? encoded.colored
    : colorGlyphs.classifyColorBandSlots(white, black, cw, bandSlots)
  for (let i = 0; i < band.length; i++) {
    const glyph = band[i]!
    glyphSlots.set(
      glyph.request.key,
      slotOf(glyph, padding, bakeSize, cw, ch, true, false, colored[i]),
    )
  }
  let deferredBleed = false
  let colorBand: RasterColorBand | undefined
  if (colored.some(Boolean)) {
    let bandData: Uint8Array
    if (encoded) {
      bandData = encoded.data
      if (bleedHeight < bandHeight) {
        bandData = new Uint8Array(cw * bandHeight * 4)
        bandData.set(encoded.data)
      }
    } else {
      deferredBleed = true
      bandData = new Uint8Array(cw * bandHeight * 4)
      const encodeFn = colorGlyphs.encodeColorBand
      registerDeferredColorBleed(bandData, {
        white,
        black,
        width: cw,
        height: bandHeight,
        pxRange: padding,
        applyCpu: () => {
          bandData.set(encodeFn(white, black, cw, bandHeight, padding, []).data)
        },
      })
    }
    colorBand = { top: bandTop, height: bandHeight, data: bandData }
  }
  if (!rasterRgbaCache.has(canvas) && !deferredBleed) {
    if (bandTop === 0 && bleedHeight === ch) {
      rasterRgbaCache.set(canvas, white)
    } else if (cpuPixelRead && bleedHeight === bandHeight) {
      const top =
        bandTop > 0 ? context.getImageData(0, 0, cw, bandTop).data : new Uint8ClampedArray(0)
      rasterRgbaCache.set(canvas, { top, bottom: white })
    }
  }
  return colorBand
}

/**
 * WebKit on iPhone and iPad (`GestureEvent` is WebKit's own, touch points rule out the Mac): a
 * software-backed raster canvas reaches WebGPU sooner there. On an iPhone 12 Pro Max (Safari 26)
 * its white fill and copy take 1.4–1.8 ms instead of 2.4–3.0 and the GPU is done 1.2 ms sooner;
 * Chrome is the other way round (its software canvas pays 6–9 ms of IPC on a page's first draw).
 */
function softwareUploadCanvas(document: Document): boolean {
  const view = document.defaultView as (Window & { GestureEvent?: unknown }) | null
  return typeof view?.GestureEvent === 'function' && view.navigator.maxTouchPoints > 0
}

/**
 * Rasterizes every required font-face/character or emoji-sequence pair into one tightly packed
 * alpha atlas. The output is a transient mask; the retained texture is a
 * single-channel distance field produced by the CPU or WebGPU compute backend.
 */
export async function rasterizeGlyphAtlas(
  document: Document,
  requests: readonly GlyphRequest[],
  options: RasterizeOptions = {},
): Promise<RasterAtlas> {
  const bakeSize = options.bakeSize ?? 96
  const padding = options.padding ?? 12
  const maxAtlasSize = options.maxAtlasSize ?? 2048
  if (!Number.isFinite(bakeSize) || bakeSize < 16) {
    throw new RangeError('rasterizeGlyphAtlas: bakeSize must be at least 16')
  }
  if (!Number.isFinite(padding) || padding < 2) {
    throw new RangeError('rasterizeGlyphAtlas: padding must be at least 2')
  }
  if (!Number.isInteger(maxAtlasSize) || maxAtlasSize < 64) {
    throw new RangeError('rasterizeGlyphAtlas: maxAtlasSize must be an integer of at least 64')
  }

  throwIfAborted(options.signal)
  const fontsReady = allFontsLoaded(document)
  let needsShaping = false
  let needsShapes = false
  let needsColor = false
  const colorMode = options.colorGlyphs
  const previous =
    options.previousAtlas?.bakeSize === bakeSize && options.previousAtlas.pxRange === padding
      ? options.previousAtlas.glyphs
      : undefined
  const mockedCanvas = isMockedCanvas(document)
  const gpuUpload =
    options.gpuUpload ?? (typeof navigator !== 'undefined' && 'gpu' in navigator && !mockedCanvas)
  for (const r of requests) {
    if (r.shaping) needsShaping = true
    if (r.shape) needsShapes = true
    if (!needsColor && ((r.shape && colorMode === 'all') || isColorCandidate(r, colorMode))) {
      needsColor = true
    }
  }
  let shapingModule: typeof BrowserShapingModule | undefined
  let shapes: typeof ShapeRasterModule | undefined
  if (!fontsReady || needsShaping || needsShapes || (needsColor && !colorGlyphsModule)) {
    let loadedColor: typeof ColorGlyphsModule | undefined
    ;[, shapingModule, shapes, loadedColor] = await Promise.all([
      fontsReady ? undefined : waitForFonts(document, requests, options.signal),
      needsShaping ? import('../dom/browserShaping.js') : undefined,
      needsShapes ? import('./shapeRaster.js') : undefined,
      needsColor && !colorGlyphsModule ? import('./colorGlyphs.js') : undefined,
    ])
    if (loadedColor) colorGlyphsModule = loadedColor
  }
  throwIfAborted(options.signal)
  return rasterizeLoaded(
    document,
    requests,
    options,
    bakeSize,
    padding,
    maxAtlasSize,
    previous,
    mockedCanvas,
    gpuUpload,
    needsShaping,
    needsShapes,
    needsColor,
    shapingModule?.setShapingContext,
    shapes,
  )
}

/**
 * Everything {@link rasterizeGlyphAtlas} does once fonts and modules are in, kept synchronous on
 * purpose: JavaScriptCore compiles a function whole on its first call, and an async function's
 * state machine makes that about five times dearer. As one async function this body cost Safari's
 * first frame about 1 ms on an iPhone 12 Pro Max. A promise comes back only for a retry at a
 * smaller bake size.
 */
function rasterizeLoaded(
  document: Document,
  requests: readonly GlyphRequest[],
  options: RasterizeOptions,
  bakeSize: number,
  padding: number,
  maxAtlasSize: number,
  previous: RasterAtlas['glyphs'] | undefined,
  mockedCanvas: boolean,
  gpuUpload: boolean,
  needsShaping: boolean,
  needsShapes: boolean,
  needsColor: boolean,
  shaping: (typeof BrowserShapingModule)['setShapingContext'] | undefined,
  shapes: typeof ShapeRasterModule | undefined,
): RasterAtlas | Promise<RasterAtlas> {
  const colorMode = options.colorGlyphs
  // CPU upload/readback uses a software-backed canvas; WebGPU upload keeps a GPU-backed canvas,
  // except in WebKit on iPhone and iPad, where a software canvas reaches the GPU sooner.
  const willReadFrequently = !gpuUpload
  const softwareMain = willReadFrequently || softwareUploadCanvas(document)
  const sharedMeasure =
    !needsShaping && !mockedCanvas ? createSharedMeasureContext(document, true) : null
  let canvas: HTMLCanvasElement | null = null
  let context: CanvasRenderingContext2D | null = null
  let painter: ReturnType<typeof glyphPainter> | undefined
  const initCanvas = (
    readBack: boolean,
    onShape?: (g: MeasuredGlyph) => void,
    width?: number,
    height?: number,
  ) => {
    const c = createCanvas(document)
    if (width !== undefined) c.width = width
    if (height !== undefined) c.height = height
    const ctx = c.getContext('2d', { willReadFrequently: readBack })
    if (!ctx) throw new Error('rasterizeGlyphAtlas: Canvas 2D is unavailable')
    return [c, ctx, glyphPainter(ctx, shaping, options.signal, onShape)] as const
  }
  const ensureMainCanvas = (width?: number, height?: number): void => {
    if (canvas) return
    ;[canvas, context, painter] = initCanvas(
      softwareMain,
      (g) => {
        shapes!.drawShapeSlot(context!, g, bakeSize)
      },
      width,
      height,
    )
  }
  if (!sharedMeasure) ensureMainCanvas()
  let bandCanvas: HTMLCanvasElement | null = null
  let bandContext: CanvasRenderingContext2D | null = null
  let bandPainter: ReturnType<typeof glyphPainter> | undefined
  const releaseBandCanvas = (): void => {
    if (!bandCanvas) return
    bandCanvas.width = 0
    bandCanvas.height = 0
    bandCanvas.remove()
    bandCanvas = null
    bandContext = null
    bandPainter = undefined
  }
  let returned = false
  try {
    const measureContext = sharedMeasure ?? context!
    if (sharedMeasure) {
      const ctx = sharedMeasure as unknown as CanvasRenderingContext2D & {
        fontKerning?: string
        fontStretch?: string
        fontVariantCaps?: string
      }
      if ('fontKerning' in ctx && ctx.fontKerning !== 'auto') ctx.fontKerning = 'auto'
      if ('fontStretch' in ctx && ctx.fontStretch !== 'normal') ctx.fontStretch = 'normal'
      if ('fontVariantCaps' in ctx && ctx.fontVariantCaps !== 'normal') {
        ctx.fontVariantCaps = 'normal'
      }
    }

    const packingLimit = maxAtlasSize - (maxAtlasSize % 4)
    const skipEmojiCheck = colorMode !== 'none'
    const monoOnly = !needsShapes && !needsColor
    // Group measurements by font key when > 4 requests span multiple fonts so context styles set once per font.
    const orderedRequests =
      requests.length > 4 ? groupByFont(requests, (r) => (r.shape ? null : r.font.key)) : requests
    const measured = new Array<MeasuredGlyph>(orderedRequests.length)
    let lastFont: GlyphRequest['font'] | null = null
    let multiFont = false
    let totalArea = 0
    let widestGlyph = 4
    let exceedsLimit = false
    for (let i = 0; i < orderedRequests.length; i++) {
      const request = orderedRequests[i]!
      if (request.shape) {
        const shapeGlyph = shapes!.measureShape(request, bakeSize, padding)
        if (colorMode === 'all' || request.shape.bitmap === true) shapeGlyph.flags = 4
        measured[i] = shapeGlyph
      } else {
        if (lastFont && lastFont.key !== request.font.key) multiFont = true
        const mg = measureGlyph(
          measureContext,
          request,
          padding,
          shaping,
          needsColor ? isColorCandidate(request, colorMode) : false,
          lastFont,
          skipEmojiCheck,
          options.trimSideBearings,
        )
        measured[i] = mg
        if (monoOnly) {
          totalArea += mg.width * mg.height
          if (mg.width > widestGlyph) widestGlyph = mg.width
          if (mg.height > packingLimit) exceedsLimit = true
        }
        lastFont = request.font
      }
    }
    measured.sort(
      (a, b) =>
        b.height - a.height ||
        b.width - a.width ||
        (a.request.key < b.request.key ? -1 : a.request.key > b.request.key ? 1 : 0),
    )

    let colorGlyphs: typeof ColorGlyphsModule | undefined
    let scratch: { width: number; height: number } | null = null
    let dark: Uint8ClampedArray | undefined
    let light: Uint8ClampedArray | undefined
    let downscaleProbe = false
    let testedPassed = 0
    if (needsColor) {
      let bandedCount = 0
      const tested: MeasuredGlyph[] = []
      const confirmedColor = colorGlyphsModule?.takeConfirmedColorKeys(
        options.previousAtlas ?? document,
      )
      for (const glyph of measured) {
        if ((glyph.flags! & 4) === 0) continue
        const known = glyph.request.shape
          ? undefined
          : (previous?.get(glyph.request.key)?.color ??
            (confirmedColor?.has(glyph.request.key) ? true : undefined))
        if (known === false) glyph.flags = 2
        else {
          glyph.flags = 1
          bandedCount++
          if (!glyph.request.shape && known === undefined) tested.push(glyph)
        }
      }
      // rasterizeGlyphAtlas loaded the module: needsColor is set here.
      colorGlyphs = bandedCount ? colorGlyphsModule : undefined
      throwIfAborted(options.signal)
      const probed = tested.length
        ? probeColorCandidates(
            tested,
            measured.length,
            bakeSize,
            packingLimit,
            mockedCanvas,
            willReadFrequently,
            initCanvas,
            ensureMainCanvas,
            () => [canvas, context, painter],
            colorGlyphs!,
          )
        : null
      scratch = probed?.scratch ?? null
      dark = probed?.dark
      light = probed?.light
      if (probed?.bandCanvas) {
        bandCanvas = probed.bandCanvas
        bandContext = probed.bandContext
        bandPainter = probed.bandPainter
      }
      downscaleProbe = probed?.downscaleProbe ?? false
      testedPassed = probed?.testedPassed ?? 0
    } else {
      throwIfAborted(options.signal)
    }

    // Three kinds of rows, top to bottom: text, monochrome shapes, colour.
    let textRows: MeasuredGlyph[]
    let shapeRows: MeasuredGlyph[]
    let band: MeasuredGlyph[]
    let groups: MeasuredGlyph[][]
    if (monoOnly) {
      textRows = measured
      shapeRows = []
      band = []
      groups = measured.length ? [measured] : []
    } else {
      textRows = []
      shapeRows = []
      band = []
      totalArea = 0
      widestGlyph = 4
      exceedsLimit = false
      for (const glyph of measured) {
        totalArea += glyph.width * glyph.height
        if (glyph.width > widestGlyph) widestGlyph = glyph.width
        if (glyph.height > packingLimit) exceedsLimit = true
        if (glyph.flags! & 1) band.push(glyph)
        else if (glyph.request.shape) shapeRows.push(glyph)
        else textRows.push(glyph)
      }
      groups = [textRows, shapeRows, band].filter((group) => group.length)
    }
    if (!band.length) releaseBandCanvas()
    if (widestGlyph > packingLimit) exceedsLimit = true
    let scratchPos: Int32Array | undefined
    if (!downscaleProbe && !shapeRows.length && scratch && testedPassed === band.length) {
      scratchPos = new Int32Array(band.length * 2)
      for (let i = 0; i < band.length; i++) {
        scratchPos[i * 2] = band[i]!.x
        scratchPos[i * 2 + 1] = band[i]!.y
      }
    }
    const impossible = totalArea > packingLimit * packingLimit || exceedsLimit
    const packing = impossible ? [] : groups.map(preparePackingGroup)
    const hasBandHeadroom =
      options.appendable === 'headroom' &&
      textRows.length > 0 &&
      !shapeRows.length &&
      band.length > 0
    let widestBand = 0
    let tallestBand = 0
    if (hasBandHeadroom) {
      for (const glyph of band) {
        if (glyph.width > widestBand) widestBand = glyph.width
        if (glyph.height > tallestBand) tallestBand = glyph.height
      }
    }
    let best: PackedGlyphs | null = measured.length ? null : { width: 4, height: 4 }

    if (!impossible && measured.length > 0) {
      const minRequiredLimit = groups.reduce((sum, g) => sum + align4(g[0]!.height), 0)
      const runSearch = (minW: number, maxH: number) =>
        searchPackingCandidates(
          packing,
          groups,
          measured.length,
          totalArea,
          minW,
          maxH,
          packingLimit,
          minRequiredLimit,
          options.signal,
        )
      if (hasBandHeadroom) {
        best = runSearch(
          Math.max(widestGlyph, 4 * widestBand),
          Math.max(minRequiredLimit, Math.floor((packingLimit - align4(tallestBand)) * 0.8)),
        )
      }
      best ??= runSearch(widestGlyph, packingLimit)
    }

    if (!best) {
      // Shaped text's slots are words and syllables wide: it shrinks to fit unless told not to.
      if ((options.adaptiveBakeSize ?? needsShaping) && bakeSize > 16) {
        const nextSize = Math.max(16, Math.floor(bakeSize * 0.8))
        const scaled = requests.map((request) => ({
          ...request,
          font: scaleFont(request.font, nextSize, bakeSize),
        }))
        return rasterizeGlyphAtlas(document, scaled, { ...options, bakeSize: nextSize })
      }
      throw new Error(
        `rasterizeGlyphAtlas: ${requests.length} glyphs exceed the ${maxAtlasSize}×${maxAtlasSize} atlas limit`,
      )
    }

    // The text rows, packed first, end where the shapes or else the colour band begin. Headroom
    // for later appends goes there, so the rows below move down once, now, never on an append.
    let textBottom = !textRows.length ? 0 : groups.length > 1 ? topOf(groups[1]!) : best.height
    if (options.appendable === 'headroom' && textRows.length) {
      // Rows of at least two of the widest text glyphs: a one-column atlas has no row that
      // takes a glyph wider than its own.
      let widestText = 0
      let tallestFontBox = textRows[0]!.height
      for (const glyph of textRows) {
        if (glyph.width > widestText) widestText = glyph.width
        if ((glyph.boxHeight ?? 0) > tallestFontBox) tallestFontBox = glyph.boxHeight!
      }
      best.width = Math.min(packingLimit, Math.max(best.width, align4(2 * widestText)))
      const room = Math.min(
        packingLimit - best.height,
        align4(Math.max(tallestFontBox, textBottom / 4)),
      )
      if (room > 0) {
        for (const glyph of measured) if (glyph.y >= textBottom) glyph.y += room
        best.height += room
        textBottom += room
      }
    }
    if (hasBandHeadroom) {
      best.width = Math.min(packingLimit, Math.max(best.width, align4(4 * widestBand)))
      const bandUsed = best.height - topOf(band)
      const bandRoom = Math.min(
        packingLimit - best.height,
        align4(Math.max(tallestBand, Math.ceil(bandUsed / 2))),
      )
      if (bandRoom > 0) best.height += bandRoom
    }

    let reuseScratch = false
    if (
      scratchPos &&
      !textRows.length &&
      options.appendable !== 'headroom' &&
      best.width === scratch!.width &&
      best.height === scratch!.height
    ) {
      reuseScratch = true
      for (let i = 0; i < band.length; i++) {
        if (band[i]!.x !== scratchPos[i * 2] || band[i]!.y !== scratchPos[i * 2 + 1]) {
          reuseScratch = false
          break
        }
      }
    }

    const cw = best.width
    const ch = best.height
    const bandTop = band.length ? topOf(band) : 0
    const glyphSlots = new Map<string, GlyphSlot>()
    const existingCanvas = canvas as HTMLCanvasElement | null
    if (!existingCanvas) {
      ensureMainCanvas(cw, ch)
    } else {
      const prevW = existingCanvas.width
      const prevH = existingCanvas.height
      existingCanvas.width = cw
      existingCanvas.height = ch
      painter!.reset()
      if (scratch && !reuseScratch && willReadFrequently && prevW * prevH === cw * ch) {
        context!.clearRect(0, 0, cw, ch)
      }
    }
    const drawMonochrome = (skipBand: boolean): void => {
      const drawItems = skipBand && band.length ? textRows.concat(shapeRows) : measured
      const drawList =
        !multiFont && !needsShapes
          ? drawItems
          : groupByFont(drawItems, (g) => (g.request.shape ? '' : g.request.font.key))
      for (const glyph of drawList) {
        painter!.draw(glyph, !glyph.request.shape && (glyph.flags! & 1) === 0)
        if ((glyph.flags! & 1) === 0) {
          glyphSlots.set(
            glyph.request.key,
            slotOf(glyph, padding, bakeSize, cw, ch, false, (glyph.flags! & 2) !== 0),
          )
        }
      }
    }
    let colorBand: RasterColorBand | undefined
    if (band.length) {
      const bandState = { canvas: bandCanvas, context: bandContext, painter: bandPainter }
      colorBand = drawColorBandAndEncode(
        band,
        options,
        cw,
        ch,
        padding,
        bakeSize,
        willReadFrequently,
        gpuUpload,
        mockedCanvas,
        scratch,
        scratchPos,
        dark,
        light,
        reuseScratch,
        canvas!,
        context!,
        painter!,
        initCanvas,
        bandState,
        () => {
          bandCanvas = bandState.canvas
          bandContext = bandState.context
          bandPainter = bandState.painter
          releaseBandCanvas()
        },
        colorGlyphs!,
        glyphSlots,
        drawMonochrome,
      )
      bandCanvas = bandState.canvas
      bandContext = bandState.context
      bandPainter = bandState.painter
    } else {
      drawMonochrome(false)
    }
    const shapeTop = shapeRows.length ? topOf(shapeRows) : undefined
    if (options.appendable) {
      // The last text row is the one the lowest-starting slot begins on; whatever reaches
      // that row or below bounds where the cursor starts and how far the row runs down.
      const textCursor = rowCursor(textRows, 0, textBottom)
      const bandCursor = band.length
        ? { top: bandTop, bottom: ch, ...rowCursor(band, bandTop, ch) }
        : undefined
      appendCursors.set(glyphSlots, {
        width: cw,
        height: ch,
        bakeSize,
        pxRange: padding,
        colorGlyphs: options.colorGlyphs ?? 'emoji',
        trimSideBearings: options.trimSideBearings === true,
        bottom: textBottom,
        ...textCursor,
        ...(bandCursor ? { band: bandCursor } : {}),
      })
    }
    returned = true
    return {
      ...(colorBand ? { colorBand } : {}),
      ...(shapeTop !== undefined ? { shapeTop } : {}),
      canvas: canvas!,
      width: cw,
      height: ch,
      bakeSize,
      pxRange: padding,
      glyphs: glyphSlots,
    }
  } finally {
    releaseBandCanvas()
    const active = canvas as HTMLCanvasElement | null
    if (active) {
      if (!returned) {
        active.width = 0
        active.height = 0
      }
      active.remove()
    }
  }
}
