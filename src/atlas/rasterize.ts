import type {
  ColorGlyphMode,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
  RasterColorBand,
} from '../types.js'
import type * as BrowserShapingModule from '../dom/browserShaping.js'
import { isEmojiCandidate, isEmojiGrapheme } from '../dom/clusters.js'
import { registerDeferredColorBleed } from './gpuCommon.js'
import type * as ShapeRasterModule from './shapeRaster.js'
import {
  allFontsLoaded,
  createCanvas,
  isColorCandidate,
  setFontContext,
  waitForFonts,
  type ShapingContext,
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
  readonly boxHeight?: number
  /**
   * The ink box of a text glyph in plane units (x0, y0, x1, y1, y up from the baseline), from
   * the canvas's own metrics; absent where the slot is drawn whole.
   */
  readonly ink?: readonly [number, number, number, number]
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
  readonly bottom: number
  readonly x: number
  readonly y: number
  readonly rowHeight: number
}

/**
 * @internal The cursors of the rasters built with `appendable`, keyed by their glyph map, which
 * every `SdfAtlas` built from the raster shares. A few numbers each: no canvas is kept.
 */
export const appendCursors = new WeakMap<ReadonlyMap<string, GlyphSlot>, AppendCursor>()

const rasterRgbaCache = new WeakMap<HTMLCanvasElement, Uint8ClampedArray>()

/** @internal Consumes and returns any full-canvas RGBA buffer cached during rasterization. */
export function takeRasterRgba(canvas: HTMLCanvasElement): Uint8ClampedArray | undefined {
  const cached = rasterRgbaCache.get(canvas)
  if (cached !== undefined) rasterRgbaCache.delete(canvas)
  return cached
}

interface PackedGlyphs {
  width: number
  height: number
}

export interface RasterizeOptions {
  /** Colour-glyph detection; defaults to 'emoji'. */
  colorGlyphs?: ColorGlyphMode
  /** Canvas font raster size in pixels; must be at least `16`. Defaults to `96`. */
  bakeSize?: number
  /**
   * Retry overflowing atlases at a smaller bake size, down to 16px.
   * Defaults to `false`; fitting atlases keep their requested resolution.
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

function nextPowerOfTwo(value: number): number {
  return 2 ** Math.ceil(Math.log2(Math.max(1, value)))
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
): MeasuredGlyph {
  setFontContext(context, request, shaping, lastFont)
  const metrics = context.measureText(request.character)
  const slice = request.shaping?.slice
  const from = slice?.[0] ?? 0
  const to = slice?.[1] ?? 1
  const advance = metrics.width * (to - from)
  const left = from === 0 ? Math.max(0, metrics.actualBoundingBoxLeft) : 0
  const right = slice
    ? advance + (to === 1 ? Math.max(0, metrics.actualBoundingBoxRight - metrics.width) : 0)
    : Math.max(metrics.width, metrics.actualBoundingBoxRight)
  const ascent = Math.max(1, metrics.fontBoundingBoxAscent || metrics.actualBoundingBoxAscent)
  const descent = Math.max(1, metrics.fontBoundingBoxDescent || metrics.actualBoundingBoxDescent)
  // A canvas draws text on a whole pixel row and, across, on a quarter pixel at best, whatever
  // origin it is given. The slot's origin is therefore a whole pixel: ink left of the origin
  // or taller than the font box was otherwise baked up to half a texel off, and the tiles of
  // a sliced run a quarter texel off each other.
  const drawOffsetX = metrics.width * from
  const planeX0 = -Math.ceil(left + padding - drawOffsetX) - drawOffsetX
  const planeX1 = right + padding
  const inkBounds =
    request.shaping !== undefined || candidate || isEmojiCandidate(request.character)
  const hasActualY =
    !inkBounds &&
    Number.isFinite(metrics.actualBoundingBoxAscent) &&
    Number.isFinite(metrics.actualBoundingBoxDescent) &&
    metrics.actualBoundingBoxAscent + metrics.actualBoundingBoxDescent >= 0
  const boxY0 = -Math.max(descent, inkBounds ? metrics.actualBoundingBoxDescent : 0) - padding
  const boxY1 = Math.ceil(
    Math.max(ascent, inkBounds ? metrics.actualBoundingBoxAscent : 0) + padding,
  )
  const planeY0 = hasActualY ? Math.floor(-metrics.actualBoundingBoxDescent - padding) : boxY0
  const planeY1 = hasActualY ? Math.ceil(metrics.actualBoundingBoxAscent + padding) : boxY1
  const boxHeight = Math.max(2, Math.ceil(boxY1 - boxY0) + 2)
  // Only whole, plain text glyphs trim their quads: a tile of a shaped line is clipped to its
  // slice, and colour candidates are bitmaps whose ink the metrics need not bound.
  const ink: MeasuredGlyph['ink'] =
    inkBounds || slice
      ? undefined
      : [
          -metrics.actualBoundingBoxLeft,
          -metrics.actualBoundingBoxDescent,
          metrics.actualBoundingBoxRight,
          metrics.actualBoundingBoxAscent,
        ]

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
    ...(hasActualY ? { boxHeight } : {}),
    ...(ink?.every(Number.isFinite) ? { ink } : {}),
    x: 0,
    y: 0,
    flags: 0,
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
    const reach = padding / 2 + 2 + 0.006 * bakeSize
    const sx0 = Math.max(planeX0, Math.floor(ink[0] - reach))
    const sy0 = Math.max(planeY0, Math.floor(ink[1] - reach))
    const sx1 = Math.min(planeX1, Math.ceil(ink[2] + reach))
    const sy1 = Math.min(planeY1, Math.ceil(ink[3] + reach))
    if (sx1 > sx0 && sy1 > sy0) {
      support = {
        u0: (baseU + sx0) * invW,
        v0: (baseV - sy1) * invH,
        u1: (baseU + sx1) * invW,
        v1: (baseV - sy0) * invH,
      }
    }
  }
  return {
    ...(uncoloured ? { color: false } : {}),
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
    ...(support ? { support } : {}),
  }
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
): { draw(glyph: MeasuredGlyph, text: boolean, fill?: string): void; reset(): void } {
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
    draw(glyph, text, fill = '#fff') {
      throwIfAborted(signal)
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
      lastFont = setFontContext(context, glyph.request, shaping, lastFont)
      if (exactText) {
        const targetRendering = text ? 'geometricPrecision' : 'auto'
        if (lastTextRendering !== targetRendering) {
          context.textRendering = targetRendering
          lastTextRendering = targetRendering
        }
      }
      const originX = glyph.x - glyph.planeX0 + 1
      const baselineY = glyph.y + glyph.planeY1 + 1
      if (glyph.request.shaping?.slice) {
        context.save()
        context.beginPath()
        context.rect(
          glyph.x + 1,
          glyph.y + 1,
          glyph.planeX1 - glyph.planeX0,
          glyph.planeY1 - glyph.planeY0,
        )
        context.clip()
        context.fillText(glyph.request.character, originX - glyph.drawOffsetX, baselineY)
        context.restore()
      } else context.fillText(glyph.request.character, originX, baselineY)
    },
  }
}

/** The first row of a non-empty run of packed glyphs. */
function topOf(rows: readonly MeasuredGlyph[]): number {
  return rows.reduce((top, glyph) => (glyph.y < top ? glyph.y : top), rows[0]!.y)
}

let lastOverflowWidth = Infinity

/** @internal Row-major shelf packing; also lays out the colour candidates of an append. */
export function packShelves(
  glyphs: MeasuredGlyph[],
  width: number,
  maxSize: number,
): { width: number; height: number } | null {
  let x = 0
  let y = 0
  let rowHeight = 0
  let usedWidth = 0

  for (const glyph of glyphs) {
    const gw = glyph.width
    const gh = glyph.height
    if (gw > width) {
      if (gw < lastOverflowWidth) lastOverflowWidth = gw
      return null
    }
    if (gh > maxSize) return null
    if (x + gw > width) {
      if (x + gw < lastOverflowWidth) lastOverflowWidth = x + gw
      x = 0
      y += rowHeight
      rowHeight = 0
    }
    if (y + gh > maxSize) return null
    glyph.x = x
    glyph.y = y
    x += gw
    if (gh > rowHeight) rowHeight = gh
    if (x > usedWidth) usedWidth = x
  }

  return {
    width: align4(usedWidth),
    height: align4(y + rowHeight),
  }
}

interface PackingGroup {
  readonly glyphs: MeasuredGlyph[]
  readonly prefixWidths: Float64Array | null
  readonly area: number
}

const DIRECT_SHELF_LIMIT = 24

function preparePackingGroup(glyphs: MeasuredGlyph[]): PackingGroup {
  const first = glyphs[0]!
  const last = glyphs[glyphs.length - 1]!
  // Equal endpoints in height-then-width order imply a uniform grid.
  if (first.width === last.width && first.height === last.height) {
    return { glyphs, prefixWidths: null, area: first.width * first.height * glyphs.length }
  }
  // Direct shelf scans cost less than setting up row searches for short runs.
  const prefixWidths =
    glyphs.length > DIRECT_SHELF_LIMIT ? new Float64Array(glyphs.length + 1) : null
  let area = 0
  for (let i = 0; i < glyphs.length; i++) {
    const g = glyphs[i]!
    if (prefixWidths) prefixWidths[i + 1] = prefixWidths[i]! + g.width
    area += g.width * g.height
  }
  return { glyphs, prefixWidths, area }
}

/** Measures greedy shelves from their row ends. Groups are sorted tallest first. */
function measureShelves(group: PackingGroup, width: number, limit: number): PackedGlyphs | null {
  const { glyphs, prefixWidths } = group
  const count = glyphs.length
  if (!prefixWidths) {
    if (count <= DIRECT_SHELF_LIMIT) return packShelves(glyphs, width, limit)
    const { width: gw, height: gh } = glyphs[0]!
    if (gw > width) {
      lastOverflowWidth = Math.min(lastOverflowWidth, gw)
      return null
    }
    if (gh > limit) return null
    const columns = Math.floor(width / gw)
    if (count > columns) lastOverflowWidth = Math.min(lastOverflowWidth, (columns + 1) * gw)
    const height = Math.ceil(count / columns) * gh
    return height > limit
      ? null
      : { width: align4(Math.min(count, columns) * gw), height: align4(height) }
  }

  let usedWidth = 0
  let height = 0
  for (let start = 0; start < count;) {
    const first = glyphs[start]!
    if (first.width > width) {
      lastOverflowWidth = Math.min(lastOverflowWidth, first.width)
      return null
    }
    height += first.height
    if (height > limit) return null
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
      lastOverflowWidth = Math.min(
        lastOverflowWidth,
        nextWidth > width ? nextWidth : used + nextWidth,
      )
    }
    start = lo
  }
  return { width: align4(usedWidth), height: align4(height) }
}

// Consecutive x, y and width values let one overlap-safe copy move a run of skyline nodes.
let skylineNodes = new Int32Array(256 * 3)

function recordSkylineOverflow(width: number, maxSize: number, wasteBudget: number): null {
  lastOverflowWidth = Math.min(lastOverflowWidth, width + Math.ceil(-wasteBudget / maxSize))
  return null
}

/** Bottom-left skyline packing fills the vertical gaps that fixed-height shelves leave behind. */
function packSkyline(
  { glyphs, area }: PackingGroup,
  width: number,
  maxSize: number,
  place: boolean,
): { width: number; height: number } | null {
  const needed = (glyphs.length + 2) * 3
  if (skylineNodes.length < needed) skylineNodes = new Int32Array(needed)
  const nodes = skylineNodes
  nodes[0] = 0
  nodes[1] = 0
  nodes[2] = width
  let skylineEnd = 3
  let usedWidth = 0
  let usedHeight = 0

  const minH = glyphs[glyphs.length - 1]!.height
  let wasteBudget = width * maxSize - area
  if (wasteBudget < 0) return recordSkylineOverflow(width, maxSize, wasteBudget)

  for (const glyph of glyphs) {
    const gw = glyph.width
    const gh = glyph.height
    if (gh > maxSize) return null
    let bestIndex = -1
    let bestBottom = Infinity
    let bestWaste = Infinity
    const tail = skylineEnd - 3
    const tailY = nodes[tail + 1]!
    let maxAllowedY = nodes[tail + 2]! >= gw ? Math.min(tailY, maxSize - gh) : maxSize - gh

    for (let index = 0; index < skylineEnd; index += 3) {
      const firstY = nodes[index + 1]!
      if (firstY > maxAllowedY) continue
      const x = nodes[index]!
      if (x + gw > width) {
        if (x + gw < lastOverflowWidth) lastOverflowWidth = x + gw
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
        if (maxAllowedY < 0) break
      }
    }
    if (maxAllowedY >= 0 && usedWidth + gw < lastOverflowWidth) lastOverflowWidth = usedWidth + gw

    if (
      bestIndex < 0 ||
      (wasteBudget -= bestWaste + (bestBottom > maxSize - minH ? gw * (maxSize - bestBottom) : 0)) <
        0
    )
      return bestIndex < 0 ? null : recordSkylineOverflow(width, maxSize, wasteBudget)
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

  return { width: align4(usedWidth), height: align4(usedHeight) }
}

/** Packs each group into rows of its own, one group below the other. */
function packGroups(
  groups: PackingGroup[],
  width: number,
  limit: number,
  skyline: boolean,
  place = false,
): PackedGlyphs | null {
  if (!groups.length) return { width: 4, height: 4 }
  let packedWidth = 0
  let height = 0
  for (const group of groups) {
    const available = limit - height
    const packed = skyline
      ? packSkyline(group, width, available, place)
      : place
        ? packShelves(group.glyphs, width, available)
        : measureShelves(group, width, available)
    if (!packed || (groups.length > 1 && height + packed.height > limit)) return null
    if (place && height) for (const glyph of group.glyphs) glyph.y += height
    packedWidth = Math.max(packedWidth, packed.width)
    height += packed.height
  }
  return { width: packedWidth, height }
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
  const needsShaping = requests.some((request) => request.shaping)
  const needsShapes = requests.some((request) => request.shape)
  let shapingModule: typeof BrowserShapingModule | undefined
  let shapes: typeof ShapeRasterModule | undefined
  if (!fontsReady || needsShaping || needsShapes) {
    ;[, shapingModule, shapes] = await Promise.all([
      fontsReady ? undefined : waitForFonts(document, requests, options.signal),
      needsShaping ? import('../dom/browserShaping.js') : undefined,
      needsShapes ? import('./shapeRaster.js') : undefined,
    ])
  }
  const shaping = shapingModule?.setShapingContext
  throwIfAborted(options.signal)

  const canvas = createCanvas(document)
  let returned = false
  try {
    // A glyph a matching previous atlas has classified keeps its classification. A bitmap
    // shape always keeps its place in the band, as on a cold build: never history-dependent.
    const previous =
      options.previousAtlas?.bakeSize === bakeSize && options.previousAtlas.pxRange === padding
        ? options.previousAtlas.glyphs
        : undefined
    const willReadFrequently =
      !options.gpuUpload ||
      requests.some(
        (request) =>
          isColorCandidate(request, options.colorGlyphs) &&
          (request.shape !== undefined ||
            ((options.colorGlyphs === 'all' || isEmojiGrapheme(request.character)) &&
              previous?.get(request.key)?.color !== false)),
      )
    const context = canvas.getContext('2d', { willReadFrequently })
    if (!context) throw new Error('rasterizeGlyphAtlas: Canvas 2D is unavailable')

    const packingLimit = maxAtlasSize - (maxAtlasSize % 4)
    let lastFont: GlyphRequest['font'] | null = null
    const measured = requests.map((request) => {
      if (request.shape) return shapes!.measureShape(request, bakeSize, padding)
      const glyph = measureGlyph(
        context,
        request,
        padding,
        shaping,
        isColorCandidate(request, options.colorGlyphs),
        lastFont,
      )
      lastFont = request.font
      return glyph
    })
    measured.sort(
      (a, b) =>
        b.height - a.height ||
        b.width - a.width ||
        (a.request.key < b.request.key ? -1 : a.request.key > b.request.key ? 1 : 0),
    )

    let bandedCount = 0
    const tested: MeasuredGlyph[] = []
    for (const glyph of measured) {
      if (!isColorCandidate(glyph.request, options.colorGlyphs)) continue
      const known = glyph.request.shape ? undefined : previous?.get(glyph.request.key)?.color
      if (known === false) glyph.flags = 2
      else {
        glyph.flags = 1
        bandedCount++
        if (!glyph.request.shape && known === undefined) tested.push(glyph)
      }
    }
    const painter = glyphPainter(context, shaping, options.signal, (glyph) => {
      shapes!.drawShapeSlot(context, glyph, bakeSize)
    })
    const drawGlyph = (glyph: MeasuredGlyph, fill?: string): void => {
      painter.draw(glyph, !glyph.request.shape && (glyph.flags! & 1) === 0, fill)
    }

    // A candidate the font draws in the fill colour alone is text, whatever Unicode lists it
    // as: a copyright sign, an arrow, the tiles of a shaped line beside the one that holds
    // its emoji. Each font candidate is drawn in black and in white on a pack of their own,
    // and only one with ink that ignores the fill keeps its place in the band; the others are
    // baked, packed and flagged with the text.
    const colorGlyphs = bandedCount ? await import('./colorGlyphs.js') : undefined
    throwIfAborted(options.signal)
    const scratch = tested.length ? packShelves(tested, packingLimit, packingLimit) : null
    let dark: Uint8ClampedArray | undefined
    let light: Uint8ClampedArray | undefined
    let usedScratchCanvas = false
    if (scratch) {
      const scratchCanvas = willReadFrequently ? null : createCanvas(document)
      usedScratchCanvas = scratchCanvas !== null
      try {
        const targetCanvas = scratchCanvas ?? canvas
        targetCanvas.width = scratch.width
        targetCanvas.height = scratch.height
        const targetContext = scratchCanvas
          ? scratchCanvas.getContext('2d', { willReadFrequently: true })
          : context
        if (!targetContext) throw new Error('rasterizeGlyphAtlas: Canvas 2D is unavailable')
        const targetPainter = scratchCanvas
          ? glyphPainter(targetContext, shaping, options.signal)
          : painter
        targetPainter.reset()
        const paint = (fill: string): Uint8ClampedArray => {
          targetContext.clearRect(0, 0, scratch.width, scratch.height)
          for (const glyph of tested) targetPainter.draw(glyph, false, fill)
          return targetContext.getImageData(0, 0, scratch.width, scratch.height).data
        }
        dark = paint('#000')
        light = paint('#fff')
        for (const glyph of tested) {
          if (!colorGlyphs!.slotHasColor(light, dark, scratch.width, glyph)) glyph.flags = 2
        }
      } finally {
        if (scratchCanvas) {
          scratchCanvas.width = 0
          scratchCanvas.height = 0
          scratchCanvas.remove()
        }
      }
    }

    // Three kinds of rows, top to bottom: text, monochrome shapes, colour.
    const textRows: MeasuredGlyph[] = []
    const shapeRows: MeasuredGlyph[] = []
    const band: MeasuredGlyph[] = []
    let totalArea = 0
    let widestGlyph = 4
    let exceedsLimit = false
    for (const glyph of measured) {
      totalArea += glyph.width * glyph.height
      if (glyph.width > widestGlyph) widestGlyph = glyph.width
      if (glyph.width > packingLimit || glyph.height > packingLimit) exceedsLimit = true
      if (glyph.flags! & 1) band.push(glyph)
      else if (glyph.request.shape) shapeRows.push(glyph)
      else textRows.push(glyph)
    }
    const canReuseScratch =
      textRows.length === 0 &&
      shapeRows.length === 0 &&
      scratch !== null &&
      !usedScratchCanvas &&
      tested.length === band.length &&
      options.appendable !== 'headroom'
    let scratchX: Int32Array | undefined
    let scratchY: Int32Array | undefined
    if (canReuseScratch) {
      scratchX = new Int32Array(band.length)
      scratchY = new Int32Array(band.length)
      for (let i = 0; i < band.length; i++) {
        scratchX[i] = band[i]!.x
        scratchY[i] = band[i]!.y
      }
    }
    const groups = [textRows, shapeRows, band].filter((group) => group.length)
    const impossible = totalArea > packingLimit * packingLimit || exceedsLimit
    const packing = impossible ? [] : groups.map(preparePackingGroup)
    let bestWidth = Math.min(packingLimit, Math.max(64, nextPowerOfTwo(Math.sqrt(totalArea))))
    let bestLimit = packingLimit
    let bestSkyline = false
    let best = impossible ? null : packGroups(packing, bestWidth, bestLimit, false)
    while (!best && !impossible && bestWidth < packingLimit) {
      bestWidth = Math.min(packingLimit, bestWidth * 2)
      best = packGroups(packing, bestWidth, bestLimit, false)
    }

    if (!impossible && measured.length > 0) {
      const minRequiredLimit = groups.reduce((sum, g) => sum + align4(g[0]!.height), 0)
      const minimumWidth = Math.min(
        packingLimit,
        align4(Math.max(widestGlyph, Math.ceil(totalArea / packingLimit))),
      )
      // Skip skyline when every group has uniform heights so shelf packing is already tight.
      const packerCount = groups.some((g) => g[0]!.height !== g[g.length - 1]!.height) ? 2 : 1
      const maxHeightFor = (width: number): number =>
        best ? Math.min(packingLimit, Math.floor((best.width * best.height) / width)) : packingLimit
      let shelfBestWidth = best?.width ?? minimumWidth
      let nextShelfW = minimumWidth
      for (let width = minimumWidth; width <= packingLimit; width += 4) {
        throwIfAborted(options.signal)
        if (maxHeightFor(width) < minRequiredLimit) break
        if (width < nextShelfW) continue
        const minH = align4(Math.max(minRequiredLimit, Math.ceil(totalArea / width)))
        const maxCandidateHeight = maxHeightFor(width)
        if (minH > maxCandidateHeight) break
        lastOverflowWidth = Infinity
        const candidate = packGroups(packing, width, maxCandidateHeight, false)
        nextShelfW = lastOverflowWidth
        if (candidate && (!best || isBetterPacking(candidate, best))) {
          best = candidate
          bestWidth = width
          bestLimit = maxCandidateHeight
          bestSkyline = false
          shelfBestWidth = best.width
        }
      }
      if (packerCount === 2) {
        const trySkylineRange = (start: number, end: number, step: number): void => {
          const lo = Math.max(minimumWidth, align4(start))
          const hi = Math.min(packingLimit, align4(end))
          let nextSkyW = lo
          for (let width = lo; width <= hi; width += step) {
            throwIfAborted(options.signal)
            if (maxHeightFor(width) < minRequiredLimit) break
            if (width < nextSkyW) continue
            const minH = align4(Math.max(minRequiredLimit, Math.ceil(totalArea / width)))
            const maxCandidateHeight = maxHeightFor(width)
            if (minH > maxCandidateHeight) break
            lastOverflowWidth = Infinity
            const candidate = packGroups(packing, width, maxCandidateHeight, true)
            nextSkyW = lastOverflowWidth
            if (candidate && (!best || isBetterPacking(candidate, best))) {
              best = candidate
              bestWidth = width
              bestLimit = maxCandidateHeight
              bestSkyline = true
            }
          }
        }
        const refineAround = (center: number): void => {
          trySkylineRange(center - 48, center + 48, 16)
          const c2 = best?.width ?? center
          trySkylineRange(c2 - 12, c2 + 12, 4)
        }
        if (measured.length <= 24 || packingLimit - minimumWidth <= 128) {
          trySkylineRange(minimumWidth, packingLimit, 4)
        } else {
          trySkylineRange(minimumWidth, packingLimit, 64)
          if (best) {
            const maxValidW = align4(
              Math.min(packingLimit, Math.floor((best.width * best.height) / minRequiredLimit)),
            )
            if (maxValidW >= minimumWidth) trySkylineRange(maxValidW, maxValidW, 4)
          }
          const skyCoarseW = best?.width ?? minimumWidth
          refineAround(skyCoarseW)
          if (shelfBestWidth !== skyCoarseW) refineAround(shelfBestWidth)
          if (!best) trySkylineRange(minimumWidth, packingLimit, 4)
        }
      }
    }

    if (!best) {
      if (options.adaptiveBakeSize === true && bakeSize > 16) {
        const nextSize = Math.max(16, Math.floor(bakeSize * 0.8))
        const scaled = requests.map((request) => ({
          ...request,
          font: {
            ...request.font,
            canvasFont: request.font.canvasFont.replace(
              /[\d.]+px/,
              (size) => `${(Number.parseFloat(size) * nextSize) / bakeSize}px`,
            ),
          },
        }))
        return await rasterizeGlyphAtlas(document, scaled, { ...options, bakeSize: nextSize })
      }
      throw new Error(
        `rasterizeGlyphAtlas: ${requests.length} glyphs exceed the ${maxAtlasSize}×${maxAtlasSize} atlas limit`,
      )
    }
    // Reproduce the winning trial with its original height limit and tie order.
    packGroups(packing, bestWidth, bestLimit, bestSkyline, true)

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
        if (glyph.boxHeight !== undefined && glyph.boxHeight > tallestFontBox) {
          tallestFontBox = glyph.boxHeight
        }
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

    let reuseScratch = false
    if (canReuseScratch && best.width === scratch.width && best.height === scratch.height) {
      reuseScratch = true
      for (let i = 0; i < band.length; i++) {
        if (band[i]!.x !== scratchX![i] || band[i]!.y !== scratchY![i]) {
          reuseScratch = false
          break
        }
      }
    }

    const bandTop = band.length ? topOf(band) : 0
    const bandHeight = best.height - bandTop
    const glyphSlots = new Map<string, GlyphSlot>()
    let black: Uint8ClampedArray | undefined
    let white: Uint8ClampedArray | undefined
    if (reuseScratch) {
      black = dark
      white = light
      for (const glyph of band) {
        glyphSlots.set(
          glyph.request.key,
          slotOf(glyph, padding, bakeSize, best.width, best.height, true, false),
        )
      }
    } else {
      canvas.width = best.width
      canvas.height = best.height
      painter.reset()
      if (scratch && willReadFrequently) context.clearRect(0, 0, canvas.width, canvas.height)
      if (band.length) {
        for (const glyph of band) drawGlyph(glyph, '#000')
        black = context.getImageData(0, bandTop, canvas.width, bandHeight).data
        context.clearRect(0, bandTop, canvas.width, bandHeight)
      }
      const byFont = new Map<string, MeasuredGlyph[]>()
      const shapeGlyphs: MeasuredGlyph[] = []
      for (const glyph of measured) {
        if (glyph.request.shape) {
          shapeGlyphs.push(glyph)
          continue
        }
        let group = byFont.get(glyph.request.font.key)
        if (!group) byFont.set(glyph.request.font.key, (group = []))
        group.push(glyph)
      }
      const drawAndRecord = (glyph: MeasuredGlyph): void => {
        drawGlyph(glyph)
        glyphSlots.set(
          glyph.request.key,
          slotOf(
            glyph,
            padding,
            bakeSize,
            canvas.width,
            canvas.height,
            (glyph.flags! & 1) !== 0,
            (glyph.flags! & 2) !== 0,
          ),
        )
      }
      for (const group of byFont.values()) {
        for (const glyph of group) drawAndRecord(glyph)
      }
      for (const glyph of shapeGlyphs) drawAndRecord(glyph)
      if (black) white = context.getImageData(0, bandTop, canvas.width, bandHeight).data
    }

    let colorBand: RasterColorBand | undefined
    if (black && white) {
      const bandSlots = band.map((glyph) => ({ ...glyph, y: glyph.y - bandTop }))
      const deferBleed =
        options.deferColorBleed === true && padding > 0 && canvas.width * bandHeight >= 16384
      const encoded = colorGlyphs!.encodeColorBand(
        white,
        black,
        canvas.width,
        bandHeight,
        deferBleed ? 0 : padding,
        bandSlots,
      )
      for (const [index, glyph] of band.entries()) {
        const slot = glyphSlots.get(glyph.request.key)!
        glyphSlots.set(glyph.request.key, { ...slot, color: encoded.colored[index]! })
      }
      let deferredBleed = false
      if (encoded.colored.some(Boolean)) {
        if (deferBleed) {
          deferredBleed = true
          const w = canvas.width
          const h = bandHeight
          const range = padding
          const encodeFn = colorGlyphs!.encodeColorBand
          registerDeferredColorBleed(encoded.data, {
            white,
            black,
            width: w,
            height: h,
            pxRange: range,
            applyCpu: () => {
              encoded.data.set(encodeFn(white, black, w, h, range, []).data)
            },
          })
        }
        colorBand = { top: bandTop, height: bandHeight, data: encoded.data }
      }
      if (bandTop === 0 && bandHeight === canvas.height && !deferredBleed) {
        rasterRgbaCache.set(canvas, white)
      }
    }
    const shapeTop = shapeRows.length ? topOf(shapeRows) : undefined
    if (options.appendable) {
      // The last text row is the one the lowest-starting slot begins on; whatever reaches
      // that row or below bounds where the cursor starts and how far the row runs down.
      let x = 0
      let y = 0
      let rowHeight = 0
      for (const glyph of textRows)
        if (glyph.y > y && glyph.y + glyph.height <= textBottom) y = glyph.y
      for (const glyph of textRows) {
        const reach = glyph.y + glyph.height - y
        if (reach > 0) {
          if (glyph.x + glyph.width > x) x = glyph.x + glyph.width
          if (reach > rowHeight) rowHeight = reach
        }
      }
      appendCursors.set(glyphSlots, {
        width: canvas.width,
        height: canvas.height,
        bakeSize,
        pxRange: padding,
        colorGlyphs: options.colorGlyphs ?? 'emoji',
        bottom: textBottom,
        x,
        y,
        rowHeight,
      })
    }
    returned = true
    return {
      ...(colorBand ? { colorBand } : {}),
      ...(shapeTop !== undefined ? { shapeTop } : {}),
      canvas,
      width: canvas.width,
      height: canvas.height,
      bakeSize,
      pxRange: padding,
      glyphs: glyphSlots,
    }
  } finally {
    if (!returned) {
      canvas.width = 0
      canvas.height = 0
    }
    canvas.remove()
  }
}
