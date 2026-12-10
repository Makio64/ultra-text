import type { ColorGlyphMode, GlyphRequest } from '../types.js'
import type { setShapingContext } from './browserShaping.js'
import { isEmojiCandidate } from './clusters.js'

export type ShapingContext = typeof setShapingContext

interface CanvasFontContext extends CanvasRenderingContext2D {
  fontKerning: CanvasFontKerning
  fontStretch: CanvasFontStretch
  fontVariantCaps: CanvasFontVariantCaps
  letterSpacing: string
  wordSpacing: string
}

const CANVAS_FONT_STRETCHES = [
  ['ultra-condensed', 50],
  ['extra-condensed', 62.5],
  ['condensed', 75],
  ['semi-condensed', 87.5],
  ['normal', 100],
  ['semi-expanded', 112.5],
  ['expanded', 125],
  ['extra-expanded', 150],
  ['ultra-expanded', 200],
] as const satisfies readonly (readonly [CanvasFontStretch, number])[]

function canvasFontStretch(value: string): CanvasFontStretch {
  if (value === '100%' || value === 'normal') return 'normal'
  const percentage = Number.parseFloat(value)
  if (!Number.isFinite(percentage)) {
    return CANVAS_FONT_STRETCHES.find(([name]) => name === value)?.[0] ?? 'normal'
  }
  return CANVAS_FONT_STRETCHES.reduce((a, b) =>
    Math.abs(b[1] - percentage) < Math.abs(a[1] - percentage) ? b : a,
  )[0]
}

/** Shared atlas compatibility and raster candidacy rule. */
export function isColorCandidate(request: GlyphRequest, mode: ColorGlyphMode = 'emoji'): boolean {
  if (request.shape) return request.shape.bitmap === true
  return mode === 'all' || (mode === 'emoji' && isEmojiCandidate(request.character))
}

/**
 * @internal The metrics of text turned a quarter turn about its pen origin: clockwise (`90`),
 * its top facing right and its advance running down, or counter-clockwise (`-90`). Turned text
 * advances nothing across; its font box is its ink.
 */
export function turnedMetrics(metrics: TextMetrics, rotation: 90 | -90 | undefined): TextMetrics {
  if (rotation === undefined) return metrics
  const l = metrics.actualBoundingBoxLeft || 0
  const r = metrics.actualBoundingBoxRight || 0
  const a = metrics.actualBoundingBoxAscent || 0
  const d = metrics.actualBoundingBoxDescent || 0
  const [left, right, ascent, descent] = rotation === 90 ? [d, a, l, r] : [a, d, r, l]
  return {
    width: 0,
    actualBoundingBoxLeft: left,
    actualBoundingBoxRight: right,
    actualBoundingBoxAscent: ascent,
    actualBoundingBoxDescent: descent,
    fontBoundingBoxAscent: ascent,
    fontBoundingBoxDescent: descent,
  } as TextMetrics
}

/** The bake canvas's font state for a request, shared with the outline tracer. */
export function setFontContext(
  context: CanvasRenderingContext2D,
  request: GlyphRequest,
  shaping: ShapingContext | undefined,
  lastFont: GlyphRequest['font'] | null,
): GlyphRequest['font'] {
  const { font } = request
  if (lastFont !== font) {
    const extended: CanvasFontContext = context
    if (!lastFont) {
      context.textAlign = 'left'
      context.font = font.canvasFont
    } else if (lastFont.canvasFont !== font.canvasFont) context.font = font.canvasFont
    if ('fontKerning' in extended && font.kerning !== (lastFont?.kerning ?? 'auto'))
      extended.fontKerning = font.kerning as CanvasFontKerning
    if ('fontStretch' in extended && font.stretch !== (lastFont?.stretch ?? 'normal'))
      extended.fontStretch = canvasFontStretch(font.stretch)
    if ('fontVariantCaps' in extended && font.variant !== (lastFont?.variant ?? 'normal'))
      extended.fontVariantCaps =
        font.variant === 'normal'
          ? 'normal'
          : ((/\b(?:(?:all-)?(?:small|petite)-caps|unicase|titling-caps)\b/.exec(
              font.variant,
            )?.[0] ?? 'normal') as CanvasFontVariantCaps)
  }
  shaping?.(context, request)
  return font
}

/**
 * The bake canvas. Font smoothing follows the canvas element's computed style, and only while
 * the element is in a document: there it is turned off, in every engine, so a mask is the
 * outline itself. Everything else a page would hand down (spacing, font features and
 * variations, direction, language) is cut off, so the mask stays what a detached canvas draws.
 * The caller takes it out of the document again.
 * Shared with the atlas append path and the outline tracer.
 */
export function createCanvas(document: Document): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = 1
  canvas.height = 1
  canvas.style.cssText =
    'all:initial!important;display:none!important;direction:ltr!important;-webkit-font-smoothing:antialiased!important;-moz-osx-font-smoothing:grayscale!important;'
  canvas.dir = 'ltr'
  canvas.lang = ''
  document.documentElement.append(canvas)
  return canvas
}

const isRealFn = (fn: unknown): boolean => typeof fn === 'function' && !('mock' in fn)

/** @internal True when the document has a FontFaceSet whose registered faces are all loaded. */
export function allFontsLoaded(document: Document): boolean {
  const fonts = document.fonts as FontFaceSet | undefined
  if (fonts?.status !== 'loaded') return false
  const faceSet = fonts as {
    load?: unknown
    check?: unknown
    [Symbol.iterator]?: unknown
  }
  if (
    !isRealFn(faceSet.load) ||
    !isRealFn(faceSet.check) ||
    typeof faceSet[Symbol.iterator] !== 'function'
  ) {
    return false
  }
  for (const face of fonts as Iterable<FontFace>) {
    if (face.status !== 'loaded') return false
  }
  return true
}

/** Loads every face the text requests draw with; shared with the outline tracer. */
export async function waitForFonts(
  document: Document,
  requests: readonly GlyphRequest[],
  signal?: AbortSignal,
): Promise<void> {
  signal?.throwIfAborted()
  const fonts = document.fonts as FontFaceSet | undefined
  if (!fonts || allFontsLoaded(document)) return
  const byFont = new Map<string, { font: string; text: string }>()
  for (const request of requests) {
    if (request.shape) continue
    const current = byFont.get(request.font.key)
    if (current) current.text += request.character
    else byFont.set(request.font.key, { font: request.font.canvasFont, text: request.character })
  }
  const ok = fonts.status === 'loaded' && !('mock' in (fonts as { load: object }).load)
  await Promise.all(
    Array.from(byFont.values(), (i) => {
      try {
        if (ok && fonts.check(i.font, i.text)) return
      } catch {
        // Load below when check rejects an uncommon font shorthand.
      }
      return fonts.load(i.font, i.text)
    }) as Promise<unknown>[],
  )
  signal?.throwIfAborted()
}

let sharedOffscreenMeasure: OffscreenCanvasRenderingContext2D | null | undefined

/** @internal True in real browsers with native OffscreenCanvas and unmocked Canvas2D getContext. */
export function isNativeMeasureBrowser(document: Document): boolean {
  const view = document.defaultView
  if (!view) return false
  const fonts = document.fonts as FontFaceSet | undefined
  const Offscreen = (view as { OffscreenCanvas?: { prototype?: unknown } }).OffscreenCanvas
  if (
    !('CanvasRenderingContext2D' in view) ||
    !Offscreen?.prototype ||
    fonts?.status !== 'loaded' ||
    !Function.prototype.toString.call(Offscreen).includes('[native')
  ) {
    return false
  }
  return isRealFn(
    Object.getOwnPropertyDescriptor(view.HTMLCanvasElement.prototype, 'getContext')?.value,
  )
}

/** @internal Shared OffscreenCanvas measurement context (without `willReadFrequently`) when native. */
export function createSharedMeasureContext(
  document: Document,
  nativeOnly = false,
): CanvasRenderingContext2D | null {
  const view = document.defaultView
  if (view && isNativeMeasureBrowser(document)) {
    if (sharedOffscreenMeasure === undefined) {
      sharedOffscreenMeasure = new (
        view as Window & { OffscreenCanvas: typeof OffscreenCanvas }
      ).OffscreenCanvas(1, 1).getContext('2d')
    }
    if (sharedOffscreenMeasure) {
      if ('letterSpacing' in sharedOffscreenMeasure) sharedOffscreenMeasure.letterSpacing = '0px'
      sharedOffscreenMeasure.textAlign = 'left'
      sharedOffscreenMeasure.textBaseline = 'alphabetic'
      return sharedOffscreenMeasure as unknown as CanvasRenderingContext2D
    }
  }
  return nativeOnly ? null : document.createElement('canvas').getContext('2d')
}
