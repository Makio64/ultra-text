import type { ColorGlyphMode, GlyphRequest } from '../types.js'
import type { setShapingContext } from './browserShaping.js'
import { isEmojiCandidate, isEmojiGrapheme } from './clusters.js'

export type ShapingContext = typeof setShapingContext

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
  const percentage = Number.parseFloat(value)
  // A canvas takes the CSS keywords as they are, and ignores anything else.
  return Number.isNaN(percentage)
    ? (value as CanvasFontStretch)
    : CANVAS_FONT_STRETCHES.reduce((a, b) =>
        Math.abs(b[1] - percentage) < Math.abs(a[1] - percentage) ? b : a,
      )[0]
}

/** Shared atlas compatibility and raster candidacy rule. */
export function isColorCandidate(request: GlyphRequest, mode: ColorGlyphMode = 'emoji'): boolean {
  if (request.shape) return request.shape.bitmap === true
  return mode === 'all' || (mode === 'emoji' && isEmojiCandidate(request.character))
}

/** @internal Predict colour before choosing canvas backing. A bare © or ↗ usually uses text ink.
 * An actual colour band still takes precedence after the raster is packed. */
export function needsGpuEncoder(
  requests: readonly GlyphRequest[],
  mode: ColorGlyphMode = 'emoji',
): boolean {
  return requests.some(
    ({ shape, character }) =>
      !!shape || mode === 'all' || (mode === 'emoji' && isEmojiGrapheme(character)),
  )
}

/**
 * @internal Safari reports the original letter's bounds for a font substitution. A variation
 * selector makes it measure the substitute without requesting another script's web font.
 * Its metrics also omit the 14-degree slant applied to fonts without italics.
 *
 * Text turned a quarter turn about its pen origin, clockwise (`90`), its top facing right and its
 * advance running down, or counter-clockwise (`-90`), advances nothing across; its font box is
 * its ink.
 */
export function measureLetter(
  context: CanvasRenderingContext2D,
  { character, font, rotation, shaping }: GlyphRequest,
): TextMetrics {
  const safari = !('lang' in context)
  const metrics = context.measureText(
    // Without features, both are `normal`.
    safari && !shaping && font.featureSettings !== font.variant ? `${character}\ufe0d` : character,
  )
  const slant = safari && font.style !== 'normal' ? 0.25 : 0
  if (!rotation && !slant) return metrics
  const a = metrics.actualBoundingBoxAscent || 0
  const d = metrics.actualBoundingBoxDescent || 0
  const l = (metrics.actualBoundingBoxLeft || 0) + d * slant
  const r = (metrics.actualBoundingBoxRight || 0) + a * slant
  const [left, right, ascent, descent] = rotation
    ? rotation === 90
      ? [d, a, l, r]
      : [a, d, r, l]
    : [l, r, a, d]
  return {
    width: rotation ? 0 : metrics.width,
    actualBoundingBoxLeft: left,
    actualBoundingBoxRight: right,
    actualBoundingBoxAscent: ascent,
    actualBoundingBoxDescent: descent,
    fontBoundingBoxAscent: rotation ? ascent : metrics.fontBoundingBoxAscent,
    fontBoundingBoxDescent: rotation ? descent : metrics.fontBoundingBoxDescent,
  } as TextMetrics
}

const withOpticalSize = (settings: string, size: number | undefined): string =>
  size ? `${settings === 'normal' ? '' : `${settings},`}"opsz" ${size}` : settings

/** An offscreen canvas has no element. */
const elementStyle = ({ canvas }: CanvasRenderingContext2D): CSSStyleDeclaration | undefined =>
  (canvas as Partial<HTMLCanvasElement> | undefined)?.style

/** @internal What a canvas takes from its element, and reads as `font` is set. */
export const elementSettings = (font: GlyphRequest['font']) =>
  [
    ['font-feature-settings', font.featureSettings],
    ['font-variation-settings', withOpticalSize(font.variationSettings, font.opticalSize)],
    // `none` stands alone in the shorthand.
    ['font-variant', font.variant.replace('none ', 'no-common-ligatures no-contextual ')],
    // Chrome and Firefox have an attribute for it, Safari only the element.
    ['font-stretch', font.stretch === '100%' ? 'normal' : font.stretch],
  ] as const

/** @internal Whether only a canvas with an element draws a font as the page does. */
export const hasSettings = (font: GlyphRequest['font']): boolean =>
  elementSettings(font).some(([, value]) => value !== 'normal')

/**
 * Apply the same locale to Canvas 2D, its HTML fallback and offscreen measurement. Safari has
 * only the element's, and picks the fonts of a language as `font` is set. True where it changed:
 * the font has to be set again then.
 */
export function setCanvasLanguage(context: CanvasRenderingContext2D, language = ''): boolean {
  const canvas = context.canvas as HTMLCanvasElement | undefined
  const own = 'lang' in context
  // Neither 'inherit' nor, in Firefox, '': an offscreen canvas would take the page's language.
  if (own) language ||= 'und'
  if ((own ? context.lang : (canvas?.lang ?? language)) === language) return false
  if (canvas && 'lang' in canvas) canvas.lang = language
  // Safari ignores a string equal to the last one. Chrome looks its font up again by the string
  // alone, without the element's settings, and remembers that: let it be this one.
  context.font = '1px a'
  if (own) context.lang = language
  return true
}

/** Sets a font whose settings the canvas's element already has. */
export function setCanvasFont(context: CanvasRenderingContext2D, font: GlyphRequest['font']): void {
  let { canvasFont } = font
  if (elementStyle(context)) {
    // Chrome keeps the font it found for a string: a comment tells the element's settings apart.
    for (const [, value] of elementSettings(font))
      if (value !== 'normal') canvasFont += `/*${value}*/`
  }
  context.font = canvasFont
  // A font takes the last two back to normal. Where a canvas has no such attribute, they do nothing.
  const attributes = {
    fontKerning: font.kerning,
    fontStretch: canvasFontStretch(font.stretch),
    fontVariantCaps: /\S+-caps|unicase/.exec(font.variant)?.[0] ?? 'normal',
  }
  for (const [name, value] of Object.entries(attributes))
    if (Reflect.get(context, name) !== value) Reflect.set(context, name, value)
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
    if (!lastFont) {
      context.textAlign = 'left'
      // A plain append can reuse the canvas of a right-to-left run.
      if (!shaping && context.direction === 'rtl') context.direction = 'inherit'
      if (!shaping && /[1-9]/.test(context.letterSpacing + context.wordSpacing))
        context.letterSpacing = context.wordSpacing = '0px'
    }
    let changed = lastFont?.canvasFont !== font.canvasFont || lastFont.kerning !== font.kerning
    const style = elementStyle(context)
    if (style) {
      const last = lastFont && elementSettings(lastFont)
      elementSettings(font).forEach(([name, value], i) => {
        // The first font writes them all: a canvas in use may still hold another's.
        if (value === last?.[i]![1]) return
        style.setProperty(name, value, 'important')
        changed = true
      })
    } else if (!shaping && (font.variant === 'none' || lastFont?.variant === 'none')) {
      // In Chrome even subpixel spacing disables ligatures and contextual alternates, as
      // font-variant: none does. Reset this when returning to ordinary text on the same canvas.
      context.letterSpacing = font.variant === 'none' ? '1e-9px' : '0px'
    }
    // After the settings: each font that is set reads the element's style again.
    if (!shaping && !request.shaping && setCanvasLanguage(context, font.language)) changed = true
    if (changed) setCanvasFont(context, font)
  }
  shaping?.(context, request)
  return font
}

/**
 * The bake canvas. Font smoothing follows the canvas element's computed style, and only while
 * the element is in a document: there it is turned off, in every engine, so a mask is the
 * outline itself. Everything else a page would hand down (spacing, font features and
 * variations, direction, language) is cut off, so the mask stays what a detached canvas draws.
 * WebKit keeps the element's own `lang` in `-webkit-locale`, which `all` would reset too.
 * The caller takes it out of the document again.
 * Shared with the atlas append path and the outline tracer.
 */
export function createCanvas(document: Document): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = 1
  canvas.height = 1
  canvas.style.cssText =
    'all:initial!important;-webkit-locale:revert-layer!important;display:none!important;direction:ltr!important;-webkit-font-smoothing:antialiased!important;-moz-osx-font-smoothing:grayscale!important;'
  canvas.dir = 'ltr'
  canvas.lang = ''
  document.documentElement.append(canvas)
  return canvas
}

/** @internal The width of `character` on a canvas of its own, with every setting of its font. */
export function measureWidth(
  document: Document,
  font: GlyphRequest['font'],
  character: string,
): number {
  const canvas = createCanvas(document)
  const context = canvas.getContext('2d')!
  const request = { key: '', character, font }
  setFontContext(context, request, undefined, null)
  const { width } = measureLetter(context, request)
  canvas.remove()
  return width
}

/**
 * @internal The optical size that draws a font, set at the bake size, with the letters the page
 * has at its own size, or 0 where they are the same. Apple's system font changes at
 * each pixel from 19 to 28 px. Above that range, share letters in quarter-octave steps.
 */
export function measureOpticalSize(document: Document, font: GlyphRequest['font']): number {
  const { size } = font
  const opticalSize =
    size < 19
      ? 17
      : Math.round(size < 28.5 ? size : 17 * 2 ** (Math.round(Math.log2(size / 17) * 4) / 4))
  return measureWidth(document, font, 'n') === measureWidth(document, { ...font, opticalSize }, 'n')
    ? 0
    : opticalSize
}

const isRealFn = (fn: unknown): fn is object => typeof fn === 'function' && !('mock' in fn)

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

/** When the text of a font that is still loading stops waiting for it. */
const blockEnds = new WeakMap<FontFace, number>()
const warnedFamilies = new Set<string>()
/** @internal Counts the waits that ended with a web font still on its way. */
export let lateFonts = 0

/**
 * @internal Waits for web fonts as a page does: until `pending` settles, for 3 s at most from
 * the first wait for a font. Text whose font failed or did not answer is then drawn in its CSS
 * fallback font. An abort rejects at once.
 */
export async function settleFonts(
  document: Document,
  signals: readonly (AbortSignal | undefined)[],
  pending: unknown = (document.fonts as FontFaceSet | undefined)?.ready,
): Promise<void> {
  const now = performance.now()
  let until = 0
  for (const face of Array.from((document.fonts as FontFaceSet | undefined) ?? [])) {
    if (face.status !== 'loading') continue
    const end = blockEnds.get(face) ?? now + 3000
    blockEnds.set(face, end)
    until = Math.max(until, end)
  }
  let timer: ReturnType<typeof setTimeout> | undefined
  let end!: () => void
  await new Promise<void>((resolve) => {
    end = resolve
    timer = setTimeout(end, until ? until - now : 3000)
    for (const signal of signals) {
      if (signal?.aborted) end()
      signal?.addEventListener('abort', end)
    }
    Promise.resolve(pending).then(end, end)
  })
  clearTimeout(timer)
  for (const signal of signals) signal?.removeEventListener('abort', end)
  for (const signal of signals) signal?.throwIfAborted()
  if ((document.fonts as FontFaceSet | undefined)?.status === 'loading') lateFonts++
}

/**
 * Loads every face the text requests draw with, or settles for the fallback font of those that
 * fail or take too long; shared with the outline tracer.
 */
export async function waitForFonts(
  document: Document,
  requests: readonly GlyphRequest[],
  signal?: AbortSignal,
): Promise<void> {
  signal?.throwIfAborted()
  const fonts = document.fonts as FontFaceSet | undefined
  if (!fonts || allFontsLoaded(document)) return
  const byFont = new Map<string, { font: string; text: string; family: string }>()
  for (const { font, character, shape } of requests) {
    if (shape) continue
    const current = byFont.get(font.key)
    if (current) current.text += character
    else byFont.set(font.key, { font: font.canvasFont, text: character, family: font.family })
  }
  const ok = fonts.status === 'loaded' && !('mock' in (fonts as { load: object }).load)
  const missing = new Set(byFont.values())
  await settleFonts(
    document,
    [signal],
    Promise.all(
      Array.from(missing, (i): unknown => {
        try {
          if (ok && fonts.check(i.font, i.text)) return missing.delete(i)
        } catch {
          // Load below when check rejects an uncommon font shorthand.
        }
        return fonts.load(i.font, i.text).then(
          () => missing.delete(i),
          // Another face of the same text may still be on its way.
          () => fonts.ready,
        )
      }),
    ),
  )
  for (const { family } of missing) {
    if (!warnedFamilies.has(family)) {
      console.warn(`ultra-text: web font not loaded, using the fallback of ${family}`)
    }
    warnedFamilies.add(family)
  }
}

/**
 * @internal Reads the first layout of a text. Reading it is what asks for its web fonts, so a
 * layout read while they load is the fallback font's, and is read again once one has arrived.
 */
export async function readFirstLayout<T extends { readonly requests: readonly GlyphRequest[] }>(
  source: HTMLElement,
  read: () => T | Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  const layout = await read()
  const document = source.ownerDocument
  const fonts = document.fonts as FontFaceSet | undefined
  if (fonts?.status !== 'loading') return layout
  const loaded = (): number => Array.from(fonts).filter((face) => face.status === 'loaded').length
  const before = loaded()
  await waitForFonts(document, layout.requests, signal)
  return loaded() === before || !source.isConnected ? layout : read()
}

let sharedOffscreenMeasure: OffscreenCanvasRenderingContext2D | null | undefined

const nativeFnCache = new WeakMap<object, boolean>()
/** @internal */
export function isNativeFn(fn: unknown): boolean {
  if (!isRealFn(fn)) return false
  let cached = nativeFnCache.get(fn)
  if (cached === undefined) {
    cached = Function.prototype.toString.call(fn).includes('[native')
    nativeFnCache.set(fn, cached)
  }
  return cached
}

const hasCanvasContext = (ctor: typeof HTMLCanvasElement): boolean =>
  isRealFn(Object.getOwnPropertyDescriptor(ctor.prototype, 'getContext')?.value)

/** @internal Only keep scratch canvases when the document has an unmocked native canvas. */
export function isNativeCanvas(document: Document): boolean {
  const ctor = document.defaultView?.HTMLCanvasElement
  return (
    !!ctor && hasCanvasContext(ctor) && Function.prototype.toString.call(ctor).includes('[native')
  )
}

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
    !isNativeFn(Offscreen)
  ) {
    return false
  }
  return hasCanvasContext(view.HTMLCanvasElement)
}

/** @internal Shared OffscreenCanvas measurement context (without `willReadFrequently`) when native. */
export function createSharedMeasureContext(
  document: Document,
  nativeOnly = false,
  requests?: readonly GlyphRequest[],
  chromeCpu = false,
): CanvasRenderingContext2D | null {
  const view = document.defaultView
  if (view && isNativeMeasureBrowser(document)) {
    if (sharedOffscreenMeasure === undefined) {
      try {
        sharedOffscreenMeasure = new view.OffscreenCanvas(1, 1).getContext('2d')
      } catch {
        // Native constructor exposed but no 2D backing available.
        sharedOffscreenMeasure = null
      }
    }
    if (sharedOffscreenMeasure) {
      // Font settings and, in Safari, a language need an element: measure on the bake canvas then.
      const plain = !('lang' in sharedOffscreenMeasure)
      let last: GlyphRequest['font'] | undefined
      for (const { font } of requests ?? []) {
        if (font === last) continue
        last = font
        if (plain && font.language) return null
        const noLigatures =
          chromeCpu && font.variant === 'none' && 'letterSpacing' in sharedOffscreenMeasure
        if (hasSettings(noLigatures ? { ...font, variant: 'normal' } : font)) return null
      }
      if ('direction' in sharedOffscreenMeasure)
        sharedOffscreenMeasure.direction = chromeCpu ? 'ltr' : 'inherit'
      if ('lang' in sharedOffscreenMeasure) sharedOffscreenMeasure.lang = 'inherit'
      if ('letterSpacing' in sharedOffscreenMeasure) sharedOffscreenMeasure.letterSpacing = '0px'
      sharedOffscreenMeasure.textAlign = 'left'
      sharedOffscreenMeasure.textBaseline = 'alphabetic'
      return sharedOffscreenMeasure as unknown as CanvasRenderingContext2D
    }
  }
  return nativeOnly ? null : document.createElement('canvas').getContext('2d')
}
