import type { DomLayoutSnapshot, TextToneModel, TextToneOptions } from '../types.js'

/** A tone with every default applied; see `TextToneOptions`. */
export interface ResolvedTextTone {
  /** `0` keeps the exact coverage of the model's outline, `1` is the browser's full conversion. */
  readonly strength: number
  /** sRGB-encoded lightness of the colour the text is read against, `0` to `1`. */
  readonly backdrop: number
  /**
   * Whether the rasterizer re-weights its mask by ink class: `1` for macOS and Windows over a
   * known backdrop. The table lifts light ink for the darker backdrop a browser then thins it
   * against, so over a backdrop nobody knows it is `0` and light ink keeps its exact coverage.
   */
  readonly table: 0 | 1
  /** Outline dilation in ems, in device pixels at most `dilationPx`; zero outside macOS. */
  readonly dilationEm: number
  readonly dilationPx: number
  /** Device pixels per em from which the dilation and the table stop; `0` when unused. */
  readonly bigPx: number
  /**
   * Whether the backdrop is certain to be drawn in the frame behind the text: the options
   * named it, or the capture draws an opaque rectangle there. Otherwise the conversion only
   * applies in a render whose frame has a backdrop of its own; see `TextTone.frame`.
   */
  readonly framed?: boolean
}

/** What a caller knows about the page when the options say `'auto'`. */
export interface TextToneContext {
  readonly model?: Exclude<TextToneModel, 'auto'> | undefined
  /** sRGB-encoded lightness of what the text is drawn over; absent while nobody knows it. */
  readonly backdrop?: number | undefined
  /** True where the caller's own opaque rectangles lie behind the text. */
  readonly framed?: boolean | undefined
}

/** What a capture knows about the backgrounds it will draw behind its own text. */
export interface TextToneCapture extends Pick<DomLayoutSnapshot, 'glyphs' | 'rects'> {
  /** Whether `rects` holds the root's own background, so the page must not add it again. */
  readonly rootRect: boolean
  /**
   * False for a root that only exists to be captured, as the hidden source of a `Text`: the
   * page behind it is not what the text is drawn over, so it is not read, and only an opaque
   * rectangle of the capture makes the backdrop known. Defaults to true.
   */
  readonly page?: boolean
  /** Already-computed style for `root`, reused to skip a redundant `getComputedStyle`. */
  readonly rootStyle?: CSSStyleDeclaration | undefined
}

type Rgb = readonly [red: number, green: number, blue: number]
type Rgba = readonly [red: number, green: number, blue: number, alpha: number]

// P(x) = x(x(C3 x + C2) + C1) approximates the sRGB decode on [0, 1], and P(1) = 1.
export const C1 = 0.012522878
export const C2 = 0.682171111
export const C3 = 0.305306011
export const LUMINANCE = [0.2126, 0.7152, 0.0722] as const

// A literal keeps callers that only read capturedRootStyles free of colour parsing.
const NAMED_COLORS: Record<string, number> = {
  black: 0x000000,
  white: 0xffffff,
  red: 0xff0000,
  green: 0x008000,
  blue: 0x0000ff,
  gray: 0x808080,
  grey: 0x808080,
  silver: 0xc0c0c0,
  yellow: 0xffff00,
  cyan: 0x00ffff,
  aqua: 0x00ffff,
  magenta: 0xff00ff,
  fuchsia: 0xff00ff,
  orange: 0xffa500,
  purple: 0x800080,
  rebeccapurple: 0x663399,
  navy: 0x000080,
  teal: 0x008080,
  maroon: 0x800000,
  olive: 0x808000,
  lime: 0x00ff00,
}

const clamp01 = (v: number): number => Math.min(1, Math.max(0, v))

function srgbToLinear(c: number): number {
  return c < 0.04045 ? c * 0.0773993808 : Math.pow(c * 0.9478672986 + 0.0521327014, 2.4)
}

/** The exact sRGB transfer function, linear to encoded; written so that white encodes to 1. */
export function srgbEncode(linear: number): number {
  const value = clamp01(linear)
  return value <= 0.0031308 ? value * 12.92 : 1 + 1.055 * (value ** (1 / 2.4) - 1)
}

const lightnessRgb = (r: number, g: number, b: number): number =>
  srgbEncode(
    LUMINANCE[0] * srgbToLinear(r) +
      LUMINANCE[1] * srgbToLinear(g) +
      LUMINANCE[2] * srgbToLinear(b),
  )
const lightnessOf = (c: Rgb): number => lightnessRgb(c[0], c[1], c[2])
const rgbFromInt = (hex: number): [number, number, number, number] => {
  const n = Math.floor(hex)
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, 1]
}
const hue = (p: number, q: number, t: number): number => {
  const u = t < 0 ? t + 1 : t > 1 ? t - 1 : t
  return u < 1 / 6 ? p + (q - p) * 6 * u : u < 0.5 ? q : u < 2 / 3 ? p + (q - p) * (4 - 6 * u) : p
}
const chVal = (c: string | undefined, max: number, def = 0): number =>
  c === undefined ? def : parseFloat(c) / (c.includes('%') ? 100 : max)

function parseStringColor(value: string): [number, number, number, number] | null {
  const s = value.trim().toLowerCase()
  const named = NAMED_COLORS[s]
  if (named !== undefined) return rgbFromInt(named)
  if (s.startsWith('#')) {
    const n = s.length - 1
    let hex = n === 3 || n === 4 || n === 6 || n === 8 ? Number('0x' + s.slice(1)) : NaN
    if (!Number.isFinite(hex)) return null
    const bits = n <= 4 ? 4 : 8
    const mask = (1 << bits) - 1
    if (n === 3 || n === 6) hex = hex * (mask + 1) + mask
    return [
      ((hex >>> (bits * 3)) & mask) / mask,
      ((hex >>> (bits * 2)) & mask) / mask,
      ((hex >>> bits) & mask) / mask,
      (hex & mask) / mask,
    ]
  }
  const m = /^(rgb|hsl)a?\(([^)]+)\)$/.exec(s)
  if (!m) return null
  const ch = m[2]!.split(/[\s,/]+/).filter(Boolean)
  if (ch.length < 3 || ch.length > 4) return null
  const a = clamp01(chVal(ch[3], 1, 1))
  if (m[1] === 'rgb') {
    const r = clamp01(chVal(ch[0], 255)),
      g = clamp01(chVal(ch[1], 255)),
      b = clamp01(chVal(ch[2], 255))
    return Number.isFinite(r + g + b + a) ? [r, g, b, a] : null
  }
  const hRaw = ch[0]!,
    h = (((parseFloat(hRaw) % 360) + 360) % 360) / 360,
    sat = clamp01(parseFloat(ch[1]!) / 100),
    l = clamp01(parseFloat(ch[2]!) / 100)
  if (/[a-z]/.test(hRaw.replace(/deg$/, '')) || !Number.isFinite(h + sat + l + a)) return null
  if (sat === 0) return [l, l, l, a]
  const q = l <= 0.5 ? l * (1 + sat) : l + sat - l * sat,
    p = 2 * l - q
  return [hue(p, q, h + 1 / 3), hue(p, q, h), hue(p, q, h - 1 / 3), a]
}

/** Encoded lightness of a colour's linear luminance: what the tone compares ink and backdrop by. */
export function toneLightness(
  color: string | number | { readonly r: number; readonly g: number; readonly b: number },
): number {
  if (typeof color === 'number') return lightnessOf(rgbFromInt(color) as unknown as Rgb)
  if (typeof color === 'object') {
    return srgbEncode(LUMINANCE[0] * color.r + LUMINANCE[1] * color.g + LUMINANCE[2] * color.b)
  }
  const parsed = parseStringColor(color)
  return parsed ? lightnessRgb(parsed[0], parsed[1], parsed[2]) : 0
}

/**
 * Applies the defaults. `false` means no conversion at all; an already resolved tone passes
 * through. `'auto'` takes what the context knows about the page: without a model the exact
 * outline, and without a backdrop white with the ink table off, whatever the model. Dark ink
 * then gains the weight it has on a white page, and light ink is neither thinned nor lifted.
 * A backdrop is known when the options name a colour or the context read one. From
 * JavaScript, `true` is the default tone and any other value that is not an object throws.
 */
export function resolveTextTone(
  options: TextToneOptions | ResolvedTextTone | false | undefined,
  context?: TextToneContext,
): ResolvedTextTone | null {
  if (options === false) return null
  if ((options as unknown) === true) options = undefined
  else if (options != null && typeof options !== 'object')
    throw new TypeError('ultra-text: tone must be an options object or false')
  if (options && 'table' in options) return options
  const requested = options?.model ?? 'auto'
  const model = requested === 'auto' ? (context?.model ?? 'outline') : requested
  const requestedBackdrop = options?.backdrop ?? 'auto'
  const backdrop =
    requestedBackdrop === 'auto' ? context?.backdrop : toneLightness(requestedBackdrop)
  const strength = options?.strength ?? 1
  const macos = model === 'macos'
  return {
    // A strength that is not a number keeps the default.
    strength: clamp01(typeof strength !== 'number' || Number.isNaN(strength) ? 1 : strength),
    backdrop: backdrop ?? 1,
    table: model === 'outline' || backdrop === undefined ? 0 : 1,
    dilationEm: macos ? 0.0058 : 0,
    dilationPx: macos ? 0.3 : 0,
    bigPx: macos ? 256 : 0,
    framed: requestedBackdrop !== 'auto' || context?.framed === true,
  }
}

/** P'(b) and P''(b) / 2: the polynomial of the conversion around a backdrop of lightness b. */
export function backdropCurve(backdrop: number): [k0: number, k1: number] {
  const k1 = C2 + 3 * C3 * backdrop
  return [C1 + backdrop * (C2 + k1), k1]
}

/**
 * The same conversion on plain numbers, for CPU callers and tests. `ink` is the encoded
 * lightness of the text colour, `coverage` the exact pixel coverage and `opacity` the ink's
 * own alpha; the result is the alpha the pixel is blended with.
 */
export function toneCoverage(
  tone: ResolvedTextTone,
  ink: number,
  coverage: number,
  opacity = 1,
): number {
  const { strength, backdrop } = tone
  const [k0, k1] = backdropCurve(backdrop)
  const delta = ink - backdrop
  const table = (strength * tone.table * Math.min(Math.floor(4 * ink), 3)) / 3
  const mask = coverage + table * coverage * (1 - coverage)
  const y = delta * mask * opacity
  return Math.min(
    1,
    opacity *
      mask *
      (1 - strength + (strength / (k0 + delta * (k1 + C3 * delta))) * (k0 + y * (k1 + C3 * y))),
  )
}

/** Source-over on sRGB-encoded values, which is how a browser composites. */
function over(below: Rgb, [red, green, blue, alpha]: Rgba): Rgb {
  const opacity = Math.min(1, alpha)
  return [
    below[0] + (red - below[0]) * opacity,
    below[1] + (green - below[1]) * opacity,
    below[2] + (blue - below[2]) * opacity,
  ]
}

/**
 * sRGB-encoded channels per colour string, null where the string could not be read. Any
 * syntax other than `rgb()` costs a canvas readback, so each string is resolved once.
 */
const parsedColors = new Map<string, [number, number, number, number]>()
let colorProbe: CanvasRenderingContext2D | null | undefined

/**
 * Resolve a CSS colour to sRGB-encoded `[r, g, b, a]` channels, or `null` for transparent /
 * unavailable probe. When `required` is true, failure to obtain a 2D probe throws instead of
 * returning `null`.
 * @internal
 */
export function parseCssColor(
  document: Document,
  value: string,
  required = false,
): [number, number, number, number] | null {
  if (!value || value === 'transparent' || value === 'rgba(0, 0, 0, 0)') return null
  let rgba = parsedColors.get(value)
  if (rgba) return rgba
  const direct = parseStringColor(value)
  if (direct) {
    rgba = direct
  } else {
    try {
      if (colorProbe === undefined || (required && !colorProbe)) {
        const canvas = document.createElement('canvas')
        canvas.width = canvas.height = 1
        colorProbe = canvas.getContext('2d', { willReadFrequently: true }) ?? null
      }
      if (!colorProbe) {
        if (required) throw new Error('collectDomSnapshot: Canvas 2D is unavailable')
        return null
      }
      colorProbe.fillStyle = '#0000'
      colorProbe.fillStyle = value
      colorProbe.clearRect(0, 0, 1, 1)
      colorProbe.fillRect(0, 0, 1, 1)
      const pixel = colorProbe.getImageData(0, 0, 1, 1).data
      rgba = [pixel[0]! / 255, pixel[1]! / 255, pixel[2]! / 255, pixel[3]! / 255]
    } catch (error) {
      colorProbe = null
      if (required) throw error
      return null
    }
  }
  if (parsedColors.size >= 1024) parsedColors.clear()
  parsedColors.set(value, rgba)
  return rgba
}

const prop = (s: CSSStyleDeclaration, k: string): string => s.getPropertyValue(k).trim()

function domBackdrop(
  root: Element,
  above: boolean,
  readRootStyle?: (view: Window) => CSSStyleDeclaration,
): readonly [Rgb, boolean] | null {
  let layer0: Rgba | undefined
  let layers: Rgba[] | undefined
  let known = false
  let image = false
  try {
    const doc = root.ownerDocument
    const view = doc.defaultView
    if (!view) return null
    const docEl = doc.documentElement
    const bodyEl = doc.body
    for (
      let el: Element | null = root;
      el;
      el =
        el.assignedSlot ??
        el.parentElement ??
        (el.getRootNode() as Partial<ShadowRoot>).host ??
        null
    ) {
      const style = el === root && readRootStyle ? readRootStyle(view) : view.getComputedStyle(el)
      const bgImg = prop(style, 'background-image')
      const hasBgImg = !!bgImg && bgImg !== 'none'
      const layer = above && el === root ? null : parseCssColor(doc, style.backgroundColor)
      if (!hasBgImg && (!layer || !(layer[3] > 0))) continue
      if (prop(style, 'display') === 'contents') continue
      if (el !== docEl && el !== bodyEl) {
        const vis = prop(style, 'visibility')
        if (
          vis === 'hidden' ||
          vis === 'collapse' ||
          prop(style, 'background-clip').includes('text') ||
          prop(style, '-webkit-background-clip').includes('text')
        ) {
          continue
        }
      }
      if (hasBgImg) image = true
      if (!layer || !(layer[3] > 0)) continue
      if (layer0 === undefined) layer0 = layer
      else (layers ??= [layer0]).push(layer)
      if (layer[3] >= 1) {
        known = !image
        break
      }
    }
  } catch {
    return null
  }
  if (layer0 === undefined) return [[1, 1, 1], known]
  return [layers ? layers.reduceRight<Rgb>(over, [1, 1, 1]) : over([1, 1, 1], layer0), known]
}

function captureBackdrop(
  base: Rgb | null,
  { glyphs, rects }: TextToneCapture,
): readonly [number | undefined, boolean, boolean] {
  const baseLightness = base ? lightnessOf(base) : undefined
  if (!rects.length || !glyphs.length) return [baseLightness, false, true]
  let painted = rects
  for (let i = 1; i < rects.length; i++) {
    if (rects[i]!.z < rects[i - 1]!.z) {
      painted = [...rects].sort((a, b) => a.z - b.z)
      break
    }
  }
  const samples = Math.min(glyphs.length, 512)
  const useMask = painted.length <= 32
  const stacks = new Map<number | string, [number | undefined, boolean, number, number]>()
  let half = 0
  let prevColor: readonly [number, number, number, number] | undefined
  let prevLift = 0
  for (let sample = 0; sample < samples; sample++) {
    const g = glyphs[Math.floor((sample * glyphs.length) / samples)]!
    if (g.shapeGroup !== undefined) continue
    const x = g.originX + g.advance / 2
    const y = g.lineBottom + g.fontSize / 2
    let key: number | string = useMask ? 0 : ''
    let color = base
    let framed = false
    for (let i = 0; i < painted.length; i++) {
      const p = painted[i]!
      if (p.z > g.z) break
      const r = p.rect
      if (x < r[0] || x > r[2] || y < r[1] || y > r[3]) continue
      if (typeof key === 'number') key |= 1 << i
      else key += `${i},`
      const c = p.color
      if (c[3] >= 1) {
        framed = true
        color = [c[0], c[1], c[2]]
      } else if (color) color = over(color, c)
    }
    let stack = stacks.get(key)
    if (!stack) {
      stacks.set(key, (stack = [color ? lightnessOf(color) : undefined, framed, 0, 0]))
    }
    stack[2] += g.fontSize
    half += g.fontSize / 2
    const gc = g.color
    if (gc !== prevColor) {
      prevColor = gc
      prevLift = Math.min(Math.floor(4 * lightnessOf(gc as unknown as Rgb)), 3)
    }
    stack[3] += g.fontSize * prevLift
  }
  for (const stack of [...stacks.values()].sort((a, b) => (a[0] ?? 1) - (b[0] ?? 1))) {
    if ((half -= stack[2]) <= 0) {
      let lift = 0
      let here = 0
      for (const o of stacks.values()) {
        lift += o[3]
        if (Math.abs((o[0] ?? 1) - (stack[0] ?? 1)) <= 0.25) here += o[3]
      }
      return [stack[0], stack[1], here * 2 >= lift]
    }
  }
  return [baseLightness, false, true]
}

function domModel(
  root: Element,
  readRootStyle?: (view: Window) => CSSStyleDeclaration,
): Exclude<TextToneModel, 'auto'> {
  try {
    const view = root.ownerDocument.defaultView
    if (!view) return 'outline'
    const nav = view.navigator as
      | {
          readonly platform?: string
          readonly maxTouchPoints?: number
          readonly userAgentData?: { readonly platform?: string }
        }
      | undefined
    if (!nav) return 'outline'
    const brand = nav.userAgentData?.platform
    const plat = nav.platform ?? ''
    if (plat ? plat.startsWith('Win') : brand === 'Windows') return 'windows'
    if (
      plat
        ? !(plat.startsWith('Mac') && (brand === 'macOS' || (nav.maxTouchPoints ?? 0) <= 1))
        : brand !== 'macOS'
    ) {
      return 'outline'
    }
    const style = readRootStyle ? readRootStyle(view) : view.getComputedStyle(root)
    const ws = prop(style, '-webkit-font-smoothing').toLowerCase()
    if (ws === 'antialiased' || ws === 'none') return 'outline'
    if (prop(style, '-moz-osx-font-smoothing').toLowerCase() === 'grayscale') return 'outline'
    return prop(style, 'text-rendering').toLowerCase() === 'geometricprecision'
      ? 'outline'
      : 'macos'
  } catch {
    return 'outline'
  }
}

/** Root styles recorded during `collectDomSnapshot` (keyed by `snapshot.glyphs`) to avoid re-reading. */
export const capturedRootStyles = new WeakMap<object, readonly [Element, CSSStyleDeclaration]>()

/**
 * Resolves a `tone` option against the page that holds `root`: `'auto'` values come from the
 * platform, the root's computed CSS and the backgrounds behind the text, which are the
 * rectangles of `capture` over the page, or the page alone without one. A backdrop that
 * cannot be read stays unknown, which `resolveTextTone` shows as white with the ink table
 * off: a page without computed styles, one whose backgrounds hold no opaque colour or put an
 * image in front of it, or a capture that is not drawn over its page and has no opaque
 * rectangle behind its text. The exact outline has no table, so it takes the colour the page
 * most likely shows. Reads computed styles, so it belongs to a capture, never to the render
 * loop; an explicit model and backdrop read nothing, and `false` resolves to null.
 */
export function resolveDomTextTone(
  root: Element,
  option: TextToneOptions | false | undefined,
  capture?: TextToneCapture,
): ResolvedTextTone | null {
  if (option === false) return null
  const auto = (value: unknown): boolean => (value ?? 'auto') === 'auto'
  const cachedEntry =
    !capture?.rootStyle && capture ? capturedRootStyles.get(capture.glyphs) : undefined
  let sharedRootStyle =
    capture?.rootStyle ?? (cachedEntry?.[0] === root ? cachedEntry[1] : undefined)
  const readRootStyle = (view: Window): CSSStyleDeclaration =>
    (sharedRootStyle ??= view.getComputedStyle(root))
  const model = auto(option?.model) ? domModel(root, readRootStyle) : undefined
  let backdrop: number | undefined
  let framed = false
  let table = true
  if (auto(option?.backdrop)) {
    const read =
      capture?.page === false ? null : domBackdrop(root, !!capture?.rootRect, readRootStyle)
    const page = read && (read[1] || (model ?? option?.model) === 'outline') ? read[0] : null
    if (capture) [backdrop, framed, table] = captureBackdrop(page, capture)
    else backdrop = page ? lightnessOf(page) : undefined
  }
  const tone = resolveTextTone(option, { model, backdrop, framed })
  return tone && !table ? { ...tone, table: 0 } : tone
}
