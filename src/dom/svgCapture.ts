import type {
  DomSvgOptions,
  FontStyleSnapshot,
  GlyphLayout,
  GlyphRequest,
  GlyphShapePath,
  GlyphShapeStroke,
  TextBlockLayout,
  WindfoilAffine,
} from '../types.js'

type Box = readonly [number, number, number, number]
type Color = readonly [number, number, number, number]
interface Layer {
  paths: GlyphShapePath[]
  color: Color
  bounds: Box
  clip?: Box
}
export interface SvgCaptureContext {
  readonly style: (element: Element) => CSSStyleDeclaration
  readonly opacity: (element: Element) => number
  readonly displayNone: (element: Element) => boolean
  readonly ignored: (element: Element) => boolean
  readonly color: (value: string, opacity: number) => [number, number, number, number]
  readonly requests: Map<string, GlyphRequest>
  readonly rootLeft: number
  readonly rootBottom: number
  readonly invScale: number
  readonly options: Readonly<DomSvgOptions>
  readonly budget: { pathData: number }
}
export interface SvgCapture {
  readonly box: Box
  readonly layers: readonly { readonly key: string; readonly color: Color; readonly clip?: Box }[]
  readonly overflow: boolean
}
const FONT: FontStyleSnapshot = {
  key: 'svg',
  canvasFont: '1000px sans-serif',
  family: 'sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'none',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'none',
  size: 1000,
}
const IDENTITY: WindfoilAffine = [1, 0, 0, 1, 0, 0]
function multiply(a: WindfoilAffine, b: WindfoilAffine): WindfoilAffine {
  return [
    a[0] * b[0] + a[2] * b[1],
    a[1] * b[0] + a[3] * b[1],
    a[0] * b[2] + a[2] * b[3],
    a[1] * b[2] + a[3] * b[3],
    a[0] * b[4] + a[2] * b[5] + a[4],
    a[1] * b[4] + a[3] * b[5] + a[5],
  ]
}
function matrix(value: DOMMatrix): WindfoilAffine {
  return [value.a, value.b, value.c, value.d, value.e, value.f]
}
/** `transform`, then the element's own. `consolidate()` would rewrite the page in Firefox. */
function withOwn(transform: WindfoilAffine, element: Element): WindfoilAffine {
  for (const own of (element as Partial<SVGGraphicsElement>).transform?.baseVal ?? [])
    transform = multiply(transform, matrix(own.matrix))
  return transform
}
function policy(element: Element, context: SvgCaptureContext, reason: string): void {
  if (context.options.unsupported === 'error')
    throw new Error(`SVG capture <${element.localName}>: ${reason}`)
}
export function resolveSvgOptions(value: boolean | DomSvgOptions): DomSvgOptions {
  const options = typeof value === 'object' ? value : {}
  if (options.selector !== undefined && !options.selector.trim())
    throw new RangeError('svg.selector must be non-empty')
  if (
    options.maxPathData !== undefined &&
    (!Number.isSafeInteger(options.maxPathData) || options.maxPathData <= 0)
  )
    throw new RangeError('svg.maxPathData must be a positive integer')
  if (options.unsupported !== undefined && !['skip', 'error'].includes(options.unsupported))
    throw new RangeError('Invalid svg.unsupported policy')
  if (options.render !== undefined && !['bitmap'].includes(options.render))
    throw new RangeError('Invalid svg.render mode')
  return options
}
/** Width and height of a viewport in its own units: what percentages in it refer to. */
type Port = readonly [number, number]

/** 100 % of a geometry property: a side of the viewport or, for `r`, its diagonal. */
function fullLength(port: Port, name: string): number {
  return name === 'r' ? Math.hypot(...port) / Math.SQRT2 : port[/[xw]/.test(name) ? 0 : 1]
}
/**
 * A geometry property in user units, or `missing` where the page does not give it. Without a
 * `style` only the attribute counts, as for the place and size of a viewport.
 */
function numberOf(
  element: Element,
  style: CSSStyleDeclaration | null,
  name: string,
  port: Port,
  missing = 0,
): number {
  const css = style?.getPropertyValue(name)
  if (missing && css === 'auto') return missing
  const animated = (element as unknown as Record<string, { animVal?: { value?: number } }>)[name]
    ?.animVal?.value
  const value = css && css !== 'auto' ? css : (element.getAttribute(name) ?? '')
  const number = Number.parseFloat(value)
  if (Number.isNaN(number)) return missing || (animated ?? 0)
  if (value.endsWith('%')) return (number * fullLength(port, name)) / 100
  // An attribute can have a unit. `animVal` is in user units.
  return value === css ? number : (animated ?? number)
}
function parseShape(
  element: Element,
  style: CSSStyleDeclaration,
  port: Port,
  boxOut: number[] | null,
  used = false,
): string | null {
  if (boxOut) boxOut[4] = 0
  // Some browsers compute `width="50%"` to pixels, of the viewport where the element stands. What
  // a `use` draws is in another one, so there the percentage counts as it is written.
  const written = (name: string) => used && element.getAttribute(name)?.endsWith('%')
  const n = (name: string, missing?: number) =>
    numberOf(element, written(name) ? null : style, name, port, missing)
  // A radius that is not given, or negative, is the other one.
  const radius = (name: string, other: string) => {
    const own = n(name, -1)
    return own < 0 ? n(other, -1) : own
  }
  const name = element.localName
  if (name === 'path') {
    const css = style.getPropertyValue('d')
    return /^path\(["']/.test(css) ? css.slice(6, -2) : (element.getAttribute('d') ?? '')
  }
  if (name === 'line') {
    const x1 = n('x1')
    const y1 = n('y1')
    const x2 = n('x2')
    const y2 = n('y2')
    if (boxOut) {
      boxOut[0] = Math.min(x1, x2)
      boxOut[1] = Math.min(y1, y2)
      boxOut[2] = Math.abs(x2 - x1)
      boxOut[3] = Math.abs(y2 - y1)
      boxOut[4] = 1
    }
    return `M${x1} ${y1}L${x2} ${y2}`
  }
  if (name === 'polygon' || name === 'polyline') {
    const points = element.getAttribute('points')?.trim() ?? ''
    return points ? `M${points}${name === 'polygon' ? 'Z' : ''}` : ''
  }
  if (name === 'circle' || name === 'ellipse') {
    const x = n('cx')
    const y = n('cy')
    const rx = name === 'circle' ? n('r') : radius('rx', 'ry')
    const ry = name === 'circle' ? rx : radius('ry', 'rx')
    if (rx <= 0 || ry <= 0) return ''
    if (boxOut) {
      boxOut[0] = x - rx
      boxOut[1] = y - ry
      boxOut[2] = 2 * rx
      boxOut[3] = 2 * ry
      boxOut[4] = 1
    }
    return `M${x - rx} ${y}a${rx} ${ry} 0 1 0 ${2 * rx} 0a${rx} ${ry} 0 1 0 ${-2 * rx} 0Z`
  }
  if (name === 'rect') {
    const x = n('x')
    const y = n('y')
    const w = n('width')
    const h = n('height')
    if (w <= 0 || h <= 0) return ''
    if (boxOut) {
      boxOut[0] = x
      boxOut[1] = y
      boxOut[2] = w
      boxOut[3] = h
      boxOut[4] = 1
    }
    const rx = Math.min(w / 2, radius('rx', 'ry'))
    const ry = Math.min(h / 2, radius('ry', 'rx'))
    return rx > 0 && ry > 0
      ? `M${x + rx} ${y}H${x + w - rx}A${rx} ${ry} 0 0 1 ${x + w} ${y + ry}V${y + h - ry}A${rx} ${ry} 0 0 1 ${x + w - rx} ${y + h}H${x + rx}A${rx} ${ry} 0 0 1 ${x} ${y + h - ry}V${y + ry}A${rx} ${ry} 0 0 1 ${x + rx} ${y}Z`
      : `M${x} ${y}h${w}v${h}h${-w}Z`
  }
  return null
}

/** Synthesize native Path2D data without importing the optional vector converter. */
export function shapePathData(
  element: Element,
  style: CSSStyleDeclaration,
  port: Port,
): string | null {
  return parseShape(element, style, port, null)
}

const INHERITED_STYLE_PROPS = [
  'fill',
  'stroke',
  'color',
  'fill-rule',
  'fill-opacity',
  'stroke-opacity',
  'stroke-width',
  'stroke-linecap',
  'stroke-linejoin',
  'stroke-miterlimit',
  'stroke-dasharray',
  'stroke-dashoffset',
  'visibility',
  'paint-order',
] as const
const COMPUTED_STYLE_PROPS = [
  'display',
  'overflow',
  'filter',
  'mask',
  'clip-path',
  'mix-blend-mode',
  'vector-effect',
  'opacity',
] as const

class InstanceStyleFacade {
  private readonly v: Record<string, string>
  constructor(v: Record<string, string>) {
    this.v = v
  }
  getPropertyValue(name: string): string {
    return this.v[name] ?? ''
  }
  get display(): string {
    return this.v['display']!
  }
  get overflow(): string {
    return this.v['overflow']!
  }
  get visibility(): string {
    return this.v['visibility']!
  }
  get color(): string {
    return this.v['color']!
  }
  get fillRule(): string {
    return this.v['fill-rule']!
  }
  get strokeWidth(): string {
    return this.v['stroke-width']!
  }
  get strokeDasharray(): string {
    return this.v['stroke-dasharray']!
  }
  get strokeLinecap(): string {
    return this.v['stroke-linecap']!
  }
  get strokeLinejoin(): string {
    return this.v['stroke-linejoin']!
  }
  get strokeMiterlimit(): string {
    return this.v['stroke-miterlimit']!
  }
  get strokeDashoffset(): string {
    return this.v['stroke-dashoffset']!
  }
}

function instanceStyle(
  element: Element,
  inherited: CSSStyleDeclaration,
  computed: CSSStyleDeclaration,
): CSSStyleDeclaration {
  const values: Record<string, string> = {}
  const authoredStyle = element.hasAttribute('style')
    ? (element as Partial<SVGElement>).style
    : undefined
  for (const property of INHERITED_STYLE_PROPS) {
    const authored =
      (authoredStyle?.getPropertyValue(property) ?? '') || element.getAttribute(property)
    values[property] =
      authored && authored !== 'inherit'
        ? authored
        : inherited.getPropertyValue(property) || computed.getPropertyValue(property)
  }
  for (const property of COMPUTED_STYLE_PROPS) {
    values[property] = computed.getPropertyValue(property)
  }
  return new InstanceStyleFacade(values) as unknown as CSSStyleDeclaration
}
function intersect(a: Box | undefined, b: Box): Box {
  return a
    ? [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]
    : b
}
function transformBox(transform: WindfoilAffine, box: Box): Box {
  const t0 = transform[0]
  const t1 = transform[1]
  const t2 = transform[2]
  const t3 = transform[3]
  const t4 = transform[4]
  const t5 = transform[5]
  const b0 = box[0]
  const b1 = box[1]
  const b2 = box[2]
  const b3 = box[3]
  const x0 = t0 * b0 + t2 * b1 + t4
  const y0 = t1 * b0 + t3 * b1 + t5
  const x1 = t0 * b2 + t2 * b1 + t4
  const y1 = t1 * b2 + t3 * b1 + t5
  const x2 = t0 * b0 + t2 * b3 + t4
  const y2 = t1 * b0 + t3 * b3 + t5
  const x3 = t0 * b2 + t2 * b3 + t4
  const y3 = t1 * b2 + t3 * b3 + t5
  return [
    Math.min(x0, x1, x2, x3),
    Math.min(y0, y1, y2, y3),
    Math.max(x0, x1, x2, x3),
    Math.max(y0, y1, y2, y3),
  ]
}
/** The four numbers of a `viewBox`, if it has them. */
function viewBoxOf(element: Element): number[] | undefined {
  const box = (element.getAttribute('viewBox') ?? '')
    .trim()
    .split(/[\s,]+/)
    .map(Number)
  return box.length === 4 && box.every(Number.isFinite) ? box : undefined
}
/** From the units of the view box `vb` to a viewport of `w` by `h`. */
function viewBoxMatrix(element: Element, vb: number[], w: number, h: number): WindfoilAffine {
  const preserve = element.getAttribute('preserveAspectRatio') ?? 'xMidYMid meet'
  let sx = w / vb[2]!,
    sy = h / vb[3]!
  if (preserve !== 'none')
    sx = sy = preserve.includes('slice') ? Math.max(sx, sy) : Math.min(sx, sy)
  const align = (dimension: 'x' | 'Y') =>
    preserve.includes(`${dimension}Min`) ? 0 : preserve.includes(`${dimension}Max`) ? 1 : 0.5
  return [
    sx,
    0,
    0,
    sy,
    (w - vb[2]! * sx) * align('x') - vb[0]! * sx,
    (h - vb[3]! * sy) * align('Y') - vb[1]! * sy,
  ]
}
function reference(element: Element, href: string): Element | null {
  const tree = element.getRootNode() as Document | ShadowRoot
  return href.startsWith('#') ? tree.getElementById(href.slice(1)) : null
}

const IGNORED_SVG_TAGS = new Set([
  'defs',
  'symbol',
  'clipPath',
  'mask',
  'marker',
  'pattern',
  'linearGradient',
  'radialGradient',
  'title',
  'desc',
  'metadata',
  'style',
  'script',
])
const UNSUPPORTED_SVG_TAGS = new Set(['image', 'text', 'foreignObject', 'filter'])
const UNSUPPORTED_STYLE_PROPS = ['filter', 'mask', 'mix-blend-mode'] as const
const PAINT_FILL_FIRST = ['fill', 'stroke'] as const
const PAINT_STROKE_FIRST = ['stroke', 'fill'] as const

const hashBuf = new ArrayBuffer(8)
const hashF64 = new Float64Array(hashBuf)
const hashU32 = new Uint32Array(hashBuf)
const scratchCanvases = new WeakMap<
  Document,
  readonly [HTMLCanvasElement, CanvasRenderingContext2D]
>()
let lastRectTop = 0

function isNativeGetContext(doc: Document): boolean {
  const proto = doc.defaultView?.HTMLCanvasElement.prototype
  if (!proto) return false
  const fn = Object.getOwnPropertyDescriptor(proto, 'getContext')?.value as unknown
  return (
    typeof fn === 'function' &&
    !('mock' in fn) &&
    Function.prototype.toString.call(fn).includes('[native')
  )
}

function keyOf(
  paths: readonly GlyphShapePath[],
  box: readonly [number, number],
  bitmap: boolean,
  bounds: Box,
  image?: HTMLImageElement,
): string {
  let a = 0x811c9dc5
  let b = 0x811c9dc5 ^ 0x5bd1e995
  let count = 0
  const feedInt = (v: number): void => {
    a = Math.imul(a ^ v, 16777619)
    b = Math.imul(b ^ v, 1597334677)
    count++
  }
  const feedNum = (n: number): void => {
    hashF64[0] = n === 0 ? 0 : n
    const lo = hashU32[0]!
    const hi = hashU32[1]!
    a = Math.imul(a ^ (lo & 0xffff), 16777619)
    b = Math.imul(b ^ (lo & 0xffff), 1597334677)
    a = Math.imul(a ^ (lo >>> 16), 16777619)
    b = Math.imul(b ^ (lo >>> 16), 1597334677)
    a = Math.imul(a ^ (hi & 0xffff), 16777619)
    b = Math.imul(b ^ (hi & 0xffff), 1597334677)
    a = Math.imul(a ^ (hi >>> 16), 16777619)
    b = Math.imul(b ^ (hi >>> 16), 1597334677)
    count += 4
  }
  const feedStr = (s: string): void => {
    feedInt(s.length)
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i)
      a = Math.imul(a ^ c, 16777619)
      b = Math.imul(b ^ c, 1597334677)
    }
    count += s.length
  }
  feedInt(paths.length)
  for (const p of paths) {
    feedStr(p.d)
    const t = p.transform
    for (let j = 0; j < 6; j++) feedNum(Math.round(t[j]! * 1024))
    feedInt(p.fillRule === 'evenodd' ? 2 : p.fillRule === 'nonzero' ? 1 : 0)
    const st = p.stroke
    if (st) {
      feedInt(1)
      feedNum(st.width)
      feedStr(st.lineCap)
      feedStr(st.lineJoin)
      feedNum(st.miterLimit)
      if (st.dash) {
        feedInt(1)
        feedInt(st.dash.length)
        for (const d of st.dash) feedNum(d)
      } else feedInt(0)
      if (st.dashOffset !== undefined) {
        feedInt(1)
        feedNum(st.dashOffset)
      } else feedInt(0)
      feedInt(st.nonScaling ? 1 : 0)
    } else feedInt(0)
    if (p.color) {
      feedInt(1)
      feedNum(p.color[0])
      feedNum(p.color[1])
      feedNum(p.color[2])
      feedNum(p.color[3])
    } else feedInt(0)
    if (p.clip) {
      feedInt(1)
      feedNum(p.clip[0])
      feedNum(p.clip[1])
      feedNum(p.clip[2])
      feedNum(p.clip[3])
    } else feedInt(0)
    if (p.opacityGroups) {
      feedInt(1)
      feedInt(p.opacityGroups.length)
      for (const og of p.opacityGroups) {
        feedNum(og[0])
        feedNum(og[1])
      }
    } else feedInt(0)
  }
  feedNum(box[0])
  feedNum(box[1])
  feedNum(bounds[0])
  feedNum(bounds[1])
  feedNum(bounds[2])
  feedNum(bounds[3])
  feedInt(bitmap ? 1 : 0)
  const src = image?.currentSrc ?? image?.src
  if (src !== undefined) {
    feedInt(1)
    feedStr(src)
  } else feedInt(0)
  return `svg\u0000${a}:${b}:${count}`
}
function strokeOf(
  element: SVGGeometryElement,
  style: CSSStyleDeclaration,
  scale: number,
  port: Port,
): GlyphShapeStroke {
  const rawWidth = style.strokeWidth || (element.getAttribute('stroke-width') ?? '1')
  const width =
    Number.parseFloat(rawWidth) * (rawWidth.endsWith('%') ? fullLength(port, 'r') / 100 : 1)
  const nonScaling = style.getPropertyValue('vector-effect') === 'non-scaling-stroke'
  const pathLength = Number(element.getAttribute('pathLength'))
  const ratio = pathLength > 0 ? element.getTotalLength() / pathLength : 1
  const dash = (style.strokeDasharray || 'none').split(/[ ,]+/).map(Number.parseFloat)
  return {
    width: nonScaling ? width * scale : width,
    lineCap: (style.strokeLinecap || 'butt') as GlyphShapeStroke['lineCap'],
    lineJoin: (style.strokeLinejoin || 'miter') as GlyphShapeStroke['lineJoin'],
    miterLimit: Number(style.strokeMiterlimit) || 4,
    ...(dash.every(Number.isFinite) ? { dash: dash.map((n) => n * ratio) } : {}),
    dashOffset: (Number.parseFloat(style.strokeDashoffset) || 0) * ratio,
    ...(nonScaling ? { nonScaling: true } : {}),
  }
}

export function captureSvg(
  svg: SVGSVGElement | HTMLImageElement,
  context: SvgCaptureContext,
): SvgCapture | null {
  if (context.ignored(svg) || context.displayNone(svg)) return null
  const style = context.style(svg),
    rect = svg.getBoundingClientRect()
  const ctm = (svg as Partial<SVGSVGElement>).getScreenCTM?.()
  if (ctm && (Math.abs(ctm.b) > 1e-7 || Math.abs(ctm.c) > 1e-7 || ctm.a <= 0 || ctm.d <= 0)) {
    policy(svg, context, 'rotated, mirrored or skewed capture root')
    return null
  }
  if (
    rect.width <= 0 ||
    rect.height <= 0 ||
    style.visibility === 'hidden' ||
    style.visibility === 'collapse'
  )
    return null
  const borderX =
    (Number.parseFloat(style.borderLeftWidth) || 0) + (Number.parseFloat(style.paddingLeft) || 0)
  const borderY =
    (Number.parseFloat(style.borderTopWidth) || 0) + (Number.parseFloat(style.paddingTop) || 0)
  const left = rect.left + borderX,
    top = rect.top + borderY
  const width =
    rect.width -
    borderX -
    (Number.parseFloat(style.borderRightWidth) || 0) -
    (Number.parseFloat(style.paddingRight) || 0)
  const height =
    rect.height -
    borderY -
    (Number.parseFloat(style.borderBottomWidth) || 0) -
    (Number.parseFloat(style.paddingBottom) || 0)
  if (width <= 0 || height <= 0) return null
  const norm = 1000 / Math.max(width, height),
    box: readonly [number, number] = [width * norm, height * norm]
  const boxTransform: WindfoilAffine = [norm, 0, 0, norm, -left * norm, -top * norm]
  const rootTransform = ctm ? multiply(boxTransform, matrix(ctm)) : IDENTITY
  const fullBounds: Box = [0, 0, ...box]
  const bitmap = context.options.render === 'bitmap' || svg.localName === 'img'
  const layers: Layer[] = []
  const shapeBox = [0, 0, 0, 0, 0]
  const add = (path: GlyphShapePath, color: Color, bounds: Box, clip?: Box) => {
    if (color[3] <= 0) return
    const previous = layers.at(-1)
    if (
      previous &&
      previous.clip === clip &&
      color[3] === 1 &&
      previous.color[0] === color[0] &&
      previous.color[1] === color[1] &&
      previous.color[2] === color[2] &&
      previous.color[3] === color[3]
    ) {
      previous.paths.push(path)
      previous.bounds = [
        Math.min(previous.bounds[0], bounds[0]),
        Math.min(previous.bounds[1], bounds[1]),
        Math.max(previous.bounds[2], bounds[2]),
        Math.max(previous.bounds[3], bounds[3]),
      ]
    } else layers.push({ paths: [path], color, bounds, ...(clip ? { clip } : {}) })
  }
  const visiting = new Set<Element>()
  let opacityGroup = 0
  // `inherited` and `alpha` are set in what a `use` draws, `use` only for the element it names.
  const walk = (
    element: Element,
    parentTransform: WindfoilAffine,
    parentPort: Port,
    inherited?: CSSStyleDeclaration,
    alpha?: number,
    depth = 0,
    inheritedClip: Box | undefined = style.overflow === 'visible' ? undefined : fullBounds,
    parentGroups: readonly (readonly [number, number])[] = [],
    use?: Element,
  ): void => {
    if (depth > 8 || visiting.has(element)) {
      policy(element, context, 'cyclic or deeply nested use')
      return
    }
    if (context.ignored(element) || (!inherited && context.displayNone(element))) return
    const computed = context.style(element)
    const s = inherited ? instanceStyle(element, inherited, computed) : computed
    if (s.display === 'none') return
    const name = element.localName
    const ownOpacity = Number.parseFloat(computed.opacity || '1')
    const opacityGroups =
      bitmap && element !== svg && ownOpacity !== 1
        ? [...parentGroups, [opacityGroup++, ownOpacity] as const]
        : parentGroups
    const currentAlpha =
      alpha === undefined
        ? context.opacity(element)
        : alpha * Number.parseFloat(computed.opacity || '1')
    if (IGNORED_SVG_TAGS.has(name) && !(use && name === 'symbol')) return
    if (UNSUPPORTED_SVG_TAGS.has(name)) {
      policy(element, context, 'unsupported content')
      return
    }
    for (const property of UNSUPPORTED_STYLE_PROPS) {
      const value = s.getPropertyValue(property)
      if (value && !['none', 'normal'].includes(value)) {
        policy(element, context, `unsupported ${property}`)
        return
      }
    }
    let transform = parentTransform
    let port = parentPort
    let measured = false
    if (inherited) {
      transform = withOwn(transform, element)
    } else if (
      element !== svg &&
      (element.hasAttribute('transform') ||
        (element as Partial<SVGGraphicsElement>).transform?.baseVal.numberOfItems ||
        (computed.transform && computed.transform !== 'none') ||
        (computed.translate && computed.translate !== 'none') ||
        (computed.rotate && computed.rotate !== 'none') ||
        (computed.scale && computed.scale !== 'none') ||
        Object.hasOwn(element, 'getScreenCTM'))
    ) {
      const elCtm = (element as Partial<SVGGraphicsElement>).getScreenCTM?.()
      transform = elCtm ? multiply(boxTransform, matrix(elCtm)) : IDENTITY
      // That of a nested `<svg>` includes its own place and scale, except in Firefox.
      measured = !('MozTransform' in computed)
    }
    if (!transform.every(Number.isFinite)) {
      policy(element, context, 'invalid transform')
      return
    }
    let clip = inheritedClip
    if (element !== svg && (name === 'svg' || name === 'symbol')) {
      // A viewport of its own. The size of the `use` comes first, then its own, else it is as
      // large as the viewport around it.
      const side = (axis: 'width' | 'height'): number => {
        const given = use ? numberOf(use, null, axis, port, -1) : -1
        const own = given < 0 ? numberOf(element, null, axis, port, -1) : given
        return own < 0 ? fullLength(port, axis) : own
      }
      const w = side('width'),
        h = side('height'),
        vb = viewBoxOf(element)
      if (!w || !h || (vb && !(vb[2]! > 0 && vb[3]! > 0))) return
      const fit = vb ? viewBoxMatrix(element, vb, w, h) : IDENTITY
      const place: WindfoilAffine = measured
        ? [1 / fit[0], 0, 0, 1 / fit[3], -fit[4] / fit[0], -fit[5] / fit[3]]
        : [1, 0, 0, 1, numberOf(element, null, 'x', port), numberOf(element, null, 'y', port)]
      transform = multiply(transform, place)
      if (s.overflow !== 'visible') {
        if (!use && (Math.abs(transform[1]) > 1e-7 || Math.abs(transform[2]) > 1e-7)) {
          policy(element, context, 'non-rectangular nested viewport')
          return
        }
        clip = intersect(clip, transformBox(transform, [0, 0, w, h]))
      }
      transform = multiply(transform, fit)
      port = vb ? [vb[2]!, vb[3]!] : [w, h]
    }
    const clipping = s.getPropertyValue('clip-path')
    if (clipping && clipping !== 'none') {
      const href = /url\(["']?(#[^"')]+)["']?\)/.exec(clipping)?.[1]
      const target = href ? reference(element, href) : null
      const rect = target?.children.length === 1 ? target.firstElementChild : null
      if (
        target?.localName !== 'clipPath' ||
        rect?.localName !== 'rect' ||
        numberOf(rect, context.style(rect), 'rx', port) ||
        numberOf(rect, context.style(rect), 'ry', port)
      ) {
        policy(element, context, 'unsupported clip-path')
        return
      }
      let clipTransform = transform
      if (target.getAttribute('clipPathUnits') === 'objectBoundingBox') {
        const bounds = (element as SVGGraphicsElement).getBBox()
        clipTransform = multiply(clipTransform, [
          bounds.width,
          0,
          0,
          bounds.height,
          bounds.x,
          bounds.y,
        ])
      }
      clipTransform = withOwn(withOwn(clipTransform, target), rect)
      if (Math.abs(clipTransform[1]) > 1e-7 || Math.abs(clipTransform[2]) > 1e-7) {
        policy(element, context, 'non-rectangular clip-path')
        return
      }
      const rectStyle = context.style(rect),
        x = numberOf(rect, rectStyle, 'x', port),
        y = numberOf(rect, rectStyle, 'y', port)
      clip = intersect(
        clip,
        transformBox(clipTransform, [
          x,
          y,
          x + numberOf(rect, rectStyle, 'width', port),
          y + numberOf(rect, rectStyle, 'height', port),
        ]),
      )
    }
    if (clip && (clip[2] <= clip[0] || clip[3] <= clip[1])) return
    if (name === 'use') {
      const href = element.getAttribute('href') ?? element.getAttribute('xlink:href') ?? ''
      const target = reference(element, href)
      if (!target) {
        policy(element, context, 'external or missing use target')
        return
      }
      visiting.add(element)
      const at: WindfoilAffine = [
        1,
        0,
        0,
        1,
        numberOf(element, s, 'x', port),
        numberOf(element, s, 'y', port),
      ]
      walk(
        target,
        multiply(transform, at),
        port,
        s,
        currentAlpha,
        depth + 1,
        clip,
        opacityGroups,
        element,
      )
      visiting.delete(element)
      return
    }
    if (['svg', 'g', 'a', 'symbol', 'switch'].includes(name)) {
      visiting.add(element)
      for (const child of element.children) {
        if (
          name === 'switch' &&
          (child.hasAttribute('requiredExtensions') || child.hasAttribute('requiredFeatures'))
        )
          continue
        walk(
          child,
          transform,
          port,
          inherited ? s : undefined,
          alpha === undefined ? undefined : currentAlpha,
          depth,
          clip,
          opacityGroups,
        )
        if (name === 'switch') break
      }
      visiting.delete(element)
      return
    }
    if (s.visibility === 'hidden' || s.visibility === 'collapse') return
    const d = parseShape(element, computed, port, shapeBox, !!inherited)
    if (d === null) {
      policy(element, context, 'unsupported element')
      return
    }
    if (!d) return
    context.budget.pathData -= d.length
    if (context.budget.pathData < 0) throw new RangeError('SVG capture exceeds svg.maxPathData')
    let bounds = fullBounds
    let bx = 0
    let by = 0
    let bw = 0
    let bh = 0
    let hasBox = false
    if (shapeBox[4]) {
      bx = shapeBox[0]!
      by = shapeBox[1]!
      bw = shapeBox[2]!
      bh = shapeBox[3]!
      hasBox = true
    } else {
      try {
        const b = (element as SVGGraphicsElement).getBBox()
        bx = b.x
        by = b.y
        bw = b.width
        bh = b.height
        // All zero for a shape that the browser does not draw itself, as in a hidden sprite sheet.
        hasBox = !!(bx || by || bw || bh)
      } catch {
        /* A conservative viewport mask is safe on DOMs without getBBox. */
      }
    }
    if (hasBox) {
      const x0 = transform[0] * bx + transform[2] * by + transform[4],
        y0 = transform[1] * bx + transform[3] * by + transform[5],
        dx0 = transform[0] * bw,
        dy0 = transform[1] * bw,
        dx1 = transform[2] * bh,
        dy1 = transform[3] * bh
      bounds = [
        x0 + Math.min(0, dx0, dx1, dx0 + dx1),
        y0 + Math.min(0, dy0, dy1, dy0 + dy1),
        x0 + Math.max(0, dx0, dx1, dx0 + dx1),
        y0 + Math.max(0, dy0, dy1, dy0 + dy1),
      ]
    }
    const order = (s.getPropertyValue('paint-order') || '').startsWith('stroke')
      ? PAINT_STROKE_FIRST
      : PAINT_FILL_FIRST
    for (const paint of order) {
      let value =
        s.getPropertyValue(paint) ||
        (element.getAttribute(paint) ?? inherited?.getPropertyValue(paint) ?? '') ||
        (paint === 'fill' ? 'black' : 'none')
      if (value === 'none') continue
      if (value.startsWith('url(')) {
        const fallback = value.replace(/^url\([^)]*\)\s*/, '')
        if (!fallback) {
          policy(element, context, 'unsupported paint server')
          continue
        }
        value = fallback
      }
      if (value.toLowerCase() === 'currentcolor') value = s.color || (inherited?.color ?? 'black')
      const color = context.color(
        value,
        (bitmap ? 1 : currentAlpha) *
          Number.parseFloat(
            s.getPropertyValue(`${paint}-opacity`) ||
              (element.getAttribute(`${paint}-opacity`) ?? '1'),
          ),
      )
      const stroke =
        paint === 'stroke' ? strokeOf(element as SVGGeometryElement, s, norm, port) : undefined
      if (stroke && !(stroke.width > 0)) continue
      const amount = stroke
        ? (stroke.width *
            (stroke.nonScaling
              ? 1
              : Math.max(
                  Math.hypot(transform[0], transform[1]),
                  Math.hypot(transform[2], transform[3]),
                )) *
            (stroke.lineJoin === 'miter' ? stroke.miterLimit : 1)) /
          2
        : 0
      let ink: Box = [
        bounds[0] - amount,
        bounds[1] - amount,
        bounds[2] + amount,
        bounds[3] + amount,
      ]
      if (clip) ink = intersect(clip, ink)
      if (ink[2] <= ink[0] || ink[3] <= ink[1]) continue
      add(
        {
          d,
          transform,
          ...(stroke
            ? { stroke }
            : { fillRule: s.fillRule === 'evenodd' ? ('evenodd' as const) : ('nonzero' as const) }),
          ...(bitmap
            ? {
                color,
                ...(clip ? { clip } : {}),
                ...(opacityGroups.length ? { opacityGroups } : {}),
              }
            : {}),
        },
        color,
        ink,
        clip,
      )
    }
  }
  let image: HTMLImageElement | undefined
  if (svg.localName === 'img') {
    image = svg as HTMLImageElement
    if (!image.complete || !image.naturalWidth) {
      policy(svg, context, 'image is not decoded')
      return null
    }
    const doc = svg.ownerDocument
    const cacheable = isNativeGetContext(doc)
    const pair = cacheable ? scratchCanvases.get(doc) : undefined
    let ctx: CanvasRenderingContext2D | null
    if (pair) {
      ctx = pair[1]
    } else {
      const scratch = doc.createElement('canvas')
      scratch.width = scratch.height = 1
      ctx = scratch.getContext('2d', { willReadFrequently: true })
      if (cacheable && ctx) scratchCanvases.set(doc, [scratch, ctx])
    }
    try {
      ctx!.drawImage(image, 0, 0, 1, 1)
      ctx!.getImageData(0, 0, 1, 1)
    } catch {
      if (cacheable) scratchCanvases.delete(doc)
      policy(svg, context, 'image is not CORS-clean')
      return null
    }
    layers.push({ paths: [], color: [1, 1, 1, context.opacity(svg)], bounds: fullBounds })
  } else {
    const vb = viewBoxOf(svg)
    walk(
      svg,
      rootTransform,
      vb?.[2] ? [vb[2], vb[3]!] : [width / (ctm?.a ?? 1), height / (ctm?.d ?? 1)],
    )
  }
  if (!layers.length) return null
  lastRectTop = rect.top
  const output = bitmap
    ? [
        {
          paths: layers.flatMap((l) => l.paths),
          color: [1, 1, 1, context.opacity(svg)] as Color,
          bounds: fullBounds,
        },
      ]
    : layers
  return {
    box: [
      (left - context.rootLeft) * context.invScale,
      (context.rootBottom - top - height) * context.invScale,
      (left + width - context.rootLeft) * context.invScale,
      (context.rootBottom - top) * context.invScale,
    ],
    overflow: style.overflow === 'visible',
    layers: output.map((layer) => {
      const key = keyOf(layer.paths, box, bitmap, layer.bounds, image)
      context.requests.set(key, {
        key,
        character: '\ufffc',
        font: FONT,
        shape: {
          paths: layer.paths,
          box,
          bounds: layer.bounds,
          ...(bitmap ? { bitmap: true } : {}),
          ...(image ? { image } : {}),
        },
      })
      return {
        key,
        color: layer.color,
        ...(layer.clip
          ? {
              clip: [
                (left + layer.clip[0] / norm - context.rootLeft) * context.invScale,
                (context.rootBottom - top - layer.clip[3] / norm) * context.invScale,
                (left + layer.clip[2] / norm - context.rootLeft) * context.invScale,
                (context.rootBottom - top - layer.clip[1] / norm) * context.invScale,
              ] as Box,
            }
          : {}),
      }
    }),
  }
}

/** Append all layers as one atomic inline and one animation unit. */
export function appendSvg(
  capture: SvgCapture,
  glyphs: GlyphLayout[],
  block: number,
  shapeGroup: number,
  clip: Box,
  z: number,
  sequence: number,
): void {
  const [x0, y0, x1, y1] = capture.box
  const previous = glyphs.at(-1)
  const baseline =
    previous?.block === block &&
    previous.lineBottom < y1 &&
    previous.lineBottom + previous.fontSize > y0
      ? previous.lineBottom
      : y0
  const clipped: Box = capture.overflow
    ? clip
    : [Math.max(clip[0], x0), Math.max(clip[1], y0), Math.min(clip[2], x1), Math.min(clip[3], y1)]
  const motionOrigin: readonly [number, number, number] = [
    (x0 + x1) / 2,
    (y0 + y1) / 2,
    glyphs.length,
  ]
  capture.layers.forEach((layer, index) =>
    glyphs.push({
      glyphKey: layer.key,
      shapeGroup,
      fontSize: Math.max(x1 - x0, y1 - y0),
      originX: x0,
      lineBottom: baseline,
      baselineOffset: y0 - baseline,
      advance: index === capture.layers.length - 1 ? x1 - x0 : 0,
      block,
      breakBefore: index === 0 ? 'soft' : 'none',
      clip: layer.clip ? intersect(clipped, layer.clip) : clipped,
      color: layer.color,
      sequence,
      z,
      ...(capture.layers.length > 1 ? { motionOrigin } : {}),
    }),
  )
}

/** Assign SVG groups the same drawable ordinal while retaining shaped-run grouping. */
export function normalizeSvgMotion(glyphs: GlyphLayout[]): void {
  let ordinal = -1
  let prev: GlyphLayout | undefined
  for (let i = 0; i < glyphs.length; i++) {
    const g = glyphs[i]!
    if (
      !(g.shapeGroup !== undefined && g.shapeGroup === prev?.shapeGroup) &&
      !(g.motionOrigin && g.motionOrigin === prev?.motionOrigin)
    )
      ordinal++
    if (g.motionOrigin)
      glyphs[i] = { ...g, motionOrigin: [g.motionOrigin[0], g.motionOrigin[1], ordinal] }
    prev = g
  }
}

/** Snap inline atomic shapes to nearby text without changing their visual box. */
export function normalizeSvgLines(
  glyphs: GlyphLayout[],
  start: number,
  boxes: ReadonlyMap<number, Box>,
): number {
  for (let i = start; i < glyphs.length;) {
    const first = glyphs[i]!
    if (first.shapeGroup === undefined) {
      i++
      continue
    }
    let end = i + 1
    while (end < glyphs.length && glyphs[end]!.shapeGroup === first.shapeGroup) end++
    const box = boxes.get(first.shapeGroup)!
    const adjPrev = i > start ? glyphs[i - 1] : undefined
    const adjNext = glyphs[end]
    const adj =
      adjPrev &&
      adjPrev.shapeGroup === undefined &&
      adjPrev.lineBottom < box[3] &&
      adjPrev.lineBottom + adjPrev.fontSize > box[1]
        ? adjPrev
        : adjNext &&
            adjNext.shapeGroup === undefined &&
            adjNext.lineBottom < box[3] &&
            adjNext.lineBottom + adjNext.fontSize > box[1]
          ? adjNext
          : undefined
    if (adj)
      for (let l = i; l < end; l++) {
        const g = glyphs[l]! as { lineBottom: number; baselineOffset?: number }
        g.lineBottom = adj.lineBottom
        g.baselineOffset = box[1] - adj.lineBottom
      }
    i = end
  }
  const sequences = new Map<number, number>()
  let prev: GlyphLayout | undefined
  for (let i = start; i < glyphs.length; i++) {
    const g = glyphs[i]!
    const key = Math.round(g.lineBottom * 4)
    const same =
      (g.shapeGroup !== undefined && g.shapeGroup === prev?.shapeGroup) ||
      (!!g.motionOrigin && g.motionOrigin === prev?.motionOrigin)
    const seq = same ? glyphs[i - 1]!.sequence : (sequences.get(key) ?? 0)
    if (!same) sequences.set(key, seq + 1)
    if (g.sequence !== seq) (g as { sequence: number }).sequence = seq
    prev = g
  }
  return sequences.size
}

/** Observes external `<use>` targets referenced outside `root` so dynamic symbol edits rebuild. */
export function observeSvgUses(
  observer: MutationObserver,
  root: Element,
  options: MutationObserverInit,
): void {
  const seen = new Set<Element>([root])
  const pending: Element[] = [root]
  while (pending.length) {
    const src = pending.pop()!
    const uses = [...src.querySelectorAll('use')]
    if (src.localName === 'use') uses.unshift(src as SVGUseElement)
    for (const u of uses) {
      const href = u.getAttribute('href') ?? u.getAttribute('xlink:href') ?? ''
      const t = href.startsWith('#')
        ? (u.getRootNode() as Document | ShadowRoot).getElementById(href.slice(1))
        : null
      if (!t || seen.has(t)) continue
      seen.add(t)
      if (!root.contains(t)) observer.observe(t, options)
      pending.push(t)
    }
  }
}

export function createSvgRunner(
  root: HTMLElement,
  svgOption: boolean | DomSvgOptions,
  contextCallbacks: Omit<SvgCaptureContext, 'options' | 'budget'>,
  depthOf: (element: Element, fallback: number) => number,
  textDepth: number,
  glyphs: GlyphLayout[],
  textSelector: string,
  rootRect: DOMRect,
  blockLayouts: TextBlockLayout[],
) {
  let shapeGroup = 0
  const shapeBoxes = new Map<number, readonly [number, number, number, number]>()
  const capturedSvgs = new Set<Element>()
  const opts = resolveSvgOptions(svgOption)
  const ctx: SvgCaptureContext = {
    ...contextCallbacks,
    options: opts,
    budget: { pathData: opts.maxPathData ?? 1_000_000 },
  }
  let lastCaptureTop = 0
  const captureShape = (
    el: Element,
    blockIndex: number,
    clip: readonly [number, number, number, number],
    sequence: number,
  ): boolean => {
    if (
      !(opts.selector ? el.matches(opts.selector) : el.localName === 'svg') &&
      !(opts.images && el.localName === 'img')
    )
      return false
    const anc = el.parentElement?.closest('svg')
    if (anc && root.contains(anc)) return false
    capturedSvgs.add(el)
    const cap = captureSvg(el as SVGSVGElement, ctx)
    if (cap) {
      lastCaptureTop = lastRectTop
      shapeBoxes.set(shapeGroup, cap.box)
      appendSvg(cap, glyphs, blockIndex, shapeGroup++, clip, depthOf(el, textDepth), sequence)
    }
    return true
  }
  return {
    capture: captureShape,
    captureNode(
      el: Element,
      blockIndex: number,
      clip: readonly [number, number, number, number],
      rs: {
        gap: number
        afterSpace: boolean
        hasMarkAnchor: boolean
        markAnchorLineKey: number
        previousCharacter: string
      },
      nextSequence: (lineKey: number) => number,
      justified: boolean,
    ): void {
      const start = glyphs.length
      if (!captureShape(el, blockIndex, clip, (glyphs[glyphs.length - 1]?.sequence ?? -1) + 1))
        return
      const last = glyphs[glyphs.length - 1]
      if (last?.shapeGroup !== undefined) {
        const seq = nextSequence(
          rs.hasMarkAnchor ? rs.markAnchorLineKey : Math.round(lastCaptureTop * 4),
        )
        for (let i = glyphs.length - 1; i >= 0 && glyphs[i]!.shapeGroup === last.shapeGroup; i--) {
          ;(glyphs[i] as { sequence: number }).sequence = seq
        }
        if (rs.gap && justified && start < glyphs.length) {
          ;(glyphs[start] as { gapBefore?: number }).gapBefore = rs.gap
        }
      }
      rs.gap = 0
      rs.afterSpace = true
      rs.hasMarkAnchor = false
      rs.previousCharacter = ''
    },
    finishBlock(blockStart: number, lineCountBefore: number, current: number): number {
      for (let i = blockStart; i < glyphs.length; i++) {
        if (glyphs[i]!.shapeGroup !== undefined) {
          return lineCountBefore + normalizeSvgLines(glyphs, blockStart, shapeBoxes)
        }
      }
      return current
    },
    finish(): boolean {
      const s = ctx.invScale
      for (const el of root.querySelectorAll(
        `${opts.selector ?? 'svg'}${opts.images ? ',img' : ''}`,
      )) {
        if (capturedSvgs.has(el) || el.closest(textSelector)) continue
        const start = glyphs.length
        const clip: readonly [number, number, number, number] = [
          0,
          0,
          rootRect.width * s,
          rootRect.height * s,
        ]
        captureShape(el, blockLayouts.length, clip, 0)
        if (glyphs.length > start) {
          const first = glyphs[start]!
          blockLayouts.push({
            left: first.originX,
            firstBaseline: first.lineBottom,
            linePitch: 0,
            width: first.advance,
            clip,
          })
        }
      }
      normalizeSvgMotion(glyphs)
      return glyphs.some((g) => g.motionOrigin !== undefined)
    },
  }
}
