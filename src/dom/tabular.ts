import { createCanvas, setCanvasLanguage } from './fontCanvas.js'
import {
  patchFlatBatchedGlyphs,
  type FlatBatchGroupDesc,
  type FlatBatchPatchSlot,
  type FlatBatchPatchState,
} from '../text/glyphGeometry.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  FontStyleSnapshot,
  GlyphRequest,
  RectLayout,
  SdfAtlas,
  TextAnchor,
  TextBlockLayout,
} from '../types.js'
import {
  hasDecorations,
  isUnclippedSnapshot,
  needsRunMotion,
  resolveAnchorFactor,
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_UNCLIPPED,
  snapshotFlags,
} from './markup.js'
import {
  allocateSnapEpoch,
  cachedBlockTemplates,
  cachedFastGlyphs,
  cachedFastWords,
  collectDomSnapshot,
  createMeasureEnv,
  createRangeForRead,
  fontsReadyState,
  familyLanguage,
  formatCanvasFont,
  getSharedReqEntry,
  inset,
  isNativeFn,
  languageOf,
  layoutDescents,
  makeRangeGlyph,
  offLayoutGrid,
  parsePx,
  resolveSharedReq,
  sharedMetricsByFont,
  sharedReqCaches,
  sharedWidthTables,
  sheetSig,
  SINGLE_CHAR,
  type MeasureEnv,
  type MutableGlyph,
  type SharedReqEntry,
} from './snapshot.js'
import { capturedRootStyles } from './tone.js'

const DIGITS = '0123456789'

function isNumeric(text: string): boolean {
  const len = text.length
  if (len === 0) return false
  for (let i = 0; i < len; i++) {
    const c = text.charCodeAt(i)
    if (c < 48 || c > 57) return false
  }
  return true
}

function anchorKey(anchor: TextAnchor): string {
  return typeof anchor === 'string' ? anchor : `${anchor[0]},${anchor[1]}`
}

// The browser renders at the CSS size, which can differ from both the atlas bake size and
// local geometry units. A per-digit advance alone misses kerning between adjacent digits.
function measureDigits(canvas: HTMLCanvasElement, font: FontStyleSnapshot): GlyphRequest[] | null {
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  const layoutFont = formatCanvasFont(font.family, font.weight, font.style, font.variant, font.size)
  const fonts = canvas.ownerDocument.fonts as Partial<FontFaceSet> | undefined
  if (fonts?.check && !fonts.check(layoutFont, DIGITS)) return null
  setCanvasLanguage(ctx, font.language)
  ctx.font = layoutFont
  ctx.fontKerning = font.kerning as CanvasFontKerning
  const ref = ctx.measureText('0')
  if (!(ref.width > 0)) return null
  const table: GlyphRequest[] = []
  for (const character of DIGITS) {
    const m = ctx.measureText(character)
    if (
      m.width !== ref.width ||
      m.fontBoundingBoxAscent !== ref.fontBoundingBoxAscent ||
      m.fontBoundingBoxDescent !== ref.fontBoundingBoxDescent
    )
      return null
    for (const next of DIGITS) {
      if (Math.abs(ctx.measureText(character + next).width - 2 * ref.width) > 0.001) return null
    }
    table.push({ character, key: font.key + '\u0000' + character, font })
  }
  return table
}

// Read resolved styles before any writes. Classes, inherited rules and media queries can
// change the captured bounds and paint even if a label's inline style has stayed the same.
const STYLE_KEYS = [
  'fontKerning',
  'fontStretch',
  'fontOpticalSizing',
  'fontFeatureSettings',
  'fontVariationSettings',
  'fontVariantNumeric',
  'fontVariantPosition',
  'textRendering',
  'color',
  'opacity',
  'visibility',
  'alignContent',
  'textAlign',
  'textAlignLast',
  'textIndent',
  'whiteSpace',
  'wordBreak',
  'overflowWrap',
  'lineBreak',
  'columns',
  'boxSizing',
  'width',
  'height',
  'padding',
  'borderWidth',
  'overflow',
] as const
const STYLE_CSS_LEN = 4 + STYLE_KEYS.length
type StyleKey = readonly (string | number)[]
type ResolvedStyle = readonly [style: StyleKey, groupable: boolean, bounds: DOMRect]

const fontShorthand = (s: CSSStyleDeclaration): string =>
  s.font ||
  `${s.fontFamily}|${s.fontSize}|${s.fontWeight}|${s.fontStyle}|${s.fontVariant}|${s.lineHeight}`

function batchStyleView(
  host: HTMLElement,
): readonly [view: Window & typeof globalThis, sig: string] | undefined {
  const doc = host.ownerDocument
  const view = doc.defaultView
  if (!view || !host.isConnected) return
  const getCS = (view as { getComputedStyle: unknown }).getComputedStyle
  if (typeof getCS !== 'function' || 'mock' in (getCS as object)) return
  const getAnim = (doc as { getAnimations?: () => unknown[] }).getAnimations
  if (typeof getAnim === 'function' && getAnim.call(doc).length > 0) return
  const sig = sheetSig(host)
  if (sig === null) return
  return [view, sig]
}

function flatStyleSig(el: HTMLElement, s: CSSStyleDeclaration): string {
  if (hasBlockedFlatCss(s) || !isStaticAnim(s)) return ''
  let sig = `${el.currentCSSZoom}|${s.zoom}|${fontShorthand(s)}|${s.letterSpacing}|${s.fontVariantLigatures}|${s.textDecorationLine}|${s.textDecoration}|${s.fontSizeAdjust}|${s.overflowX}|${s.overflowY}`
  for (const k of STYLE_KEYS) sig += `\u0001${s[k]}`
  return sig
}

const nz = (v: string, d = 'none'): boolean => Boolean(v && v !== d)

function hasBlockedFlatCss(s: CSSStyleDeclaration): boolean {
  return (
    s.display !== 'block' ||
    nz(s.contentVisibility, 'visible') ||
    nz(s.transform) ||
    nz(s.scale) ||
    nz(s.rotate) ||
    nz(s.translate) ||
    nz(s.writingMode, 'horizontal-tb') ||
    s.direction === 'rtl' ||
    nz(s.textTransform)
  )
}

function isStaticAnim(s: CSSStyleDeclaration): boolean {
  return (
    !nz(s.animationName) &&
    (!s.transitionDuration || s.transitionDuration === '0s' || s.transitionProperty === 'none')
  )
}

interface BatchKeyCache {
  c: string | null | undefined // cls
  s: string | null | undefined // style attribute
  k: string | undefined // key
}

function batchBlockKey(
  host: HTMLElement,
  el: HTMLElement,
  cache: BatchKeyCache,
): string | undefined {
  const parent = el.parentElement
  // A group lays its labels out like the host.
  if (parent !== host && parent?.parentElement?.parentElement !== host) return
  if (el.localName !== 'div') return
  const rawStyle = el.getAttribute('style')
  const cls = el.getAttribute('class')
  const expectedAttrs = 1 + (rawStyle !== null ? 1 : 0) + (cls !== null ? 1 : 0)
  if (el.attributes.length !== expectedAttrs || !el.hasAttribute('data-text-block')) return
  if (cls === cache.c && rawStyle === cache.s) return cache.k
  cache.c = cls
  cache.s = rawStyle
  return (cache.k = `${cls ?? '\u0001'}\u0000${rawStyle ?? '\u0001'}`)
}

function readStyleKey(
  el: HTMLElement,
  s: CSSStyleDeclaration,
  view: Window,
  prev?: StyleKey,
): ResolvedStyle | undefined {
  const fontSizeAdjust = s.fontSizeAdjust
  const letterSpacing = s.letterSpacing
  const fontVariantNumeric = s.fontVariantNumeric
  const textDec = s.textDecorationLine
  if (
    hasBlockedFlatCss(s) ||
    nz(fontSizeAdjust) ||
    (letterSpacing && letterSpacing !== 'normal' && letterSpacing !== '0px') ||
    (fontVariantNumeric &&
      fontVariantNumeric !== 'normal' &&
      fontVariantNumeric !== 'tabular-nums') ||
    (textDec ? textDec !== 'none' : nz(s.textDecoration))
  )
    return
  // The snapshot uses the rendered bounds. An ancestor can change those without
  // affecting this element's computed width, height or transform.
  const bounds = el.getBoundingClientRect()
  const v0 = view.devicePixelRatio
  const v1 = el.currentCSSZoom
  const v2 = s.zoom
  const v3 = fontShorthand(s)
  const groupable = isStaticAnim(s)
  if (
    prev?.[0] === v0 &&
    prev[1] === v1 &&
    prev[2] === v2 &&
    prev[3] === v3 &&
    prev[30] === bounds.width &&
    prev[31] === bounds.height &&
    STYLE_KEYS.every((k, i) => prev[i + 4] === s[k])
  ) {
    return [prev, groupable, bounds]
  }
  const next: (string | number)[] = [v0, v1, v2, v3]
  for (const k of STYLE_KEYS) next.push(s[k])
  next.push(bounds.width, bounds.height)
  return [next, groupable, bounds]
}

function sameCssPrefix(a: StyleKey, b: StyleKey): boolean {
  if (a === b) return true
  for (let i = 0; i < STYLE_CSS_LEN; i++) {
    if (a[i] !== b[i]) return false
  }
  return true
}

function withBounds(rep: StyleKey, width: number, height: number): StyleKey {
  if (rep[STYLE_CSS_LEN] === width && rep[STYLE_CSS_LEN + 1] === height) return rep
  const copy = rep.slice()
  copy[STYLE_CSS_LEN] = width
  copy[STYLE_CSS_LEN + 1] = height
  return copy
}

export interface DigitLayout {
  readonly style: StyleKey
  readonly digits: readonly GlyphRequest[]
  readonly anchor?: readonly [number, number]
}

type TabularPrototype = readonly [
  snapshot: DomLayoutSnapshot,
  cell: DigitLayout,
  w: number,
  h: number,
  left: number,
]

interface TabularSession extends BatchKeyCache {
  readonly h: HTMLElement
  readonly v: Window
  readonly g: Map<string, StyleKey | null>
  readonly p: Map<string, TabularPrototype> | undefined
  rk: string | undefined
  lr: StyleKey | null | undefined
  pk: string | undefined
  lp: TabularPrototype | undefined
  ok: string | undefined
  ob: DOMRect | undefined
  cp: StyleKey | undefined
  cr: StyleKey | undefined
}

/** Per-batch, opt-in reuse of the pen positions from a successful DOM capture. */
export class TabularLayout {
  readonly pending = new Map<HTMLElement, string>()
  // #c: cells, #t: digit tables, #lc: lastCell, #r: resident, #sf: sameFonts, #cs: createSameFonts
  #c = new WeakMap<DomLayoutSnapshot, DigitLayout>()
  readonly #t = new Map<string, GlyphRequest[] | null>()
  #lc: DigitLayout | undefined
  // Consecutive labels typically share a font. Check coverage once per group.
  #r: readonly GlyphRequest[] | undefined
  #sf: () => boolean
  #cs: (doc: Document) => () => boolean
  #s: TabularSession | undefined

  constructor(sameFonts: () => boolean, createSameFonts: (doc: Document) => () => boolean) {
    this.#sf = sameFonts
    this.#cs = createSameFonts
  }

  beginBatch(host: HTMLElement, collectProtos = false): void {
    this.#s = undefined
    const checked = batchStyleView(host)
    if (!checked) return
    this.#s = {
      h: host,
      v: checked[0],
      g: new Map(),
      p: collectProtos ? new Map() : undefined,
      c: undefined,
      s: undefined,
      k: undefined,
      rk: undefined,
      lr: undefined,
      pk: undefined,
      lp: undefined,
      ok: undefined,
      ob: undefined,
      cp: undefined,
      cr: undefined,
    }
  }

  endBatch(): void {
    this.#s = undefined
  }

  #rs(el: HTMLElement, prev?: StyleKey): StyleKey | undefined {
    const s = this.#s
    if (s) {
      s.ok = undefined
      const gk = batchBlockKey(s.h, el, s)
      if (gk !== undefined) {
        const rep = gk === s.rk ? s.lr : s.g.get(gk)
        if (rep !== undefined) {
          s.rk = gk
          s.lr = rep
          if (rep === null) return
          const bounds = el.getBoundingClientRect()
          s.ok = gk
          s.ob = bounds
          if (prev && ((prev === s.cp && rep === s.cr) || sameCssPrefix(prev, rep))) {
            s.cp = prev
            s.cr = rep
            if (prev[STYLE_CSS_LEN] === bounds.width && prev[STYLE_CSS_LEN + 1] === bounds.height) {
              return prev
            }
          }
          return withBounds(rep, bounds.width, bounds.height)
        }
        const resolved = readStyleKey(el, s.v.getComputedStyle(el), s.v, prev)
        if (!resolved) {
          s.g.set(gk, null)
          s.rk = gk
          s.lr = null
          return
        }
        if (resolved[1]) {
          s.g.set(gk, resolved[0])
          s.rk = gk
          s.lr = resolved[0]
          s.ok = gk
          s.ob = resolved[2]
        }
        return resolved[0]
      }
    }
    const view = el.ownerDocument.defaultView
    if (!view || !el.isConnected) return
    return readStyleKey(el, view.getComputedStyle(el), view, prev)?.[0]
  }

  checkFonts(doc: Document): boolean {
    this.#r = undefined
    if (this.#sf()) return true
    this.#sf = this.#cs(doc)
    this.#c = new WeakMap()
    this.#t.clear()
    this.#lc = undefined
    return false
  }

  reuseTemplate(
    el: HTMLElement,
    text: string,
    anchor: TextAnchor,
  ):
    { readonly snapshot: DomLayoutSnapshot; readonly digits: readonly GlyphRequest[] } | undefined {
    const s = this.#s
    if (!s?.p || !isNumeric(text)) return
    const gk = batchBlockKey(s.h, el, s)
    if (gk === undefined) return
    const pk = `${gk}\u0000${text.length}\u0000${anchorKey(anchor)}`
    const proto = pk === s.pk ? s.lp : s.p.get(pk)
    if (!proto) return
    s.pk = pk
    s.lp = proto
    const bounds = el.getBoundingClientRect()
    if (
      bounds.width <= 0 ||
      bounds.height <= 0 ||
      bounds.width !== proto[2] ||
      bounds.height !== proto[3] ||
      bounds.left !== proto[4]
    )
      return
    return {
      snapshot: this.materialize(proto[0], text, proto[1].digits, proto[1]),
      digits: proto[1].digits,
    }
  }

  remember(
    el: HTMLElement,
    text: string,
    snapshot: DomLayoutSnapshot,
    anchor: TextAnchor,
  ): readonly GlyphRequest[] | undefined {
    const font = snapshot.requests[0]?.font
    if (
      !font ||
      snapshot.lineCount !== 1 ||
      snapshot.blocks.length !== 1 ||
      snapshot.blocks[0]!.vertical ||
      snapshot.glyphs.length !== text.length ||
      !isNumeric(text) ||
      font.featureSettings !== 'normal' ||
      font.variationSettings !== 'normal' ||
      (font.stretch !== 'normal' && font.stretch !== '100%') ||
      (font.variant !== 'normal' && font.variant !== 'tabular-nums') ||
      snapshot.requests.some(
        (r) =>
          r.font.key !== font.key ||
          r.shaping !== undefined ||
          r.rotation !== undefined ||
          r.shape !== undefined,
      )
    )
      return
    const style = this.#rs(el, this.#lc?.style)
    if (style === undefined) return
    // A capture can return a new font object for each label. The atlas font key omits
    // the target size, which matters here even for fonts sharing the same raster.
    const key = `${font.key}\u0000${font.size}`
    let digits = this.#t.get(key)
    if (digits === undefined) {
      const canvas = createCanvas(el.ownerDocument)
      try {
        digits = measureDigits(canvas, font)
      } catch {
        // A font accepted by CSS may be unsupported by the canvas or FontFaceSet parser.
        digits = null
      }
      canvas.remove()
      if (this.#t.size >= 64) this.#t.clear()
      this.#t.set(key, digits)
    }
    if (!digits) return
    for (let i = 0; i < snapshot.glyphs.length; i++) {
      if (snapshot.glyphs[i]!.glyphKey !== digits[text.charCodeAt(i) - 48]!.key) return
    }
    if (this.#lc?.digits !== digits || this.#lc.style !== style) {
      this.#lc = { style, digits }
    }
    // Named anchors are fixed. Keep the tuple values to detect changes by the caller.
    const cell =
      typeof anchor === 'string'
        ? this.#lc
        : { ...this.#lc, anchor: [anchor[0], anchor[1]] as const }
    this.#c.set(snapshot, cell)
    const s = this.#s
    if (
      s?.p &&
      s.ok !== undefined &&
      s.ob &&
      s.ob.width > 0 &&
      s.ob.height > 0 &&
      snapshot.rects.length === 0 &&
      !hasDecorations(snapshot) &&
      isUnclippedSnapshot(snapshot)
    ) {
      const pk = `${s.ok}\u0000${text.length}\u0000${anchorKey(anchor)}`
      if (!s.p.has(pk)) {
        const proto: TabularPrototype = [snapshot, cell, s.ob.width, s.ob.height, s.ob.left]
        s.p.set(pk, proto)
        s.pk = pk
        s.lp = proto
      }
    }
    return digits
  }

  validateCell(
    el: HTMLElement,
    text: string,
    snapshot: DomLayoutSnapshot,
    atlas: SdfAtlas,
    anchor: TextAnchor,
  ): DigitLayout | undefined {
    const cell = this.#c.get(snapshot)
    if (
      !cell ||
      (cell.anchor && (cell.anchor[0] !== anchor[0] || cell.anchor[1] !== anchor[1])) ||
      text.length !== snapshot.glyphs.length ||
      !isNumeric(text) ||
      (cell.digits !== this.#r && !cell.digits.every((r) => atlas.glyphs.has(r.key))) ||
      cell.style !== this.#rs(el, cell.style)
    )
      return
    this.#r = cell.digits
    return cell
  }

  materialize(
    snapshot: DomLayoutSnapshot,
    text: string,
    digits: readonly GlyphRequest[],
    cell: DigitLayout | undefined = this.#c.get(snapshot),
  ): DomLayoutSnapshot {
    let mask = 0
    const srcGlyphs = snapshot.glyphs
    const len = srcGlyphs.length
    const glyphs = new Array<DomLayoutSnapshot['glyphs'][number]>(len)
    for (let i = 0; i < len; i++) {
      const glyph = srcGlyphs[i]!
      const d = text.charCodeAt(i) - 48
      mask |= 1 << d
      const glyphKey = digits[d]!.key
      glyphs[i] = glyphKey === glyph.glyphKey ? glyph : { ...glyph, glyphKey }
    }
    // Requests and their signature stay sorted, just like a fresh snapshot during a repack.
    const requests: GlyphRequest[] = []
    let atlasSignature = ''
    for (let i = 0; i < 10; i++) {
      if (mask & (1 << i)) {
        const req = digits[i]!
        requests.push(req)
        atlasSignature = atlasSignature ? `${atlasSignature}\u0001${req.key}` : req.key
      }
    }
    const result = {
      ...snapshot,
      glyphs,
      requests,
      atlasSignature,
    }
    const flags = snapshotFlags.get(snapshot)
    if (flags !== undefined) snapshotFlags.set(result, flags)
    if (cell) this.#c.set(result, cell)
    return result
  }

  publish(el: HTMLElement, text: string): void {
    if (!this.pending.has(el)) {
      // The retained DOM node would otherwise keep the old snapshot's glyphs alive.
      const node = el.firstChild as Text | null
      if (node) {
        cachedFastGlyphs.delete(node)
        cachedFastWords.delete(node)
      }
      cachedBlockTemplates.delete(el)
    }
    this.pending.set(el, text)
  }

  /** Flush every sibling before grid measurement, even if the next edit only changes one. */
  sync(): void {
    for (const [el, text] of this.pending) el.textContent = text
    this.pending.clear()
  }
}

const EMPTY_RECTS: readonly RectLayout[] = []

interface FlatBatchGroup extends FlatBatchGroupDesc {
  // File-internal short fields (beyond FlatBatchGroupDesc) to keep esbuild output compact:
  // fn font, lf layoutFont, wi widths, sr sharedReq, bm boMask, ls letterSpacing, bh boxHeight,
  // lp linePitch, rs rootStyle, ss styleSig, ce checkedEpoch, bk bakeSize, rh rootHeight,
  // bt boxTopOff, af allowLigF, q4 q64, nk noKernPair.
  readonly fn: FontStyleSnapshot
  readonly lf: string
  readonly wi: Map<string, number>
  readonly asciiWidths: Float64Array
  readonly sr: SharedReqEntry
  readonly prefix: string
  readonly fontSize: number
  readonly bos: (number | undefined)[]
  bm: number
  readonly color: readonly [number, number, number, number]
  readonly z: number
  readonly ls: number
  readonly bh: number
  readonly lp: number
  readonly rs: CSSStyleDeclaration
  readonly ss: string
  ce: number
  readonly invScale: number
  readonly bk: number
  readonly rh: number
  readonly bt: number
  readonly boxBottomOff: number
  readonly af: boolean
  readonly q4: boolean
  nk: Uint8Array | undefined
}

/** @internal Deferred snapshot state tuple for zero-snapshot static GPU patching. */
export type FlatPatchState = FlatBatchPatchState<FlatBatchGroup>

/** @internal Minimal slot shape required by `BatchFlatCapture.tryPatchStatic`. */
export type FlatPatchSlot = FlatBatchPatchSlot<FlatBatchGroup>

interface BatchSession extends BatchKeyCache {
  readonly h: HTMLElement
  readonly v: Window & typeof globalThis
  readonly d: Document
  readonly is: number
  readonly bk: number
  readonly ds: number
  readonly r: Range
  readonly me: MeasureEnv
  readonly g: Map<string, FlatBatchGroup | null>
  gk: string | undefined
  lg: FlatBatchGroup | null | undefined
}

function ensureGroupBo(
  g: FlatBatchGroup,
  boIdx: number,
  me: MeasureEnv,
  offCss: boolean,
  offDev: boolean,
  deviceScale: number,
): number | undefined {
  if ((g.bm & (1 << boIdx)) === 0) {
    const scales: number[] = []
    if (deviceScale !== 1 && !offDev) scales.push(deviceScale)
    if (!offCss) scales.push(1)
    const probe = scales.length > 0 ? me[0]() : null
    if (probe) {
      const descent = layoutDescents(
        probe,
        new Map([[g.fn, g.bh]]),
        scales,
        g.bk,
        sharedMetricsByFont,
      )[0].get(g.fn)
      if (descent !== undefined) g.bos[boIdx] = descent * g.invScale
    }
    g.bm |= 1 << boIdx
  }
  return g.bos[boIdx]
}

const measureAsciiChar = (
  me: MeasureEnv,
  layoutFont: string,
  widths: Map<string, number>,
  asciiWidths: Float64Array,
  c: number,
): number =>
  asciiWidths[c]! >= 0 ? asciiWidths[c]! : me[2](layoutFont, widths, asciiWidths, SINGLE_CHAR[c]!)

const hasZeroKernPair = (
  me: MeasureEnv,
  layoutFont: string,
  asciiWidths: Float64Array,
  noKern: Uint8Array,
  prevC: number,
  c: number,
  w: number,
): boolean => {
  const pk = (prevC << 7) | c
  let state = noKern[pk]!
  if (state === 0) {
    state =
      Math.abs(
        me[1](layoutFont, SINGLE_CHAR[prevC]! + SINGLE_CHAR[c]!) - (asciiWidths[prevC]! + w),
      ) <= 1e-6
        ? 1
        : 2
    noKern[pk] = state
  }
  return state === 1
}

function validateQ64Run(
  g: FlatBatchGroup,
  textData: string,
  rootRect: DOMRect,
  me: MeasureEnv,
  deviceScale: number,
): number {
  const len = textData.length
  if (!g.q4 || rootRect.left !== 0 || rootRect.height !== g.rh || len <= 0 || len > 64) {
    return -1
  }
  const { lf, wi, asciiWidths, af } = g
  const scale64Dev = 64 * deviceScale
  let totalPen = 0
  let totalPenF32 = 0
  let prevC = 0
  let offDev = false
  const nk = (g.nk ??= new Uint8Array(16384))
  for (let i = 0; i < len; i++) {
    const c = textData.charCodeAt(i)
    if (c < 33 || c > 126 || (!af && c === 102)) return -1
    const w = measureAsciiChar(me, lf, wi, asciiWidths, c)
    if (!(w > 0) || (i > 0 && !hasZeroKernPair(me, lf, asciiWidths, nk, prevC, c, w))) {
      return -1
    }
    const p64 = totalPen * 64
    const f0 = p64 - Math.floor(p64)
    const nextPen = totalPen + w
    const nextPenF32 = Math.fround(totalPenF32 + Math.fround(w))
    const n64 = nextPen * 64
    const f1 = n64 - Math.floor(n64)
    if (
      (f0 > 0 && (f0 < 1e-3 || f0 > 0.999)) ||
      (f1 > 0 && (f1 < 1e-3 || f1 > 0.999)) ||
      Math.floor(totalPenF32 * 64) !== Math.floor(p64) ||
      Math.ceil(nextPenF32 * 64) !== Math.ceil(n64)
    ) {
      return -1
    }
    if (!offDev && deviceScale !== 1) {
      const dLeft = Math.floor(totalPen * 64) / 64
      const dRight = Math.ceil(nextPen * 64) / 64
      if (offLayoutGrid(dLeft, 0, scale64Dev, 0) || offLayoutGrid(dRight, 0, scale64Dev, 0)) {
        offDev = true
      }
    }
    totalPen = nextPen
    totalPenF32 = nextPenF32
    prevC = c
  }
  if (rootRect.width !== Math.ceil(totalPen * 64) / 64) return -1
  const boIdx = offDev ? 2 : 0
  ensureGroupBo(g, boIdx, me, false, offDev, deviceScale)
  return boIdx
}

function buildFlatSnapshot(
  g: FlatBatchGroup,
  el: HTMLElement,
  textData: string,
  anchor: TextAnchor,
  rw: number,
  rh: number,
  rootBottom: number,
  boIdx: number,
  textNode?: Text,
  range?: Range,
  me?: MeasureEnv,
  rootRect?: DOMRect,
  deviceScale = 1,
): DomLayoutSnapshot | null {
  const [ax, ay] = resolveAnchorFactor(anchor)
  const dx = ax === 0 ? 0 : -rw * ax
  const dy = ay === 0 ? 0 : -rh * ay
  const { fn, lf, wi, asciiWidths, sr, color, z, ls, bh, lp, rs, invScale, bos } = g
  const fontSize = fn.size * invScale
  const len = textData.length
  const snapEpoch = allocateSnapEpoch()
  const reqList: GlyphRequest[] = []
  const glyphs = new Array<MutableGlyph>(len)
  const clip: [number, number, number, number] = [0, 0, 0, 0]
  const rootLeft = rootRect ? rootRect.left : 0
  const rootTop = rootRect ? rootRect.top : rootBottom - rh / invScale
  const rootRight = rootRect ? rootRect.right : rw / invScale
  let firstTop = rootRect ? 0 : rootTop + g.bt
  let firstBottom = rootRect ? 0 : rootBottom - g.boxBottomOff
  const absRootLeft = Math.abs(rootLeft)
  const scale64Dev = 64 * deviceScale
  const q64Lb = (rootBottom - firstBottom) * invScale + dy
  let gi = 0
  let minLeft = rootLeft
  let maxRight = rootRight
  let minTop = rootRect ? rootTop : firstTop < rootTop ? firstTop : rootTop
  let maxBottom = rootRect ? rootBottom : firstBottom > rootBottom ? firstBottom : rootBottom
  let offCss = false
  let offDev = false
  let afterSpace = true
  let hasKernPrev = false
  let kernPrevLeft = 0
  let kernPrevWidth = 0
  let pen = 0
  let prevOxRaw = 0
  let lastGlyph: MutableGlyph | undefined

  for (let i = 0; i < len; i++) {
    const c = textData.charCodeAt(i)
    let dLeft: number
    let dWidth: number
    let dBottom: number
    let charW: number
    let oxRaw: number
    let lbRaw: number
    if (textNode && range && me) {
      if (c === 32) {
        afterSpace = true
        hasKernPrev = false
        continue
      }
      if (c < 33 || c > 126) return null
      range.setEnd(textNode, i + 1)
      range.setStart(textNode, i)
      const d = range.getBoundingClientRect()
      dLeft = d.left
      dWidth = d.width
      dBottom = d.bottom
      const dTop = d.top
      if (dWidth <= 0 || d.height !== bh) return null
      if (gi === 0) {
        firstTop = dTop
        firstBottom = dBottom
      } else if (dBottom !== firstBottom || dTop !== firstTop) {
        return null
      }
      charW = measureAsciiChar(me, lf, wi, asciiWidths, c)
      if (hasKernPrev && Math.abs(dLeft - kernPrevLeft - ls - kernPrevWidth) > 0.02) {
        return null
      }
      if (
        !offCss &&
        (offLayoutGrid(dLeft, rootLeft, 64, absRootLeft) ||
          offLayoutGrid(dLeft + dWidth, rootLeft, 64, absRootLeft))
      ) {
        offCss = true
      }
      if (
        !offDev &&
        deviceScale !== 1 &&
        (offLayoutGrid(dLeft, rootLeft, scale64Dev, absRootLeft) ||
          offLayoutGrid(dLeft + dWidth, rootLeft, scale64Dev, absRootLeft))
      ) {
        offDev = true
      }
      const dRight = dLeft + dWidth
      if (dLeft < minLeft) minLeft = dLeft
      if (dRight > maxRight) maxRight = dRight
      if (dTop < minTop) minTop = dTop
      if (dBottom > maxBottom) maxBottom = dBottom
      oxRaw = (dLeft - rootLeft) * invScale
      lbRaw = (rootBottom - dBottom) * invScale + dy
      kernPrevLeft = dLeft
      kernPrevWidth = charW
      hasKernPrev = true
    } else {
      charW = asciiWidths[c]!
      dLeft = Math.floor(pen * 64) / 64
      dWidth = Math.ceil((pen + charW) * 64) / 64 - dLeft
      oxRaw = dLeft * invScale
      lbRaw = q64Lb
      pen += charW
    }

    if (lastGlyph) {
      const nextAdvance = oxRaw - prevOxRaw
      if (afterSpace) lastGlyph.decorationWidth = lastGlyph.advance
      if (nextAdvance !== lastGlyph.advance) lastGlyph.advance = nextAdvance
    }
    const lone = charW + (textNode ? ls : 0)
    const adv = (Math.abs(lone - dWidth) < 0.04 ? lone : dWidth) * invScale
    const glyph = makeRangeGlyph(
      resolveSharedReq(sr, fn, snapEpoch, SINGLE_CHAR[c]!, reqList),
      fontSize,
      oxRaw + dx,
      lbRaw,
      adv,
      0,
      gi === 0 || (textNode && afterSpace) ? 'soft' : 'none',
      clip,
      color,
      gi,
      z,
      undefined as unknown as number,
    )
    glyphs[gi++] = lastGlyph = glyph
    prevOxRaw = oxRaw
    afterSpace = false
  }
  if (gi === 0) return null
  if (gi < len) glyphs.length = gi
  const bo = me
    ? ensureGroupBo(g, (offCss ? 1 : 0) | (offDev ? 2 : 0), me, offCss, offDev, deviceScale)
    : bos[boIdx]
  if (bo !== undefined) {
    for (let i = 0; i < gi; i++) glyphs[i]!.baselineOffset = bo
  }
  clip[0] = (minLeft - rootLeft) * invScale + dx
  clip[1] = (rootBottom - maxBottom) * invScale + dy
  clip[2] = (maxRight - rootLeft) * invScale + dx
  clip[3] = (rootBottom - minTop) * invScale + dy
  reqList.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0))
  let atlasSignature = ''
  for (let i = 0; i < reqList.length; i++) {
    const k = reqList[i]!.key
    atlasSignature = i === 0 ? k : `${atlasSignature}\u0001${k}`
  }
  const block: TextBlockLayout = {
    left: 0,
    firstBaseline: (rootBottom - firstBottom) * invScale,
    linePitch: lp,
    width: rw,
    clip: [0, 0, rw, rh],
  }
  const snapshot = {
    width: rw,
    height: rh,
    glyphs,
    rects: EMPTY_RECTS,
    blocks: [block],
    requests: reqList,
    atlasSignature,
    lineCount: 1,
    unclipped: true as const,
  }
  snapshotFlags.set(
    snapshot,
    SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
  )
  capturedRootStyles.set(glyphs, [el, rs])
  return snapshot
}

/**
 * @internal Per-operation fast Range capture for homogeneously styled single-line
 * `TextBatch` items. Falls back to `collectDomSnapshot` on any uncached CSS/glyph edge case.
 */
export class BatchFlatCapture {
  // #s: session, #g: groups, #e: epoch, #ch: cacheHost, #ck: cacheKey, #ps: patch scratch
  #s: BatchSession | undefined
  #g = new Map<string, FlatBatchGroup | null>()
  #e = 0
  #ch: HTMLElement | undefined
  #ck = ''
  #ps: readonly [Float64Array, Float64Array, Uint8Array, FlatBatchGroup[]] | undefined

  #ic(): void {
    this.#g.clear()
    this.#ch = undefined
    this.#ck = ''
  }

  beginBatch(host: HTMLElement, options: DomSdfOptions, sameFonts?: () => boolean): void {
    this.endBatch()
    this.#e++
    const ppu = options.pixelsPerUnit ?? 1
    const checked =
      options.includeRootBackground === false &&
      !(
        options.pixelSnap ||
        options.reshape ||
        options.extraGlyphs ||
        options.dropShadow === 'css' ||
        options.outline === 'css' ||
        options.textShaping === 'browser' ||
        options.svg ||
        (options.layoutEngine ?? 'range') !== 'range' ||
        options.textSelector ||
        options.rectSelector ||
        options.ignoreSelector ||
        'mock' in collectDomSnapshot
      ) &&
      Number.isFinite(ppu) &&
      ppu > 0
        ? batchStyleView(host)
        : undefined
    if (!checked) {
      this.#ic()
      return
    }
    const [view, sig] = checked
    const doc = host.ownerDocument
    const offscreenCtor = (view as { OffscreenCanvas?: unknown }).OffscreenCanvas
    const getCtx = (view.HTMLCanvasElement.prototype as { getContext?: object }).getContext
    if (
      !('CanvasRenderingContext2D' in view) ||
      !offscreenCtor ||
      !isNativeFn(offscreenCtor) ||
      !getCtx ||
      'mock' in getCtx ||
      !isNativeFn((doc as { createRange: object }).createRange) ||
      fontsReadyState(doc.fonts) < 0
    ) {
      this.#ic()
      return
    }

    const bakeSize = options.bakeSize ?? 96
    const deviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
    const key = `${sig}|${languageOf(host)}|${deviceScale}|${host.style.cssText}|${host.className}|${ppu}|${bakeSize}|${options.padding ?? 12}|${options.maxAtlasSize ?? ''}`
    if (this.#ch !== host || this.#ck !== key || sameFonts?.() !== true) {
      this.#g.clear()
      this.#ch = host
      this.#ck = key
    }

    const me = createMeasureEnv(doc, view, true, true)
    this.#s = {
      h: host,
      v: view,
      d: doc,
      is: 1 / ppu,
      bk: bakeSize,
      ds: deviceScale,
      r: createRangeForRead(doc, true)[0],
      me,
      g: this.#g,
      c: undefined,
      s: undefined,
      k: undefined,
      gk: undefined,
      lg: undefined,
    }
  }

  endBatch(): void {
    const s = this.#s
    if (!s) return
    s.r.setStart(s.d.documentElement, 0)
    s.r.collapse(true)
    this.#s = undefined
  }

  #cg(el: HTMLElement, raw: DomLayoutSnapshot, session: BatchSession): FlatBatchGroup | null {
    const rootStyleEntry = capturedRootStyles.get(raw.glyphs)
    const s = rootStyleEntry?.[0] === el ? rootStyleEntry[1] : undefined
    if (
      !s ||
      raw.lineCount !== 1 ||
      raw.blocks.length !== 1 ||
      raw.rects.length !== 0 ||
      raw.glyphs.length === 0 ||
      !isUnclippedSnapshot(raw) ||
      hasDecorations(raw) ||
      needsRunMotion(raw) ||
      raw.textShaping === 'browser'
    ) {
      return null
    }
    const block = raw.blocks[0]!
    if (
      block.vertical ||
      block.direction === 'rtl' ||
      (block.textAlign !== undefined && block.textAlign !== 'left') ||
      (block.textAlignLast !== undefined && block.textAlignLast !== 'left')
    ) {
      return null
    }
    const font = raw.requests[0]?.font
    if (
      font?.featureSettings !== 'normal' ||
      (font.variant !== 'normal' && /caps|unicase/i.test(font.variant))
    ) {
      return null
    }
    for (const r of raw.requests) {
      if (
        r.font.key !== font.key ||
        r.font.size !== font.size ||
        r.shape ||
        r.shaping ||
        r.rotation
      ) {
        return null
      }
    }
    const styleSig = flatStyleSig(el, s)
    if (
      !styleSig ||
      s.whiteSpace === 'normal' ||
      !/pre(?!-l)|bre/.test(s.whiteSpace) ||
      nz(s.visibility, 'visible') ||
      (s.overflowX || s.overflow || 'visible') !== 'visible' ||
      (s.overflowY || s.overflow || 'visible') !== 'visible' ||
      inset(s, 'Left') !== 0 ||
      inset(s, 'Right') !== 0 ||
      inset(s, 'Top') !== 0 ||
      (nz(s.textIndent, '0px') && s.textIndent !== '0')
    ) {
      return null
    }

    if (el.firstChild === null || el.firstChild !== el.lastChild || el.firstChild.nodeType !== 3) {
      return null
    }
    const tn = el.firstChild as Text
    const txt = tn.data
    const rootRect0 = el.getBoundingClientRect()
    const letterSpacing = parsePx(s.letterSpacing, 0, font.size)
    const allowLigF = s.fontVariantLigatures === 'none'
    const layoutFont = formatCanvasFont(
      s.fontFamily,
      s.fontWeight || '400',
      s.fontStyle || 'normal',
      s.fontVariant,
      font.size,
      familyLanguage(s.fontFamily, el),
    )
    const wt = sharedWidthTables.get(layoutFont)
    if (!wt) return null
    const widths = wt[0]
    const asciiWidths = wt[1]

    let boxHeight = 0
    let firstTop = 0
    let firstBottom = 0
    let q64 =
      letterSpacing === 0 &&
      rootRect0.left === 0 &&
      rootRect0.height > 0 &&
      txt.length >= 2 &&
      txt.length === raw.glyphs.length &&
      raw.glyphs.length <= 64 &&
      font.kerning === 'auto' &&
      font.variationSettings === 'normal' &&
      font.opticalSizing === 'auto' &&
      (!s.fontVariantNumeric || s.fontVariantNumeric === 'normal') &&
      (allowLigF || !txt.includes('f'))
    const noKern = q64 ? new Uint8Array(16384) : undefined
    let pen = 0
    let prevC = 0
    for (let i = 0; i < txt.length; i++) {
      const c = txt.charCodeAt(i)
      if (c === 32) {
        q64 = false
        if (boxHeight > 0) break
        continue
      }
      if (c < 33 || c > 126) {
        if (boxHeight > 0) {
          q64 = false
          break
        }
        return null
      }
      session.r.setEnd(tn, i + 1)
      session.r.setStart(tn, i)
      const r = session.r.getBoundingClientRect()
      const rw0 = r.width
      const rh0 = r.height
      if (boxHeight === 0) {
        if (rw0 > 0 && rh0 > 0) {
          boxHeight = rh0
          firstTop = r.top
          firstBottom = r.bottom
        } else {
          q64 = false
        }
      } else if (rh0 !== boxHeight || r.top !== firstTop || r.bottom !== firstBottom) {
        q64 = false
      }
      if (!q64) {
        if (boxHeight > 0) break
        continue
      }
      const w = measureAsciiChar(session.me, layoutFont, widths, asciiWidths, c)
      if (
        !(w > 0) ||
        (i > 0 && !hasZeroKernPair(session.me, layoutFont, asciiWidths, noKern!, prevC, c, w))
      ) {
        q64 = false
        if (boxHeight > 0) break
        continue
      }
      const predL = Math.floor(pen * 64) / 64
      const predR = Math.ceil((pen + w) * 64) / 64
      if (r.left !== predL || rw0 !== predR - predL) {
        q64 = false
        if (boxHeight > 0) break
        continue
      }
      pen += w
      prevC = c
    }
    if (boxHeight <= 0) return null
    if (q64 && rootRect0.width !== Math.ceil(pen * 64) / 64) q64 = false
    const sharedReq = getSharedReqEntry(sharedReqCaches, font, undefined)

    return {
      fn: font,
      lf: layoutFont,
      wi: widths,
      asciiWidths,
      sr: sharedReq,
      prefix: sharedReq[0],
      fontSize: font.size,
      bos: new Array<number | undefined>(4),
      bm: 0,
      color: raw.glyphs[0]!.color,
      z: raw.glyphs[0]!.z,
      ls: letterSpacing,
      bh: boxHeight,
      lp: block.linePitch,
      rs: s,
      ss: styleSig,
      ce: this.#e,
      invScale: session.is,
      bk: session.bk,
      rh: rootRect0.height,
      bt: firstTop - rootRect0.top,
      boxBottomOff: rootRect0.bottom - firstBottom,
      af: allowLigF,
      q4: q64,
      nk: q64 ? noKern : undefined,
    }
  }

  #rg(el: HTMLElement, s: BatchSession): FlatBatchGroup | null | undefined {
    const gk = batchBlockKey(s.h, el, s)
    if (gk === undefined) {
      s.gk = undefined
      return undefined
    }
    let g = gk === s.gk ? s.lg : s.g.get(gk)
    if (g && g.ce !== this.#e) {
      if (flatStyleSig(el, s.v.getComputedStyle(el)) === g.ss) {
        g.ce = this.#e
      } else {
        s.g.clear()
        s.gk = undefined
        s.lg = undefined
        g = undefined
      }
    }
    s.gk = gk
    s.lg = g
    return g
  }

  /** Rebuilds an exact `DomLayoutSnapshot` from deferred static-patch state without DOM reads. */
  materializeSlot(el: HTMLElement, s: FlatPatchState, anchor: TextAnchor): DomLayoutSnapshot {
    return buildFlatSnapshot(s[0], el, s[1], anchor, s[3], s[4], s[2], s[5])!
  }

  /**
   * Direct zero-snapshot static GPU patch path for validated single-line `q64` items inside an
   * active `beginBatch` session. Returns `null` with zero mutations if any item needs fallback.
   */
  tryPatchStatic(
    geometry: Parameters<typeof patchFlatBatchedGlyphs>[0],
    atlas: SdfAtlas,
    colorGlyphs: DomSdfOptions['colorGlyphs'],
    slots: readonly FlatPatchSlot[],
    indices: readonly number[],
    texts: readonly string[],
    els: readonly HTMLDivElement[],
    anchors: readonly TextAnchor[],
    startedAt: number,
  ): readonly [newlyDirty: number, layoutReadMs: number, geometryBuildMs: number] | null {
    const s = this.#s
    const count = indices.length
    if (!s || count === 0) return null
    const { is: invScale, ds: deviceScale, me } = s

    const ps =
      this.#ps && this.#ps[2].length >= count
        ? this.#ps
        : (this.#ps = [
            new Float64Array(count * 4),
            new Float64Array(count),
            new Uint8Array(count),
            new Array<FlatBatchGroup>(count),
          ])
    const [pM, pBottom, pBo, pG] = ps

    for (let i = 0; i < count; i++) {
      const el = els[i]!
      const g = this.#rg(el, s)
      const first = el.firstChild
      if (!g?.q4 || !first || first !== el.lastChild || first.nodeType !== 3) return null
      const textData = (first as Text).data
      const text = texts[i]!
      const len = text.length
      if (textData !== text || len <= 0 || len > 64) return null

      const rootRect = el.getBoundingClientRect()
      const boIdx = validateQ64Run(g, textData, rootRect, me, deviceScale)
      if (boIdx < 0) return null
      const rw = rootRect.width * invScale
      const rh = rootRect.height * invScale
      const [ax, ay] = resolveAnchorFactor(anchors[i])
      const m4 = i << 2
      pM[m4] = rw
      pM[m4 + 1] = rh
      pM[m4 + 2] = ax === 0 ? 0 : -rw * ax
      pM[m4 + 3] = ay === 0 ? 0 : -rh * ay
      pBottom[i] = rootRect.bottom
      pBo[i] = boIdx
      pG[i] = g
    }

    const layoutEnd = performance.now()
    const newlyDirty = patchFlatBatchedGlyphs(
      geometry,
      atlas,
      colorGlyphs,
      slots,
      indices,
      texts,
      pM,
      pBottom,
      pBo,
      pG,
    )
    return newlyDirty < 0
      ? null
      : [newlyDirty, layoutEnd - startedAt, performance.now() - layoutEnd]
  }

  capture(
    el: HTMLElement,
    text: string,
    anchor: TextAnchor,
    fallback: (el: HTMLElement, text: string) => DomLayoutSnapshot,
    applyAnchor: (snap: DomLayoutSnapshot, anchor: TextAnchor) => DomLayoutSnapshot,
  ): DomLayoutSnapshot {
    const fail = (): DomLayoutSnapshot => applyAnchor(fallback(el, text), anchor)
    const session = this.#s
    if (!session || text.length === 0) return fail()
    let g = this.#rg(el, session)
    if (session.gk === undefined) return fail()
    if (g === undefined) {
      const raw = fallback(el, text)
      g = this.#cg(el, raw, session)
      session.g.set(session.gk, g)
      session.lg = g
      return applyAnchor(raw, anchor)
    }
    if (
      g === null ||
      el.firstChild === null ||
      el.firstChild !== el.lastChild ||
      el.firstChild.nodeType !== 3
    ) {
      return fail()
    }
    const textNode = el.firstChild as Text
    const textData = textNode.data
    const len = textData.length
    if (len === 0) return fail()
    const rootRect = el.getBoundingClientRect()
    if (rootRect.width <= 0 || rootRect.height <= 0) return fail()

    const { is: invScale, ds: deviceScale, r: range, me } = session
    const rw = rootRect.width * invScale
    const rh = rootRect.height * invScale
    const q64BoIdx = validateQ64Run(g, textData, rootRect, me, deviceScale)
    if (q64BoIdx >= 0) {
      return buildFlatSnapshot(g, el, textData, anchor, rw, rh, rootRect.bottom, q64BoIdx)!
    }

    return (
      buildFlatSnapshot(
        g,
        el,
        textData,
        anchor,
        rw,
        rh,
        rootRect.bottom,
        0,
        textNode,
        range,
        me,
        rootRect,
        deviceScale,
      ) ?? fail()
    )
  }
}
