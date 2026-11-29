import type * as SvgCapture from './svgCapture.js'
import type * as PretextLayout from './pretextLayout.js'
import type * as CssEffects from './cssEffects.js'

import { snapGlyph } from '../text/snap.js'
import type * as BrowserShaping from './browserShaping.js'
import { glyphClusters, isEmojiCandidate } from './clusters.js'
import {
  DEFAULT_IGNORE_SELECTOR,
  DEFAULT_RECT_SELECTOR,
  DEFAULT_TEXT_SELECTOR,
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_RUN_MOTION,
  isImmutableCapture,
  snapshotFlags,
} from './markup.js'
import {
  precedingCharacter,
  resolveTextTransform,
  transformClusters,
  type TextTransform,
} from './textTransform.js'
import { parseCssColor } from './tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSvgOptions,
  FontStyleSnapshot,
  GlyphLayout,
  GlyphRequest,
  RectLayout,
  SdfDropShadowOptions,
  SdfOutlineOptions,
  TextBlockLayout,
  TextDecorationLayout,
} from '../types.js'

// The `data-text-*` name leads; the original `data-sdf-*` name is still read.
const DEPTH_ATTRIBUTE = 'data-text-depth'
const LEGACY_DEPTH_ATTRIBUTE = 'data-sdf-depth'
const SHOW_ELEMENT = 1
const SHOW_TEXT = 4
/** Placeholder so a block that contributes no text still occupies its index. */
const EMPTY_BLOCK: TextBlockLayout = {
  left: 0,
  firstBaseline: 0,
  linePitch: 0,
  width: 0,
  clip: [0, 0, 0, 0],
}

// Range offsets remain valid only when code point lengths and whitespace match.
const reshapeBoundaries = (text: string): string =>
  text.replace(/\S/gu, (character) => String(character.length))

/** The part of a Range box that one glyph occupies. */
type GlyphBox = Pick<DOMRect, 'left' | 'top' | 'bottom' | 'width' | 'height'>
/** Root-relative block box stored for cached width runs. */
type BlockBox = Pick<DOMRect, 'left' | 'top' | 'width' | 'height'>

const canBreakCjk = (p: string, c: string): boolean =>
  !!p &&
  /[\u2e80-\ud7ff\uf900-\uff9f\u{20000}-\u{323af}]/u.test(p + c) &&
  !'、。，．・！？：；ー〜…々）」』】〕〉》］｝”’\'"!?,.:;%｡､･ｰ'.includes(c) &&
  !'（「『【〔〈《［｛“‘\'"('.includes(p)

function parsePx(value: string | null | undefined, fallback = 0, ref = 0): number {
  const parsed = Number.parseFloat(value!)
  return !Number.isFinite(parsed)
    ? fallback
    : ref && value!.endsWith('%')
      ? (parsed * ref) / 100
      : ref && (value!.endsWith('em') || !/[a-z]/i.test(value!))
        ? parsed * ref
        : parsed
}

const isHidden = (style: CSSStyleDeclaration): boolean => /hidden|collapse/.test(style.visibility)

/** Border and padding on one side of a box. jsdom reports a medium border where there is none. */
const inset = (style: CSSStyleDeclaration, side: 'Left' | 'Right' | 'Top'): number =>
  (/none|hidden/.test(style[`border${side}Style`]) ? 0 : parsePx(style[`border${side}Width`])) +
  parsePx(style[`padding${side}`])

type TextAlign = NonNullable<TextBlockLayout['textAlign']>

/**
 * @internal The side a computed CSS `text-align` or `text-align-last` lines up to: `start` and
 * `end` by the block's own direction, and the `-webkit-` values that `<center>` and the
 * `align` attribute compute to as plain sides. Anything else, `auto` or jsdom's empty value,
 * is the start edge.
 */
export function physicalAlign(value: string, rtl: boolean): TextAlign {
  const side = value.replace('-webkit-', '')
  return /^(left|right|center|justify)$/.test(side)
    ? (side as TextAlign)
    : (side === 'end') !== rtl
      ? 'right'
      : 'left'
}

interface CachedWidthRun {
  readonly styleKey: string
  readonly text: string
  readonly rects: Float64Array
  blockRect: BlockBox | undefined
  readonly emojiText: boolean
  readonly rawString: boolean
  readonly clusters: Iterable<string>
  bmp: boolean
}
interface CachedBlockTemplate {
  readonly n: Text
  readonly s: string
  readonly r: BlockBox
  readonly p: string
  readonly sl: number
  readonly st: number
  readonly bi: number
  readonly it: string
  readonly bt: string
  g: readonly GlyphLayout[]
  readonly req: readonly GlyphRequest[]
  readonly oc: boolean
  readonly od: boolean
  readonly bh: number
  readonly l: number
  readonly c: readonly [number, number, number, number]
  readonly bl: TextBlockLayout
  bo: number | undefined
}
type MetricsContext = Pick<CanvasRenderingContext2D, 'font' | 'measureText'>
const INV_2_22 = 2 ** -22
const MAX_SHARED_FONT_CACHES = 256
const SINGLE_CHAR: readonly string[] = Array.from({ length: 128 }, (_, i) => String.fromCharCode(i))
const sameBox = (a: BlockBox, b: BlockBox | undefined): boolean =>
  !!b && a.left === b.left && a.top === b.top && a.width === b.width && a.height === b.height

let sharedKerningContext: OffscreenCanvasRenderingContext2D | null | undefined
let sharedWidthsByFont = new Map<string, Map<string, number>>()
let sharedAsciiWidthsByFont = new Map<string, Float64Array>()
let sharedPairWidthsByFont = new Map<string, Map<number, number>>()
let cachedTextRuns = new WeakMap<Text, CachedWidthRun>()
let cachedBlockTemplates = new WeakMap<Element, CachedBlockTemplate>()
let lastFontSetSize = -1

const fastSeenReq = new Set<string>()
const FAST_BUF_INIT = 1024
let fastXs = new Float64Array(FAST_BUF_INIT)
let fastCharW = new Float64Array(FAST_BUF_INIT)
let fastWStart = new Int32Array(FAST_BUF_INIT)
let fastWEnd = new Int32Array(FAST_BUF_INIT)
let fastWWidth = new Float64Array(FAST_BUF_INIT)
let fastLineEndWord = new Int32Array(256)

function ensureFastBuffers(charCount: number, lineCount: number): void {
  if (charCount > fastXs.length) {
    let cap = fastXs.length
    while (cap < charCount) cap *= 2
    fastXs = new Float64Array(cap)
    fastCharW = new Float64Array(cap)
    fastWStart = new Int32Array(cap)
    fastWEnd = new Int32Array(cap)
    fastWWidth = new Float64Array(cap)
  }
  if (lineCount > fastLineEndWord.length) {
    let cap = fastLineEndWord.length
    while (cap < lineCount) cap *= 2
    fastLineEndWord = new Int32Array(cap)
  }
}

const isSafeFastChar = (c0: number): boolean =>
  (c0 >= 33 && c0 <= 126) ||
  (c0 >= 0x00a1 && c0 <= 0x024f && c0 !== 0x00ad) ||
  (c0 >= 0x2010 && c0 <= 0x2027) ||
  (c0 >= 0x2030 && c0 <= 0x205e) ||
  c0 === 0x20ac

const TRANSPARENT_SRGBA = [0, 0, 0, 0] as unknown as [number, number, number, number]
const SMALL_CAPS_RE = /(?:^|\s)small-caps(?:\s|$)/
const strippedStyleCache = new Map<string, string>()

const STRIP_INSET_RE = /(?:^|;)\s*(?:left|top|right|bottom|inset)\s*:[^;]*/gi

function stripStyleInsets(value: string): string {
  const cached = strippedStyleCache.get(value)
  if (cached !== undefined) return cached
  const result = value.replace(STRIP_INSET_RE, '')
  if (strippedStyleCache.size >= 1024) strippedStyleCache.clear()
  strippedStyleCache.set(value, result)
  return result
}

function hasNonShareableRule(rules: CSSRuleList): boolean {
  for (const r of rules) {
    if ('selectorText' in r) {
      if (/[:+~]|\[style\b/i.test((r as CSSStyleRule).selectorText)) return true
    }
    if ('cssRules' in r) {
      if ('start' in r || hasNonShareableRule((r as { cssRules: CSSRuleList }).cssRules))
        return true
    } else if ('href' in r) {
      return true
    }
  }
  return false
}

function measureExpansionBoxes(
  share: string,
  bLeft: number,
  bTop: number,
  bBottom: number,
  bWidth: number,
  bHeight: number,
  font: FontStyleSnapshot,
  probe: MetricsContext | null,
): (GlyphBox & { readonly c: string })[] | undefined {
  if (share.length <= (share.codePointAt(0)! > 0xffff ? 2 : 1)) return undefined
  const parts = Array.from(share)
  if (probe) probe.font = font.canvasFont
  const advances = parts.map((part) =>
    /^\p{M}/u.test(part) ? 0 : (probe?.measureText(part).width ?? 1),
  )
  const total = advances.reduce((sum, advance) => sum + advance, 0)
  let left = bLeft
  return parts.map((c, index) => {
    const width = total > 0 ? (bWidth * advances[index]!) / total : bWidth / parts.length
    const item = {
      left,
      top: bTop,
      bottom: bBottom,
      width,
      height: bHeight,
      c,
    }
    left += width
    return item
  })
}

function cssColorToSrgba(
  document: Document,
  value: string,
  opacity: number,
): [number, number, number, number] {
  if (opacity <= 0 || !value) return TRANSPARENT_SRGBA
  const rgba = parseCssColor(document, value, true)
  if (!rgba || rgba[3] <= 0) return TRANSPARENT_SRGBA
  return opacity === 1
    ? rgba
    : [rgba[0], rgba[1], rgba[2], Math.min(1, Math.max(0, rgba[3] * opacity))]
}

const EMPTY_DECORATION_OWNERS: readonly never[] = []

function canvasFont(style: CSSStyleDeclaration, bakeSize: number): string {
  const rawStyle = style.fontStyle
  const fontStyle =
    rawStyle === 'italic' ? 'italic ' : rawStyle.startsWith('oblique') ? 'oblique ' : ''
  const rawVariant = style.fontVariant
  const variant =
    rawVariant && rawVariant !== 'normal' && SMALL_CAPS_RE.test(rawVariant) ? 'small-caps ' : ''
  return `${fontStyle}${variant}${style.fontWeight || '400'} ${bakeSize}px ${style.fontFamily}`.trim()
}

type CanvasFontMetrics = readonly [number, number]

function fontMetrics(
  context: MetricsContext,
  font: string,
  fontSize: number,
  cache: Map<string, CanvasFontMetrics>,
): CanvasFontMetrics {
  let result = cache.get(font)
  if (!result) {
    context.font = font
    const metrics = context.measureText('Mg')
    result = [
      Math.max(
        1,
        metrics.fontBoundingBoxAscent || metrics.actualBoundingBoxAscent || fontSize * 0.8,
      ),
      Math.max(
        0,
        metrics.fontBoundingBoxDescent || metrics.actualBoundingBoxDescent || fontSize * 0.2,
      ),
    ]
    cache.set(font, result)
  }
  return result
}

/**
 * Whether the distance between two client coordinates misses the layout grid at `scale`.
 * Chromium positions layout in 1/64ths of a layout pixel. Client rectangles are 32-bit
 * floats, so the slack grows with the coordinates themselves, not with their difference.
 */
function offLayoutGrid(
  coordinate: number,
  origin: number,
  scale64: number,
  absOrigin: number,
): boolean {
  const units = (coordinate - origin) * scale64
  return (
    Math.abs(units - Math.round(units)) >
    0.02 + (Math.abs(coordinate) + absOrigin) * scale64 * INV_2_22
  )
}

function layoutDescents(
  context: MetricsContext,
  boxHeights: ReadonlyMap<FontStyleSnapshot, number>,
  scales: readonly number[],
  bakeSize: number,
  cache: Map<string, CanvasFontMetrics>,
): readonly [Map<FontStyleSnapshot, number>, number | undefined] {
  const candidates: [FontStyleSnapshot, (number | undefined)[], number[]][] = []
  let settled = -1
  for (const [font, height] of boxHeights) {
    const descents = scales.map((scale) => {
      const size = font.size * scale
      const [ascent, descent] = fontMetrics(
        context,
        font.canvasFont.replace(`${bakeSize}px`, `${size}px`),
        size,
        cache,
      )
      return Math.abs((ascent + descent) / scale - height) < 0.01 ? descent / scale : undefined
    })
    const fitting = descents.filter((d): d is number => d !== undefined)
    candidates.push([font, descents, fitting])
    if (fitting.length === 1) {
      const index = descents.indexOf(fitting[0])
      settled = settled === -1 || settled === index ? index : -2
    }
  }
  const result = new Map<FontStyleSnapshot, number>()
  for (const [font, descents, fitting] of candidates) {
    if (!fitting.length) continue
    const descent = fitting.every((value) => Math.abs(value - fitting[0]!) < 1e-3)
      ? fitting[0]
      : settled >= 0
        ? descents[settled]
        : undefined
    if (descent !== undefined) result.set(font, descent)
  }
  return [result, scales.length === 1 ? scales[0] : scales[settled]]
}

type MutableGlyph = { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] }

interface SlowRangeInline {
  readonly font: FontStyleSnapshot
  readonly keys: Map<string, string>
  readonly asciiKeys: (string | undefined)[]
  readonly fontSize: number
  readonly layoutFont: string
  readonly widths: Map<string, number>
  readonly asciiWidths: Float64Array
  readonly pairWidths: Map<number, number>
  readonly letterSpacing: number
  readonly wordSpacing: number
  readonly space: number
  readonly keepsSpaces: boolean
  readonly color: readonly [number, number, number, number]
  readonly z: number
  readonly decorations: readonly TextDecorationLayout[]
  readonly runKey: string
}

interface RangeSnapCtx {
  readonly options: DomSdfOptions
  readonly rootLeft: number
  readonly rootTop: number
  readonly rootBottom: number
  readonly invScale: number
  readonly cacheRangeRuns: boolean
  readonly nativeBrowser: boolean
  readonly nativeCanvas: boolean
  readonly measuresKerning: boolean
  readonly measuresBaselines: boolean
  readonly deviceScale: number
  readonly range: Range
  readonly glyphs: MutableGlyph[]
  readonly paintLines: number[]
  readonly lineTops: number[]
  readonly textRuns: (readonly [FontStyleSnapshot, number, number])[]
  readonly boxHeights: Map<FontStyleSnapshot, number>
  block: Element
  blockIndex: number
  blockRunKey: string
  relBlockRect: BlockBox
  clip: [number, number, number, number]
  align: TextAlign
  rtl: boolean
  justified: boolean
  afterSpace: boolean
  gap: number
  forced: boolean
  blockSynced: boolean
  hasMarkAnchor: boolean
  markAnchorLineKey: number
  previousCharacter: string
  hasPrevBounds: boolean
  prevTop: number
  prevBottom: number
  prevHeight: number
  previousEmoji: boolean
  minLeft: number
  maxRight: number
  minTop: number
  maxBottom: number
  templateBoxHeight: number
  trackBlockGrid: boolean
  blockOffCss: boolean
  blockOffDev: boolean
  gridDone: boolean
  trackLayoutGrid: (left: number, width: number) => void
  nextSequence: (lineKey: number, count?: number) => number
  requestKey: (
    font: FontStyleSnapshot,
    keys: Map<string, string>,
    character: string,
    asciiKeys?: (string | undefined)[],
  ) => string
  measureCanvasWidth: (cssFont: string, text: string) => number
  canvasWidth: (
    cssFont: string,
    widths: Map<string, number>,
    asciiWidths: Float64Array,
    text: string,
  ) => number
  canvasPairWidth: (
    cssFont: string,
    widths: Map<string, number>,
    pairWidths: Map<number, number>,
    first: string,
    second: string,
  ) => number
  expansionBoxes: (
    share: string,
    bLeft: number,
    bTop: number,
    bBottom: number,
    bWidth: number,
    bHeight: number,
    font: FontStyleSnapshot,
  ) => (GlyphBox & { readonly c: string })[] | undefined
}

function pushRangeGlyph(
  s: RangeSnapCtx,
  key: string,
  fontSize: number,
  originX: number,
  lineBottom: number,
  advance: number,
  color: readonly [number, number, number, number],
  sequence: number,
  z: number,
  decorations: readonly TextDecorationLayout[],
  curAfterSpace: boolean,
  curGap: number,
  curForced: boolean,
  isCjkSoft: boolean,
): void {
  const { glyphs, blockIndex, clip, justified, options } = s
  const previous = glyphs[glyphs.length - 1]
  const sameBlock = previous?.block === blockIndex
  const lineChanged = sameBlock && previous.lineBottom !== lineBottom
  if (sameBlock && !lineChanged && previous.shapeGroup === undefined) {
    if (curGap || curAfterSpace || isCjkSoft) previous.decorationWidth ??= previous.advance
    previous.advance = originX - previous.originX
  }
  const soft = !sameBlock || isCjkSoft || (curAfterSpace && !(curForced && lineChanged))
  const glyph: MutableGlyph = {
    glyphKey: key,
    fontSize,
    originX,
    lineBottom,
    advance,
    block: blockIndex,
    breakBefore: soft ? 'soft' : lineChanged ? 'hard' : 'none',
    clip,
    color,
    sequence,
    z,
  }
  if (isCjkSoft) glyph.gapBefore = 0
  else if (
    curGap &&
    (justified ? soft || !lineChanged : soft && lineChanged && previous.shapeGroup === undefined)
  ) {
    glyph.gapBefore = curGap
  }
  if (decorations.length || options.rtlReflow) {
    glyph.decorations = decorations
    glyph.decorationWidth = glyph.advance
  }
  glyphs.push(glyph)
}

function markBox(s: RangeSnapCtx, l: number, t: number, b: number, r: number): void {
  if (l < s.minLeft) s.minLeft = l
  if (r > s.maxRight) s.maxRight = r
  if (t < s.minTop) s.minTop = t
  if (b > s.maxBottom) s.maxBottom = b
}

function snapPixelLine(s: RangeSnapCtx, pTop: number, sharesLine: boolean): number {
  const { lineTops } = s
  if (sharesLine) lineTops[lineTops.length - 1] = Math.min(lineTops[lineTops.length - 1]!, pTop)
  else lineTops.push(pTop)
  return lineTops.length - 1
}

function recordRunMetrics(
  s: RangeSnapCtx,
  font: FontStyleSnapshot,
  runStart: number,
  boxHeight: number,
): void {
  if (s.measuresBaselines && boxHeight > 0) {
    s.templateBoxHeight = boxHeight
    s.textRuns.push([font, runStart, s.glyphs.length])
    if (!s.boxHeights.has(font)) s.boxHeights.set(font, boxHeight)
  }
}

function runFastTextNode(
  s: RangeSnapCtx,
  inline: SlowRangeInline,
  textNode: Text,
  textData: string,
  runStart: number,
): boolean {
  const {
    font,
    keys,
    asciiKeys,
    fontSize,
    layoutFont,
    widths,
    asciiWidths,
    pairWidths,
    letterSpacing,
    wordSpacing,
    space,
    keepsSpaces,
    color,
    z,
    decorations,
  } = inline
  const {
    options,
    rootLeft,
    rootBottom,
    invScale,
    range,
    glyphs,
    paintLines,
    measureCanvasWidth,
    canvasWidth,
    canvasPairWidth,
    requestKey,
  } = s
  if (
    !s.nativeCanvas ||
    !s.measuresKerning ||
    typeof range.getClientRects !== 'function' ||
    options.reshape ||
    options.cjkLineBreaking ||
    s.justified ||
    keepsSpaces ||
    s.rtl ||
    wordSpacing !== 0 ||
    font.kerning === 'none' ||
    font.featureSettings !== 'normal' ||
    /caps|unicase/i.test(font.variant) ||
    !textData.length
  ) {
    return false
  }
  const len = textData.length
  ensureFastBuffers(len, 0)
  const spaceCss =
    asciiWidths[32]! >= 0
      ? asciiWidths[32]!
      : (asciiWidths[32] = measureCanvasWidth(layoutFont, ' '))
  const spaceAdvanceCss = spaceCss + letterSpacing
  let wordCount = 0
  let leadSpace = false
  let trailSpace = false
  let inWord = false
  let sumLone = 0
  for (let i = 0; i < len; i++) {
    const c0 = textData.charCodeAt(i)
    if (c0 === 32 || (c0 >= 9 && c0 <= 13)) {
      if (!inWord && wordCount === 0) leadSpace = true
      else if (inWord) {
        fastWEnd[wordCount] = i
        fastWWidth[wordCount] = sumLone
        wordCount++
        inWord = false
      }
      trailSpace = true
      continue
    }
    if (!isSafeFastChar(c0)) return false
    trailSpace = false
    const charW = canvasWidth(
      layoutFont,
      widths,
      asciiWidths,
      c0 < 128 ? SINGLE_CHAR[c0]! : textData[i]!,
    )
    fastCharW[i] = charW
    if (!inWord) {
      inWord = true
      fastWStart[wordCount] = i
      fastXs[i] = 0
      sumLone = charW + letterSpacing
    } else {
      fastXs[i] = sumLone
      sumLone += charW + letterSpacing
    }
  }
  if (inWord) {
    fastWEnd[wordCount] = len
    fastWWidth[wordCount] = sumLone
    wordCount++
  }
  if (wordCount === 0) {
    if (!s.gap) s.gap += space
    s.afterSpace = true
    s.hasMarkAnchor = false
    s.previousCharacter = ''
    return true
  }
  range.selectNodeContents(textNode)
  const clientRects = range.getClientRects()
  const lineLen = clientRects.length
  if (lineLen <= 0) return false
  const hasLeadGap = leadSpace && !s.afterSpace
  const matchLineW = (w: number, target: number, tol: number): boolean =>
    Math.abs(w - target) <= tol ||
    (trailSpace && Math.abs(w + spaceAdvanceCss - target) <= tol) ||
    (letterSpacing !== 0 && Math.abs(w - letterSpacing - target) <= tol)
  let skipWordKern = false
  if (lineLen === 1) {
    const lr0 = clientRects[0]!
    if (lr0.width > 0 && lr0.height > 0) {
      let loneLineW = (hasLeadGap ? spaceAdvanceCss : 0) + (wordCount - 1) * spaceAdvanceCss
      for (let w = 0; w < wordCount; w++) loneLineW += fastWWidth[w]!
      skipWordKern = matchLineW(loneLineW, lr0.width, 0.04)
    }
  }
  if (!skipWordKern) {
    for (let w = 0; w < wordCount; w++) {
      const ws = fastWStart[w]!
      const we = fastWEnd[w]!
      const wLen = we - ws
      if (wLen < 2) continue
      const loneSumNoSpacing = fastWWidth[w]! - wLen * letterSpacing
      const wholeW = canvasWidth(layoutFont, widths, asciiWidths, textData.slice(ws, we))
      if (Math.abs(wholeW - loneSumNoSpacing) <= 0.02) continue
      let x = 0
      for (let i = ws + 1; i < we; i++) {
        const p0 = textData.charCodeAt(i - 1)
        const c1 = textData.charCodeAt(i)
        const pairTotal = canvasPairWidth(
          layoutFont,
          widths,
          pairWidths,
          p0 < 128 ? SINGLE_CHAR[p0]! : textData[i - 1]!,
          c1 < 128 ? SINGLE_CHAR[c1]! : textData[i]!,
        )
        x += pairTotal - fastCharW[i]! + letterSpacing
        fastXs[i] = x
      }
      fastWWidth[w] = x + fastCharW[we - 1]! + letterSpacing
    }
  }
  ensureFastBuffers(len, lineLen)
  let wi = 0
  for (let li = 0; li < lineLen; li++) {
    const lr = clientRects[li]!
    if (lr.width <= 0 || lr.height <= 0) return false
    let curW = li === 0 && hasLeadGap ? spaceAdvanceCss : 0
    let firstOnLine = true
    if (lineLen === 1) {
      for (; wi < wordCount; wi++) {
        curW += (firstOnLine ? 0 : spaceAdvanceCss) + fastWWidth[wi]!
        firstOnLine = false
      }
    } else {
      while (wi < wordCount) {
        const add = (firstOnLine ? 0 : spaceAdvanceCss) + fastWWidth[wi]!
        if (!firstOnLine && curW + add > lr.width + 0.25) break
        curW += add
        firstOnLine = false
        wi++
      }
    }
    if (firstOnLine || !matchLineW(curW, lr.width, 0.25)) return false
    fastLineEndWord[li] = wi
  }
  if (wi !== wordCount) return false
  let curAfterSpace = s.afterSpace
  let curGap = s.gap
  let curForced = s.forced
  let wiStart = 0
  let boxHeight = 0
  const needGrid =
    s.measuresBaselines &&
    (!s.gridDone ||
      (s.trackBlockGrid && (!s.blockOffCss || (s.deviceScale !== 1 && !s.blockOffDev))))
  for (let li = 0; li < lineLen; li++) {
    const lr = clientRects[li]!
    const pTop = lr.top
    const pBottom = lr.bottom
    const pHeight = lr.height
    boxHeight ||= pHeight
    markBox(s, lr.left, pTop, pBottom, lr.left + lr.width)
    if (needGrid) s.trackLayoutGrid(lr.left, lr.width)
    const lineKey = Math.round(pTop * 4)
    const lineBottom = (rootBottom - pBottom) * invScale
    let penCss = lr.left + (li === 0 && hasLeadGap ? spaceAdvanceCss : 0)
    const wiEnd = fastLineEndWord[li]!
    const pixelLine = options.pixelSnap
      ? snapPixelLine(
          s,
          pTop,
          li === 0 &&
            glyphs.length > 0 &&
            glyphs[glyphs.length - 1]!.block === s.blockIndex &&
            s.hasPrevBounds &&
            Math.min(pBottom, s.prevBottom) - Math.max(pTop, s.prevTop) >
              Math.min(pHeight, s.prevHeight) * 0.5,
        )
      : -1
    for (let w = wiStart; w < wiEnd; w++) {
      if (w > wiStart) {
        penCss += spaceAdvanceCss
        curAfterSpace = true
        curGap = space
      }
      const wStart = fastWStart[w]!
      const wEnd = fastWEnd[w]!
      let seq = s.nextSequence(lineKey, wEnd - wStart)
      for (let ci = wStart; ci < wEnd; ci++) {
        const c0 = textData.charCodeAt(ci)
        const key =
          (c0 < 128 ? asciiKeys[c0] : undefined) ??
          requestKey(font, keys, c0 < 128 ? SINGLE_CHAR[c0]! : textData[ci]!, asciiKeys)
        if (options.pixelSnap) paintLines[glyphs.length] = pixelLine
        pushRangeGlyph(
          s,
          key,
          fontSize,
          (penCss + fastXs[ci]! - rootLeft) * invScale,
          lineBottom,
          (fastCharW[ci]! + letterSpacing) * invScale,
          color,
          seq++,
          z,
          decorations,
          curAfterSpace,
          curGap,
          curForced,
          false,
        )
        curGap = 0
        curForced = false
        curAfterSpace = false
      }
      penCss += fastWWidth[w]!
    }
    wiStart = wiEnd
    curAfterSpace = true
    curGap = space
  }
  const lastLr = clientRects[lineLen - 1]!
  s.hasPrevBounds = true
  s.prevTop = lastLr.top
  s.prevBottom = lastLr.bottom
  s.prevHeight = lastLr.height
  s.previousEmoji = false
  s.markAnchorLineKey = Math.round(lastLr.top * 4)
  if (trailSpace) {
    s.gap = space
    s.afterSpace = true
    s.hasMarkAnchor = false
  } else {
    s.gap = 0
    s.afterSpace = false
    s.forced = false
    s.hasMarkAnchor = true
  }
  recordRunMetrics(s, font, runStart, boxHeight)
  return true
}

function runSlowRangeTextNode(
  s: RangeSnapCtx,
  inline: SlowRangeInline,
  textNode: Text,
  parent: HTMLElement | null,
  nodeIndex: number,
  textData: string,
  shown: readonly string[] | undefined,
  runStart: number,
): void {
  const {
    options,
    blockIndex,
    relBlockRect,
    clip,
    rootLeft,
    rootTop,
    rootBottom,
    invScale,
    range,
    glyphs,
    paintLines,
    measuresKerning,
    requestKey,
    canvasWidth,
    canvasPairWidth,
  } = s
  const {
    font,
    keys,
    asciiKeys,
    fontSize,
    layoutFont,
    widths,
    asciiWidths,
    pairWidths,
    letterSpacing,
    space,
    color,
    z,
    decorations,
  } = inline
  let utf16Offset = 0
  let clusterIndex = 0
  let boxHeight = 0
  let hasKernPrevious = false
  let kernPrevChar = ''
  let kernPrevLeft = 0
  let kernPrevWidth = -1
  let kernPrevCarry = 0
  let hit: CachedWidthRun | undefined
  let canSync = false
  let synced = false
  let syncSource: Float64Array | undefined
  let syncDelta = 0
  let prevRects: Float64Array | undefined
  let prevDelta = 0
  let suffixStart = Infinity
  let emojiText: boolean
  let clusters: Iterable<string>
  let rawString: boolean
  if (s.cacheRangeRuns && !shown) {
    const styleKey = `${nodeIndex}|${s.blockRunKey}|${inline.runKey}`
    const prevHit = cachedTextRuns.get(textNode)
    if (
      prevHit?.styleKey === styleKey &&
      prevHit.text === textData &&
      sameBox(relBlockRect, prevHit.blockRect)
    ) {
      hit = prevHit
      emojiText = prevHit.emojiText
      clusters = prevHit.clusters
      rawString = prevHit.rawString
      canSync = true
      synced = s.blockSynced
      syncSource = prevHit.rects
    } else {
      s.blockSynced = false
      emojiText = isEmojiCandidate(textData)
      clusters = glyphClusters(textData)
      rawString = typeof clusters === 'string'
      if (
        prevHit?.styleKey === styleKey &&
        prevHit.rawString &&
        rawString &&
        prevHit.bmp &&
        sameBox(relBlockRect, prevHit.blockRect) &&
        !s.justified &&
        !textNode.nextSibling &&
        (parent === s.block || (parent !== null && !parent.nextSibling))
      ) {
        const prevText = prevHit.text
        const nA = prevText.length
        const nB = textData.length
        const minLen = nA < nB ? nA : nB
        let tail = 0
        while (
          tail < minLen &&
          prevText.charCodeAt(nA - 1 - tail) === textData.charCodeAt(nB - 1 - tail)
        ) {
          tail++
        }
        if (tail > 2) {
          suffixStart = nB - tail
          prevRects = prevHit.rects
          prevDelta = nA - nB
        }
      }
      cachedTextRuns.set(
        textNode,
        (hit = {
          styleKey,
          text: textData,
          rects: new Float64Array(textData.length * 5),
          blockRect: undefined,
          emojiText,
          rawString,
          clusters,
          bmp: false,
        }),
      )
      syncSource = hit.rects
    }
  } else {
    emojiText = isEmojiCandidate(textData)
    clusters = glyphClusters(textData)
    rawString = typeof clusters === 'string'
  }
  const rects = hit?.rects
  let bmp = rawString
  const clusterArr = rawString ? null : (clusters as readonly string[])
  const totalItems = rawString ? textData.length : clusterArr!.length
  let pos = 0
  let ci = -1
  while (pos < totalItems) {
    ci++
    let cluster: string
    let step: number
    let asciiCode = -1
    if (rawString) {
      const c0 = textData.charCodeAt(pos)
      if (!shown && (c0 === 32 || (c0 >= 9 && c0 <= 13))) {
        if (!s.gap || inline.keepsSpaces) s.gap += space
        s.afterSpace = true
        s.hasMarkAnchor = hasKernPrevious = false
        s.previousCharacter = ''
        pos++
        utf16Offset++
        continue
      }
      if (c0 >= 33 && c0 <= 126) {
        step = 1
        cluster = SINGLE_CHAR[c0]!
        asciiCode = c0
      } else if (
        c0 >= 0xd800 &&
        c0 <= 0xdbff &&
        pos + 1 < totalItems &&
        textData.charCodeAt(pos + 1) >= 0xdc00 &&
        textData.charCodeAt(pos + 1) <= 0xdfff
      ) {
        step = 2
        bmp = false
        cluster = textData.slice(pos, pos + 2)
      } else {
        step = 1
        cluster = c0 < 128 ? SINGLE_CHAR[c0]! : textData[pos]!
      }
    } else {
      step = 1
      cluster = clusterArr![pos]!
    }
    pos += step
    const share = shown ? shown[clusterIndex++]! : cluster
    const nextOffset = utf16Offset + cluster.length

    if (asciiCode < 0 || shown) {
      const sc = share.length === 1 ? share.charCodeAt(0) : -1
      if (sc === 32 || sc === 160 || (sc >= 9 && (sc <= 13 || (sc > 126 && /^\s$/u.test(share))))) {
        if (sc === 32 || sc <= 13 || (sc !== 0x2007 && sc !== 0x202f && sc !== 0xfeff)) {
          if (!s.gap || inline.keepsSpaces) s.gap += space
          if (sc !== 160) s.afterSpace = true
        }
        s.hasMarkAnchor = hasKernPrevious = false
        s.previousCharacter = ''
        utf16Offset = nextOffset
        continue
      }
      if (!share) {
        hasKernPrevious = false
        utf16Offset = nextOffset
        continue
      }
    }
    let bLeft: number
    let bTop: number
    let bBottom: number
    let bWidth: number
    let bHeight: number
    const boxOff = ci * 5
    if (rects && synced) {
      const sOff = (ci + syncDelta) * 5
      const rLeft = syncSource![sOff]!
      const rTop = syncSource![sOff + 1]!
      const rBottom = syncSource![sOff + 2]!
      bLeft = rLeft + rootLeft
      bTop = rTop + rootTop
      bBottom = rBottom + rootTop
      bWidth = syncSource![sOff + 3]!
      bHeight = syncSource![sOff + 4]!
      if (syncSource !== rects) {
        rects[boxOff] = rLeft
        rects[boxOff + 1] = rTop
        rects[boxOff + 2] = rBottom
        rects[boxOff + 3] = bWidth
        rects[boxOff + 4] = bHeight
      }
    } else {
      range.setEnd(textNode, nextOffset)
      range.setStart(textNode, utf16Offset)
      const d = range.getBoundingClientRect()
      bLeft = d.left
      bTop = d.top
      bBottom = d.bottom
      bWidth = d.width
      bHeight = d.height
      if (rects) {
        const rLeft = bLeft - rootLeft
        const rTop = bTop - rootTop
        const rBottom = bBottom - rootTop
        const sameAt = (arr: Float64Array, off: number): boolean =>
          arr[off] === rLeft &&
          arr[off + 1] === rTop &&
          arr[off + 3] === bWidth &&
          arr[off + 4] === bHeight
        if (canSync && sameAt(rects, boxOff)) {
          synced = true
          syncSource = rects
          syncDelta = 0
        } else {
          rects[boxOff] = rLeft
          rects[boxOff + 1] = rTop
          rects[boxOff + 2] = rBottom
          rects[boxOff + 3] = bWidth
          rects[boxOff + 4] = bHeight
          if (prevRects && pos - 1 > suffixStart + 1 && ci === pos - 1) {
            const prevGlyph = glyphs[glyphs.length - 1]
            const newLine =
              prevGlyph?.block === blockIndex &&
              prevGlyph.lineBottom !== (rootBottom - bBottom) * invScale
            const pOff = (ci + prevDelta) * 5
            if (
              (newLine || (s.align === 'left' && !s.rtl)) &&
              pOff >= 0 &&
              sameAt(prevRects, pOff)
            ) {
              synced = true
              syncSource = prevRects
              syncDelta = prevDelta
            }
          }
        }
      }
    }
    utf16Offset = nextOffset
    if (s.measuresBaselines && (!s.gridDone || s.trackBlockGrid)) s.trackLayoutGrid(bLeft, bWidth)
    const parts =
      !shown || share === cluster
        ? undefined
        : s.expansionBoxes(share, bLeft, bTop, bBottom, bWidth, bHeight, font)
    const partLen = parts ? parts.length : 1
    for (let part = 0; part < partLen; part++) {
      let pLeft = bLeft
      let pTop = bTop
      let pBottom = bBottom
      let pWidth = bWidth
      let pHeight = bHeight
      let character = share
      let partAscii = shown ? -1 : asciiCode
      if (parts) {
        const box = parts[part]!
        pLeft = box.left
        pTop = box.top
        pBottom = box.bottom
        pWidth = box.width
        pHeight = box.height
        character = box.c
        partAscii = -1
      }
      if (pWidth <= 0 || pHeight <= 0) {
        const previous = glyphs[glyphs.length - 1]
        hasKernPrevious = false
        if (!s.hasMarkAnchor || !previous || !/^\p{M}/u.test(character)) continue
        const key = requestKey(font, keys, character, asciiKeys)
        const sequence = s.nextSequence(s.markAnchorLineKey)
        if (options.pixelSnap) paintLines[glyphs.length] = paintLines[glyphs.length - 1]!
        glyphs.push({
          glyphKey: key,
          fontSize,
          originX: previous.originX + previous.advance,
          lineBottom: previous.lineBottom,
          advance: 0,
          ...(options.rtlReflow ? { decorationWidth: 0 } : {}),
          block: blockIndex,
          breakBefore: 'none',
          clip,
          color,
          sequence,
          z,
        })
        continue
      }

      markBox(s, pLeft, pTop, pBottom, pLeft + pWidth)

      const key =
        (partAscii >= 0 ? asciiKeys[partAscii] : undefined) ??
        requestKey(font, keys, character, asciiKeys)
      const previous = glyphs[glyphs.length - 1]
      const sameBlock = previous?.block === blockIndex
      const emoji = partAscii < 0 && emojiText && isEmojiCandidate(character)
      const sharesLine =
        sameBlock &&
        s.hasPrevBounds &&
        Math.min(pBottom, s.prevBottom) - Math.max(pTop, s.prevTop) >
          Math.min(pHeight, s.prevHeight) * 0.5
      const sameEmojiLine = sharesLine && (emoji || s.previousEmoji)
      const lineKey = sameEmojiLine ? s.markAnchorLineKey : Math.round(pTop * 4)
      const sequence = s.nextSequence(lineKey)

      const lineBottom = sameEmojiLine ? previous.lineBottom : (rootBottom - pBottom) * invScale
      const lineChanged = sameBlock && previous.lineBottom !== lineBottom
      let kernShift = 0
      let kernCarry = 0
      let charWidth = -1
      if (hasKernPrevious && measuresKerning && !parts && !emoji && !lineChanged) {
        const firstWidth =
          kernPrevWidth >= 0
            ? kernPrevWidth
            : canvasWidth(layoutFont, widths, asciiWidths, kernPrevChar)
        const shownKern = pLeft - kernPrevLeft - letterSpacing - firstWidth - kernPrevCarry
        if (Math.abs(shownKern) > (s.nativeBrowser ? 0.02 : 0.0025)) {
          charWidth = canvasWidth(layoutFont, widths, asciiWidths, character)
          const pair =
            canvasPairWidth(layoutFont, widths, pairWidths, kernPrevChar, character) -
            firstWidth -
            charWidth
          if (
            Math.abs(pair) > 0.01 &&
            Math.abs(shownKern - pair / 2) <= Math.min(0.25, Math.abs(pair) / 4)
          ) {
            kernCarry = pair - shownKern
            kernShift = kernCarry
          }
        }
      }
      const originX = (pLeft - rootLeft + kernShift) * invScale
      boxHeight ||= pHeight
      if (options.pixelSnap) paintLines[glyphs.length] = snapPixelLine(s, pTop, sharesLine)
      s.hasPrevBounds = true
      s.prevTop = pTop
      s.prevBottom = pBottom
      s.prevHeight = pHeight
      s.previousEmoji = emoji
      const isCjkSoft =
        options.cjkLineBreaking === true && canBreakCjk(s.previousCharacter, character)
      let lone: number
      if (measuresKerning && !parts && !emoji) {
        if (charWidth < 0) charWidth = canvasWidth(layoutFont, widths, asciiWidths, character)
        lone = charWidth + letterSpacing
      } else {
        lone = pWidth
      }
      pushRangeGlyph(
        s,
        key,
        fontSize,
        originX,
        lineBottom,
        (Math.abs(lone - pWidth) < 0.04 ? lone : pWidth) * invScale,
        color,
        sequence,
        z,
        decorations,
        s.afterSpace,
        s.gap,
        s.forced,
        isCjkSoft,
      )
      s.gap = 0
      s.forced = false
      if (parts || emoji) {
        hasKernPrevious = false
      } else {
        hasKernPrevious = true
        kernPrevChar = character
        kernPrevLeft = pLeft
        kernPrevWidth = charWidth
        kernPrevCarry = kernCarry
      }
      s.afterSpace = false
      if (options.cjkLineBreaking) s.previousCharacter = character
      s.markAnchorLineKey = lineKey
      s.hasMarkAnchor = true
    }
  }
  if (hit) {
    hit.blockRect = relBlockRect
    hit.bmp = bmp
  }
  recordRunMetrics(s, font, runStart, boxHeight)
}

/**
 * Captures all DOM reads in one phase. The default Range engine returns
 * synchronously; the Pretext engine is loaded lazily and returns a promise.
 * Glyph animation and rendering use only the resulting static typed data.
 */
export function collectDomSnapshot(
  root: HTMLElement,
  options: DomSdfOptions &
    (
      | { readonly textShaping: 'browser' }
      | { readonly layoutEngine: 'pretext' }
      | { readonly svg: true | DomSvgOptions }
      | { readonly outline: 'css' }
      | { readonly dropShadow: 'css' }
    ),
): Promise<DomLayoutSnapshot>
export function collectDomSnapshot(
  root: HTMLElement,
  options?: DomSdfOptions & {
    readonly layoutEngine?: 'range'
    readonly textShaping?: 'none'
    readonly svg?: false
  },
): DomLayoutSnapshot
export function collectDomSnapshot(
  root: HTMLElement,
  options: DomSdfOptions,
): DomLayoutSnapshot | Promise<DomLayoutSnapshot>
export function collectDomSnapshot(
  root: HTMLElement,
  options: DomSdfOptions = {},
): DomLayoutSnapshot | Promise<DomLayoutSnapshot> {
  if (
    options.svg ||
    options.textShaping === 'browser' ||
    options.layoutEngine === 'pretext' ||
    options.outline === 'css' ||
    options.dropShadow === 'css'
  ) {
    return Promise.all([
      options.layoutEngine === 'pretext' ? import('./pretextLayout.js') : undefined,
      options.textShaping === 'browser' ? import('./browserShaping.js') : undefined,
      options.svg ? import('./svgCapture.js') : undefined,
      options.outline === 'css' || options.dropShadow === 'css'
        ? import('./cssEffects.js')
        : undefined,
    ]).then(([pretext, shaping, svg, cssEffects]) => {
      if (svg && pretext) throw new RangeError('svg requires the Range layout engine')
      svg?.resolveSvgOptions(options.svg!)
      shaping?.validateBrowserShaping(options)
      return collectDomSnapshotSync(root, options, pretext, shaping, svg, cssEffects)
    })
  }
  return collectDomSnapshotSync(root, options)
}

function collectDomSnapshotSync(
  root: HTMLElement,
  options: DomSdfOptions,
  pretext?: typeof PretextLayout,
  shaping?: typeof BrowserShaping,
  svg?: typeof SvgCapture,
  cssEffects?: typeof CssEffects,
): DomLayoutSnapshot {
  const document = root.ownerDocument
  const view = document.defaultView
  if (!view)
    throw new Error('collectDomSnapshot: the element is not attached to a browser document')
  if (!root.isConnected) throw new Error('collectDomSnapshot: the source element must be connected')
  const textSelector = options.textSelector ?? DEFAULT_TEXT_SELECTOR
  const rectSelector = options.rectSelector ?? DEFAULT_RECT_SELECTOR
  const ignoreSelector = options.ignoreSelector ?? DEFAULT_IGNORE_SELECTOR
  const bakeSize = options.bakeSize ?? 96
  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  if (!Number.isFinite(pixelsPerUnit) || pixelsPerUnit <= 0) {
    throw new RangeError('collectDomSnapshot: pixelsPerUnit must be a positive finite number')
  }
  const invScale = 1 / pixelsPerUnit
  const wantCssShadow = options.dropShadow === 'css'
  const wantCssOutline = options.outline === 'css'
  let cssDropShadow: SdfDropShadowOptions | undefined
  let cssOutline: SdfOutlineOptions | undefined
  const rootRect = root.getBoundingClientRect()
  const { left: rootLeft, top: rootTop, bottom: rootBottom } = rootRect
  if (rootRect.width <= 0 || rootRect.height <= 0) {
    throw new Error('collectDomSnapshot: the source element has no layout box')
  }
  if (options.layoutEngine !== undefined && !['range', 'pretext'].includes(options.layoutEngine)) {
    throw new RangeError("collectDomSnapshot: layoutEngine must be 'range' or 'pretext'")
  }

  const glyphs: MutableGlyph[] = []
  const blockLayouts: TextBlockLayout[] = []
  let afterSpace = true
  let hasAnyDecorations = false as boolean
  const rects: RectLayout[] = []
  const requests = new Map<string, GlyphRequest>()
  let lineCount = 0
  interface BlockStyle {
    readonly overflowX: string
    readonly overflowY: string
    readonly insetLeft: number
    readonly insetRight: number
    readonly insetTop: number
    readonly textIndent: string
    readonly rtl: boolean
    readonly align: TextAlign
    readonly lastAlign: TextAlign
    readonly justified: boolean
    readonly lineHeightRaw: string
    tk?: string
  }
  interface NodeRecord {
    readonly el: Element
    readonly u: NodeRecord | null
    readonly owner: Element | null
    readonly ig: boolean
    readonly do: Element | null
    readonly k?: string | undefined
    readonly kid?: number | undefined
    readonly p?: NodeRecord | undefined
    s?: CSSStyleDeclaration
    d?: string
    b?: boolean
    o?: number
    h?: boolean
    dec?: readonly Element[]
    inline?: InlineStyle | null
    blk?: BlockStyle
    paragraph?: Element | null
  }
  const defaultTextAttr = textSelector === DEFAULT_TEXT_SELECTOR
  const defaultIgnoreAttr = ignoreSelector === DEFAULT_IGNORE_SELECTOR
  const attrOnly = defaultTextAttr && defaultIgnoreAttr
  const fonts = document.fonts as FontFaceSet | undefined
  const nativeBrowser =
    'CanvasRenderingContext2D' in view &&
    'OffscreenCanvas' in view &&
    fonts?.status === 'loaded' &&
    Function.prototype.toString.call(view.OffscreenCanvas).includes('[native')
  if (nativeBrowser && fonts.size !== lastFontSetSize) {
    lastFontSetSize = fonts.size
    sharedWidthsByFont = new Map()
    sharedAsciiWidthsByFont = new Map()
    sharedPairWidthsByFont = new Map()
    cachedTextRuns = new WeakMap()
    cachedBlockTemplates = new WeakMap()
  }
  const getContextDescriptor = Object.getOwnPropertyDescriptor(
    view.HTMLCanvasElement.prototype,
    'getContext',
  )?.value as object | undefined
  const nativeCanvas = nativeBrowser && !(getContextDescriptor && 'mock' in getContextDescriptor)
  let share = !svg && !('mock' in (view as { getComputedStyle: object }).getComputedStyle)
  let shareChecked = false
  const canShare = (): boolean => {
    if (!share) return false
    if (!shareChecked) {
      shareChecked = true
      try {
        for (const s of (root.getRootNode() as { styleSheets?: StyleSheetList }).styleSheets ??
          []) {
          if (s.disabled) continue
          if (hasNonShareableRule(s.cssRules)) {
            share = false
            return false
          }
        }
      } catch {
        share = false
        return false
      }
    }
    return share
  }
  const pathStyles = new Map<string, NodeRecord>()
  const nodes = new Map<Element, NodeRecord>()
  let rootRec: NodeRecord | undefined
  let nextNodeKid = 1
  const attrFlagOf = (name: string): number =>
    name === 'data-text-block' || name === 'data-sdf-block'
      ? 1
      : name === 'data-text-ignore' || name === 'data-sdf-ignore'
        ? 2
        : name === DEPTH_ATTRIBUTE || name === LEGACY_DEPTH_ATTRIBUTE
          ? 4
          : 0
  const nodeOf = (el: Element): NodeRecord => {
    let rec = nodes.get(el)
    if (!rec) {
      const parent = el === root ? null : el.parentElement
      const u = parent ? (parent === root && rootRec ? rootRec : nodeOf(parent)) : null
      const attrs = el.attributes
      const attrCount = attrs.length
      const hasAttrs = !attrOnly || attrCount > 0
      const parentKid = u ? (u.p ? u.p.kid! : u.kid!) : 0
      let k =
        share && (el === root || u?.k !== undefined) ? `${parentKid}>${el.localName}` : undefined
      let attrFlags = 0
      if (attrCount > 0) {
        const buildK = k !== undefined && el !== root
        for (let i = 0; i < attrCount; i++) {
          const a = attrs[i]!
          const name = a.name
          attrFlags |= attrFlagOf(name)
          if (buildK) {
            const value = a.value
            k = `${k}\u0001${name}=${
              name === 'style' && value
                ? (strippedStyleCache.get(value) ?? stripStyleInsets(value))
                : value
            }`
          }
        }
      }
      let p = k ? pathStyles.get(k) : undefined
      if (p !== undefined && !canShare()) {
        p = undefined
        k = undefined
      }
      const kid = k && !p ? nextNodeKid++ : undefined
      rec = {
        el,
        u,
        owner:
          hasAttrs && (defaultTextAttr ? (attrFlags & 1) !== 0 : el.matches(textSelector))
            ? el
            : (u?.owner ?? null),
        ig:
          (u?.ig ?? false) ||
          (hasAttrs && (defaultIgnoreAttr ? (attrFlags & 2) !== 0 : el.matches(ignoreSelector))),
        do: (attrFlags & 4) !== 0 ? el : (u?.do ?? null),
        k,
        kid,
        p,
      }
      if (k && !p) pathStyles.set(k, rec)
      nodes.set(el, rec)
      if (el === root) rootRec = rec
    }
    return rec
  }
  const styleOf = (el: Element, rec = nodeOf(el)): CSSStyleDeclaration =>
    (rec.s ??= rec.p ? styleOf(rec.p.el, rec.p) : view.getComputedStyle(el))
  const opacityOf = (el: Element, rec = nodeOf(el)): number =>
    (rec.o ??= rec.p
      ? opacityOf(rec.p.el, rec.p)
      : (Number.parseFloat(styleOf(el, rec).opacity) || 0) *
        (rec.u ? opacityOf(rec.u.el, rec.u) : 1))
  const displayNone = (el: Element, rec = nodeOf(el)): boolean =>
    (rec.h ??= rec.p
      ? displayNone(rec.p.el, rec.p)
      : (rec.u !== null && displayNone(rec.u.el, rec.u)) ||
        (rec.d ??= styleOf(el, rec).display) === 'none')
  const isInlineBox = (el: Element, rec = nodeOf(el)): boolean =>
    (rec.b ??= rec.p
      ? isInlineBox(rec.p.el, rec.p)
      : /^(|inline.*|contents)$/.test((rec.d ??= styleOf(el, rec).display)))
  const decorationsOf = (el: Element, rec = nodeOf(el)): readonly Element[] => {
    if (!rec.dec) {
      const inherited = rec.u ? decorationsOf(rec.u.el, rec.u) : EMPTY_DECORATION_OWNERS
      const style = styleOf(el, rec)
      const line = style.textDecorationLine || style.textDecoration
      rec.dec =
        line &&
        line !== 'none' &&
        /underline|overline|line-through/.test(line) &&
        (!style.textDecorationStyle || style.textDecorationStyle === 'solid')
          ? [el, ...inherited]
          : inherited
    }
    return rec.dec
  }
  // Inheriting matters: inline markup inside a positioned block (`<strong>`, a `<code>` span)
  // would otherwise fall back to the default depth while its surrounding text sits forward.
  const depthOf = (element: Element, fallback: number): number => {
    const owner = nodeOf(element).do
    return owner
      ? parsePx(
          owner.getAttribute(DEPTH_ATTRIBUTE) ?? owner.getAttribute(LEGACY_DEPTH_ATTRIBUTE),
          fallback,
        )
      : fallback
  }
  const isIgnored = (element: Element): boolean => nodeOf(element).ig
  const readCssEffects = (style: CSSStyleDeclaration, fontSize: number, opacity: number): void => {
    if (!cssEffects) return
    if (wantCssShadow && !cssDropShadow) {
      cssDropShadow = cssEffects.parseCssTextShadow(
        document,
        parseCssColor,
        style,
        fontSize,
        invScale,
        opacity,
      )
    }
    if (wantCssOutline && !cssOutline) {
      cssOutline = cssEffects.parseCssTextStroke(
        document,
        parseCssColor,
        style,
        fontSize,
        invScale,
        opacity,
      )
    }
  }
  if (wantCssShadow || wantCssOutline) {
    const rootStyle = styleOf(root)
    readCssEffects(rootStyle, parsePx(rootStyle.fontSize, 16), opacityOf(root))
  }

  const svgRunner = svg
    ? svg.createSvgRunner(
        root,
        options.svg!,
        {
          style: styleOf,
          opacity: opacityOf,
          displayNone,
          ignored: isIgnored,
          color: (value: string, opacity: number) => cssColorToSrgba(document, value, opacity),
          requests,
          rootLeft,
          rootBottom,
          invScale,
        },
        depthOf,
        options.textDepth ?? 1,
        glyphs,
        textSelector,
        rootRect,
        blockLayouts,
      )
    : null
  const blocks = [
    ...(root.matches(textSelector) ? [root] : []),
    ...root.querySelectorAll<HTMLElement>(textSelector),
  ]
  let activeBlock: Element | null = null
  const filterState = { skippedNested: false }
  const consumeSkipped = (state: { skippedNested: boolean }): boolean => {
    if (!state.skippedNested) return false
    state.skippedNested = false
    return true
  }
  const blockSet = blocks.length > 1 ? new Set<Element>(blocks) : null
  const treeWalkerFn = (document as { createTreeWalker: object }).createTreeWalker
  const useNativeWalk =
    !('mock' in treeWalkerFn) && Function.prototype.toString.call(treeWalkerFn).includes('[native')
  const nestedBlockFilter: NodeFilter | null =
    !useNativeWalk && blockSet
      ? (node: Node) => {
          if (node.nodeType === 1 && node !== activeBlock && blockSet.has(node as Element)) {
            filterState.skippedNested = true
            return 2 // NodeFilter.FILTER_REJECT
          }
          return 1 // NodeFilter.FILTER_ACCEPT
        }
      : null

  const layoutEngine = options.layoutEngine ?? 'range'
  // Plain templates contain per-glyph requests. Shaped runs also carry language, slices
  // and motion origins that depend on preceding blocks.
  const cacheRangeRuns =
    layoutEngine === 'range' && nativeBrowser && !options.reshape && !shaping && !svg
  if (options.rtlReflow && layoutEngine !== 'range') {
    throw new RangeError('collectDomSnapshot: rtlReflow requires the Range layout engine')
  }
  let range: Range | undefined
  const appendBrowserRuns = shaping?.createBrowserCapture(document)
  // Font metrics for decorations, and advances that split a text-transform expansion.
  let fontProbe: MetricsContext | null | undefined
  // Metrics are size-dependent, so key by the full Canvas font, not the atlas key.
  // Keep the cache local: a subsequent capture may run after a webfont has loaded.
  const metricsByFont = new Map<string, CanvasFontMetrics>()
  // Range text runs as [font, first glyph, end], with the text box height the DOM gave each
  // font and whether any glyph edge, taken from the root's, misses the layout grid at CSS or
  // device scale. One pass after the walk turns these into the browser's own baselines; see
  // `layoutDescents`. jsdom has no 2D canvas to measure with and logs an error when asked.
  const measuresBaselines = 'CanvasRenderingContext2D' in view
  const deviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  const textRuns: (readonly [FontStyleSnapshot, number, number])[] = []
  const hitRuns: [FontStyleSnapshot, number, number, number | undefined][] = []
  const pendingTemplates: [Element, CachedBlockTemplate, number, number][] = []
  const EMPTY_GLYPHS: readonly GlyphLayout[] = []
  const snapTmplPrefix = `${rootRect.height}|${rootLeft}|${deviceScale}|${invScale}|${bakeSize}|${!!options.cjkLineBreaking}|${!!options.rtlReflow}|${options.textBackend ?? 'sdf'}`
  let rs: RangeSnapCtx | undefined
  let trackBlockGrid = false
  let blockOffCss = false
  let blockOffDev = false
  const boxHeights = new Map<FontStyleSnapshot, number>()
  let offCssGrid = false
  let offDeviceGrid = false
  let gridDone = false
  const absRootLeft = Math.abs(rootLeft)
  const scale64Device = 64 * deviceScale
  const offBox = (l: number, w: number, scale64: number): boolean =>
    offLayoutGrid(l, rootLeft, scale64, absRootLeft) ||
    offLayoutGrid(l + w, rootLeft, scale64, absRootLeft)
  const trackLayoutGrid = (l: number, w: number): void => {
    if (((trackBlockGrid && !blockOffCss) || (!gridDone && !offCssGrid)) && offBox(l, w, 64)) {
      if (trackBlockGrid) blockOffCss = true
      if (!gridDone) offCssGrid = true
    }
    if (
      deviceScale !== 1 &&
      ((trackBlockGrid && !blockOffDev) || (!gridDone && !offDeviceGrid)) &&
      offBox(l, w, scale64Device)
    ) {
      if (trackBlockGrid) blockOffDev = true
      if (!gridDone) offDeviceGrid = true
    }
    if (!gridDone && offCssGrid && (deviceScale === 1 || offDeviceGrid)) gridDone = true
    if (rs) {
      rs.blockOffCss = blockOffCss
      rs.blockOffDev = blockOffDev
      rs.gridDone = gridDone
    }
  }
  // A layout pixel can only be the device's or the CSS one where every glyph edge is whole
  // on that grid; text laid out at a device scale leaves edges between CSS grid lines.
  const layoutScales = (): number[] => [
    ...(deviceScale === 1 || offDeviceGrid ? [] : [deviceScale]),
    ...(offCssGrid ? [] : [1]),
  ]

  // Pair kerning and lone widths as Canvas shapes them, at the run's CSS size, for the Range
  // walk's kerning shift (below), on a context of their own: an OffscreenCanvas, which every
  // browser that can draw the result has, and jsdom does not. Keyed per layout font.
  const measuresKerning = 'OffscreenCanvas' in view
  let kerningContext: OffscreenCanvasRenderingContext2D | null | undefined
  let lastKerningFont = ''
  const ensureKerningContext = (): OffscreenCanvasRenderingContext2D | null => {
    if (kerningContext === undefined) {
      kerningContext =
        (nativeBrowser ? sharedKerningContext : undefined) ??
        new (view as Window & { OffscreenCanvas: typeof OffscreenCanvas }).OffscreenCanvas(
          1,
          1,
        ).getContext('2d')
      if (kerningContext) kerningContext.letterSpacing = '0px'
      if (nativeBrowser) sharedKerningContext = kerningContext
    }
    return kerningContext
  }
  const ensureFontProbe = (): MetricsContext | null => {
    if (fontProbe === undefined) {
      if (nativeCanvas) {
        const probe = ensureKerningContext()
        if (probe) return (fontProbe = probe)
      }
      fontProbe = document.createElement('canvas').getContext('2d')
    }
    return fontProbe
  }

  const readDecorations = (
    parent: HTMLElement,
    layoutFont: string,
    fontSize: number,
    opacity: number,
  ): readonly TextDecorationLayout[] => {
    const owners = decorationsOf(parent)
    if (owners.length === 0) return EMPTY_DECORATION_OWNERS
    const probe = ensureFontProbe()
    const [ascent, descent] = probe
      ? fontMetrics(probe, layoutFont, fontSize, metricsByFont)
      : [fontSize * 0.8, fontSize * 0.2]
    if (probe && probe === kerningContext) lastKerningFont = ''
    const result: TextDecorationLayout[] = []
    for (const owner of owners) {
      const style = styleOf(owner)
      const lineTokens = (style.textDecorationLine || style.textDecoration || '').split(/\s+/)
      const cssSize = parsePx(style.fontSize, fontSize)
      const thickness = Math.max(0, parsePx(style.textDecorationThickness, cssSize / 16, cssSize))
      const underlineOffset = parsePx(style.textUnderlineOffset, cssSize * 0.1, cssSize)
      const color = cssColorToSrgba(
        document,
        !style.textDecorationColor || style.textDecorationColor === 'currentcolor'
          ? style.color
          : style.textDecorationColor,
        opacity,
      )
      for (const line of ['underline', 'overline', 'line-through'] as const) {
        if (!lineTokens.includes(line)) continue
        const offset =
          descent +
          (line === 'underline' ? -underlineOffset : line === 'overline' ? ascent : fontSize * 0.3)
        result.push({ line, color, thickness: thickness * invScale, offset: offset * invScale })
      }
    }
    return result
  }
  // Every value below depends only on the text node's parent element, but a
  // block routinely holds many text nodes per element (inline markup, text split
  // around <strong>), so resolve each parent once. `null` marks a skipped one.
  interface InlineStyle {
    readonly decorations: readonly TextDecorationLayout[]
    readonly font: FontStyleSnapshot
    readonly keys: Map<string, string>
    readonly asciiKeys: (string | undefined)[]
    readonly fontSize: number
    readonly layoutFont: string
    readonly widths: Map<string, number>
    readonly asciiWidths: Float64Array
    readonly pairWidths: Map<number, number>
    readonly letterSpacing: number
    readonly wordSpacing: number
    /**
     * One space in this style, with its letter and word spacing: what reflow puts between the
     * words a whitespace run joins. Zero where Canvas cannot measure it (jsdom).
     */
    readonly space: number
    /** Whether `white-space` keeps each space of a run instead of collapsing it to one. */
    readonly keepsSpaces: boolean
    readonly color: readonly [number, number, number, number]
    readonly z: number
    /** Computed `text-transform`; null when it leaves the text as written. */
    readonly transform: TextTransform | null
    readonly runKey: string
    tk?: string
  }
  type FontEntry = readonly [
    FontStyleSnapshot,
    Map<string, string>,
    string,
    Map<string, number>,
    number,
    (string | undefined)[],
    Float64Array,
    Map<number, number>,
  ]
  const capturedKeys = new Map<string, readonly [Map<string, string>, (string | undefined)[]]>()
  const fontEntries = new Map<string, FontEntry>()
  // Automatic optical sizing can select a different outline at each CSS size.
  // Keep SDF's usual size-independent atlas sharing, but distinguish those
  // requests when the app has explicitly selected the outline backend.
  const fontRequestKey = (font: FontStyleSnapshot): string =>
    options.textBackend === 'windfoil' && font.opticalSizing === 'auto'
      ? `${font.key}|${font.size}`
      : font.key
  const requestKey = (
    font: FontStyleSnapshot,
    keys: Map<string, string>,
    character: string,
    asciiKeys?: (string | undefined)[],
  ): string => {
    const code = asciiKeys && character.length === 1 ? character.charCodeAt(0) : -1
    let key = code >= 0 && code < 128 ? asciiKeys![code] : keys.get(character)
    if (key === undefined) {
      key = `${fontRequestKey(font)}\u0000${character}`
      if (asciiKeys && code >= 0 && code < 128) asciiKeys[code] = key
      else keys.set(character, key)
      requests.set(key, { key, character, font })
    }
    return key
  }

  const measureCanvasWidth = (cssFont: string, text: string): number => {
    const ctx = ensureKerningContext()
    if (!ctx) return 0
    if (lastKerningFont !== cssFont) {
      ctx.font = lastKerningFont = cssFont
    }
    return ctx.measureText(text).width
  }

  const canvasWidth = (
    cssFont: string,
    widths: Map<string, number>,
    asciiWidths: Float64Array,
    text: string,
  ): number => {
    const code = text.length === 1 ? text.charCodeAt(0) : -1
    if (code >= 0 && code < 128) {
      const width = asciiWidths[code]!
      return width >= 0 ? width : (asciiWidths[code] = measureCanvasWidth(cssFont, text))
    }
    let width = widths.get(text)
    if (width === undefined) widths.set(text, (width = measureCanvasWidth(cssFont, text)))
    return width
  }

  const canvasPairWidth = (
    cssFont: string,
    widths: Map<string, number>,
    pairWidths: Map<number, number>,
    first: string,
    second: string,
  ): number => {
    const c0 = first.length === 1 ? first.charCodeAt(0) : -1
    const c1 = second.length === 1 ? second.charCodeAt(0) : -1
    if (c0 >= 0 && c0 < 128 && c1 >= 0 && c1 < 128) {
      const pairKey = (c0 << 7) | c1
      let width = pairWidths.get(pairKey)
      if (width === undefined) {
        pairWidths.set(pairKey, (width = measureCanvasWidth(cssFont, first + second)))
      }
      return width
    }
    const text = first + second
    let width = widths.get(text)
    if (width === undefined) widths.set(text, (width = measureCanvasWidth(cssFont, text)))
    return width
  }

  const resolveFont = (style: CSSStyleDeclaration): FontEntry => {
    const shorthand = style.fontKerning && style.font
    let entry = shorthand ? fontEntries.get(shorthand) : undefined
    if (entry) return entry
    const or = (v: string, d = 'normal') => v || d
    const family = style.fontFamily
    const weight = or(style.fontWeight, '400')
    const fontStyle = or(style.fontStyle)
    const stretch = or(style.fontStretch)
    const variant = or(style.fontVariant || style.fontVariantCaps)
    const kerning = or(style.fontKerning, 'auto')
    const featureSettings = or(style.fontFeatureSettings)
    const variationSettings = or(style.fontVariationSettings)
    const opticalSizing = or(style.fontOpticalSizing, 'auto')
    const key = `${family}|${weight}|${fontStyle}|${stretch}|${variant}|${kerning}|${featureSettings}|${variationSettings}|${opticalSizing}`
    const size = parsePx(style.fontSize, 16)
    const cacheKey = `${key}\u0000${size}`
    entry = fontEntries.get(cacheKey)
    if (!entry) {
      const font: FontStyleSnapshot = {
        key,
        canvasFont: canvasFont(style, bakeSize),
        family,
        weight,
        style: fontStyle,
        stretch,
        variant,
        kerning,
        featureSettings,
        variationSettings,
        opticalSizing,
        size,
      }
      const reqKey = fontRequestKey(font)
      let captured = capturedKeys.get(reqKey)
      if (!captured) {
        captured = [new Map<string, string>(), new Array<string | undefined>(128)]
        capturedKeys.set(reqKey, captured)
      }
      const [keys, asciiKeys] = captured
      const layoutFont = font.canvasFont.replace(`${bakeSize}px`, `${size}px`)
      let widths = nativeBrowser ? sharedWidthsByFont.get(layoutFont) : undefined
      let asciiWidths = nativeBrowser ? sharedAsciiWidthsByFont.get(layoutFont) : undefined
      let pairWidths = nativeBrowser ? sharedPairWidthsByFont.get(layoutFont) : undefined
      if (!widths || !asciiWidths || !pairWidths) {
        if (nativeBrowser && sharedWidthsByFont.size >= MAX_SHARED_FONT_CACHES) {
          sharedWidthsByFont.clear()
          sharedAsciiWidthsByFont.clear()
          sharedPairWidthsByFont.clear()
        }
        widths ??= new Map<string, number>()
        asciiWidths ??= new Float64Array(128).fill(-1)
        pairWidths ??= new Map<number, number>()
        if (nativeBrowser) {
          sharedWidthsByFont.set(layoutFont, widths)
          sharedAsciiWidthsByFont.set(layoutFont, asciiWidths)
          sharedPairWidthsByFont.set(layoutFont, pairWidths)
        }
      }
      entry = [
        font,
        keys,
        layoutFont,
        widths,
        measuresKerning ? canvasWidth(layoutFont, widths, asciiWidths, ' ') : 0,
        asciiKeys,
        asciiWidths,
        pairWidths,
      ]
      fontEntries.set(cacheKey, entry)
    }
    if (shorthand) fontEntries.set(shorthand, entry)
    return entry
  }

  const resolveInline = (parent: HTMLElement): InlineStyle | null => {
    const style = styleOf(parent)
    if (isHidden(style)) return null
    const opacity = opacityOf(parent)
    if (opacity <= 0) return null
    const [font, keys, layoutFont, widths, space, asciiKeys, asciiWidths, pairWidths] =
      resolveFont(style)
    if ((wantCssShadow && !cssDropShadow) || (wantCssOutline && !cssOutline)) {
      readCssEffects(style, font.size, opacity)
    }
    const spacing = parsePx(style.letterSpacing, 0, font.size)
    const wordSpacing = parsePx(style.wordSpacing, 0, font.size)
    const whiteSpace = style.whiteSpace
    const decorations = readDecorations(parent, layoutFont, font.size, opacity)
    if (decorations.length > 0) hasAnyDecorations = true
    return {
      decorations,
      font,
      keys,
      asciiKeys,
      fontSize: font.size * invScale,
      layoutFont,
      widths,
      asciiWidths,
      pairWidths,
      letterSpacing: spacing,
      wordSpacing,
      space: space && (space + spacing + wordSpacing) * invScale,
      keepsSpaces: whiteSpace !== 'normal' && /pre(?!-l)|bre/.test(whiteSpace),
      color: cssColorToSrgba(document, style.color, opacity),
      z: depthOf(parent, options.textDepth ?? 1),
      transform: resolveTextTransform(style.textTransform, parent),
      runKey: `${layoutFont}|${spacing}|${wordSpacing}`,
    }
  }

  const transformSeed = (node: Text, transform: TextTransform): string | undefined =>
    transform.caseMap === 'capitalize' ? precedingCharacter(node, styleOf) : undefined

  const expansionBoxes = (
    share: string,
    bLeft: number,
    bTop: number,
    bBottom: number,
    bWidth: number,
    bHeight: number,
    font: FontStyleSnapshot,
  ): (GlyphBox & { readonly c: string })[] | undefined => {
    const probe = share.length > 1 ? ensureFontProbe() : null
    if (probe && probe === kerningContext) lastKerningFont = ''
    return measureExpansionBoxes(share, bLeft, bTop, bBottom, bWidth, bHeight, font, probe)
  }

  const paragraphOf = (el: Element, rec: NodeRecord, block: Element): Element =>
    el === block || !isInlineBox(el, rec)
      ? el
      : rec.u?.owner === block
        ? (rec.u.paragraph ??= paragraphOf(rec.u.el, rec.u, block))
        : block

  const resolveParent = (parent: HTMLElement, rec = nodeOf(parent)) => {
    if (rec.inline === undefined) {
      if (rec.p) {
        if (rec.p.inline === undefined) resolveParent(rec.p.el as HTMLElement)
        rec.inline = rec.ig ? null : rec.p.inline!
      } else {
        rec.inline = rec.ig || displayNone(parent, rec) ? null : resolveInline(parent)
      }
      rec.paragraph =
        pretext && rec.owner && rec.inline ? paragraphOf(parent, rec, rec.owner) : null
    }
    return rec as NodeRecord & {
      readonly inline: InlineStyle | null
      readonly paragraph: Element | null
    }
  }

  const pretextCapture = pretext?.createPretextCapture(
    root,
    document,
    options,
    bakeSize,
    invScale,
    rootRect,
    measuresBaselines,
    deviceScale,
    boxHeights,
    glyphs,
    displayNone,
    isInlineBox,
    isIgnored,
    resolveParent,
    transformSeed,
    requestKey,
    parsePx,
    canvasFont,
    (context, font, fontSize) => fontMetrics(context, font, fontSize, metricsByFont),
    (box) => trackLayoutGrid(box.left, box.width),
    (context) => layoutDescents(context, boxHeights, layoutScales(), bakeSize, metricsByFont)[1],
    canBreakCjk,
  )
  fontProbe = pretextCapture?.[0]
  // The layout pixel in CSS pixels, once the grid or the fonts single it out.
  let layoutScale = pretextCapture?.[1]
  // For `pixelSnap`: the painted line of each Range glyph, by glyph index, and the top of the
  // highest text box of each line.
  const paintLines: number[] = []
  const lineTops: number[] = []
  const sequences = new Map<number, number>()
  let hasLastSeq = false
  let lastSeqKey = 0
  let lastSeqNext = 0
  const nextSequence = (lineKey: number, count = 1): number => {
    if (hasLastSeq && lineKey === lastSeqKey) {
      const seq = lastSeqNext
      lastSeqNext += count
      return seq
    }
    if (hasLastSeq) sequences.set(lastSeqKey, lastSeqNext)
    hasLastSeq = true
    lastSeqKey = lineKey
    const seq = sequences.get(lineKey) ?? 0
    lastSeqNext = seq + count
    sequences.set(lineKey, lastSeqNext)
    return seq
  }

  const blockStyleOf = (el: Element, rec = nodeOf(el)): BlockStyle => {
    if (rec.blk) return rec.blk
    if (rec.p) return (rec.blk = blockStyleOf(rec.p.el, rec.p))
    const blockStyle = styleOf(el, rec)
    const overflow = blockStyle.overflow
    const rtl = blockStyle.direction === 'rtl'
    const align = physicalAlign(blockStyle.textAlign, rtl)
    const lastValue = blockStyle.textAlignLast
    const lastAlign = physicalAlign(
      lastValue && lastValue !== 'auto' ? lastValue : align === 'justify' ? '' : align,
      rtl,
    )
    return (rec.blk = {
      overflowX: blockStyle.overflowX || overflow || 'visible',
      overflowY: blockStyle.overflowY || overflow || 'visible',
      insetLeft: inset(blockStyle, 'Left'),
      insetRight: inset(blockStyle, 'Right'),
      insetTop: inset(blockStyle, 'Top'),
      textIndent: blockStyle.textIndent,
      rtl,
      align,
      lastAlign,
      justified: align === 'justify' || lastAlign === 'justify',
      lineHeightRaw: blockStyle.lineHeight,
    })
  }
  const toRect = (b: DOMRect): [number, number, number, number] => [
    (b.left - rootLeft) * invScale,
    (rootBottom - b.bottom) * invScale,
    (b.right - rootLeft) * invScale,
    (rootBottom - b.top) * invScale,
  ]
  for (let blockIndex = 0; blockIndex < blocks.length; blockIndex++) {
    const block = blocks[blockIndex]!
    // The array index is the glyphs' block reference, so every block gets an
    // entry even when it contributes no text.
    blockLayouts[blockIndex] = EMPTY_BLOCK
    const blockRec = nodeOf(block)
    if (blockRec.ig || displayNone(block, blockRec)) continue
    const blockRect = block === root ? rootRect : block.getBoundingClientRect()
    if (blockRect.width <= 0 || blockRect.height <= 0) continue
    const relLeft = blockRect.left - rootLeft
    const relTop = blockRect.top - rootTop
    const relWidth = blockRect.width
    const relHeight = blockRect.height
    const blockStyle = blockStyleOf(block, blockRec)
    const {
      overflowX,
      overflowY,
      insetLeft,
      insetRight,
      insetTop,
      textIndent,
      rtl,
      align,
      lastAlign,
      justified,
      lineHeightRaw,
    } = blockStyle
    const blockStart = glyphs.length
    const lineCountBefore = lineCount

    let tmplReady = false
    let templateTextNode: Text | null = null
    let templateText = ''
    let tmplScrollLeft = 0
    let tmplScrollTop = 0
    let tmplInlineTk = ''
    let tmplBlkTk = ''
    let templateBoxHeight = 0
    trackBlockGrid = false
    blockOffCss = false
    blockOffDev = false
    const canTemplate =
      cacheRangeRuns &&
      !options.pixelSnap &&
      !block.firstElementChild &&
      block.firstChild !== null &&
      block.firstChild === block.lastChild &&
      block.firstChild.nodeType === 3
    if (canTemplate) {
      const parentRec = resolveParent(block, blockRec)
      const inline = parentRec.inline
      if (
        inline &&
        parentRec.owner === block &&
        !inline.transform &&
        inline.decorations.length === 0
      ) {
        const templateFont = inline.font
        templateTextNode = block.firstChild as Text
        templateText = templateTextNode.data
        const c = inline.color
        tmplInlineTk =
          inline.tk ??
          (inline.tk = `${inline.layoutFont}|${templateFont.key}|${inline.letterSpacing}|${inline.wordSpacing}|${inline.z}|${inline.keepsSpaces}|${c[0]},${c[1]},${c[2]},${c[3]}`)
        tmplBlkTk =
          blockStyle.tk ??
          (blockStyle.tk = `${overflowX}|${overflowY}|${insetLeft}|${insetRight}|${insetTop}|${textIndent}|${rtl}|${align}|${lastAlign}|${lineHeightRaw}`)
        tmplScrollLeft = block.scrollLeft
        tmplScrollTop = block.scrollTop
        const tmpl = cachedBlockTemplates.get(block)
        if (
          tmpl?.n === templateTextNode &&
          tmpl.s === templateText &&
          tmpl.bi === blockIndex &&
          tmpl.sl === tmplScrollLeft &&
          tmpl.st === tmplScrollTop &&
          tmpl.it === tmplInlineTk &&
          tmpl.bt === tmplBlkTk &&
          tmpl.p === snapTmplPrefix &&
          tmpl.r.left === relLeft &&
          tmpl.r.top === relTop &&
          tmpl.r.width === relWidth &&
          tmpl.r.height === relHeight
        ) {
          const immutableHit = isImmutableCapture()
          const tGlyphs = tmpl.g
          if (immutableHit) {
            for (let i = 0, len = tGlyphs.length; i < len; i++) glyphs.push(tGlyphs[i]!)
          } else {
            const hitClip: [number, number, number, number] = [...tmpl.c]
            for (let i = 0, len = tGlyphs.length; i < len; i++) {
              glyphs.push({ ...tGlyphs[i]!, clip: hitClip })
            }
          }
          const tReq = tmpl.req
          for (let i = 0, len = tReq.length; i < len; i++) {
            const req = tReq[i]!
            if (!requests.has(req.key)) requests.set(req.key, req)
          }
          if (measuresBaselines) {
            if (tmpl.oc) offCssGrid = true
            if (tmpl.od) offDeviceGrid = true
            if (offCssGrid && (deviceScale === 1 || offDeviceGrid)) gridDone = true
            if (tmpl.bh > 0) {
              const prevHitRun = hitRuns[hitRuns.length - 1]
              if (
                prevHitRun?.[0] === templateFont &&
                prevHitRun[2] === blockStart &&
                prevHitRun[3] === tmpl.bo
              ) {
                prevHitRun[2] = glyphs.length
              } else {
                hitRuns.push([templateFont, blockStart, glyphs.length, tmpl.bo])
              }
              if (!boxHeights.has(templateFont)) boxHeights.set(templateFont, tmpl.bh)
            }
          }
          lineCount += tmpl.l
          if (tGlyphs.length > 0) {
            blockLayouts[blockIndex] = immutableHit
              ? tmpl.bl
              : { ...tmpl.bl, clip: toRect(blockRect) }
          }
          afterSpace = true
          continue
        }
        tmplReady = true
        trackBlockGrid = measuresBaselines
      }
    }

    const relBlockRect: BlockBox = {
      left: relLeft,
      top: relTop,
      width: relWidth,
      height: relHeight,
    }
    const clip = toRect(blockRect)
    const layoutClip = [clip[0], clip[1], clip[2], clip[3]] as const
    let minLeft = blockRect.left
    let maxRight = blockRect.right
    let minTop = blockRect.top
    let maxBottom = blockRect.bottom
    const includeTextBox = (left: number, top: number, bottom: number, width: number): void => {
      if (left < minLeft) minLeft = left
      if (left + width > maxRight) maxRight = left + width
      if (top < minTop) minTop = top
      if (bottom > maxBottom) maxBottom = bottom
    }
    const includeTextBoxObj = (box: GlyphBox): void =>
      includeTextBox(box.left, box.top, box.bottom, box.width)
    let blockLeft = clip[0] + insetLeft * invScale
    let blockWidth = clip[2] - clip[0] - (insetLeft + insetRight) * invScale

    if (appendBrowserRuns) {
      const lineKeys = new Set<string>()
      appendBrowserRuns(block, {
        options,
        style: styleOf,
        inline: (parent) => {
          const record = resolveParent(parent)
          return record.owner === block ? record.inline : null
        },
        signal: options.signal,
        blockIndex,
        rootRect,
        invScale,
        clip,
        glyphs,
        requests,
        lineKeys,
        lineSequences: new Map(),
        ...(svgRunner
          ? {
              svg: (element: Element, sequence: number) => {
                svgRunner.capture(element, blockIndex, clip, sequence)
              },
            }
          : {}),
        box: (font, box) => {
          includeTextBoxObj(box)
          if (measuresBaselines) {
            trackLayoutGrid(box.left, box.width)
            if (!boxHeights.has(font)) boxHeights.set(font, box.height)
          }
        },
      })
      lineCount += lineKeys.size
      // A shaped run arrives with the descent Canvas reports at its CSS size, which is the
      // layout's only where a layout pixel is a CSS pixel. Its glyphs join the same pass.
      if (measuresBaselines)
        for (let index = blockStart; index < glyphs.length; index++) {
          const glyph = glyphs[index]!
          const font = glyph.shapeGroup === undefined && requests.get(glyph.glyphKey)?.font
          if (font) textRuns.push([font, index, index + 1])
        }
    } else if (layoutEngine === 'range') {
      range ??= document.createRange()
      sequences.clear()
      hasLastSeq = false
      const hasElementChild = block.firstElementChild !== null
      activeBlock = block
      filterState.skippedNested = false
      const walker =
        !useNativeWalk && hasElementChild
          ? document.createTreeWalker(block, SHOW_TEXT | SHOW_ELEMENT, nestedBlockFilter)
          : null
      const blockRunKey = cacheRangeRuns
        ? `${blockRect.width}|${block.scrollLeft}|${block.scrollTop}|${insetLeft}|${insetRight}|${insetTop}|${textIndent}|${rtl}|${align}|${lastAlign}|${lineHeightRaw}`
        : ''
      let nodeIndex = 0
      const blockPatch = {
        block,
        blockIndex,
        blockRunKey,
        relBlockRect,
        clip,
        align,
        rtl,
        justified,
        afterSpace,
        gap: 0,
        forced: false,
        blockSynced: true,
        hasMarkAnchor: false,
        markAnchorLineKey: 0,
        previousCharacter: '',
        hasPrevBounds: false,
        prevTop: 0,
        prevBottom: 0,
        prevHeight: 0,
        previousEmoji: false,
        minLeft,
        maxRight,
        minTop,
        maxBottom,
        templateBoxHeight,
        trackBlockGrid,
        blockOffCss,
        blockOffDev,
        gridDone,
      }
      if (!rs) {
        rs = {
          options,
          rootLeft,
          rootTop,
          rootBottom,
          invScale,
          cacheRangeRuns,
          nativeBrowser,
          nativeCanvas,
          measuresKerning,
          measuresBaselines,
          deviceScale,
          range,
          glyphs,
          paintLines,
          lineTops,
          textRuns,
          boxHeights,
          trackLayoutGrid,
          nextSequence,
          requestKey,
          measureCanvasWidth,
          canvasWidth,
          canvasPairWidth,
          expansionBoxes,
          ...blockPatch,
        }
      } else {
        Object.assign(rs, blockPatch)
      }
      let node: Node | null = walker ? walker.nextNode() : block.firstChild
      while (node) {
        if (walker && consumeSkipped(filterState)) {
          rs.hasMarkAnchor = false
          rs.previousCharacter = ''
        }
        let nextNode: Node | null = null
        const nType = node.nodeType
        if (nType === 1) {
          const element = node as Element
          if (!walker && blockSet?.has(element)) {
            rs.hasMarkAnchor = false
            rs.previousCharacter = ''
          } else {
            nodeIndex++
            const shapeStart = glyphs.length
            if (
              svgRunner &&
              nodeOf(element).owner === block &&
              svgRunner.capture(
                element,
                blockIndex,
                clip,
                (glyphs[glyphs.length - 1]?.sequence ?? -1) + 1,
              )
            ) {
              const last = glyphs[glyphs.length - 1]
              if (last?.shapeGroup !== undefined) {
                const lineKey = rs.hasMarkAnchor
                  ? rs.markAnchorLineKey
                  : Math.round(element.getBoundingClientRect().top * 4)
                const sequence = nextSequence(lineKey)
                for (
                  let i = glyphs.length - 1;
                  i >= 0 && glyphs[i]!.shapeGroup === last.shapeGroup;
                  i--
                )
                  glyphs[i]!.sequence = sequence
                if (rs.gap && justified && shapeStart < glyphs.length)
                  glyphs[shapeStart]!.gapBefore = rs.gap
              }
              rs.gap = 0
              rs.afterSpace = true
              rs.hasMarkAnchor = false
              rs.previousCharacter = ''
            }
            rs.forced ||= element.tagName === 'BR' && !displayNone(element)
            if (rs.forced || (options.cjkLineBreaking && !isInlineBox(element)))
              rs.previousCharacter = ''
            if (!walker) nextNode = element.firstChild
          }
        } else if (nType === 3) {
          nodeIndex++
          const textNode = node as Text
          const parent = textNode.parentElement
          if (!(svg && parent?.closest('svg') && !parent.closest('foreignObject'))) {
            const record = parent ? resolveParent(parent) : null
            if (!record?.inline || record.owner !== block) {
              rs.hasMarkAnchor = false
              rs.previousCharacter = ''
            } else {
              let textData = textNode.data
              const transform = record.inline.transform
              let shown = transform
                ? transformClusters(textData, transform, transformSeed(textNode, transform))
                : undefined
              if (options.reshape) {
                const input = shown ? shown.join('') : textData
                const reshaped = options.reshape(input)
                if (reshapeBoundaries(input) !== reshapeBoundaries(reshaped)) {
                  throw new RangeError(
                    'collectDomSnapshot: Range reshaping must preserve code point boundaries and whitespace',
                  )
                }
                let end = 0
                if (shown) shown = shown.map((share) => reshaped.slice(end, (end += share.length)))
                else textData = reshaped
              }

              const runStart = glyphs.length
              if (shown || !runFastTextNode(rs, record.inline, textNode, textData, runStart)) {
                runSlowRangeTextNode(
                  rs,
                  record.inline,
                  textNode,
                  parent,
                  nodeIndex,
                  textData,
                  shown,
                  runStart,
                )
              }
            }
          }
        }
        if (walker) {
          node = walker.nextNode()
        } else if (nextNode) {
          node = nextNode
        } else if (!hasElementChild) {
          node = node.nextSibling
        } else {
          let back: Node | null = node
          while (back && back !== block) {
            const sib: Node | null = back.nextSibling
            if (sib) {
              node = sib
              break
            }
            back = back.parentNode
          }
          if (!back || back === block) node = null
        }
      }
      minLeft = rs.minLeft
      maxRight = rs.maxRight
      minTop = rs.minTop
      maxBottom = rs.maxBottom
      templateBoxHeight = rs.templateBoxHeight
      lineCount += sequences.size
    } else {
      const [lines, left, width] = pretextCapture![2](
        block,
        blockIndex,
        styleOf(block),
        blockRect,
        clip,
        includeTextBoxObj,
        align,
        lastAlign,
      )
      lineCount += lines
      blockLeft = left
      blockWidth = width
    }
    if (overflowX === 'visible') {
      clip[0] = (minLeft - rootLeft) * invScale
      clip[2] = (maxRight - rootLeft) * invScale
    }
    if (overflowY === 'visible') {
      clip[1] = (rootBottom - maxBottom) * invScale
      clip[3] = (rootBottom - minTop) * invScale
    }
    afterSpace = true
    if (svgRunner) lineCount = svgRunner.finishBlock(blockStart, lineCountBefore, lineCount)

    // Line pitch comes straight from the captured baselines, so re-wrapping needs
    // no half-leading model: line n simply sits n pitches below the first.
    // `lineBottom` grows upward, so the first line holds the largest value.
    if (glyphs.length > blockStart) {
      let first = -Infinity
      let second = -Infinity
      for (let index = blockStart; index < glyphs.length; index++) {
        const value = glyphs[index]!.lineBottom
        if (value > first) {
          if (first - value < -1e-4) second = first
          first = value
        } else if (value < first - 1e-4 && value > second) second = value
      }
      const firstSize = glyphs[blockStart]!.fontSize * pixelsPerUnit
      const cssPitch = parsePx(lineHeightRaw, firstSize * 1.2, firstSize) * invScale
      const rtlReflow = !!options.rtlReflow && rtl
      const natural = rtlReflow ? 'right' : 'left'
      blockLayouts[blockIndex] = {
        left: blockLeft,
        firstBaseline: first,
        linePitch: second > -Infinity ? first - second : cssPitch,
        width: blockWidth,
        clip: layoutClip,
        ...(options.rtlReflow
          ? { direction: rtlReflow ? ('rtl' as const) : ('ltr' as const) }
          : {}),
        ...(lastAlign !== (align === 'justify' ? natural : align)
          ? { textAlign: align, textAlignLast: lastAlign }
          : align !== natural
            ? { textAlign: align }
            : {}),
      }
    }
    if (tmplReady && templateTextNode && !svg) {
      fastSeenReq.clear()
      const tReq: GlyphRequest[] = []
      for (let i = blockStart; i < glyphs.length; i++) {
        const key = glyphs[i]!.glyphKey
        if (!fastSeenReq.has(key)) {
          const req = requests.get(key)
          if (req) {
            fastSeenReq.add(key)
            tReq.push(req)
          }
        }
      }
      pendingTemplates.push([
        block,
        {
          n: templateTextNode,
          s: templateText,
          r: relBlockRect,
          p: snapTmplPrefix,
          sl: tmplScrollLeft,
          st: tmplScrollTop,
          bi: blockIndex,
          it: tmplInlineTk,
          bt: tmplBlkTk,
          g: EMPTY_GLYPHS,
          req: tReq,
          oc: blockOffCss,
          od: blockOffDev,
          bh: templateBoxHeight,
          l: lineCount - lineCountBefore,
          c: [clip[0], clip[1], clip[2], clip[3]],
          bl: blockLayouts[blockIndex]!,
          bo: undefined,
        },
        blockStart,
        glyphs.length,
      ])
    }
  }
  trackBlockGrid = false
  if (textRuns.length > 0 || hitRuns.length > 0) {
    const scales = layoutScales()
    const probe = scales.length > 0 ? ensureFontProbe() : null
    if (probe) {
      const [descents, scale] = layoutDescents(probe, boxHeights, scales, bakeSize, metricsByFont)
      layoutScale = scale
      for (const [font, from, to] of textRuns) {
        const descent = descents.get(font)
        if (descent !== undefined) {
          const bo = descent * invScale
          for (let index = from; index < to; index++) glyphs[index]!.baselineOffset = bo
        }
      }
      for (const [font, from, to, oldBo] of hitRuns) {
        const descent = descents.get(font)
        const newBo = descent !== undefined ? descent * invScale : undefined
        if (newBo !== oldBo) {
          for (let index = from; index < to; index++) {
            const clone: MutableGlyph = { ...glyphs[index]! }
            if (newBo !== undefined) clone.baselineOffset = newBo
            else delete clone.baselineOffset
            glyphs[index] = clone
          }
        }
      }
    }
  }
  const cloneForTemplate = !isImmutableCapture()
  for (const [el, tmpl, from, to] of pendingTemplates) {
    tmpl.bo = glyphs[from]?.baselineOffset
    const slice = glyphs.slice(from, to)
    if (cloneForTemplate) {
      const copyClip: [number, number, number, number] = [...tmpl.c]
      tmpl.g = slice.map((g) => ({ ...g, clip: copyClip }))
    } else {
      tmpl.g = slice
    }
    cachedBlockTemplates.set(el, tmpl)
  }
  // `pixelSnap`: every text glyph moves from its layout position to the one the browser paints
  // it at. A text box is a whole number of layout pixels tall, so rounding its captured bottom
  // rounds its top; the pass reads nothing from the DOM. A Range line is rounded as the
  // browser rounds it, where its highest box starts, and each of its boxes where that puts
  // it. The tiles of a shaped run are slices of one drawing and keep their captured x, as SVG
  // shapes keep their boxes.
  let snapGrid: readonly [number, number] | undefined
  if (options.pixelSnap) {
    const rowScale = layoutScale ?? deviceScale
    snapGrid = [4 * deviceScale * pixelsPerUnit, rowScale * pixelsPerUnit]
    for (let index = 0; index < glyphs.length; index++) {
      const glyph = glyphs[index]!
      if (glyph.shapeGroup !== undefined) continue
      const line = paintLines[index]
      const top = line === undefined ? 0 : lineTops[line]! * rowScale
      snapGlyph(
        glyph,
        shaping ? 0 : rootLeft * 4 * deviceScale + glyph.originX * snapGrid[0],
        rootBottom * rowScale - glyph.lineBottom * snapGrid[1],
        snapGrid,
        top - Math.floor(top + 0.5 + 1e-6),
      )
    }
  }
  const captureRect = (element: Element): void => {
    if (isIgnored(element) || displayNone(element)) return
    const style = styleOf(element)
    if (isHidden(style)) return
    const color = cssColorToSrgba(document, style.backgroundColor, opacityOf(element))
    if (color[3] <= 0) return
    const bounds = element === root ? rootRect : element.getBoundingClientRect()
    if (bounds.width <= 0 || bounds.height <= 0) return
    const zDefault = element === root ? (options.panelDepth ?? -1) : (options.rectDepth ?? 0)
    const rawRad = style.borderTopLeftRadius.split(/[\s/]/, 1)[0] ?? ''
    rects.push({
      rect: toRect(bounds),
      color,
      radius:
        Math.max(
          0,
          parsePx(
            rawRad,
            0,
            rawRad.endsWith('%')
              ? Math.min(bounds.width, bounds.height)
              : parsePx(style.fontSize, 16),
          ),
        ) * invScale,
      z: depthOf(element, zDefault),
      receiveShadow:
        element.hasAttribute('data-text-receive-shadow') ||
        element.hasAttribute('data-sdf-receive-shadow'),
    })
  }
  if (options.includeRootBackground !== false || root.matches(rectSelector)) {
    captureRect(root)
  }
  const matchedRects = root.querySelectorAll<HTMLElement>(rectSelector)
  for (let i = 0, len = matchedRects.length; i < len; i++) {
    captureRect(matchedRects[i]!)
  }

  // Reserve slots for characters the DOM may show later. They produce atlas
  // entries but no instances, so nothing is drawn until the text actually uses them.
  for (const character of glyphClusters(options.extraGlyphs ?? '')) {
    if (/^\s$/u.test(character)) continue
    const emoji = isEmojiCandidate(character)
    for (const [font, keys, , , , asciiKeys] of fontEntries.values()) {
      if (!emoji && /\bemoji\b/i.test(font.family)) continue
      requestKey(font, keys, character, asciiKeys)
    }
  }

  svgRunner?.finish()
  const requestList = Array.from(requests.values()).sort((a, b) =>
    a.key < b.key ? -1 : a.key > b.key ? 1 : 0,
  )
  const requestKeys = new Array<string>(requestList.length)
  for (let i = 0; i < requestList.length; i++) requestKeys[i] = requestList[i]!.key
  const atlasSignature = requestKeys.join('\u0001')

  let hasRunMotion = Boolean(shaping)
  if (!hasRunMotion && svg) {
    for (const glyph of glyphs) {
      if (glyph.motionOrigin !== undefined) {
        hasRunMotion = true
        break
      }
    }
  }
  const snapshot: DomLayoutSnapshot = {
    ...(shaping ? { textShaping: 'browser' as const } : {}),
    width: rootRect.width * invScale,
    height: rootRect.height * invScale,
    glyphs,
    rects,
    blocks: blockLayouts,
    requests: requestList,
    atlasSignature,
    lineCount,
    ...(snapGrid ? { snapGrid } : {}),
    ...(cssDropShadow ? { dropShadow: cssDropShadow } : {}),
    ...(cssOutline ? { outline: cssOutline } : {}),
  }
  snapshotFlags.set(
    snapshot,
    (hasRunMotion ? SNAPSHOT_FLAG_RUN_MOTION : 0) |
      SNAPSHOT_FLAG_IMMUTABLE_DOM |
      (hasAnyDecorations ? 0 : 4),
  )
  return snapshot
}
