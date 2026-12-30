import type * as SvgCapture from './svgCapture.js'
import type * as PretextLayout from './pretextLayout.js'
import type * as CssEffects from './cssEffects.js'

import { CJK_BREAKABLE, canBreakCjk, pieceOf } from '../text/lineBreaks.js'
import { snapGlyph } from '../text/snap.js'
import type * as BrowserShaping from './browserShaping.js'
import { glyphClusters, isEmojiCandidate, isEmojiGrapheme, isShapedCluster } from './clusters.js'
import {
  createCanvas,
  elementSettings,
  hasSettings,
  isNativeFn,
  measureOpticalSize,
  measureWidth,
} from './fontCanvas.js'
import { MIRRORED, verticalForm, verticalMode, verticalTurn } from './vertical.js'
import {
  DEFAULT_IGNORE_SELECTOR,
  DEFAULT_RECT_SELECTOR,
  DEFAULT_TEXT_SELECTOR,
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_RUN_MOTION,
  SNAPSHOT_FLAG_UNCLIPPED,
  isImmutableCapture,
  snapshotFlags,
  withImmutableCapture,
} from './markup.js'
import {
  precedingCharacter,
  resolveTextTransform,
  transformClusters,
  type TextTransform,
} from './textTransform.js'
import { capturedRootStyles, parseCssColor } from './tone.js'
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
/** @internal */
export const DEPTH_ATTRIBUTE = 'data-text-depth'
/** @internal */
export const LEGACY_DEPTH_ATTRIBUTE = 'data-sdf-depth'
/** @internal */
export const EXTRA_GLYPHS_ATTRIBUTE = 'data-text-extra-glyphs'
/** @internal */
export const LEGACY_EXTRA_GLYPHS_ATTRIBUTE = 'data-sdf-extra-glyphs'
/** @internal */
export const EXTRA_GLYPHS_SELECTOR = `[${EXTRA_GLYPHS_ATTRIBUTE}],[${LEGACY_EXTRA_GLYPHS_ATTRIBUTE}]`
const SHOW_ELEMENT = 1
const SHOW_TEXT = 4
/** @internal Placeholder so a block that contributes no text still occupies its index. */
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
/** @internal */
export type BlockBox = readonly [left: number, top: number, width: number, height: number]

// Exclude variation selectors such as U+FE0F to keep emoji keys language-independent.
/** @internal */
export const CJK_GLYPH =
  /[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\ufe10-\ufe4f\uff01-\uffef\u{20000}-\u{323af}]/u

const ATTR_FLAGS: Record<string, number> = {
  'data-text-block': 1,
  'data-sdf-block': 1,
  'data-text-ignore': 2,
  'data-sdf-ignore': 2,
  [DEPTH_ATTRIBUTE]: 4,
  [LEGACY_DEPTH_ATTRIBUTE]: 4,
  'data-text-rect': 8,
  'data-sdf-rect': 8,
  [EXTRA_GLYPHS_ATTRIBUTE]: 16,
  [LEGACY_EXTRA_GLYPHS_ATTRIBUTE]: 16,
}
const RB_INSET_RE = /right|bottom|inset/i

/** @internal */
export function parsePx(value: string | null | undefined, fallback = 0, ref = 0): number {
  if (value === '0px' || value === '0') return 0
  if (!value || value === 'normal' || value === 'auto') return fallback
  const parsed = Number.parseFloat(value)
  return !Number.isFinite(parsed)
    ? fallback
    : value.endsWith('px') || !ref
      ? parsed
      : value.endsWith('%')
        ? (parsed * ref) / 100
        : value.endsWith('em') || !/[a-z]/i.test(value)
          ? parsed * ref
          : parsed
}

/** @internal */
export const isHidden = (style: CSSStyleDeclaration): boolean => {
  const v = style.visibility
  return v === 'hidden' || v === 'collapse'
}

/** @internal Border and padding on one side of a box. jsdom reports a medium border where there is none. */
export const inset = (
  style: CSSStyleDeclaration,
  side: 'Left' | 'Right' | 'Top' | 'Bottom',
): number => {
  const bwRaw = style[`border${side}Width`]
  const pad = style[`padding${side}`]
  let bw = 0
  if (bwRaw !== '0px') {
    const bs = style[`border${side}Style`]
    if (bs !== 'none' && bs !== 'hidden') bw = parsePx(bwRaw)
  }
  return bw + (pad === '0px' ? 0 : parsePx(pad))
}

type TextAlign = NonNullable<TextBlockLayout['textAlign']>

/**
 * @internal The side a computed CSS `text-align` or `text-align-last` lines up to: `start` and
 * `end` by the block's own direction, and the `-webkit-` values that `<center>` and the
 * `align` attribute compute to as plain sides. Anything else, `auto` or jsdom's empty value,
 * is the start edge.
 */
export function physicalAlign(value: string, rtl: boolean): TextAlign {
  const side = value.startsWith('-webkit-') ? value.slice(8) : value
  if (side === 'justify-all') return 'justify'
  return side === 'left' || side === 'right' || side === 'center' || side === 'justify'
    ? side
    : (side === 'end') !== rtl
      ? 'right'
      : 'left'
}

type CachedWidthRun = [
  styleKey: string,
  text: string,
  rects: Float64Array,
  bmp: boolean,
  clusters: Iterable<string>,
  emojiText: boolean,
]
/** @internal */
export type CachedFastWordLayout = [
  data: string,
  layoutFont: string,
  letterSpacing: number,
  wordCount: number,
  totalChars: number,
  leadKind: 0 | 1 | 2,
  trailSpace: boolean,
  hasNewline: boolean,
  wStart: Int32Array,
  wEnd: Int32Array,
  wWidth: Float64Array,
  xs: Float64Array,
  charW: Float64Array,
  kerned: boolean,
]
/** @internal */
export type CachedFastTextGlyphs = [
  ...CachedSliceBase,
  word: CachedFastWordLayout,
  blockIndex: number,
  p: string,
  rootBottom: number,
  it: string,
  dec: readonly TextDecorationLayout[],
  flags: number,
  gap: number,
  prevLineBottom: number,
  firstLineSeq: number,
  lineRects: Float64Array,
  boxHeight: number,
  lineGlyphCounts: Int32Array,
  endFlags: number,
  endGap: number,
  endMarkAnchorLineKey: number,
  endPrevTop: number,
  endPrevBottom: number,
  endPrevHeight: number,
  minLeft: number,
  maxRight: number,
  minTop: number,
  maxBottom: number,
  endAdvance: number,
]
type CachedBlockTemplate = [
  ...CachedSliceBase,
  n: Text,
  s: string,
  r: BlockBox,
  p: string,
  sl: number,
  st: number,
  bi: number,
  it: string,
  bt: string,
  oc: boolean,
  od: boolean,
  bh: number,
  l: number,
  bl: TextBlockLayout,
  inl?: InlineStyle,
  bs?: BlockStyle,
  sd?: CSSStyleDeclaration,
  odp?: boolean,
  language?: string | undefined,
]

type MetricsContext = Pick<CanvasRenderingContext2D, 'font' | 'measureText'>
const INV_2_22 = 2 ** -22
/** @internal */
export const MAX_SHARED_FONT_CACHES = 256
const MAX_WIDTHS_PER_FONT = 4096
/** @internal */
export const SINGLE_CHAR: readonly string[] = Array.from({ length: 128 }, (_, i) =>
  String.fromCharCode(i),
)
const EMPTY_I32 = new Int32Array(0)
const EMPTY_F64 = new Float64Array(0)
/** @internal */
export const EMPTY_GLYPHS: readonly GlyphLayout[] = []
/** @internal */
export const EMPTY_REQS: readonly GlyphRequest[] = []
const sameBox = (a: BlockBox, b: BlockBox | undefined): boolean =>
  !!b && a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3]

const sameRect = (
  rects: Float64Array,
  at: number,
  left: number,
  top: number,
  width: number,
  height: number,
): boolean =>
  rects[at] === left && rects[at + 1] === top && rects[at + 3] === width && rects[at + 4] === height

let sharedKerningContext: OffscreenCanvasRenderingContext2D | null | undefined
/** The canvas that measured a width last, and the font it has, so a font is set only once. */
let kerningOwner: MetricsContext | undefined
let kerningFont = ''
/** @internal */
type WidthTables = readonly [Map<string, number>, Float64Array, Map<number, number>]
/** @internal */
export const sharedWidthTables = new Map<string, WidthTables>()
type CanvasFontMetrics = readonly [number, number]
/** @internal */
export type SharedReqEntry = readonly [
  prefix: string,
  asciiReqs: (GlyphRequest | undefined)[],
  extraReqs: Map<string, [GlyphRequest, number]>,
  asciiKeys: (string | undefined)[],
  asciiEpoch: Int32Array,
]
type FontEntry = readonly [FontStyleSnapshot, string, WidthTables, number, SharedReqEntry]
let nextSnapEpoch = 0
/** @internal */
export const allocateSnapEpoch = (): number => ++nextSnapEpoch
/** @internal */
export const sharedMetricsByFont = new Map<string, CanvasFontMetrics>()
const sharedFontEntries = new Map<string, FontEntry>()
/** @internal */
export const sharedReqCaches = new Map<string, SharedReqEntry>()
const sharedMonoAdvances = new Map<string, number>()
const SHARED_MAPS: readonly Map<unknown, unknown>[] = [
  sharedWidthTables,
  sharedMetricsByFont,
  sharedFontEntries,
  sharedReqCaches,
  sharedMonoAdvances,
]
/** @internal */
export let cachedTextRuns = new WeakMap<Text, CachedWidthRun>()
/** @internal */
export let cachedFastWords = new WeakMap<Text, CachedFastWordLayout>()
/** @internal */
export let cachedFastGlyphs = new WeakMap<Text, CachedFastTextGlyphs>()
/** @internal */
export let cachedBlockTemplates = new WeakMap<Element, CachedBlockTemplate>()
/** @internal */
export const pendingMultiRoots = new WeakMap<
  DomLayoutSnapshot,
  readonly [
    root: HTMLElement,
    rootRect: DOMRect,
    blocks: readonly HTMLElement[],
    starts: readonly number[],
    ends: readonly number[],
  ]
>()
let lastFontSetState = -1
let lastOffscreenCtor: unknown
type FlatTextCache = [
  doc: Document,
  spec: readonly [
    deviceScale: number,
    bakeSize: number,
    pixelsPerUnit: number,
    textDepth: number,
    textBackend: string,
    localName: string,
    className: string,
    blockAttr: string,
    attrCount: number,
    sheetSig: string,
  ],
  getCS: unknown,
  getCtx: unknown,
  style: CSSStyleDeclaration,
  ancestors: readonly (readonly [
    Element,
    NamedNodeMap,
    number,
    string | null,
    string,
    string | null,
  ])[],
  rawStyle: string | null,
  strippedStyle: string,
  inline: InlineStyle,
  shared: SharedReqEntry,
  bos: (number | undefined)[],
  linePitch: number,
  relLeft: number,
  relTop: number,
  boxHeight: number,
  height: number,
  boMask: number,
  scrollHeight: number,
]
const SYNTH_RECT = { left: 0, top: 0, bottom: 0, width: 0, height: 0 }
const SYNTH_RECTS = [SYNTH_RECT] as unknown as DOMRectList
let lastFlatCache: FlatTextCache | undefined
const sharedRanges = new WeakMap<Document, Range>()
/** @internal */
export const EMPTY_NUMBERS: number[] = []

/** @internal */
export const fastSeenReq = new Set<string>()
function collectSliceRequests(
  slice: readonly GlyphLayout[],
  srcReq: ReadonlyMap<string, GlyphRequest>,
): readonly GlyphRequest[] {
  const len = slice.length
  if (len === 0) return EMPTY_REQS
  const tReq: GlyphRequest[] = []
  const seen = len > 16 ? (fastSeenReq.clear(), fastSeenReq) : null
  for (let i = 0; i < len; i++) {
    const key = slice[i]!.glyphKey
    if (seen?.has(key)) continue
    const req = srcReq.get(key)
    if (req && (seen || !tReq.includes(req))) {
      seen?.add(key)
      tReq.push(req)
    }
  }
  return tReq
}

type CachedSliceBase = [
  c: readonly [number, number, number, number],
  g: readonly GlyphLayout[] | undefined,
  req: readonly GlyphRequest[] | undefined,
  src: readonly MutableGlyph[] | undefined,
  q: ReadonlyMap<string, GlyphRequest> | undefined,
  from: number,
  to: number,
  bo: number | undefined,
]
type CachedSlice = [...CachedSliceBase, ...unknown[]]

function materializeCachedSlice(entry: CachedSlice): readonly GlyphLayout[] {
  if (entry[3] !== undefined) {
    entry[1] = entry[5] === entry[6] ? EMPTY_GLYPHS : entry[3].slice(entry[5], entry[6])
    entry[3] = undefined
  }
  if (entry[2] === undefined) {
    entry[2] = entry[4] ? collectSliceRequests(entry[1]!, entry[4]) : EMPTY_REQS
    entry[4] = undefined
  }
  return entry[1] ?? EMPTY_GLYPHS
}

function pushCachedSlice(
  entry: CachedSlice,
  glyphs: MutableGlyph[],
  requests: Map<string, GlyphRequest>,
  immutableHit: boolean,
  /**
   * The glyphs' clip in a mutable capture, shared as freshly read glyphs share it: the node
   * cache passes the block's live clip, which an `overflow: visible` block widens in place to its
   * ink once every node is read; a block template passes a copy of its own.
   */
  clip: readonly [number, number, number, number],
): readonly GlyphLayout[] {
  const tGlyphs = materializeCachedSlice(entry)
  for (let i = 0, n = tGlyphs.length; i < n; i++) {
    glyphs.push(immutableHit ? tGlyphs[i]! : { ...tGlyphs[i]!, clip })
  }
  const tReq = entry[2]!
  for (let i = 0, n = tReq.length; i < n; i++) {
    const req = tReq[i]!
    if (!requests.has(req.key)) requests.set(req.key, req)
  }
  return tGlyphs
}

/**
 * @internal Replayed letters share their objects with the capture before, unless their block's clip
 * changed.
 */
export function finishReplays(
  replays: RangeSnapCtx[23],
  glyphs: MutableGlyph[],
  clip: MutableGlyph['clip'],
): void {
  for (const [cachedNode, from, to] of replays) {
    if (sameBox(clip, cachedNode[0])) {
      const last = glyphs[to - 1]!
      const before = cachedNode[1]![to - from - 1]!
      if (last.advance === before.advance && last.decorationWidth === before.decorationWidth) {
        glyphs[to - 1] = before
      }
    } else {
      for (let index = from; index < to; index++) glyphs[index] = { ...glyphs[index]!, clip }
    }
  }
}

function finalizeCachedSlice(
  entry: CachedSlice,
  glyphs: readonly MutableGlyph[],
  requests: ReadonlyMap<string, GlyphRequest>,
  cloneForTemplate: boolean,
): void {
  const from = entry[5]
  const to = entry[6]
  if (to > from) {
    entry[7] = glyphs[from]!.baselineOffset
    if (cloneForTemplate) entry[1] = cloneGlyphSlice(glyphs, from, to, entry[0])
    else entry[3] = glyphs
    entry[4] = requests
  } else {
    entry[1] = EMPTY_GLYPHS
    entry[2] = EMPTY_REQS
  }
}

export function cloneGlyphSlice(
  glyphs: readonly GlyphLayout[],
  from: number,
  to: number,
  clip: readonly [number, number, number, number],
): GlyphLayout[] {
  const copyClip: [number, number, number, number] = [...clip]
  const count = to - from
  const copy = new Array<GlyphLayout>(count)
  for (let i = 0; i < count; i++) copy[i] = { ...glyphs[from + i]!, clip: copyClip }
  return copy
}
const FAST_BUF_INIT = 1024
/** @internal */
export let fastXs = new Float64Array(FAST_BUF_INIT)
/** @internal */
export let fastCharW = new Float64Array(FAST_BUF_INIT)
/** @internal */
export let fastWStart = new Int32Array(FAST_BUF_INIT)
/** @internal */
export let fastWEnd = new Int32Array(FAST_BUF_INIT)
/** @internal */
export let fastWWidth = new Float64Array(FAST_BUF_INIT)
let fastLineEndWord = new Int32Array(256)

/** @internal */
const isSafeFastChar = (c0: number): boolean =>
  (c0 >= 33 && c0 <= 126) ||
  (c0 >= 0x00a1 && c0 <= 0x024f && c0 !== 0x00ad) ||
  (c0 >= 0x0370 && c0 <= 0x03ff) ||
  (c0 >= 0x0400 && c0 <= 0x04ff && (c0 < 0x0483 || c0 > 0x0489)) ||
  (c0 >= 0x2010 && c0 <= 0x2027) ||
  (c0 >= 0x2030 && c0 <= 0x205e) ||
  c0 === 0x20ac

/** Letters and controls of right-to-left text. */
const HAS_RTL = /[\u0590-\u08ff\u200f\u202b\u202e\u2067\ufb1d-\ufdff\ufe70-\ufefc]/

const TRANSPARENT_SRGBA = [0, 0, 0, 0] as unknown as [number, number, number, number]
const SMALL_CAPS_RE = /(?:^|\s)small-caps(?:\s|$)/
const stripStyleInsets = (value: string): string =>
  value.includes(':') ? value.replace(STRIP_INSET_RE, '') : value

const STRIP_INSET_RE = /(?:^|;)\s*(?:left|top|right|bottom|inset)\s*:[^;]*/gi

function cappedSet<K, V>(map: Map<K, V>, max: number, key: K, value: V): void {
  if (map.size >= max) map.clear()
  map.set(key, value)
}

const COMPLEX_SEL_RE = /[:+~]|\[style\b/i

function walkStyleRules(root: Element, onRule: (r: CSSStyleRule, sel: string) => boolean): boolean {
  try {
    const sheets = (root.getRootNode() as { styleSheets?: StyleSheetList }).styleSheets
    if (!sheets?.length) return true
    const walk = (rules: CSSRuleList): boolean => {
      for (const r of rules) {
        if ('selectorText' in r) {
          const nested = (r as { cssRules?: CSSRuleList | null }).cssRules
          if (
            (nested && nested.length > 0) ||
            !onRule(r as CSSStyleRule, (r as CSSStyleRule).selectorText)
          ) {
            return false
          }
        } else if ('cssRules' in r) {
          if ('start' in r || 'end' in r || !walk((r as CSSGroupingRule).cssRules)) return false
        } else if ('href' in r) {
          return false
        }
      }
      return true
    }
    for (const s of sheets) {
      if (!s.disabled && !walk(s.cssRules)) return false
    }
    return true
  } catch {
    return false
  }
}

/** @internal */
export function sheetSig(el: Element): string | null {
  let sig = ''
  return walkStyleRules(el, (r, sel) => {
    if (COMPLEX_SEL_RE.test(sel)) return false
    sig += r.cssText
    return true
  })
    ? sig
    : null
}

const GUARD_PSEUDO_END_RE =
  /::(?:before|after|placeholder|selection|backdrop|marker|-webkit-[\w-]+)\s*$/i
const GUARD_SIMPLE_RE = /^([a-zA-Z*][\w-]*)?((?:[#.][a-zA-Z_-][\w-]*)*)$/

function skipCssBalanced(s: string, start: number): number {
  const n = s.length
  const open = s.charCodeAt(start)
  let quote = open === 34 || open === 39 ? open : 0
  let paren = open === 40 ? 1 : 0
  let bracket = open === 91 ? 1 : 0
  for (let i = start + 1; i < n; i++) {
    const c = s.charCodeAt(i)
    if (quote) {
      if (c === 92) i++
      else if (c === quote) quote = 0
    } else if (c === 34 || c === 39) {
      quote = c
    } else if (c === 40) {
      paren++
    } else if (c === 41) {
      if (paren === 0) return -1
      if (--paren === 0 && bracket === 0) return i
    } else if (c === 91) {
      bracket++
    } else if (c === 93) {
      if (bracket === 0) return -1
      if (--bracket === 0 && paren === 0) return i
    }
  }
  return -1
}

function pickCompoundToken(comp: string, skip: Set<string> | null): string | null | undefined {
  let stripped = ''
  let last = 0
  for (let i = 0; i < comp.length; i++) {
    const c = comp.charCodeAt(i)
    if (c === 34 || c === 39 || c === 41 || c === 93) return null
    if (c === 40 || c === 91) {
      const end = skipCssBalanced(comp, i)
      if (end < 0) return null
      stripped += comp.slice(last, i)
      i = end
      last = end + 1
    }
  }
  stripped = (last ? stripped + comp.slice(last) : comp).replace(/::?[\w-]+/g, '')
  const m = GUARD_SIMPLE_RE.exec(stripped)
  if (!m) return null
  for (const token of m[2]!.match(/[#.][^#.]+/g) ?? []) if (!skip?.has(token)) return token
  const tag = m[1]?.toLowerCase()
  return tag && tag !== '*' && !skip?.has(tag) ? tag : undefined
}

function guardOneSelector(
  rawSel: string,
  ancTokens: Set<string>,
  rootIsDoc: boolean,
  blocked: Set<string>,
): boolean {
  const sel = rawSel.trim()
  if (!sel || !COMPLEX_SEL_RE.test(sel)) return true
  if (sel === ':root') return !rootIsDoc
  if (GUARD_PSEUDO_END_RE.test(sel)) return true
  if (sel.includes('\\')) return false
  const compounds: string[] = []
  let start = 0
  const n = sel.length
  const skipWs = (j: number): number => {
    while (j < n && /\s/.test(sel[j]!)) j++
    return j
  }
  for (let i = 0; i < n; i++) {
    const c = sel.charCodeAt(i)
    if (c === 41 || c === 93) return false
    if (c === 34 || c === 39 || c === 40 || c === 91) {
      i = skipCssBalanced(sel, i)
      if (i < 0) return false
      continue
    }
    if (c === 62 || c === 43 || c === 126 || c === 32 || c === 9 || c === 10 || c === 13) {
      const part = sel.slice(start, i)
      if (!part) return false
      compounds.push(part)
      let j = skipWs(i)
      let comb = 32
      if (j < n) {
        const nc = sel.charCodeAt(j)
        if (nc === 62 || nc === 43 || nc === 126) {
          comb = nc
          j = skipWs(j + 1)
        }
      }
      if (j >= n) return false
      if (comb === 43 || comb === 126) compounds.length = 0
      start = j
      i = j - 1
    }
  }
  const tail = sel.slice(start)
  if (!tail) return false
  for (let j = compounds.length - 1; j >= 0; j--) {
    const tok = pickCompoundToken(compounds[j]!, ancTokens)
    if (tok === null) return false
    if (tok) {
      blocked.add(tok)
      return true
    }
  }
  const tok = pickCompoundToken(tail, null)
  if (!tok) return false
  blocked.add(tok)
  return true
}

function guardSelectorList(
  selText: string,
  ancTokens: Set<string>,
  rootIsDoc: boolean,
  blocked: Set<string>,
): boolean {
  let start = 0
  for (let i = 0; i < selText.length; i++) {
    const c = selText.charCodeAt(i)
    if (c === 41 || c === 93) return false
    if (c === 34 || c === 39 || c === 40 || c === 91) {
      i = skipCssBalanced(selText, i)
      if (i < 0) return false
    } else if (c === 44) {
      if (!guardOneSelector(selText.slice(start, i), ancTokens, rootIsDoc, blocked)) return false
      start = i + 1
    }
  }
  return guardOneSelector(selText.slice(start), ancTokens, rootIsDoc, blocked)
}

function buildStyleGuard(root: Element): Set<string> | null {
  const ancTokens = new Set<string>()
  for (let anc: Element | null = root; anc; anc = anc.parentElement) {
    ancTokens.add(anc.localName)
    if (anc.id) ancTokens.add('#' + anc.id)
    const cl = anc.classList
    for (let i = 0, n = cl.length; i < n; i++) ancTokens.add('.' + cl[i]!)
  }
  const rootIsDoc = root === root.ownerDocument.documentElement
  const blocked = new Set<string>()
  return walkStyleRules(
    root,
    (_r, selText) =>
      !COMPLEX_SEL_RE.test(selText) || guardSelectorList(selText, ancTokens, rootIsDoc, blocked),
  )
    ? blocked
    : null
}

function isBlockedByGuard(el: Element, blocked: Set<string>): boolean {
  if (blocked.has(el.localName)) return true
  const id = el.id
  if (id && blocked.has('#' + id)) return true
  const cl = el.classList
  for (let i = 0, n = cl.length; i < n; i++) {
    if (blocked.has('.' + cl[i]!)) return true
  }
  return false
}

function measureExpansionBoxes(
  share: string,
  bLeft: number,
  bWidth: number,
  font: FontStyleSnapshot,
  probe: MetricsContext | null,
): (readonly [number, number, string])[] | undefined {
  if (share.length <= (share.codePointAt(0)! > 0xffff ? 2 : 1)) return undefined
  const parts = Array.from(share)
  if (probe) setMeasuredFont(probe, glyphFont(font))
  let total = 0
  const advances = parts.map((part) => {
    const w = /^\p{M}/u.test(part) ? 0 : (probe?.measureText(part).width ?? 1)
    total += w
    return w
  })
  let left = bLeft
  return parts.map((c, index) => {
    const width = total > 0 ? (bWidth * advances[index]!) / total : bWidth / parts.length
    const item = [left, width, c] as const
    left += width
    return item
  })
}

/** @internal */
export function cssColorToSrgba(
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

const EMPTY_DECORATION_OWNERS: readonly never[] = EMPTY_REQS as readonly never[]

/**
 * @internal The canvas font of a captured one, at any size. One to measure with has a
 * `familyLanguage` too, after a NUL; without one, a canvas measures in the page's language.
 */
export function formatCanvasFont(
  {
    family,
    weight,
    style,
    variant,
  }: Pick<FontStyleSnapshot, 'family' | 'weight' | 'style' | 'variant'>,
  fontSizePx: number,
  language?: string,
): string {
  // By its angle, a font without italics slants or not. Safari's canvas wants the default one too.
  const slant = style === 'normal' ? '' : `${style === 'oblique' ? 'oblique 14deg' : style} `
  const caps = SMALL_CAPS_RE.test(variant) ? 'small-caps ' : ''
  const font = `${slant}${caps}${weight} ${fontSizePx}px ${family}`
  return language === undefined ? font : `${font}\u0000${language}`
}

/** Gives a canvas such a font. */
const setMeasuredFont = (context: MetricsContext, font: string): void => {
  const [cssFont, language = 'inherit'] = font.split('\u0000')
  // Without a language, Firefox would measure in the page's.
  if ('lang' in context) context.lang = language || 'und'
  context.font = cssFont!
  kerningOwner = context
  kerningFont = font
}

/** A generic family, whose font follows the language: also one behind fonts that may be missing. */
const GENERIC_FAMILY = /serif|mono|cursive|-standard/

/** The font of a glyph, in the language it is drawn in. */
const glyphFont = (font: FontStyleSnapshot): string =>
  `${font.canvasFont}\u0000${font.language ?? (GENERIC_FAMILY.test(font.family) ? '' : 'inherit')}`

/** @internal */
export function fontsReadyState(fonts: FontFaceSet | undefined): number {
  if (!fonts) return -1
  const size = fonts.size
  if (typeof (fonts as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== 'function') {
    return fonts.status === 'loaded' ? size : -1
  }
  if (size === 0) return 0
  let loaded = 0
  for (const face of fonts as unknown as Iterable<FontFace>) {
    if (face.status === 'loading') return -1
    if (face.status === 'loaded') loaded++
  }
  return size * 65536 + loaded
}

function fontMetrics(
  context: MetricsContext,
  font: string,
  fontSize: number,
  cache: Map<string, CanvasFontMetrics>,
): CanvasFontMetrics {
  let result = cache.get(font)
  if (!result) {
    setMeasuredFont(context, font)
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
const offBox = (
  l: number,
  w: number,
  rootLeft: number,
  absRootLeft: number,
  scale64: number,
): boolean =>
  offLayoutGrid(l, rootLeft, scale64, absRootLeft) ||
  offLayoutGrid(l + w, rootLeft, scale64, absRootLeft)

/** @internal */
export function offLayoutGrid(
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

let exactHeights: boolean | undefined

/** Whether lines have the exact heights of their fonts: newer versions of Safari round neither. */
function hasExactHeights(): boolean {
  if (exactHeights === undefined && 'GestureEvent' in globalThis) {
    const probe = document.createElement('span')
    const range = document.createRange()
    probe.style.cssText = 'all:initial!important;font:10.3px serif!important'
    probe.textContent = 'x'
    document.documentElement.append(probe)
    range.selectNodeContents(probe)
    const { height } = range.getBoundingClientRect()
    probe.remove()
    // A hidden page has no heights yet.
    if (height) exactHeights = height % 1 > 0
  }
  return !!exactHeights
}

/** @internal */
export function layoutDescents(
  context: MetricsContext,
  boxHeights: ReadonlyMap<FontStyleSnapshot, number>,
  scales: readonly number[],
  bakeSize: number,
  cache: Map<string, CanvasFontMetrics>,
): readonly [Map<FontStyleSnapshot, number>, number | undefined] {
  const result = new Map<FontStyleSnapshot, number>()
  // A canvas rounds them, and so does not know the baseline there.
  if (hasExactHeights()) return [result, undefined]
  const candidates: [FontStyleSnapshot, (number | undefined)[], number | undefined][] = []
  let settled = -1
  for (const [font, height] of boxHeights) {
    const descents: (number | undefined)[] = []
    let fitCount = 0
    let fitIdx = -1
    let firstFit: number | undefined
    let sameFit = true
    for (let i = 0; i < scales.length; i++) {
      const scale = scales[i]!
      const size = font.size * scale
      const [ascent, descent] = fontMetrics(
        context,
        glyphFont(font).replace(`${bakeSize}px`, `${size}px`),
        size,
        cache,
      )
      const val = Math.abs((ascent + descent) / scale - height) < 0.01 ? descent / scale : undefined
      descents.push(val)
      if (val !== undefined) {
        if (fitCount++ === 0) firstFit = val
        else if (Math.abs(val - firstFit!) >= 1e-3) sameFit = false
        fitIdx = i
      }
    }
    candidates.push([font, descents, fitCount && sameFit ? firstFit : undefined])
    if (fitCount === 1) settled = settled === -1 || settled === fitIdx ? fitIdx : -2
  }
  for (const [font, descents, uniform] of candidates) {
    const descent = uniform ?? descents[settled]
    if (descent !== undefined) result.set(font, descent)
  }
  return [result, scales.length === 1 ? scales[0] : scales[settled]]
}

/** @internal */
export type MutableGlyph = { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] } & {
  /** Suppress the break reflow would infer after this hyphen. */
  nowrap?: boolean
}

/**
 * What a text node takes from its parent element. A block routinely holds many text nodes per
 * element (inline markup, text split around <strong>), so each parent is resolved once; `null`
 * marks a skipped one.
 */
export type InlineStyle = [
  decorations: readonly TextDecorationLayout[],
  font: FontStyleSnapshot,
  keys: Map<string, string>,
  asciiKeys: (string | undefined)[],
  asciiEpoch: Int32Array | undefined,
  fontSize: number,
  layoutFont: string,
  widths: Map<string, number>,
  asciiWidths: Float64Array,
  pairWidths: Map<number, number>,
  letterSpacing: number,
  wordSpacing: number,
  space: number,
  keepsSpaces: boolean,
  preLine: boolean,
  color: readonly [number, number, number, number],
  z: number,
  transform: TextTransform | null,
  runKey: string,
  tk?: string | undefined,
  bw?:
    | {
        readonly decorations: readonly TextDecorationLayout[]
        readonly font: FontStyleSnapshot
        readonly layoutFont: string
        readonly fontSize: number
        readonly letterSpacing: number
        readonly wordSpacing: number
        readonly color: readonly [number, number, number, number]
        readonly z: number
        readonly transform: TextTransform | null
      }
    | undefined,
  keepAll?: boolean,
  nowrap?: boolean,
]

/** @internal */
export type BlockStyle = [
  overflowX: string,
  overflowY: string,
  insetLeft: number,
  insetRight: number,
  insetTop: number,
  textIndent: string,
  rtl: boolean,
  align: TextAlign,
  lastAlign: TextAlign,
  justified: boolean,
  lineHeightRaw: string,
  tk?: string,
  pr?: number,
  pv?: number,
  /** Vertical writing, as `verticalMode` reads it; absent for horizontal text. */
  vertical?: number,
]

/** @internal */
export const blockStyleKey = (b: BlockStyle): string =>
  (b[11] ??= `${b[0]}|${b[1]}|${b[2]}|${b[3]}|${b[4]}|${b[5]}|${b[6]}|${b[7]}|${b[8]}|${b[10]}|${b[14]}`)

/** @internal */
export type LayoutGrid = [done: boolean, block: boolean, blockOffCss: boolean, blockOffDev: boolean]

/** @internal */
export type RangeSnapCtx = [
  options: DomSdfOptions,
  snapEpoch: number | undefined,
  rootLeft: number,
  rootTop: number,
  rootBottom: number,
  invScale: number,
  cacheRangeRuns: boolean,
  nativeBrowser: boolean,
  nativeCanvas: boolean,
  measuresKerning: boolean,
  measuresBaselines: boolean,
  deviceScale: number,
  tmplPrefix: string,
  range: Range,
  glyphs: MutableGlyph[],
  requests: Map<string, GlyphRequest>,
  paintLines: number[],
  lineTops: number[],
  textRuns: [FontStyleSnapshot, number, number, (number | undefined)?][],
  hitRuns: [FontStyleSnapshot, number, number, number | undefined][],
  boxHeights: Map<FontStyleSnapshot, number>,
  grid: LayoutGrid,
  pendingNodeCaches: [Text, CachedFastTextGlyphs][],
  blockCachedNodes: [CachedFastTextGlyphs, number, number][],
  me: MeasureEnv,
  st: ReturnType<typeof createSequenceTracker>,
  tmplReady: boolean,
  cachedEndGlyph: number,
  block: Element,
  blockIndex: number,
  blockStyle: BlockStyle,
  templateLanguage: string | undefined,
  relBlockRect: BlockBox,
  clip: [number, number, number, number],
  align: TextAlign,
  rtl: boolean,
  justified: boolean,
  afterSpace: boolean,
  gap: number,
  forced: boolean,
  /**
   * A font's ascent and descent and the advance of `text`, in CSS pixels. Incremental
   * captures, which never take vertical text, lack it.
   */
  fm:
    | ((cssFont: string, size: number, text: string) => readonly [number, number, number])
    | undefined,
  hasMarkAnchor: boolean,
  markAnchorLineKey: number,
  previousCharacter: string,
  hasPrevBounds: boolean,
  prevTop: number,
  prevBottom: number,
  prevHeight: number,
  previousEmoji: boolean,
  minLeft: number,
  maxRight: number,
  minTop: number,
  maxBottom: number,
  templateBoxHeight: number,
  trackLayoutGrid: (left: number, width: number) => void,
  requestKey: (
    font: FontStyleSnapshot,
    keys: Map<string, string>,
    character: string,
    asciiKeys?: (string | undefined)[],
    shaping?: TextShaping,
    rotation?: 90 | -90,
  ) => string,
  hasRtlText?: boolean,
  /** Where a box ends that touches the last one and is as wide, and the first glyph of such a row. */
  nextRight?: number,
  equalFrom?: number,
]

/** @internal */
export const inlineStyleOf = (
  [font, layoutFont, [widths, asciiWidths, pairWidths], space, shared]: FontEntry,
  style: CSSStyleDeclaration,
  invScale: number,
  decorations: readonly TextDecorationLayout[],
  color: readonly [number, number, number, number],
  z: number,
  transform: TextTransform | null,
): InlineStyle => {
  const spacing = parsePx(style.letterSpacing, 0, font.size)
  const wordSpacing = parsePx(style.wordSpacing, 0, font.size)
  const { whiteSpace } = style
  return [
    decorations,
    font,
    undefined as unknown as Map<string, string>,
    shared[3],
    shared[4],
    font.size * invScale,
    layoutFont,
    widths,
    asciiWidths,
    pairWidths,
    spacing,
    wordSpacing,
    space && (space + spacing + wordSpacing) * invScale,
    whiteSpace !== 'normal' && /pre(?!-l)|bre/.test(whiteSpace),
    whiteSpace === 'pre-line',
    color,
    z,
    transform,
    `${font.key}|${font.size}|${spacing}|${wordSpacing}|${style.direction}`,
    undefined,
    undefined,
    style.wordBreak === 'keep-all',
    whiteSpace === 'nowrap',
  ]
}

/** @internal */
export const inlineStyleKey = (inline: InlineStyle): string => {
  if (inline[19] !== undefined) return inline[19]
  const c = inline[15]
  return (inline[19] = `${inline[6]}|${inline[1].key}|${inline[10]}|${inline[11]}|${inline[16]}|${inline[13]}|${inline[14]}|${inline[21]}|${inline[22]}|${c[0]},${c[1]},${c[2]},${c[3]}`)
}

/** @internal A hyphen in a nowrap span stays attached even when the paragraph can wrap. */
export const keepHyphen = (glyph: MutableGlyph, inline: InlineStyle): void => {
  if (inline[22] && /[-‐]$/.test(glyph.glyphKey)) glyph.nowrap = true
}

/** @internal */
export function makeRangeGlyph(
  glyphKey: string,
  fontSize: number,
  originX: number,
  lineBottom: number,
  advance: number,
  block: number,
  breakBefore: GlyphLayout['breakBefore'],
  clip: [number, number, number, number],
  color: readonly [number, number, number, number],
  sequence: number,
  z: number,
  baselineOffset: number,
): MutableGlyph {
  return {
    glyphKey,
    fontSize,
    originX,
    lineBottom,
    advance,
    block,
    breakBefore,
    clip,
    color,
    sequence,
    z,
    // Keep a single V8 hidden class from creation so setting baselineOffset later never deprecates cached glyph maps.
    baselineOffset,
  }
}

function patchPreviousAdvance(
  s: RangeSnapCtx,
  previous: MutableGlyph,
  originX: number,
  setDec: boolean,
): void {
  const nextAdvance = originX - previous.originX
  const setDecWidth = setDec && previous.decorationWidth === undefined
  if (nextAdvance !== previous.advance || setDecWidth) {
    const glyphs = s[14]
    const endIdx = glyphs.length
    if (s[27] === endIdx) {
      const copy = { ...previous, advance: nextAdvance } as MutableGlyph
      if (setDecWidth) copy.decorationWidth = previous.advance
      glyphs[endIdx - 1] = copy
    } else {
      if (setDecWidth) previous.decorationWidth = previous.advance
      previous.advance = nextAdvance
    }
  }
}

function pushRangeGlyph(
  s: RangeSnapCtx,
  key: string,
  inline: InlineStyle,
  originX: number,
  lineBottom: number,
  advance: number,
  sequence: number,
  curAfterSpace: boolean,
  curGap: number,
  curForced: boolean,
  isCjkSoft: boolean,
): void {
  const glyphs = s[14]
  const blockIndex = s[29]
  const clip = s[33]
  const justified = s[36]
  const options = s[0]
  const fontSize = inline[5]
  const color = inline[15]
  const z = inline[16]
  const decorations = inline[0]
  const previous = glyphs[glyphs.length - 1]
  const sameBlock = previous?.block === blockIndex
  const lineChanged = sameBlock && previous.lineBottom !== lineBottom
  if (sameBlock && !lineChanged && previous.shapeGroup === undefined) {
    patchPreviousAdvance(s, previous, originX, !!(curGap || curAfterSpace || isCjkSoft))
  }
  const hard = curForced && lineChanged
  // Text wraps back to the other side; a smaller font next to it only changes the height.
  const wrapped =
    !curAfterSpace &&
    (isCjkSoft ||
      (lineChanged && !hard && (s[35] ? originX >= previous.originX : originX <= previous.originX)))
  const soft = !sameBlock || wrapped || (curAfterSpace && !hard)
  const glyph = makeRangeGlyph(
    key,
    fontSize,
    originX,
    lineBottom,
    advance,
    blockIndex,
    soft ? 'soft' : hard ? 'hard' : 'none',
    clip,
    color,
    sequence,
    z,
    undefined as unknown as number,
  )
  keepHyphen(glyph, inline)
  if (wrapped) glyph.gapBefore = 0
  else if (
    curGap &&
    (justified ? soft || !lineChanged : soft && lineChanged && previous.shapeGroup === undefined)
  ) {
    glyph.gapBefore = curGap
  }
  if (decorations.length || (s[35] && options.rtlReflow !== false)) {
    glyph.decorations = decorations
    glyph.decorationWidth = glyph.advance
  }
  glyphs.push(glyph)
}

let fastLeadKind: 0 | 1 | 2 = 0
let fastTrailSpace = false
let fastHasNewline = false
/** @internal */
export let fastHasConsecSpace = false
let fastTotalChars = 0
let fastAllAscii = true

/** @internal */
export function scanFastWords(
  textData: string,
  layoutFont: string,
  letterSpacing: number,
  widths: Map<string, number>,
  asciiWidths: Float64Array,
  canvasWidth: (
    cssFont: string,
    widths: Map<string, number>,
    asciiWidths: Float64Array,
    text: string,
  ) => number,
): number {
  const len = textData.length
  if (len > fastXs.length) {
    let cap = fastXs.length
    while (cap < len) cap *= 2
    fastXs = new Float64Array(cap)
    fastCharW = new Float64Array(cap)
    fastWStart = new Int32Array(cap)
    fastWEnd = new Int32Array(cap)
    fastWWidth = new Float64Array(cap)
  }
  let wordCount = 0
  let totalChars = 0
  let leadKind: 0 | 1 | 2 = 0
  let trailSpace = false
  let hasNewline = false
  let hasConsecSpace = false
  let allAscii = true
  let inWord = false
  let sumLone = 0
  for (let i = 0; i < len; i++) {
    const c0 = textData.charCodeAt(i)
    if (c0 === 32 || (c0 >= 9 && c0 <= 13)) {
      if (c0 === 10) hasNewline = true
      if (!inWord) {
        if (wordCount === 0) {
          if (c0 === 10) leadKind = 2
          else if (leadKind === 0) leadKind = 1
        }
        hasConsecSpace = true
      } else {
        fastWEnd[wordCount] = i
        fastWWidth[wordCount] = sumLone
        wordCount++
        inWord = false
        if (c0 !== 32) hasConsecSpace = true
      }
      trailSpace = true
      continue
    }
    if (!isSafeFastChar(c0)) return -1
    if (c0 >= 128) allAscii = false
    trailSpace = false
    totalChars++
    const charW =
      c0 < 128 && asciiWidths[c0]! >= 0
        ? asciiWidths[c0]!
        : canvasWidth(layoutFont, widths, asciiWidths, c0 < 128 ? SINGLE_CHAR[c0]! : textData[i]!)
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
  fastLeadKind = leadKind
  fastTrailSpace = trailSpace
  fastHasNewline = hasNewline
  fastHasConsecSpace = hasConsecSpace
  fastTotalChars = totalChars
  fastAllAscii = allAscii
  return wordCount
}

export function kernFastWords(
  wordCount: number,
  wStart: Int32Array,
  wEnd: Int32Array,
  wWidth: Float64Array,
  xs: Float64Array,
  charW: Float64Array,
  layoutFont: string,
  letterSpacing: number,
  widths: Map<string, number>,
  pairWidths: Map<number, number>,
  textData: string,
  canvasPairWidthAt: (
    cssFont: string,
    widths: Map<string, number>,
    pairWidths: Map<number, number>,
    text: string,
    i: number,
  ) => number,
  measureWordWidth?: (cssFont: string, text: string) => number,
): void {
  for (let w = 0; w < wordCount; w++) {
    const ws = wStart[w]!
    const we = wEnd[w]!
    const wLen = we - ws
    if (wLen < 2) continue
    let rawX = 0
    let prevC = textData.charCodeAt(ws)
    let checked = !measureWordWidth || wLen <= 2
    let skip = false
    for (let i = ws + 1; i < we; i++) {
      const c = textData.charCodeAt(i)
      let pw = prevC < 128 && c < 128 ? pairWidths.get((prevC << 7) | c) : undefined
      if (pw === undefined) {
        if (!checked) {
          checked = true
          const word = textData.slice(ws, we)
          let mw = widths.get(word)
          if (mw === undefined) {
            mw = measureWordWidth!(layoutFont, word)
            cappedSet(widths, MAX_WIDTHS_PER_FONT, word, mw)
          }
          if (Math.abs(mw - (wWidth[w]! - wLen * letterSpacing)) <= 0.01) {
            for (let j = ws + 1, x = charW[ws]! + letterSpacing; j < i; j++) {
              xs[j] = x
              x += charW[j]! + letterSpacing
            }
            skip = true
            break
          }
        }
        pw = canvasPairWidthAt(layoutFont, widths, pairWidths, textData, i)
      }
      xs[i] = (rawX += pw - charW[i]!) + (i - ws) * letterSpacing
      // A monospaced f ligature can absorb the whole first advance. Use
      // the midpoint caret but keep the following pen and word width intact.
      if (prevC === 102 && pw === charW[i] && !letterSpacing) {
        xs[i] = rawX + pw / 2
        if (i === we - 1) {
          rawX += pw / 2
          charW[i] = pw / 2
        }
      }
      prevC = c
    }
    if (!skip) wWidth[w] = rawX + charW[we - 1]! + wLen * letterSpacing
  }
}

const sharesPrevLine = (
  s: RangeSnapCtx,
  top: number,
  bottom: number,
  height: number,
  sameBlock: boolean,
): boolean =>
  sameBlock &&
  s[44] &&
  Math.min(bottom, s[46]) - Math.max(top, s[45]) > Math.min(height, s[47]) * 0.5

/**
 * The font-size disagreement between layout and canvas that the fast path absorbs, in CSS pixels.
 * Chrome on Android lays some sizes out one 26.6 fixed-point unit of the device size below the
 * size a canvas measures at (2.8125x: 11 px text 0.05 % narrower, 0.74 px on a 1,500 px line), so
 * every advance of a text node is off by one factor and no fixed width tolerance fits long lines.
 */
const FAST_SIZE_STEP = 1 / 64
/** How near its scaled canvas position one laid-out glyph must sit to confirm that factor. */
const FAST_SCALE_PROBE = 0.1

const matchLineW = (
  w: number,
  target: number,
  tol: number,
  trailSpace: boolean,
  spaceAdvanceCss: number,
  letterSpacing: number,
): boolean =>
  Math.abs(w - target) <= tol ||
  (trailSpace && Math.abs(w + spaceAdvanceCss - target) <= tol) ||
  (letterSpacing !== 0 && Math.abs(w - letterSpacing - target) <= tol)

/** Whether the content of an inline block stood in one line when it was captured. */
const oneLine = new WeakMap<Element, boolean>()

function standsInOneLine(range: Range, box: Element): boolean {
  let top = -Infinity
  let bottom = Infinity
  range.selectNodeContents(box)
  for (const rect of range.getClientRects()) {
    if (rect.width > 0 && rect.height > 0) {
      top = Math.max(top, rect.top)
      bottom = Math.min(bottom, rect.bottom)
    }
  }
  return top < bottom
}

/**
 * @internal Enters text `k` of a block that a live edit lays out again. False if the line may now
 * break at another place before or behind it: only a whole capture tells.
 */
export function enterRun(
  s: RangeSnapCtx,
  runs: readonly (readonly [Text, Element, string, InlineStyle, ...unknown[]])[],
  nodes: readonly Text[],
  k: number,
): boolean {
  const run = runs[k]!
  const before = runs[k - 1]
  // A forced break before a piece, such as the edge of a list item, is part of the page's structure.
  // A newline at the end of the text before is not, and there may be an edge behind it.
  if ((run[15] as number) & 2) {
    const newline = /\n\s*$/
    if (before?.[3][14] && newline.test(before[2]) && !newline.test(nodes[k - 1]!.data))
      return false
    s[39] = true
  }
  // An inline block that got its second line, or lost it, ends the line around it or lets it go on.
  for (let box = run[1]; box !== s[28]; box = box.parentElement!) {
    const captured = oneLine.get(box)
    if (captured !== undefined && captured !== standsInOneLine(s[13], box)) return false
  }
  return true
}

/**
 * @internal Whether the space in front of a text takes room, for a text whose first line is one
 * space wider than its words. After an icon or another box without text, and beside a float or a
 * raised mark, only the layout tells.
 */
export const startsWithSpace = (
  s: RangeSnapCtx,
  textNode: Text,
  first: number,
  line: DOMRect,
  space: number,
): boolean => {
  const next = textNode.nextSibling as Element | null
  // The usual first text of a block: the space before the next element of its line takes the room.
  if (
    next?.firstChild &&
    !textNode.previousSibling &&
    textNode.parentNode === s[28] &&
    Math.abs(line.left - s[2] - s[32][0] - s[30][2]) < 0.5 &&
    next.getBoundingClientRect().top < line.top + line.height / 2
  ) {
    return false
  }
  const range = s[13]
  range.setEnd(textNode, first + 1)
  range.setStart(textNode, first)
  return range.getBoundingClientRect().left - line.left > space / 2
}

function writeBox5(
  arr: Float64Array,
  off: number,
  l: number,
  t: number,
  b: number,
  w: number,
  h: number,
): void {
  arr[off] = l
  arr[off + 1] = t
  arr[off + 2] = b
  arr[off + 3] = w
  arr[off + 4] = h
}

function sumFastWords(wc: number, wWidth: Float64Array, spaceAdv: number): number {
  let w = (wc - 1) * spaceAdv
  for (let i = 0; i < wc; i++) w += wWidth[i]!
  return w
}

const spaceAdvance = (
  asciiWidths: Float64Array,
  layoutFont: string,
  letterSpacing: number,
  measure: (cssFont: string, text: string) => number,
): number =>
  (asciiWidths[32]! >= 0 ? asciiWidths[32]! : (asciiWidths[32] = measure(layoutFont, ' '))) +
  letterSpacing

type MutableSnapshot = DomLayoutSnapshot & {
  unclipped?: true
  /** Layout pixels per captured unit, for `lineLimit`; `snapGrid` says it where there is one. */
  layoutScale?: number
  textShaping?: 'browser'
  snapGrid?: readonly [number, number]
  dropShadow?: SdfDropShadowOptions
  outline?: SdfOutlineOptions
}

function buildSnapshot(
  width: number,
  height: number,
  glyphs: MutableGlyph[],
  rects: RectLayout[],
  blocks: TextBlockLayout[],
  reqList: GlyphRequest[],
  lineCount: number,
  flags: number,
  layoutScale: number | undefined,
  root: HTMLElement,
  rootStyle?: CSSStyleDeclaration,
): MutableSnapshot {
  reqList.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0))
  const snap = {
    width,
    height,
    glyphs,
    rects,
    blocks,
    requests: reqList,
    atlasSignature: reqList.map((r) => r.key).join('\u0001'),
    lineCount,
  } as MutableSnapshot
  if (flags & SNAPSHOT_FLAG_UNCLIPPED) snap.unclipped = true
  if (layoutScale) snap.layoutScale = layoutScale
  snapshotFlags.set(snap, flags)
  if (rootStyle) capturedRootStyles.set(glyphs, [root, rootStyle])
  return snap
}

function expandBounds(s: RangeSnapCtx, l: number, r: number, t: number, b: number): void {
  if (l < s[49]) s[49] = l
  if (r > s[50]) s[50] = r
  if (t < s[51]) s[51] = t
  if (b > s[52]) s[52] = b
}

function pushTextRun(
  s: RangeSnapCtx,
  font: FontStyleSnapshot,
  runStart: number,
  boxHeight: number,
  bo?: number,
): void {
  s[53] = boxHeight
  const tr = s[18]
  const prev = tr[tr.length - 1]
  if (prev?.[0] === font && prev[2] === runStart && prev[3] === bo) prev[2] = s[14].length
  else
    tr.push(bo !== undefined ? [font, runStart, s[14].length, bo] : [font, runStart, s[14].length])
  if (!s[20].has(font)) s[20].set(font, boxHeight)
}

/** @internal */
export function runFastTextNode(
  s: RangeSnapCtx,
  inline: InlineStyle,
  textNode: Text,
  textData: string,
  runStart: number,
  useSynth = false,
  synthScrollH = -1,
): boolean {
  const [
    ,
    font,
    keys,
    asciiKeys,
    asciiEpoch,
    fontSize,
    layoutFont,
    widths,
    asciiWidths,
    pairWidths,
    letterSpacing,
    wordSpacing,
    space,
    keepsSpaces,
    preLine,
    color,
    z,
  ] = inline
  const [
    options,
    snapEpoch,
    rootLeft,
    ,
    rootBottom,
    invScale,
    canCacheWords,
    ,
    ,
    ,
    measuresBaselines,
    ,
    tmplPrefix,
    range,
    glyphs,
    requests,
  ] = s
  const cjk = options.cjkLineBreaking !== false
  const grid = s[21]
  const me = s[24]
  const st = s[25]
  const blockIndex = s[29]
  if (
    !s[8] ||
    !s[9] ||
    typeof range.getClientRects !== 'function' ||
    options.reshape ||
    (cjk && (s[43] === '\u200b' || CJK_BREAKABLE.test(s[43]))) ||
    options.pixelSnap ||
    inline[0].length > 0 ||
    s[36] ||
    keepsSpaces ||
    // RTL blocks and elements take the Range path; RTL reflow, on by default, changes only blocks.
    s[35] ||
    inline[18].endsWith('rtl') ||
    // Behind Hebrew or Arabic, signs and digits before the first letter can still be of that text.
    (s[56] && /^\s*[^\p{L}\s]/u.test(textData)) ||
    s[30][14] ||
    font.featureSettings !== 'normal' ||
    (font.variant !== 'normal' && /caps|unicase/i.test(font.variant)) ||
    !textData.length
  ) {
    return false
  }
  const len = textData.length
  const kerningNone = font.kerning === 'none'
  let wordCache = canCacheWords && !useSynth ? cachedFastWords.get(textNode) : undefined
  const spaceAdvanceCss = spaceAdvance(asciiWidths, layoutFont, letterSpacing, me[1]) + wordSpacing
  let wordCount: number
  let totalChars: number
  let leadKind: 0 | 1 | 2
  let trailSpace: boolean
  let hasNewline: boolean
  let wStartArr: Int32Array
  let wEndArr: Int32Array
  let wWidthArr: Float64Array
  let xsArr: Float64Array
  let charWArr: Float64Array
  if (
    wordCache?.[0] === textData &&
    wordCache[1] === layoutFont &&
    wordCache[2] === letterSpacing &&
    !(kerningNone && wordCache[13])
  ) {
    ;[
      ,
      ,
      ,
      wordCount,
      totalChars,
      leadKind,
      trailSpace,
      hasNewline,
      wStartArr,
      wEndArr,
      wWidthArr,
      xsArr,
      charWArr,
    ] = wordCache
  } else {
    wordCache = undefined
    wordCount = scanFastWords(textData, layoutFont, letterSpacing, widths, asciiWidths, me[2])
    if (wordCount < 0) return false
    if (
      useSynth &&
      (!fastAllAscii ||
        fastHasConsecSpace ||
        fastHasNewline ||
        fastLeadKind ||
        fastTrailSpace ||
        (synthScrollH >= 0 && s[28].scrollHeight !== synthScrollH))
    )
      return false
    totalChars = fastTotalChars
    leadKind = fastLeadKind
    trailSpace = fastTrailSpace
    hasNewline = fastHasNewline
    wStartArr = fastWStart
    wEndArr = fastWEnd
    wWidthArr = fastWWidth
    xsArr = fastXs
    charWArr = fastCharW
  }
  if (wordCount === 0) {
    if (preLine && hasNewline) s[39] = true
    if (!s[38]) s[38] += space
    s[37] = true
    s[41] = false
    s[43] = ''
    return true
  }
  const preLineNl = preLine && hasNewline
  const prevGlyph = glyphs[glyphs.length - 1]
  const sameBlock = prevGlyph?.block === blockIndex
  // The node starts inside an f ligature of the previous one, or a monospaced font has them: they
  // hide a letter as wide as the trailing space, so the width of the line cannot tell.
  if (
    (sameBlock &&
      s[41] &&
      prevGlyph.glyphKey === asciiKeys[102] &&
      prevGlyph.fontSize === fontSize &&
      /^[bfh-l]/.test(textData)) ||
    (trailSpace &&
      /f[bfh-l]/.test(textData) &&
      me[3](layoutFont, widths, pairWidths, 'fi', 1) === asciiWidths[102])
  ) {
    return false
  }
  const clientRects = useSynth
    ? SYNTH_RECTS
    : (range.selectNodeContents(textNode), range.getClientRects())
  const lineLen = clientRects.length
  if (lineLen <= 0) return false
  const lr0 = clientRects[0]!
  const sharesLinePrev = sharesPrevLine(s, lr0.top, lr0.bottom, lr0.height, sameBlock)
  const leadSpace = leadKind === 1 || (leadKind === 2 && !preLine)
  let hasLeadGap = leadSpace && !s[37] && (!s[44] || sharesLinePrev)
  let skipWordKern = kerningNone
  const canCacheGlyphs = canCacheWords && !s[26]
  const it = canCacheGlyphs ? inlineStyleKey(inline) : ''
  const cachedNode = canCacheGlyphs && wordCache ? cachedFastGlyphs.get(textNode) : undefined
  const fastFlags = (s[37] ? 1 : 0) | (s[39] ? 2 : 0) | (sameBlock ? 4 : 0) | (hasLeadGap ? 16 : 0)
  if (cachedNode && cachedNode[8] === wordCache) {
    if (
      cachedNode[9] === blockIndex &&
      cachedNode[10] === tmplPrefix &&
      cachedNode[11] === rootBottom &&
      cachedNode[12] === it &&
      cachedNode[14] === fastFlags &&
      cachedNode[15] === s[38] &&
      (!prevGlyph || !sameBlock || prevGlyph.lineBottom === cachedNode[16]) &&
      cachedNode[18].length === lineLen * 4 &&
      lr0.height === cachedNode[19] &&
      clientRects[lineLen - 1]!.height === cachedNode[26]
    ) {
      const lRects = cachedNode[18]
      const lCounts = cachedNode[20]
      let rectsMatch = st[2](Math.round(lr0.top * 4)) === cachedNode[17]
      for (let li = 0, j = 0; rectsMatch && li < lineLen; li++, j += 4) {
        const lr = clientRects[li]!
        if (
          lr.left !== lRects[j] ||
          lr.top !== lRects[j + 1] ||
          lr.bottom !== lRects[j + 2] ||
          lr.width !== lRects[j + 3] ||
          (li > 0 && st[2](Math.round(lr.top * 4)) !== 0)
        ) {
          rectsMatch = false
        }
      }
      if (rectsMatch) {
        const immutableHit = isImmutableCapture()
        const tGlyphs = materializeCachedSlice(cachedNode)
        if (
          tGlyphs.length > 0 &&
          sameBlock &&
          prevGlyph.shapeGroup === undefined &&
          prevGlyph.lineBottom === tGlyphs[0]!.lineBottom
        ) {
          patchPreviousAdvance(s, prevGlyph, tGlyphs[0]!.originX, !!(s[38] || s[37] || leadSpace))
        }
        pushCachedSlice(cachedNode, glyphs, requests, immutableHit, s[33])
        // What followed at the time gave the last letter the width up to there.
        const last = glyphs.pop()!
        const own = last.advance === cachedNode[31] && last.decorationWidth === undefined
        glyphs.push(
          own
            ? last
            : {
                ...last,
                advance: cachedNode[31],
                decorationWidth: undefined as unknown as number,
              },
        )
        s[27] = immutableHit && own ? glyphs.length : -1
        if (immutableHit) s[23].push([cachedNode, runStart, glyphs.length])
        for (let li = 0, j = 0; li < lCounts.length; li++, j += 4) {
          st[3](Math.round(lRects[j + 1]! * 4), lCounts[li])
          if (measuresBaselines && !grid[0]) s[54](lRects[j]!, lRects[j + 3]!)
        }
        expandBounds(s, cachedNode[27], cachedNode[28], cachedNode[29], cachedNode[30])
        if (measuresBaselines && cachedNode[19] > 0) {
          s[53] = cachedNode[19]
          s[19].push([font, runStart, glyphs.length, cachedNode[7]])
          if (!s[20].has(font)) s[20].set(font, cachedNode[19])
        }
        s[44] = true
        s[48] = false
        s[38] = cachedNode[22]
        s[42] = cachedNode[23]
        s[45] = cachedNode[24]
        s[46] = cachedNode[25]
        s[47] = cachedNode[26]
        s[37] = (cachedNode[21] & 1) !== 0
        s[39] = (cachedNode[21] & 2) !== 0
        s[41] = (cachedNode[21] & 4) !== 0
        // The node's last character is what a CJK break after it is decided against.
        if (cjk) s[43] = trailSpace ? '' : textData[len - 1]!
        return true
      }
    }
  }
  const singleW0 =
    lineLen === 1 && !preLineNl ? sumFastWords(wordCount, wWidthArr, spaceAdvanceCss) : 0
  // Kerning can take as much room as a space gives: a width shows that there is none only where it is
  // clear which spaces take room. Those at the ends of a block take none.
  const endsBlock = (sibling: Node | null): boolean => !sibling && textNode.parentNode === s[28]
  const spare = singleW0 + (hasLeadGap ? spaceAdvanceCss : 0) - lr0.width
  if (
    singleW0 > 0 &&
    (hasLeadGap || !leadSpace || endsBlock(textNode.previousSibling)) &&
    (Math.abs(spare + (trailSpace ? spaceAdvanceCss : 0)) <= 0.04 ||
      (trailSpace && Math.abs(spare) <= 0.04 && endsBlock(textNode.nextSibling)))
  ) {
    skipWordKern = true
  }
  if (!skipWordKern && !wordCache?.[13]) {
    kernFastWords(
      wordCount,
      wStartArr,
      wEndArr,
      wWidthArr,
      xsArr,
      charWArr,
      layoutFont,
      letterSpacing,
      widths,
      pairWidths,
      textData,
      me[3],
      me[6]() ? me[1] : undefined,
    )
    if (wordCache) wordCache[13] = true
  }
  if (lineLen > fastLineEndWord.length) {
    fastLineEndWord = new Int32Array(Math.max(fastLineEndWord.length * 2, lineLen))
  }
  let wi = 0
  let activeLines = 0
  // What every canvas advance of the node is multiplied by to give its laid-out one: 1 until a
  // line misses its width by the common factor of `FAST_SIZE_STEP`.
  let scale = 1
  for (let li = 0; li < lineLen; li++) {
    const lr = clientRects[li]!
    const lrWidth = lr.width
    if (lr.height <= 0) return false
    if (lrWidth <= 0) {
      if (!preLineNl) return false
      fastLineEndWord[li] = wi
      continue
    }
    const lead = activeLines === 0 && hasLeadGap ? spaceAdvanceCss : 0
    const wiLine = wi
    let curW = lead
    let firstOnLine = true
    if (lineLen === 1 && !preLineNl) {
      curW += skipWordKern ? singleW0 : sumFastWords(wordCount, wWidthArr, spaceAdvanceCss)
      wi = wordCount
      firstOnLine = false
    } else {
      while (wi < wordCount) {
        if (!firstOnLine && preLineNl) {
          // A forced break can only lie in the whitespace between these two words.
          const start = wStartArr[wi]!
          let gap = wEndArr[wi - 1]!
          while (gap < start && textData.charCodeAt(gap) !== 10) gap++
          if (gap < start) break
        }
        const add = (firstOnLine ? 0 : spaceAdvanceCss) + wWidthArr[wi]!
        if (!firstOnLine && (curW + add) * scale > lrWidth + 0.25) break
        curW += add
        firstOnLine = false
        wi++
      }
    }
    if (firstOnLine) return false
    if (
      leadSpace &&
      activeLines === 0 &&
      (hasLeadGap ? s[39] : Math.abs((curW + spaceAdvanceCss) * scale - lrWidth) <= 0.25) &&
      hasLeadGap !== startsWithSpace(s, textNode, wStartArr[0]!, lr, spaceAdvanceCss)
    ) {
      hasLeadGap = !hasLeadGap
      li = -1
      wi = 0
      continue
    }
    if (
      !matchLineW(curW * scale, lrWidth, 0.25, trailSpace, spaceAdvanceCss * scale, letterSpacing)
    ) {
      if (useSynth || scale !== 1 || letterSpacing !== 0 || preLineNl) return false
      // The word that starts nearest before the middle of the line, where a width that is not one
      // common factor shows.
      let mid = wiLine
      let x = lead
      while (mid < wi - 1 && x + wWidthArr[mid]! + spaceAdvanceCss <= lrWidth / 2) {
        x += wWidthArr[mid++]! + spaceAdvanceCss
      }
      // A narrower layout fits the word the strict rule left to the next line.
      for (; wi < wordCount; wi++) {
        const add = spaceAdvanceCss + wWidthArr[wi]!
        if (curW + add > lrWidth + 0.25 + spaceAdvanceCss / 2) break
        curW += add
      }
      scale = lrWidth / curW
      if (x >= lrWidth * 0.4 && Math.abs(scale - 1) * font.size <= FAST_SIZE_STEP) {
        // That word's first glyph is read from the layout, once a node, and has to sit where the
        // factor puts it. Every line is then assigned again, and has to match, with the factor.
        range.setEnd(textNode, wStartArr[mid]! + 1)
        range.setStart(textNode, wStartArr[mid]!)
        if (
          Math.abs(x * scale + lr.left - range.getBoundingClientRect().left) <= FAST_SCALE_PROBE
        ) {
          li = -1
          wi = activeLines = 0
          continue
        }
      }
      return false
    }
    fastLineEndWord[li] = wi
    activeLines++
  }
  if (wi !== wordCount || activeLines === 0) return false
  if (canCacheWords && !s[26] && !wordCache) {
    cachedFastWords.set(
      textNode,
      (wordCache = [
        textData,
        layoutFont,
        letterSpacing,
        wordCount,
        totalChars,
        leadKind,
        trailSpace,
        hasNewline,
        wordCount ? fastWStart.slice(0, wordCount) : EMPTY_I32,
        wordCount ? fastWEnd.slice(0, wordCount) : EMPTY_I32,
        wordCount ? fastWWidth.slice(0, wordCount) : EMPTY_F64,
        wordCount ? fastXs.slice(0, len) : EMPTY_F64,
        wordCount ? fastCharW.slice(0, len) : EMPTY_F64,
        !skipWordKern,
      ]),
    )
  }
  const startPrevGlyph = glyphs[glyphs.length - 1]
  const startPrevLineBottom = startPrevGlyph && sameBlock ? startPrevGlyph.lineBottom : 0
  const startGap = s[38]
  let curAfterSpace = s[37] || leadSpace || (preLineNl && leadKind === 2)
  let curGap = startGap || (leadSpace || (preLineNl && leadKind === 2) ? space : 0)
  let curForced = s[39]
  let canSaveNodeCache = canCacheGlyphs && !!wordCache && activeLines === lineLen
  const firstLineSeq = canSaveNodeCache ? st[2](Math.round(lr0.top * 4)) : 0
  const nodeLineRects = canSaveNodeCache ? new Float64Array(lineLen * 4) : null
  const nodeLineCounts = canSaveNodeCache ? new Int32Array(lineLen) : null
  let nodeMinLeft = Infinity
  let nodeMaxRight = -Infinity
  let nodeMinTop = Infinity
  let nodeMaxBottom = -Infinity
  let wiStart = 0
  let boxHeight = 0
  let lastLr: Pick<DOMRect, 'left' | 'top' | 'bottom' | 'width' | 'height'> = lr0
  const needGrid =
    measuresBaselines && (!grid[0] || (grid[1] && (!grid[2] || (s[11] !== 1 && !grid[3]))))
  const clip = s[33]
  const reqFn = s[55]
  const scaleInv = scale * invScale
  for (let li = 0; li < lineLen; li++) {
    const wiEnd = fastLineEndWord[li]!
    if (wiEnd === wiStart) continue
    const lr = clientRects[li]!
    lastLr = lr
    const pTop = lr.top
    const pBottom = lr.bottom
    const pHeight = lr.height
    const pLeft = lr.left
    const lrWidth = lr.width
    const pRight = pLeft + lrWidth
    boxHeight ||= pHeight
    expandBounds(s, pLeft, pRight, pTop, pBottom)
    if (needGrid) s[54](pLeft, lrWidth)
    const lineKey = useSynth ? 0 : Math.round(pTop * 4)
    if (canSaveNodeCache) {
      if (li > 0 && st[2](lineKey) !== 0) canSaveNodeCache = false
      else {
        const j = li * 4
        nodeLineRects![j] = pLeft
        nodeLineRects![j + 1] = pTop
        nodeLineRects![j + 2] = pBottom
        nodeLineRects![j + 3] = lrWidth
        if (pLeft < nodeMinLeft) nodeMinLeft = pLeft
        if (pRight > nodeMaxRight) nodeMaxRight = pRight
        if (pTop < nodeMinTop) nodeMinTop = pTop
        if (pBottom > nodeMaxBottom) nodeMaxBottom = pBottom
      }
    }
    const lineBottom = (rootBottom - pBottom) * invScale
    const penCss = pLeft + (wiStart === 0 && hasLeadGap ? spaceAdvanceCss * scale : 0)
    const penBase = penCss - rootLeft
    const lineGiStart = glyphs.length
    let wordOffset = 0
    let seq = useSynth ? 0 : st[2](lineKey)
    let lastGlyph: MutableGlyph | undefined
    let prevOx = 0
    curForced ||=
      preLineNl && textData.slice(wEndArr[wiStart - 1] ?? 0, wStartArr[wiStart]).includes('\n')
    for (let w = wiStart; w < wiEnd; w++) {
      if (w > wiStart) {
        wordOffset += wWidthArr[w - 1]! + spaceAdvanceCss
        curAfterSpace = true
        curGap = space
      }
      const wStart = wStartArr[w]!
      const wEnd = wEndArr[w]!
      const wordPen = (penBase + wordOffset * scale) * invScale
      for (let ci = wStart; ci < wEnd; ci++) {
        const c = textData.charCodeAt(ci)
        const key =
          c < 128 && asciiEpoch?.[c] === snapEpoch
            ? asciiKeys[c]!
            : reqFn(font, keys, c < 128 ? SINGLE_CHAR[c]! : textData[ci]!, asciiKeys)
        const ox = wordPen + xsArr[ci]! * scaleInv
        const adv = (charWArr[ci]! + letterSpacing) * scaleInv
        if (ci > wStart) {
          lastGlyph!.advance = ox - prevOx
          glyphs.push(
            (lastGlyph = makeRangeGlyph(
              key,
              fontSize,
              ox,
              lineBottom,
              adv,
              blockIndex,
              'none',
              clip,
              color,
              seq++,
              z,
              undefined as unknown as number,
            )),
          )
          keepHyphen(lastGlyph, inline)
        } else {
          pushRangeGlyph(
            s,
            key,
            inline,
            ox,
            lineBottom,
            adv,
            seq++,
            curAfterSpace,
            curGap,
            curForced,
            false,
          )
          lastGlyph = glyphs[glyphs.length - 1]!
        }
        prevOx = ox
        curGap = 0
        curForced = false
        curAfterSpace = false
      }
    }
    const lineGlyphCount = glyphs.length - lineGiStart
    if (!useSynth) st[3](lineKey, lineGlyphCount)
    if (canSaveNodeCache) nodeLineCounts![li] = lineGlyphCount
    wiStart = wiEnd
    curAfterSpace = true
    curGap = space
  }
  s[44] = true
  s[45] = lastLr.top
  s[46] = lastLr.bottom
  s[47] = lastLr.height
  s[48] = false
  s[42] = Math.round(lastLr.top * 4)
  s[38] = trailSpace ? space : 0
  s[37] = trailSpace
  s[41] = !trailSpace
  s[39] = preLineNl && textData.includes('\n', wEndArr[wordCount - 1])
  s[27] = -1
  if (measuresBaselines && boxHeight > 0) pushTextRun(s, font, runStart, boxHeight)
  if (canSaveNodeCache && glyphs.length > runStart) {
    s[22].push([
      textNode,
      [
        clip,
        undefined,
        undefined,
        undefined,
        undefined,
        runStart,
        glyphs.length,
        undefined,
        wordCache!,
        blockIndex,
        tmplPrefix,
        rootBottom,
        it,
        EMPTY_DECORATION_OWNERS,
        fastFlags,
        startGap,
        startPrevLineBottom,
        firstLineSeq,
        nodeLineRects!,
        boxHeight,
        nodeLineCounts!,
        (s[37] ? 1 : 0) | (s[39] ? 2 : 0) | (s[41] ? 4 : 0),
        s[38],
        s[42],
        s[45],
        s[46],
        s[47],
        nodeMinLeft,
        nodeMaxRight,
        nodeMinTop,
        nodeMaxBottom,
        glyphs[glyphs.length - 1]!.advance,
      ],
    ])
  }
  if (cjk) s[43] = trailSpace ? '' : textData[len - 1]!
  return true
}

const PRE_MONO_UNSAFE_EXTRA =
  /[\s\u00ad\u0590-\u08ff\u1100-\u11ff\u200c-\u200f\u202a-\u202e\u2066-\u2069\u2e80-\udfff\uf900-\uffff]|\p{M}|\p{Extended_Pictographic}/u
const MONO_KERN_PAIRS = ['AV', 'To', 'Wa'] as const
const MAX_PRE_MONO_LINES = 2048

const pmFragNodes: Text[] = []
const pmFragStarts: number[] = []
const pmFragEnds: number[] = []
const pmFragTexts: string[] = []
const pmFragInlines: InlineStyle[] = []
const pmFragRows: number[] = []
const pmFragX64s: number[] = []
const pmFragVisStarts: number[] = []
const pmFragVisEnds: number[] = []
const pmExtraCodes: number[] = []
const pmExtraNodes: Text[] = []
const pmExtraOffs: number[] = []
const pmExtraRows: number[] = []
const pmExtraLeftX64s: number[] = []
const pmExtraRightX64s: number[] = []
const pmExtraVisited = new Set<number>()

function monoAdvanceOf(
  layoutFont: string,
  widths: Map<string, number>,
  asciiWidths: Float64Array,
  pairWidths: Map<number, number>,
  me: MeasureEnv,
): number {
  const cached = sharedMonoAdvances.get(layoutFont)
  if (cached !== undefined) return cached
  const adv = me[2](layoutFont, widths, asciiWidths, ' ')
  if (!(adv > 0)) {
    cappedSet(sharedMonoAdvances, MAX_SHARED_FONT_CACHES, layoutFont, 0)
    return 0
  }
  for (let c = 33; c <= 126; c++) {
    if (me[2](layoutFont, widths, asciiWidths, SINGLE_CHAR[c]!) !== adv) {
      cappedSet(sharedMonoAdvances, MAX_SHARED_FONT_CACHES, layoutFont, 0)
      return 0
    }
  }
  const doubleAdv = adv * 2
  for (const pair of MONO_KERN_PAIRS) {
    if (me[3](layoutFont, widths, pairWidths, pair, 1) !== doubleAdv) {
      cappedSet(sharedMonoAdvances, MAX_SHARED_FONT_CACHES, layoutFont, 0)
      return 0
    }
  }
  cappedSet(sharedMonoAdvances, MAX_SHARED_FONT_CACHES, layoutFont, adv)
  return adv
}

function hasNoPseudoContent(view: Window, el: Element, checkCss: boolean): boolean {
  if (!checkCss && el.localName !== 'q') return true
  const before = view.getComputedStyle(el, '::before').content
  if (before !== 'none' && before !== 'normal' && before !== '') return false
  const after = view.getComputedStyle(el, '::after').content
  return after === 'none' || after === 'normal' || after === ''
}

function hasCleanPreMonoBox(
  cs: CSSStyleDeclaration,
  inline: InlineStyle,
  view: Window,
  el: Element,
  checkPseudo: boolean,
): boolean {
  return (
    inline[0].length === 0 &&
    !inline[17] &&
    inline[10] === 0 &&
    inline[11] === 0 &&
    cs.direction === 'ltr' &&
    (!cs.transform || cs.transform === 'none') &&
    (!cs.scale || cs.scale === 'none') &&
    (!cs.rotate || cs.rotate === 'none') &&
    (!cs.translate || cs.translate === 'none') &&
    hasNoPseudoContent(view, el, checkPseudo)
  )
}

function isPreMonoInlineStyle(
  el: HTMLElement,
  styleOf: (el: Element) => CSSStyleDeclaration,
  resolveSpanInline: (el: HTMLElement) => InlineStyle | null,
  view: Window,
  blockLayoutFont: string,
  blockFont: FontStyleSnapshot,
  lineHeightRaw: string,
  checkPseudo: boolean,
): InlineStyle | null {
  const candidate = resolveSpanInline(el)
  if (candidate?.[6] !== blockLayoutFont || candidate[1] !== blockFont) return null
  const cs = styleOf(el)
  if (
    (cs.display && cs.display !== 'inline') ||
    (cs.position && cs.position !== 'static') ||
    (cs.float && cs.float !== 'none') ||
    inset(cs, 'Left') !== 0 ||
    inset(cs, 'Right') !== 0 ||
    (cs.marginLeft && cs.marginLeft !== '0px' && cs.marginLeft !== '0') ||
    (cs.marginRight && cs.marginRight !== '0px' && cs.marginRight !== '0') ||
    (cs.verticalAlign && cs.verticalAlign !== 'baseline') ||
    (cs.whiteSpace && cs.whiteSpace !== 'pre') ||
    (cs.unicodeBidi && cs.unicodeBidi !== 'normal') ||
    (cs.lineHeight && cs.lineHeight !== lineHeightRaw && cs.lineHeight !== '0px') ||
    !hasCleanPreMonoBox(cs, candidate, view, el, checkPseudo)
  ) {
    return null
  }
  return candidate
}

interface PreMonoBlockState {
  disabled: boolean
  hasFloat: boolean
  calibrated: boolean
  lineStartX64: number
  readonly lineHeight: number
  readonly lineHeightRaw: string
  readonly blockInline: InlineStyle
  readonly adv: number
  readonly adv64: number
  readonly spanCache: Map<string, InlineStyle | null> | null
  readonly extraVerified: Map<number, boolean>
  readonly checkPseudo: boolean
  provisionalBoSet: boolean
  provisionalBo: number | undefined
  readonly resolveBo: (font: FontStyleSnapshot, boxHeight: number) => number | undefined
}

function tryPreMonoChunk(
  s: RangeSnapCtx,
  pm: PreMonoBlockState,
  startNode: Node,
  startX64: number,
  block: Element,
  blockRect: DOMRect,
  insetLeft: number,
  blockSet: Set<Element> | null,
  defaultIgnoreAttr: boolean,
  styleGuard: Set<string> | null,
  styleOf: (el: Element) => CSSStyleDeclaration,
  resolveSpanInline: (el: HTMLElement) => InlineStyle | null,
  view: Window,
): readonly [nextNode: Node | null, nextX64: number] | null {
  if (pm.disabled) return null
  const range = s[13]
  const me = s[24]
  const blockInline = pm.blockInline
  const blockFont = blockInline[1]
  const blockLayoutFont = blockInline[6]
  const blockWidths = blockInline[7]
  const blockAsciiWidths = blockInline[8]
  const adv = pm.adv
  const adv64 = pm.adv64
  const lineH = pm.lineHeight
  const lineHeightRaw = pm.lineHeightRaw
  const spanCache = pm.spanCache
  const extraVerified = pm.extraVerified

  pmExtraCodes.length = 0
  pmExtraNodes.length = 0
  pmExtraOffs.length = 0
  pmExtraRows.length = 0
  pmExtraLeftX64s.length = 0
  pmExtraRightX64s.length = 0
  pmExtraVisited.clear()

  try {
    let fragCount = 0
    let row = 0
    let curX64 = startX64
    let cur: Node | null = startNode
    let lastValidNext: Node | null = startNode
    let lastValidConsumed = 0
    let lastValidFragCount = 0
    let lastValidRow = 0
    let consumed = 0
    let endsAtLineStart = true

    while (cur) {
      const nt = cur.nodeType
      let tn: Text | null = null
      let inline: InlineStyle | null = null
      let addConsumed = 1
      if (nt === 3) {
        tn = cur as Text
        inline = blockInline
      } else if (nt === 1) {
        const el = cur as HTMLElement
        if (blockSet && blockSet.size > 1 && blockSet.has(el)) break
        const fc = el.firstChild
        if (fc !== null && (fc.nodeType !== 3 || fc.nextSibling !== null)) break
        let cls = ''
        const canCache =
          spanCache &&
          defaultIgnoreAttr &&
          el.tagName === 'SPAN' &&
          (cls = el.className) !== '' &&
          el.attributes.length === 1
        let resolved = canCache ? spanCache.get(cls) : undefined
        if (resolved === undefined) {
          resolved =
            styleGuard && isBlockedByGuard(el, styleGuard)
              ? null
              : isPreMonoInlineStyle(
                  el,
                  styleOf,
                  resolveSpanInline,
                  view,
                  blockLayoutFont,
                  blockFont,
                  lineHeightRaw,
                  pm.checkPseudo,
                )
          if (canCache) spanCache.set(cls, resolved)
        }
        if (!resolved) break
        inline = resolved
        if (fc) {
          tn = fc as Text
          addConsumed = 2
        }
      } else {
        break
      }

      if (tn) {
        const text = tn.data
        const len = text.length
        let nodeOk = true
        let segStart = 0
        const savedFragCount = fragCount
        const savedRow = row
        const savedX64 = curX64
        const savedExtraLen = pmExtraCodes.length
        while (segStart < len) {
          let nl = text.indexOf('\n', segStart)
          if (nl < 0) nl = len
          const segLen = nl - segStart
          if (segLen > 0) {
            let visStart = -1
            let visEnd = -1
            for (let i = segStart; i < nl; i++) {
              const c = text.charCodeAt(i)
              if ((c - 33) >>> 0 < 94) {
                if (visStart < 0) visStart = i
                visEnd = i + 1
                continue
              }
              if (c === 32) continue
              if (c < 32 || c >= 0xd800) {
                nodeOk = false
                break
              }
              const ev = extraVerified.get(c)
              if (ev === false) {
                nodeOk = false
                break
              }
              if (ev === undefined) {
                const ch = text[i]!
                if (
                  PRE_MONO_UNSAFE_EXTRA.test(ch) ||
                  isEmojiCandidate(ch) ||
                  me[2](blockLayoutFont, blockWidths, blockAsciiWidths, ch) !== adv
                ) {
                  extraVerified.set(c, false)
                  nodeOk = false
                  break
                }
                if (!pmExtraVisited.has(c)) {
                  const k = i - segStart
                  pmExtraVisited.add(c)
                  pmExtraCodes.push(c)
                  pmExtraNodes.push(tn)
                  pmExtraOffs.push(i)
                  pmExtraRows.push(row)
                  pmExtraLeftX64s.push(curX64 + Math.floor(adv64 * k))
                  pmExtraRightX64s.push(curX64 + Math.ceil(adv64 * (k + 1)))
                }
              }
              if (visStart < 0) visStart = i
              visEnd = i + 1
            }
            if (!nodeOk) break
            pmFragNodes[fragCount] = tn
            pmFragStarts[fragCount] = segStart
            pmFragEnds[fragCount] = nl
            pmFragTexts[fragCount] = text
            pmFragInlines[fragCount] = inline
            pmFragRows[fragCount] = row
            pmFragX64s[fragCount] = curX64
            pmFragVisStarts[fragCount] = visStart
            pmFragVisEnds[fragCount] = visEnd
            fragCount++
            curX64 += Math.ceil(adv64 * segLen)
          }
          if (nl < len) {
            curX64 = 0
            row++
          }
          segStart = nl + 1
        }
        if (!nodeOk) {
          fragCount = savedFragCount
          row = savedRow
          curX64 = savedX64
          pmExtraCodes.length = savedExtraLen
          break
        }
        endsAtLineStart = curX64 === 0
      }
      consumed += addConsumed
      cur = cur.nextSibling
      if (endsAtLineStart) {
        lastValidNext = cur
        lastValidConsumed = consumed
        lastValidFragCount = fragCount
        lastValidRow = row
        if (row >= MAX_PRE_MONO_LINES) break
      }
    }

    // Prefer stopping on a newline boundary so the next chunk resumes at line start.
    if (!endsAtLineStart && cur !== null) {
      if (lastValidConsumed === 0) return null
      fragCount = lastValidFragCount
      row = lastValidRow
      consumed = lastValidConsumed
      cur = lastValidNext
      endsAtLineStart = true
      while (pmExtraCodes.length > 0 && pmExtraRows[pmExtraCodes.length - 1]! >= row) {
        pmExtraCodes.length--
      }
    }

    let totalChars = 0
    let longestVisFrag = -1
    let longestVisLen = 0
    let widestVisFrag = -1
    let widestRight64 = -Infinity
    let firstVisFrag = -1
    let lastVisFrag = -1
    for (let f = 0; f < fragCount; f++) {
      const fStart = pmFragStarts[f]!
      const segLen = pmFragEnds[f]! - fStart
      totalChars += segLen
      if (pmFragVisStarts[f]! >= 0) {
        if (firstVisFrag < 0) firstVisFrag = f
        lastVisFrag = f
        if (segLen > longestVisLen) {
          longestVisLen = segLen
          longestVisFrag = f
        }
        const right64 = pmFragX64s[f]! + Math.ceil(adv64 * (pmFragVisEnds[f]! - fStart))
        if (right64 > widestRight64) {
          widestRight64 = right64
          widestVisFrag = f
        }
      }
    }

    if (firstVisFrag < 0 || (totalChars < 6 && fragCount < 2 && row < 1)) {
      return null
    }
    if (!pm.calibrated && consumed === 1 && row < 2) return null

    // Probe 1: first visible character of firstVisFrag
    const fNode = pmFragNodes[firstVisFrag]!
    const fStart = pmFragStarts[firstVisFrag]!
    const fVis = pmFragVisStarts[firstVisFrag]!
    const fRow = pmFragRows[firstVisFrag]!
    const fOffInFrag = fVis - fStart
    const fRelLeft64 = pmFragX64s[firstVisFrag]! + Math.floor(adv64 * fOffInFrag)
    const fRelRight64 = pmFragX64s[firstVisFrag]! + Math.ceil(adv64 * (fOffInFrag + 1))
    range.setEnd(fNode, fVis + 1)
    range.setStart(fNode, fVis)
    const d0 = range.getBoundingClientRect()
    if (!(d0.height > 0 && d0.width > 0)) return null

    if (!pm.calibrated) {
      if (longestVisFrag < 0 || longestVisLen < 2) return null
      const cNode = pmFragNodes[longestVisFrag]!
      const cStart = pmFragStarts[longestVisFrag]!
      const cEnd = pmFragEnds[longestVisFrag]!
      const cX64 = pmFragX64s[longestVisFrag]!
      const cLen = cEnd - cStart
      range.setEnd(cNode, cEnd)
      range.setStart(cNode, cStart)
      const cRects = range.getClientRects()
      if (cRects.length !== 1) return null
      const cFull = cRects[0]!
      range.setEnd(cNode, cStart + 2)
      range.setStart(cNode, cStart + 1)
      const c1 = range.getBoundingClientRect()
      const seed = Math.round((blockRect.left + insetLeft) * 64)
      let matched = NaN
      for (let d = -3; d <= 3; d++) {
        const cand = seed + d
        if (
          Math.fround((cand + fRelLeft64) / 64) === d0.left &&
          Math.fround((cand + fRelRight64) / 64) === d0.right &&
          Math.fround((cand + cX64) / 64) === cFull.left &&
          Math.fround((cand + cX64 + Math.ceil(adv64 * cLen)) / 64) === cFull.right &&
          Math.fround((cand + cX64 + Math.floor(adv64)) / 64) === c1.left &&
          Math.fround((cand + cX64 + Math.ceil(adv64 * 2)) / 64) === c1.right
        ) {
          if (!Number.isNaN(matched)) {
            pm.disabled = true
            return null
          }
          matched = cand
        }
      }
      if (Number.isNaN(matched)) {
        pm.disabled = true
        return null
      }
      pm.lineStartX64 = matched
      pm.calibrated = true
    } else {
      const lsx = pm.lineStartX64
      if (
        Math.fround((lsx + fRelLeft64) / 64) !== d0.left ||
        Math.fround((lsx + fRelRight64) / 64) !== d0.right
      ) {
        return null
      }
    }

    const lineStartX64 = pm.lineStartX64
    const baseTop = d0.top - fRow * lineH
    const baseBottom = d0.bottom - fRow * lineH
    const baseHeight = d0.height

    // Probe 2: last visible character of lastVisFrag
    const checkCharAt = (
      tn: Text,
      off: number,
      rRow: number,
      relLeft64: number,
      relRight64: number,
    ): boolean => {
      range.setEnd(tn, off + 1)
      range.setStart(tn, off)
      const b = range.getBoundingClientRect()
      return (
        b.height === baseHeight &&
        b.top === Math.fround(baseTop + rRow * lineH) &&
        b.bottom === Math.fround(baseBottom + rRow * lineH) &&
        b.left === Math.fround((lineStartX64 + relLeft64) / 64) &&
        b.right === Math.fround((lineStartX64 + relRight64) / 64)
      )
    }

    // Probe 2 & 3: last visible character of lastVisFrag and widest visible fragment
    const probeLast = (fIdx: number): boolean => {
      const node = pmFragNodes[fIdx]!
      const visLast = pmFragVisEnds[fIdx]! - 1
      if (node === fNode && visLast === fVis) return true
      const off = visLast - pmFragStarts[fIdx]!
      return checkCharAt(
        node,
        visLast,
        pmFragRows[fIdx]!,
        pmFragX64s[fIdx]! + Math.floor(adv64 * off),
        pmFragX64s[fIdx]! + Math.ceil(adv64 * (off + 1)),
      )
    }
    if (
      !probeLast(lastVisFrag) ||
      (widestVisFrag >= 0 && widestVisFrag !== lastVisFrag && !probeLast(widestVisFrag))
    ) {
      return null
    }

    // Probe 4: newly encountered non-ASCII characters (1 probe per distinct code point per block)
    for (let i = 0; i < pmExtraCodes.length; i++) {
      const code = pmExtraCodes[i]!
      const ok = checkCharAt(
        pmExtraNodes[i]!,
        pmExtraOffs[i]!,
        pmExtraRows[i]!,
        pmExtraLeftX64s[i]!,
        pmExtraRightX64s[i]!,
      )
      extraVerified.set(code, ok)
      if (!ok) return null
    }

    // Self-verification passed! Emit all glyphs directly via shared emitter.
    emitPreMonoFrags(
      s,
      pm,
      fragCount,
      row,
      lineStartX64,
      lineH,
      baseTop,
      baseBottom,
      baseHeight,
      null,
      firstVisFrag,
      lastVisFrag,
    )
    return [cur, endsAtLineStart ? 0 : -1] as const
  } finally {
    pmFragNodes.length = 0
    pmFragTexts.length = 0
    pmFragInlines.length = 0
    pmExtraNodes.length = 0
  }
}

const pmSegTops: number[] = []
const pmSegBottoms: number[] = []
const pmSegHeights: number[] = []

function emitPreMonoFrags(
  s: RangeSnapCtx,
  pm: PreMonoBlockState,
  fragCount: number,
  endRow: number,
  lineStartX64: number,
  lineH: number,
  baseTop: number,
  baseBottom: number,
  baseHeight: number,
  perRowTops: number[] | null,
  firstVisFrag: number,
  lastVisFrag: number,
): void {
  const [
    options,
    snapEpoch,
    rootLeft,
    ,
    rootBottom,
    invScale,
    ,
    ,
    ,
    ,
    measuresBaselines,
    devScale,
    ,
    ,
    glyphs,
    ,
    ,
    ,
    ,
    ,
    ,
    grid,
    ,
    ,
    ,
    st,
    ,
    ,
    ,
    blockIndex,
    ,
    ,
    ,
    clip,
  ] = s
  const blockInline = pm.blockInline
  const blockFont = blockInline[1]
  const fontSize = blockInline[5]
  const keys = blockInline[2]
  const asciiKeys = blockInline[3]
  const asciiEpoch = blockInline[4]
  const blockSpace = blockInline[12]
  const adv = pm.adv
  const adv64 = pm.adv64
  const advScaled = adv * invScale
  const cjk = options.cjkLineBreaking !== false
  const chunkGlyphStart = glyphs.length
  const reqFn = s[55]
  const trackGrid = s[54]
  let afterSpace = s[37]
  let gap = s[38]
  let forced = s[39]
  let hasMarkAnchor = s[41]
  let prevStr = cjk ? s[43] : ''
  let prevCode = prevStr ? prevStr.charCodeAt(0) : -1
  let minLeft = s[49]
  let maxRight = s[50]
  let minTop = s[51]
  let maxBottom = s[52]
  let lastLineKey = s[42]
  let lastTop = s[45]
  let lastBottom = s[46]
  let lastHeight = s[47]
  let maxBoxHeight = 0

  const canMissGrid =
    0.02 + Math.abs(rootLeft) * (devScale < 1 ? 64 * devScale : 64) * INV_2_22 <= 0.51
  const checkGrid = (): boolean =>
    !grid[0] || (grid[1] && (!grid[2] || (devScale !== 1 && !grid[3])))
  let needsGrid = measuresBaselines && canMissGrid && checkGrid()
  if (!pm.provisionalBoSet && measuresBaselines) {
    if (needsGrid) {
      const primeChar = (fIdx: number, charOff: number): void => {
        const k = charOff - pmFragStarts[fIdx]!
        const fx64 = lineStartX64 + pmFragX64s[fIdx]!
        const pL = Math.fround((fx64 + Math.floor(adv64 * k)) / 64)
        const pR = Math.fround((fx64 + Math.ceil(adv64 * (k + 1))) / 64)
        trackGrid(pL, pR - pL)
      }
      primeChar(firstVisFrag, pmFragVisStarts[firstVisFrag]!)
      if (lastVisFrag >= 0) primeChar(lastVisFrag, pmFragVisEnds[lastVisFrag]! - 1)
      needsGrid = checkGrid()
    }
    const bh = perRowTops ? pmSegHeights[pmFragRows[firstVisFrag]!]! : baseHeight
    pm.provisionalBo = pm.resolveBo(blockFont, bh)
    pm.provisionalBoSet = true
  }
  const provisionalBo = pm.provisionalBo as unknown as number

  let curRow = -1
  let prevFragRow = 0
  let rowTop = 0
  let rowBottom = 0
  let rowHeight = baseHeight
  let rowLineBottom = 0
  let rowLineKey = 0
  let rowSeq = 0
  let rowGlyphCount = 0
  let rowMinLeft = 0
  let rowMaxRight = 0
  let previous: MutableGlyph | undefined = glyphs[glyphs.length - 1]
  let sameBlock = previous?.block === blockIndex
  let hasChunkPrev = false
  let lineChanged = false
  const postStats = (): void => {
    st[3](rowLineKey, rowGlyphCount)
    if (rowMinLeft < minLeft) minLeft = rowMinLeft
    if (rowMaxRight > maxRight) maxRight = rowMaxRight
    if (rowTop < minTop) minTop = rowTop
    if (rowBottom > maxBottom) maxBottom = rowBottom
    lastLineKey = rowLineKey
    lastTop = rowTop
    lastBottom = rowBottom
    lastHeight = rowHeight
  }

  const resetGap = (n: number): void => {
    gap += blockSpace * n
    afterSpace = true
    hasMarkAnchor = false
    prevCode = -1
    prevStr = ''
  }

  for (let f = 0; f < fragCount; f++) {
    const fRowCur = pmFragRows[f]!
    let spaceCount = fRowCur - prevFragRow
    if (spaceCount > 0) {
      prevFragRow = fRowCur
      forced = true
    }
    const visStart = pmFragVisStarts[f]!
    const segStart = pmFragStarts[f]!
    const segEnd = pmFragEnds[f]!
    spaceCount += visStart < 0 ? segEnd - segStart : visStart - segStart
    if (spaceCount > 0) resetGap(spaceCount)
    if (visStart < 0) continue
    const visEnd = pmFragVisEnds[f]!
    if (fRowCur !== curRow) {
      if (rowGlyphCount > 0) postStats()
      curRow = fRowCur
      if (perRowTops) {
        rowTop = perRowTops[curRow]!
        rowBottom = pmSegBottoms[curRow]!
        rowHeight = pmSegHeights[curRow]!
      } else {
        rowTop = Math.fround(baseTop + curRow * lineH)
        rowBottom = Math.fround(baseBottom + curRow * lineH)
        rowHeight = baseHeight
      }
      if (rowHeight > maxBoxHeight) maxBoxHeight = rowHeight
      rowLineBottom = (rootBottom - rowBottom) * invScale
      rowLineKey = Math.round(rowTop * 4)
      rowSeq = st[2](rowLineKey)
      rowGlyphCount = 0
      lineChanged = sameBlock && previous!.lineBottom !== rowLineBottom
    }
    const text = pmFragTexts[f]!
    const inline = pmFragInlines[f]!
    const fragX64 = lineStartX64 + pmFragX64s[f]!
    const color = inline[15]
    const z = inline[16]

    let nextC = text.charCodeAt(visStart)
    for (let i = visStart, k = visStart - segStart; i < visEnd; i++, k++) {
      const c = nextC
      nextC = i + 1 < visEnd ? text.charCodeAt(i + 1) : 0
      if (c === 32) {
        resetGap(1)
        continue
      }
      const pLeft = Math.fround((fragX64 + Math.floor(adv64 * k)) / 64)
      if (rowGlyphCount === 0) rowMinLeft = pLeft

      const needsEndWidth = nextC <= 32 || needsGrid || (cjk && (c | nextC) >= 0x2e80)
      let initialAdv = advScaled
      if (needsEndWidth) {
        const pRight = Math.fround((fragX64 + Math.ceil(adv64 * (k + 1))) / 64)
        const pWidth = pRight - pLeft
        if (i + 1 === visEnd) rowMaxRight = pRight
        if (needsGrid) {
          trackGrid(pLeft, pWidth)
          needsGrid = checkGrid()
        }
        initialAdv = (Math.abs(adv - pWidth) < 0.04 ? adv : pWidth) * invScale
      }

      const key =
        c < 128 && asciiEpoch && asciiEpoch[c] === snapEpoch
          ? asciiKeys[c]!
          : reqFn(blockFont, keys, c < 128 ? SINGLE_CHAR[c]! : text[i]!, asciiKeys)
      const originX = (pLeft - rootLeft) * invScale
      const isCjkSoft =
        cjk &&
        prevCode >= 0 &&
        (prevCode | c) >= 0x2e80 &&
        canBreakCjk(prevStr || String.fromCharCode(prevCode), c < 128 ? SINGLE_CHAR[c]! : text[i]!)
      if (hasChunkPrev) {
        if (!lineChanged) {
          const nextAdv = originX - previous!.originX
          if ((gap || afterSpace || isCjkSoft) && previous!.decorationWidth === undefined) {
            previous!.decorationWidth = previous!.advance
          }
          previous!.advance = nextAdv
        }
      } else if (sameBlock && !lineChanged && previous!.shapeGroup === undefined) {
        patchPreviousAdvance(s, previous!, originX, !!(gap || afterSpace || isCjkSoft))
      }
      const soft = !sameBlock || isCjkSoft || (afterSpace && !(forced && lineChanged))
      const g: MutableGlyph = {
        glyphKey: key,
        fontSize,
        originX,
        lineBottom: rowLineBottom,
        advance: initialAdv,
        block: blockIndex,
        breakBefore: soft ? 'soft' : lineChanged ? 'hard' : 'none',
        clip,
        color,
        sequence: rowSeq++,
        z,
        baselineOffset: provisionalBo,
      }
      if (isCjkSoft) g.gapBefore = 0
      else if (gap && soft && lineChanged && (hasChunkPrev || previous!.shapeGroup === undefined)) {
        g.gapBefore = gap
      }
      glyphs.push(g)
      previous = g
      sameBlock = true
      hasChunkPrev = true
      lineChanged = false
      rowGlyphCount++
      gap = 0
      forced = false
      afterSpace = false
      hasMarkAnchor = true
      if (cjk) {
        prevCode = c
        prevStr = ''
      }
    }
    const trailSpaces = segEnd - visEnd
    if (trailSpaces > 0) resetGap(trailSpaces)
  }

  if (rowGlyphCount > 0) postStats()

  const trailNl = endRow - prevFragRow
  if (trailNl > 0) {
    resetGap(trailNl)
    forced = true
  }

  s[37] = afterSpace
  s[38] = gap
  s[39] = forced
  s[41] = hasMarkAnchor
  s[42] = lastLineKey
  s[43] =
    prevStr ||
    (prevCode >= 0 ? (prevCode < 128 ? SINGLE_CHAR[prevCode]! : String.fromCharCode(prevCode)) : '')
  if (glyphs.length > chunkGlyphStart) {
    s[44] = true
    s[45] = lastTop
    s[46] = lastBottom
    s[47] = lastHeight
  }
  s[48] = false
  s[49] = minLeft
  s[50] = maxRight
  s[51] = minTop
  s[52] = maxBottom
  if (measuresBaselines && glyphs.length > chunkGlyphStart && maxBoxHeight > 0) {
    pushTextRun(s, blockFont, chunkGlyphStart, maxBoxHeight, pm.provisionalBo)
  }
}

function tryPreMonoTextNode(
  s: RangeSnapCtx,
  pm: PreMonoBlockState,
  inline: InlineStyle,
  textNode: Text,
  textData: string,
): boolean {
  const len = textData.length
  let segCount = 0
  let visCount = 0
  let segStart = 0
  while (segStart <= len) {
    let nl = textData.indexOf('\n', segStart)
    if (nl < 0) nl = len
    let visStart = -1
    let visEnd = -1
    for (let i = segStart; i < nl; i++) {
      const c = textData.charCodeAt(i)
      if (c < 32 || c >= 127) return false
      if (c > 32) {
        if (visStart < 0) visStart = i
        visEnd = i + 1
        visCount++
      }
    }
    pmFragStarts[segCount] = segStart
    pmFragEnds[segCount] = nl
    pmFragRows[segCount] = segCount
    pmFragVisStarts[segCount] = visStart
    pmFragVisEnds[segCount] = visEnd
    segCount++
    if (nl === len) break
    segStart = nl + 1
  }
  if (visCount < 4) return false

  const adv64 = pm.adv64
  const range = s[13]
  const cands: number[] = []

  let firstVisSeg = -1
  let lastVisSeg = -1
  try {
    for (let seg = 0; seg < segCount; seg++) {
      const sStart = pmFragStarts[seg]!
      const sEnd = pmFragEnds[seg]!
      const vStart = pmFragVisStarts[seg]!
      if (vStart < 0) continue
      if (firstVisSeg < 0) firstVisSeg = seg
      lastVisSeg = seg
      const vEnd = pmFragVisEnds[seg]!
      const segLen = sEnd - sStart
      range.setStart(textNode, sStart)
      range.setEnd(textNode, sEnd)
      const rects = range.getClientRects()
      if (rects.length !== 1) return false
      const rect = rects[0]!
      if (!(rect.height > 0 && rect.width > 0)) return false

      cands.length = 0
      const seed = Math.round(rect.left * 64)
      const endOff64 = Math.ceil(adv64 * segLen)
      for (let d = -4; d <= 4; d++) {
        const cand = seed + d
        if (
          Math.fround(cand / 64) === rect.left &&
          Math.fround((cand + endOff64) / 64) === rect.right
        ) {
          cands.push(cand)
        }
      }
      if (cands.length === 0) return false

      const kMin = vStart - sStart
      const kMax = vEnd - sStart - 1
      if (segLen >= 2 || cands.length > 1) {
        const differsAt = (k: number, n: number): boolean => {
          const c0 = cands[0]!
          const fl = Math.floor(adv64 * k)
          const ce = Math.ceil(adv64 * (k + 1))
          const l0 = Math.fround((c0 + fl) / 64)
          const r0 = Math.fround((c0 + ce) / 64)
          for (let m = 1; m < n; m++) {
            const cm = cands[m]!
            if (Math.fround((cm + fl) / 64) !== l0 || Math.fround((cm + ce) / 64) !== r0)
              return true
          }
          return false
        }
        let probeK = kMin
        if (cands.length > 1) {
          for (let k = kMin; k <= kMax; k++) {
            if (differsAt(k, cands.length)) {
              probeK = k
              break
            }
          }
        }
        range.setStart(textNode, sStart + probeK)
        range.setEnd(textNode, sStart + probeK + 1)
        const pb = range.getBoundingClientRect()
        if (pb.top !== rect.top || pb.bottom !== rect.bottom || pb.height !== rect.height) {
          return false
        }
        const floorK = Math.floor(adv64 * probeK)
        const ceilK = Math.ceil(adv64 * (probeK + 1))
        let write = 0
        for (const cm of cands) {
          if (
            Math.fround((cm + floorK) / 64) === pb.left &&
            Math.fround((cm + ceilK) / 64) === pb.right
          ) {
            cands[write++] = cm
          }
        }
        cands.length = write
        if (write === 0) return false
        if (write > 1) {
          for (let k = kMin; k <= kMax; k++) {
            if (textData.charCodeAt(sStart + k) !== 32 && differsAt(k, write)) return false
          }
        }
      }
      pmFragTexts[seg] = textData
      pmFragInlines[seg] = inline
      pmFragX64s[seg] = cands[0]!
      pmSegTops[seg] = rect.top
      pmSegBottoms[seg] = rect.bottom
      pmSegHeights[seg] = rect.height
    }

    if (firstVisSeg < 0) return false
    emitPreMonoFrags(
      s,
      pm,
      segCount,
      segCount - 1,
      0,
      0,
      0,
      0,
      0,
      pmSegTops,
      firstVisSeg,
      lastVisSeg,
    )
    return true
  } finally {
    pmFragTexts.length = 0
    pmFragInlines.length = 0
  }
}

type LetterBox = Pick<DOMRect, 'left' | 'top' | 'bottom' | 'width' | 'height'>

/** Justified text has gaps at its spaces and on both sides of these signs. */
const HAS_GAPS =
  /[†‡‰※℃Ⅰ-Ⅻ①-⒒■-□▲△▼▽◆◇○◎●★☆♪\u2e80-\u302f\u3031-\u312f\u3190-\u4dbf\u4e00-\u9fff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uff0c\uff0e-\uff1a\uff1d\uff1f-\uffef]/

/**
 * Where the layout of a line does not kern, though the page shows some of it: at tabs, line breaks
 * in the source, signs without room, and between kana or Korean syllables.
 */
const PARTS =
  /([\t-\r])|[\xad\u200b\u2060\ufeff]|(?<=[\u3041-\u30ff\uac00-\ud7a3])(?=[\u3041-\u3096\u30a1-\u30fa\u30fc\uac00-\ud7a3])/

const isSpace = (text: string): boolean => text <= ' ' || text === '\xa0'

/** The text without the invisible signs that a ligature can have inside, or a kerned pair between. */
const visible = (text: string): string => text.replace(/[\xad\u200b\u2060]/g, '')

type Measure = (text: string) => number
type Measures = Map<string | undefined, Measure>

/** The library replaces its fonts, and so forgets their widths, whenever the page loads others. */
const pageMeasures = new WeakMap<FontStyleSnapshot, Measures>()

/**
 * Measures text as the page draws it. Safari picks the fonts of a language and kerns kana by it,
 * and a canvas takes its language and the other settings only from its element in the page.
 */
function measureOf(
  font: FontStyleSnapshot,
  layoutFont: string,
  element: Element,
): Measure | undefined {
  const language = element.closest<HTMLElement>('[lang]')?.lang
  let languages = pageMeasures.get(font)
  if (!languages) pageMeasures.set(font, (languages = new Map() as Measures))
  let measure = languages.get(language)
  if (!measure) {
    const canvas = createCanvas(element.ownerDocument)
    if (language === undefined) canvas.removeAttribute('lang')
    else canvas.lang = language
    for (const [name, value] of elementSettings({ ...font, opticalSize: 0 }))
      canvas.style.setProperty(name, value, 'important')
    const context = canvas.getContext('2d')
    if (context) context.font = layoutFont.split('\u0000')[0]!
    canvas.remove()
    if (!context) return undefined
    const widths = new Map<string, number>()
    measure = (text) => {
      let width = widths.get(text)
      if (width === undefined) {
        width = context.measureText(text).width
        cappedSet(widths, MAX_WIDTHS_PER_FONT, text, width)
      }
      return width
    }
    languages.set(language, measure)
  }
  return measure
}

/**
 * Safari rounds the box of a part of a text outward to whole pixels, but not that of a whole line:
 * from there on, its letters stand where a canvas puts them. Reads the letter in the range, which
 * the page shows as `text`, the cluster number `index`. Without a canvas there is no reader.
 */
function createLetterReader(
  s: RangeSnapCtx,
  inline: InlineStyle,
  node: Text,
  shown: readonly string[] | undefined,
  shape: boolean,
  boxes: ArrayLike<DOMRect>,
): ((text: string, index: number) => LetterBox) | undefined {
  const range = s[13]
  const { data } = node
  const parent = node.parentElement!
  const width = measureOf(inline[1], inline[6], parent)
  if (!width) return undefined
  const letterSpacing = inline[10]
  const wordSpacing = inline[11]
  const keepsSpaces = inline[13]
  const keepsLines = keepsSpaces || inline[14]
  let end = 0
  let seen = 0
  let before = ''
  // The letters "f" right before this one: "ffi" is one ligature, not as wide as its pairs.
  let run = ''
  // The room and the gaps between the last letter and the next, and what justified text adds to each.
  let lead = 0
  let gaps = 0
  let spread = 0
  // Whether there was a gap right before this place. A line begins as if there was.
  let open = true
  // The letter stands somewhere from `low` to `high`: at one place, until a width is not the page's.
  let low = 0
  let high = 0
  let line: number | undefined
  // The first tab stop and the room between two.
  let origin = 0
  let tab: number | undefined

  const kerning = (first: string, second: string): number =>
    width(first + second) - width(first) - width(second)

  /** Moves on to `text`, and says whether it can be part of a ligature. */
  const enter = (text: string): boolean => {
    const joined = !!run && /^[bfh-l]$/.test(text)
    if (joined) before = run
    // Spaced letters are never joined, though the canvas measures "fi" and "fl" as ligatures.
    if (
      before &&
      // Of Chinese and Japanese signs, only kana and punctuation have kerning.
      (text < '\u2e80' || /[\u3001-\u30ff]/.test(before + text)) &&
      inline[1].kerning !== 'none' &&
      !(joined && letterSpacing && /[il]/.test(text))
    ) {
      lead += kerning(before, text)
    }
    before = text
    run = text === 'f' ? run + text : ''
    return joined
  }

  /** Counts the gap before `text`, and says whether another follows it. */
  const hasGap = (text: string): boolean => {
    const gap = HAS_GAPS.test(text)
    if (gap && !open) gaps++
    return (open = gap || isSpace(text))
  }

  /** The room of a tab at `place`: to the next tab stop, unless that is less than half a space off. */
  const tabRoom = (place: number): number => {
    if (tab === undefined) {
      const tabSize = getComputedStyle(parent).tabSize || '8'
      tab = Number.parseFloat(tabSize) * (tabSize.endsWith('px') ? 1 : width(' '))
      origin = s[28].getBoundingClientRect().left + s[30][2]
    }
    const room = tab && tab - ((place - origin) % tab)
    return (room < width(' ') / 2 ? room + tab : room) + letterSpacing
  }

  /** Whether there is a gap right before the text: a line begins as if there was. */
  const followsGap = (middle: number): boolean => {
    if (!s[44] || s[45] > middle || s[46] < middle) return true
    const walker = node.ownerDocument.createTreeWalker(s[28], 4)
    walker.currentNode = node
    const last = walker.previousNode()?.nodeValue?.at(-1) ?? ' '
    return isSpace(last) || HAS_GAPS.test(last)
  }

  /** What justified text adds to each gap in `box`, which has the letter at `start` first. */
  const spreadOf = (box: DOMRect, start: number, index: number): number => {
    const read = (at: number): DOMRect => {
      range.setEnd(node, at + 1)
      range.setStart(node, at)
      return range.getBoundingClientRect()
    }
    const middle = (box.top + box.bottom) / 2
    const onLine = ({ top, bottom }: DOMRect): boolean => top < middle && bottom > middle
    const inBox = (rect: DOMRect): boolean => onLine(rect) && rect.left < box.right - 1.05
    // Its last letter. With word spacing that of a word, unless the line breaks inside it.
    let last = wordSpacing ? data.indexOf(' ', start) - 1 : -1
    if (last < start || !inBox(read(last))) {
      last = start
      for (let step = 256; step >= 1; step /= 2) {
        let at = last + step
        if (at >= data.length) continue
        while (at > start && /\s/.test(data[at]!)) at--
        if (inBox(read(at))) {
          last += step
          // Some lines are longer than two such steps.
          if (step > 128) step *= 2
        }
      }
    }
    while (last > start && /\s/.test(data[last]!)) last--
    const after = boxes[line! + 1]
    const more = !!after?.width && onLine(after)
    // With word spacing, a space is in the box of the next word. A space that hangs over the end of
    // the line has a box of its own.
    while (/\s/.test(data[++last] ?? '')) {
      if (wordSpacing && (keepsSpaces ? data[last] === ' ' : data[last]! <= ' ')) break
      const space = read(last)
      if (!space.width || !inBox(space)) break
    }
    const letters = shown
      ? shown
          .slice(index, index + Array.from(glyphClusters(data.slice(start, last), shape)).length)
          .join('')
      : data.slice(start, last)
    const sign = letters.at(-1)!
    // What the box of the last letter has beside it: less than 2 px, from rounding.
    const extra = (): number => read(last - 1).width - width(sign) - letterSpacing
    let over = box.right - box.left - lead
    // The second part of a broken word is as wide as what the first part left of the whole word.
    const previous = shown ? shown[index - 1] : data[start - 1]
    if (previous && /\S/.test(previous) && letters < '\u2e80')
      over -= kerning(previous, letters[0]!)
    // Spaced letters are not joined: "fi" and "fl" are as wide as their letters.
    const parts = letterSpacing ? letters.replace(/f(?=[il])/g, 'f\xad') : letters
    for (const part of parts.split(PARTS)) {
      if (!part) continue
      if (part >= ' ') over -= width(part) + Array.from(part).length * letterSpacing
      else over -= keepsSpaces ? tabRoom(box.right - over) : width(' ') + letterSpacing
    }
    const ends = last < data.length
    // A word is as wide as with the space after it, also where that starts another box or line.
    if (data[last] === ' ') over -= kerning(sign, ' ')
    // Or the hyphen that the browser adds.
    if (ends && !more && /[\p{L}\xad]/u.test(sign) && extra() > 2.1) {
      over -= width('-') + letterSpacing
    }
    const held = [gaps, open] as const
    for (const text of letters) {
      if (hasGap(text)) gaps++
      if (isSpace(text)) over -= wordSpacing
    }
    // There is no gap at the end of a line, nor room for one in the box of its last letter.
    if (open && !more && (ends || (!isSpace(sign) && extra() < over / gaps - 0.05))) gaps--
    const each = gaps > 0 ? Math.max(0, over / gaps) : 0
    ;[gaps, open] = held
    return each
  }

  return (text, index) => {
    const { startOffset, endOffset } = range
    const { left, top, bottom, width: room, height } = range.getBoundingClientRect()
    // Two spaces in a row, or a line break in the source, start another box on the same line.
    const middle = top + height / 2
    let next = line ?? 0
    let box = boxes[next]
    while (
      box &&
      (box.top > middle || box.bottom < middle || box.left > left + 1.1 || box.right < left + 1)
    ) {
      box = boxes[++next]
    }
    const fresh = box && next !== line ? box : undefined
    if (fresh) {
      if (line === undefined && s[36]) open = followsGap(middle)
      else open = true
      line = next
      low = high = fresh.left
      spread = 0
    }
    for (let space of shown ? shown.slice(seen, index) : data.slice(end, startOffset)) {
      if (!/\s/.test(space)) continue
      if (space === '\n' && keepsLines) {
        before = run = ''
        lead = gaps = 0
        open = true
        continue
      }
      if (space === '\t' && keepsSpaces) {
        // The letter before it is kerned as before a space.
        enter(' ')
        before = ''
        lead += tabRoom(low + lead + gaps * spread)
        if (hasGap(space)) gaps++
        continue
      }
      if (space < ' ') space = ' '
      const again = space === ' ' && before === space
      enter(space)
      // With word spacing, each word has a box of its own. That begins with its space, not the spacing.
      if (wordSpacing && space === ' ' && !again) {
        lead = gaps = 0
        open = true
      } else if (isSpace(space)) lead += wordSpacing
      lead += width(space) + letterSpacing
      if (hasGap(space)) gaps++
    }
    end = endOffset
    seen = index + 1
    const own = width(text)
    const joined = !!own && !!room && enter(text)
    if (fresh) {
      // The box of a text that begins with spaces begins with them.
      if (fresh.left > left - 0.1) lead = gaps = 0
      if (s[36]) spread = spreadOf(fresh, startOffset, index)
    }
    // A gap before the first letter of an element lies in the box of that letter.
    const inside = fresh && !open ? 1 : 0
    const gap = hasGap(text)
    if (!own || !room) {
      before = run = ''
      // A soft hyphen has half the box of the letter before, up to the hyphen that ends a line.
      const place = line === undefined ? left : (low + high) / 2
      const hyphen = left + room - place
      return { left: place, top, bottom, width: room && hyphen > 1.03 ? hyphen : 0, height }
    }
    if (gap) gaps -= inside
    lead += gaps * spread
    low += lead
    high += lead
    lead = 0
    gaps = gap ? 1 + inside : 0
    // It stands in the first pixel of its box. The letters of a ligature share its box, each the
    // same part, and the last one ends with it. Signs without a width can have a part, too.
    const after = data[endOffset]
    const shared = !!after && !visible(after)
    const slack = joined && !letterSpacing && high - low < 0.1 ? own / 4 : 0
    const ends = shared || Math.abs(left + room - low - own - 0.5) < 0.6
    const first = left - 0.03 - (ends ? 1.3 * slack : slack)
    const final = left + 1.03 + (ends ? 4 * slack : slack)
    if (low > final || high < first) {
      low = left
      high = left + 1
    } else {
      low = Math.max(low, first)
      high = Math.min(high, final)
    }
    const place = (low + high) / 2
    const full = own + letterSpacing
    low += full
    high += full
    // A gap after the letter belongs to its box, and so does the kerning with a space.
    const wide =
      (gap && box ? Math.min(full + gaps * spread, box.right - place) : full) +
      (after === ' ' ? kerning(text, after) : 0)
    const whole = joined || shared || Math.abs(room - wide - 1) < 1.03
    // Tight spacing can leave a letter no width of its own, though it has a box.
    return { left: place, top, bottom, width: whole && wide > 0 ? wide : room, height }
  }
}

/** @internal */
export function runSlowRangeTextNode(
  s: RangeSnapCtx,
  inline: InlineStyle,
  textNode: Text,
  parent: HTMLElement | null,
  textData: string,
  shown: readonly string[] | undefined,
  runStart: number,
): void {
  const [
    options,
    snapEpoch,
    rootLeft,
    rootTop,
    rootBottom,
    invScale,
    cacheRangeRuns,
    ,
    ,
    measuresKerning,
    measuresBaselines,
    ,
    ,
    range,
    glyphs,
    ,
    ,
    ,
    ,
    ,
    ,
    grid,
    ,
    ,
    me,
    st,
    ,
    ,
    ,
    blockIndex,
    blockStyle,
    ,
    relBlockRect,
    clip,
  ] = s
  const [
    ,
    font,
    keys,
    asciiKeys,
    asciiEpoch,
    fontSize,
    layoutFont,
    widths,
    asciiWidths,
    ,
    letterSpacing,
    ,
    space,
    ,
    ,
    color,
    z,
  ] = inline
  const cjk = options.cjkLineBreaking !== false && !inline[21]
  const pixelSnap = options.pixelSnap
  let utf16Offset = 0
  let clusterIndex = 0
  let boxHeight = 0
  const widthOf = (text: string): number => me[2](layoutFont, widths, asciiWidths, text)
  let kernPrevChar = ''
  let kernPrevWidth = 0
  let kernPrevEnd = 0
  let hit: CachedWidthRun | undefined
  let synced = false
  let syncSource: Float64Array | undefined
  let syncDelta = 0
  let prevRects: Float64Array | undefined
  let prevDelta = 0
  let suffixStart = Infinity
  // The lowest edge of all lines up to the last one whose box changed. Text below it comes after
  // them, also in CSS columns. In vertical text hardly any does, so most letters are read again.
  // A float that changes in the same frame can break any line elsewhere.
  let changedEnd = -Infinity
  const shape = shapesClusters(options)
  let styleKey: string | undefined
  let prevHit: CachedWidthRun | undefined
  // The closest language can change without any style, text or box change.
  const element = parent ?? s[28]
  const language = languageOf(element)
  if (s[26]) s[31] = language
  if (inline[18].endsWith('rtl') || HAS_RTL.test(textData)) s[56] = true
  const requestFont = glyphFontResolver(font, language)

  // The width of `text` as the page has it. Settings that a canvas takes from its element need a
  // canvas with one: they can join other letters, or move them.
  const pageWidth = (text: string): number => {
    const canvasFont = formatCanvasFont(font, font.size)
    const own = { ...requestFont(text), canvasFont, opticalSize: 0 }
    if (!hasSettings(own)) return me[1](layoutFont, text)
    const id = `${own.key}\u0000${text}`
    let width = widths.get(id)
    if (width === undefined) {
      width = measureWidth(element.ownerDocument, own, text)
      cappedSet(widths, MAX_WIDTHS_PER_FONT, id, width)
    }
    return width
  }

  // Direction and spacing of the node's shaped clusters, read once it has one.
  let shaping: TextShaping | undefined
  // Repeated non-ASCII glyphs share a key within this node. Bound work on
  // nonrepeating text. ASCII has a shared, epoch-indexed table already.
  let nodeKeys: Map<string, string> | undefined
  // The boxes of a few letters are read as fast as they are checked.
  if (cacheRangeRuns && !shown && textData.trim().length > 3) {
    styleKey = `${relBlockRect[2]}|${blockStyleKey(blockStyle)}|${inline[18]}|${language}${shape ? '' : '|1'}`
    prevHit = cachedTextRuns.get(textNode)
    if (prevHit?.[0] === styleKey && prevHit[1] === textData) hit = prevHit
  }
  const emojiText = hit?.[5] ?? isEmojiCandidate(textData)
  const clusters = hit?.[4] ?? glyphClusters(textData, shape)
  const rawString = typeof clusters === 'string'
  let lines: ArrayLike<DOMRect> | undefined
  if (styleKey !== undefined) {
    // An edit elsewhere on a line can move the rest of it, so the cached glyph boxes count only
    // while every line box of this text, kept after them, is where it was.
    lines = []
    let firstWidth = -1
    if (typeof range.getClientRects === 'function') {
      range.selectNodeContents(textNode)
      lines = range.getClientRects()
      // A ligature with the text before can hide the first letter and leave the line as it is.
      if (s[41] && /^[bfh-l]/.test(textData)) {
        range.setEnd(textNode, 1)
        firstWidth = range.getBoundingClientRect().width
      }
    }
    const size = (textData.length + lines.length) * 5
    synced = hit?.[2].length === size && lines.length > 0
    if (!hit) {
      if (
        prevHit?.[0] === styleKey &&
        typeof prevHit[4] === 'string' &&
        rawString &&
        prevHit[3] &&
        !s[36] &&
        !textNode.nextSibling &&
        (parent === s[28] || (parent !== null && !parent.nextSibling))
      ) {
        const prevText = prevHit[1]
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
        // In right-to-left text a letter can stay where it was while those behind it move.
        if (tail > 2 && !s[35] && !(s[56] ||= HAS_RTL.test(prevText))) {
          suffixStart = nB - tail
          prevRects = prevHit[2]
          prevDelta = nA - nB
        }
      }
      cachedTextRuns.set(
        textNode,
        (hit = [styleKey, textData, EMPTY_F64, false, clusters, emojiText]),
      )
    }
    if (hit[2].length !== size) hit[2] = new Float64Array(size)
    syncSource = hit[2]
    // From a line to the one that is as far from the end in the earlier capture.
    const toOld = (prevRects?.length ?? 0) - size
    let end = -Infinity
    for (let i = 0; i < lines.length; i++) {
      const box = lines[i]!
      const at = (textData.length + i) * 5
      const left = box.left - rootLeft
      const top = box.top - rootTop
      end = Math.max(top + box.height, end)
      if (prevRects && !sameRect(prevRects, at + toOld, left, top, box.width, box.height)) {
        changedEnd = end
      }
      synced &&=
        syncSource[at + 2] === firstWidth &&
        sameRect(syncSource, at, left, top, box.width, box.height)
      writeBox5(syncSource, at, left, top, firstWidth, box.width, box.height)
    }
    // No match until every box that moved is read again.
    hit[0] = ''
  }
  const rects = hit?.[2]
  let bmp = rawString
  const clusterArr = rawString ? null : (clusters as readonly string[])
  const totalItems = rawString ? textData.length : clusterArr!.length
  let pos = 0
  let ci = -1
  // Text that can run in both directions. Without a layout, as in jsdom, letters have no boxes.
  const bidi = (s[35] || s[56]) && typeof range.getClientRects === 'function'
  // Safari gives whole pixels for letters. In a scaled element a canvas measures other widths.
  const rounded =
    measuresKerning &&
    !bidi &&
    !blockStyle[14] &&
    !inline[17]?.fullWidth &&
    'GestureEvent' in globalThis &&
    Math.abs((s[28] as HTMLElement).offsetWidth - relBlockRect[2]) < 1
  let readLetter: ReturnType<typeof createLetterReader> | undefined
  if (rounded && !synced) {
    if (!lines) {
      range.selectNodeContents(textNode)
      lines = range.getClientRects()
    }
    readLetter = createLetterReader(s, inline, textNode, shown, shape, lines)
  }
  /** The width of the text without the signs that have none inside a ligature. */
  const roomOf = (text: string): number => pageWidth(visible(text))
  const skipSpace = (nextOff: number, after: boolean, code: number): void => {
    if (code === 10 && (inline[13] || inline[14])) s[39] = true
    if (!s[38] || inline[13]) s[38] += space
    if (after) s[37] = true
    s[41] = false
    s[43] = kernPrevChar = ''
    utf16Offset = nextOff
  }
  while (pos < totalItems) {
    ci++
    let cluster: string
    let step: number
    let asciiCode = -1
    if (rawString) {
      const c0 = textData.charCodeAt(pos)
      if (!shown && (c0 === 32 || (c0 >= 9 && c0 <= 13))) {
        pos++
        skipSpace(utf16Offset + 1, true, c0)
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
          skipSpace(nextOffset, sc !== 160, sc)
        } else {
          s[41] = false
          s[43] = kernPrevChar = ''
          utf16Offset = nextOffset
        }
        continue
      }
      if (!share) {
        kernPrevChar = ''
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
        writeBox5(rects, boxOff, rLeft, rTop, rBottom, bWidth, bHeight)
      }
    } else {
      range.setEnd(textNode, nextOffset)
      range.setStart(textNode, utf16Offset)
      // Where the direction changes, Safari can add an empty box at the end of the text before.
      const boxes = bidi ? range.getClientRects() : undefined
      let d: LetterBox =
        boxes?.[0] ??
        (readLetter ? readLetter(share, clusterIndex - 1) : range.getBoundingClientRect())
      const other = boxes?.[1]
      if (other?.width) d = d.width ? range.getBoundingClientRect() : other
      bLeft = d.left
      bTop = d.top
      bBottom = d.bottom
      bWidth = d.width
      bHeight = d.height
      if (rects) {
        const rLeft = bLeft - rootLeft
        const rTop = bTop - rootTop
        const rBottom = bBottom - rootTop
        writeBox5(rects, boxOff, rLeft, rTop, rBottom, bWidth, bHeight)
        if (prevRects && pos - 1 > suffixStart + 1 && ci === pos - 1) {
          // From here on nothing moved: the lines end where they did, and none is justified.
          if (
            rTop >= changedEnd &&
            sameRect(prevRects, (ci + prevDelta) * 5, rLeft, rTop, bWidth, bHeight)
          ) {
            synced = true
            syncSource = prevRects
            syncDelta = prevDelta
          }
        }
      }
    }
    utf16Offset = nextOffset
    if (measuresBaselines && !rounded && (!grid[0] || grid[1])) s[54](bLeft, bWidth)
    // After other punctuation, as in 。「, a browser trims the empty half of an opening bracket, and
    // may spread the line then. In vertical text, `palt` trims the one that a canvas draws instead.
    let trimmed = 0
    if (asciiCode < 0 && measuresKerning && /^[\p{Ps}\p{Pi}]$/u.test(share)) {
      const vertical = blockStyle[14]
      const plain = me[1](layoutFont, share)
      const whole = pageWidth(share)
      const least = plain * 0.87
      // One that a canvas draws narrow too was cut by a font setting, or is a kerned quote.
      if ((vertical ? bHeight : bWidth) - letterSpacing < least) {
        if (whole > font.size * 0.8) trimmed = whole / 2
      } else if (vertical && whole < least) trimmed = whole - plain
      if (vertical) {
        bTop -= trimmed
        bHeight += trimmed
      } else {
        bLeft -= trimmed
        bWidth += trimmed
      }
    }
    const parts = !shown || share === cluster ? undefined : me[4](share, bLeft, bWidth, font)
    const partLen = parts ? parts.length : 1
    for (let part = 0; part < partLen; part++) {
      const box = parts?.[part]
      let pLeft = box ? box[0] : bLeft
      const pTop = bTop
      const pBottom = bBottom
      let pWidth = box ? box[1] : bWidth
      const pHeight = bHeight
      const character = box ? box[2] : share
      const partAscii = parts || shown ? -1 : asciiCode
      const pRight = pLeft + pWidth
      // The first of the letters whose boxes touch and are as wide as this one. Empty ones do not count.
      if (pWidth && !(Math.abs(pRight - s[57]!) < 0.05)) s[58] = glyphs.length
      s[57] = pWidth ? pRight + pWidth : s[57]!
      // Browsers give each letter of a ligature the same part of its box, and Chromium gives none to
      // the letters in later elements. Put them all where a canvas has them, so that each keeps its
      // own glyph, style and sequence.
      if (
        !letterSpacing &&
        /[bfh-lt]$/.test(character) &&
        (measuresKerning ? Math.abs(pWidth - widthOf(character)) > 0.1 : !pWidth && !s[35])
      ) {
        const letters = [character]
        for (let k = glyphs.length; k-- > (s[58] ?? 0);) {
          const first = glyphs[k]!
          const left = rootLeft + first.originX / invScale
          const width = pRight - left
          letters.unshift(pieceOf(first.glyphKey)[0])
          if (
            first.lineBottom !== (rootBottom - pBottom) * invScale ||
            first.fontSize !== fontSize ||
            /[^f]/.test(visible(letters[0]!))
          )
            break
          // For a letter without a box, a later element can hold one more.
          const later = (pWidth ? [''] : ['', 'i', 'l']).find(
            (next) =>
              Math.abs(
                (measuresKerning ? roomOf(letters.join('') + next) : first.advance / invScale) /
                  width -
                  1,
              ) < 0.01,
          )
          if (later == null) continue
          // The advances of the nodes before depend on this one. Keep their
          // word measurements, but don't cache the patched glyph slices.
          while ((s[22].at(-1)?.[1][6] ?? 0) > k) s[22].pop()
          let end = pRight
          for (let n = letters.length; n--;) {
            const place =
              left +
              // In some fonts for code, a ligature is as wide as one letter: each has the same part.
              (!measuresKerning || width - roomOf(character) < 0.04
                ? (width * n) / letters.length
                : width - roomOf(letters.slice(n).join('') + later))
            const glyph = glyphs[k + n]
            const advance = (end - place) * invScale
            if (glyph) {
              glyphs[k + n] = {
                ...glyph,
                originX: (place - rootLeft) * invScale,
                advance,
                decorationWidth: advance,
              }
            } else {
              pLeft = place
              pWidth = pRight - place
            }
            end = place
          }
          kernPrevChar = ''
        }
      }
      if (pWidth <= 0 || pHeight <= 0) {
        const previous = glyphs[glyphs.length - 1]
        if (character === '\u200b') s[43] = character
        if (!s[41] || !previous || blockStyle[14] || !/^\p{M}/u.test(character)) continue
        const key = s[55](font, keys, character, asciiKeys)
        const sequence = st[3](s[42])
        if (pixelSnap) s[16][glyphs.length] = s[16][glyphs.length - 1]!
        const g = makeRangeGlyph(
          key,
          fontSize,
          previous.originX + previous.advance,
          previous.lineBottom,
          0,
          blockIndex,
          'none',
          clip,
          color,
          sequence,
          z,
          undefined as unknown as number,
        )
        if (s[35] && options.rtlReflow !== false) g.decorationWidth = 0
        glyphs.push(g)
        continue
      }

      expandBounds(s, pLeft, pRight, pTop, pBottom)

      const cachedKey =
        partAscii >= 0 && asciiEpoch?.[partAscii] === snapEpoch ? asciiKeys[partAscii] : undefined
      // A shaped cluster is drawn whole, as the browser shapes it in its own context.
      const shaped = shape && partAscii < 0 && isShapedCluster(character)
      if (blockStyle[14]) {
        const turn = verticalTurn(blockStyle[14], character)
        const vShown = turn ? character : verticalForm(character)
        const vKey = s[55](
          requestFont(character),
          keys,
          vShown,
          undefined,
          shaped ? (shaping ??= clusterShaping(element, inline, language)) : undefined,
          turn || undefined,
        )
        const [ascent, descent, advance] = s[40]?.(layoutFont, font.size, vShown) ?? [
          font.size * 0.8,
          font.size * 0.2,
          font.size,
        ]
        const center = pLeft + pWidth / 2
        const penX = turn ? center + ((descent - ascent) * turn) / 180 : center - advance / 2
        // An upright letter stands in the middle of its box, before the letter spacing. One with a
        // vertical form keeps to the top of its em, also where its box is cut to half of that.
        const room = Math.max(pHeight - letterSpacing, vShown === character ? 0 : font.size)
        const penY =
          turn === 90 ? pTop : turn ? pTop + pHeight : pTop + (room + ascent - descent) / 2
        const lineKey = Math.round(center * 4)
        const column = glyphs[glyphs.length - 1]?.block === blockIndex && s[42] === lineKey
        if (pixelSnap) s[16][glyphs.length] = s[17].push(pTop) - 1
        glyphs.push(
          makeRangeGlyph(
            vKey,
            fontSize,
            (penX - rootLeft) * invScale,
            (rootBottom - penY) * invScale,
            pWidth * invScale,
            blockIndex,
            column ? 'none' : 'soft',
            clip,
            color,
            st[3](lineKey),
            z,
            0,
          ),
        )
        s[42] = lineKey
        kernPrevChar = ''
        s[41] = true
        continue
      }
      let drawn = character
      const pair = bidi && !options.reshape ? MIRRORED.indexOf(character) : -1
      if (pair >= 0) {
        // Empty ranges give the caret before and after a letter: at its right and its left edge if it
        // runs to the left, or up to a pixel beside it in WebKit. A caret at neither edge belongs to
        // the letter beside it, which can stand elsewhere, even on the line above. If none tells,
        // the direction of the element does.
        let votes = inline[18].endsWith('rtl') ? 0.5 : -0.5
        for (let after = 0; after < 2; after++) {
          range.setStart(textNode, nextOffset - 1 + after)
          range.collapse(true)
          for (const caret of range.getClientRects()) {
            const x = caret.left - pLeft - pWidth / 2
            if (
              Math.abs(caret.top - pTop) < pHeight / 2 &&
              Math.abs(Math.abs(x) - pWidth / 2) < Math.min(pWidth / 2.1, 1.01)
            )
              votes += x > 0 === !after ? 1 : -1
          }
        }
        if (votes > 0) drawn = MIRRORED[pair ^ 1]!
      }
      const cache =
        partAscii < 0 && (nodeKeys ??= new Map<string, string>()).size < 64 ? nodeKeys : undefined
      let key = drawn === character ? cachedKey : undefined
      key ??= cache?.get(drawn)
      if (key === undefined) {
        key = s[55](
          requestFont(drawn),
          keys,
          drawn,
          asciiKeys,
          shaped ? (shaping ??= clusterShaping(element, inline, language)) : undefined,
        )
        cache?.set(drawn, key)
      }
      const previous = glyphs[glyphs.length - 1]
      const sameBlock = previous?.block === blockIndex
      const emoji = partAscii < 0 && emojiText && isEmojiCandidate(character)
      const sharesLine = sharesPrevLine(s, pTop, pBottom, pHeight, sameBlock)
      const sameEmojiLine =
        sharesLine && (emoji || s[48]) && !s[39] && previous!.fontSize === fontSize
      const lineKey = sameEmojiLine ? s[42] : Math.round(pTop * 4)
      const sequence = st[3](lineKey)

      // An emoji's own box can reach below its line; that of the letter after it does not.
      const lineBottom =
        sameEmojiLine && emoji ? previous!.lineBottom : (rootBottom - pBottom) * invScale
      const measured = measuresKerning && !parts && !emoji && !shaped
      const charWidth = measured ? widthOf(character) : 0
      if (measured && kernPrevChar && previous!.lineBottom === lineBottom) {
        const shownKern = pLeft - kernPrevEnd
        if (Math.abs(shownKern) > 0.02) {
          const pair = widthOf(kernPrevChar + character) - kernPrevWidth - charWidth
          if (
            // Keep the browser's midpoint caret when a ligature absorbs the first letter.
            kernPrevWidth + pair > 0.04 &&
            Math.abs(shownKern - pair / 2) <= Math.min(0.25, Math.abs(pair) / 4)
          ) {
            pLeft += pair - shownKern
            pWidth -= pair - shownKern
          }
        }
      }
      const originX = (pLeft - rootLeft) * invScale
      // The line under a word has no holes, whatever the letters have between them.
      if (
        rounded &&
        glyphs.length > runStart &&
        previous!.decorationWidth &&
        previous!.lineBottom === lineBottom &&
        !s[37]
      ) {
        previous!.decorationWidth = originX - previous!.originX
      }
      boxHeight ||= pHeight
      if (pixelSnap) {
        const lt = s[17]
        s[16][glyphs.length] = sharesLine
          ? ((lt[lt.length - 1] = Math.min(lt[lt.length - 1]!, pTop)), lt.length - 1)
          : lt.push(pTop) - 1
      }
      s[44] = true
      s[45] = pTop
      s[46] = pBottom
      s[47] = pHeight
      s[48] = emoji
      const isCjkSoft = cjk && canBreakCjk(s[43], character)
      const lone = measured ? charWidth + letterSpacing : pWidth
      pushRangeGlyph(
        s,
        key,
        inline,
        originX,
        lineBottom,
        (Math.abs(lone - pWidth) < 0.04 ? lone : pWidth) * invScale,
        sequence,
        s[37],
        s[38],
        s[39],
        isCjkSoft,
      )
      if (trimmed && isCjkSoft) glyphs[glyphs.length - 1]!.gapBefore = -trimmed * invScale
      s[38] = 0
      s[39] = false
      // Letters that stand exactly where the page paints them have their whole kerning.
      kernPrevChar = measured && !rounded ? character : ''
      kernPrevWidth = charWidth
      kernPrevEnd = pLeft + charWidth + letterSpacing
      s[37] = false
      if (cjk) s[43] = character
      s[42] = lineKey
      s[41] = true
    }
  }
  if (hit) {
    hit[0] = styleKey!
    hit[3] = bmp
  }
  if (measuresBaselines && boxHeight > 0) pushTextRun(s, font, runStart, boxHeight)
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
    readonly textShaping?: 'auto' | 'none'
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
  const wantPre = options.layoutEngine === 'pretext'
  const wantShape = options.textShaping === 'browser'
  const wantSvg = !!options.svg
  const wantCss = options.outline === 'css' || options.dropShadow === 'css'
  if (wantSvg || wantShape || wantPre || wantCss) {
    const immutable = isImmutableCapture()
    return Promise.all([
      wantPre ? import('./pretextLayout.js') : undefined,
      wantShape ? import('./browserShaping.js') : undefined,
      wantSvg ? import('./svgCapture.js') : undefined,
      wantCss ? import('./cssEffects.js') : undefined,
    ]).then(([pretext, shaping, svg, cssEffects]) =>
      (immutable ? withImmutableCapture : (f: () => DomLayoutSnapshot) => f())(() => {
        if (svg && pretext) throw new RangeError('svg requires the Range layout engine')
        svg?.resolveSvgOptions(options.svg!)
        shaping?.validateBrowserShaping(options)
        return collectDomSnapshotSync(root, options, pretext, shaping, svg, cssEffects)
      }),
    )
  }
  return collectDomSnapshotSync(root, options)
}

/** @internal */
export const fontRequestKey = (font: FontStyleSnapshot, textBackend: string | undefined): string =>
  textBackend === 'windfoil' && font.opticalSizing === 'auto'
    ? `${font.key}|${font.size}`
    : font.key

/** @internal */
export function computeBlockLayout(
  glyphs: readonly GlyphLayout[],
  blockStart: number,
  blockLeft: number,
  blockWidth: number,
  layoutClip: readonly [number, number, number, number],
  lineHeightRaw: string,
  pixelsPerUnit: number,
  invScale: number,
  rtl: boolean,
  align: TextAlign,
  lastAlign: TextAlign,
  rtlReflowOption: boolean,
  blockStyle?: BlockStyle,
): TextBlockLayout {
  if (glyphs.length <= blockStart) return EMPTY_BLOCK
  let first = glyphs[blockStart]!.lineBottom
  const firstSize = glyphs[blockStart]!.fontSize * pixelsPerUnit
  const cssPitch =
    blockStyle?.[12] === firstSize
      ? blockStyle[13]!
      : parsePx(lineHeightRaw, firstSize * 1.2, firstSize) * invScale
  // The smallest step from one line to the next. Less than half a line is a superscript or the
  // like, and a forced break may part paragraphs.
  let line = first
  let pitch = Infinity
  let under = Infinity
  for (let index = blockStart + 1; index < glyphs.length; index++) {
    const { lineBottom, breakBefore, originX, fontSize } = glyphs[index]!
    const step = line - lineBottom
    if (Math.abs(step) * 2 > cssPitch) {
      if (lineBottom > first) first = lineBottom
      // Larger text that goes on beside a mark raised by more than that is still on its line.
      const mark = glyphs[index - 1]!
      const back =
        Math.abs(under - lineBottom) * 2 > cssPitch &&
        (mark.fontSize >= fontSize || rtl === originX > mark.originX)
      if (step > 0 && back && (breakBefore !== 'hard' || step < cssPitch * 1.5)) {
        pitch = Math.min(pitch, step)
      }
      under = line
      line = lineBottom
    }
  }
  if (blockStyle && blockStyle[12] !== firstSize) {
    blockStyle[12] = firstSize
    blockStyle[13] = cssPitch
  }
  if (blockStyle?.[14]) {
    // Columns stay where they were captured.
    return {
      left: blockLeft,
      firstBaseline: first,
      linePitch: 0,
      width: blockWidth,
      clip: layoutClip,
      vertical: true,
    }
  }
  const rtlReflow = rtlReflowOption && rtl
  const natural = rtlReflow ? 'right' : 'left'
  const out = {
    left: blockLeft,
    firstBaseline: first,
    linePitch: pitch < Infinity ? pitch : cssPitch,
    width: blockWidth,
    clip: layoutClip,
  } as TextBlockLayout & {
    direction?: 'rtl'
    textAlign?: TextAlign
    textAlignLast?: TextAlign
  }
  if (rtlReflow) out.direction = 'rtl'
  if (lastAlign !== (align === 'justify' ? natural : align)) {
    out.textAlign = align
    out.textAlignLast = lastAlign
  } else if (align !== natural) {
    out.textAlign = align
  }
  return out
}

/** @internal */
export type MeasureEnv = [
  p: () => MetricsContext | null,
  m: (cssFont: string, text: string) => number,
  w: (
    cssFont: string,
    widths: Map<string, number>,
    asciiWidths: Float64Array,
    text: string,
  ) => number,
  a: (
    cssFont: string,
    widths: Map<string, number>,
    pairWidths: Map<number, number>,
    text: string,
    i: number,
  ) => number,
  x: (
    share: string,
    bLeft: number,
    bWidth: number,
    font: FontStyleSnapshot,
  ) => (readonly [number, number, string])[] | undefined,
  f: (probe: MetricsContext | null | undefined) => void,
  nw: () => boolean,
]
let sharedNativeMeasureEnv: MeasureEnv | undefined
let sharedNativeView: Window | undefined

/** @internal */
export function createMeasureEnv(
  document: Document,
  view: Window,
  nativeBrowser: boolean,
  nativeCanvas: boolean,
): MeasureEnv {
  if (nativeBrowser && nativeCanvas && sharedNativeMeasureEnv && sharedNativeView === view) {
    return sharedNativeMeasureEnv
  }
  let ownContext: OffscreenCanvasRenderingContext2D | null | undefined
  let fontProbe: MetricsContext | null | undefined
  let cachedNw: boolean | undefined
  const ensureContext = (): OffscreenCanvasRenderingContext2D | null => {
    let ctx = nativeBrowser ? sharedKerningContext : ownContext
    if (ctx === undefined) {
      ctx = new (view as Window & { OffscreenCanvas: typeof OffscreenCanvas }).OffscreenCanvas(
        1,
        1,
      ).getContext('2d', { willReadFrequently: true })
      if (ctx) ctx.letterSpacing = '0px'
      if (nativeBrowser) sharedKerningContext = ctx
      else ownContext = ctx
    }
    return ctx
  }
  const ensureFontProbe = (): MetricsContext | null =>
    (nativeCanvas ? ensureContext() : null) ??
    (fontProbe ??= document.createElement('canvas').getContext('2d'))
  const measureCanvasWidth = (cssFont: string, text: string): number => {
    const ctx = ensureContext()
    if (!ctx) return 0
    if (ctx !== kerningOwner || cssFont !== kerningFont) setMeasuredFont(ctx, cssFont)
    return ctx.measureText(text).width
  }
  const cachedWidth = (cssFont: string, widths: Map<string, number>, text: string): number => {
    let width = widths.get(text)
    if (width === undefined) {
      width = measureCanvasWidth(cssFont, text)
      cappedSet(widths, MAX_WIDTHS_PER_FONT, text, width)
    }
    return width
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
    return cachedWidth(cssFont, widths, text)
  }
  const env: MeasureEnv = [
    ensureFontProbe,
    measureCanvasWidth,
    canvasWidth,
    (cssFont, widths, pairWidths, text, i) => {
      if (i < 0) return cachedWidth(cssFont, widths, text)
      const c0 = text.charCodeAt(i - 1)
      const c1 = text.charCodeAt(i)
      if (c0 < 128 && c1 < 128) {
        const k = (c0 << 7) | c1
        let w = pairWidths.get(k)
        if (w === undefined) {
          pairWidths.set(k, (w = measureCanvasWidth(cssFont, SINGLE_CHAR[c0]! + SINGLE_CHAR[c1]!)))
        }
        return w
      }
      return cachedWidth(cssFont, widths, text.slice(i - 1, i + 1))
    },
    (share, bLeft, bWidth, font) =>
      measureExpansionBoxes(
        share,
        bLeft,
        bWidth,
        font,
        share.length > 1 ? ensureFontProbe() : null,
      ),
    (probe: MetricsContext | null | undefined) => {
      fontProbe = probe
    },
    () =>
      (cachedNw ??=
        nativeBrowser &&
        nativeCanvas &&
        isNativeFn((ensureContext() as { measureText?: unknown } | null)?.measureText)),
  ]
  if (nativeBrowser && nativeCanvas) {
    sharedNativeMeasureEnv = env
    sharedNativeView = view
  }
  return env
}

let sharedSeqBusy = false
let sharedSeqTracker: ReturnType<typeof createSequenceTracker> | undefined

/** @internal */
export function createSequenceTracker() {
  const sequences = new Map<number, number>()
  let hasLastSeq = false
  let lastSeqKey = 0
  let lastSeqNext = 0
  return [
    sequences,
    () => {
      sequences.clear()
      hasLastSeq = false
    },
    (lineKey: number): number =>
      hasLastSeq && lineKey === lastSeqKey ? lastSeqNext : (sequences.get(lineKey) ?? 0),
    (lineKey: number, count = 1): number => {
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
    },
  ] as const
}

/** @internal */
export function createRangeForRead(
  document: Document,
  nativeBrowser: boolean,
): readonly [Range, boolean] {
  const native = nativeBrowser && isNativeFn((document as { createRange: object }).createRange)
  let range = native ? sharedRanges.get(document) : undefined
  if (!range) {
    range = document.createRange()
    if (native) sharedRanges.set(document, range)
  }
  return [range, native]
}

/** @internal */
export function getSharedReqEntry(
  cache: Map<string, SharedReqEntry>,
  font: FontStyleSnapshot,
  backend: DomSdfOptions['textBackend'],
): SharedReqEntry {
  const prefix = fontRequestKey(font, backend)
  const cacheKey = `${prefix}\u0000${font.canvasFont}\u0000${font.size}`
  let entry = cache.get(cacheKey)
  if (!entry) {
    entry = [
      prefix,
      new Array<GlyphRequest | undefined>(128),
      new Map(),
      new Array<string | undefined>(128),
      new Int32Array(128),
    ]
    cache.set(cacheKey, entry)
  }
  return entry
}

/** @internal Shaping state a shaped cluster is drawn with. */
export type TextShaping = NonNullable<GlyphRequest['shaping']>

const variantId = (ch: string, shaping?: TextShaping, rotation?: 90 | -90): string =>
  `${rotation ? `\u0002${rotation}` : ''}${shaping ? `\u0001${shaping.direction}\u0001${shaping.language}\u0001${shaping.letterSpacing}\u0001${shaping.wordSpacing}` : ''}\u0001${ch}`

/**
 * @internal Request key of a cluster the browser shapes or a glyph turned sideways, distinct
 * per shaping state and turn.
 */
export const shapedRequestKey = (
  prefix: string,
  ch: string,
  shaping?: TextShaping,
  rotation?: 90 | -90,
): string => `${prefix}\u0000${variantId(ch, shaping, rotation)}`

/** @internal */
export function resolveSharedReq(
  shared: SharedReqEntry,
  font: FontStyleSnapshot,
  snapEpoch: number,
  ch: string,
  reqOut: Map<string, GlyphRequest> | GlyphRequest[],
  shaping?: TextShaping,
  rotation?: 90 | -90,
): string {
  const shaped = !!(shaping ?? rotation)
  const code = !shaped && ch.length === 1 ? ch.charCodeAt(0) : -1
  const ascii = code >= 0 && code < 128
  const mapKey = shaped ? variantId(ch, shaping, rotation) : ch
  let entry = ascii ? undefined : shared[2].get(mapKey)
  let req = ascii ? shared[1][code] : entry?.[0]
  if (!req) {
    const key = `${shared[0]}\u0000${mapKey}`
    req = { key, character: ch, font }
    if (shaping) (req as { shaping?: TextShaping }).shaping = shaping
    if (rotation) (req as { rotation?: 90 | -90 }).rotation = rotation
    if (ascii) {
      shared[1][code] = req
      shared[3][code] = key
    } else {
      shared[2].set(mapKey, (entry = [req, -1]))
    }
  }
  const hit = ascii ? shared[4][code] === snapEpoch : entry![1] === snapEpoch
  if (!hit) {
    if (ascii) shared[4][code] = snapEpoch
    else entry![1] = snapEpoch
    if (Array.isArray(reqOut)) reqOut.push(req)
    else if (!reqOut.has(req.key)) reqOut.set(req.key, req)
  }
  return req.key
}

/** @internal */
export const localizedFont = (
  font: FontStyleSnapshot,
  language: string | undefined,
): FontStyleSnapshot =>
  language && !font.language ? { ...font, key: `${font.key}|lang=${language}`, language } : font

/**
 * The Latin face of a system stack can have optical sizes even when its fallback faces for
 * East, South and Southeast Asian scripts and emoji do not.
 */
const hasOneCut = (character: string): boolean =>
  // A single ASCII character is the most common one, and never shared. Keycap emoji start with one.
  (character > '\x7f' || character.length > 1) &&
  (CJK_GLYPH.test(character) ||
    /[\u0900-\u109f\u1100-\u11ff\u1780-\u17ff]/.test(character) ||
    isEmojiGrapheme(character))

/** @internal A batch reserving Latin letters still needs the original optical sizes. */
export const sourceFonts = new WeakMap<FontStyleSnapshot, FontStyleSnapshot>()

/** The shared font of each font with optical sizes. Letters ask for it one by one. */
const fallbackFonts = new WeakMap<FontStyleSnapshot, FontStyleSnapshot>()

function fallbackFont(font: FontStyleSnapshot): FontStyleSnapshot {
  if (!font.opticalSize) return font
  let shared = fallbackFonts.get(font)
  if (!shared) {
    // Remove only the final size, before any language tag. A weight can start with the same digits.
    const key = font.key.replace(/\|\d+(\|lang=[^|]*)?$/, '$1')
    shared = { ...font, key, opticalSize: 0 }
    fallbackFonts.set(font, shared)
    sourceFonts.set(shared, font)
  }
  return shared
}

/** The font a letter shares with the other sizes of a text, where its face has one cut for all. */
const sharedFont = (font: FontStyleSnapshot, character: string): FontStyleSnapshot =>
  font.opticalSize && hasOneCut(character) ? fallbackFont(font) : font

/**
 * @internal Keep CJK language variants distinct. Cache one fallback per script group so a run of
 * glyphs needs no per-letter font objects. A batch can supply a separate Latin language.
 */
export function glyphFontResolver(font: FontStyleSnapshot, language: string, latin = font) {
  let localized: FontStyleSnapshot | undefined
  let plain: FontStyleSnapshot | undefined
  return (character: string): FontStyleSnapshot =>
    (language || font.opticalSize) && CJK_GLYPH.test(character)
      ? (localized ??= fallbackFont(localizedFont(font, language)))
      : latin.opticalSize && hasOneCut(character)
        ? (plain ??= fallbackFont(latin))
        : latin
}

/** @internal */
export const languageOf = (element: Element): string =>
  element.closest('[lang]')?.getAttribute('lang') ?? ''

/**
 * @internal The language of `element` where `family` has a generic font, for Latin letters too.
 * The bake canvas knows no page, so the page's own language counts as well. Common Western
 * languages share the default fonts: none, but for the monospace font that Safari has for them.
 */
export const familyLanguage = (family: string, element: Element): string | undefined =>
  GENERIC_FAMILY.test(family)
    ? languageOf(element).replace(
        /^(e[ns]|fr|de|it|pt|nl)\b.*/i,
        family.includes('mono') ? 'en' : '',
      )
    : undefined

const readFontVariant = (style: CSSStyleDeclaration): string =>
  style.fontVariant ||
  // The shorthand is empty where `font-variant-ligatures: none` meets another value.
  [style.fontVariantLigatures, style.fontVariantCaps, style.fontVariantNumeric]
    .filter((value) => value && value !== 'normal')
    .join(' ') ||
  'normal'

/**
 * The font features of a style. In vertical text, those that place or turn its letters, as "vpal"
 * and "vert", are left out: the boxes of the page do that, and a canvas would do it once more.
 */
const readFeatures = (style: CSSStyleDeclaration): string => {
  const features = style.fontFeatureSettings || 'normal'
  return features.includes('"v') && verticalMode(style.writingMode)
    ? features
        .split(',')
        .filter((feature) => !/"v(?!kna)/.test(feature))
        .join()
        .trim() || 'normal'
    : features
}

/** @internal What tells the letters of two fonts apart, in the order of a font key. */
export const fontParts = (style: CSSStyleDeclaration) => ({
  family: style.fontFamily,
  weight: style.fontWeight || '400',
  style: style.fontStyle || 'normal',
  stretch: style.fontStretch || 'normal',
  variant: readFontVariant(style),
  kerning: style.fontKerning || 'auto',
  featureSettings: readFeatures(style),
  variationSettings: style.fontVariationSettings || 'normal',
  opticalSizing: style.fontOpticalSizing || 'auto',
})

/**
 * @internal The font of a computed style in the language of its element, with its widths and
 * requests. A whole capture keeps the `entries` it used, and its own requests where the browser's
 * canvas is not to be trusted.
 */
export function readFont(
  style: CSSStyleDeclaration,
  element: Element,
  bakeSize: number,
  textBackend: DomSdfOptions['textBackend'],
  me: MeasureEnv,
  entries = sharedFontEntries,
  reqCache = sharedReqCaches,
  measures = true,
  pretext = false,
): FontEntry {
  const document = element.ownerDocument
  const parts = fontParts(style)
  // Pretext measures every text in the page's language.
  const language = familyLanguage(parts.family, pretext ? document.documentElement : element)
  const key = Object.values(parts).join('|')
  const cacheKey = `${key}\u0000${style.fontSize}\u0000${bakeSize}\u0000${language}\u0000${textBackend ?? 'sdf'}\u0000${pretext}`
  let entry = entries.get(cacheKey)
  if (entry) return entry
  const shared = reqCache === sharedReqCaches
  entry = shared ? sharedFontEntries.get(cacheKey) : undefined
  if (!entry) {
    const size = parsePx(style.fontSize, 16)
    let font: FontStyleSnapshot = {
      key,
      canvasFont: formatCanvasFont(parts, bakeSize),
      ...parts,
      size,
    }
    const tag = pretext ? undefined : language
    const layoutFont = formatCanvasFont(parts, size, tag)
    // A font without optical sizes keeps its proportions at every size.
    const opticalSize =
      parts.opticalSizing === 'auto' &&
      !parts.variationSettings.includes('opsz') &&
      me[6]() &&
      Math.abs(
        me[1](formatCanvasFont(parts, bakeSize, tag), 'n') * size -
          me[1](layoutFont, 'n') * bakeSize,
      ) >
        (size * bakeSize) / 1000 &&
      measureOpticalSize(document, font)
    if (opticalSize) font = { ...font, key: `${key}|${opticalSize}`, opticalSize }
    font = localizedFont(font, language)
    let wt = shared ? sharedWidthTables.get(layoutFont) : undefined
    if (!wt) {
      wt = [new Map<string, number>(), new Float64Array(128).fill(-1), new Map<number, number>()]
      if (shared) cappedSet(sharedWidthTables, MAX_SHARED_FONT_CACHES, layoutFont, wt)
    }
    entry = [
      font,
      layoutFont,
      wt,
      measures ? me[2](layoutFont, wt[0], wt[1], ' ') : 0,
      getSharedReqEntry(reqCache, font, textBackend),
    ]
    if (shared) cappedSet(sharedFontEntries, MAX_SHARED_FONT_CACHES, cacheKey, entry)
  }
  entries.set(cacheKey, entry)
  return entry
}

/** @internal What kept blocks and texts depend on, for whole and for live captures. */
export const tmplPrefixOf = (
  height: number,
  left: number,
  deviceScale: number,
  invScale: number,
  o: DomSdfOptions,
): string =>
  `${height}|${left}|${deviceScale}|${invScale}|${o.bakeSize ?? 96}|${o.cjkLineBreaking !== false}|${o.rtlReflow !== false}|${o.textBackend ?? 'sdf'}|${shapesClusters(o)}`

/**
 * @internal How the browser draws a shaped cluster of `element`'s text: its direction, its
 * language and its spacing in em, as `textShaping: 'browser'` keeps them for a run.
 */
function clusterShaping(element: Element, inline: InlineStyle, language: string): TextShaping {
  const size = inline[1].size
  return {
    direction:
      element.ownerDocument.defaultView?.getComputedStyle(element).direction === 'rtl'
        ? 'rtl'
        : 'ltr',
    language,
    letterSpacing: size > 0 ? inline[10] / size : 0,
    wordSpacing: size > 0 ? inline[11] / size : 0,
  }
}

/**
 * @internal Whether a capture draws text the browser must shape in shaped clusters: the
 * default `textShaping`, unless a `reshape` hook does it, or a caller's own outlines would
 * have to draw a cluster with nothing behind them: a `DomSdf` analytic provider whose
 * `fallback` is `'error'`, or a `DomSlug` provider, whose misses no SDF draws.
 */
export function shapesClusters(options: DomSdfOptions): boolean {
  const mode = options.textShaping
  if (mode === 'auto') return true
  if (mode !== undefined || options.reshape) return false
  const backend = options.textBackend
  const analytic =
    backend === 'slug'
      ? (options.slug ?? options.windfoil)
      : backend === 'windfoil' || backend === 'auto'
        ? options.windfoil
        : undefined
  if (analytic?.outlineProvider !== undefined) {
    return ((analytic as { readonly fallback?: string }).fallback ?? 'error') !== 'error'
  }
  const own = options as DomSdfOptions & { readonly outlineProvider?: unknown }
  return (
    own.outlineProvider === undefined &&
    (backend !== undefined || options.slug?.outlineProvider === undefined)
  )
}

const hasAttr = (el: Element, a: string, b: string): boolean =>
  el.hasAttribute(a) || el.hasAttribute(b)
const scalesFor = (deviceScale: number, offCss: boolean, offDev: boolean): number[] => {
  const scales: number[] = []
  if (deviceScale !== 1 && !offDev) scales.push(deviceScale)
  if (!offCss) scales.push(1)
  return scales
}
const isSingleTextChild = (el: Element): boolean =>
  el.firstChild !== null && el.firstChild === el.lastChild && el.firstChild.nodeType === 3

export function collectDomSnapshotSync(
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
  const pixelSnap = !!options.pixelSnap
  const reshape = options.reshape
  const rtlReflow = options.rtlReflow !== false
  const textBackend = options.textBackend
  const textDepth = options.textDepth ?? 1
  const layoutEngine = options.layoutEngine ?? 'range'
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
  const fonts = document.fonts as FontFaceSet | undefined
  const offscreenCtor = (view as { OffscreenCanvas?: unknown }).OffscreenCanvas
  const getCSFn = (view as { getComputedStyle: unknown }).getComputedStyle
  const getContextFn = (view.HTMLCanvasElement.prototype as { getContext?: object }).getContext
  const fontSetState =
    'CanvasRenderingContext2D' in view && offscreenCtor !== undefined && isNativeFn(offscreenCtor)
      ? fontsReadyState(fonts)
      : -1
  const nativeBrowser = fontSetState >= 0
  if (nativeBrowser && (fontSetState !== lastFontSetState || offscreenCtor !== lastOffscreenCtor)) {
    kerningFont = ''
    if (offscreenCtor !== lastOffscreenCtor) {
      sharedKerningContext = undefined
      sharedNativeMeasureEnv = undefined
    }
    lastFontSetState = fontSetState
    lastOffscreenCtor = offscreenCtor
    lastFlatCache = undefined
    for (const m of SHARED_MAPS) m.clear()
    cachedTextRuns = new WeakMap()
    cachedFastWords = new WeakMap()
    cachedFastGlyphs = new WeakMap()
    cachedBlockTemplates = new WeakMap()
  }
  const deviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  // Chrome lays out in device pixels, or in CSS pixels where the scale is emulated: a box off the
  // CSS pixel grid and on the device's tells. Safari's boxes miss both: it lays out in CSS pixels.
  const layoutScaleOf = (offCss: boolean, offDevice: boolean): number =>
    (offCss && !offDevice ? deviceScale : 1) * pixelsPerUnit
  const flatOk =
    options.includeRootBackground === false &&
    !pixelSnap &&
    !reshape &&
    !options.extraGlyphs &&
    !wantCssShadow &&
    !wantCssOutline &&
    options.textShaping !== 'browser' &&
    !options.svg &&
    layoutEngine === 'range' &&
    !options.textSelector &&
    !options.rectSelector &&
    !options.ignoreSelector
  let rootSheetSig: string | null | undefined
  const getSheetSig = (): string | null =>
    rootSheetSig !== undefined ? rootSheetSig : (rootSheetSig = sheetSig(root))
  let styleGuard: Set<string> | null | undefined
  const getStyleGuard = (): Set<string> | null => {
    if (styleGuard !== undefined) return styleGuard
    if (getSheetSig() !== null) return (styleGuard = null)
    return (styleGuard = buildStyleGuard(root))
  }
  const fc = lastFlatCache
  const fcSpec = fc?.[1]
  if (
    flatOk &&
    fc?.[0] === document &&
    sharedNativeView === view &&
    isSingleTextChild(root) &&
    !root.id &&
    Math.abs(rootRect.height - fc[15]) <= 0.02 &&
    getCSFn === fc[2] &&
    getContextFn === fc[3] &&
    fcSpec![0] === deviceScale &&
    fcSpec![1] === bakeSize &&
    fcSpec![2] === pixelsPerUnit &&
    fcSpec![3] === textDepth &&
    fcSpec![4] === (textBackend ?? '') &&
    fcSpec![5] === root.localName &&
    fcSpec![6] === root.className &&
    root.hasAttribute(fcSpec![7]) &&
    root.attributes.length === fcSpec![8] &&
    (rootSheetSig = sheetSig(root)) === fcSpec![9]
  ) {
    const rawStyle = root.getAttribute('style')
    let ok =
      rawStyle === fc[6] ||
      (rawStyle !== null &&
        fc[6] !== null &&
        stripStyleInsets(rawStyle) === fc[7] &&
        (!RB_INSET_RE.test(rawStyle) || (!root.style.right && !root.style.bottom)))
    let anc: Element | null = root.parentElement
    let ai = 0
    for (; ok && anc && ai < fc[5].length; ai++, anc = anc.parentElement) {
      const [el, attrs, n, stAttr, id, cls] = fc[5][ai]!
      ok =
        anc === el &&
        attrs.length === n &&
        (n === 0 ||
          (anc.getAttribute('style') === stAttr &&
            ((n === 1 && stAttr !== null) || (anc.id === id && anc.getAttribute('class') === cls))))
    }
    const textData = (root.firstChild as Text).data
    const len = textData.length
    if (
      ok &&
      !anc &&
      ai === fc[5].length &&
      len > 0 &&
      textData.charCodeAt(0) > 32 &&
      textData.charCodeAt(len - 1) > 32
    ) {
      const inl = fc[8]
      const [
        ,
        font,
        ,
        ,
        ,
        fontSize,
        layoutFont,
        widths,
        asciiWidths,
        pairWidths,
        letterSpacing,
        ,
        ,
        ,
        ,
        color,
        z,
      ] = inl
      const me = sharedNativeMeasureEnv!
      const spaceAdv = spaceAdvance(asciiWidths, layoutFont, letterSpacing, me[1]) + inl[11]
      let wc = scanFastWords(textData, layoutFont, letterSpacing, widths, asciiWidths, me[2])
      const rwCss = rootRect.width
      const relLeft = fc[12]
      const absRootLeft = Math.abs(rootLeft)
      if (
        wc > 0 &&
        fastAllAscii &&
        !fastHasConsecSpace &&
        !fastHasNewline &&
        (fc[17] < 0 || root.scrollHeight === fc[17])
      ) {
        for (let pass = 0; ; pass++) {
          const w = sumFastWords(wc, fastWWidth, spaceAdv)
          if (w > 0 && matchLineW(w, rwCss, pass ? 0.5 : 0.04, false, spaceAdv, letterSpacing))
            break
          if (pass) {
            wc = 0
            break
          }
          kernFastWords(
            wc,
            fastWStart,
            fastWEnd,
            fastWWidth,
            fastXs,
            fastCharW,
            layoutFont,
            letterSpacing,
            widths,
            pairWidths,
            textData,
            me[3],
            me[6]() ? me[1] : undefined,
          )
        }
        if (wc > 0) {
          const bx = rootLeft + relLeft
          const offCss = offBox(bx, rwCss, rootLeft, absRootLeft, 64)
          const offDev =
            deviceScale !== 1 && offBox(bx, rwCss, rootLeft, absRootLeft, 64 * deviceScale)
          const boIdx = (offCss ? 1 : 0) | (offDev ? 2 : 0)
          if ((fc[16] & (1 << boIdx)) === 0) {
            const scales = scalesFor(deviceScale, offCss, offDev)
            const probe = scales.length > 0 ? me[0]() : null
            if (probe) {
              const d = layoutDescents(
                probe,
                new Map([[font, fc[14]]]),
                scales,
                bakeSize,
                sharedMetricsByFont,
              )[0].get(font)
              if (d !== undefined) fc[10][boIdx] = d * invScale
            }
            fc[16] |= 1 << boIdx
          }
          const rw = rwCss * invScale
          const rh = rootRect.height * invScale
          const pTop = rootTop + fc[13]
          const pBottom = pTop + fc[14]
          const lineBottom = (rootBottom - pBottom) * invScale
          const clip: [number, number, number, number] = [
            Math.min(0, relLeft) * invScale,
            (rootBottom - Math.max(rootBottom, pBottom)) * invScale,
            Math.max(rwCss, relLeft + rwCss) * invScale,
            (rootBottom - Math.min(rootTop, pTop)) * invScale,
          ]
          const snapEpoch = ++nextSnapEpoch
          const shared = fc[9]
          const reqList: GlyphRequest[] = []
          const glyphs = new Array<MutableGlyph>(fastTotalChars)
          const bo = fc[10][boIdx] as unknown as number
          for (
            let w = 0, gi = 0, wordOffset = 0, prevOx = 0, lastGlyph: MutableGlyph | undefined;
            w < wc;
            w++
          ) {
            if (w > 0) wordOffset += fastWWidth[w - 1]! + spaceAdv
            const ws = fastWStart[w]!
            const we = fastWEnd[w]!
            for (let ci = ws; ci < we; ci++) {
              const ox = (relLeft + wordOffset + fastXs[ci]!) * invScale
              if (lastGlyph) {
                if (ci === ws) lastGlyph.decorationWidth = lastGlyph.advance
                lastGlyph.advance = ox - prevOx
              }
              prevOx = ox
              glyphs[gi++] = lastGlyph = makeRangeGlyph(
                resolveSharedReq(
                  shared,
                  font,
                  snapEpoch,
                  SINGLE_CHAR[textData.charCodeAt(ci)]!,
                  reqList,
                ),
                fontSize,
                ox,
                lineBottom,
                (fastCharW[ci]! + letterSpacing) * invScale,
                0,
                ci === ws ? 'soft' : 'none',
                clip,
                color,
                gi - 1,
                z,
                bo,
              )
              keepHyphen(lastGlyph, inl)
            }
          }
          return buildSnapshot(
            rw,
            rh,
            glyphs,
            [],
            [
              {
                left: 0,
                firstBaseline: lineBottom,
                linePitch: fc[11],
                width: rw,
                clip: [0, 0, rw, rh],
              },
            ],
            reqList,
            1,
            SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
            layoutScaleOf(offCss, offDev),
            root,
            fc[4],
          )
        }
      }
    }
  }
  if ((layoutEngine as string) !== 'range' && (layoutEngine as string) !== 'pretext') {
    throw new RangeError("collectDomSnapshot: layoutEngine must be 'range' or 'pretext'")
  }

  const glyphs: MutableGlyph[] = []
  let hasAnyDecorations = false as boolean
  const rects: RectLayout[] = []
  const requests = new Map<string, GlyphRequest>()
  let lineCount = 0
  type NodeRecord = [
    el: Element, // 0
    parent: NodeRecord | null, // 1
    owner: Element | null, // 2
    ignored: boolean, // 3
    depthOwner: Element | null, // 4
    styleKey: string | undefined, // 5
    styleId: number | undefined, // 6
    proto: NodeRecord | undefined, // 7
    style?: CSSStyleDeclaration, // 8
    box?: string, // 9
    inlineBox?: boolean, // 10
    opacity?: number, // 11
    hidden?: boolean, // 12
    contents?: 0 | 1 | 2, // 13
    decs?: readonly Element[], // 14
    inline?: InlineStyle | null, // 15
    blockStyle?: BlockStyle, // 16
    bounds?: DOMRect, // 17
    hasRb?: boolean, // 18
    nowrap?:
      | readonly [
          lineRelLeft: number,
          lineRelTop: number,
          bh: number,
          blockH: number,
          scrollHeight: number,
        ]
      | undefined, // 19
    breaksText?: boolean, // 20
    isPiece?: boolean, // 21
  ]
  const defaultTextAttr = textSelector === DEFAULT_TEXT_SELECTOR
  const defaultIgnoreAttr = ignoreSelector === DEFAULT_IGNORE_SELECTOR
  const defaultRectAttr = rectSelector === DEFAULT_RECT_SELECTOR
  const attrOnly = defaultTextAttr && defaultIgnoreAttr
  const nativeCanvas = nativeBrowser && !!getContextFn && !('mock' in getContextFn)
  const hasChildElements = root.firstElementChild !== null
  const snapEpoch = ++nextSnapEpoch
  const reqCache = nativeBrowser ? sharedReqCaches : new Map<string, SharedReqEntry>()
  let lastReqFont: FontStyleSnapshot | undefined
  let lastSharedReq: SharedReqEntry | undefined
  const requestKey = (
    font: FontStyleSnapshot,
    _keys: Map<string, string>,
    character: string,
    _asciiKeys?: (string | undefined)[],
    shaping?: TextShaping,
    rotation?: 90 | -90,
  ): string => {
    const shared =
      font === lastReqFont
        ? lastSharedReq!
        : ((lastReqFont = font), (lastSharedReq = getSharedReqEntry(reqCache, font, textBackend)))
    return resolveSharedReq(shared, font, snapEpoch, character, requests, shaping, rotation)
  }
  const measuresKerning = 'OffscreenCanvas' in view
  const measuresBaselines = 'CanvasRenderingContext2D' in view
  const me = createMeasureEnv(document, view, nativeBrowser, nativeCanvas)
  const grid: LayoutGrid = [false, false, false, false]
  let offCssGrid = false
  let offDeviceGrid = false
  const absRootLeft = Math.abs(rootLeft)
  const scale64Device = 64 * deviceScale
  const trackLayoutGrid = (l: number, w: number): void => {
    if ((!offCssGrid || (grid[1] && !grid[2])) && offBox(l, w, rootLeft, absRootLeft, 64)) {
      offCssGrid = true
      if (grid[1]) grid[2] = true
    }
    if (
      deviceScale !== 1 &&
      (!offDeviceGrid || (grid[1] && !grid[3])) &&
      offBox(l, w, rootLeft, absRootLeft, scale64Device)
    ) {
      offDeviceGrid = true
      if (grid[1]) grid[3] = true
    }
    grid[0] ||= offCssGrid && (deviceScale === 1 || offDeviceGrid)
  }
  const st = !sharedSeqBusy
    ? ((sharedSeqBusy = true), (sharedSeqTracker ??= createSequenceTracker()))
    : createSequenceTracker()
  const ownsSharedSt = st === sharedSeqTracker
  const sequences = st[0]
  let range: Range | undefined
  let reusedRange = false
  let rs: RangeSnapCtx | undefined
  const realStyles = !('mock' in (getCSFn as object))
  let share = !svg && hasChildElements && realStyles
  const canShare = (): boolean => share && (share = getSheetSig() !== null)
  const canShareStyle = (): boolean => share && (getSheetSig() !== null || getStyleGuard() !== null)
  let blocksReady = false
  let blockMatchList: readonly HTMLElement[] = EMPTY_DECORATION_OWNERS
  let blockMatchSet: Set<Element> | null = null
  const pathStyles = hasChildElements ? new Map<string, NodeRecord>() : null
  const nodes = hasChildElements ? new Map<Element, NodeRecord>() : null
  let rootRec: NodeRecord | undefined
  let nextNodeId = 1
  let anyRectAttr = false as boolean
  let anyExtraAttr = false as boolean
  let lastSib:
    | readonly [Element | null, string, number, string, string, boolean, string, number, NodeRecord]
    | undefined
  const nodeOf = (el: Element): NodeRecord => {
    if (el === root && rootRec) return rootRec
    let rec = nodes?.get(el)
    if (!rec) {
      const parentEl = el === root ? null : el.parentElement
      const parent = parentEl && nodeOf(parentEl)
      const attrs = el.attributes
      const attrCount = attrs.length
      let proto: NodeRecord | undefined
      let styleKey: string | undefined
      let attrFlags = 0
      let hasRb = false
      const ls = lastSib
      if (
        attrOnly &&
        share &&
        el !== root &&
        ls?.[0] === parentEl &&
        el.localName === ls[1] &&
        attrCount === ls[2] &&
        (!ls[3] || el.getAttribute(ls[3]) === ls[4])
      ) {
        const stVal = ls[5] ? el.getAttribute('style') : null
        if ((!ls[5] || (stVal !== null && stripStyleInsets(stVal) === ls[6])) && canShareStyle()) {
          attrFlags = ls[7]
          proto = ls[8]
          styleKey = proto[5]
          hasRb = stVal !== null && RB_INSET_RE.test(stVal)
        }
      }
      let hasStyle = false
      let strippedStyle = ''
      let otherName = ''
      let otherVal = ''
      if (!proto) {
        const parentId = parent ? (parent[7] ? parent[7][6]! : parent[6]!) : 0
        const guard = share && el !== root ? getStyleGuard() : null
        const guarded = guard !== null && isBlockedByGuard(el, guard)
        styleKey =
          share && !guarded && (el === root || parent?.[5] !== undefined)
            ? `${parentId}>${el.localName}`
            : undefined
        if (attrCount > 0) {
          const buildKey = styleKey !== undefined && el !== root
          for (let i = 0; i < attrCount; i++) {
            const { name, value } = attrs[i]!
            attrFlags |= ATTR_FLAGS[name] ?? 0
            if (buildKey) {
              if (name === 'style') {
                hasStyle = true
                strippedStyle = value ? stripStyleInsets(value) : value
                if (value && RB_INSET_RE.test(value)) hasRb = true
                styleKey = `${styleKey}\u0001style=${strippedStyle}`
              } else {
                otherName = name
                otherVal = value
                styleKey = `${styleKey}\u0001${name}=${value}`
              }
            } else if (name === 'style' && RB_INSET_RE.test(value)) {
              hasRb = true
            }
          }
        }
        proto = styleKey ? pathStyles!.get(styleKey) : undefined
        if (proto !== undefined && !canShareStyle()) {
          proto = undefined
          styleKey = undefined
        }
      }
      if (attrFlags & 8) anyRectAttr = true
      if (attrFlags & 16) anyExtraAttr = true
      const hasAttrs = !attrOnly || attrCount > 0
      const styleId = styleKey && !proto ? nextNodeId++ : undefined
      rec = [
        el,
        parent,
        (
          defaultTextAttr
            ? hasAttrs && (attrFlags & 1) !== 0
            : blocksReady
              ? blockMatchList.length === 1
                ? el === blockMatchList[0]
                : (blockMatchSet?.has(el) ?? false)
              : hasAttrs && el.matches(textSelector)
        )
          ? el
          : (parent?.[2] ?? null),
        (parent?.[3] ?? false) ||
          (hasAttrs && (defaultIgnoreAttr ? (attrFlags & 2) !== 0 : el.matches(ignoreSelector))),
        (attrFlags & 4) !== 0 ? el : (parent?.[4] ?? null),
        styleKey,
        styleId,
        proto,
      ]
      if (hasRb) rec[18] = true
      if (styleKey && !proto) {
        pathStyles!.set(styleKey, rec)
        if (attrOnly && el !== root && (attrCount === 1 || (attrCount === 2 && hasStyle))) {
          lastSib = [
            parentEl,
            el.localName,
            attrCount,
            otherName,
            otherVal,
            hasStyle,
            strippedStyle,
            attrFlags,
            rec,
          ]
        }
      }
      nodes?.set(el, rec)
      if (el === root) rootRec = rec
    }
    return rec
  }
  const styleOf = (el: Element, rec = nodeOf(el)): CSSStyleDeclaration =>
    (rec[8] ??= rec[7] ? styleOf(rec[7][0], rec[7]) : view.getComputedStyle(el))
  const opacityOf = (el: Element, rec = nodeOf(el)): number =>
    (rec[11] ??= rec[7]
      ? opacityOf(rec[7][0], rec[7])
      : (Number.parseFloat(styleOf(el, rec).opacity) || 0) *
        (rec[1] ? opacityOf(rec[1][0], rec[1]) : 1))
  // `content-visibility: hidden` (also `hidden="until-found"`) renders none of an element's
  // contents, and a closed `<details>` its first `<summary>` child alone. Chrome still lays the
  // rest out and reports its rects (it hides a closed `<details>`' insides that way too), so the
  // capture would draw text the page does not show.
  // Whether `parent` keeps `child` from being drawn (`null`: its own text).
  const hidesChild = (parent: NodeRecord, child: Element | null): boolean => {
    const p = parent[7] ?? parent
    const shown = (p[13] ??=
      styleOf(p[0], p).contentVisibility === 'hidden'
        ? 1
        : p[0].localName === 'details' && !p[0].hasAttribute('open')
          ? 2
          : 0)
    if (shown !== 2) return shown === 1
    if (child?.localName !== 'summary') return true
    let first = parent[0].firstElementChild
    while (first && first.localName !== 'summary') first = first.nextElementSibling
    return child !== first
  }
  // Its `display` and `overflow`.
  const boxOf = (el: Element, rec: NodeRecord): string =>
    (rec[9] ??= rec[7]
      ? boxOf(rec[7][0], rec[7])
      : `${styleOf(el, rec).display} ${styleOf(el, rec).overflow}`)
  // Its own ancestors, not its style twin's: whether a `<summary>` shows depends on its place.
  const hasNoBox = (el: Element, rec = nodeOf(el)): boolean =>
    (rec[1] !== null && (hidesChild(rec[1], el) || displayNone(rec[1][0], rec[1]))) ||
    boxOf(el, rec).startsWith('none')
  // In a block, a box that clips its text and has no room for it shows none: a folded panel, or
  // words for screen readers. A block of that size draws, as the hidden source of a scene, and so do
  // the background of such a box and an SVG. Text after the box starts a line.
  const displayNone = (el: Element, rec = nodeOf(el)): boolean =>
    (rec[12] ??=
      hasNoBox(el, rec) ||
      (rec[2] !== null &&
        rec[2] !== el &&
        el.tagName !== 'svg' &&
        !/^(inline|contents|ruby\S*) | $|visible/.test(boxOf(el, rec)) &&
        Math.min(el.clientWidth, el.clientHeight) < 2))
  const isInlineBox = (el: Element, rec = nodeOf(el)): boolean =>
    (rec[10] ??= /^( |inline|contents)/.test(boxOf(el, rec)))
  const decorationsOf = (el: Element, rec = nodeOf(el)): readonly Element[] => {
    if (!rec[14]) {
      const inherited = rec[1] ? decorationsOf(rec[1][0], rec[1]) : EMPTY_DECORATION_OWNERS
      const style = styleOf(el, rec)
      const line = style.textDecorationLine || style.textDecoration
      rec[14] =
        line &&
        line !== 'none' &&
        /underline|overline|line-through/.test(line) &&
        (!style.textDecorationStyle || style.textDecorationStyle === 'solid')
          ? [el, ...inherited]
          : inherited
    }
    return rec[14]
  }
  // Inheriting matters: inline markup inside a positioned block (`<strong>`, a `<code>` span)
  // would otherwise fall back to the default depth while its surrounding text sits forward.
  const depthOf = (element: Element, fallback: number): number => {
    const owner = nodeOf(element)[4]
    return owner
      ? parsePx(
          owner.getAttribute(DEPTH_ATTRIBUTE) ?? owner.getAttribute(LEGACY_DEPTH_ATTRIBUTE),
          fallback,
        )
      : fallback
  }
  const isIgnored = (element: Element): boolean => nodeOf(element)[3]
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

  const blocks: HTMLElement[] = []
  let rootMatchedBlock = false
  if (
    defaultTextAttr
      ? hasAttr(root, 'data-text-block', 'data-sdf-block')
      : root.matches(textSelector)
  ) {
    blocks.push(root)
    rootMatchedBlock = true
  }
  if (hasChildElements) {
    const matchedBlocks = root.querySelectorAll<HTMLElement>(textSelector)
    for (let i = 0, len = matchedBlocks.length; i < len; i++) blocks.push(matchedBlocks[i]!)
  }
  const rootExplicitBlock = rootMatchedBlock
  // Plain HTML fallback: when caller didn't supply a custom textSelector and no explicit block
  // exists, capture root as the single implicit text block unless ignored (or standalone SVG-only).
  if (
    blocks.length === 0 &&
    options.textSelector === undefined &&
    !isIgnored(root) &&
    (!options.svg || hasTextOutsideSvg(document, root))
  ) {
    rootRec![2] = root
    blocks.push(root)
    rootMatchedBlock = true
  }
  const blockLayouts = new Array<TextBlockLayout>(blocks.length)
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
        textDepth,
        glyphs,
        textSelector,
        rootRect,
        blockLayouts,
      )
    : null
  let activeBlock: Element | null = null
  let skippedNested = false
  const hasSkipped = (): boolean => skippedNested
  const blockSet = blocks.length > 1 ? new Set<Element>(blocks) : null
  blockMatchList = blocks
  blockMatchSet = blockSet
  blocksReady = true
  const customWalker =
    blockSet && !isNativeFn((document as { createTreeWalker: object }).createTreeWalker)
  const nestedBlockFilter: NodeFilter | null = customWalker
    ? (node: Node) => {
        if (node.nodeType === 1 && node !== activeBlock && blockSet.has(node as Element)) {
          skippedNested = true
          rs![39] ||= endsLine(node as Element)
          return 2 // NodeFilter.FILTER_REJECT
        }
        return 1 // NodeFilter.FILTER_ACCEPT
      }
    : null

  // Plain templates contain per-glyph requests. Shaped runs also carry language, slices
  // and motion origins that depend on preceding blocks.
  const cacheRangeRuns = layoutEngine === 'range' && nativeBrowser && !reshape && !shaping && !svg
  if (options.rtlReflow && layoutEngine !== 'range') {
    throw new RangeError('collectDomSnapshot: rtlReflow requires the Range layout engine')
  }
  const appendBrowserRuns = shaping?.createBrowserCapture(document)
  // Metrics are size-dependent, so key by the full Canvas font, not the atlas key.
  // Keep the cache local when non-native or while fonts are still loading.
  const metricsByFont = nativeBrowser ? sharedMetricsByFont : new Map<string, CanvasFontMetrics>()
  // Range text runs as [font, first glyph, end], with the text box height the DOM gave each
  // font and whether any glyph edge, taken from the root's, misses the layout grid at CSS or
  // device scale. One pass after the walk turns these into the browser's own baselines; see
  // `layoutDescents`. jsdom has no 2D canvas to measure with and logs an error when asked.
  const textRuns: [FontStyleSnapshot, number, number, (number | undefined)?][] = []
  const hitRuns: [FontStyleSnapshot, number, number, number | undefined][] = []
  const pendingTemplates: [Element, CachedBlockTemplate][] = []
  const pendingNodeCaches: [Text, CachedFastTextGlyphs][] = []
  const blockCachedNodes: [CachedFastTextGlyphs, number, number][] = []
  const boxHeights = new Map<FontStyleSnapshot, number>()
  // The shared fonts hold on to their requests, so both tables are emptied together here. The
  // requests are never emptied while a text is being read.
  if (reqCache.size >= MAX_SHARED_FONT_CACHES) {
    reqCache.clear()
    sharedFontEntries.clear()
  }
  const fontEntries = new Map<string, FontEntry>()
  const snapTmplPrefix =
    cacheRangeRuns && !pixelSnap
      ? tmplPrefixOf(rootRect.height, rootLeft, deviceScale, invScale, options)
      : ''
  let boF: FontStyleSnapshot | undefined
  let boH = -1
  let boG = -1
  let boV: number | undefined
  // A layout pixel can only be the device's or the CSS one where every glyph edge is whole
  // on that grid; text laid out at a device scale leaves edges between CSS grid lines.
  const layoutScales = (): number[] => scalesFor(deviceScale, offCssGrid, offDeviceGrid)

  const readDecorations = (
    parent: HTMLElement,
    layoutFont: string,
    fontSize: number,
    opacity: number,
  ): readonly TextDecorationLayout[] => {
    const owners = decorationsOf(parent)
    if (owners.length === 0) return EMPTY_DECORATION_OWNERS
    const probe = me[0]()
    const [ascent, descent] = probe
      ? fontMetrics(probe, layoutFont, fontSize, metricsByFont)
      : [fontSize * 0.8, fontSize * 0.2]
    const result: TextDecorationLayout[] = []
    for (const owner of owners) {
      const style = styleOf(owner)
      const lineTokens = (style.textDecorationLine || style.textDecoration || '').split(/\s+/)
      const cssSize = parsePx(style.fontSize, fontSize)
      const thickness = Math.max(0, parsePx(style.textDecorationThickness, cssSize / 16, cssSize))
      const underlineOffset = parsePx(style.textUnderlineOffset, cssSize * 0.1, cssSize)
      const tdColor = style.textDecorationColor
      const color = cssColorToSrgba(
        document,
        !tdColor || tdColor === 'currentcolor' ? style.color : tdColor,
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

  const resolveFont = (style: CSSStyleDeclaration, element: Element): FontEntry =>
    readFont(
      style,
      element,
      bakeSize,
      textBackend,
      me,
      fontEntries,
      reqCache,
      measuresKerning,
      !!pretext,
    )

  const resolveInline = (parent: HTMLElement): InlineStyle | null => {
    const style = styleOf(parent)
    if (isHidden(style)) return null
    const opacity = opacityOf(parent)
    if (opacity <= 0) return null
    const entry = resolveFont(style, parent)
    const [font, layoutFont] = entry
    if ((wantCssShadow && !cssDropShadow) || (wantCssOutline && !cssOutline)) {
      readCssEffects(style, font.size, opacity)
    }
    const decorations = readDecorations(parent, layoutFont, font.size, opacity)
    if (decorations.length > 0) hasAnyDecorations = true
    return inlineStyleOf(
      entry,
      style,
      invScale,
      decorations,
      cssColorToSrgba(document, style.color, opacity),
      depthOf(parent, textDepth),
      resolveTextTransform(style.textTransform, parent),
    )
  }

  // `<br>`, or a box of its own in the flow of the text, also one without height. A mark that
  // floats or is positioned leaves the line around it whole.
  const breaksText = (el: Element, rec: NodeRecord): boolean =>
    (rec[20] ??= rec[7]
      ? breaksText(rec[7][0], rec[7])
      : el.tagName === 'BR' ||
        (!isInlineBox(el, rec) &&
          !/^(absolute|fixed)|(left|right|start|end)$/.test(
            `${styleOf(el, rec).position} ${styleOf(el, rec).float}`,
          )))
  const endsLine = (el: Element, rec = nodeOf(el)): boolean =>
    breaksText(el, rec) && !hasNoBox(el, rec)
  // An inline block that holds one line is a part of the line around it, whatever boxes are in it.
  const isPiece = (box: NodeRecord): boolean => {
    if (box[21] === undefined) {
      box[21] = boxOf(box[0], box).startsWith('inline-')
      if (box[21]) oneLine.set(box[0], (box[21] = standsInOneLine(range!, box[0])))
    }
    return box[21]
  }
  // Whether a text and `other` stand in different boxes of the same flow.
  const isApart = (from: NodeRecord, other: Element): boolean => {
    let apart = false
    for (let box = from; !box[0].contains(other); box = box[1]!)
      apart = !isInlineBox(box[0], box) || (apart && !isPiece(box))
    return apart
  }

  const transformSeed = (node: Text, transform: TextTransform): string | undefined =>
    transform.caseMap === 'capitalize' ? precedingCharacter(node, styleOf) : undefined

  // Only CJK reservations need the effective language of each captured font.
  const extraCjk =
    !pretext && options.extraGlyphs && CJK_GLYPH.test(options.extraGlyphs)
      ? new Map<string, readonly [FontStyleSnapshot]>()
      : undefined
  const resolveParent = (parent: HTMLElement, rec = nodeOf(parent)) => {
    if (rec[15] === undefined) {
      rec[15] =
        rec[3] || displayNone(parent, rec) || hidesChild(rec, null)
          ? null
          : // A style twin may be hidden by its size alone.
            ((rec[7] && resolveParent(rec[7][0] as HTMLElement, rec[7])[15]) ??
            resolveInline(parent))
      if (extraCjk && rec[15]) {
        const font = fallbackFont(localizedFont(rec[15][1], languageOf(parent)))
        extraCjk.set(fontRequestKey(font, textBackend), [font])
      }
    }
    return rec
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
    (parent) => {
      const r = resolveParent(parent)
      return { owner: r[2], inline: r[15]! }
    },
    transformSeed,
    (font, keys, character) => requestKey(sharedFont(font, character), keys, character),
    parsePx,
    (style, size) => formatCanvasFont(fontParts(style), size),
    (context, font, fontSize) => fontMetrics(context, font, fontSize, metricsByFont),
    (box) => trackLayoutGrid(box.left, box.width),
    (context) => layoutDescents(context, boxHeights, layoutScales(), bakeSize, metricsByFont)[1],
    canBreakCjk,
    snapEpoch,
  )
  me[5](pretextCapture?.[0])
  // The layout pixel in CSS pixels, once the grid or the fonts single it out.
  let layoutScale = pretextCapture?.[1]
  // For `pixelSnap`: the painted line of each Range glyph, by glyph index, and the top of the
  // highest text box of each line.
  const paintLines: number[] = pixelSnap ? [] : EMPTY_NUMBERS
  const lineTops: number[] = pixelSnap ? [] : EMPTY_NUMBERS

  const blockStyleOf = (el: Element, rec = nodeOf(el)): BlockStyle => {
    if (rec[16]) return rec[16]
    if (rec[7]) return (rec[16] = blockStyleOf(rec[7][0], rec[7]))
    const blockStyle = styleOf(el, rec)
    const rtl = blockStyle.direction === 'rtl'
    const align = physicalAlign(
      blockStyle.textAlign || blockStyle.getPropertyValue('text-align-all'),
      rtl,
    )
    const lastValue = blockStyle.textAlignLast
    const lastAlign = physicalAlign(
      lastValue && lastValue !== 'auto' ? lastValue : align === 'justify' ? '' : align,
      rtl,
    )
    const style: BlockStyle = [
      blockStyle.overflowX || blockStyle.overflow || 'visible',
      blockStyle.overflowY || blockStyle.overflow || 'visible',
      inset(blockStyle, 'Left'),
      inset(blockStyle, 'Right'),
      inset(blockStyle, 'Top'),
      blockStyle.textIndent,
      rtl,
      align,
      lastAlign,
      align === 'justify' || lastAlign === 'justify',
      blockStyle.lineHeight,
    ]
    const vertical = verticalMode(blockStyle.writingMode, blockStyle.textOrientation)
    if (vertical) style[14] = vertical
    return (rec[16] = style)
  }
  const toRect = (b: DOMRect): [number, number, number, number] => [
    (b.left - rootLeft) * invScale,
    (rootBottom - b.bottom) * invScale,
    (b.right - rootLeft) * invScale,
    (rootBottom - b.top) * invScale,
  ]
  let anyOverflowClip = false
  const canMultiRoot =
    blocks.length > 1 &&
    cacheRangeRuns &&
    !rootMatchedBlock &&
    !pixelSnap &&
    root.childElementCount === blocks.length
  const multiStarts = canMultiRoot ? new Array<number>(blocks.length) : null
  const multiEnds = canMultiRoot ? new Array<number>(blocks.length) : null
  let multiOk = canMultiRoot
  const nowrapLineOffset = (
    el: HTMLElement,
    st: CSSStyleDeclaration,
    bs: BlockStyle,
    text: string,
    bh: number,
    linePitch: number,
    g0: GlyphLayout,
    gLast: GlyphLayout,
    relLeft: number,
    blockTop: number,
    blockWidth: number,
    blockHeight: number,
  ): readonly [number, number, number, number, number] | undefined => {
    const es = el.style
    const lx = g0.originX * pixelsPerUnit - relLeft
    const ws = st.whiteSpace
    const wraps = ws === '' || ws === 'normal'
    return bh > 0 &&
      !(es.right || es.bottom || es.width || es.minWidth || es.maxWidth || es.height) &&
      text.charCodeAt(0) > 32 &&
      text.charCodeAt(text.length - 1) > 32 &&
      bs[7] === 'left' &&
      bs[8] === 'left' &&
      !bs[2] &&
      !bs[3] &&
      !bs[6] &&
      !bs[9] &&
      !bs[14] &&
      (bs[5] === '0px' || bs[5] === '0') &&
      st.display === 'block' &&
      (wraps || ws === 'nowrap') &&
      st.transform === 'none' &&
      (!st.scale || st.scale === 'none') &&
      (!st.rotate || st.rotate === 'none') &&
      st.writingMode === 'horizontal-tb' &&
      (!wraps ||
        (!bs[4] && inset(st, 'Bottom') === 0 && blockHeight <= Math.max(bh, linePitch) + 1)) &&
      Math.abs(lx) <= 0.5 &&
      Math.abs((gLast.originX + gLast.advance - g0.originX) * pixelsPerUnit - blockWidth) <= 0.5
      ? [
          lx,
          rootBottom - g0.lineBottom * pixelsPerUnit - bh - blockTop,
          bh,
          blockHeight,
          wraps ? el.scrollHeight : -1,
        ]
      : undefined
  }
  try {
    for (let blockIndex = 0; blockIndex < blocks.length; blockIndex++) {
      const block = blocks[blockIndex]!
      // The array index is the glyphs' block reference, so every block gets an
      // entry even when it contributes no text.
      blockLayouts[blockIndex] = EMPTY_BLOCK
      const blockRec = nodeOf(block)
      if (multiOk && blockRec[1] !== rootRec) multiOk = false
      if (blockRec[3] || displayNone(block, blockRec)) {
        multiOk = false
        continue
      }
      const blockRect = block === root ? rootRect : block.getBoundingClientRect()
      if (block !== root) blockRec[17] = blockRect
      if (blockRect.width <= 0 || blockRect.height <= 0) {
        multiOk = false
        continue
      }
      const relLeft = blockRect.left - rootLeft
      const relTop = blockRect.top - rootTop
      const relWidth = blockRect.width
      const relHeight = blockRect.height
      const blockStyle = blockStyleOf(block, blockRec)
      const [
        overflowX,
        overflowY,
        insetLeft,
        insetRight,
        ,
        ,
        rtl,
        align,
        lastAlign,
        justified,
        lineHeightRaw,
      ] = blockStyle
      const blockClipped = overflowX !== 'visible' || overflowY !== 'visible'
      if (blockClipped) {
        anyOverflowClip = true
        multiOk = false
      }
      const blockStart = glyphs.length
      const lineCountBefore = lineCount

      let tmplReady = false
      let templateTextNode: Text | null = null
      let templateText = ''
      let templateInline: InlineStyle | null = null
      let tmplScrollLeft = 0
      let tmplScrollTop = 0
      let tmplInlineTk = ''
      let tmplBlkTk = ''
      let templateBoxHeight = 0
      grid[1] = grid[2] = grid[3] = false
      const canTemplate = cacheRangeRuns && !pixelSnap && isSingleTextChild(block)
      if (canTemplate) {
        const parentRec = resolveParent(block, blockRec)
        const inline = parentRec[15]
        if (inline && parentRec[2] === block && !inline[17] && inline[0].length === 0) {
          const templateFont = inline[1]
          templateInline = inline
          templateTextNode = block.firstChild as Text
          templateText = templateTextNode.data
          tmplInlineTk = inlineStyleKey(inline)
          tmplBlkTk = blockStyleKey(blockStyle)
          tmplScrollLeft = blockClipped ? block.scrollLeft : 0
          tmplScrollTop = blockClipped ? block.scrollTop : 0
          const tmpl = cachedBlockTemplates.get(block)
          if (
            tmpl?.[8] === templateTextNode &&
            tmpl[9] === templateText &&
            tmpl[14] === blockIndex &&
            tmpl[12] === tmplScrollLeft &&
            tmpl[13] === tmplScrollTop &&
            tmpl[15] === tmplInlineTk &&
            tmpl[16] === tmplBlkTk &&
            tmpl[11] === snapTmplPrefix &&
            tmpl[10][0] === relLeft &&
            tmpl[10][1] === relTop &&
            tmpl[10][2] === relWidth &&
            tmpl[10][3] === relHeight &&
            (tmpl[26] === undefined || tmpl[26] === languageOf(block))
          ) {
            const immutableHit = isImmutableCapture()
            const tGlyphs = pushCachedSlice(tmpl, glyphs, requests, immutableHit, [...tmpl[0]])
            if (measuresBaselines) {
              if (tmpl[17]) offCssGrid = true
              if (tmpl[18]) offDeviceGrid = true
              if (offCssGrid && (deviceScale === 1 || offDeviceGrid)) grid[0] = true
              if (tmpl[19] > 0) {
                hitRuns.push([templateFont, blockStart, glyphs.length, tmpl[7]])
                if (!boxHeights.has(templateFont)) boxHeights.set(templateFont, tmpl[19])
              }
            }
            lineCount += tmpl[20]
            if (tGlyphs.length > 0) {
              blockLayouts[blockIndex] = immutableHit
                ? tmpl[21]
                : { ...tmpl[21], clip: toRect(blockRect) }
            }
            if (multiOk) {
              tmpl[24] = styleOf(block, blockRec)
              multiStarts![blockIndex] = blockStart
              multiEnds![blockIndex] = glyphs.length
            }
            continue
          }
          tmplReady = true
          grid[1] = measuresBaselines
        }
      }
      if (!tmplReady) multiOk = false

      const relBlockRect: BlockBox = [relLeft, relTop, relWidth, relHeight]
      const clip = toRect(blockRect)
      const layoutClip =
        overflowX !== 'visible' && overflowY !== 'visible'
          ? clip
          : ([...clip] as readonly [number, number, number, number])
      let minLeft = blockRect.left
      let maxRight = blockRect.right
      let minTop = blockRect.top
      let maxBottom = blockRect.bottom
      let blockLeft = clip[0] + insetLeft * invScale
      let blockWidth = clip[2] - clip[0] - (insetLeft + insetRight) * invScale

      if (appendBrowserRuns || layoutEngine !== 'range') {
        const includeTextBox = ({ left, top, bottom, width }: GlyphBox): void => {
          if (left < minLeft) minLeft = left
          if (left + width > maxRight) maxRight = left + width
          if (top < minTop) minTop = top
          if (bottom > maxBottom) maxBottom = bottom
        }
        if (appendBrowserRuns) {
          if (block.firstChild !== null) {
            lineCount += appendBrowserRuns(block, {
              options,
              style: styleOf,
              inline: (parent) => {
                const record = resolveParent(parent)
                const i = record[2] === block && record[15]
                return i
                  ? (i[20] ??= {
                      decorations: i[0],
                      font: i[1],
                      layoutFont: i[6],
                      fontSize: i[5],
                      letterSpacing: i[10],
                      wordSpacing: i[11],
                      color: i[15],
                      z: i[16],
                      transform: i[17],
                    })
                  : null
              },
              signal: options.signal,
              blockIndex,
              rootRect,
              invScale,
              clip,
              glyphs,
              requests,
              measuresBaselines,
              textRuns: textRuns as unknown as (readonly [FontStyleSnapshot, number, number])[],
              includeTextBox,
              trackLayoutGrid,
              boxHeights,
              ...(svgRunner
                ? {
                    svg: (element: Element, sequence: number) => {
                      svgRunner.capture(element, blockIndex, clip, sequence)
                    },
                  }
                : {}),
            })
          }
        } else {
          const [lines, left, width] = pretextCapture![2](
            block,
            blockIndex,
            styleOf(block),
            blockRect,
            clip,
            includeTextBox,
            align,
            lastAlign,
          )
          lineCount += lines
          blockLeft = left
          blockWidth = width
        }
      } else if (block.firstChild !== null) {
        if (!range) [range, reusedRange] = createRangeForRead(document, nativeBrowser)
        const hasElementChild = !tmplReady && block.firstElementChild !== null
        activeBlock = block
        skippedNested = false
        const walker =
          hasElementChild && nestedBlockFilter
            ? document.createTreeWalker(block, SHOW_TEXT | SHOW_ELEMENT, nestedBlockFilter)
            : null
        blockCachedNodes.length = 0
        rs ??= [
          options,
          snapEpoch,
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
          snapTmplPrefix,
          range,
          glyphs,
          requests,
          paintLines,
          lineTops,
          textRuns,
          hitRuns,
          boxHeights,
          grid,
          pendingNodeCaches,
          blockCachedNodes,
          me,
          st,
          ...new Array<never>(14),
          (cssFont: string, size: number, text: string) => {
            const probe = me[0]()
            if (!probe) return [size * 0.8, size * 0.2, size] as const
            const [ascent, descent] = fontMetrics(probe, cssFont, size, metricsByFont)
            setMeasuredFont(probe, cssFont)
            return [ascent, descent, probe.measureText(text).width] as const
          },
          ...new Array<never>(13),
          trackLayoutGrid,
          requestKey,
        ] as unknown as RangeSnapCtx
        rs[26] = tmplReady
        rs[27] = -1
        rs[28] = block
        rs[29] = blockIndex
        rs[30] = blockStyle
        rs[31] = extraCjk ? languageOf(block) : undefined
        rs[32] = relBlockRect
        rs[33] = clip
        rs[35] = rtl
        rs[36] = justified
        rs[37] = true
        rs[38] = rs[42] = rs[45] = rs[46] = rs[47] = rs[53] = 0
        rs[39] = rs[41] = rs[44] = rs[48] = rs[56] = false
        rs[43] = ''
        rs[49] = minLeft
        rs[50] = maxRight
        rs[51] = minTop
        rs[52] = maxBottom
        const createPreMonoState = (): PreMonoBlockState | null => {
          if (
            !nativeBrowser ||
            !nativeCanvas ||
            !measuresKerning ||
            pixelSnap ||
            reshape ||
            svg ||
            rtl ||
            justified ||
            blockStyle[14] ||
            align !== 'left' ||
            (blockStyle[5] && blockStyle[5] !== '0px' && blockStyle[5] !== '0') ||
            document.compatMode !== 'CSS1Compat'
          ) {
            return null
          }
          const rawLh = lineHeightRaw.endsWith('px') ? Number.parseFloat(lineHeightRaw) : 0
          const lineH =
            rawLh >= 1 && Math.abs(rawLh * 64 - Math.round(rawLh * 64)) < 1e-6 ? rawLh : 0
          const blockCs = styleOf(block, blockRec)
          const blockInline = resolveParent(block, blockRec)[15]
          const checkPseudo = !realStyles || getSheetSig() === null
          if (
            blockCs.whiteSpace !== 'pre' ||
            (blockCs.unicodeBidi &&
              blockCs.unicodeBidi !== 'normal' &&
              blockCs.unicodeBidi !== 'isolate') ||
            (blockCs.columnCount && blockCs.columnCount !== 'auto') ||
            (blockCs.columnWidth && blockCs.columnWidth !== 'auto') ||
            !blockInline ||
            !blockInline[13] ||
            blockInline[1].featureSettings !== 'normal' ||
            blockInline[1].variant !== 'normal' ||
            !hasCleanPreMonoBox(blockCs, blockInline, view, block, checkPseudo)
          ) {
            return null
          }
          const adv = monoAdvanceOf(
            blockInline[6],
            blockInline[7],
            blockInline[8],
            blockInline[9],
            me,
          )
          if (!(adv > 0)) return null
          return {
            disabled: false,
            hasFloat: false,
            calibrated: false,
            lineStartX64: 0,
            lineHeight: lineH,
            lineHeightRaw,
            blockInline,
            adv,
            adv64: adv * 64,
            spanCache: canShareStyle() ? new Map() : null,
            extraVerified: new Map(),
            checkPseudo,
            provisionalBoSet: false,
            provisionalBo: undefined,
            resolveBo: (font, boxHeight) => {
              if (!measuresBaselines || grid[0]) return undefined
              const bh = boxHeights.get(font) ?? boxHeight
              const gb = (offCssGrid ? 1 : 0) + (offDeviceGrid ? 2 : 0)
              if (boF === font && boH === bh && boG === gb) return boV
              const scales = layoutScales()
              if (scales.length === 0) return undefined
              const probe = me[0]()
              if (!probe) return undefined
              const [descents] = layoutDescents(
                probe,
                new Map([[font, bh]]),
                scales,
                bakeSize,
                metricsByFont,
              )
              const d = descents.get(font)
              boF = font
              boH = bh
              boG = gb
              return (boV = d !== undefined ? d * invScale : undefined)
            },
          }
        }
        let synthDone = false
        const triedTmplFast = tmplReady && !svg && !reshape
        if (triedTmplFast) {
          const protoNw = blockRec[7]?.[19]
          if (
            protoNw &&
            Math.abs(relHeight - protoNw[3]) <= 0.02 &&
            (!blockRec[18] || !(block.style.right || block.style.bottom))
          ) {
            SYNTH_RECT.left = blockRect.left + protoNw[0]
            SYNTH_RECT.top = blockRect.top + protoNw[1]
            SYNTH_RECT.bottom = SYNTH_RECT.top + protoNw[2]
            SYNTH_RECT.width = relWidth
            SYNTH_RECT.height = protoNw[2]
            synthDone = runFastTextNode(
              rs,
              templateInline!,
              templateTextNode!,
              templateText,
              blockStart,
              true,
              protoNw[4],
            )
          }
        }
        let fastTmplDone = false
        if (!synthDone) {
          st[1]()
          fastTmplDone =
            triedTmplFast &&
            runFastTextNode(rs, templateInline!, templateTextNode!, templateText, blockStart)
        }
        if (!synthDone && !fastTmplDone) {
          const pm = !walker ? createPreMonoState() : null
          const pmGuard = pm && canShareStyle() ? getStyleGuard() : null
          const pmSpanInline = (el: HTMLElement): InlineStyle | null => {
            const r = resolveParent(el)
            return r[2] === block && !r[3] ? r[15]! : null
          }
          let lineOffsetX64 = 0
          let directBlockLineBreak = false
          // The parent of the text before and the box around that; an inline block with a line end.
          let last = blockRec
          let textBox: Element = block
          let endIn: Element | undefined
          let node: Node | null = walker ? walker.nextNode() : block.firstChild
          while (node) {
            if (
              pm &&
              !pm.disabled &&
              pm.lineHeight >= 1 &&
              lineOffsetX64 >= 0 &&
              (pm.calibrated || lineOffsetX64 === 0) &&
              node.parentNode === block
            ) {
              const res = tryPreMonoChunk(
                rs,
                pm,
                node,
                lineOffsetX64,
                block,
                blockRect,
                insetLeft,
                blockSet,
                defaultIgnoreAttr,
                pmGuard,
                styleOf,
                pmSpanInline,
                view,
              )
              if (res) {
                node = res[0]
                lineOffsetX64 = res[1]
                continue
              }
            }
            if (walker && hasSkipped()) {
              skippedNested = false
              rs[41] = false
              rs[43] = ''
            }
            let nextNode: Node | null = null
            const nType = node.nodeType
            if (nType === 1) {
              const element = node as Element
              const elRec = nodeOf(element)
              const ends = endsLine(element, elRec)
              if (ends) {
                let box = elRec[1]!
                while (
                  box[0] !== block &&
                  (isInlineBox(box[0], box) ? !isPiece(box) : breaksText(box[0], box))
                ) {
                  box = box[1]!
                }
                if (box[0] === block) rs[39] = true
                else if (box[0].contains(last[0])) endIn = box[0]
              }
              if (pm && !pm.hasFloat && !elRec[3] && !displayNone(element, elRec)) {
                const fl = styleOf(element, elRec).float
                if (fl && fl !== 'none') pm.disabled = pm.hasFloat = true
              }
              if (node.parentNode === block) {
                directBlockLineBreak = ends && !elRec[3] && !blockSet?.has(element)
                lineOffsetX64 = -1
              }
              if (!walker && blockSet?.has(element)) {
                rs[41] = false
                rs[43] = ''
              } else {
                if (svgRunner && elRec[2] === block) {
                  const sCtx: {
                    gap: number
                    afterSpace: boolean
                    hasMarkAnchor: boolean
                    markAnchorLineKey: number
                    previousCharacter: string
                  } = {
                    gap: rs[38],
                    afterSpace: rs[37],
                    hasMarkAnchor: rs[41],
                    markAnchorLineKey: rs[42],
                    previousCharacter: rs[43],
                  }
                  svgRunner.captureNode(element, blockIndex, clip, sCtx, st[3], justified)
                  rs[38] = sCtx.gap
                  rs[37] = sCtx.afterSpace
                  rs[41] = sCtx.hasMarkAnchor
                  rs[42] = sCtx.markAnchorLineKey
                  rs[43] = sCtx.previousCharacter
                }
                if (rs[39]) rs[43] = ''
                else if (element.tagName === 'WBR') rs[43] = '\u200b'
                if (!walker) nextNode = element.firstChild
              }
            } else if (nType === 3) {
              const textNode = node as Text
              const parent = textNode.parentElement
              if (!(svg && parent?.closest('svg') && !parent.closest('foreignObject'))) {
                const record = parent ? resolveParent(parent) : null
                const inline = record?.[15]
                if (!inline || record[2] !== block) {
                  rs[41] = false
                  rs[43] = ''
                } else {
                  let textData = textNode.data
                  const transform = inline[17]
                  let shown = transform
                    ? transformClusters(
                        textData,
                        transform,
                        transformSeed(textNode, transform),
                        shapesClusters(options),
                      )
                    : undefined
                  if (reshape) {
                    const input = shown ? shown.join('') : textData
                    const reshaped = reshape(input)
                    if (reshapeBoundaries(input) !== reshapeBoundaries(reshaped)) {
                      throw new RangeError(
                        'collectDomSnapshot: Range reshaping must preserve code point boundaries and whitespace',
                      )
                    }
                    let end = 0
                    if (shown)
                      shown = shown.map((share) => reshaped.slice(end, (end += share.length)))
                    else textData = reshaped
                  }

                  const runStart = glyphs.length
                  // Text of another box than the text before it starts a line.
                  let box = record
                  while (box[0] !== block && isInlineBox(box[0], box)) box = box[1]!
                  if ((endIn || box[0] !== textBox) && /\S/.test(textData)) {
                    if (
                      endIn?.contains(parent) ||
                      isApart(last, record[0]) ||
                      isApart(record, last[0])
                    ) {
                      rs[39] = true
                      rs[43] = ''
                    }
                    textBox = box[0]
                    endIn = undefined
                  }
                  if (
                    shown ||
                    triedTmplFast ||
                    !runFastTextNode(rs, inline, textNode, textData, runStart)
                  ) {
                    if (
                      shown ||
                      !pm ||
                      pm.hasFloat ||
                      inline[6] !== pm.blockInline[6] ||
                      inline[1] !== pm.blockInline[1] ||
                      inline[0].length > 0 ||
                      inline[17] ||
                      inline[10] !== 0 ||
                      inline[11] !== 0 ||
                      textData.length < 4 ||
                      !(
                        inline === pm.blockInline ||
                        inline[13] ||
                        (parent !== null && !styleOf(parent).whiteSpace)
                      ) ||
                      !tryPreMonoTextNode(rs, pm, inline, textNode, textData)
                    ) {
                      // Its glyphs of an earlier capture must not serve the next live edit.
                      cachedFastGlyphs.delete(textNode)
                      runSlowRangeTextNode(rs, inline, textNode, parent, textData, shown, runStart)
                    }
                  }
                  if (glyphs.length > runStart) last = record
                }
              }
              if (pm && node.parentNode === block && textNode.data.length > 0) {
                const td = textNode.data
                const lastNl = td.lastIndexOf('\n')
                if (lastNl >= 0) {
                  let allSpaces = true
                  for (let k = lastNl + 1; k < td.length; k++) {
                    if (td.charCodeAt(k) !== 32) {
                      allSpaces = false
                      break
                    }
                  }
                  lineOffsetX64 = allSpaces ? Math.ceil(pm.adv64 * (td.length - 1 - lastNl)) : -1
                } else {
                  lineOffsetX64 = -1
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
                if (pm && back.parentNode === block && back.nodeType === 1) {
                  lineOffsetX64 = directBlockLineBreak ? 0 : -1
                  directBlockLineBreak = false
                }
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
        }
        minLeft = rs[49]
        maxRight = rs[50]
        minTop = rs[51]
        maxBottom = rs[52]
        templateBoxHeight = rs[53]
        lineCount += synthDone ? (glyphs.length > blockStart ? 1 : 0) : sequences.size
      }
      if (overflowX === 'visible') {
        clip[0] = (minLeft - rootLeft) * invScale
        clip[2] = (maxRight - rootLeft) * invScale
      }
      if (overflowY === 'visible') {
        clip[1] = (rootBottom - maxBottom) * invScale
        clip[3] = (rootBottom - minTop) * invScale
      }
      finishReplays(blockCachedNodes, glyphs, clip)
      blockCachedNodes.length = 0
      if (svgRunner) lineCount = svgRunner.finishBlock(blockStart, lineCountBefore, lineCount)

      blockLayouts[blockIndex] = computeBlockLayout(
        glyphs,
        blockStart,
        blockLeft,
        blockWidth,
        layoutClip,
        lineHeightRaw,
        pixelsPerUnit,
        invScale,
        rtl,
        align,
        lastAlign,
        rtlReflow,
        blockStyle,
      )
      if (tmplReady && templateTextNode && templateInline && !svg) {
        if (
          block !== root &&
          !blockRec[7] &&
          !blockRec[19] &&
          !blockClipped &&
          !options.pixelSnap &&
          lineCount - lineCountBefore === 1 &&
          glyphs.length > blockStart &&
          canShare()
        ) {
          blockRec[19] = nowrapLineOffset(
            block,
            styleOf(block, blockRec),
            blockStyle,
            templateText,
            templateBoxHeight,
            blockLayouts[blockIndex]!.linePitch,
            glyphs[blockStart]!,
            glyphs[glyphs.length - 1]!,
            relLeft,
            blockRect.top,
            relWidth,
            relHeight,
          )
        }
        pendingTemplates.push([
          block,
          [
            clip,
            undefined,
            undefined,
            undefined,
            undefined,
            blockStart,
            glyphs.length,
            undefined,
            templateTextNode,
            templateText,
            relBlockRect,
            snapTmplPrefix,
            tmplScrollLeft,
            tmplScrollTop,
            blockIndex,
            tmplInlineTk,
            tmplBlkTk,
            grid[2],
            grid[3],
            templateBoxHeight,
            lineCount - lineCountBefore,
            blockLayouts[blockIndex]!,
            templateInline,
            blockStyle,
            styleOf(block, blockRec),
            blockRec[4] === block,
            rs?.[31],
          ],
        ])
        if (multiOk) {
          multiStarts![blockIndex] = blockStart
          multiEnds![blockIndex] = glyphs.length
        }
      }
    }
  } finally {
    if (ownsSharedSt) {
      st[1]()
      sharedSeqBusy = false
    }
    if (reusedRange && range) {
      range.setStart(document.documentElement, 0)
      range.collapse(true)
    }
  }
  grid[1] = false
  const scales = textRuns.length > 0 || hitRuns.length > 0 ? layoutScales() : EMPTY_NUMBERS
  if (scales.length > 0) {
    const probe = me[0]()
    if (probe) {
      const [descents, singleScale] = layoutDescents(
        probe,
        boxHeights,
        scales,
        bakeSize,
        metricsByFont,
      )
      layoutScale = singleScale
      const applyBo = (
        runs: readonly (readonly [FontStyleSnapshot, number, number, (number | undefined)?])[],
        clone: boolean,
      ): void => {
        for (const [font, from, to, oldBo] of runs) {
          const descent = descents.get(font)
          const bo = descent !== undefined ? descent * invScale : undefined
          if (bo === oldBo || (!clone && bo === undefined && oldBo === undefined)) continue
          for (let index = from; index < to; index++) {
            if (clone)
              glyphs[index] = { ...glyphs[index]!, baselineOffset: bo as unknown as number }
            else glyphs[index]!.baselineOffset = bo as unknown as number
          }
        }
      }
      applyBo(textRuns, false)
      applyBo(hitRuns, true)
    }
  } else {
    for (const [, from, to, oldBo] of textRuns) {
      if (oldBo === undefined) continue
      for (let index = from; index < to; index++) {
        glyphs[index]!.baselineOffset = undefined as unknown as number
      }
    }
  }
  const cloneForTemplate = !isImmutableCapture()
  for (const [el, tmpl] of pendingTemplates) {
    finalizeCachedSlice(tmpl, glyphs, requests, cloneForTemplate)
    cachedBlockTemplates.set(el, tmpl)
  }
  for (const [textNode, entry] of pendingNodeCaches) {
    entry[0] = [...entry[0]]
    finalizeCachedSlice(entry, glyphs, requests, cloneForTemplate)
    cachedFastGlyphs.set(textNode, entry)
  }
  // `pixelSnap`: every text glyph moves from its layout position to the one the browser paints
  // it at.
  let snapGrid: readonly [number, number] | undefined
  if (pixelSnap) {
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
    const rec = nodeOf(element)
    if (rec[3] || hasNoBox(element, rec)) return
    const style = styleOf(element, rec)
    if (isHidden(style)) return
    const color = cssColorToSrgba(document, style.backgroundColor, opacityOf(element, rec))
    if (color[3] <= 0) return
    const bounds = element === root ? rootRect : (rec[17] ?? element.getBoundingClientRect())
    if (bounds.width <= 0 || bounds.height <= 0) return
    const zDefault = element === root ? (options.panelDepth ?? -1) : (options.rectDepth ?? 0)
    const rawRad = style.borderTopLeftRadius.split(/[\s/]/, 1)[0] ?? ''
    rects.push({
      rect: toRect(bounds),
      color,
      radius: rawRad
        ? Math.max(
            0,
            parsePx(
              rawRad,
              0,
              rawRad.endsWith('%')
                ? Math.min(bounds.width, bounds.height)
                : parsePx(style.fontSize, 16),
            ),
          ) * invScale
        : 0,
      z: depthOf(element, zDefault),
      receiveShadow: hasAttr(element, 'data-text-receive-shadow', 'data-sdf-receive-shadow'),
    })
  }
  let rootBgOnly = false
  if (
    options.includeRootBackground !== false ||
    (defaultRectAttr
      ? hasAttr(root, 'data-text-rect', 'data-sdf-rect')
      : root.matches(rectSelector))
  ) {
    captureRect(root)
    rootBgOnly = rects.length === 1
  }
  if (hasChildElements && !(multiOk && defaultRectAttr && !anyRectAttr)) {
    for (const el of root.querySelectorAll<HTMLElement>(rectSelector)) captureRect(el)
  }

  // Reserve slots for characters the DOM may show later. They produce atlas
  // entries but no instances, so nothing is drawn until the text actually uses them.
  const reserveExtra = (
    text: string | null | undefined,
    single?: FontEntry,
    owner?: Element,
  ): void => {
    if (!text) return
    for (const character of glyphClusters(text)) {
      if (/^\s$/u.test(character)) continue
      const emoji = isEmojiCandidate(character)
      const cjk = !pretext && CJK_GLYPH.test(character)
      const fonts = single ? [single] : cjk && extraCjk ? extraCjk.values() : fontEntries.values()
      for (const [font] of fonts) {
        if (!emoji && /\bemoji\b/i.test(font.family)) continue
        const own = sharedFont(font, character)
        requestKey(
          owner && cjk ? localizedFont(own, languageOf(owner)) : own,
          undefined!,
          character,
        )
      }
    }
  }
  reserveExtra(options.extraGlyphs)
  const checkExtra = (el: Element): void => {
    const rec = nodeOf(el)
    if (!rec[2] || rec[3] || hasNoBox(el, rec)) return
    const style = styleOf(el, rec)
    if (isHidden(style) || opacityOf(el, rec) <= 0) return
    reserveExtra(
      el.getAttribute(EXTRA_GLYPHS_ATTRIBUTE) ?? el.getAttribute(LEGACY_EXTRA_GLYPHS_ATTRIBUTE),
      resolveFont(style, el),
      el,
    )
  }
  if (hasAttr(root, EXTRA_GLYPHS_ATTRIBUTE, LEGACY_EXTRA_GLYPHS_ATTRIBUTE)) {
    checkExtra(root)
  }
  if (hasChildElements && !(multiOk && !anyExtraAttr)) {
    for (const el of root.querySelectorAll(EXTRA_GLYPHS_SELECTOR)) checkExtra(el)
  }

  const svgRunMotion = svgRunner?.finish() ?? false
  const rootStyle = rootRec?.[8]
  const snapshot = buildSnapshot(
    rootRect.width * invScale,
    rootRect.height * invScale,
    glyphs,
    rects,
    blockLayouts,
    Array.from(requests.values()),
    lineCount,
    (Boolean(shaping) || svgRunMotion ? SNAPSHOT_FLAG_RUN_MOTION : 0) |
      SNAPSHOT_FLAG_IMMUTABLE_DOM |
      (hasAnyDecorations ? 0 : SNAPSHOT_FLAG_NO_DECORATIONS) |
      (anyOverflowClip ? 0 : SNAPSHOT_FLAG_UNCLIPPED),
    snapGrid ? undefined : layoutScaleOf(offCssGrid, offDeviceGrid),
    root,
    rootStyle,
  )
  if (shaping) snapshot.textShaping = 'browser'
  if (snapGrid) snapshot.snapGrid = snapGrid
  if (cssDropShadow) snapshot.dropShadow = cssDropShadow
  if (cssOutline) snapshot.outline = cssOutline
  const tmpl0 = pendingTemplates[0]
  if (
    rootExplicitBlock &&
    tmpl0?.[0] === root &&
    flatOk &&
    nativeBrowser &&
    nativeCanvas &&
    root !== document.documentElement &&
    lineCount === 1 &&
    glyphs.length > 0 &&
    rects.length === 0 &&
    !anyOverflowClip &&
    rootStyle &&
    realStyles &&
    !root.id &&
    getSheetSig() !== null
  ) {
    const tmpl = tmpl0[1]
    const inl = tmpl[22]!
    const bs = tmpl[23]!
    const g0 = glyphs[0]!
    const rawStyle = root.getAttribute('style')
    const expectedAttrs = 1 + (rawStyle !== null ? 1 : 0) + (root.hasAttribute('class') ? 1 : 0)
    const nw =
      root.attributes.length === expectedAttrs
        ? nowrapLineOffset(
            root,
            rootStyle,
            bs,
            tmpl[9],
            tmpl[19],
            tmpl[21].linePitch,
            g0,
            glyphs[glyphs.length - 1]!,
            0,
            rootTop,
            rootRect.width,
            rootRect.height,
          )
        : undefined
    if (nw) {
      const ancestors: [Element, NamedNodeMap, number, string | null, string, string | null][] = []
      for (let anc = root.parentElement; anc; anc = anc.parentElement) {
        const attrs = anc.attributes
        const n = attrs.length
        ancestors.push([
          anc,
          attrs,
          n,
          n > 0 ? anc.getAttribute('style') : null,
          n > 0 ? anc.id : '',
          n > 0 ? anc.getAttribute('class') : null,
        ])
      }
      const boIdx = (tmpl[17] ? 1 : 0) | (tmpl[18] ? 2 : 0)
      const bos = new Array<number | undefined>(4)
      bos[boIdx] = g0.baselineOffset
      lastFlatCache = [
        document,
        [
          deviceScale,
          bakeSize,
          pixelsPerUnit,
          textDepth,
          textBackend ?? '',
          root.localName,
          root.className,
          root.hasAttribute('data-text-block') ? 'data-text-block' : 'data-sdf-block',
          expectedAttrs,
          rootSheetSig!,
        ],
        getCSFn,
        getContextFn,
        rootStyle,
        ancestors,
        rawStyle,
        stripStyleInsets(rawStyle ?? ''),
        inl,
        getSharedReqEntry(reqCache, inl[1], textBackend),
        bos,
        tmpl[21].linePitch,
        nw[0],
        nw[1],
        nw[2],
        rootRect.height,
        1 << boIdx,
        nw[4],
      ]
    }
  }
  if (
    multiOk &&
    (rects.length === 0 || (rootBgOnly && rects.length === 1)) &&
    !hasAnyDecorations &&
    !anyOverflowClip
  ) {
    pendingMultiRoots.set(snapshot, [root, rootRect, blocks, multiStarts!, multiEnds!])
  }
  return snapshot
}

function hasTextOutsideSvg(doc: Document, root: HTMLElement): boolean {
  const w = doc.createTreeWalker(root, SHOW_TEXT)
  for (let n = w.nextNode(); n; n = w.nextNode()) {
    const p = n.parentElement
    if (p && !p.closest('svg') && /\S/.test(n.nodeValue ?? '')) return true
  }
  return false
}

/** @internal Resolve the single cacheable block target, including plain-HTML root fallback. */
export function resolveSingleBlockTarget(
  root: HTMLElement,
  textSelector: string,
  ignoreSelector: string,
  customTextSelector: boolean,
): readonly [block: HTMLElement, rootMatchedBlock: boolean] | null {
  const isTextBlock = (el: HTMLElement): boolean =>
    textSelector === DEFAULT_TEXT_SELECTOR
      ? hasAttr(el, 'data-text-block', 'data-sdf-block')
      : el.matches(textSelector)
  if (isTextBlock(root)) {
    return root.querySelector(textSelector) === null ? [root, true] : null
  }
  if (root.childElementCount === 1) {
    const fc = root.firstElementChild as HTMLElement | null
    if (fc && isTextBlock(fc)) {
      return fc.querySelector(textSelector) === null ? [fc, false] : null
    }
  }
  if (!customTextSelector && root.querySelector(textSelector) === null) {
    const ignored =
      ignoreSelector === DEFAULT_IGNORE_SELECTOR
        ? hasAttr(root, 'data-text-ignore', 'data-sdf-ignore')
        : root.matches(ignoreSelector)
    if (!ignored) return [root, true]
  }
  return null
}
