import { glyphClusters } from './clusters.js'
import {
  DEFAULT_IGNORE_SELECTOR,
  DEFAULT_RECT_SELECTOR,
  DEFAULT_TEXT_SELECTOR,
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_UNCLIPPED,
  isImmutableCapture,
  isUnclippedSnapshot,
  snapshotFlags,
  supportsIncrementalCapture,
} from './markup.js'
import {
  DEPTH_ATTRIBUTE,
  EMPTY_NUMBERS,
  EXTRA_GLYPHS_ATTRIBUTE,
  EXTRA_GLYPHS_SELECTOR,
  LEGACY_DEPTH_ATTRIBUTE,
  LEGACY_EXTRA_GLYPHS_ATTRIBUTE,
  MAX_SHARED_FONT_CACHES,
  SINGLE_CHAR,
  allocateSnapEpoch,
  cachedBlockTemplates,
  cachedFastGlyphs,
  cachedFastWords,
  cloneGlyphSlice,
  collectDomSnapshotSync,
  computeBlockLayout,
  createMeasureEnv,
  createRangeForRead,
  createSequenceTracker,
  cssColorToSrgba,
  fastCharW,
  fastHasConsecSpace,
  fastSeenReq,
  fastWEnd,
  fastWStart,
  fastWWidth,
  fastXs,
  fontParts,
  fontRequestKey,
  fontsReadyState,
  familyLanguage,
  getSharedReqEntry,
  inset,
  isHidden,
  isNativeFn,
  kernFastWords,
  languageOf,
  offLayoutGrid,
  parsePx,
  pendingMultiRoots,
  physicalAlign,
  readFont,
  resolveSingleBlockTarget,
  runFastTextNode,
  runSlowRangeTextNode,
  scanFastWords,
  shapedRequestKey,
  shapesClusters,
  sharedReqCaches,
  sharedWidthTables,
  type BlockBox,
  type BlockStyle,
  type CachedFastTextGlyphs,
  type CachedFastWordLayout,
  type InlineStyle,
  type LayoutGrid,
  type MutableGlyph,
  type RangeSnapCtx,
  type TextShaping,
} from './snapshot.js'
import { capturedRootStyles } from './tone.js'
import { verticalMode } from './vertical.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomTextBackend,
  FontStyleSnapshot,
  GlyphLayout,
  GlyphRequest,
  TextBlockLayout,
} from '../types.js'

const STYLE_SNAP_PROPS = [
  'display',
  'visibility',
  'opacity',
  'position',
  'fontSize',
  'color',
  'lineHeight',
  'overflowX',
  'overflowY',
  'textDecorationLine',
  'textTransform',
  'cssFloat',
] as const
type StyleSnapshot = readonly string[]

type NowrapBlockMetrics = [
  lineRelLeft: number,
  lineRelTop: number,
  lineRelBottom: number,
  boxHeight: number,
  blockRelLeft: number,
  blockRelTop: number,
  blockRelWidth: number,
  blockRelHeight: number,
  autoWidth: boolean,
  /** The captured text and its width. 0 once the canvas gave the same. */
  lineWidth: number,
  text: string,
]

type RootParentMeta = readonly [
  parent: HTMLElement,
  attrCount: number,
  styleAttr: string | null,
  className: string,
  id: string,
  styleDecl: CSSStyleDeclaration,
]

type RootBgMeta = readonly [
  hasRect: boolean,
  bgColor: string,
  borderRadius: string,
  receiveShadow: boolean,
]

type MultiBlockEntry = [
  el: HTMLElement,
  tn: Text,
  s: string,
  ac: number,
  st: string | null,
  cn: string,
  id: string,
  da: string | null,
  of: boolean,
  gs: number,
  ge: number,
  lc: number,
  inl: InlineStyle,
  bs: BlockStyle,
  ss: StyleSnapshot,
  bo: number | undefined,
  bh: number,
  oc: boolean,
  od: boolean,
  rb: BlockBox,
  sd: CSSStyleDeclaration | undefined,
  nw: NowrapBlockMetrics | null,
  hc: boolean,
  language: string | undefined,
]

type MultiBlockCache = readonly [
  root: HTMLElement,
  ok: string,
  tp: string,
  fs: number,
  rbg: RootBgMeta,
  osc: unknown,
  rop: number,
  nc: boolean,
  ds: number,
  rb: readonly [
    left: number,
    top: number,
    right: number,
    bottom: number,
    width: number,
    height: number,
  ],
  rmeta: RootMeta,
  sig: string,
  rs: CSSStyleDeclaration | undefined,
  rss: StyleSnapshot | undefined,
  occ: number,
  odc: number,
  e: readonly MultiBlockEntry[],
  rm: ReadonlyMap<string, GlyphRequest>,
  bm: ReadonlyMap<HTMLElement, number>,
  rbi: boolean,
  gs: readonly [minZ: number, maxZ: number, maxSeq: number],
  rpm: RootParentMeta | null,
]

const multiBlockCaches = new WeakMap<DomLayoutSnapshot, MultiBlockCache>()
const knownRequestsByCache = new WeakMap<object, Map<string, GlyphRequest>>()
const extraReqsByCache = new WeakMap<object, readonly GlyphRequest[]>()
const incrementalSnapshots = new WeakSet<DomLayoutSnapshot>()

type SingleBlockElement = readonly [
  el: HTMLElement,
  ac: number,
  st: string | null,
  cn: string,
  id: string,
  cc: number,
  cs: CSSStyleDeclaration,
  ss: StyleSnapshot,
]

type SingleBlockRun = readonly [
  tn: Text,
  p: HTMLElement,
  s: string,
  inl: InlineStyle,
  cn: CachedFastTextGlyphs | null,
  w: CachedFastWordLayout | null,
  f: number,
  t: number,
  bo: number | undefined,
  bh: number,
  lr: Float64Array,
  lgc: Int32Array,
  lsw: Int32Array,
  lsg: Int32Array,
  sb: Float64Array,
  fl: number,
  gap: number,
  plb: number,
  fls: number,
  occ: boolean,
  odd: boolean,
]

type SingleBlockCache = readonly [
  root: HTMLElement,
  ok: string,
  tp: string,
  fs: number,
  osc: unknown,
  ds: number,
  cr: readonly [number, number, number, number, number, number],
  rm: RootMeta,
  sig: string,
  rs: CSSStyleDeclaration | undefined,
  rvs: StyleSnapshot | undefined,
  rls: string,
  rmb: boolean,
  blk: HTMLElement,
  bs: BlockStyle,
  brr: BlockBox,
  els: readonly SingleBlockElement[],
  runs: readonly SingleBlockRun[],
  rqm: ReadonlyMap<string, GlyphRequest>,
  gs: readonly [minZ: number, maxZ: number, maxSeq: number],
  occ: boolean,
  odd: boolean,
  pc: readonly [number, number, number, number],
  rbg: RootBgMeta,
]

const singleBlockCaches = new WeakMap<DomLayoutSnapshot, SingleBlockCache>()

/** @internal Localized edit metadata emitted by `collectDomSnapshotIncremental`. */
export interface SnapshotIncrementalPatch {
  readonly dirtyStart: number
  readonly dirtyOldEnd: number
  readonly dirtyNewEnd: number
  /** Ordered [start, end) pairs when clean blocks between edits retain their offsets. */
  readonly dirtyRanges?: readonly number[] | undefined
  readonly prevCount: number
  readonly newCount: number
  readonly constZ: number | null
  readonly maxSequence: number
  readonly minZ: number
  readonly maxZ: number
  readonly needsRequestRebuild: boolean
  readonly geometryOnly?: boolean
  readonly colorOnly?: boolean
}

const incrementalPatches = new WeakMap<DomLayoutSnapshot, SnapshotIncrementalPatch>()
const incrementalPatchPrevIds = new WeakMap<SnapshotIncrementalPatch, number>()
const snapshotIds = new WeakMap<DomLayoutSnapshot, number>()
let nextSnapshotId = 1

function snapshotIdOf(snapshot: DomLayoutSnapshot): number {
  let id = snapshotIds.get(snapshot)
  if (id === undefined) {
    id = nextSnapshotId++
    snapshotIds.set(snapshot, id)
  }
  return id
}

/** @internal Returns incremental patch metadata for `snapshot`, or `null` if unavailable. */
export function getIncrementalPatch(snapshot: DomLayoutSnapshot): SnapshotIncrementalPatch | null {
  return incrementalPatches.get(snapshot) ?? null
}

/** @internal Returns whether `patch` was derived directly from `prevSnapshot`. */
export function patchMatchesPrevSnapshot(
  patch: SnapshotIncrementalPatch,
  prevSnapshot: DomLayoutSnapshot | null,
): boolean {
  return (
    prevSnapshot !== null && incrementalPatchPrevIds.get(patch) === snapshotIds.get(prevSnapshot)
  )
}

/** @internal Whether `snapshot` was produced by the incremental multi-block fast path. */
export const isIncrementalSnapshot = (snapshot: DomLayoutSnapshot): boolean =>
  incrementalSnapshots.has(snapshot)

const optKeyStr = (o: DomSdfOptions): string =>
  `${o.textSelector ?? DEFAULT_TEXT_SELECTOR}\u0001${o.rectSelector ?? DEFAULT_RECT_SELECTOR}\u0001${o.ignoreSelector ?? DEFAULT_IGNORE_SELECTOR}\u0001${o.bakeSize ?? 96}\u0001${o.pixelsPerUnit ?? 1}\u0001${o.cjkLineBreaking !== false}\u0001${o.rtlReflow !== false}\u0001${shapesClusters(o)}\u0001${o.textBackend ?? 'sdf'}\u0001${o.textDepth ?? 1}\u0001${o.includeRootBackground !== false}\u0001${o.panelDepth ?? -1}\u0001${o.rectDepth ?? 0}\u0001${o.extraGlyphs ?? ''}`

function incrementalOptKey(o: DomSdfOptions): string | null {
  return supportsIncrementalCapture(o) ? optKeyStr(o) : null
}

const styleNodeIds = new WeakMap<Node, number>()
const crossOriginSheets = new WeakSet<CSSStyleSheet>()
const cachedStyleMaps = new WeakMap<Element, StyleMapLike>()
let nextStyleNodeId = 1

const cssRulesOf = (s: CSSStyleSheet): CSSRuleList | null => {
  if (crossOriginSheets.has(s)) return null
  try {
    return s.cssRules
  } catch {
    crossOriginSheets.add(s)
    return null
  }
}

function stylesheetSignature(root: Element): string {
  const rootNode = root.getRootNode() as { styleSheets?: StyleSheetList }
  const sheets = rootNode.styleSheets
  if (!sheets?.length) return '0'
  let sig = `${sheets.length}`
  for (let i = 0, len = sheets.length; i < len; i++) {
    const s = sheets[i]!
    if (s.disabled) sig += '|D'
    else {
      const rulesLen = cssRulesOf(s)?.length ?? -1
      const owner = s.ownerNode as Node | null
      let textVer = -1
      if (owner) {
        const fc = owner.firstChild
        if (fc !== null && fc === owner.lastChild && fc.nodeType === 3) {
          let id = styleNodeIds.get(fc)
          if (id === undefined) styleNodeIds.set(fc, (id = nextStyleNodeId++))
          textVer = id * 0x100000 + (fc as Text).length
        } else {
          textVer = fc === null && owner.nodeType === 1 ? 0 : (owner.textContent?.length ?? -1)
        }
      }
      sig += `|${rulesLen}:${textVer}`
    }
  }
  return sig
}

function captureStyleSnap(el: Element, s: CSSStyleDeclaration): StyleSnapshot {
  const len = STYLE_SNAP_PROPS.length
  const out = new Array<string>(len + 1)
  for (let i = 0; i < len; i++) out[i] = s[STYLE_SNAP_PROPS[i]!]
  out[len] = transformOf(el, s)
  return out
}

function sameStyleSnap(
  a: StyleSnapshot,
  el: Element,
  s: CSSStyleDeclaration,
  skipPaint = false,
): boolean {
  const len = STYLE_SNAP_PROPS.length
  for (let i = 0; i < len; i++) {
    if (skipPaint && (i === 2 || i === 5)) continue
    if (a[i] !== s[STYLE_SNAP_PROPS[i]!]) return false
  }
  return a[len] === transformOf(el, s)
}

const isFloat = (style: StyleSnapshot): boolean => !!style[11] && style[11] !== 'none'
const isAutoOrEmpty = (value: string): boolean => value === 'auto' || value === ''

interface StyleMapLike {
  get(prop: string): { toString(): string } | undefined
}
const styleMapOf = (el: HTMLElement): StyleMapLike | null => {
  let map = cachedStyleMaps.get(el)
  if (map) return map
  const fn = (el as { computedStyleMap?: () => StyleMapLike }).computedStyleMap
  if (typeof fn !== 'function') return null
  try {
    cachedStyleMaps.set(el, (map = fn.call(el)))
    return map
  } catch {
    return null
  }
}
// Resolved CSSOM dimensions can force layout. Read them only when Typed OM lacks a value.
const typedValue = (map: StyleMapLike | null, prop: string): string | undefined =>
  map?.get(prop)?.toString()
/** `transform` as computed: reading it from getComputedStyle() would force a layout. */
const transformOf = (el: Element, s: CSSStyleDeclaration): string =>
  typedValue(styleMapOf(el as HTMLElement), 'transform') ?? s.transform

const hasAttr = (el: Element, a: string, b: string): boolean =>
  el.hasAttribute(a) || el.hasAttribute(b)
const depthAttrOf = (el: Element): string | null =>
  el.getAttribute(DEPTH_ATTRIBUTE) ?? el.getAttribute(LEGACY_DEPTH_ATTRIBUTE)
const tmplPrefixOf = (h: number, left: number, ds: number, inv: number, o: DomSdfOptions): string =>
  `${h}|${left}|${ds}|${inv}|${o.bakeSize ?? 96}|${o.cjkLineBreaking !== false}|${o.rtlReflow !== false}|${o.textBackend ?? 'sdf'}|${shapesClusters(o)}`

function resolveRootInvariant(
  root: HTMLElement,
  rootStyle: CSSStyleDeclaration | undefined,
  rootRect: DOMRect,
  view: Window,
): readonly [boolean, RootParentMeta | null] {
  if (!rootStyle || rootRect.width <= 0 || rootRect.height <= 0) return [false, null]
  const val = (
    el: HTMLElement,
    s: CSSStyleDeclaration,
    m: StyleMapLike | null,
    p: 'left' | 'top' | 'right' | 'bottom' | 'width' | 'height',
  ) => typedValue(m, p) ?? (el.style[p] || s[p])
  const fixLen = (v: string, pct: boolean) =>
    v === '0' || (/^-?\d+(?:\.\d+)?(?:px|[sdl]?v[wh]|%)$/.test(v) && (pct || !v.endsWith('%')))
  const axis = (
    el: HTMLElement,
    s: CSSStyleDeclaration,
    m: StyleMapLike | null,
    a: 'left' | 'top',
    b: 'right' | 'bottom',
    d: 'width' | 'height',
    c: boolean,
    pct: boolean,
  ) => {
    const av = val(el, s, m, a)
    const bv = val(el, s, m, b)
    if (fixLen(av, pct)) {
      return (pct && fixLen(bv, pct)) || (isAutoOrEmpty(bv) && (c || fixLen(val(el, s, m, d), pct)))
    }
    return pct && isAutoOrEmpty(av) && fixLen(bv, pct) && (c || fixLen(val(el, s, m, d), pct))
  }
  const fixedBox = (
    el: HTMLElement,
    s: CSSStyleDeclaration,
    m: StyleMapLike | null,
    pct: boolean,
  ) => {
    const c = s.contain
    const hc = c === 'strict' || (c.includes('size') && c.includes('layout'))
    return (
      axis(el, s, m, 'left', 'right', 'width', hc, pct) &&
      axis(el, s, m, 'top', 'bottom', 'height', hc, pct)
    )
  }
  const rootMap = styleMapOf(root)
  if ((typedValue(rootMap, 'transform') ?? rootStyle.transform) !== 'none') return [false, null]
  const pos = rootStyle.position
  if (pos === 'fixed') return [fixedBox(root, rootStyle, rootMap, true), null]
  if (pos !== 'absolute') return [false, null]
  const parent = root.parentElement
  if (!parent) return [false, null]
  const ps = view.getComputedStyle(parent)
  const pm = styleMapOf(parent)
  if (ps.position !== 'fixed' || (typedValue(pm, 'transform') ?? ps.transform) !== 'none') {
    return [false, null]
  }
  const pFixed = fixedBox(parent, ps, pm, true)
  const pAnchored =
    pFixed ||
    (isAutoOrEmpty(val(parent, ps, pm, 'right')) &&
      isAutoOrEmpty(val(parent, ps, pm, 'bottom')) &&
      fixLen(val(parent, ps, pm, 'left'), true) &&
      fixLen(val(parent, ps, pm, 'top'), true))
  return pAnchored && fixedBox(root, rootStyle, rootMap, pFixed)
    ? [
        true,
        [
          parent,
          parent.attributes.length,
          parent.getAttribute('style'),
          parent.className,
          parent.id,
          ps,
        ],
      ]
    : [false, null]
}

/** A root as its capture found it: attribute count, style, class, id, depth, inherited language. */
type RootMeta = readonly [number, string | null, string, string, string | null, string]

const elMetaOf = (el: Element): RootMeta => [
  el.attributes.length,
  el.getAttribute('style'),
  el.className,
  el.id,
  depthAttrOf(el),
  languageOf(el),
]

const rootBgOf = (
  root: Element,
  rs: CSSStyleDeclaration | undefined,
  hasRect: boolean,
): RootBgMeta => [
  hasRect,
  rs?.backgroundColor ?? '',
  rs?.borderTopLeftRadius ?? '',
  hasAttr(root, 'data-text-receive-shadow', 'data-sdf-receive-shadow'),
]

function resolveIncRects(
  prevRects: DomLayoutSnapshot['rects'],
  rootWidth: number,
  rootHeight: number,
  invScale: number,
  dRootH: number,
  widthChanged: boolean,
  rootBg: RootBgMeta,
): DomLayoutSnapshot['rects'] | null {
  if (prevRects.length === 0 || (dRootH === 0 && !widthChanged)) return prevRects
  const rawRad = rootBg[2].split(/[\s/]/, 1)[0] ?? ''
  if (rawRad.endsWith('%')) return null
  return [{ ...prevRects[0]!, rect: [0, 0, rootWidth * invScale, rootHeight * invScale] }]
}

const applyRunBo = (
  glyphs: readonly MutableGlyph[],
  from: number,
  bo: number | undefined,
): void => {
  if (bo !== undefined) {
    for (let gi = from; gi < glyphs.length; gi++) glyphs[gi]!.baselineOffset = bo
  }
}

function scanGlyphs(
  glyphs: readonly GlyphLayout[],
  start = 0,
  end = glyphs.length,
): readonly [minZ: number, maxZ: number, maxSeq: number] {
  let minZ = Infinity
  let maxZ = -Infinity
  let maxSeq = 0
  for (let i = start; i < end; i++) {
    const g = glyphs[i]!
    if (g.z < minZ) minZ = g.z
    if (g.z > maxZ) maxZ = g.z
    if (g.sequence > maxSeq) maxSeq = g.sequence
  }
  return [minZ, maxZ, maxSeq]
}

function resolveGlyphSummary(
  prevSummary: readonly [number, number, number],
  prevCount: number,
  newCount: number,
  dirtyOldCount: number,
  dirtyNewCount: number,
  d0: number,
  d1: number,
  ds: number,
  o0: number,
  o1: number,
  os: number,
  nextGlyphs: readonly GlyphLayout[],
): readonly [minZ: number, maxZ: number, maxSeq: number] {
  if (!newCount) return [0, 0, 0]
  if (dirtyOldCount === prevCount) return [d0, d1, ds]
  const [p0, p1, ps] = prevSummary
  let n0 = p0
  let n1 = p1
  let ns = ds >= ps ? ds : os < ps ? ps : -1
  let scanZ = false
  if (prevCount && p0 === p1) {
    if (dirtyNewCount && (d0 !== p0 || d1 !== p0)) {
      n0 = Math.min(p0, d0)
      n1 = Math.max(p0, d1)
    }
  } else if (o0 > p0 && o1 < p1) {
    if (dirtyNewCount) {
      n0 = Math.min(p0, d0)
      n1 = Math.max(p1, d1)
    }
  } else {
    scanZ = true
  }
  if (scanZ || ns < 0) {
    const s = scanGlyphs(nextGlyphs)
    if (scanZ) {
      n0 = s[0]
      n1 = s[1]
    }
    if (ns < 0) ns = s[2]
  }
  return [n0, n1, ns]
}

const rawOpOf = (s: CSSStyleDeclaration): number =>
  s.opacity === '' ? 1 : Number.parseFloat(s.opacity)

function validIncEnv(
  root: HTMLElement,
  optKey: string,
  c0: HTMLElement,
  c1: string,
  fss: number,
  osc: unknown,
  ds: number,
  rm: RootMeta,
  ss: string,
  rs: CSSStyleDeclaration | undefined,
  rvs: StyleSnapshot | undefined,
  rbg: RootBgMeta,
  allowStyleDiff: boolean,
): readonly [Document, Window, unknown, string | null] | null {
  if (c0 !== root || c1 !== optKey || !root.isConnected) return null
  const doc = root.ownerDocument
  const view = doc.defaultView
  if (!view) return null
  const offscreenCtor = (view as { OffscreenCanvas?: unknown }).OffscreenCanvas
  const liveDs = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  const styleAttr = root.getAttribute('style')
  const expectedAc =
    allowStyleDiff && styleAttr !== rm[1]
      ? rm[0] + (styleAttr !== null ? 1 : 0) - (rm[1] !== null ? 1 : 0)
      : rm[0]
  if (
    offscreenCtor !== osc ||
    liveDs !== ds ||
    fontsReadyState(doc.fonts) !== fss ||
    root.attributes.length !== expectedAc ||
    (!allowStyleDiff && styleAttr !== rm[1]) ||
    root.className !== rm[2] ||
    root.id !== rm[3] ||
    depthAttrOf(root) !== rm[4] ||
    languageOf(root) !== rm[5] ||
    stylesheetSignature(root) !== ss ||
    (rs &&
      (rs.backgroundColor !== rbg[1] ||
        rs.borderTopLeftRadius !== rbg[2] ||
        hasAttr(root, 'data-text-receive-shadow', 'data-sdf-receive-shadow') !== rbg[3] ||
        (rvs && !sameStyleSnap(rvs, root, rs))))
  ) {
    return null
  }
  return [doc, view, offscreenCtor, styleAttr]
}

const bindCache = <T extends object>(
  map: WeakMap<DomLayoutSnapshot, T>,
  snap: DomLayoutSnapshot,
  nc: T,
  known?: Map<string, GlyphRequest>,
  extra?: readonly GlyphRequest[],
): void => {
  map.set(snap, nc)
  if (known) knownRequestsByCache.set(nc, known)
  if (extra) extraReqsByCache.set(nc, extra)
}

function commitIncSnapshot(
  width: number,
  height: number,
  glyphs: GlyphLayout[],
  rects: DomLayoutSnapshot['rects'],
  blocks: readonly TextBlockLayout[],
  requests: readonly GlyphRequest[],
  atlasSignature: string,
  lineCount: number,
  dirtyStart: number,
  dirtyOldEnd: number,
  dirtyNewEnd: number,
  sum: readonly [number, number, number],
  needsRequestRebuild: boolean,
  extraPatch: Partial<SnapshotIncrementalPatch> | undefined,
  prevSnapshot: DomLayoutSnapshot,
  root: HTMLElement,
  rootStyle: CSSStyleDeclaration | undefined,
): DomLayoutSnapshot {
  const prevCount = prevSnapshot.glyphs.length
  const newCount = glyphs.length
  const patch: SnapshotIncrementalPatch = {
    dirtyStart,
    dirtyOldEnd,
    dirtyNewEnd,
    prevCount,
    newCount,
    constZ: newCount === 0 ? 0 : sum[0] === sum[1] ? sum[0] : null,
    maxSequence: sum[2],
    minZ: sum[0],
    maxZ: sum[1],
    needsRequestRebuild,
    ...extraPatch,
  }
  const snapshot = {
    unclipped: true as const,
    width,
    height,
    glyphs,
    rects,
    blocks,
    requests,
    atlasSignature,
    lineCount,
  } as DomLayoutSnapshot
  snapshotFlags.set(
    snapshot,
    SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
  )
  incrementalSnapshots.add(snapshot)
  incrementalPatches.set(snapshot, patch)
  incrementalPatchPrevIds.set(patch, snapshotIdOf(prevSnapshot))
  if (rootStyle) capturedRootStyles.set(glyphs, [root, rootStyle])
  return snapshot
}

/**
 * @internal Hydrates multi-block incremental cache metadata for an already-captured `snapshot`
 * built via `collectDomSnapshot(root, options)` so the first subsequent edit hits incremental capture.
 */
function resolveNativeEnv(
  root: HTMLElement,
  options: DomSdfOptions,
): readonly [Document, Window, number, unknown, boolean, string] | null {
  const optKey = incrementalOptKey(options)
  if (optKey === null || !root.isConnected) return null
  if (
    hasAttr(root, EXTRA_GLYPHS_ATTRIBUTE, LEGACY_EXTRA_GLYPHS_ATTRIBUTE) ||
    root.querySelector(EXTRA_GLYPHS_SELECTOR) !== null
  ) {
    return null
  }
  const doc = root.ownerDocument
  const view = doc.defaultView
  if (!view) return null
  const fonts = doc.fonts as FontFaceSet | undefined
  const offscreenCtor = (view as { OffscreenCanvas?: unknown }).OffscreenCanvas
  const fontSetState =
    'CanvasRenderingContext2D' in view && offscreenCtor !== undefined && isNativeFn(offscreenCtor)
      ? fontsReadyState(fonts)
      : -1
  if (fontSetState < 0) return null
  const getContextFn = (view.HTMLCanvasElement.prototype as { getContext?: object }).getContext
  return [
    doc,
    view,
    fontSetState,
    offscreenCtor,
    !!getContextFn && !('mock' in getContextFn),
    optKey,
  ]
}

export function hydrateMultiBlockCache(
  snapshot: DomLayoutSnapshot,
  root: HTMLElement,
  options: DomSdfOptions,
): void {
  if (multiBlockCaches.has(snapshot)) return
  const pending = pendingMultiRoots.get(snapshot)
  if (!pending) return
  pendingMultiRoots.delete(snapshot)
  const [pendingRoot, rootRect, blocks, starts, ends] = pending
  if (pendingRoot !== root) return
  const env = resolveNativeEnv(root, options)
  if (!env) return
  const [, view, fontSetState, offscreenCtor, nativeCanvas, optKey] = env
  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  const invScale = 1 / pixelsPerUnit
  const deviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  const snapTmplPrefix = tmplPrefixOf(
    rootRect.height,
    rootRect.left,
    deviceScale,
    invScale,
    options,
  )
  const canNowrap = nativeCanvas && !options.reshape && !options.pixelSnap

  const blockCount = blocks.length
  if (blockCount === 0 || root.childElementCount !== blockCount) return
  const glyphs = snapshot.glyphs
  const rootStyle = capturedRootStyles.get(glyphs)?.[1] ?? view.getComputedStyle(root)
  const rootOp = rawOpOf(rootStyle) || 0
  if (rootOp <= 0) return
  const reqMap = new Map(snapshot.requests.map((r) => [r.key, r] as const))
  const styleSnaps = new Map<CSSStyleDeclaration, StyleSnapshot>()
  const nowrapChecks = new Map<CSSStyleDeclaration, readonly [boolean, boolean]>()
  const entries = new Array<MultiBlockEntry>(blockCount)
  const blockByEl = new Map<HTMLElement, number>()
  let offCssCount = 0
  let offDevCount = 0
  for (let i = 0; i < blockCount; i++) {
    const block = blocks[i]!
    if (block.parentElement !== root) return
    const tmpl = cachedBlockTemplates.get(block)
    if (tmpl?.[14] !== i || tmpl[11] !== snapTmplPrefix || !tmpl[22] || !tmpl[23] || !tmpl[24]) {
      return
    }
    const inline = tmpl[22]
    const blockStyle = tmpl[23]
    const style = tmpl[24]
    const glyphStart = starts[i]!
    const glyphEnd = ends[i]!
    let styleSnap = styleSnaps.get(style)
    const ownStyle = styleSnap ? undefined : style
    if (!styleSnap) styleSnaps.set(style, (styleSnap = captureStyleSnap(block, style)))
    if (tmpl[17]) offCssCount++
    if (tmpl[18]) offDevCount++
    blockByEl.set(block, i)
    const outOfFlow = styleSnap[3] === 'absolute' || styleSnap[3] === 'fixed'
    let nowrap: NowrapBlockMetrics | null = null
    if (
      canNowrap &&
      outOfFlow &&
      style.display === 'block' &&
      style.whiteSpace === 'nowrap' &&
      style.direction === 'ltr' &&
      !blockStyle[6] &&
      !blockStyle[9] &&
      styleSnap[STYLE_SNAP_PROPS.length] === 'none' &&
      style.writingMode === 'horizontal-tb' &&
      (style.textIndent === '0px' || style.textIndent === '0') &&
      style.textTransform === 'none' &&
      !inline[13] &&
      inline[11] === 0 &&
      inline[1].kerning !== 'none' &&
      inline[1].featureSettings === 'normal' &&
      !/caps|unicase/i.test(inline[1].variant) &&
      tmpl[20] === 1 &&
      glyphEnd > glyphStart &&
      tmpl[19] > 0 &&
      tmpl[9].length > 0 &&
      tmpl[9].charCodeAt(0) > 32 &&
      tmpl[9].charCodeAt(tmpl[9].length - 1) > 32
    ) {
      let validNowrap: boolean
      let autoWidth: boolean
      const bInlineStyle = block.style
      const canCacheCheck =
        bInlineStyle.right === '' &&
        bInlineStyle.bottom === '' &&
        bInlineStyle.width === '' &&
        bInlineStyle.minWidth === '' &&
        bInlineStyle.maxWidth === '' &&
        bInlineStyle.left !== '' &&
        bInlineStyle.top !== ''
      const cachedCheck = canCacheCheck ? nowrapChecks.get(style) : undefined
      if (cachedCheck !== undefined) {
        ;[validNowrap, autoWidth] = cachedCheck
      } else {
        const blockMap = styleMapOf(block)
        validNowrap =
          (typedValue(blockMap, 'right') ?? style.right) === 'auto' &&
          (typedValue(blockMap, 'bottom') ?? style.bottom) === 'auto' &&
          (typedValue(blockMap, 'left') ?? style.left) !== 'auto' &&
          (typedValue(blockMap, 'top') ?? style.top) !== 'auto'
        const minW = typedValue(blockMap, 'min-width') ?? style.minWidth
        autoWidth =
          isAutoOrEmpty(typedValue(blockMap, 'width') ?? bInlineStyle.width) &&
          (minW === '0px' || minW === 'auto') &&
          (typedValue(blockMap, 'max-width') ?? style.maxWidth) === 'none'
        if (canCacheCheck) nowrapChecks.set(style, [validNowrap, autoWidth])
      }
      if (validNowrap) {
        const g0 = glyphs[glyphStart]!
        const gLast = glyphs[glyphEnd - 1]!
        const lineRelLeft = g0.originX * pixelsPerUnit
        const lineRelBottom = rootRect.height - g0.lineBottom * pixelsPerUnit
        const lineRelTop = lineRelBottom - tmpl[19]
        const prevLineW = (gLast.originX + gLast.advance - g0.originX) * pixelsPerUnit
        const inL = blockStyle[2]
        const contentW = tmpl[10][2] - inL - blockStyle[3]
        const expLeft =
          tmpl[10][0] +
          inL +
          (blockStyle[8] === 'center'
            ? (contentW - prevLineW) / 2
            : blockStyle[8] === 'right'
              ? contentW - prevLineW
              : 0)
        if (
          Math.abs(lineRelLeft - expLeft) <= 0.5 &&
          (autoWidth
            ? Math.abs(prevLineW - contentW) <= 0.5 &&
              !style.getPropertyValue('translate').includes('%')
            : // Text that fills its box may have given it its width.
              blockStyle[8] === 'left' || prevLineW < contentW - 0.5)
        ) {
          nowrap = [
            lineRelLeft,
            lineRelTop,
            lineRelBottom,
            tmpl[19],
            tmpl[10][0],
            tmpl[10][1],
            tmpl[10][2],
            tmpl[10][3],
            autoWidth,
            autoWidth ? contentW : prevLineW,
            tmpl[9],
          ]
        }
      }
    }
    entries[i] = [
      block,
      tmpl[8],
      tmpl[9],
      block.attributes.length,
      block.getAttribute('style'),
      block.className,
      block.id,
      tmpl[25] ? depthAttrOf(block) : null,
      outOfFlow,
      glyphStart,
      glyphEnd,
      tmpl[20],
      inline,
      blockStyle,
      styleSnap,
      glyphEnd > glyphStart ? glyphs[glyphStart]!.baselineOffset : undefined,
      tmpl[19],
      tmpl[17],
      tmpl[18],
      tmpl[10],
      ownStyle,
      nowrap,
      block.hasAttribute('class'),
      tmpl[26],
    ]
  }
  const [rootBoxInvariant, rootParentMeta] = resolveRootInvariant(root, rootStyle, rootRect, view)
  const extraRequests = collectExtraRequests(options.extraGlyphs, reqMap)
  const cache: MultiBlockCache = [
    root,
    optKey,
    snapTmplPrefix,
    fontSetState,
    rootBgOf(root, rootStyle, snapshot.rects.length === 1),
    offscreenCtor,
    rootOp,
    nativeCanvas,
    deviceScale,
    [rootRect.left, rootRect.top, rootRect.right, rootRect.bottom, rootRect.width, rootRect.height],
    elMetaOf(root),
    stylesheetSignature(root),
    rootStyle,
    captureStyleSnap(root, rootStyle),
    offCssCount,
    offDevCount,
    entries,
    reqMap,
    blockByEl,
    rootBoxInvariant,
    glyphs.length ? scanGlyphs(glyphs) : [0, 0, 0],
    rootParentMeta,
  ]
  bindCache(multiBlockCaches, snapshot, cache, undefined, extraRequests)
}

const incGlyph = (
  glyphKey: string,
  fontSize: number,
  originX: number,
  lineBottom: number,
  advance: number,
  block: number,
  breakBefore: MutableGlyph['breakBefore'],
  clip: MutableGlyph['clip'],
  color: MutableGlyph['color'],
  sequence: number,
  z: number,
  baselineOffset: number | undefined,
): MutableGlyph => ({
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
  baselineOffset: baselineOffset as unknown as number,
})

const fillSuffixBounds = (
  sb: Float64Array,
  lr: Float64Array,
  fromLine: number,
  sMinL: number,
  sMaxR: number,
  sMinT: number,
  sMaxB: number,
): void => {
  for (let m = fromLine; m >= 0; m--) {
    const j = m * 4
    const ml = lr[j]!
    const mt = lr[j + 1]!
    const mb = lr[j + 2]!
    const mr = ml + lr[j + 3]!
    if (ml < sMinL) sMinL = ml
    if (mr > sMaxR) sMaxR = mr
    if (mt < sMinT) sMinT = mt
    if (mb > sMaxB) sMaxB = mb
    sb[j] = sMinL
    sb[j + 1] = sMaxR
    sb[j + 2] = sMinT
    sb[j + 3] = sMaxB
  }
}

const fixPrevAdv = (pg: MutableGlyph | undefined, ox: number, dec: boolean): void => {
  if (!pg || pg.shapeGroup !== undefined) return
  const na = ox - pg.originX
  const sd = dec && pg.decorationWidth === undefined
  if (na !== pg.advance || sd) {
    if (sd) pg.decorationWidth = pg.advance
    pg.advance = na
  }
}

const kernWords = (
  wc: number,
  ws: Int32Array,
  we: Int32Array,
  ww: Float64Array,
  xs: Float64Array,
  cw: Float64Array,
  lf: string,
  ls: number,
  w: Map<string, number>,
  pw: Map<number, number>,
  txt: string,
  me: ReturnType<typeof createMeasureEnv>,
  measure?: ReturnType<typeof createMeasureEnv>[1],
): void => kernFastWords(wc, ws, we, ww, xs, cw, lf, ls, w, pw, txt, me[3], measure)

/** The cached line of a label that moved: an edit of the label alone is drawn from it. */
const movedLine = (line: NowrapBlockMetrics | null, dy: number): NowrapBlockMetrics | null => {
  if (!line || dy === 0) return line
  const moved: NowrapBlockMetrics = [...line]
  moved[1] += dy
  moved[2] += dy
  moved[5] += dy
  return moved
}

function runZeroLayoutNowrapBlock(
  entry: MultiBlockEntry,
  bi: number,
  textData: string,
  rootLeft: number,
  rootTop: number,
  liveRootBottom: number,
  pixelsPerUnit: number,
  invScale: number,
  me: ReturnType<typeof createMeasureEnv>,
  dirtyRequests: Map<string, GlyphRequest>,
  requestKey: RangeSnapCtx[55],
) {
  const m = entry[21]!
  const len = textData.length
  if (len === 0 || textData.charCodeAt(0) <= 32 || textData.charCodeAt(len - 1) <= 32) return null
  const inline = entry[12]
  const [
    ,
    font,
    keys,
    asciiKeys,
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
  ] = inline
  const spaceCss =
    asciiWidths[32]! >= 0 ? asciiWidths[32]! : (asciiWidths[32] = me[1](layoutFont, ' '))
  const spaceAdvanceCss = spaceCss + letterSpacing
  let wordCount = 0
  const widthOf = (text: string): number => {
    wordCount = scanFastWords(text, layoutFont, letterSpacing, widths, asciiWidths, me[2])
    if (wordCount <= 0 || fastHasConsecSpace) return 0
    kernWords(
      wordCount,
      fastWStart,
      fastWEnd,
      fastWWidth,
      fastXs,
      fastCharW,
      layoutFont,
      letterSpacing,
      widths,
      pairWidths,
      text,
      me,
      me[6]() ? me[1] : undefined,
    )
    let width = (wordCount - 1) * spaceAdvanceCss
    for (let w = 0; w < wordCount; w++) width += fastWWidth[w]!
    return width
  }
  // The canvas knows no scale and no zoom: where it gives another width, the page has to be read.
  if (m[9] && Math.abs(widthOf(m[10]) - m[9]) > 0.05) return (entry[21] = null)
  m[9] = 0
  const lineW = widthOf(textData)
  if (lineW <= 0) return null

  const bs = entry[13]
  const inL = bs[2]
  const inR = bs[3]
  const align = bs[7]
  const lastAlign = bs[8]
  const relWidth = m[8] ? lineW + inL + inR : m[6]
  const contentW = relWidth - inL - inR
  if (lastAlign !== 'left' && lineW > contentW - 0.5) return null
  const blockLeftCss = rootLeft + m[4]
  const blockTopCss = rootTop + m[5]
  const blockBottomCss = blockTopCss + m[7]
  const pLeft =
    blockLeftCss +
    inL +
    (m[8]
      ? 0
      : lastAlign === 'center'
        ? (contentW - lineW) / 2
        : lastAlign === 'right'
          ? contentW - lineW
          : 0)
  const pTop = rootTop + m[1]
  const pBottom = rootTop + m[2]
  const pRight = pLeft + lineW
  const relRect: BlockBox = [m[4], m[5], relWidth, m[7]]
  const layoutClip: [number, number, number, number] = [
    m[4] * invScale,
    (liveRootBottom - blockBottomCss) * invScale,
    (m[4] + relWidth) * invScale,
    (liveRootBottom - blockTopCss) * invScale,
  ]
  const minLeft = Math.min(blockLeftCss, pLeft)
  const maxRight = Math.max(blockLeftCss + relWidth, pRight)
  const minTop = Math.min(blockTopCss, pTop)
  const maxBottom = Math.max(blockBottomCss, pBottom)
  const clip: [number, number, number, number] = [
    (minLeft - rootLeft) * invScale,
    (liveRootBottom - maxBottom) * invScale,
    (maxRight - rootLeft) * invScale,
    (liveRootBottom - minTop) * invScale,
  ]

  const glyphCount = len - (wordCount - 1)
  const dirtyGlyphs = new Array<MutableGlyph>(glyphCount)
  const reqList: GlyphRequest[] = []
  const seenReq = glyphCount > 16 ? (fastSeenReq.clear(), fastSeenReq) : null
  const lineBottom = (liveRootBottom - pBottom) * invScale
  const bo = entry[15]
  let penCss = pLeft
  let seq = 0
  let gi = 0
  let prevGlyph: MutableGlyph | undefined
  for (let w = 0; w < wordCount; w++) {
    const firstWord = w === 0
    if (!firstWord) penCss += spaceAdvanceCss
    const ws = fastWStart[w]!
    const we = fastWEnd[w]!
    for (let ci = ws; ci < we; ci++) {
      const c0 = textData.charCodeAt(ci)
      const key = requestKey(font, keys, c0 < 128 ? SINGLE_CHAR[c0]! : textData[ci]!, asciiKeys)
      pushUniqueReq(reqList, seenReq, dirtyRequests.get(key)!)

      const originX = (penCss + fastXs[ci]! - rootLeft) * invScale
      const advance = (fastCharW[ci]! + letterSpacing) * invScale
      const isWordStart = ci === ws
      fixPrevAdv(prevGlyph, originX, !firstWord && isWordStart)
      const glyph = incGlyph(
        key,
        fontSize,
        originX,
        lineBottom,
        advance,
        bi,
        isWordStart ? 'soft' : 'none',
        clip,
        color,
        seq++,
        z,
        bo,
      )
      dirtyGlyphs[gi++] = glyph
      prevGlyph = glyph
    }
    penCss += fastWWidth[w]!
  }

  const blockLayout = computeBlockLayout(
    dirtyGlyphs,
    0,
    layoutClip[0] + inL * invScale,
    layoutClip[2] - layoutClip[0] - (inL + inR) * invScale,
    layoutClip,
    bs[10],
    pixelsPerUnit,
    invScale,
    false,
    align,
    lastAlign,
    false,
    bs,
  )
  return [dirtyGlyphs, relRect, clip, blockLayout, m[3], reqList.length > 0 ? reqList : []] as const
}

const layoutStyleSig = (s: CSSStyleDeclaration): string =>
  `${s.fontFamily}|${s.fontWeight}|${s.fontStyle}|${s.fontStretch}|${s.fontVariant}|${s.fontKerning}|${s.fontFeatureSettings}|${s.fontVariationSettings}|${s.fontOpticalSizing}|${s.letterSpacing}|${s.wordSpacing}|${s.whiteSpace}|${s.textAlign}|${s.textAlignLast}|${s.direction}`

function buildInlineFromStyle(
  document: Document,
  style: CSSStyleDeclaration,
  opacity: number,
  bakeSize: number,
  invScale: number,
  textDepth: number,
  textBackend: DomTextBackend | undefined,
  me: ReturnType<typeof createMeasureEnv>,
  element: Element,
): InlineStyle {
  const parts = fontParts(style)
  const [font, layoutFont] = readFont(style, parts, bakeSize, familyLanguage(parts[0], element))
  const size = font.size
  let wt = sharedWidthTables.get(layoutFont)
  if (!wt) {
    if (sharedWidthTables.size >= MAX_SHARED_FONT_CACHES) sharedWidthTables.clear()
    wt = [new Map<string, number>(), new Float64Array(128).fill(-1), new Map<number, number>()]
    sharedWidthTables.set(layoutFont, wt)
  }
  const [widths, asciiWidths, pairWidths] = wt
  const space = me[2](layoutFont, widths, asciiWidths, ' ')
  const shared = getSharedReqEntry(sharedReqCaches, font, textBackend)
  const spacing = parsePx(style.letterSpacing, 0, size)
  const wordSpacing = parsePx(style.wordSpacing, 0, size)
  const whiteSpace = style.whiteSpace
  return [
    [],
    font,
    undefined!,
    shared[3],
    shared[4],
    size * invScale,
    layoutFont,
    widths,
    asciiWidths,
    pairWidths,
    spacing,
    wordSpacing,
    space && (space + spacing + wordSpacing) * invScale,
    whiteSpace !== 'normal' && /pre(?!-l)|bre/.test(whiteSpace),
    whiteSpace === 'pre-line',
    cssColorToSrgba(document, style.color, opacity),
    textDepth,
    null,
    `${layoutFont}|${spacing}|${wordSpacing}|${style.direction}`,
  ]
}

const sameBox4 = (
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): boolean => a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3]

const rectToClip = (
  r: DOMRect,
  rootLeft: number,
  liveRootBottom: number,
  invScale: number,
): [number, number, number, number] => [
  (r.left - rootLeft) * invScale,
  (liveRootBottom - r.bottom) * invScale,
  (r.right - rootLeft) * invScale,
  (liveRootBottom - r.top) * invScale,
]

function makeIncGrid(trackBlock: boolean, rootLeft: number, deviceScale: number) {
  const absRootLeft = Math.abs(rootLeft)
  const scale64Device = 64 * deviceScale
  const grid: LayoutGrid = [false, trackBlock, false, false]
  const offBox = (l: number, w: number, scale64: number): boolean =>
    offLayoutGrid(l, rootLeft, scale64, absRootLeft) ||
    offLayoutGrid(l + w, rootLeft, scale64, absRootLeft)
  const trackLayoutGrid = (l: number, w: number): void => {
    if (!grid[2] && offBox(l, w, 64)) grid[2] = true
    if (deviceScale !== 1 && !grid[3] && offBox(l, w, scale64Device)) grid[3] = true
    if (grid[2] && (deviceScale === 1 || grid[3])) grid[0] = true
  }
  return [grid, trackLayoutGrid] as const
}

function collectExtraRequests(
  extraGlyphs: string | undefined,
  reqMap: ReadonlyMap<string, GlyphRequest>,
): readonly GlyphRequest[] | undefined {
  if (!extraGlyphs) return undefined
  // Keep each localized variant, without rebuilding keys from the base inline font.
  const chars = new Set(glyphClusters(extraGlyphs))
  return Array.from(reqMap.values()).filter(
    (r) => !r.shaping && !r.rotation && chars.has(r.character),
  )
}

function rebuildIncrementalRequests(
  nextGlyphs: readonly GlyphLayout[],
  fallbackKnown: ReadonlyMap<string, GlyphRequest>,
  extraRequests?: readonly GlyphRequest[],
): readonly [readonly GlyphRequest[], string, ReadonlyMap<string, GlyphRequest>] {
  const reqMap = new Map<string, GlyphRequest>()
  if (extraRequests) for (const r of extraRequests) reqMap.set(r.key, r)
  let prevKey = ''
  for (let i = 0, n = nextGlyphs.length; i < n; i++) {
    const key = nextGlyphs[i]!.glyphKey
    if (key === prevKey) continue
    prevKey = key
    if (!reqMap.has(key)) {
      const req = fallbackKnown.get(key)
      if (req) reqMap.set(key, req)
    }
  }
  const sorted = Array.from(reqMap.values()).sort((a, b) =>
    a.key < b.key ? -1 : a.key > b.key ? 1 : 0,
  )
  const keys = new Array<string>(sorted.length)
  for (let i = 0; i < sorted.length; i++) keys[i] = sorted[i]!.key
  return [sorted, keys.join('\u0001'), reqMap]
}

function makeIncRequestKey(
  requestMap: ReadonlyMap<string, GlyphRequest>,
  ensureKnown: () => Map<string, GlyphRequest>,
  dirtyRequests: Map<string, GlyphRequest> | null,
  textBackend: DomTextBackend | undefined,
  onNewReq?: (req: GlyphRequest) => void,
  snapEpoch?: number,
) {
  let lastEpochFont: FontStyleSnapshot | undefined
  let lastEpochArr: Int32Array | undefined
  return (
    font: FontStyleSnapshot,
    keys: Map<string, string> | undefined,
    character: string,
    asciiKeys?: (string | undefined)[],
    shaping?: TextShaping,
  ): string => {
    const code = asciiKeys && character.length === 1 ? character.charCodeAt(0) : -1
    let key = shaping
      ? shapedRequestKey(fontRequestKey(font, textBackend), character, shaping)
      : code >= 0 && code < 128
        ? asciiKeys![code]
        : keys?.get(character)
    if (key === undefined) {
      key = `${fontRequestKey(font, textBackend)}\u0000${character}`
      if (asciiKeys && code >= 0 && code < 128) asciiKeys[code] = key
      else keys?.set(character, key)
    }
    let req = requestMap.get(key)
    if (req) {
      if (snapEpoch && !shaping && code >= 0 && code < 128) {
        if (font !== lastEpochFont) {
          lastEpochFont = font
          lastEpochArr = getSharedReqEntry(sharedReqCaches, font, textBackend)[4]
        }
        lastEpochArr![code] = snapEpoch
      }
    } else {
      const known = ensureKnown()
      req = known.get(key)
      if (!req) {
        req = shaping ? { key, character, font, shaping } : { key, character, font }
        known.set(key, req)
      }
      onNewReq?.(req)
    }
    if (dirtyRequests && !dirtyRequests.has(key)) dirtyRequests.set(key, req)
    return key
  }
}

const pushUniqueReq = (
  reqList: GlyphRequest[],
  seenReq: Set<string> | null,
  req: GlyphRequest,
): void => {
  if (seenReq) {
    if (!seenReq.has(req.key)) {
      seenReq.add(req.key)
      reqList.push(req)
    }
  } else if (!reqList.some((r) => r.key === req.key)) {
    reqList.push(req)
  }
}

function makeIncRangeCtx(
  options: DomSdfOptions,
  snapEpoch: number | undefined,
  rootLeft: number,
  rootTop: number,
  rootBottom: number,
  invScale: number,
  nativeCanvas: boolean,
  deviceScale: number,
  tmplPrefix: string,
  range: Range,
  glyphs: MutableGlyph[],
  requests: Map<string, GlyphRequest>,
  grid: LayoutGrid,
  me: ReturnType<typeof createMeasureEnv>,
  st: ReturnType<typeof createSequenceTracker>,
  block: Element,
  blockIndex: number,
  blockStyle: BlockStyle,
  relBlockRect: BlockBox,
  clip: [number, number, number, number],
  blockRect: DOMRect,
  trackLayoutGrid: (left: number, width: number) => void,
  requestKey: RangeSnapCtx[55],
): RangeSnapCtx {
  return [
    options,
    snapEpoch,
    rootLeft,
    rootTop,
    rootBottom,
    invScale,
    true,
    true,
    nativeCanvas,
    true,
    true,
    deviceScale,
    tmplPrefix,
    range,
    glyphs,
    requests,
    EMPTY_NUMBERS,
    EMPTY_NUMBERS,
    [],
    [],
    new Map(),
    grid,
    [],
    [],
    me,
    st,
    snapEpoch === undefined,
    -1,
    block,
    blockIndex,
    blockStyle,
    undefined,
    relBlockRect,
    clip,
    blockStyle[7],
    blockStyle[6],
    blockStyle[9],
    true,
    0,
    false,
    true,
    false,
    0,
    '',
    false,
    0,
    0,
    0,
    false,
    blockRect.left,
    blockRect.right,
    blockRect.top,
    blockRect.bottom,
    0,
    trackLayoutGrid,
    requestKey,
  ]
}

function makeSingleRunFromNode(
  tn: Text,
  parent: HTMLElement,
  inline: InlineStyle,
  cachedNode: CachedFastTextGlyphs,
  from: number,
  to: number,
  bo: number | undefined,
  rootLeft: number,
  deviceScale: number,
): SingleBlockRun | null {
  const lineCounts = cachedNode[20]
  const lineLen = lineCounts.length
  const lineRects = cachedNode[18]
  const word = cachedNode[8]
  const lineStartWords = new Int32Array(lineLen)
  const lineStartGlyphs = new Int32Array(lineLen)
  const suffixBounds = new Float64Array(lineLen * 4)
  let wi = 0
  let gCursor = from
  for (let li = 0; li < lineLen; li++) {
    lineStartWords[li] = wi
    lineStartGlyphs[li] = gCursor
    let rem = lineCounts[li]!
    gCursor += rem
    while (rem > 0 && wi < word[3]) {
      rem -= word[9][wi]! - word[8][wi]!
      wi++
    }
    if (rem !== 0) return null
  }
  if (gCursor !== to) return null
  fillSuffixBounds(suffixBounds, lineRects, lineLen - 1, Infinity, -Infinity, Infinity, -Infinity)
  const [grid, track] = makeIncGrid(false, rootLeft, deviceScale)
  for (let li = 0; li < lineLen; li++) track(lineRects[li * 4]!, lineRects[li * 4 + 3]!)
  return [
    tn,
    parent,
    tn.data,
    inline,
    cachedNode,
    word,
    from,
    to,
    bo,
    cachedNode[19],
    lineRects,
    lineCounts,
    lineStartWords,
    lineStartGlyphs,
    suffixBounds,
    cachedNode[14],
    cachedNode[15],
    cachedNode[16],
    cachedNode[17],
    grid[2],
    grid[3],
  ]
}

export function hydrateSingleBlockCache(
  snapshot: DomLayoutSnapshot,
  root: HTMLElement,
  options: DomSdfOptions,
): void {
  if (singleBlockCaches.has(snapshot) || multiBlockCaches.has(snapshot)) return
  if (
    snapshot.blocks.length !== 1 ||
    snapshot.rects.length > 1 ||
    !isUnclippedSnapshot(snapshot) ||
    ((snapshotFlags.get(snapshot) ?? 0) & SNAPSHOT_FLAG_NO_DECORATIONS) === 0 ||
    pendingMultiRoots.has(snapshot)
  ) {
    return
  }
  const env = resolveNativeEnv(root, options)
  if (!env) return
  const [doc, view, fontSetState, offscreenCtor, nativeCanvas, optKey] = env
  if (!nativeCanvas) return
  const textSelector = options.textSelector ?? DEFAULT_TEXT_SELECTOR
  const rectSelector = options.rectSelector ?? DEFAULT_RECT_SELECTOR
  const ignoreSelector = options.ignoreSelector ?? DEFAULT_IGNORE_SELECTOR
  const matchSel = (el: HTMLElement, sel: string, def: string, a: string, b: string) =>
    sel === def ? hasAttr(el, a, b) : el.matches(sel)
  if (
    snapshot.rects.length === 1 &&
    options.includeRootBackground === false &&
    !matchSel(root, rectSelector, DEFAULT_RECT_SELECTOR, 'data-text-rect', 'data-sdf-rect')
  ) {
    return
  }
  const target = resolveSingleBlockTarget(
    root,
    textSelector,
    ignoreSelector,
    options.textSelector !== undefined,
  )
  if (!target) return
  const [block, rootMatchedBlock] = target
  const bakeSize = options.bakeSize ?? 96
  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  const invScale = 1 / pixelsPerUnit
  const deviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  const rootRect = root.getBoundingClientRect()
  if (rootRect.width <= 0 || rootRect.height <= 0) return
  if (
    Math.abs(rootRect.width * invScale - snapshot.width) > 1e-3 ||
    Math.abs(rootRect.height * invScale - snapshot.height) > 1e-3
  ) {
    return
  }
  const tmplPrefix = tmplPrefixOf(rootRect.height, rootRect.left, deviceScale, invScale, options)
  const blockRect = block === root ? rootRect : block.getBoundingClientRect()
  if (blockRect.width <= 0 || blockRect.height <= 0) return
  const glyphs = snapshot.glyphs
  const rootStyle = capturedRootStyles.get(glyphs)?.[1] ?? view.getComputedStyle(root)
  const blockCssStyle = block === root ? rootStyle : view.getComputedStyle(block)
  const overflow = blockCssStyle.overflow
  const overflowX = blockCssStyle.overflowX || overflow || 'visible'
  const overflowY = blockCssStyle.overflowY || overflow || 'visible'
  if (overflowX !== 'visible' || overflowY !== 'visible') return
  const rtl = blockCssStyle.direction === 'rtl'
  if (rtl || verticalMode(blockCssStyle.writingMode, blockCssStyle.textOrientation)) return
  const align = physicalAlign(blockCssStyle.textAlign, false)
  const lastValue = blockCssStyle.textAlignLast
  const lastAlign = physicalAlign(
    lastValue && lastValue !== 'auto' ? lastValue : align === 'justify' ? '' : align,
    false,
  )
  if (align === 'justify' || lastAlign === 'justify') return
  const blockStyle: BlockStyle = [
    overflowX,
    overflowY,
    inset(blockCssStyle, 'Left'),
    inset(blockCssStyle, 'Right'),
    inset(blockCssStyle, 'Top'),
    blockCssStyle.textIndent,
    false,
    align,
    lastAlign,
    false,
    blockCssStyle.lineHeight,
  ]
  const rootOp = rawOpOf(rootStyle) || 0
  if (rootOp <= 0) return
  const elements: SingleBlockElement[] = []
  const textNodes: Text[] = []
  const opByEl = new Map<Element, number>()
  opByEl.set(root, rootOp)
  const styleByEl = new Map<Element, CSSStyleDeclaration>()
  styleByEl.set(root, rootStyle)
  styleByEl.set(block, blockCssStyle)

  const checkElement = (el: HTMLElement, parentOp: number): boolean => {
    if (
      el.tagName === 'BR' ||
      el.localName === 'svg' ||
      el.localName === 'details' ||
      hasAttr(el, DEPTH_ATTRIBUTE, LEGACY_DEPTH_ATTRIBUTE) ||
      hasAttr(el, EXTRA_GLYPHS_ATTRIBUTE, LEGACY_EXTRA_GLYPHS_ATTRIBUTE) ||
      (el !== root &&
        matchSel(el, rectSelector, DEFAULT_RECT_SELECTOR, 'data-text-rect', 'data-sdf-rect')) ||
      matchSel(el, ignoreSelector, DEFAULT_IGNORE_SELECTOR, 'data-text-ignore', 'data-sdf-ignore')
    ) {
      return false
    }
    const style = styleByEl.get(el) ?? view.getComputedStyle(el)
    styleByEl.set(el, style)
    if (
      style.display === 'none' ||
      style.contentVisibility === 'hidden' ||
      isHidden(style) ||
      (style.textTransform && style.textTransform !== 'none')
    ) {
      return false
    }
    const decLine = style.textDecorationLine || style.textDecoration
    if (decLine && decLine !== 'none' && /underline|overline|line-through/.test(decLine)) {
      return false
    }
    const op = el === root ? rootOp : (rawOpOf(style) || 0) * parentOp
    if (op <= 0) return false
    opByEl.set(el, op)
    elements.push([
      el,
      el.attributes.length,
      el.getAttribute('style'),
      el.className,
      el.id,
      el.childNodes.length,
      style,
      captureStyleSnap(el, style),
    ])
    return true
  }

  const walkParentOp = block === root ? 1 : rootOp
  if (!checkElement(block, walkParentOp)) return
  let node: Node | null = block.firstChild
  while (node) {
    if (node.nodeType === 1) {
      const el = node as HTMLElement
      const pOp = opByEl.get(el.parentElement!) ?? walkParentOp
      if (!checkElement(el, pOp)) return
      if (el.firstChild) {
        node = el.firstChild
        continue
      }
    } else if (node.nodeType === 3) {
      textNodes.push(node as Text)
    } else if (node.nodeType !== 8) {
      return
    }
    while (node && node !== block && !node.nextSibling) node = node.parentNode
    node = node && node !== block ? node.nextSibling : null
  }
  if (textNodes.length === 0) return

  const me = createMeasureEnv(doc, view, true, true)
  const textDepth = options.textDepth ?? 1
  const textBackend = options.textBackend
  const inlineByEl = new Map<HTMLElement, InlineStyle>()
  const runs: SingleBlockRun[] = []
  let cursor = 0
  let offCssGrid = false
  let offDevGrid = false
  const isSingleNodeTmpl = textNodes.length === 1
  const tmpl = isSingleNodeTmpl ? cachedBlockTemplates.get(block) : undefined
  for (const tn of textNodes) {
    const parent = tn.parentElement
    if (!parent) return
    if (isSingleNodeTmpl && tmpl?.[8] === tn && tmpl[11] === tmplPrefix && tmpl[22]) {
      if (tmpl[5] !== 0 || tmpl[6] !== glyphs.length) return
      const word = cachedFastWords.get(tn) ?? null
      offCssGrid ||= tmpl[17]
      offDevGrid ||= tmpl[18]
      runs.push([
        tn,
        parent,
        tmpl[9],
        tmpl[22],
        null,
        word,
        tmpl[5],
        tmpl[6],
        tmpl[7],
        tmpl[19],
        new Float64Array(0),
        new Int32Array(0),
        new Int32Array(0),
        new Int32Array(0),
        new Float64Array(0),
        0,
        0,
        0,
        0,
        tmpl[17],
        tmpl[18],
      ])
      cursor = tmpl[6]
      continue
    }
    const cachedNode = cachedFastGlyphs.get(tn)
    if (cachedNode?.[10] !== tmplPrefix || cachedNode[5] !== cursor) return
    let inl = inlineByEl.get(parent)
    if (!inl) {
      const pStyle = styleByEl.get(parent)!
      const pOp = opByEl.get(parent)!
      inl = buildInlineFromStyle(
        doc,
        pStyle,
        pOp,
        bakeSize,
        invScale,
        textDepth,
        textBackend,
        me,
        parent,
      )
      inlineByEl.set(parent, inl)
    }
    const builtRun = makeSingleRunFromNode(
      tn,
      parent,
      inl,
      cachedNode,
      cachedNode[5],
      cachedNode[6],
      cachedNode[7],
      rootRect.left,
      deviceScale,
    )
    if (!builtRun) return
    offCssGrid ||= builtRun[19]
    offDevGrid ||= builtRun[20]
    runs.push(builtRun)
    cursor = cachedNode[6]
  }
  if (cursor !== glyphs.length) return

  const reqMap = new Map(snapshot.requests.map((r) => [r.key, r] as const))
  const extraRequests = collectExtraRequests(options.extraGlyphs, reqMap)
  const g0Clip = glyphs[0]?.clip ?? [0, 0, 0, 0]
  const nextCache: SingleBlockCache = [
    root,
    optKey,
    tmplPrefix,
    fontSetState,
    offscreenCtor,
    deviceScale,
    [rootRect.left, rootRect.top, rootRect.right, rootRect.bottom, rootRect.width, rootRect.height],
    elMetaOf(root),
    stylesheetSignature(root),
    rootStyle,
    captureStyleSnap(root, rootStyle),
    layoutStyleSig(rootStyle),
    rootMatchedBlock,
    block,
    blockStyle,
    [
      blockRect.left - rootRect.left,
      blockRect.top - rootRect.top,
      blockRect.width,
      blockRect.height,
    ],
    elements,
    runs,
    reqMap,
    glyphs.length ? scanGlyphs(glyphs) : [0, 0, 0],
    offCssGrid,
    offDevGrid,
    [g0Clip[0], g0Clip[1], g0Clip[2], g0Clip[3]],
    rootBgOf(root, rootStyle, snapshot.rects.length === 1),
  ]
  bindCache(singleBlockCaches, snapshot, nextCache, undefined, extraRequests)
}

/** @internal Hydrates incremental cache for single- or multi-block snapshots. */
export function hydrateCache(
  snapshot: DomLayoutSnapshot,
  root: HTMLElement,
  options: DomSdfOptions,
): void {
  // Vertical text is captured whole, column by column.
  if (snapshot.blocks.some((block) => block.vertical)) return
  if (snapshot.blocks.length > 1) hydrateMultiBlockCache(snapshot, root, options)
  else if (snapshot.blocks.length === 1) hydrateSingleBlockCache(snapshot, root, options)
}

/**
 * @internal Incremental multi-block or single-block capture that re-measures only dirty runs/lines
 * when root geometry, stylesheets, and element structure allow; falls back cleanly to
 * `collectDomSnapshotSync` on any invalidation or mismatch.
 */
export const hasMultiBlockCache = (snapshot: DomLayoutSnapshot): boolean =>
  multiBlockCaches.has(snapshot)

/** @internal Whether either multi-block or single-block incremental cache exists for `snapshot`. */
export const hasIncrementalCache = (snapshot: DomLayoutSnapshot): boolean =>
  multiBlockCaches.has(snapshot) || singleBlockCaches.has(snapshot)

const rectsMatchExact = (rects: DOMRectList, arr: Float64Array, fromLine = 0): boolean => {
  const len = rects.length
  if (len * 4 !== arr.length) return false
  for (let li = fromLine, j = fromLine * 4; li < len; li++, j += 4) {
    const lr = rects[li]!
    if (
      lr.left !== arr[j] ||
      lr.top !== arr[j + 1] ||
      lr.bottom !== arr[j + 2] ||
      lr.width !== arr[j + 3]
    ) {
      return false
    }
  }
  return true
}

function finalizeIncRequests(
  needsRebuild: boolean,
  prevSnapshot: DomLayoutSnapshot,
  nextGlyphs: readonly GlyphLayout[],
  requestMap: ReadonlyMap<string, GlyphRequest>,
  knownRequests: Map<string, GlyphRequest> | undefined,
  extraRequests: readonly GlyphRequest[] | undefined,
): readonly [readonly GlyphRequest[], string, ReadonlyMap<string, GlyphRequest>] {
  return needsRebuild
    ? rebuildIncrementalRequests(nextGlyphs, knownRequests ?? requestMap, extraRequests)
    : [prevSnapshot.requests, prevSnapshot.atlasSignature, requestMap]
}

function setTmplSlice(
  tmpl: [
    readonly [number, number, number, number],
    readonly GlyphLayout[] | undefined,
    unknown,
    unknown,
    unknown,
    number,
    number,
    ...unknown[],
  ],
  glyphs: readonly GlyphLayout[],
  start: number,
  end: number,
  immutable: boolean,
  clip: readonly [number, number, number, number],
): void {
  const len = end - start
  tmpl[1] =
    len > 0
      ? immutable
        ? start === 0 && end === glyphs.length
          ? glyphs
          : glyphs.slice(start, end)
        : cloneGlyphSlice(glyphs, start, end, clip)
      : []
  tmpl[3] = undefined
  tmpl[5] = 0
  tmpl[6] = len
}

function runSingleBlockIncremental(
  root: HTMLElement,
  options: DomSdfOptions,
  prevSnapshot: DomLayoutSnapshot,
  cache: SingleBlockCache,
  optKey: string,
): DomLayoutSnapshot {
  const fullCapture = () => {
    const snap = collectDomSnapshotSync(root, options)
    hydrateSingleBlockCache(snap, root, options)
    return snap
  }
  const [
    ,
    ,
    ,
    ,
    ,
    deviceScale,
    cachedRootRect,
    rootMeta,
    sheetSig,
    rootStyle,
    rootVisSnap,
    rootLayoutSig,
    rootMatchedBlock,
    block,
    blockStyle,
    blockRelRect,
    elements,
    runs,
    requestMap,
    glyphSummary,
    offCssGrid,
    offDevGrid,
    prevClip,
    rootBg,
  ] = cache
  const env = validIncEnv(
    root,
    optKey,
    cache[0],
    cache[1],
    cache[3],
    cache[4],
    deviceScale,
    rootMeta,
    sheetSig,
    rootStyle,
    rootVisSnap,
    rootBg,
    true,
  )
  if (!env) return fullCapture()
  const [document, view, , rootStyleAttr] = env
  const rootStyleChanged = rootStyleAttr !== rootMeta[1]
  if (
    rootStyleChanged &&
    rootStyle &&
    (layoutStyleSig(rootStyle) !== rootLayoutSig ||
      (options.includeRootBackground === false &&
        (options.rectSelector
          ? root.matches(options.rectSelector)
          : hasAttr(root, 'data-text-rect', 'data-sdf-rect')) !== rootBg[0]) ||
      (rootMatchedBlock &&
        (inset(rootStyle, 'Left') !== blockStyle[2] ||
          inset(rootStyle, 'Right') !== blockStyle[3] ||
          inset(rootStyle, 'Top') !== blockStyle[4] ||
          rootStyle.textIndent !== blockStyle[5] ||
          !!verticalMode(rootStyle.writingMode, rootStyle.textOrientation))))
  ) {
    return fullCapture()
  }
  if (!rootMatchedBlock && (root.childElementCount !== 1 || root.firstElementChild !== block)) {
    return fullCapture()
  }
  for (const e of elements) {
    const el = e[0]
    if (el.childNodes.length !== e[5]) return fullCapture()
    if (el === root) continue
    const ac = el.attributes.length
    if (
      ac !== e[1] ||
      (ac > 0 &&
        (el.getAttribute('style') !== e[2] ||
          (ac > (e[2] !== null ? 1 : 0) && (el.className !== e[3] || el.id !== e[4])))) ||
      (e[6] !== rootStyle && !sameStyleSnap(e[7], el, e[6]))
    ) {
      return fullCapture()
    }
  }
  const runCount = runs.length
  const liveNodes = new Array<Text>(runCount)
  let firstDirtyRun = runCount
  let lastDirtyRun = -1
  for (let k = 0; k < runCount; k++) {
    const run = runs[k]!
    const p = run[1]
    const textNode =
      run[0].parentElement === p
        ? run[0]
        : p.childNodes.length === 1 && p.firstChild?.nodeType === 3
          ? (p.firstChild as Text)
          : null
    if (!textNode) return fullCapture()
    liveNodes[k] = textNode
    if (textNode.data !== run[2]) {
      if (k < firstDirtyRun) firstDirtyRun = k
      lastDirtyRun = k
    }
  }

  const rootRect = root.getBoundingClientRect()
  if (rootRect.width <= 0 || rootRect.height <= 0) return fullCapture()
  const [cachedRootLeft, cachedRootTop, , , cachedRootWidth, cachedRootHeight] = cachedRootRect
  const widthChanged =
    rootRect.width !== cachedRootWidth ||
    rootRect.left !== cachedRootLeft ||
    rootRect.top !== cachedRootTop
  const dRootH = rootRect.height - cachedRootHeight
  if (!widthChanged && dRootH === 0 && firstDirtyRun === runCount) {
    return fullCapture()
  }
  const blockRect = block === root ? rootRect : block.getBoundingClientRect()
  if (blockRect.width <= 0 || blockRect.height <= 0) return fullCapture()

  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  const invScale = 1 / pixelsPerUnit
  const shiftY = dRootH * invScale
  const rtlReflow = options.rtlReflow !== false
  const textBackend = options.textBackend ?? 'sdf'
  const rootLeft = rootRect.left
  const rootTop = rootRect.top
  const liveRootBottom = rootRect.bottom
  const nextRects = resolveIncRects(
    prevSnapshot.rects,
    rootRect.width,
    rootRect.height,
    invScale,
    dRootH,
    widthChanged,
    rootBg,
  )
  if (nextRects === null) return fullCapture()
  const liveTmplPrefix = tmplPrefixOf(rootRect.height, rootLeft, deviceScale, invScale, options)
  const snapEpoch = allocateSnapEpoch()
  const me = createMeasureEnv(document, view, true, true)
  const [range, reusedRange] = createRangeForRead(document, true)
  const st = createSequenceTracker()
  let knownRequests = knownRequestsByCache.get(cache)
  const ensureKnownRequests = (): Map<string, GlyphRequest> =>
    (knownRequests ??= new Map(requestMap))
  let needsReqRebuild = false
  const requestKey = makeIncRequestKey(
    requestMap,
    ensureKnownRequests,
    null,
    textBackend,
    () => {
      needsReqRebuild = true
    },
    snapEpoch,
  )

  const prevGlyphs = prevSnapshot.glyphs
  const prevCount = prevGlyphs.length
  const [grid, trackLayoutGrid] = makeIncGrid(true, rootLeft, deviceScale)
  const clip = rectToClip(blockRect, rootLeft, liveRootBottom, invScale)
  const layoutClip = [clip[0], clip[1], clip[2], clip[3]] as const
  const relBlockRect: BlockBox = [
    blockRect.left - rootLeft,
    blockRect.top - rootTop,
    blockRect.width,
    blockRect.height,
  ]
  const [, , insetLeft, insetRight, , , rtl, align, lastAlign, , lineHeightRaw] = blockStyle
  const blockLeft = clip[0] + insetLeft * invScale
  const blockWidth = clip[2] - clip[0] - (insetLeft + insetRight) * invScale
  const immutable = isImmutableCapture()

  const builtRuns: MutableGlyph[] = []
  const replayed = new Map<string, GlyphRequest>()
  const rs = makeIncRangeCtx(
    options,
    snapEpoch,
    rootLeft,
    rootTop,
    liveRootBottom,
    invScale,
    true,
    deviceScale,
    liveTmplPrefix,
    range,
    builtRuns,
    replayed,
    grid,
    me,
    st,
    block,
    0,
    blockStyle,
    relBlockRect,
    clip,
    blockRect,
    trackLayoutGrid,
    requestKey,
  )

  let dirtyStart = 0
  let dirtyOldEnd = prevCount
  let prefixGlyphEnd = 0
  let reusedSuffixGlyphStart = prevCount
  let hasSentinelPrefix = false
  let extraLineCount = 0
  let fallback = false
  let syncedAt = runCount
  const rebuiltList: (readonly [
    k: number,
    node: Text,
    from: number,
    to: number,
    ...freshOrReplayed: (CachedFastTextGlyphs | undefined)[],
  ])[] = []
  let syncedSuffixRun:
    | readonly [
        k: number,
        suffixBuiltStart: number,
        syncedLine: number,
        lineStartGlyphs: Int32Array,
        nr: [...SingleBlockRun],
      ]
    | undefined

  const addBounds = (l: number, r: number, t: number, b: number): void => {
    if (l < rs[49]) rs[49] = l
    if (r > rs[50]) rs[50] = r
    if (t < rs[51]) rs[51] = t
    if (b > rs[52]) rs[52] = b
  }
  const syncTrailingRuns = (fromIdx: number): void => {
    syncedAt = fromIdx
    for (let m = fromIdx; m < runCount; m++) {
      const mr = runs[m]!
      if (!mr[4]) continue
      const ml = mr[11].length
      if (ml > 0) extraLineCount += mr[18] > 0 ? ml - 1 : ml
      const sb = mr[14]
      if (sb.length >= 4) addBounds(sb[0]!, sb[1]!, sb[2]!, sb[3]!)
      if (mr[19]) grid[2] = true
      if (mr[20]) grid[3] = true
    }
  }
  const runRebuilt = (k: number): boolean => {
    const run = runs[k]!
    const tn = liveNodes[k]!
    const txt = tn.data
    const runStart = builtRuns.length
    const ncIdx = rs[22].length
    const replays = rs[23].length
    if (!runFastTextNode(rs, run[3], tn, txt, runStart)) return false
    if (builtRuns.length > runStart && run[9] > 0 && rs[53] !== run[9]) return false
    applyRunBo(builtRuns, runStart, run[8])
    rebuiltList.push([k, tn, runStart, builtRuns.length, rs[22][ncIdx]?.[1], rs[23][replays]?.[0]])
    return true
  }

  try {
    if (widthChanged) {
      for (let k = 0; k < runCount; k++) {
        if (!runRebuilt(k)) {
          fallback = true
          break
        }
      }
      dirtyStart = 0
      dirtyOldEnd = prevCount
    } else {
      const blockShifted =
        relBlockRect[0] !== blockRelRect[0] ||
        relBlockRect[1] !== blockRelRect[1] ||
        relBlockRect[2] !== blockRelRect[2]
      let prefixRunEnd = blockShifted ? 0 : firstDirtyRun
      // A piece that the last edit moved has no line boxes yet: lay out again from there on. Any
      // other can move while its neighbors stay, as a cell does when a column of a table grows.
      const moved = (k: number): boolean => {
        const run = runs[k]!
        if (!run[4]) return run[7] > run[6]
        range.selectNodeContents(liveNodes[k]!)
        return !rectsMatchExact(range.getClientRects(), run[10])
      }
      for (let k = 0; k < prefixRunEnd; k++) if (moved(k)) prefixRunEnd = k
      if (prefixRunEnd > 0) {
        const lastPrefix = runs[prefixRunEnd - 1]!
        if (!lastPrefix[4]) {
          prefixRunEnd = 0
        } else {
          prefixGlyphEnd = lastPrefix[7]
          dirtyStart = prefixGlyphEnd
          if (prefixGlyphEnd > 0) {
            const pGlyph = prevGlyphs[prefixGlyphEnd - 1]!
            for (let pk = 0; pk < prefixRunEnd; pk++) {
              const pr = runs[pk]!
              if (!pr[4]) continue
              // Every line goes on counting: after a bigger font the text returns to the one before.
              for (let pli = 0; pli < pr[11].length; pli++) {
                st[3](Math.round(pr[10][pli * 4 + 1]! * 4), pr[11][pli])
              }
              const sb = pr[14]
              addBounds(sb[0]!, sb[1]!, sb[2]!, sb[3]!)
              if (pr[19]) grid[2] = true
              if (pr[20]) grid[3] = true
            }
            builtRuns.push({ ...pGlyph, lineBottom: pGlyph.lineBottom + shiftY, clip })
            hasSentinelPrefix = true
            const lCn = lastPrefix[4]
            rs[44] = true
            rs[45] = lCn[24]
            rs[46] = lCn[25]
            rs[47] = lCn[26]
            rs[42] = lCn[23]
            rs[38] = lCn[22]
            rs[37] = (lCn[21] & 1) !== 0
            rs[39] = (lCn[21] & 2) !== 0
            rs[41] = (lCn[21] & 4) !== 0
          }
        }
      }
      // Only the size changed: a piece kept as the beginning must not be kept again as the end.
      if (firstDirtyRun === runCount) lastDirtyRun = runCount - 1

      for (let k = prefixRunEnd; k <= lastDirtyRun; k++) {
        if (!runRebuilt(k)) {
          fallback = true
          break
        }
      }

      if (!fallback) {
        let synced = lastDirtyRun === runCount - 1
        let lastNonSync = -1
        for (let k = runCount - 1; k > lastDirtyRun; k--) {
          if (moved(k)) {
            lastNonSync = k
            break
          }
        }
        for (let k = lastDirtyRun + 1; k < runCount; k++) {
          const run = runs[k]!
          const tn = liveNodes[k]!
          const txt = tn.data
          const inline = run[3]
          const word = run[5]
          const lineRects = run[10]
          const lineGlyphCounts = run[11]
          const lineStartWords = run[12]
          const lineStartGlyphs = run[13]
          const suffixBounds = run[14]
          const tailOk = k >= lastNonSync
          if (!run[4] || word?.[0] !== txt || (inline[14] && word[7])) {
            if (!runRebuilt(k)) {
              fallback = true
              break
            }
            continue
          }
          if (!word[13]) {
            kernWords(
              word[3],
              word[8],
              word[9],
              word[10],
              word[11],
              word[12],
              word[1],
              word[2],
              inline[7],
              inline[9],
              txt,
              me,
              me[6]() ? me[1] : undefined,
            )
            word[13] = true
          }
          range.selectNodeContents(tn)
          const clientRects = range.getClientRects()
          const lineLen = clientRects.length
          if (lineLen <= 0) {
            fallback = true
            break
          }
          const [
            ,
            font,
            keys,
            asciiKeys,
            ,
            fontSize,
            layoutFont,
            ,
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
          const spaceCss =
            asciiWidths[32]! >= 0 ? asciiWidths[32]! : (asciiWidths[32] = me[1](layoutFont, ' '))
          const spaceAdvanceCss = spaceCss + letterSpacing
          const lr0 = clientRects[0]!
          const prevGlyph = builtRuns[builtRuns.length - 1]
          const sameBlock = prevGlyph?.block === 0
          const sharesLinePrev =
            sameBlock &&
            rs[44] &&
            Math.min(lr0.bottom, rs[46]) - Math.max(lr0.top, rs[45]) >
              Math.min(lr0.height, rs[47]) * 0.5
          const leadSpace = word[5] === 1 || (word[5] === 2 && !inline[14])
          const hasLeadGap = leadSpace && !rs[37] && (!rs[44] || sharesLinePrev)
          const fastFlags =
            (rs[37] ? 1 : 0) | (rs[39] ? 2 : 0) | (sameBlock ? 4 : 0) | (hasLeadGap ? 16 : 0)
          const entryGap = rs[38]
          const entryPrevLineBottom = prevGlyph && sameBlock ? prevGlyph.lineBottom : 0
          const entryFirstLineSeq = st[2](Math.round(lr0.top * 4))
          if (
            tailOk &&
            lineLen === lineGlyphCounts.length &&
            fastFlags === run[15] &&
            entryGap === run[16] &&
            (!prevGlyph || !sameBlock || entryPrevLineBottom === run[17] + shiftY) &&
            entryFirstLineSeq === run[18] &&
            rectsMatchExact(clientRects, lineRects, 0)
          ) {
            const firstSuffix = prevGlyphs[run[6]]
            if (
              sameBlock &&
              firstSuffix &&
              prevGlyph.lineBottom === firstSuffix.lineBottom + shiftY
            ) {
              fixPrevAdv(prevGlyph, firstSuffix.originX, entryGap !== 0 || rs[37] || leadSpace)
            }
            reusedSuffixGlyphStart = run[6]
            extraLineCount += entryFirstLineSeq > 0 ? lineLen - 1 : lineLen
            if (suffixBounds.length >= 4) {
              addBounds(suffixBounds[0]!, suffixBounds[1]!, suffixBounds[2]!, suffixBounds[3]!)
            }
            if (run[19]) grid[2] = true
            if (run[20]) grid[3] = true
            syncTrailingRuns(k + 1)
            syncedAt = k
            synced = true
            break
          }
          // Line-by-line suffix re-layout with early sync as soon as trailing lines align.
          const [, , , wordCount, , , trailSpace, , wStart, wEnd, wWidth, xs, charW] = word
          let curAfterSpace = rs[37] || leadSpace
          let curGap = rs[38] || (leadSpace ? space : 0)
          let curForced = rs[39]
          let wi = 0
          let wiStart = 0
          const canCheckSync = tailOk && lineLen === lineGlyphCounts.length
          const suffixBuiltStart = builtRuns.length
          const pRects: number[] = []
          const pCounts: number[] = []
          const pWords: number[] = []
          const pGlyphs: number[] = []
          for (let li = 0; li < lineLen; li++) {
            const lr = clientRects[li]!
            if (lr.height <= 0 || lr.width <= 0) {
              fallback = true
              break
            }
            let curW = li === 0 && hasLeadGap ? spaceAdvanceCss : 0
            let firstOnLine = true
            while (wi < wordCount) {
              const add = (firstOnLine ? 0 : spaceAdvanceCss) + wWidth[wi]!
              if (!firstOnLine && curW + add > lr.width + 0.25) break
              curW += add
              firstOnLine = false
              wi++
            }
            if (
              firstOnLine ||
              !(
                Math.abs(curW - lr.width) <= 0.25 ||
                (trailSpace && Math.abs(curW + spaceAdvanceCss - lr.width) <= 0.25) ||
                (letterSpacing !== 0 && Math.abs(curW - letterSpacing - lr.width) <= 0.25)
              )
            ) {
              fallback = true
              break
            }
            const pTop = lr.top
            const pBottom = lr.bottom
            const pLeft = lr.left
            addBounds(pLeft, pLeft + lr.width, pTop, pBottom)
            trackLayoutGrid(pLeft, lr.width)
            const lineKey = Math.round(pTop * 4)
            const lineBottom = (liveRootBottom - pBottom) * invScale
            const penCss = pLeft + (wiStart === 0 && hasLeadGap ? spaceAdvanceCss : 0)
            const penBase = penCss - rootLeft
            const lineBuiltStart = builtRuns.length
            let wordOffset = 0
            for (let w = wiStart; w < wi; w++) {
              if (w > wiStart) {
                wordOffset += wWidth[w - 1]! + spaceAdvanceCss
                curAfterSpace = true
                curGap = space
              }
              const ws = wStart[w]!
              const we = wEnd[w]!
              let seq = st[3](lineKey, we - ws)
              const wordPen = penBase + wordOffset
              const prevG = builtRuns[builtRuns.length - 1]
              const sameBlk = prevG?.block === 0
              const lineChanged = sameBlk && prevG.lineBottom !== lineBottom
              const firstOx = (wordPen + xs[ws]!) * invScale
              if (sameBlk && !lineChanged) {
                fixPrevAdv(prevG, firstOx, curGap !== 0 || curAfterSpace)
              }
              const soft = !sameBlk || (curAfterSpace && !(curForced && lineChanged))
              const addGap =
                curGap && soft && lineChanged && prevG.shapeGroup === undefined ? curGap : 0
              curGap = 0
              curForced = false
              curAfterSpace = false
              let lastG: MutableGlyph | undefined
              let prevOx = 0
              for (let ci = ws; ci < we; ci++) {
                const isFirst = ci === ws
                const c0 = txt.charCodeAt(ci)
                const key = requestKey(
                  font,
                  keys,
                  c0 < 128 ? SINGLE_CHAR[c0]! : txt[ci]!,
                  asciiKeys,
                )
                const ox = isFirst ? firstOx : (wordPen + xs[ci]!) * invScale
                if (!isFirst) lastG!.advance = ox - prevOx
                prevOx = ox
                lastG = incGlyph(
                  key,
                  fontSize,
                  ox,
                  lineBottom,
                  (charW[ci]! + letterSpacing) * invScale,
                  0,
                  isFirst ? (soft ? 'soft' : lineChanged ? 'hard' : 'none') : 'none',
                  clip,
                  color,
                  seq++,
                  z,
                  run[8],
                )
                if (isFirst && addGap) lastG.gapBefore = addGap
                builtRuns.push(lastG)
              }
            }
            if (canCheckSync) {
              pRects.push(pLeft, pTop, pBottom, lr.width)
              pCounts.push(builtRuns.length - lineBuiltStart)
              pWords.push(wiStart)
              pGlyphs.push(lineBuiltStart - suffixBuiltStart)
            }
            wiStart = wi
            curAfterSpace = true
            curGap = space
            if (
              canCheckSync &&
              li + 1 < lineLen &&
              wi === lineStartWords[li + 1] &&
              st[2](Math.round(clientRects[li + 1]!.top * 4)) === 0 &&
              rectsMatchExact(clientRects, lineRects, li + 1)
            ) {
              const sIdx = (li + 1) * 4
              addBounds(
                suffixBounds[sIdx]!,
                suffixBounds[sIdx + 1]!,
                suffixBounds[sIdx + 2]!,
                suffixBounds[sIdx + 3]!,
              )
              if (run[19]) grid[2] = true
              if (run[20]) grid[3] = true
              reusedSuffixGlyphStart = lineStartGlyphs[li + 1]!
              extraLineCount += lineLen - 1 - li
              syncTrailingRuns(k + 1)
              const cpSet = <T extends Float64Array | Int32Array>(a: T, p: number[]): T => {
                const c = a.slice() as T
                c.set(p)
                return c
              }
              const nextLineRects = cpSet(lineRects, pRects)
              const nextSuffixBounds = new Float64Array(suffixBounds)
              fillSuffixBounds(
                nextSuffixBounds,
                nextLineRects,
                li,
                nextSuffixBounds[sIdx]!,
                nextSuffixBounds[sIdx + 1]!,
                nextSuffixBounds[sIdx + 2]!,
                nextSuffixBounds[sIdx + 3]!,
              )
              const nr = [...run] as [...SingleBlockRun]
              nr[10] = nextLineRects
              nr[11] = cpSet(lineGlyphCounts, pCounts)
              nr[12] = cpSet(lineStartWords, pWords)
              nr[14] = nextSuffixBounds
              nr[15] = fastFlags
              nr[16] = entryGap
              nr[17] =
                shiftY !== 0 && (fastFlags & 4) !== 0
                  ? entryPrevLineBottom + shiftY
                  : entryPrevLineBottom
              nr[18] = entryFirstLineSeq
              syncedSuffixRun = [k, suffixBuiltStart, li + 1, cpSet(lineStartGlyphs, pGlyphs), nr]
              synced = true
              break
            }
          }
          if (fallback) break
          if (!synced) {
            if (wi !== wordCount) {
              fallback = true
              break
            }
            rebuiltList.push([k, tn, suffixBuiltStart, builtRuns.length])
            // The next piece breaks and spaces its words against the end of this one.
            const last = clientRects[lineLen - 1]!
            rs[44] = true
            rs[45] = last.top
            rs[46] = last.bottom
            rs[47] = last.height
            rs[42] = Math.round(last.top * 4)
            rs[38] = trailSpace ? space : 0
            rs[37] = trailSpace
            rs[41] = !trailSpace
            if (!trailSpace) rs[39] = false
          }
          if (synced) break
        }
      }
      if (!fallback) {
        dirtyOldEnd = reusedSuffixGlyphStart
      }
    }
  } finally {
    if (reusedRange) {
      range.setStart(document.documentElement, 0)
      range.collapse(true)
    }
  }

  if (fallback || grid[2] !== offCssGrid || grid[3] !== offDevGrid) {
    return fullCapture()
  }

  clip[0] = (rs[49] - rootLeft) * invScale
  clip[2] = (rs[50] - rootLeft) * invScale
  clip[1] = (liveRootBottom - rs[52]) * invScale
  clip[3] = (liveRootBottom - rs[51]) * invScale
  for (const [cachedNode, from, to] of rs[23]) {
    const cc = cachedNode[0]
    if (!sameBox4(clip, cc)) {
      for (let gi = from; gi < to; gi++) {
        builtRuns[gi] = { ...builtRuns[gi]!, clip }
      }
    }
  }

  let sliceOffset = 0
  if (hasSentinelPrefix) {
    const patched = builtRuns[0]!
    const orig = prevGlyphs[prefixGlyphEnd - 1]!
    if (patched.advance !== orig.advance || patched.decorationWidth !== orig.decorationWidth) {
      dirtyStart = prefixGlyphEnd - 1
      sliceOffset = 0
    } else {
      dirtyStart = prefixGlyphEnd
      sliceOffset = 1
    }
  }

  const clipChanged = !sameBox4(clip, prevClip)

  const dirtyBuiltCount = builtRuns.length - sliceOffset
  const dirtyOldCount = dirtyOldEnd - dirtyStart
  const totalDelta = dirtyBuiltCount - dirtyOldCount
  const newCount = prevCount + totalDelta
  const dirtyNewEnd = dirtyStart + dirtyBuiltCount

  let nextGlyphs: GlyphLayout[]
  const mapUnchanged = (g: GlyphLayout): GlyphLayout =>
    shiftY !== 0
      ? { ...g, lineBottom: g.lineBottom + shiftY, clip }
      : clipChanged
        ? { ...g, clip }
        : g
  if (dirtyStart === 0 && dirtyOldEnd === prevCount && sliceOffset === 0) {
    nextGlyphs = builtRuns
  } else if (totalDelta === 0 && immutable && !clipChanged && shiftY === 0) {
    nextGlyphs = prevGlyphs.slice()
    for (let i = 0; i < dirtyBuiltCount; i++) {
      nextGlyphs[dirtyStart + i] = builtRuns[sliceOffset + i]!
    }
  } else {
    nextGlyphs = new Array<GlyphLayout>(newCount)
    for (let i = 0; i < dirtyStart; i++) nextGlyphs[i] = mapUnchanged(prevGlyphs[i]!)
    for (let i = 0; i < dirtyBuiltCount; i++) {
      nextGlyphs[dirtyStart + i] = builtRuns[sliceOffset + i]!
    }
    let dst = dirtyNewEnd
    for (let i = dirtyOldEnd; i < prevCount; i++) nextGlyphs[dst++] = mapUnchanged(prevGlyphs[i]!)
  }

  const nextBlockLayout = computeBlockLayout(
    nextGlyphs,
    0,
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
  )

  // A node replays the glyphs an earlier capture read, also one superseded before it was shown.
  // Its new letters never went through `requestKey`.
  for (const [key, request] of replayed) {
    if (requestMap.has(key)) continue
    needsReqRebuild = true
    ensureKnownRequests().set(key, request)
  }
  const [nextRequestList, nextAtlasSignature, nextRequestMap] = finalizeIncRequests(
    needsReqRebuild,
    prevSnapshot,
    nextGlyphs,
    requestMap,
    knownRequests,
    extraReqsByCache.get(cache),
  )
  const reqChanged = nextRequestList !== prevSnapshot.requests

  const [dMinZ, dMaxZ, dMaxSeq] = scanGlyphs(builtRuns, sliceOffset)
  const [oMinZ, oMaxZ, oMaxSeq] =
    dirtyOldCount < prevCount ? scanGlyphs(prevGlyphs, dirtyStart, dirtyOldEnd) : [0, 0, 0]
  const nextSum = resolveGlyphSummary(
    glyphSummary,
    prevCount,
    newCount,
    dirtyOldCount,
    dirtyBuiltCount,
    dMinZ,
    dMaxZ,
    dMaxSeq,
    oMinZ,
    oMaxZ,
    oMaxSeq,
    nextGlyphs,
  )

  const fullPatch = clipChanged || shiftY !== 0
  const snapshot = commitIncSnapshot(
    rootRect.width * invScale,
    rootRect.height * invScale,
    nextGlyphs,
    nextRects,
    [nextBlockLayout],
    nextRequestList,
    nextAtlasSignature,
    st[0].size + extraLineCount,
    fullPatch ? 0 : dirtyStart,
    fullPatch ? prevCount : dirtyOldEnd,
    fullPatch ? newCount : dirtyNewEnd,
    nextSum,
    reqChanged,
    widthChanged && firstDirtyRun === runCount && !reqChanged && newCount === prevCount
      ? { geometryOnly: true }
      : undefined,
    prevSnapshot,
    root,
    rootStyle,
  )

  const liveCachedRootRect: SingleBlockCache[6] = [
    rootRect.left,
    rootRect.top,
    rootRect.right,
    rootRect.bottom,
    rootRect.width,
    rootRect.height,
  ]
  const liveClipCopy: [number, number, number, number] = [clip[0], clip[1], clip[2], clip[3]]
  const nextRuns = runs.slice()
  const updPlb = (f: number, plb: number) => (shiftY !== 0 && (f & 4) !== 0 ? plb + shiftY : plb)
  for (let idx = 0; idx < runCount; idx++) {
    const r = nextRuns[idx]!
    const tn = liveNodes[idx]!
    const plb = updPlb(r[15], r[17])
    if (idx >= syncedAt || tn !== r[0] || plb !== r[17]) {
      const nr = [...r] as [...SingleBlockRun]
      nr[0] = tn
      nr[17] = plb
      if (idx >= syncedAt) {
        nr[6] += totalDelta
        nr[7] += totalDelta
        if (totalDelta) nr[13] = r[13].map((v) => v + totalDelta)
      }
      nextRuns[idx] = nr
    }
  }
  for (const [k, tn, runStart, runEnd, fresh, replayed] of rebuiltList) {
    const r = runs[k]!
    const ngFrom = dirtyStart + runStart - sliceOffset
    const ngTo = dirtyStart + runEnd - sliceOffset
    if (fresh) {
      fresh[0] = liveClipCopy
      fresh[5] = ngFrom
      fresh[6] = ngTo
      fresh[7] = r[8]
      setTmplSlice(fresh, nextGlyphs, ngFrom, ngTo, immutable, liveClipCopy)
      fresh[2] = undefined
      fresh[4] = nextRequestMap
      cachedFastGlyphs.set(tn, fresh)
    }
    // A piece back at its old place, as after a letter taken back, keeps the line boxes from there.
    const entry = fresh ?? replayed
    if (entry) {
      const built = makeSingleRunFromNode(
        tn,
        r[1],
        r[3],
        entry,
        ngFrom,
        ngTo,
        r[8],
        rootLeft,
        deviceScale,
      )
      if (built) {
        nextRuns[k] = built
        continue
      }
    }
    const nr = [...r] as [...SingleBlockRun]
    nr[0] = tn
    nr[2] = tn.data
    // Its line boxes are those of the layout before: lay it out again at the next edit.
    nr[4] = null
    nr[6] = ngFrom
    nr[7] = ngTo
    nextRuns[k] = nr
  }
  if (syncedSuffixRun) {
    const [k, sBuiltStart, sLine, sLsg, nr] = syncedSuffixRun
    const ngFrom = dirtyStart + sBuiltStart - sliceOffset
    const shiftedGlyphs = new Int32Array(sLsg.length)
    for (let i = 0; i < shiftedGlyphs.length; i++) {
      shiftedGlyphs[i] = i < sLine ? ngFrom + sLsg[i]! : sLsg[i]! + totalDelta
    }
    nr[6] = ngFrom
    nr[7] = nr[7] + totalDelta
    nr[13] = shiftedGlyphs
    nextRuns[k] = nr
  }
  const nextCache: SingleBlockCache = [
    root,
    optKey,
    liveTmplPrefix,
    cache[3],
    cache[4],
    deviceScale,
    liveCachedRootRect,
    rootStyleChanged ? elMetaOf(root) : rootMeta,
    sheetSig,
    rootStyle,
    rootVisSnap,
    rootLayoutSig,
    rootMatchedBlock,
    block,
    blockStyle,
    relBlockRect,
    elements,
    nextRuns,
    nextRequestMap,
    nextSum,
    offCssGrid,
    offDevGrid,
    liveClipCopy,
    rootBg,
  ]
  bindCache(singleBlockCaches, snapshot, nextCache, knownRequests, extraReqsByCache.get(cache))
  return snapshot
}

function isPaintOnlyClassDiff(doc: Document, oldCn: string, newCn: string): boolean {
  const sheets = doc.styleSheets
  if (!sheets.length) return false
  const diff = new Set<string>()
  for (const c of oldCn.split(/\s+/)) if (c) diff.add(c)
  for (const c of newCn.split(/\s+/)) if (c && !diff.delete(c)) diff.add(c)
  if (!diff.size) return true
  const clsRe = /\.([^\s.:#>+~[\](),]+)/g
  const checkList = (rules: CSSRuleList): boolean => {
    for (const rule of rules) {
      const r = rule as CSSRule & {
        selectorText?: string
        style?: CSSStyleDeclaration
        cssRules?: CSSRuleList
        styleSheet?: unknown
      }
      if (r.styleSheet || (r.cssRules && !checkList(r.cssRules))) return false
      const sel = r.selectorText
      const st = r.style
      if (sel && st && sel.includes('.')) {
        clsRe.lastIndex = 0
        for (let m: RegExpExecArray | null; (m = clsRe.exec(sel));) {
          if (diff.has(m[1]!)) {
            if (sel.includes('::')) return false
            for (const prop of st) {
              if (prop !== 'color' && prop !== 'opacity') return false
            }
            break
          }
        }
      }
    }
    return true
  }
  for (const s of sheets) {
    if (s.disabled) continue
    const rules = cssRulesOf(s)
    if (!rules || !checkList(rules)) return false
  }
  return true
}

export function collectDomSnapshotIncremental(
  root: HTMLElement,
  options: DomSdfOptions,
  prevSnapshot?: DomLayoutSnapshot | null,
  dirtyHints?: ReadonlySet<Node> | null,
  forceRootRect = false,
): DomLayoutSnapshot {
  const fullCapture = () => {
    const snap = collectDomSnapshotSync(root, options)
    hydrateCache(snap, root, options)
    return snap
  }
  if (!prevSnapshot) return fullCapture()
  const optKey = incrementalOptKey(options)
  if (optKey === null) return fullCapture()
  let singleCache = singleBlockCaches.get(prevSnapshot)
  let cache = singleCache ? undefined : multiBlockCaches.get(prevSnapshot)
  if (!singleCache && !cache) {
    hydrateCache(prevSnapshot, root, options)
    singleCache = singleBlockCaches.get(prevSnapshot)
    if (!singleCache) cache = multiBlockCaches.get(prevSnapshot)
  }
  if (singleCache) {
    return runSingleBlockIncremental(root, options, prevSnapshot, singleCache, optKey)
  }
  if (!cache) return fullCapture()
  const [
    ,
    ,
    tmplPrefix,
    fontSetState,
    rootBg,
    cachedOffscreenCtor,
    rootOp,
    nativeCanvas,
    deviceScale,
    cachedRootRect,
    rootMeta,
    sheetSig,
    rootStyle,
    rootVisSnap,
    offCssCount,
    offDevCount,
    entries,
    requestMap,
    blockByEl,
    rootBoxInvariant,
    prevGlyphSummary,
    rootParentMeta,
  ] = cache
  const env = validIncEnv(
    root,
    optKey,
    cache[0],
    cache[1],
    fontSetState,
    cachedOffscreenCtor,
    deviceScale,
    rootMeta,
    sheetSig,
    rootStyle,
    rootVisSnap,
    rootBg,
    false,
  )
  if (!env) return fullCapture()
  const [document, view] = env
  let knownRequests = knownRequestsByCache.get(cache)
  const ensureKnownRequests = (): Map<string, GlyphRequest> =>
    (knownRequests ??= new Map(requestMap))
  const extraRequests = extraReqsByCache.get(cache)
  let rootParentInvariant = true
  if (rootParentMeta !== null) {
    const [parent, pAttrLen, pStyleAttr, pClassName, pId, ps] = rootParentMeta
    if (
      root.parentElement !== parent ||
      parent.attributes.length !== pAttrLen ||
      parent.getAttribute('style') !== pStyleAttr ||
      parent.className !== pClassName ||
      parent.id !== pId ||
      transformOf(parent, ps) !== 'none' ||
      ps.position !== 'fixed'
    ) {
      rootParentInvariant = false
    }
  }

  const blockCount = entries.length
  if (root.childElementCount !== blockCount) {
    return fullCapture()
  }
  const maxDirty = Math.max(8, blockCount >> 3)
  const dirtyIndices: number[] = []
  let paintOnly: boolean | undefined
  let reboundNodes: Map<number, Text> | undefined
  let hinted = false
  let invalidHint = false

  const visitBlock = (
    i: number,
    el: HTMLElement,
    entry: MultiBlockEntry,
    fc: ChildNode,
  ): number => {
    if (entry[23] !== undefined && entry[23] !== languageOf(el)) return 1
    const tn = fc as Text
    const tc = tn.data !== entry[2]
    const lac = el.attributes.length
    let styleOrCls = false
    if (lac || entry[3]) {
      const st = el.getAttribute('style')
      const hc = el.hasAttribute('class')
      styleOrCls = st !== entry[4] || hc !== entry[22] || el.className !== entry[5]
      const expAc =
        entry[3] +
        (st !== null ? 1 : 0) -
        (entry[4] !== null ? 1 : 0) +
        (hc ? 1 : 0) -
        (entry[22] ? 1 : 0)
      if (lac !== expAc || el.id !== entry[6] || depthAttrOf(el) !== entry[7]) return -1
    }
    if (tc && styleOrCls) return 1
    if (tc || styleOrCls) {
      if (dirtyIndices.length >= maxDirty || (dirtyIndices.length && paintOnly !== styleOrCls))
        return 1
      paintOnly = styleOrCls
      dirtyIndices.push(i)
    }
    if (!tc && tn !== entry[1]) {
      reboundNodes ??= new Map()
      reboundNodes.set(i, tn)
    }
    return 0
  }

  if (dirtyHints && dirtyHints.size > 0 && dirtyHints.size <= maxDirty) {
    let validHints = true
    const seenDirty = dirtyHints.size > 1 ? new Set<number>() : null
    for (const node of dirtyHints) {
      const nt = node.nodeType
      const blockEl =
        nt === 3 ? (node as Text).parentElement : nt === 1 ? (node as HTMLElement) : null
      const bi = blockEl ? blockByEl.get(blockEl) : undefined
      const entry = bi !== undefined ? entries[bi]! : undefined
      const fc = blockEl?.firstChild
      if (
        blockEl !== entry?.[0] ||
        (nt === 3
          ? fc !== node || fc.nextSibling !== null
          : !fc || fc !== blockEl.lastChild || fc.nodeType !== 3)
      ) {
        validHints = false
        break
      }
      if (seenDirty?.has(bi!)) continue
      seenDirty?.add(bi!)
      const r = visitBlock(bi!, blockEl, entry, fc as Text)
      if (r > 0) return fullCapture()
      if (r < 0) {
        validHints = false
        break
      }
    }
    if (!validHints) {
      invalidHint = true
      dirtyIndices.length = 0
      reboundNodes = undefined
    } else if (!dirtyIndices.length) {
      return fullCapture()
    } else {
      if (dirtyIndices.length > 1) dirtyIndices.sort((a, b) => a - b)
      hinted = true
    }
  } else if (dirtyHints && dirtyHints.size > maxDirty) {
    invalidHint = true
  }

  if (!hinted) {
    let el = root.firstElementChild
    for (let i = 0; i < blockCount; i++) {
      if (!el) return fullCapture()
      const entry = entries[i]!
      const fc = el.firstChild
      if (
        el !== entry[0] ||
        (fc === entry[1]
          ? fc.nextSibling !== null
          : !fc || fc !== el.lastChild || fc.nodeType !== 3) ||
        visitBlock(i, el as HTMLElement, entry, fc as Text) !== 0
      ) {
        return fullCapture()
      }
      el = el.nextElementSibling
    }
    if (el !== null || dirtyIndices.length === 0) {
      return fullCapture()
    }
  }

  const hasInFlowDirty = !paintOnly && dirtyIndices.some((bi) => !entries[bi]![8])
  const [rootLeft, rootTop, cachedRootRight, cachedRootBottom, rootWidth, rootHeight] =
    cachedRootRect
  let liveRootRight = cachedRootRight
  let liveRootBottom = cachedRootBottom
  let liveRootHeight = rootHeight
  let dRootH = 0
  if (forceRootRect || invalidHint || hasInFlowDirty || !rootBoxInvariant || !rootParentInvariant) {
    const rootRect = root.getBoundingClientRect()
    if (rootRect.left !== rootLeft || rootRect.top !== rootTop || rootRect.width !== rootWidth) {
      return fullCapture()
    }
    liveRootRight = rootRect.right
    liveRootBottom = rootRect.bottom
    liveRootHeight = rootRect.height
    dRootH = liveRootHeight - rootHeight
  }
  if (dRootH !== 0 && !hasInFlowDirty) {
    return fullCapture()
  }

  // Dirty indices are in document order. Keep contiguous edits together and retain
  // the covering interval for consumers that cannot skip unchanged blocks.
  const ranges: number[] = []
  const markRange = (start: number, end: number): void => {
    if (ranges.at(-1) === start) ranges[ranges.length - 1] = end
    else ranges.push(start, end)
  }
  let stableOffsets = !hasInFlowDirty
  const finishMulti = (
    glyphs: GlyphLayout[],
    nextE: readonly MultiBlockEntry[],
    sum: readonly [number, number, number],
    colorOnly = false,
    h = prevSnapshot.height,
    rects = prevSnapshot.rects,
    blocks = prevSnapshot.blocks,
    reqs = prevSnapshot.requests,
    sig = prevSnapshot.atlasSignature,
    lc = prevSnapshot.lineCount,
    needsRequestRebuild = false,
    tp = tmplPrefix,
    occ = offCssCount,
    odc = offDevCount,
    rm = requestMap,
  ): DomLayoutSnapshot => {
    const dirtyOldEnd = ranges.at(-1) ?? 0
    const snap = commitIncSnapshot(
      prevSnapshot.width,
      h,
      glyphs,
      rects,
      blocks,
      reqs,
      sig,
      lc,
      ranges[0] ?? 0,
      dirtyOldEnd,
      dirtyOldEnd + glyphs.length - prevSnapshot.glyphs.length,
      sum,
      needsRequestRebuild,
      { colorOnly, dirtyRanges: stableOffsets && ranges.length > 2 ? ranges : undefined },
      prevSnapshot,
      root,
      rootStyle,
    )
    const nc: MultiBlockCache = [
      root,
      optKey,
      tp,
      fontSetState,
      rootBg,
      cachedOffscreenCtor,
      rootOp,
      nativeCanvas,
      deviceScale,
      [rootLeft, rootTop, liveRootRight, liveRootBottom, rootWidth, liveRootHeight],
      rootMeta,
      sheetSig,
      rootStyle,
      rootVisSnap,
      occ,
      odc,
      nextE,
      rm,
      blockByEl,
      rootBoxInvariant && rootParentInvariant,
      sum,
      rootParentInvariant ? rootParentMeta : null,
    ]
    bindCache(multiBlockCaches, snap, nc, knownRequests, extraRequests)
    return snap
  }

  if (paintOnly) {
    const stripPaint = (s: string | null) =>
      s
        ? s
            .split(';')
            .map((p) => p.trim().replace(/\s*:\s*/, ':'))
            .filter((p) => p && !/^(?:color|opacity):/i.test(p))
            .join(';')
        : ''
    const prevGlyphs = prevSnapshot.glyphs
    const immutable = isImmutableCapture()
    const paintVals: (readonly [MutableGlyph['color'], CSSStyleDeclaration])[] = []
    for (const bi of dirtyIndices) {
      const entry = entries[bi]!
      const block = entry[0]
      const style = view.getComputedStyle(block)
      const liveSt = block.getAttribute('style')
      if (
        entry[9] === entry[10] ||
        !sameStyleSnap(entry[14], block, style, true) ||
        (liveSt !== entry[4] && stripPaint(liveSt) !== stripPaint(entry[4]))
      ) {
        return fullCapture()
      }
      const liveCn = block.className
      if (
        liveCn !== entry[5] &&
        (!isPaintOnlyClassDiff(document, entry[5], liveCn) ||
          (options.rectSelector && block.matches(options.rectSelector)) ||
          (options.ignoreSelector && block.matches(options.ignoreSelector)) ||
          (options.textSelector && !block.matches(options.textSelector)))
      ) {
        return fullCapture()
      }
      const bOp = rawOpOf(style)
      const totalOp = Number.isFinite(bOp) ? rootOp * Math.max(0, Math.min(1, bOp)) : 0
      if (totalOp <= 0) return fullCapture()
      paintVals.push([cssColorToSrgba(document, style.color, totalOp), style])
    }
    const nextGlyphs: GlyphLayout[] = immutable
      ? prevGlyphs.slice()
      : prevGlyphs.map((g): GlyphLayout => ({ ...g, clip: [...g.clip] }))
    const nextEntries = entries.slice()
    for (let pi = 0; pi < dirtyIndices.length; pi++) {
      const bi = dirtyIndices[pi]!
      const prevEntry = entries[bi]!
      const block = prevEntry[0]
      const gStart = prevEntry[9]
      const gEnd = prevEntry[10]
      const [nextColor, style] = paintVals[pi]!
      const prevColor = prevEntry[12][15]
      const nextInl: InlineStyle = [...prevEntry[12]] as InlineStyle
      nextInl[15] = nextColor
      ;(nextInl as unknown[])[19] = undefined
      if (!sameBox4(prevColor, nextColor)) {
        markRange(gStart, gEnd)
        for (let k = gStart; k < gEnd; k++) nextGlyphs[k] = { ...nextGlyphs[k]!, color: nextColor }
      }
      const updatedEntry: MultiBlockEntry = [...prevEntry] as MultiBlockEntry
      updatedEntry[3] = block.attributes.length
      updatedEntry[4] = block.getAttribute('style')
      updatedEntry[5] = block.className
      updatedEntry[12] = nextInl
      updatedEntry[14] = captureStyleSnap(block, style)
      updatedEntry[20] = style
      updatedEntry[22] = block.hasAttribute('class')
      nextEntries[bi] = updatedEntry
      cachedBlockTemplates.delete(block)
    }
    if (reboundNodes) {
      for (const [bi, tn] of reboundNodes) {
        if (nextEntries[bi]![1] !== tn) {
          const ue: MultiBlockEntry = [...nextEntries[bi]!] as MultiBlockEntry
          ue[1] = tn
          nextEntries[bi] = ue
        }
      }
    }
    return finishMulti(nextGlyphs, nextEntries, prevGlyphSummary, true)
  }

  let blockDys: Float64Array | null = null
  let dirtyBoxes: Map<number, DOMRect> | null = null
  if (hasInFlowDirty) {
    dirtyBoxes = new Map()
    let allDirtySameBox = dRootH === 0
    // An edit in a line, a table row or a float can move what stands before it.
    let stackedDirty = true
    for (const bi of dirtyIndices) {
      const entry = entries[bi]!
      const prevBox = entry[19]
      if (isFloat(entry[14]) || /inline|table-|ruby/.test(entry[14][0]!)) stackedDirty = false
      const rect = entry[0].getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return fullCapture()
      const relLeft = rect.left - rootLeft
      const relTop = rect.top - rootTop
      if (!entry[8] && (relLeft !== prevBox[0] || rect.width !== prevBox[2])) {
        return fullCapture()
      }
      if (
        allDirtySameBox &&
        (relLeft !== prevBox[0] ||
          relTop !== prevBox[1] ||
          rect.width !== prevBox[2] ||
          rect.height !== prevBox[3])
      ) {
        allDirtySameBox = false
      }
      dirtyBoxes.set(bi, rect)
    }
    const isHorizBlockRoot =
      stackedDirty &&
      !!rootStyle &&
      (rootStyle.display === 'block' || rootStyle.display === 'flow-root') &&
      [rootStyle.columnCount, rootStyle.columnWidth].every((v) => !v || v === 'auto') &&
      !verticalMode(rootStyle.writingMode, rootStyle.textOrientation)
    if (!allDirtySameBox || !isHorizBlockRoot) {
      blockDys = new Float64Array(blockCount)
      let expectedDy = 0
      const firstDirty = isHorizBlockRoot ? dirtyIndices[0]! : 0
      let dPtr = 0
      for (let i = 0; i < blockCount; i++) {
        const entry = entries[i]!
        // What stands above the edit stays, but a positioned block or a float can follow the height.
        if (i < firstDirty && entry[14][3] === 'static' && !isFloat(entry[14])) continue
        const prevBox = entry[19]
        const isDirty = dPtr < dirtyIndices.length && dirtyIndices[dPtr] === i
        const rect = isDirty ? dirtyBoxes.get(i)! : entry[0].getBoundingClientRect()
        if (!isDirty && (rect.width <= 0 || rect.height <= 0)) return fullCapture()
        const relLeft = rect.left - rootLeft
        const dy = rect.top - rootTop - prevBox[1]
        if (isDirty) {
          dPtr++
          if (!entry[8]) {
            if (Math.abs(dy - expectedDy) >= 0.02) return fullCapture()
            expectedDy += rect.height - prevBox[3]
          }
        } else if (
          relLeft !== prevBox[0] ||
          rect.width !== prevBox[2] ||
          rect.height !== prevBox[3] ||
          (!entry[8] && Math.abs(dy - expectedDy) >= 0.02)
        ) {
          return fullCapture()
        }
        if (!isDirty) blockDys[i] = dy
      }
    }
  }

  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  const invScale = 1 / pixelsPerUnit
  const nextRects = resolveIncRects(
    prevSnapshot.rects,
    rootWidth,
    liveRootHeight,
    invScale,
    dRootH,
    false,
    rootBg,
  )
  if (nextRects === null) return fullCapture()
  const rtlReflow = options.rtlReflow !== false
  const textBackend = options.textBackend ?? 'sdf'
  const liveTmplPrefix =
    dRootH === 0
      ? tmplPrefix
      : tmplPrefixOf(liveRootHeight, rootLeft, deviceScale, invScale, options)
  const me = createMeasureEnv(document, view, true, nativeCanvas)
  let st: ReturnType<typeof createSequenceTracker> | undefined
  let range: Range | undefined
  let reusedRange = false
  const dirtyRequests = new Map<string, GlyphRequest>()
  let needsRequestRebuild = false
  const requestKey = makeIncRequestKey(
    requestMap,
    ensureKnownRequests,
    dirtyRequests,
    textBackend,
    () => {
      needsRequestRebuild = true
    },
  )

  type DirtyResult = readonly [
    bi: number,
    entry: MultiBlockEntry,
    textNode: Text,
    text: string,
    relRect: BlockBox,
    glyphs: MutableGlyph[],
    clip: [number, number, number, number],
    blockLayout: TextBlockLayout,
    lineCount: number,
    boxHeight: number,
    offCssGrid: boolean,
    offDevGrid: boolean,
    reqList: readonly GlyphRequest[],
    language?: string | undefined,
  ]
  const results: DirtyResult[] = []
  let nextOffCssCount = offCssCount
  let nextOffDevCount = offDevCount
  let totalDelta = 0
  let lineDelta = 0

  try {
    for (const bi of dirtyIndices) {
      const entry = entries[bi]!
      const block = entry[0]
      const textNode = block.firstChild as Text
      const inline = entry[12]
      const blockStyle = entry[13]
      const bo = entry[15]
      if (!sameStyleSnap(entry[14], entry[0], entry[20] ?? view.getComputedStyle(entry[0]))) {
        return fullCapture()
      }
      const textData = textNode.data
      if (!hasInFlowDirty && dRootH === 0 && entry[21] !== null) {
        const fastRes = runZeroLayoutNowrapBlock(
          entry,
          bi,
          textData,
          rootLeft,
          rootTop,
          liveRootBottom,
          pixelsPerUnit,
          invScale,
          me,
          dirtyRequests,
          requestKey,
        )
        if (fastRes) {
          totalDelta += fastRes[0].length - (entry[10] - entry[9])
          lineDelta += 1 - entry[11]
          results.push([
            bi,
            entry,
            textNode,
            textData,
            fastRes[1],
            fastRes[0],
            fastRes[2],
            fastRes[3],
            1,
            fastRes[4],
            entry[17],
            entry[18],
            fastRes[5],
          ])
          continue
        }
      }
      const blockRect = dirtyBoxes?.get(bi) ?? block.getBoundingClientRect()
      if (blockRect.width <= 0 || blockRect.height <= 0) {
        return fullCapture()
      }
      if (!range) [range, reusedRange] = createRangeForRead(document, true)
      st ??= createSequenceTracker()
      const relLeft = blockRect.left - rootLeft
      const relTop = blockRect.top - rootTop
      const relWidth = blockRect.width
      const relHeight = blockRect.height
      const clip = rectToClip(blockRect, rootLeft, liveRootBottom, invScale)
      const layoutClip = [clip[0], clip[1], clip[2], clip[3]] as const
      const [, , insetLeft, insetRight, , , rtl, align, lastAlign, , lineHeightRaw] = blockStyle
      const blockLeft = clip[0] + insetLeft * invScale
      const blockWidth = clip[2] - clip[0] - (insetLeft + insetRight) * invScale
      const dirtyGlyphs: MutableGlyph[] = []
      const [grid, trackLayoutGrid] = makeIncGrid(true, rootLeft, deviceScale)
      st[1]()
      const rs = makeIncRangeCtx(
        options,
        undefined,
        rootLeft,
        rootTop,
        liveRootBottom,
        invScale,
        nativeCanvas,
        deviceScale,
        tmplPrefix,
        range,
        dirtyGlyphs,
        dirtyRequests,
        grid,
        me,
        st,
        block,
        bi,
        blockStyle,
        [relLeft, relTop, relWidth, relHeight],
        clip,
        blockRect,
        trackLayoutGrid,
        requestKey,
      )
      if (!runFastTextNode(rs, inline, textNode, textData, 0)) {
        runSlowRangeTextNode(rs, inline, textNode, block, 1, textData, undefined, 0)
      }
      if (dirtyGlyphs.length > 0 && rs[53] !== entry[16]) {
        return fullCapture()
      }
      nextOffCssCount += (grid[2] ? 1 : 0) - (entry[17] ? 1 : 0)
      nextOffDevCount += (grid[3] ? 1 : 0) - (entry[18] ? 1 : 0)

      clip[0] = (rs[49] - rootLeft) * invScale
      clip[2] = (rs[50] - rootLeft) * invScale
      clip[1] = (liveRootBottom - rs[52]) * invScale
      clip[3] = (liveRootBottom - rs[51]) * invScale

      const reqList: GlyphRequest[] = []
      const seenReq = dirtyGlyphs.length > 16 ? (fastSeenReq.clear(), fastSeenReq) : null
      for (const g of dirtyGlyphs) {
        if (bo !== undefined) g.baselineOffset = bo
        const key = g.glyphKey
        const req = dirtyRequests.get(key) ?? requestMap.get(key) ?? knownRequests?.get(key)
        if (req) pushUniqueReq(reqList, seenReq, req)
      }
      const blockLineCount = st[0].size
      const newBlockLayout = computeBlockLayout(
        dirtyGlyphs,
        0,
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
      )
      totalDelta += dirtyGlyphs.length - (entry[10] - entry[9])
      lineDelta += blockLineCount - entry[11]
      results.push([
        bi,
        entry,
        textNode,
        textData,
        rs[32],
        dirtyGlyphs,
        clip,
        newBlockLayout,
        blockLineCount,
        rs[53],
        grid[2],
        grid[3],
        reqList.length > 0 ? reqList : [],
        rs[57],
      ])
    }
    if (nextOffCssCount > 0 !== offCssCount > 0 || nextOffDevCount > 0 !== offDevCount > 0) {
      return fullCapture()
    }
  } finally {
    if (reusedRange && range) {
      range.setStart(document.documentElement, 0)
      range.collapse(true)
    }
  }

  const prevGlyphs = prevSnapshot.glyphs
  const prevCount = prevGlyphs.length
  const newCount = prevCount + totalDelta
  const immutable = isImmutableCapture()
  const nextBlocks = prevSnapshot.blocks.slice()

  const updateDirtyEntry = (
    res: DirtyResult,
    newStart: number,
    newEnd: number,
  ): MultiBlockEntry => {
    const [
      bi,
      prevEntry,
      tn,
      txt,
      rel,
      glyphs,
      clip,
      blockLayout,
      lineCount,
      bh,
      occ,
      odc,
      reqList,
      language,
    ] = res
    const updatedEntry: MultiBlockEntry = [...prevEntry] as MultiBlockEntry
    updatedEntry[1] = tn
    updatedEntry[2] = txt
    updatedEntry[9] = newStart
    updatedEntry[10] = newEnd
    updatedEntry[11] = lineCount
    updatedEntry[17] = occ
    updatedEntry[18] = odc
    updatedEntry[19] = rel
    updatedEntry[21] = movedLine(prevEntry[21], rel[1] - prevEntry[19][1])
    updatedEntry[23] = language ?? prevEntry[23]
    const prevTmpl = cachedBlockTemplates.get(prevEntry[0])
    if (prevTmpl) {
      const tmpl: typeof prevTmpl = [...prevTmpl]
      tmpl[0] = [clip[0], clip[1], clip[2], clip[3]]
      tmpl[2] = reqList
      tmpl[8] = tn
      tmpl[9] = txt
      tmpl[10] = rel
      tmpl[11] = liveTmplPrefix
      tmpl[14] = bi
      tmpl[17] = occ
      tmpl[18] = odc
      tmpl[19] = bh
      tmpl[20] = lineCount
      tmpl[21] = blockLayout
      tmpl[26] = updatedEntry[23]
      setTmplSlice(tmpl, glyphs, 0, glyphs.length, immutable, clip)
      cachedBlockTemplates.set(prevEntry[0], tmpl)
    }
    return updatedEntry
  }

  // A grow and a shrink can cancel each other while shifting every label
  // between them. Check each block before visiting just the dirty entries.
  stableOffsets &&= immutable && results.every((r) => r[5].length === r[1][10] - r[1][9])
  const nextGlyphs = stableOffsets ? prevGlyphs.slice() : new Array<GlyphLayout>(newCount)
  const nextEntries = stableOffsets ? entries.slice() : new Array<MultiBlockEntry>(blockCount)
  let dstCursor = 0
  let shift = 0
  const skipClean = stableOffsets && !reboundNodes
  let dIdx = 0
  for (let cursor = 0; cursor < (skipClean ? results.length : blockCount); cursor++) {
    const i = skipClean ? results[cursor]![0] : cursor
    const prevEntry = entries[i]!
    const rebound = reboundNodes?.get(i)
    if (dIdx < results.length && results[dIdx]![0] === i) {
      const res = results[dIdx++]!
      const oldStart = prevEntry[9]
      const oldEnd = prevEntry[10]
      const newStart = oldStart + shift
      const newEnd = newStart + res[5].length
      if (stableOffsets) dstCursor = newStart
      for (const g of res[5]) nextGlyphs[dstCursor++] = g
      shift += res[5].length - (oldEnd - oldStart)
      nextBlocks[i] = res[7]
      nextEntries[i] = updateDirtyEntry(res, newStart, newEnd)
      if (oldEnd > oldStart || res[5].length > 0) {
        markRange(oldStart, oldEnd)
      }
    } else {
      const gStart = prevEntry[9]
      const gEnd = prevEntry[10]
      const dy = blockDys ? blockDys[i]! : 0
      const shiftY = (dRootH - dy) * invScale
      const shifted = shiftY !== 0
      let blockClip: readonly [number, number, number, number] | undefined
      if (!shifted) {
        if (stableOffsets && shift === 0) {
          dstCursor = gEnd
        } else if (immutable) {
          for (let k = gStart; k < gEnd; k++) nextGlyphs[dstCursor++] = prevGlyphs[k]!
        } else {
          for (let k = gStart; k < gEnd; k++) {
            const g = prevGlyphs[k]!
            nextGlyphs[dstCursor++] = { ...g, clip: [...g.clip] }
          }
        }
      } else {
        let prevSrcClip: readonly [number, number, number, number] | undefined
        let nextSrcClip: [number, number, number, number] | undefined
        for (let k = gStart; k < gEnd; k++) {
          const g = prevGlyphs[k]!
          if (g.clip !== prevSrcClip) {
            prevSrcClip = g.clip
            nextSrcClip = [g.clip[0], g.clip[1] + shiftY, g.clip[2], g.clip[3] + shiftY]
            blockClip ??= nextSrcClip
          }
          nextGlyphs[dstCursor++] = {
            ...g,
            lineBottom: g.lineBottom + shiftY,
            clip: nextSrcClip!,
          }
        }
        if (gEnd > gStart) {
          const prevBl = prevSnapshot.blocks[i]!
          nextBlocks[i] = {
            ...prevBl,
            firstBaseline: prevBl.firstBaseline + shiftY,
            clip: [
              prevBl.clip[0],
              prevBl.clip[1] + shiftY,
              prevBl.clip[2],
              prevBl.clip[3] + shiftY,
            ],
          }
          markRange(gStart, gEnd)
        }
      }
      if (shift === 0 && !rebound && dy === 0) {
        if (!stableOffsets) nextEntries[i] = prevEntry
      } else {
        const shiftedEntry: MultiBlockEntry = [...prevEntry] as MultiBlockEntry
        if (rebound) shiftedEntry[1] = rebound
        shiftedEntry[9] = gStart + shift
        shiftedEntry[10] = gEnd + shift
        if (dy !== 0) {
          const pb = prevEntry[19]
          shiftedEntry[19] = [pb[0], pb[1] + dy, pb[2], pb[3]]
          shiftedEntry[21] = movedLine(prevEntry[21], dy)
        }
        nextEntries[i] = shiftedEntry
      }
      if (rebound || dy !== 0 || dRootH !== 0) {
        const tmpl = cachedBlockTemplates.get(prevEntry[0])
        if (tmpl && (tmpl[8] === prevEntry[1] || rebound)) {
          const newStart = gStart + shift
          const newEnd = gEnd + shift
          const nextRel = nextEntries[i]![19]
          const nextClip: readonly [number, number, number, number] = shifted
            ? [tmpl[0][0], tmpl[0][1] + shiftY, tmpl[0][2], tmpl[0][3] + shiftY]
            : tmpl[0]
          const nextTmpl: typeof tmpl = [...tmpl]
          nextTmpl[8] = rebound ?? tmpl[8]
          nextTmpl[10] = nextRel
          nextTmpl[11] = liveTmplPrefix
          nextTmpl[0] = nextClip
          nextTmpl[21] = nextBlocks[i]!
          if (shifted) {
            setTmplSlice(nextTmpl, nextGlyphs, newStart, newEnd, immutable, blockClip ?? nextClip)
          }
          cachedBlockTemplates.set(prevEntry[0], nextTmpl)
        }
      }
    }
  }

  let oMinZ = Infinity
  let dOld = 0
  let dNew = 0
  let dMinZ = Infinity
  let dMaxZ = -Infinity
  let dMaxSeq = 0
  let oMaxZ = -Infinity
  let oMaxSeq = 0
  for (const res of results) {
    const oldS = res[1][9]
    const oldE = res[1][10]
    dOld += oldE - oldS
    const [dz0, dz1, ds] = scanGlyphs(res[5])
    dNew += res[5].length
    if (dz0 < dMinZ) dMinZ = dz0
    if (dz1 > dMaxZ) dMaxZ = dz1
    if (ds > dMaxSeq) dMaxSeq = ds
    const [oz0, oz1, os] = scanGlyphs(prevGlyphs, oldS, oldE)
    if (oz0 < oMinZ) oMinZ = oz0
    if (oz1 > oMaxZ) oMaxZ = oz1
    if (os > oMaxSeq) oMaxSeq = os
  }
  const nextSum = resolveGlyphSummary(
    prevGlyphSummary,
    prevCount,
    newCount,
    dOld,
    dNew,
    dMinZ,
    dMaxZ,
    dMaxSeq,
    oMinZ,
    oMaxZ,
    oMaxSeq,
    nextGlyphs,
  )

  const [nextRequestList, nextAtlasSignature, nextRequestMap] = finalizeIncRequests(
    needsRequestRebuild,
    prevSnapshot,
    nextGlyphs,
    requestMap,
    knownRequests,
    extraRequests,
  )

  return finishMulti(
    nextGlyphs,
    nextEntries,
    nextSum,
    false,
    liveRootHeight * invScale,
    nextRects,
    nextBlocks,
    nextRequestList,
    nextAtlasSignature,
    prevSnapshot.lineCount + lineDelta,
    needsRequestRebuild,
    liveTmplPrefix,
    nextOffCssCount,
    nextOffDevCount,
    nextRequestMap,
  )
}
