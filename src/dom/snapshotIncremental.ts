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
} from './markup.js'
import {
  DEPTH_ATTRIBUTE,
  EMPTY_GLYPHS,
  EMPTY_NUMBERS,
  EMPTY_REQS,
  EXTRA_GLYPHS_ATTRIBUTE,
  EXTRA_GLYPHS_SELECTOR,
  LEGACY_DEPTH_ATTRIBUTE,
  LEGACY_EXTRA_GLYPHS_ATTRIBUTE,
  MAX_SHARED_FONT_CACHES,
  SINGLE_CHAR,
  allocateSnapEpoch,
  blockStyleKey,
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
  fontRequestKey,
  fontsReadyState,
  formatCanvasFont,
  getSharedReqEntry,
  inlineStyleKey,
  inset,
  isHidden,
  isNativeFn,
  kernFastWords,
  offLayoutGrid,
  parsePx,
  pendingMultiRoots,
  physicalAlign,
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
] as const
type StyleSnapshot = readonly string[]

interface NowrapBlockMetrics {
  readonly lineRelLeft: number
  readonly lineRelTop: number
  readonly lineRelBottom: number
  readonly boxHeight: number
  readonly blockRelLeft: number
  readonly blockRelTop: number
  readonly blockRelWidth: number
  readonly blockRelHeight: number
  readonly autoWidth: boolean
}

type RootParentMeta = readonly [
  parent: HTMLElement,
  attrCount: number,
  styleAttr: string | null,
  className: string,
  id: string,
  styleDecl: CSSStyleDeclaration,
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
  sd: CSSStyleDeclaration,
  nw: NowrapBlockMetrics | null,
]

type MultiBlockCache = readonly [
  root: HTMLElement,
  ok: string,
  tp: string,
  fs: number,
  fst: string | undefined,
  osc: unknown,
  nb: boolean,
  nc: boolean,
  mk: boolean,
  mb: boolean,
  ds: number,
  rb: readonly [
    left: number,
    top: number,
    right: number,
    bottom: number,
    width: number,
    height: number,
  ],
  rmeta: readonly [
    attrCount: number,
    styleAttr: string | null,
    className: string,
    id: string,
    depthAttr: string | null,
  ],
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
const knownRequestsByCache = new WeakMap<MultiBlockCache, Map<string, GlyphRequest>>()
const extraReqsByCache = new WeakMap<object, readonly GlyphRequest[]>()
const incrementalSnapshots = new WeakSet<DomLayoutSnapshot>()

interface SingleBlockElement {
  readonly el: HTMLElement
  readonly attrCount: number
  readonly styleAttr: string | null
  readonly className: string
  readonly id: string
  readonly depthAttr: string | null
  readonly childNodeCount: number
  readonly cssStyle: CSSStyleDeclaration
  readonly styleSnap: StyleSnapshot
}

interface SingleBlockRun {
  readonly textNode: Text
  readonly parent: HTMLElement
  readonly text: string
  readonly inline: InlineStyle
  readonly cachedNode: CachedFastTextGlyphs | null
  readonly word: CachedFastWordLayout | null
  readonly from: number
  readonly to: number
  readonly bo: number | undefined
  readonly boxHeight: number
  readonly lineRects: Float64Array
  readonly lineGlyphCounts: Int32Array
  readonly lineStartWords: Int32Array
  readonly lineStartGlyphs: Int32Array
  readonly suffixBounds: Float64Array
  readonly flags: number
  readonly gap: number
  readonly prevLineBottom: number
  readonly firstLineSeq: number
  readonly endFlags: number
  readonly endGap: number
  readonly endMarkAnchorLineKey: number
  readonly endPrevTop: number
  readonly endPrevBottom: number
  readonly endPrevHeight: number
  readonly offCssGrid: boolean
  readonly offDevGrid: boolean
}

interface SingleBlockCache {
  readonly root: HTMLElement
  readonly optKey: string
  readonly tmplPrefix: string
  readonly fontSetState: number
  readonly offscreenCtor: unknown
  readonly nativeBrowser: boolean
  readonly nativeCanvas: boolean
  readonly measuresKerning: boolean
  readonly measuresBaselines: boolean
  readonly deviceScale: number
  readonly cachedRootRect: readonly [number, number, number, number, number, number]
  readonly rootMeta: readonly [number, string | null, string, string, string | null]
  readonly sheetSig: string
  readonly rootStyle: CSSStyleDeclaration | undefined
  readonly rootVisSnap: StyleSnapshot | undefined
  readonly rootLayoutSig: string
  readonly rootMatchedBlock: boolean
  readonly block: HTMLElement
  readonly blockStyle: BlockStyle
  readonly blockCssStyle: CSSStyleDeclaration
  readonly blockRelRect: BlockBox
  readonly elements: readonly SingleBlockElement[]
  readonly runs: readonly SingleBlockRun[]
  readonly requestMap: ReadonlyMap<string, GlyphRequest>
  readonly knownRequests?: Map<string, GlyphRequest>
  readonly glyphSummary: readonly [minZ: number, maxZ: number, maxSeq: number]
  readonly offCssGrid: boolean
  readonly offDevGrid: boolean
  readonly prevClip: readonly [number, number, number, number]
}

const singleBlockCaches = new WeakMap<DomLayoutSnapshot, SingleBlockCache>()

/** @internal Localized edit metadata emitted by `collectDomSnapshotIncremental`. */
export interface SnapshotIncrementalPatch {
  readonly dirtyStart: number
  readonly dirtyOldEnd: number
  readonly dirtyNewEnd: number
  readonly prevCount: number
  readonly newCount: number
  readonly constZ: number | null
  readonly maxSequence: number
  readonly minZ: number
  readonly maxZ: number
  readonly needsRequestRebuild: boolean
  readonly geometryOnly?: boolean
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
  return o.svg ||
    o.textShaping === 'browser' ||
    (o.layoutEngine ?? 'range') !== 'range' ||
    o.outline === 'css' ||
    o.dropShadow === 'css' ||
    o.pixelSnap ||
    o.reshape
    ? null
    : optKeyStr(o)
}

const styleNodeIds = new WeakMap<Node, number>()
let nextStyleNodeId = 1

function stylesheetSignature(root: Element): string {
  const rootNode = root.getRootNode() as { styleSheets?: StyleSheetList }
  const sheets = rootNode.styleSheets
  if (!sheets?.length) return '0'
  let sig = `${sheets.length}`
  for (let i = 0, len = sheets.length; i < len; i++) {
    const s = sheets[i]!
    if (s.disabled) sig += '|D'
    else {
      let rulesLen = -1
      try {
        rulesLen = s.cssRules.length
      } catch {
        // Cross-origin stylesheet: cssRules is inaccessible; fall back to ownerNode text length.
      }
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

function sameStyleSnap(a: StyleSnapshot, el: Element, s: CSSStyleDeclaration): boolean {
  const len = STYLE_SNAP_PROPS.length
  for (let i = 0; i < len; i++) {
    if (a[i] !== s[STYLE_SNAP_PROPS[i]!]) return false
  }
  return a[len] === transformOf(el, s)
}

const PX_DIM_RE = /^-?\d+(?:\.\d+)?px$/
const isPxOrZero = (value: string): boolean => value === '0' || PX_DIM_RE.test(value)
const isAutoOrEmpty = (value: string): boolean => value === 'auto' || value === ''

interface StyleMapLike {
  get(prop: string): { toString(): string } | undefined
}
const styleMapOf = (el: HTMLElement): StyleMapLike | null => {
  const fn = (el as { computedStyleMap?: () => StyleMapLike }).computedStyleMap
  if (typeof fn !== 'function') return null
  try {
    return fn.call(el)
  } catch {
    return null
  }
}
// Resolved CSSOM dimensions can force layout. Read them only when Typed OM lacks a value.
const typedValue = (map: StyleMapLike | null, prop: string): string | undefined =>
  map?.get(prop)?.toString()
/** `transform` as computed: reading it from getComputedStyle() would force a layout. */
const transformOf = (el: Element, s: CSSStyleDeclaration): string =>
  styleMapOf(el as HTMLElement)
    ?.get('transform')
    ?.toString() ?? s.transform

const hasAttr = (el: Element, a: string, b: string): boolean =>
  el.hasAttribute(a) || el.hasAttribute(b)
const tmplPrefixOf = (h: number, left: number, ds: number, inv: number, o: DomSdfOptions): string =>
  `${h}|${left}|${ds}|${inv}|${o.bakeSize ?? 96}|${o.cjkLineBreaking !== false}|${o.rtlReflow !== false}|${o.textBackend ?? 'sdf'}|${shapesClusters(o)}`

function resolveRootInvariant(
  root: HTMLElement,
  rootStyle: CSSStyleDeclaration | undefined,
  rootRect: DOMRect,
  view: Window,
): readonly [boolean, RootParentMeta | null] {
  if (!rootStyle || rootRect.width <= 0 || rootRect.height <= 0) return [false, null]
  const rootMap = styleMapOf(root)
  if ((typedValue(rootMap, 'transform') ?? rootStyle.transform) !== 'none') return [false, null]
  const pos = rootStyle.position
  if (pos !== 'fixed' && pos !== 'absolute') return [false, null]
  const contain = rootStyle.contain
  const hasSizeLayoutContain =
    contain === 'strict' || (contain.includes('size') && contain.includes('layout'))
  const explicitDims =
    (isPxOrZero(root.style.width) && isPxOrZero(root.style.height)) ||
    (isPxOrZero(typedValue(rootMap, 'width') ?? '') &&
      isPxOrZero(typedValue(rootMap, 'height') ?? ''))
  if (!hasSizeLayoutContain && !explicitDims) return [false, null]
  if (
    !isAutoOrEmpty(typedValue(rootMap, 'right') ?? rootStyle.right) ||
    !isAutoOrEmpty(typedValue(rootMap, 'bottom') ?? rootStyle.bottom)
  ) {
    return [false, null]
  }
  if (
    (!isPxOrZero(typedValue(rootMap, 'left') ?? rootStyle.left) && !isPxOrZero(root.style.left)) ||
    (!isPxOrZero(typedValue(rootMap, 'top') ?? rootStyle.top) && !isPxOrZero(root.style.top))
  ) {
    return [false, null]
  }
  if (pos === 'fixed') return [true, null]
  const parent = root.parentElement
  if (!parent) return [false, null]
  const ps = view.getComputedStyle(parent)
  const parentMap = styleMapOf(parent)
  if (ps.position !== 'fixed' || (typedValue(parentMap, 'transform') ?? ps.transform) !== 'none') {
    return [false, null]
  }
  if (
    isAutoOrEmpty(typedValue(parentMap, 'right') ?? ps.right) &&
    isAutoOrEmpty(typedValue(parentMap, 'bottom') ?? ps.bottom) &&
    (isPxOrZero(typedValue(parentMap, 'left') ?? ps.left) || isPxOrZero(parent.style.left)) &&
    (isPxOrZero(typedValue(parentMap, 'top') ?? ps.top) || isPxOrZero(parent.style.top))
  ) {
    return [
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
  }
  return [false, null]
}

const elMetaOf = (el: Element): readonly [number, string | null, string, string, string | null] => [
  el.attributes.length,
  el.getAttribute('style'),
  el.className,
  el.id,
  el.getAttribute(DEPTH_ATTRIBUTE) ?? el.getAttribute(LEGACY_DEPTH_ATTRIBUTE),
]

const applyRunBo = (
  glyphs: readonly MutableGlyph[],
  from: number,
  bo: number | undefined,
): void => {
  if (bo !== undefined) {
    for (let gi = from; gi < glyphs.length; gi++) glyphs[gi]!.baselineOffset = bo
  }
}

function summarizeGlyphs(
  glyphs: readonly GlyphLayout[],
  start = 0,
  end = glyphs.length,
): readonly [minZ: number, maxZ: number, maxSeq: number] {
  if (end <= start) return [0, 0, 0]
  const g0 = glyphs[start]!
  let minZ = g0.z
  let maxZ = g0.z
  let maxSeq = g0.sequence
  for (let i = start + 1; i < end; i++) {
    const g = glyphs[i]!
    if (g.z < minZ) minZ = g.z
    if (g.z > maxZ) maxZ = g.z
    if (g.sequence > maxSeq) maxSeq = g.sequence
  }
  return [minZ, maxZ, maxSeq]
}

const sameRootMeta = (
  root: HTMLElement,
  rootMeta: readonly [number, string | null, string, string, string | null],
  sheetSig: string,
  styleAttr: string | null,
): boolean =>
  root.attributes.length === rootMeta[0] &&
  styleAttr === rootMeta[1] &&
  root.className === rootMeta[2] &&
  root.id === rootMeta[3] &&
  (rootMeta[4] === null ||
    (root.getAttribute(DEPTH_ATTRIBUTE) ?? root.getAttribute(LEGACY_DEPTH_ATTRIBUTE)) ===
      rootMeta[4]) &&
  stylesheetSignature(root) === sheetSig

function commitIncSnapshot(
  width: number,
  height: number,
  glyphs: GlyphLayout[],
  rects: DomLayoutSnapshot['rects'],
  blocks: TextBlockLayout[],
  requests: readonly GlyphRequest[],
  atlasSignature: string,
  lineCount: number,
  patch: SnapshotIncrementalPatch,
  prevSnapshot: DomLayoutSnapshot,
  root: HTMLElement,
  rootStyle: CSSStyleDeclaration | undefined,
): DomLayoutSnapshot {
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
  const canNowrap =
    nativeCanvas && !options.reshape && !options.cjkLineBreaking && !options.pixelSnap

  const blockCount = blocks.length
  const glyphs = snapshot.glyphs
  const rootStyle = capturedRootStyles.get(glyphs)?.[1]
  const reqMap = new Map<string, GlyphRequest>()
  for (const r of snapshot.requests) reqMap.set(r.key, r)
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
      blockStyle[7] === 'left' &&
      blockStyle[8] === 'left' &&
      !blockStyle[9] &&
      blockStyle[2] === 0 &&
      blockStyle[3] === 0 &&
      transformOf(block, style) === 'none' &&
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
      const cachedCheck =
        bInlineStyle.right === '' &&
        bInlineStyle.bottom === '' &&
        bInlineStyle.width === '' &&
        bInlineStyle.minWidth === '' &&
        bInlineStyle.maxWidth === '' &&
        bInlineStyle.left !== '' &&
        bInlineStyle.top !== ''
          ? nowrapChecks.get(style)
          : undefined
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
        if (
          bInlineStyle.right === '' &&
          bInlineStyle.bottom === '' &&
          bInlineStyle.width === '' &&
          bInlineStyle.minWidth === '' &&
          bInlineStyle.maxWidth === '' &&
          bInlineStyle.left !== '' &&
          bInlineStyle.top !== ''
        ) {
          nowrapChecks.set(style, [validNowrap, autoWidth])
        }
      }
      if (validNowrap) {
        const g0 = glyphs[glyphStart]!
        const gLast = glyphs[glyphEnd - 1]!
        const lineRelLeft = g0.originX * pixelsPerUnit
        const lineRelBottom = rootRect.height - g0.lineBottom * pixelsPerUnit
        const lineRelTop = lineRelBottom - tmpl[19]
        if (
          Math.abs(lineRelLeft - tmpl[10][0]) <= 0.5 &&
          (!autoWidth ||
            Math.abs((gLast.originX + gLast.advance - g0.originX) * pixelsPerUnit - tmpl[10][2]) <=
              0.5)
        ) {
          nowrap = {
            lineRelLeft,
            lineRelTop,
            lineRelBottom,
            boxHeight: tmpl[19],
            blockRelLeft: tmpl[10][0],
            blockRelTop: tmpl[10][1],
            blockRelWidth: tmpl[10][2],
            blockRelHeight: tmpl[10][3],
            autoWidth,
          }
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
      tmpl[25]
        ? (block.getAttribute(DEPTH_ATTRIBUTE) ?? block.getAttribute(LEGACY_DEPTH_ATTRIBUTE))
        : null,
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
      style,
      nowrap,
    ]
  }
  const [rootBoxInvariant, rootParentMeta] = resolveRootInvariant(root, rootStyle, rootRect, view)
  const extraRequests = options.extraGlyphs
    ? collectExtraRequests(
        options.extraGlyphs,
        entries.map((e) => e[12][1]),
        options.textBackend,
        reqMap,
      )
    : undefined
  const cache: MultiBlockCache = [
    root,
    optKey,
    snapTmplPrefix,
    fontSetState,
    '',
    offscreenCtor,
    true,
    nativeCanvas,
    true,
    true,
    deviceScale,
    [rootRect.left, rootRect.top, rootRect.right, rootRect.bottom, rootRect.width, rootRect.height],
    elMetaOf(root),
    stylesheetSignature(root),
    rootStyle,
    rootStyle ? captureStyleSnap(root, rootStyle) : undefined,
    offCssCount,
    offDevCount,
    entries,
    reqMap,
    blockByEl,
    rootBoxInvariant,
    summarizeGlyphs(glyphs),
    rootParentMeta,
  ]
  multiBlockCaches.set(snapshot, cache)
  if (extraRequests) extraReqsByCache.set(cache, extraRequests)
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
  rtlReflow: boolean,
  textBackend: string,
  me: ReturnType<typeof createMeasureEnv>,
  requestMap: ReadonlyMap<string, GlyphRequest>,
  ensureKnownRequests: () => Map<string, GlyphRequest>,
  dirtyRequests: Map<string, GlyphRequest>,
  nativeMeasureWord = true,
): {
  readonly glyphs: MutableGlyph[]
  readonly relRect: BlockBox
  readonly clip: [number, number, number, number]
  readonly blockLayout: TextBlockLayout
  readonly boxHeight: number
  readonly offCssGrid: boolean
  readonly offDevGrid: boolean
  readonly reqList: readonly GlyphRequest[]
  readonly needsRequestRebuild: boolean
} | null {
  const m = entry[21]!
  const len = textData.length
  if (len === 0 || textData.charCodeAt(0) <= 32 || textData.charCodeAt(len - 1) <= 32) return null
  const inline = entry[12]
  const [
    decorations,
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
  me[5]()
  const wordCount = scanFastWords(textData, layoutFont, letterSpacing, widths, asciiWidths, me[2])
  if (wordCount <= 0 || fastHasConsecSpace) return null
  kernFastWords(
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
    textData,
    me[3],
    nativeMeasureWord ? me[1] : undefined,
  )

  const spaceCss =
    asciiWidths[32]! >= 0 ? asciiWidths[32]! : (asciiWidths[32] = me[1](layoutFont, ' '))
  const spaceAdvanceCss = spaceCss + letterSpacing
  let lineW = (wordCount - 1) * spaceAdvanceCss
  for (let w = 0; w < wordCount; w++) lineW += fastWWidth[w]!
  if (lineW <= 0) return null

  const pLeft = rootLeft + m.lineRelLeft
  const pTop = rootTop + m.lineRelTop
  const pBottom = rootTop + m.lineRelBottom
  const pRight = pLeft + lineW
  const relWidth = m.autoWidth ? lineW : m.blockRelWidth
  const relRect: BlockBox = [m.blockRelLeft, m.blockRelTop, relWidth, m.blockRelHeight]
  const blockLeftCss = rootLeft + m.blockRelLeft
  const blockTopCss = rootTop + m.blockRelTop
  const blockBottomCss = blockTopCss + m.blockRelHeight
  const layoutClip: [number, number, number, number] = [
    m.blockRelLeft * invScale,
    (liveRootBottom - blockBottomCss) * invScale,
    (m.blockRelLeft + relWidth) * invScale,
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
  let needsRequestRebuild = false
  const lineBottom = (liveRootBottom - pBottom) * invScale
  const bo = entry[15]
  let penCss = pLeft
  let seq = 0
  let gi = 0
  let prevGlyph: MutableGlyph | undefined
  let prefix = ''
  for (let w = 0; w < wordCount; w++) {
    const firstWord = w === 0
    if (!firstWord) penCss += spaceAdvanceCss
    const ws = fastWStart[w]!
    const we = fastWEnd[w]!
    for (let ci = ws; ci < we; ci++) {
      const c0 = textData.charCodeAt(ci)
      const ch = c0 < 128 ? SINGLE_CHAR[c0]! : textData[ci]!
      let key = c0 < 128 ? asciiKeys[c0] : keys.get(ch)
      if (key === undefined) {
        key = `${(prefix ||= fontRequestKey(font, textBackend))}\u0000${ch}`
        if (c0 < 128) asciiKeys[c0] = key
        else keys.set(ch, key)
      }
      let req = requestMap.get(key)
      if (!req) {
        needsRequestRebuild = true
        const known = ensureKnownRequests()
        req = known.get(key)
        if (!req) {
          req = { key, character: ch, font }
          known.set(key, req)
        }
      }
      if (!dirtyRequests.has(key)) dirtyRequests.set(key, req)
      pushUniqueReq(reqList, seenReq, req)

      const originX = (penCss + fastXs[ci]! - rootLeft) * invScale
      const advance = (fastCharW[ci]! + letterSpacing) * invScale
      const isWordStart = ci === ws
      if (prevGlyph !== undefined) {
        const nextAdvance = originX - prevGlyph.originX
        const setDecWidth = !firstWord && isWordStart && prevGlyph.decorationWidth === undefined
        if (nextAdvance !== prevGlyph.advance || setDecWidth) {
          if (setDecWidth) prevGlyph.decorationWidth = prevGlyph.advance
          prevGlyph.advance = nextAdvance
        }
      }
      const glyph: MutableGlyph = {
        glyphKey: key,
        fontSize,
        originX,
        lineBottom,
        advance,
        block: bi,
        breakBefore: isWordStart ? 'soft' : 'none',
        clip,
        color,
        sequence: seq++,
        z,
      }
      if (rtlReflow) {
        glyph.decorations = decorations
        glyph.decorationWidth = advance
      }
      if (bo !== undefined) glyph.baselineOffset = bo
      dirtyGlyphs[gi++] = glyph
      prevGlyph = glyph
    }
    penCss += fastWWidth[w]!
  }

  const lineHeightRaw = entry[13][10]
  const firstSize = dirtyGlyphs[0]!.fontSize * pixelsPerUnit
  const cssPitch =
    entry[13][12] === firstSize
      ? entry[13][13]!
      : (entry[13][13] = parsePx(lineHeightRaw, firstSize * 1.2, firstSize) * invScale)
  entry[13][12] = firstSize
  const blockLayout: TextBlockLayout = {
    left: layoutClip[0],
    firstBaseline: lineBottom,
    linePitch: cssPitch,
    width: layoutClip[2] - layoutClip[0],
    clip: layoutClip,
  }
  return {
    glyphs: dirtyGlyphs,
    relRect,
    clip,
    blockLayout,
    boxHeight: m.boxHeight,
    offCssGrid: entry[17],
    offDevGrid: entry[18],
    reqList: reqList.length > 0 ? reqList : EMPTY_REQS,
    needsRequestRebuild,
  }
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
): InlineStyle {
  const family = style.fontFamily
  const size = parsePx(style.fontSize, 16)
  const weight = style.fontWeight || '400'
  const fontStyle = style.fontStyle || 'normal'
  const stretch = style.fontStretch || 'normal'
  const rawVariant = style.fontVariant
  const variant = rawVariant || style.fontVariantCaps || 'normal'
  const kerning = style.fontKerning || 'auto'
  const featureSettings = style.fontFeatureSettings || 'normal'
  const variationSettings = style.fontVariationSettings || 'normal'
  const opticalSizing = style.fontOpticalSizing || 'auto'
  const key = `${family}|${weight}|${fontStyle}|${stretch}|${variant}|${kerning}|${featureSettings}|${variationSettings}|${opticalSizing}`
  const font: FontStyleSnapshot = {
    key,
    canvasFont: formatCanvasFont(family, weight, fontStyle, rawVariant, bakeSize),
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
  const layoutFont = formatCanvasFont(family, weight, fontStyle, rawVariant, size)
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
    shared[5],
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
    `${layoutFont}|${spacing}|${wordSpacing}`,
  ]
}

function makeIncGrid(
  trackBlock: boolean,
  rootLeft: number,
  absRootLeft: number,
  deviceScale: number,
  scale64Device: number,
) {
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
  fonts: Iterable<FontStyleSnapshot>,
  textBackend: DomTextBackend | undefined,
  reqMap: ReadonlyMap<string, GlyphRequest>,
): readonly GlyphRequest[] | undefined {
  if (!extraGlyphs) return undefined
  const extra = new Map<string, GlyphRequest>()
  for (const ch of glyphClusters(extraGlyphs)) {
    if (/^\s$/u.test(ch)) continue
    for (const font of fonts) {
      const key = `${fontRequestKey(font, textBackend)}\u0000${ch}`
      const req = reqMap.get(key)
      if (req && !extra.has(key)) extra.set(key, req)
    }
  }
  return extra.size > 0 ? Array.from(extra.values()) : undefined
}

function rebuildIncrementalRequests(
  nextGlyphs: readonly GlyphLayout[],
  fallbackKnown: ReadonlyMap<string, GlyphRequest>,
  extraRequests?: readonly GlyphRequest[],
): readonly [readonly GlyphRequest[], string, ReadonlyMap<string, GlyphRequest>] {
  const reqMap = new Map<string, GlyphRequest>()
  if (extraRequests) for (const r of extraRequests) reqMap.set(r.key, r)
  for (let i = 0, n = nextGlyphs.length; i < n; i++) {
    const key = nextGlyphs[i]!.glyphKey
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
  onNewReq?: () => void,
  snapEpoch?: number,
) {
  let lastEpochFont: FontStyleSnapshot | undefined
  let lastEpochArr: Int32Array | undefined
  return (
    font: FontStyleSnapshot,
    keys: Map<string, string>,
    character: string,
    asciiKeys?: (string | undefined)[],
    shaping?: TextShaping,
  ): string => {
    const code = asciiKeys && character.length === 1 ? character.charCodeAt(0) : -1
    let key = shaping
      ? shapedRequestKey(fontRequestKey(font, textBackend), character, shaping)
      : code >= 0 && code < 128
        ? asciiKeys![code]
        : keys.get(character)
    if (key === undefined) {
      key = `${fontRequestKey(font, textBackend)}\u0000${character}`
      if (asciiKeys && code >= 0 && code < 128) asciiKeys[code] = key
      else keys.set(character, key)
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
      onNewReq?.()
      const known = ensureKnown()
      req = known.get(key)
      if (!req) {
        req = shaping ? { key, character, font, shaping } : { key, character, font }
        known.set(key, req)
      }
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
  nativeBrowser: boolean,
  nativeCanvas: boolean,
  measuresKerning: boolean,
  measuresBaselines: boolean,
  deviceScale: number,
  tmplPrefix: string,
  range: Range,
  glyphs: MutableGlyph[],
  requests: Map<string, GlyphRequest>,
  grid: LayoutGrid,
  me: ReturnType<typeof createMeasureEnv>,
  st: ReturnType<typeof createSequenceTracker>,
  tmplReady: boolean,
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
    nativeBrowser,
    nativeCanvas,
    measuresKerning,
    measuresBaselines,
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
    tmplReady,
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

export function hydrateSingleBlockCache(
  snapshot: DomLayoutSnapshot,
  root: HTMLElement,
  options: DomSdfOptions,
): void {
  if (singleBlockCaches.has(snapshot) || multiBlockCaches.has(snapshot)) return
  if (
    snapshot.blocks.length !== 1 ||
    snapshot.rects.length !== 0 ||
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
  const ignoreSelector = options.ignoreSelector ?? DEFAULT_IGNORE_SELECTOR
  const defaultTextAttr = textSelector === DEFAULT_TEXT_SELECTOR
  const defaultIgnoreAttr = ignoreSelector === DEFAULT_IGNORE_SELECTOR
  const rootMatchedBlock = defaultTextAttr
    ? hasAttr(root, 'data-text-block', 'data-sdf-block')
    : root.matches(textSelector)
  let block: HTMLElement
  if (rootMatchedBlock) {
    if (root.querySelector(textSelector) !== null) return
    block = root
  } else {
    if (root.childElementCount !== 1) return
    const fc = root.firstElementChild as HTMLElement | null
    if (
      !fc ||
      !(defaultTextAttr
        ? hasAttr(fc, 'data-text-block', 'data-sdf-block')
        : fc.matches(textSelector)) ||
      fc.querySelector(textSelector) !== null
    ) {
      return
    }
    block = fc
  }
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
  const rootOp = Number.parseFloat(rootStyle.opacity) || 0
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
      (defaultIgnoreAttr
        ? hasAttr(el, 'data-text-ignore', 'data-sdf-ignore')
        : el.matches(ignoreSelector))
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
    const op = el === root ? rootOp : (Number.parseFloat(style.opacity) || 0) * parentOp
    if (op <= 0) return false
    opByEl.set(el, op)
    elements.push({
      el,
      attrCount: el.attributes.length,
      styleAttr: el.getAttribute('style'),
      className: el.className,
      id: el.id,
      depthAttr: null,
      childNodeCount: el.childNodes.length,
      cssStyle: style,
      styleSnap: captureStyleSnap(el, style),
    })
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
  const absRootLeft = Math.abs(rootRect.left)
  const scale64Device = 64 * deviceScale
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
      runs.push({
        textNode: tn,
        parent,
        text: tmpl[9],
        inline: tmpl[22],
        cachedNode: null,
        word,
        from: tmpl[5],
        to: tmpl[6],
        bo: tmpl[7],
        boxHeight: tmpl[19],
        lineRects: new Float64Array(0),
        lineGlyphCounts: new Int32Array(0),
        lineStartWords: new Int32Array(0),
        lineStartGlyphs: new Int32Array(0),
        suffixBounds: new Float64Array(0),
        flags: 0,
        gap: 0,
        prevLineBottom: 0,
        firstLineSeq: 0,
        endFlags: 0,
        endGap: 0,
        endMarkAnchorLineKey: 0,
        endPrevTop: 0,
        endPrevBottom: 0,
        endPrevHeight: 0,
        offCssGrid: tmpl[17],
        offDevGrid: tmpl[18],
      })
      cursor = tmpl[6]
      continue
    }
    const cachedNode = cachedFastGlyphs.get(tn)
    if (cachedNode?.[10] !== tmplPrefix || cachedNode[5] !== cursor) return
    let inl = inlineByEl.get(parent)
    if (!inl) {
      const pStyle = styleByEl.get(parent)!
      const pOp = opByEl.get(parent)!
      inl = buildInlineFromStyle(doc, pStyle, pOp, bakeSize, invScale, textDepth, textBackend, me)
      inlineByEl.set(parent, inl)
    }
    const lineCounts = cachedNode[20]
    const lineLen = lineCounts.length
    const lineRects = cachedNode[18]
    const word = cachedNode[8]
    const lineStartWords = new Int32Array(lineLen)
    const lineStartGlyphs = new Int32Array(lineLen)
    const suffixBounds = new Float64Array(lineLen * 4)
    let wi = 0
    let gCursor = cachedNode[5]
    for (let li = 0; li < lineLen; li++) {
      lineStartWords[li] = wi
      lineStartGlyphs[li] = gCursor
      let rem = lineCounts[li]!
      gCursor += rem
      while (rem > 0 && wi < word[3]) {
        rem -= word[9][wi]! - word[8][wi]!
        wi++
      }
      if (rem !== 0) return
    }
    if (gCursor !== cachedNode[6]) return
    let sMinL = Infinity
    let sMaxR = -Infinity
    let sMinT = Infinity
    let sMaxB = -Infinity
    for (let li = lineLen - 1; li >= 0; li--) {
      const j = li * 4
      const l = lineRects[j]!
      const t = lineRects[j + 1]!
      const b = lineRects[j + 2]!
      const r = l + lineRects[j + 3]!
      if (l < sMinL) sMinL = l
      if (r > sMaxR) sMaxR = r
      if (t < sMinT) sMinT = t
      if (b > sMaxB) sMaxB = b
      suffixBounds[j] = sMinL
      suffixBounds[j + 1] = sMaxR
      suffixBounds[j + 2] = sMinT
      suffixBounds[j + 3] = sMaxB
    }
    let nodeOffCss = false
    let nodeOffDev = false
    for (let li = 0; li < lineLen; li++) {
      const j = li * 4
      const l = lineRects[j]!
      const w = lineRects[j + 3]!
      if (
        !nodeOffCss &&
        (offLayoutGrid(l, rootRect.left, 64, absRootLeft) ||
          offLayoutGrid(l + w, rootRect.left, 64, absRootLeft))
      ) {
        nodeOffCss = true
      }
      if (
        deviceScale !== 1 &&
        !nodeOffDev &&
        (offLayoutGrid(l, rootRect.left, scale64Device, absRootLeft) ||
          offLayoutGrid(l + w, rootRect.left, scale64Device, absRootLeft))
      ) {
        nodeOffDev = true
      }
    }
    offCssGrid ||= nodeOffCss
    offDevGrid ||= nodeOffDev
    runs.push({
      textNode: tn,
      parent,
      text: tn.data,
      inline: inl,
      cachedNode,
      word,
      from: cachedNode[5],
      to: cachedNode[6],
      bo: cachedNode[7],
      boxHeight: cachedNode[19],
      lineRects,
      lineGlyphCounts: lineCounts,
      lineStartWords,
      lineStartGlyphs,
      suffixBounds,
      flags: cachedNode[14],
      gap: cachedNode[15],
      prevLineBottom: cachedNode[16],
      firstLineSeq: cachedNode[17],
      endFlags: cachedNode[21],
      endGap: cachedNode[22],
      endMarkAnchorLineKey: cachedNode[23],
      endPrevTop: cachedNode[24],
      endPrevBottom: cachedNode[25],
      endPrevHeight: cachedNode[26],
      offCssGrid: nodeOffCss,
      offDevGrid: nodeOffDev,
    })
    cursor = cachedNode[6]
  }
  if (cursor !== glyphs.length) return

  const reqMap = new Map<string, GlyphRequest>()
  for (const r of snapshot.requests) reqMap.set(r.key, r)
  const extraRequests = options.extraGlyphs
    ? collectExtraRequests(
        options.extraGlyphs,
        runs.map((r) => r.inline[1]),
        textBackend,
        reqMap,
      )
    : undefined
  const g0Clip = glyphs[0]?.clip ?? [0, 0, 0, 0]
  const nextCache: SingleBlockCache = {
    root,
    optKey,
    tmplPrefix,
    fontSetState,
    offscreenCtor,
    nativeBrowser: true,
    nativeCanvas: true,
    measuresKerning: true,
    measuresBaselines: true,
    deviceScale,
    cachedRootRect: [
      rootRect.left,
      rootRect.top,
      rootRect.right,
      rootRect.bottom,
      rootRect.width,
      rootRect.height,
    ],
    rootMeta: elMetaOf(root),
    sheetSig: stylesheetSignature(root),
    rootStyle,
    rootVisSnap: captureStyleSnap(root, rootStyle),
    rootLayoutSig: layoutStyleSig(rootStyle),
    rootMatchedBlock,
    block,
    blockStyle,
    blockCssStyle,
    blockRelRect: [
      blockRect.left - rootRect.left,
      blockRect.top - rootRect.top,
      blockRect.width,
      blockRect.height,
    ],
    elements,
    runs,
    requestMap: reqMap,
    glyphSummary: summarizeGlyphs(glyphs),
    offCssGrid,
    offDevGrid,
    prevClip: [g0Clip[0], g0Clip[1], g0Clip[2], g0Clip[3]],
  }
  singleBlockCaches.set(snapshot, nextCache)
  if (extraRequests) extraReqsByCache.set(nextCache, extraRequests)
}

/** @internal Hydrates incremental cache for single- or multi-block snapshots. */
export function hydrateIncrementalCache(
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
  if (cache.root !== root || cache.optKey !== optKey || !root.isConnected) return fullCapture()
  const document = root.ownerDocument
  const view = document.defaultView
  if (!view) return fullCapture()
  const fonts = document.fonts as FontFaceSet | undefined
  const offscreenCtor = (view as { OffscreenCanvas?: unknown }).OffscreenCanvas
  const liveDeviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  if (
    liveDeviceScale !== cache.deviceScale ||
    fontsReadyState(fonts) !== cache.fontSetState ||
    offscreenCtor !== cache.offscreenCtor
  ) {
    return fullCapture()
  }
  const {
    rootMeta,
    rootStyle,
    rootVisSnap,
    rootLayoutSig,
    sheetSig,
    cachedRootRect,
    rootMatchedBlock,
    block,
    blockStyle,
    elements,
    runs,
    requestMap,
    glyphSummary,
  } = cache
  const rootStyleAttr = root.getAttribute('style')
  const rootStyleChanged = rootStyleAttr !== rootMeta[1]
  if (!sameRootMeta(root, rootMeta, sheetSig, rootMeta[1])) {
    return fullCapture()
  }
  if (rootStyle && rootVisSnap && !sameStyleSnap(rootVisSnap, root, rootStyle)) {
    return fullCapture()
  }
  if (rootStyleChanged && rootStyle && layoutStyleSig(rootStyle) !== rootLayoutSig) {
    return fullCapture()
  }
  if (!rootMatchedBlock && (root.childElementCount !== 1 || root.firstElementChild !== block)) {
    return fullCapture()
  }
  for (const e of elements) {
    const el = e.el
    if (
      el.attributes.length !== e.attrCount ||
      el.className !== e.className ||
      el.id !== e.id ||
      (e.styleAttr === null
        ? el.hasAttribute('style')
        : el.getAttribute('style') !== e.styleAttr) ||
      el.childNodes.length !== e.childNodeCount ||
      (e.cssStyle !== rootStyle && !sameStyleSnap(e.styleSnap, e.el, e.cssStyle))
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
    const p = run.parent
    const fc =
      runCount === 1
        ? p.firstChild
        : run.textNode.parentElement === p
          ? run.textNode
          : elements.length === 2 && k === 1
            ? p.firstChild
            : null
    let textNode: Text | null = null
    if (fc?.nodeType === 3) {
      if (fc.parentElement === p && (p.childNodes.length === 1 || fc === run.textNode)) {
        textNode = fc as Text
      }
    } else if (p.childNodes.length === 1 && p.firstChild?.nodeType === 3) {
      textNode = p.firstChild as Text
    }
    if (!textNode) return fullCapture()
    liveNodes[k] = textNode
    if (textNode.data !== run.text) {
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
  if (!widthChanged && dRootH !== 0) {
    return fullCapture()
  }
  const blockRect = block === root ? rootRect : block.getBoundingClientRect()
  if (blockRect.width <= 0 || blockRect.height <= 0) return fullCapture()

  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  const invScale = 1 / pixelsPerUnit
  const rtlReflow = options.rtlReflow !== false
  const textBackend = options.textBackend ?? 'sdf'
  const rootLeft = rootRect.left
  const rootTop = rootRect.top
  const liveRootBottom = rootRect.bottom
  const liveTmplPrefix = tmplPrefixOf(
    rootRect.height,
    rootLeft,
    cache.deviceScale,
    invScale,
    options,
  )
  const snapEpoch = allocateSnapEpoch()
  const me = createMeasureEnv(document, view, true, true)
  me[5]()
  const [range, reusedRange] = createRangeForRead(document, true)
  const st = createSequenceTracker()
  const dirtyRequests = new Map<string, GlyphRequest>()
  let knownRequests = cache.knownRequests
  const ensureKnownRequests = (): Map<string, GlyphRequest> =>
    (knownRequests ??= new Map(requestMap))
  const needsReqState = { v: false }
  const requestKey = makeIncRequestKey(
    requestMap,
    ensureKnownRequests,
    null,
    textBackend,
    () => {
      needsReqState.v = true
    },
    snapEpoch,
  )

  const prevGlyphs = prevSnapshot.glyphs
  const prevCount = prevGlyphs.length
  const absRootLeft = Math.abs(rootLeft)
  const scale64Device = 64 * cache.deviceScale
  const [grid, trackLayoutGrid] = makeIncGrid(
    true,
    rootLeft,
    absRootLeft,
    cache.deviceScale,
    scale64Device,
  )
  const clip: [number, number, number, number] = [
    (blockRect.left - rootLeft) * invScale,
    (liveRootBottom - blockRect.bottom) * invScale,
    (blockRect.right - rootLeft) * invScale,
    (liveRootBottom - blockRect.top) * invScale,
  ]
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
  const rs = makeIncRangeCtx(
    options,
    snapEpoch,
    rootLeft,
    rootTop,
    liveRootBottom,
    invScale,
    true,
    true,
    true,
    true,
    cache.deviceScale,
    liveTmplPrefix,
    range,
    builtRuns,
    dirtyRequests,
    grid,
    me,
    st,
    false,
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
  let suffixSynced = false
  let fallback = false
  let updatedRunMeta:
    | Map<number, { textNode: Text; text: string; cachedNode: CachedFastTextGlyphs | null }>
    | undefined
  let updatedSuffixRuns: Map<number, (typeof runs)[number]> | undefined
  const setRunMeta = (
    idx: number,
    meta: { textNode: Text; text: string; cachedNode: CachedFastTextGlyphs | null },
  ): void => {
    if (!widthChanged) (updatedRunMeta ??= new Map()).set(idx, meta)
  }

  try {
    if (widthChanged) {
      // R1 / width change: re-run all cached runs, preserving cached words & inline styles.
      for (let k = 0; k < runCount; k++) {
        const run = runs[k]!
        const tn = liveNodes[k]!
        const txt = tn.data
        const runStart = builtRuns.length
        if (!runFastTextNode(rs, run.inline, tn, txt, runStart)) {
          fallback = true
          break
        }
        if (builtRuns.length > runStart && run.boxHeight > 0 && rs[53] !== run.boxHeight) {
          fallback = true
          break
        }
        applyRunBo(builtRuns, runStart, run.bo)
      }
      dirtyStart = 0
      dirtyOldEnd = prevCount
    } else {
      // Localized text edit (U1 / U2): verify prefix, run dirty, and sync trailing lines.
      let prefixRunEnd = firstDirtyRun
      if (prefixRunEnd > 0) {
        const lastPrefix = runs[prefixRunEnd - 1]!
        range.selectNodeContents(liveNodes[prefixRunEnd - 1]!)
        const rects = range.getClientRects()
        if (!lastPrefix.cachedNode || !rectsMatchExact(rects, lastPrefix.lineRects)) {
          prefixRunEnd = 0
        } else {
          prefixGlyphEnd = lastPrefix.to
          dirtyStart = prefixGlyphEnd
          if (prefixGlyphEnd > 0) {
            const pGlyph = prevGlyphs[prefixGlyphEnd - 1]!
            const lastLineKey = Math.round(
              lastPrefix.lineRects[(lastPrefix.lineGlyphCounts.length - 1) * 4 + 1]! * 4,
            )
            st[3](lastLineKey, pGlyph.sequence + 1)
            if (prefixRunEnd === 1) {
              const prRects = lastPrefix.lineRects
              for (let pli = 0; pli < lastPrefix.lineGlyphCounts.length; pli++) {
                if (Math.round(prRects[pli * 4 + 1]! * 4) !== lastLineKey) extraLineCount++
              }
            } else {
              const seenPrefixLines = new Set<number>()
              for (let pk = 0; pk < prefixRunEnd; pk++) {
                const pr = runs[pk]!
                const prRects = pr.lineRects
                for (let pli = 0; pli < pr.lineGlyphCounts.length; pli++) {
                  const lk = Math.round(prRects[pli * 4 + 1]! * 4)
                  if (lk !== lastLineKey) seenPrefixLines.add(lk)
                }
              }
              extraLineCount += seenPrefixLines.size
            }
            builtRuns.push({ ...pGlyph })
            hasSentinelPrefix = true
            rs[44] = true
            rs[45] = lastPrefix.endPrevTop
            rs[46] = lastPrefix.endPrevBottom
            rs[47] = lastPrefix.endPrevHeight
            rs[42] = lastPrefix.endMarkAnchorLineKey
            rs[38] = lastPrefix.endGap
            rs[37] = (lastPrefix.endFlags & 1) !== 0
            rs[39] = (lastPrefix.endFlags & 2) !== 0
            rs[41] = (lastPrefix.endFlags & 4) !== 0
            for (let pk = 0; pk < prefixRunEnd; pk++) {
              const pr = runs[pk]!
              if (pr.cachedNode) {
                const cn = pr.cachedNode
                if (cn[27] < rs[49]) rs[49] = cn[27]
                if (cn[28] > rs[50]) rs[50] = cn[28]
                if (cn[29] < rs[51]) rs[51] = cn[29]
                if (cn[30] > rs[52]) rs[52] = cn[30]
              }
              if (pr.offCssGrid) grid[2] = true
              if (pr.offDevGrid) grid[3] = true
            }
          }
        }
      }

      for (let k = prefixRunEnd; k <= lastDirtyRun; k++) {
        const run = runs[k]!
        const tn = liveNodes[k]!
        const txt = tn.data
        const runStart = builtRuns.length
        if (!runFastTextNode(rs, run.inline, tn, txt, runStart)) {
          fallback = true
          break
        }
        if (builtRuns.length > runStart && run.boxHeight > 0 && rs[53] !== run.boxHeight) {
          fallback = true
          break
        }
        applyRunBo(builtRuns, runStart, run.bo)
        setRunMeta(k, { textNode: tn, text: txt, cachedNode: null })
      }

      if (!fallback) {
        let synced = lastDirtyRun === runCount - 1
        for (let k = lastDirtyRun + 1; k < runCount; k++) {
          const run = runs[k]!
          const tn = liveNodes[k]!
          const txt = tn.data
          const {
            inline,
            word,
            lineRects,
            lineGlyphCounts,
            lineStartWords,
            lineStartGlyphs,
            suffixBounds,
          } = run
          if (
            k !== runCount - 1 ||
            !run.cachedNode ||
            word?.[0] !== txt ||
            (inline[14] && word[7]) ||
            !word[13]
          ) {
            const runStart = builtRuns.length
            if (!runFastTextNode(rs, inline, tn, txt, runStart)) {
              fallback = true
              break
            }
            applyRunBo(builtRuns, runStart, run.bo)
            setRunMeta(k, { textNode: tn, text: txt, cachedNode: null })
            continue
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
          const hasLeadGap = word[5] === 1 && !rs[37] && (!rs[44] || sharesLinePrev)
          const fastFlags =
            (rs[37] ? 1 : 0) | (rs[39] ? 2 : 0) | (sameBlock ? 4 : 0) | (hasLeadGap ? 16 : 0)
          const entryGap = rs[38]
          const entryPrevLineBottom = prevGlyph && sameBlock ? prevGlyph.lineBottom : 0
          const entryFirstLineSeq = st[2](Math.round(lr0.top * 4))
          if (
            lineLen === lineGlyphCounts.length &&
            fastFlags === run.flags &&
            entryGap === run.gap &&
            (!prevGlyph || !sameBlock || entryPrevLineBottom === run.prevLineBottom) &&
            entryFirstLineSeq === run.firstLineSeq &&
            rectsMatchExact(clientRects, lineRects, 0)
          ) {
            const firstSuffix = prevGlyphs[run.from]
            if (
              prevGlyph &&
              sameBlock &&
              firstSuffix &&
              prevGlyph.shapeGroup === undefined &&
              prevGlyph.lineBottom === firstSuffix.lineBottom
            ) {
              const nextAdv = firstSuffix.originX - prevGlyph.originX
              const setDecWidth =
                (entryGap !== 0 || rs[37] || word[5] === 1) &&
                prevGlyph.decorationWidth === undefined
              if (nextAdv !== prevGlyph.advance || setDecWidth) {
                if (setDecWidth) prevGlyph.decorationWidth = prevGlyph.advance
                prevGlyph.advance = nextAdv
              }
            }
            reusedSuffixGlyphStart = run.from
            extraLineCount += entryFirstLineSeq > 0 ? lineLen - 1 : lineLen
            if (suffixBounds.length >= 4) {
              if (suffixBounds[0]! < rs[49]) rs[49] = suffixBounds[0]!
              if (suffixBounds[1]! > rs[50]) rs[50] = suffixBounds[1]!
              if (suffixBounds[2]! < rs[51]) rs[51] = suffixBounds[2]!
              if (suffixBounds[3]! > rs[52]) rs[52] = suffixBounds[3]!
            }
            if (run.offCssGrid) grid[2] = true
            if (run.offDevGrid) grid[3] = true
            synced = true
            break
          }
          // Line-by-line suffix re-layout with early sync as soon as trailing lines align.
          const [, , , wordCount, , leadKind, trailSpace, , wStart, wEnd, wWidth, xs, charW] = word
          let curAfterSpace = rs[37] || leadKind === 1
          let curGap = rs[38] || (leadKind === 1 ? space : 0)
          let curForced = rs[39]
          let wi = 0
          let wiStart = 0
          const canCheckSync = lineLen === lineGlyphCounts.length && k === runCount - 1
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
            const pRight = pLeft + lr.width
            if (pLeft < rs[49]) rs[49] = pLeft
            if (pRight > rs[50]) rs[50] = pRight
            if (pTop < rs[51]) rs[51] = pTop
            if (pBottom > rs[52]) rs[52] = pBottom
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
              const wCount = we - ws
              let seq = st[3](lineKey, wCount)
              const wordPen = penBase + wordOffset
              const prevG = builtRuns[builtRuns.length - 1]
              const sameBlk = prevG?.block === 0
              const lineChanged = sameBlk && prevG.lineBottom !== lineBottom
              const firstOx = (wordPen + xs[ws]!) * invScale
              if (sameBlk && !lineChanged && prevG.shapeGroup === undefined) {
                const nextAdv = firstOx - prevG.originX
                const setDecWidth =
                  (curGap !== 0 || curAfterSpace) && prevG.decorationWidth === undefined
                if (nextAdv !== prevG.advance || setDecWidth) {
                  if (setDecWidth) prevG.decorationWidth = prevG.advance
                  prevG.advance = nextAdv
                }
              }
              const cFirst = txt.charCodeAt(ws)
              const firstKey = requestKey(
                font,
                keys,
                cFirst < 128 ? SINGLE_CHAR[cFirst]! : txt[ws]!,
                asciiKeys,
              )
              const soft = !sameBlk || (curAfterSpace && !(curForced && lineChanged))
              let lastG: MutableGlyph = {
                glyphKey: firstKey,
                fontSize,
                originX: firstOx,
                lineBottom,
                advance: (charW[ws]! + letterSpacing) * invScale,
                block: 0,
                breakBefore: soft ? 'soft' : lineChanged ? 'hard' : 'none',
                clip,
                color,
                sequence: seq++,
                z,
                baselineOffset: run.bo as unknown as number,
              }
              if (curGap && soft && lineChanged && prevG.shapeGroup === undefined) {
                lastG.gapBefore = curGap
              }
              builtRuns.push(lastG)
              curGap = 0
              curForced = false
              curAfterSpace = false
              let prevOx = firstOx
              for (let ci = ws + 1; ci < we; ci++) {
                const c0 = txt.charCodeAt(ci)
                const key = requestKey(
                  font,
                  keys,
                  c0 < 128 ? SINGLE_CHAR[c0]! : txt[ci]!,
                  asciiKeys,
                )
                const ox = (wordPen + xs[ci]!) * invScale
                lastG.advance = ox - prevOx
                prevOx = ox
                lastG = {
                  glyphKey: key,
                  fontSize,
                  originX: ox,
                  lineBottom,
                  advance: (charW[ci]! + letterSpacing) * invScale,
                  block: 0,
                  breakBefore: 'none',
                  clip,
                  color,
                  sequence: seq++,
                  z,
                  baselineOffset: run.bo as unknown as number,
                }
                builtRuns.push(lastG)
              }
            }
            if (canCheckSync) {
              pRects.push(pLeft, pTop, pBottom, lr.width)
              pCounts.push(builtRuns.length - lineBuiltStart)
              pWords.push(wiStart)
              pGlyphs.push(run.from + (lineBuiltStart - suffixBuiltStart))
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
              if (suffixBounds[sIdx]! < rs[49]) rs[49] = suffixBounds[sIdx]!
              if (suffixBounds[sIdx + 1]! > rs[50]) rs[50] = suffixBounds[sIdx + 1]!
              if (suffixBounds[sIdx + 2]! < rs[51]) rs[51] = suffixBounds[sIdx + 2]!
              if (suffixBounds[sIdx + 3]! > rs[52]) rs[52] = suffixBounds[sIdx + 3]!
              if (run.offCssGrid) grid[2] = true
              if (run.offDevGrid) grid[3] = true
              reusedSuffixGlyphStart = lineStartGlyphs[li + 1]!
              extraLineCount += lineLen - 1 - li
              const sentOff =
                hasSentinelPrefix &&
                (builtRuns[0]!.advance !== prevGlyphs[prefixGlyphEnd - 1]!.advance ||
                  builtRuns[0]!.decorationWidth !== prevGlyphs[prefixGlyphEnd - 1]!.decorationWidth)
                  ? 0
                  : hasSentinelPrefix
                    ? 1
                    : 0
              if (
                builtRuns.length - sentOff ===
                reusedSuffixGlyphStart -
                  (sentOff === 0 && hasSentinelPrefix ? prefixGlyphEnd - 1 : prefixGlyphEnd)
              ) {
                const nextLineRects = new Float64Array(lineRects)
                nextLineRects.set(pRects)
                const nextLineCounts = new Int32Array(lineGlyphCounts)
                nextLineCounts.set(pCounts)
                const nextLineWords = new Int32Array(lineStartWords)
                nextLineWords.set(pWords)
                const nextLineGlyphs = new Int32Array(lineStartGlyphs)
                nextLineGlyphs.set(pGlyphs)
                const nextSuffixBounds = new Float64Array(suffixBounds)
                let sMinL = nextSuffixBounds[sIdx]!
                let sMaxR = nextSuffixBounds[sIdx + 1]!
                let sMinT = nextSuffixBounds[sIdx + 2]!
                let sMaxB = nextSuffixBounds[sIdx + 3]!
                for (let m = li; m >= 0; m--) {
                  const j = m * 4
                  const ml = nextLineRects[j]!
                  const mt = nextLineRects[j + 1]!
                  const mb = nextLineRects[j + 2]!
                  const mr = ml + nextLineRects[j + 3]!
                  if (ml < sMinL) sMinL = ml
                  if (mr > sMaxR) sMaxR = mr
                  if (mt < sMinT) sMinT = mt
                  if (mb > sMaxB) sMaxB = mb
                  nextSuffixBounds[j] = sMinL
                  nextSuffixBounds[j + 1] = sMaxR
                  nextSuffixBounds[j + 2] = sMinT
                  nextSuffixBounds[j + 3] = sMaxB
                }
                ;(updatedSuffixRuns ??= new Map()).set(k, {
                  ...run,
                  flags: fastFlags,
                  gap: entryGap,
                  prevLineBottom: entryPrevLineBottom,
                  firstLineSeq: entryFirstLineSeq,
                  lineRects: nextLineRects,
                  lineGlyphCounts: nextLineCounts,
                  lineStartWords: nextLineWords,
                  lineStartGlyphs: nextLineGlyphs,
                  suffixBounds: nextSuffixBounds,
                })
              }
              synced = true
              break
            }
          }
          if (fallback) break
          if (!synced && wi !== wordCount) {
            fallback = true
            break
          }
          if (synced) break
        }
      }
      if (!fallback) {
        dirtyOldEnd = reusedSuffixGlyphStart
        suffixSynced = lastDirtyRun === runCount - 1 || reusedSuffixGlyphStart < prevCount
      }
    }
  } finally {
    if (reusedRange) {
      range.setStart(document.documentElement, 0)
      range.collapse(true)
    }
  }

  if (fallback || grid[2] !== cache.offCssGrid || grid[3] !== cache.offDevGrid) {
    return fullCapture()
  }

  clip[0] = (rs[49] - rootLeft) * invScale
  clip[2] = (rs[50] - rootLeft) * invScale
  clip[1] = (liveRootBottom - rs[52]) * invScale
  clip[3] = (liveRootBottom - rs[51]) * invScale
  for (const [cachedNode, from, to] of rs[23]) {
    const cc = cachedNode[0]
    if (clip[0] !== cc[0] || clip[1] !== cc[1] || clip[2] !== cc[2] || clip[3] !== cc[3]) {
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

  const clipChanged =
    clip[0] !== cache.prevClip[0] ||
    clip[1] !== cache.prevClip[1] ||
    clip[2] !== cache.prevClip[2] ||
    clip[3] !== cache.prevClip[3]

  const dirtyBuiltCount = builtRuns.length - sliceOffset
  const dirtyOldCount = dirtyOldEnd - dirtyStart
  const totalDelta = dirtyBuiltCount - dirtyOldCount
  const newCount = prevCount + totalDelta
  const dirtyNewEnd = dirtyStart + dirtyBuiltCount

  let nextGlyphs: GlyphLayout[]
  if (dirtyStart === 0 && dirtyOldEnd === prevCount && sliceOffset === 0) {
    nextGlyphs = builtRuns
  } else if (totalDelta === 0 && immutable && !clipChanged) {
    nextGlyphs = prevGlyphs.slice()
    for (let i = 0; i < dirtyBuiltCount; i++) {
      nextGlyphs[dirtyStart + i] = builtRuns[sliceOffset + i]!
    }
  } else {
    nextGlyphs = new Array<GlyphLayout>(newCount)
    for (let i = 0; i < dirtyStart; i++) {
      const g = prevGlyphs[i]!
      nextGlyphs[i] = clipChanged ? { ...g, clip } : g
    }
    for (let i = 0; i < dirtyBuiltCount; i++) {
      nextGlyphs[dirtyStart + i] = builtRuns[sliceOffset + i]!
    }
    let dst = dirtyNewEnd
    for (let i = dirtyOldEnd; i < prevCount; i++) {
      const g = prevGlyphs[i]!
      nextGlyphs[dst++] = clipChanged ? { ...g, clip } : g
    }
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

  let nextRequestList: readonly GlyphRequest[]
  let nextAtlasSignature: string
  let nextRequestMap: ReadonlyMap<string, GlyphRequest>
  if (!needsReqState.v) {
    nextRequestList = prevSnapshot.requests
    nextAtlasSignature = prevSnapshot.atlasSignature
    nextRequestMap = requestMap
  } else {
    ;[nextRequestList, nextAtlasSignature, nextRequestMap] = rebuildIncrementalRequests(
      nextGlyphs,
      knownRequests ?? requestMap,
      extraReqsByCache.get(cache),
    )
  }

  const [sMinZ, sMaxZ, nextMaxSeq] = summarizeGlyphs(nextGlyphs)
  const nextMinZ = newCount > 0 ? Math.min(glyphSummary[0], sMinZ) : glyphSummary[0]
  const nextMaxZ = newCount > 0 ? Math.max(glyphSummary[1], sMaxZ) : glyphSummary[1]

  const snapshot = commitIncSnapshot(
    rootRect.width * invScale,
    rootRect.height * invScale,
    nextGlyphs,
    prevSnapshot.rects,
    [nextBlockLayout],
    nextRequestList,
    nextAtlasSignature,
    st[0].size + extraLineCount,
    {
      dirtyStart: clipChanged ? 0 : dirtyStart,
      dirtyOldEnd: clipChanged ? prevCount : dirtyOldEnd,
      dirtyNewEnd: clipChanged ? newCount : dirtyNewEnd,
      prevCount,
      newCount,
      constZ: nextMinZ === nextMaxZ ? nextMinZ : null,
      maxSequence: nextMaxSeq,
      minZ: nextMinZ,
      maxZ: nextMaxZ,
      needsRequestRebuild: needsReqState.v,
      ...(widthChanged && firstDirtyRun === runCount && !needsReqState.v && newCount === prevCount
        ? { geometryOnly: true }
        : {}),
    },
    prevSnapshot,
    root,
    rootStyle,
  )

  const liveCachedRootRect: SingleBlockCache['cachedRootRect'] = [
    rootRect.left,
    rootRect.top,
    rootRect.right,
    rootRect.bottom,
    rootRect.width,
    rootRect.height,
  ]
  const liveClipCopy: [number, number, number, number] = [clip[0], clip[1], clip[2], clip[3]]
  // Refresh single-block cache when structure remains eligible; otherwise hydrate lazily on next edit.
  if (
    !widthChanged &&
    (totalDelta === 0 || (lastDirtyRun === runCount - 1 && suffixSynced)) &&
    ((updatedRunMeta?.size ?? 0) <= 2 || (totalDelta === 0 && firstDirtyRun === lastDirtyRun))
  ) {
    const nextRuns = runs.map((r, idx) => {
      const sUpd = updatedSuffixRuns?.get(idx)
      if (sUpd) return sUpd
      const upd = updatedRunMeta?.get(idx)
      if (upd) return { ...r, ...upd }
      if (!suffixSynced && idx > lastDirtyRun) {
        const tn = liveNodes[idx]!
        return { ...r, textNode: tn, text: tn.data, cachedNode: null }
      }
      return r
    })
    const nextCache: SingleBlockCache = {
      ...cache,
      tmplPrefix: liveTmplPrefix,
      cachedRootRect: liveCachedRootRect,
      runs: nextRuns,
      requestMap: nextRequestMap,
      ...(knownRequests ? { knownRequests } : {}),
      glyphSummary: [nextMinZ, nextMaxZ, nextMaxSeq],
      prevClip: liveClipCopy,
    }
    singleBlockCaches.set(snapshot, nextCache)
    const extraReqs = extraReqsByCache.get(cache)
    if (extraReqs) extraReqsByCache.set(nextCache, extraReqs)
  } else if (widthChanged && rs[22].length === runCount) {
    for (const [tn, entry] of rs[22]) {
      entry[0] = [...entry[0]]
      entry[7] = runCount > 0 ? runs[0]!.bo : undefined
      entry[3] = nextGlyphs
      cachedFastGlyphs.set(tn, entry)
    }
    hydrateSingleBlockCache(snapshot, root, options)
  }
  return snapshot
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
    hydrateIncrementalCache(snap, root, options)
    return snap
  }
  if (!prevSnapshot) return fullCapture()
  const optKey = incrementalOptKey(options)
  if (optKey === null) return fullCapture()
  let singleCache = singleBlockCaches.get(prevSnapshot)
  let cache = singleCache ? undefined : multiBlockCaches.get(prevSnapshot)
  if (!singleCache && !cache) {
    hydrateIncrementalCache(prevSnapshot, root, options)
    singleCache = singleBlockCaches.get(prevSnapshot)
    if (!singleCache) cache = multiBlockCaches.get(prevSnapshot)
  }
  if (singleCache) {
    return runSingleBlockIncremental(root, options, prevSnapshot, singleCache, optKey)
  }
  if (cache?.[0] !== root || cache[1] !== optKey || !root.isConnected) {
    return fullCapture()
  }
  const document = root.ownerDocument
  const view = document.defaultView
  if (!view) return fullCapture()
  const fonts = document.fonts as FontFaceSet | undefined
  const offscreenCtor = (view as { OffscreenCanvas?: unknown }).OffscreenCanvas
  const [
    ,
    ,
    tmplPrefix,
    fontSetState,
    ,
    cachedOffscreenCtor,
    nativeBrowser,
    nativeCanvas,
    measuresKerning,
    measuresBaselines,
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
  let knownRequests = knownRequestsByCache.get(cache)
  const ensureKnownRequests = (): Map<string, GlyphRequest> =>
    (knownRequests ??= new Map(requestMap))
  const extraRequests = extraReqsByCache.get(cache)
  const liveDeviceScale = view.devicePixelRatio > 0 ? view.devicePixelRatio : 1
  if (
    offscreenCtor !== cachedOffscreenCtor ||
    liveDeviceScale !== deviceScale ||
    fontsReadyState(fonts) !== fontSetState
  ) {
    return fullCapture()
  }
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
  if (!sameRootMeta(root, rootMeta, sheetSig, root.getAttribute('style'))) {
    return fullCapture()
  }
  if (rootStyle && rootVisSnap && !sameStyleSnap(rootVisSnap, root, rootStyle)) {
    return fullCapture()
  }

  const blockCount = entries.length
  if (root.childElementCount !== blockCount) {
    return fullCapture()
  }
  const maxDirty = Math.max(8, blockCount >> 3)
  const dirtyIndices: number[] = []
  let dirtyTexts: string[] | null = null
  let hasInFlowDirty = false
  let reboundNodes: Map<number, Text> | undefined
  let hinted = false
  let invalidHint = false

  if (dirtyHints && dirtyHints.size > 0 && dirtyHints.size <= maxDirty) {
    let validHints = true
    for (const node of dirtyHints) {
      if (node.nodeType !== 3) {
        validHints = false
        break
      }
      const blockEl = (node as Text).parentElement
      if (!blockEl) {
        validHints = false
        break
      }
      const bi = blockByEl.get(blockEl)
      if (bi === undefined) {
        validHints = false
        break
      }
      const entry = entries[bi]!
      const fc = blockEl.firstChild
      if (
        blockEl !== entry[0] ||
        fc !== node ||
        fc.nextSibling !== null ||
        blockEl.attributes.length !== entry[3] ||
        blockEl.getAttribute('style') !== entry[4] ||
        blockEl.className !== entry[5] ||
        blockEl.id !== entry[6] ||
        (entry[7] !== null &&
          (blockEl.getAttribute(DEPTH_ATTRIBUTE) ??
            blockEl.getAttribute(LEGACY_DEPTH_ATTRIBUTE)) !== entry[7])
      ) {
        validHints = false
        break
      }
      const textNode = node as Text
      if (textNode.data !== entry[2]) {
        if (!entry[8]) hasInFlowDirty = true
        dirtyIndices.push(bi)
      } else if (textNode !== entry[1]) {
        ;(reboundNodes ??= new Map()).set(bi, textNode)
      }
    }
    if (validHints) {
      if (dirtyIndices.length === 0 || dirtyIndices.length > maxDirty) {
        return fullCapture()
      }
      if (dirtyIndices.length > 1) dirtyIndices.sort((a, b) => a - b)
      hinted = true
    } else {
      invalidHint = true
      dirtyIndices.length = 0
      hasInFlowDirty = false
      reboundNodes = undefined
    }
  } else if (dirtyHints && dirtyHints.size > maxDirty) {
    invalidHint = true
  }

  if (!hinted) {
    dirtyTexts = []
    let el = root.firstElementChild
    for (let i = 0; i < blockCount; i++) {
      if (!el) return fullCapture()
      const entry = entries[i]!
      const fc = el.firstChild
      const attrLen = el.attributes.length
      if (
        el !== entry[0] ||
        (fc === entry[1]
          ? fc.nextSibling !== null
          : !fc || fc !== el.lastChild || fc.nodeType !== 3) ||
        attrLen !== entry[3] ||
        (attrLen > 0 &&
          (el.getAttribute('style') !== entry[4] ||
            (attrLen > (entry[4] !== null ? 1 : 0) &&
              (el.className !== entry[5] ||
                el.id !== entry[6] ||
                (entry[7] !== null &&
                  (el.getAttribute(DEPTH_ATTRIBUTE) ?? el.getAttribute(LEGACY_DEPTH_ATTRIBUTE)) !==
                    entry[7])))))
      ) {
        return fullCapture()
      }
      const textNode = fc as Text
      const textData = textNode.data
      if (textData !== entry[2]) {
        if (!entry[8]) hasInFlowDirty = true
        dirtyIndices.push(i)
        dirtyTexts.push(textData)
        if (dirtyIndices.length > maxDirty) return fullCapture()
      } else if (textNode !== entry[1]) {
        ;(reboundNodes ??= new Map()).set(i, textNode)
      }
      el = el.nextElementSibling
    }
    if (el !== null || dirtyIndices.length === 0) {
      return fullCapture()
    }
  }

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

  let blockDys: Float64Array | null = null
  let dirtyBoxes: Map<number, DOMRect> | null = null
  if (hasInFlowDirty) {
    blockDys = new Float64Array(blockCount)
    dirtyBoxes = new Map()
    let expectedDy = 0
    let dPtr = 0
    for (let i = 0; i < blockCount; i++) {
      const entry = entries[i]!
      const prevBox = entry[19]
      const rect = entry[0].getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return fullCapture()
      const relLeft = rect.left - rootLeft
      const relTop = rect.top - rootTop
      const dy = relTop - prevBox[1]
      if (dPtr < dirtyIndices.length && dirtyIndices[dPtr] === i) {
        dPtr++
        dirtyBoxes.set(i, rect)
        if (!entry[8]) {
          if (relLeft !== prevBox[0] || rect.width !== prevBox[2]) return fullCapture()
          if (Math.abs(dy - expectedDy) >= 0.02) return fullCapture()
          expectedDy += rect.height - prevBox[3]
        }
      } else {
        if (relLeft !== prevBox[0] || rect.width !== prevBox[2] || rect.height !== prevBox[3]) {
          return fullCapture()
        }
        if (entry[8]) {
          if (dy !== 0 && Math.abs(dy - expectedDy) >= 0.02) return fullCapture()
        } else if (Math.abs(dy - expectedDy) >= 0.02) {
          return fullCapture()
        }
        blockDys[i] = dy
      }
    }
  }

  const pixelsPerUnit = options.pixelsPerUnit ?? 1
  const invScale = 1 / pixelsPerUnit
  const rtlReflow = options.rtlReflow !== false
  const textBackend = options.textBackend ?? 'sdf'
  const liveTmplPrefix =
    dRootH === 0
      ? tmplPrefix
      : tmplPrefixOf(liveRootHeight, rootLeft, deviceScale, invScale, options)
  const absRootLeft = Math.abs(rootLeft)
  const scale64Device = 64 * deviceScale
  const me = createMeasureEnv(document, view, nativeBrowser, nativeCanvas)
  me[5]()
  let st: ReturnType<typeof createSequenceTracker> | undefined
  let range: Range | undefined
  let reusedRange = false
  const dirtyRequests = new Map<string, GlyphRequest>()
  const requestKey = makeIncRequestKey(requestMap, ensureKnownRequests, dirtyRequests, textBackend)

  interface DirtyResult {
    readonly bi: number
    readonly entry: MultiBlockEntry
    readonly textNode: Text
    readonly text: string
    readonly relRect: BlockBox
    readonly glyphs: MutableGlyph[]
    readonly clip: [number, number, number, number]
    readonly blockLayout: TextBlockLayout
    readonly lineCount: number
    readonly boxHeight: number
    readonly offCssGrid: boolean
    readonly offDevGrid: boolean
    readonly reqList: readonly GlyphRequest[]
  }
  const results: DirtyResult[] = []
  let nextOffCssCount = offCssCount
  let nextOffDevCount = offDevCount
  let totalDelta = 0
  let lineDelta = 0
  let needsRequestRebuild = false

  try {
    let dirtyPtr = 0
    for (const bi of dirtyIndices) {
      const entry = entries[bi]!
      const block = entry[0]
      const textNode = block.firstChild as Text
      const inline = entry[12]
      const blockStyle = entry[13]
      const bo = entry[15]
      if (!sameStyleSnap(entry[14], entry[0], entry[20])) {
        return fullCapture()
      }
      const textData = dirtyTexts ? dirtyTexts[dirtyPtr++]! : textNode.data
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
          // Nowrap blocks are LTR: RTL reflow stamps none of their glyphs.
          false,
          textBackend,
          me,
          requestMap,
          ensureKnownRequests,
          dirtyRequests,
          me[7](),
        )
        if (fastRes) {
          if (fastRes.needsRequestRebuild) needsRequestRebuild = true
          nextOffCssCount += (fastRes.offCssGrid ? 1 : 0) - (entry[17] ? 1 : 0)
          nextOffDevCount += (fastRes.offDevGrid ? 1 : 0) - (entry[18] ? 1 : 0)
          totalDelta += fastRes.glyphs.length - (entry[10] - entry[9])
          lineDelta += 1 - entry[11]
          results.push({
            bi,
            entry,
            textNode,
            text: textData,
            relRect: fastRes.relRect,
            glyphs: fastRes.glyphs,
            clip: fastRes.clip,
            blockLayout: fastRes.blockLayout,
            lineCount: 1,
            boxHeight: fastRes.boxHeight,
            offCssGrid: fastRes.offCssGrid,
            offDevGrid: fastRes.offDevGrid,
            reqList: fastRes.reqList,
          })
          continue
        }
      }
      const blockRect = dirtyBoxes?.get(bi) ?? block.getBoundingClientRect()
      if (blockRect.width <= 0 || blockRect.height <= 0) {
        return fullCapture()
      }
      if (!range) [range, reusedRange] = createRangeForRead(document, nativeBrowser)
      st ??= createSequenceTracker()
      const relLeft = blockRect.left - rootLeft
      const relTop = blockRect.top - rootTop
      const relWidth = blockRect.width
      const relHeight = blockRect.height
      const clip: [number, number, number, number] = [
        (blockRect.left - rootLeft) * invScale,
        (liveRootBottom - blockRect.bottom) * invScale,
        (blockRect.right - rootLeft) * invScale,
        (liveRootBottom - blockRect.top) * invScale,
      ]
      const layoutClip = [clip[0], clip[1], clip[2], clip[3]] as const
      const [, , insetLeft, insetRight, , , rtl, align, lastAlign, , lineHeightRaw] = blockStyle
      const blockLeft = clip[0] + insetLeft * invScale
      const blockWidth = clip[2] - clip[0] - (insetLeft + insetRight) * invScale
      const dirtyGlyphs: MutableGlyph[] = []
      const [grid, trackLayoutGrid] = makeIncGrid(
        measuresBaselines,
        rootLeft,
        absRootLeft,
        deviceScale,
        scale64Device,
      )
      st[1]()
      const rs = makeIncRangeCtx(
        options,
        undefined,
        rootLeft,
        rootTop,
        liveRootBottom,
        invScale,
        nativeBrowser,
        nativeCanvas,
        measuresKerning,
        measuresBaselines,
        deviceScale,
        tmplPrefix,
        range,
        dirtyGlyphs,
        dirtyRequests,
        grid,
        me,
        st,
        true,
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
      if (dirtyGlyphs.length > 0 && measuresBaselines && rs[53] !== entry[16]) {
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
        if (!requestMap.has(key)) needsRequestRebuild = true
        const req = requestMap.get(key) ?? knownRequests?.get(key) ?? dirtyRequests.get(key)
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
      results.push({
        bi,
        entry,
        textNode,
        text: textData,
        relRect: rs[32],
        glyphs: dirtyGlyphs,
        clip,
        blockLayout: newBlockLayout,
        lineCount: blockLineCount,
        boxHeight: rs[53],
        offCssGrid: grid[2],
        offDevGrid: grid[3],
        reqList: reqList.length > 0 ? reqList : EMPTY_REQS,
      })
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
  let nextGlyphs: GlyphLayout[]
  let nextEntries: MultiBlockEntry[]
  let dirtyStart = prevCount
  let dirtyOldEnd = 0
  let anyDirtyGlyphSpan = false

  const updateDirtyEntry = (
    res: DirtyResult,
    prevEntry: MultiBlockEntry,
    newStart: number,
    newEnd: number,
  ): MultiBlockEntry => {
    const updatedEntry: MultiBlockEntry = [...prevEntry] as MultiBlockEntry
    updatedEntry[1] = res.textNode
    updatedEntry[2] = res.text
    updatedEntry[9] = newStart
    updatedEntry[10] = newEnd
    updatedEntry[11] = res.lineCount
    updatedEntry[17] = res.offCssGrid
    updatedEntry[18] = res.offDevGrid
    updatedEntry[19] = res.relRect
    cachedBlockTemplates.set(res.entry[0], [
      [res.clip[0], res.clip[1], res.clip[2], res.clip[3]],
      immutable ? EMPTY_GLYPHS : cloneGlyphSlice(nextGlyphs, newStart, newEnd, res.clip),
      res.reqList,
      immutable && res.glyphs.length > 0 ? nextGlyphs : undefined,
      undefined,
      newStart,
      newEnd,
      res.entry[15],
      res.textNode,
      res.text,
      res.relRect,
      liveTmplPrefix,
      0,
      0,
      res.bi,
      inlineStyleKey(res.entry[12]),
      blockStyleKey(res.entry[13]),
      res.offCssGrid,
      res.offDevGrid,
      res.boxHeight,
      res.lineCount,
      res.blockLayout,
      res.entry[12],
      res.entry[13],
      res.entry[20],
      res.entry[7] !== null,
    ])
    return updatedEntry
  }

  const fastSingle = results.length === 1
  if (
    !hasInFlowDirty &&
    immutable &&
    !reboundNodes &&
    (fastSingle || results.every((r) => r.glyphs.length === r.entry[10] - r.entry[9]))
  ) {
    nextGlyphs = prevGlyphs.slice()
    nextEntries = entries.slice()
    if (fastSingle) {
      const res = results[0]!
      const start = res.entry[9]
      const end = res.entry[10]
      const resLen = res.glyphs.length
      if (totalDelta < 0) {
        nextGlyphs.copyWithin(start + resLen, end, prevCount)
        nextGlyphs.length = newCount
      } else if (totalDelta > 0) {
        nextGlyphs.length = newCount
        nextGlyphs.copyWithin(start + resLen, end, prevCount)
      }
      if (totalDelta !== 0) {
        for (let i = res.bi + 1; i < blockCount; i++) {
          const pe = entries[i]!
          const shiftedEntry: MultiBlockEntry = [...pe] as MultiBlockEntry
          shiftedEntry[9] = pe[9] + totalDelta
          shiftedEntry[10] = pe[10] + totalDelta
          nextEntries[i] = shiftedEntry
        }
      }
    }
    for (const res of results) {
      const bi = res.bi
      const prevEntry = res.entry
      const start = prevEntry[9]
      const end = prevEntry[10]
      const resLen = res.glyphs.length
      for (let k = 0; k < resLen; k++) nextGlyphs[start + k] = res.glyphs[k]!
      nextBlocks[bi] = res.blockLayout
      nextEntries[bi] = updateDirtyEntry(res, prevEntry, start, start + resLen)
      if (end > start || resLen > 0) {
        if (!anyDirtyGlyphSpan) {
          dirtyStart = start
          anyDirtyGlyphSpan = true
        }
        dirtyOldEnd = end
      }
    }
  } else {
    const zeroDeltaImmutable = totalDelta === 0 && !hasInFlowDirty && immutable
    nextGlyphs = zeroDeltaImmutable ? prevGlyphs.slice() : new Array<GlyphLayout>(newCount)
    nextEntries = zeroDeltaImmutable ? entries.slice() : new Array<MultiBlockEntry>(blockCount)
    let dstCursor = 0
    let shift = 0
    let dIdx = 0
    for (let i = 0; i < blockCount; i++) {
      const prevEntry = entries[i]!
      const rebound = reboundNodes?.get(i)
      if (dIdx < results.length && results[dIdx]!.bi === i) {
        const res = results[dIdx++]!
        const oldStart = prevEntry[9]
        const oldEnd = prevEntry[10]
        const newStart = oldStart + shift
        const newEnd = newStart + res.glyphs.length
        if (zeroDeltaImmutable) {
          dstCursor = newStart
        }
        for (const g of res.glyphs) nextGlyphs[dstCursor++] = g
        shift += res.glyphs.length - (oldEnd - oldStart)
        nextBlocks[i] = res.blockLayout
        nextEntries[i] = updateDirtyEntry(res, prevEntry, newStart, newEnd)
        if (oldEnd > oldStart || res.glyphs.length > 0) {
          if (!anyDirtyGlyphSpan) {
            dirtyStart = oldStart
            anyDirtyGlyphSpan = true
          }
          dirtyOldEnd = oldEnd
        }
      } else {
        const gStart = prevEntry[9]
        const gEnd = prevEntry[10]
        const dy = blockDys ? blockDys[i]! : 0
        const shiftY = (dRootH - dy) * invScale
        const shifted = shiftY !== 0
        let blockClip: readonly [number, number, number, number] | undefined
        if (!shifted) {
          if (zeroDeltaImmutable) {
            if (shift !== 0) {
              for (let k = gStart; k < gEnd; k++) nextGlyphs[k + shift] = prevGlyphs[k]!
            }
            dstCursor = gEnd + shift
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
            if (!anyDirtyGlyphSpan) {
              dirtyStart = gStart
              anyDirtyGlyphSpan = true
            }
            dirtyOldEnd = gEnd
          }
        }
        if (shift === 0 && !rebound && dy === 0) {
          if (!zeroDeltaImmutable) nextEntries[i] = prevEntry
        } else {
          const shiftedEntry: MultiBlockEntry = [...prevEntry] as MultiBlockEntry
          if (rebound) shiftedEntry[1] = rebound
          shiftedEntry[9] = gStart + shift
          shiftedEntry[10] = gEnd + shift
          if (dy !== 0) {
            const pb = prevEntry[19]
            shiftedEntry[19] = [pb[0], pb[1] + dy, pb[2], pb[3]]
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
              nextTmpl[1] = immutable
                ? EMPTY_GLYPHS
                : cloneGlyphSlice(nextGlyphs, newStart, newEnd, blockClip ?? nextClip)
              nextTmpl[3] = immutable && newEnd > newStart ? nextGlyphs : undefined
              nextTmpl[4] = undefined
              nextTmpl[5] = newStart
              nextTmpl[6] = newEnd
            }
            cachedBlockTemplates.set(prevEntry[0], nextTmpl)
          }
        }
      }
    }
  }
  if (!anyDirtyGlyphSpan) {
    dirtyStart = 0
    dirtyOldEnd = 0
  }
  const dirtyNewEnd = dirtyOldEnd + totalDelta

  const [prevMinZ, prevMaxZ, prevMaxSeq] = prevGlyphSummary
  const prevConstZ = prevCount === 0 ? 0 : prevMinZ === prevMaxZ ? prevMinZ : null
  let nextMinZ = 0
  let nextMaxZ = 0
  let nextMaxSeq = 0
  let nextConstZ: number | null = 0
  if (newCount > 0) {
    let dirtyNewCount = 0
    let dirtyOldCount = 0
    let dirtyMinZ = Infinity
    let dirtyMaxZ = -Infinity
    let dirtyMaxSeq = 0
    let oldDirtyMinZ = Infinity
    let oldDirtyMaxZ = -Infinity
    let oldDirtyMaxSeq = 0
    for (const res of results) {
      const oldS = res.entry[9]
      const oldE = res.entry[10]
      dirtyOldCount += oldE - oldS
      for (const g of res.glyphs) {
        dirtyNewCount++
        if (g.z < dirtyMinZ) dirtyMinZ = g.z
        if (g.z > dirtyMaxZ) dirtyMaxZ = g.z
        if (g.sequence > dirtyMaxSeq) dirtyMaxSeq = g.sequence
      }
      for (let k = oldS; k < oldE; k++) {
        const pg = prevGlyphs[k]!
        if (pg.z < oldDirtyMinZ) oldDirtyMinZ = pg.z
        if (pg.z > oldDirtyMaxZ) oldDirtyMaxZ = pg.z
        if (pg.sequence > oldDirtyMaxSeq) oldDirtyMaxSeq = pg.sequence
      }
    }
    if (dirtyOldCount === prevCount) {
      nextMinZ = dirtyMinZ
      nextMaxZ = dirtyMaxZ
      nextMaxSeq = dirtyMaxSeq
      nextConstZ = nextMinZ === nextMaxZ ? nextMinZ : null
    } else {
      let needScanZ = false
      if (prevConstZ !== null) {
        if (dirtyNewCount === 0 || (dirtyMinZ === prevConstZ && dirtyMaxZ === prevConstZ)) {
          nextMinZ = prevConstZ
          nextMaxZ = prevConstZ
          nextConstZ = prevConstZ
        } else {
          nextMinZ = Math.min(prevConstZ, dirtyMinZ)
          nextMaxZ = Math.max(prevConstZ, dirtyMaxZ)
          nextConstZ = null
        }
      } else if (oldDirtyMinZ > prevMinZ && oldDirtyMaxZ < prevMaxZ) {
        nextMinZ = dirtyNewCount > 0 ? Math.min(prevMinZ, dirtyMinZ) : prevMinZ
        nextMaxZ = dirtyNewCount > 0 ? Math.max(prevMaxZ, dirtyMaxZ) : prevMaxZ
        nextConstZ = nextMinZ === nextMaxZ ? nextMinZ : null
      } else {
        needScanZ = true
      }
      let needScanSeq = false
      if (dirtyMaxSeq >= prevMaxSeq) {
        nextMaxSeq = dirtyMaxSeq
      } else if (oldDirtyMaxSeq < prevMaxSeq) {
        nextMaxSeq = prevMaxSeq
      } else {
        needScanSeq = true
      }
      if (needScanZ || needScanSeq) {
        const [sMinZ, sMaxZ, sMaxSeq] = summarizeGlyphs(nextGlyphs)
        if (needScanZ) {
          nextMinZ = sMinZ
          nextMaxZ = sMaxZ
          nextConstZ = sMinZ === sMaxZ ? sMinZ : null
        }
        if (needScanSeq) nextMaxSeq = sMaxSeq
      }
    }
  }

  let nextRequestList: readonly GlyphRequest[]
  let nextAtlasSignature: string
  let nextRequestMap: ReadonlyMap<string, GlyphRequest>
  if (!needsRequestRebuild) {
    nextRequestList = prevSnapshot.requests
    nextAtlasSignature = prevSnapshot.atlasSignature
    nextRequestMap = requestMap
  } else {
    ;[nextRequestList, nextAtlasSignature, nextRequestMap] = rebuildIncrementalRequests(
      nextGlyphs,
      knownRequests ?? requestMap,
      extraRequests,
    )
  }

  const snapshot = commitIncSnapshot(
    prevSnapshot.width,
    liveRootHeight * invScale,
    nextGlyphs,
    prevSnapshot.rects,
    nextBlocks,
    nextRequestList,
    nextAtlasSignature,
    prevSnapshot.lineCount + lineDelta,
    {
      dirtyStart,
      dirtyOldEnd,
      dirtyNewEnd,
      prevCount,
      newCount,
      constZ: nextConstZ,
      maxSequence: nextMaxSeq,
      minZ: nextMinZ,
      maxZ: nextMaxZ,
      needsRequestRebuild,
    },
    prevSnapshot,
    root,
    rootStyle,
  )
  const nextCache: MultiBlockCache = [
    root,
    optKey,
    liveTmplPrefix,
    fontSetState,
    '',
    cachedOffscreenCtor,
    nativeBrowser,
    nativeCanvas,
    measuresKerning,
    measuresBaselines,
    deviceScale,
    [rootLeft, rootTop, liveRootRight, liveRootBottom, rootWidth, liveRootHeight],
    rootMeta,
    sheetSig,
    rootStyle,
    rootVisSnap,
    nextOffCssCount,
    nextOffDevCount,
    nextEntries,
    nextRequestMap,
    blockByEl,
    rootBoxInvariant && rootParentInvariant,
    [nextMinZ, nextMaxZ, nextMaxSeq],
    rootParentInvariant ? rootParentMeta : null,
  ]
  multiBlockCaches.set(snapshot, nextCache)
  if (knownRequests !== undefined) knownRequestsByCache.set(nextCache, knownRequests)
  if (extraRequests !== undefined) extraReqsByCache.set(nextCache, extraRequests)
  return snapshot
}
