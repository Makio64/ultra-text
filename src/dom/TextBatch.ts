import {
  BundleGroup,
  FrontSide,
  Group,
  Mesh,
  type InstancedBufferGeometry,
  type Object3D,
  type StorageBufferAttribute,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu'

import type * as AppendAtlasModule from '../atlas/appendAtlas.js'
import {
  buildSdfAtlas,
  planBatchAtlasOptions,
  prepareBatchAtlas,
  type ProvisionalAtlasHook,
} from '../atlas/buildAtlas.js'
import {
  isColorCandidate,
  rasterizeGlyphAtlas,
  sdfAtlasCovers,
  sdfStorageBytes,
} from '../atlas/rasterize.js'
import {
  createBatchedGlyphGeometry,
  patchBatchedGlyphs,
  patchTabularBatchedGlyphs,
  refitBatchedGlyphBounds,
  uniformDepthOf,
  updateBatchedGlyphPlacement,
  updateBatchedGlyphPositions,
} from '../text/glyphGeometry.js'
import { SdfTextMaterial } from '../text/SdfTextMaterial.js'
import type {
  BatchedGlyphPlacement,
  DomLayoutSnapshot,
  DomSdfOptions,
  FontStyleSnapshot,
  GlyphRequest,
  SdfAtlas,
  SdfMotionOptions,
  TextAnchor,
  TextBatchItem,
  TextBatchOptions,
  TextBatchStats,
  TextClass,
  TextCss,
} from '../types.js'
import { allFontsLoaded, lateFonts, settleFonts } from './fontCanvas.js'
import { resolveAnchorFactor, snapshotFlags, withImmutableCapture } from './markup.js'
import {
  collectDomSnapshot,
  familyLanguage,
  languageOf,
  glyphFontResolver,
  localizedFont,
  sourceFonts,
} from './snapshot.js'
import type * as TabularModule from './tabular.js'
import { classNames, cssDeclarations } from './textHost.js'

// A face's descriptors are mutable without loading a different font file. The
// sizeAdjust descriptor is supported by some browsers but missing from lib.dom.
type BatchFace = FontFace & { readonly sizeAdjust?: string }
type BatchFaceKey =
  | 'status'
  | 'family'
  | 'weight'
  | 'style'
  | 'stretch'
  | 'sizeAdjust'
  | 'unicodeRange'
  | 'featureSettings'
  | 'variationSettings'
  | 'ascentOverride'
  | 'descentOverride'
  | 'lineGapOverride'
  | 'display'
const FACE_FIELDS =
  'status family weight style stretch sizeAdjust unicodeRange featureSettings variationSettings ascentOverride descentOverride lineGapOverride display'.split(
    ' ',
  ) as readonly BatchFaceKey[]

/** Detect loading cycles and changes to the faces themselves, even with a stable count. */
function sameBatchFonts(doc: Document): () => boolean {
  const fonts = doc.fonts as FontFaceSet | undefined
  if (!fonts) return () => !doc.fonts
  if (
    fonts.status !== 'loaded' ||
    typeof (fonts as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== 'function'
  )
    return () => false
  const ready = fonts.ready
  const faces: BatchFace[] = Array.from(fonts)
  const states = faces.map((face) => FACE_FIELDS.map((key) => face[key]))
  return () => {
    if (
      doc.fonts !== fonts ||
      fonts.status !== 'loaded' ||
      fonts.ready !== ready ||
      fonts.size !== faces.length
    )
      return false
    let i = 0
    for (const current of fonts) {
      const face = faces[i]
      if (face !== current) return false
      const state = states[i++]!
      for (let j = 0; j < FACE_FIELDS.length; j++) {
        if (face[FACE_FIELDS[j]!] !== state[j]) return false
      }
    }
    return true
  }
}

let batchHelpersMod: typeof TabularModule | null = null
let batchHelpersCache: Promise<typeof TabularModule | null> | undefined

function loadBatchHelpers(): Promise<typeof TabularModule | null> {
  return (batchHelpersCache ??= import('./tabular.js')
    .then((m) => (batchHelpersMod = m))
    .catch(() => null))
}

async function waitFontsAndHelpers(
  doc: Document,
  signal: AbortSignal,
  helpersPromise?: Promise<typeof TabularModule | null>,
): Promise<typeof TabularModule | null> {
  if (!allFontsLoaded(doc)) await settleFonts(doc, [signal])
  return helpersPromise ?? batchHelpersMod
}

const EMPTY_SNAPSHOT: DomLayoutSnapshot = Object.freeze({
  width: 0,
  height: 0,
  glyphs: Object.freeze([]),
  rects: Object.freeze([]),
  blocks: Object.freeze([]),
  requests: Object.freeze([]),
  atlasSignature: '',
  lineCount: 0,
})

const EMPTY_STATS: Readonly<TextBatchStats> = Object.freeze({
  items: 0,
  visibleItems: 0,
  glyphs: 0,
  draws: 0,
  atlasWidth: 0,
  atlasHeight: 0,
  atlasMode: null,
  atlasBuildMs: 0,
  layoutReadMs: 0,
  geometryBuildMs: 0,
  textStorageBytes: 0,
})

function applySnapshotAnchor(snapshot: DomLayoutSnapshot, anchor: TextAnchor): DomLayoutSnapshot {
  const [ax, ay] = resolveAnchorFactor(anchor)
  if (ax === 0 && ay === 0) return snapshot
  const dx = -snapshot.width * ax
  const dy = -snapshot.height * ay
  if (dx === 0 && dy === 0) return snapshot
  const srcGlyphs = snapshot.glyphs
  const len = srcGlyphs.length
  const glyphs = new Array<DomLayoutSnapshot['glyphs'][number]>(len)
  let prevClip: readonly [number, number, number, number] | undefined
  let shiftedClip: readonly [number, number, number, number] | undefined
  for (let i = 0; i < len; i++) {
    const glyph = srcGlyphs[i]!
    const clip = glyph.clip
    if (clip !== prevClip) {
      prevClip = clip
      shiftedClip = [clip[0] + dx, clip[1] + dy, clip[2] + dx, clip[3] + dy]
    }
    glyphs[i] = {
      ...glyph,
      originX: glyph.originX + dx,
      lineBottom: glyph.lineBottom + dy,
      clip: shiftedClip!,
      ...(glyph.motionOrigin
        ? {
            motionOrigin: [
              glyph.motionOrigin[0] + dx,
              glyph.motionOrigin[1] + dy,
              glyph.motionOrigin[2],
            ] as const,
          }
        : {}),
    }
  }
  const shifted: DomLayoutSnapshot = { ...snapshot, glyphs }
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined) snapshotFlags.set(shifted, flags)
  return shifted
}

function mergeCssText(
  doc: Document,
  baseCss: TextCss | undefined,
  baseCssText: string,
  itemCss: TextCss | undefined,
): string {
  if (itemCss === undefined) return baseCssText
  if (baseCss !== undefined && typeof baseCss === 'object' && typeof itemCss === 'object') {
    return cssDeclarations(doc, { ...baseCss, ...itemCss })
  }
  const extra = cssDeclarations(doc, itemCss)
  if (!baseCssText) return extra
  if (!extra) return baseCssText
  return `${baseCssText}${baseCssText.trimEnd().endsWith(';') ? '' : ';'}${extra}`
}

function mergeClassNames(baseClass: string, itemClass: TextClass | undefined): string {
  if (itemClass === undefined) return baseClass
  const extra = classNames(itemClass)
  if (!baseClass) return extra
  if (!extra) return baseClass
  return classNames([baseClass, extra])
}

function copyDefined(target: Record<string, unknown>, source: object, keys: string): void {
  const src = source as Record<string, unknown>
  for (const key of keys.split(' ')) if (src[key] !== undefined) target[key] = src[key]
}

function abortError(message = 'The TextBatch operation was aborted'): DOMException {
  return new DOMException(message, 'AbortError')
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) throw signal.reason ?? abortError()
}

function isMotionActive(motion: SdfMotionOptions | false | undefined): boolean {
  return motion !== false && motion?.mode !== undefined && motion.mode !== 'none'
}

function setElementText(el: HTMLElement, text: string): string {
  const fc = el.firstChild
  if (fc !== null && fc === el.lastChild && fc.nodeType === 3) {
    const tn = fc as Text
    const prev = tn.data
    if (prev === text) return prev
    if (text.length > 0) tn.data = text
    else el.textContent = ''
    return prev
  }
  const prev = el.textContent
  el.textContent = text
  return prev
}

function splitGraphemes(text: string): string[] {
  const clusters =
    typeof (globalThis as { Intl?: typeof Intl }).Intl?.Segmenter === 'function'
      ? Array.from(new Intl.Segmenter().segment(text), ({ segment }) => segment)
      : text
  return [...new Set(clusters)].filter((ch) => !/^\s$/u.test(ch))
}

function makeSlotAndPlacement(
  el: HTMLDivElement,
  item: TextBatchItem,
  anchor: TextAnchor,
  snapshot: DomLayoutSnapshot,
  tabularDigits?: readonly GlyphRequest[],
): readonly [BatchSlot, BatchedGlyphPlacement] {
  const scale = item.placement?.scale ?? item.scale ?? 1
  const quaternion = item.placement?.quaternion ?? item.quaternion
  const position = item.placement?.position ?? item.position
  const visible = item.visible !== false
  return [
    {
      active: true,
      visible,
      scale,
      quaternion: quaternion ? ([...quaternion] as const) : undefined,
      el,
      anchor,
      snapshot,
      tabularText: item.text,
      dirty: false,
      tabularDigits,
      flatState: undefined,
    },
    {
      ...(position ? { position } : {}),
      ...(quaternion ? { quaternion } : {}),
      scale: visible ? scale : 0,
    },
  ]
}

function slotPlacement(
  slot: BatchSlot,
  x: number,
  y: number,
  z: number,
  visible = slot.visible,
): BatchedGlyphPlacement {
  return {
    position: [x, y, z],
    scale: visible ? slot.scale : 0,
    ...(slot.quaternion ? { quaternion: slot.quaternion } : {}),
  }
}

function now(): number {
  return performance.now()
}

function countSlots(slots: readonly BatchSlot[], visibleOnly?: boolean): number {
  let n = 0
  for (const slot of slots) if (slot.active && (!visibleOnly || slot.visible)) n++
  return n
}

function makeBlockEl(doc: Document, cls: string, css: string, text?: string): HTMLDivElement {
  const el = doc.createElement('div')
  el.setAttribute('data-text-block', '')
  if (cls) el.className = cls
  if (css) el.style.cssText = css
  if (text) el.textContent = text
  return el
}

const important = (css: string): string => css.replaceAll(';', '!important;')

const GROUP_SIZE = 250

function addDiv(parent: Element, css: string): HTMLElement {
  const div = parent.appendChild(parent.ownerDocument.createElement('div'))
  // Rules of the page for a `div` have reached the host. They must not count again here.
  div.style.cssText = 'all:unset!important;' + css
  return div
}

/**
 * Where the next label goes: the first 250 into the host, each further 250 into a group with a
 * layout of its own, so that an edit never lays out the whole batch again. A label then stays
 * where it is. Screen readers read all of them, in order.
 */
function labelParent(host: HTMLElement, index: number): Element {
  const last = host.lastElementChild
  const parent = !last || last.hasAttribute('data-text-block') ? host : last.firstElementChild!
  if (index % GROUP_SIZE || !parent.firstElementChild) return parent
  // Style containment would restart the CSS counters that number the labels.
  const box = addDiv(
    host,
    important('position:absolute;left:0;top:0;width:100%;height:100vh;contain:size layout paint;'),
  )
  // It lays labels out like the host. A flex box of a fixed height would shrink some.
  return addDiv(box, host.style.cssText.replace('fixed', 'static').replace(' style', ''))
}

type FrozenOptionKey = 'css' | 'cssClass' | 'motion' | 'tone' | 'outline' | 'dropShadow'

function freezeOptions(options: TextBatchOptions): Readonly<TextBatchOptions> {
  const copy: TextBatchOptions = { ...options }
  for (const k of 'css cssClass motion tone outline dropShadow'.split(
    ' ',
  ) as readonly FrozenOptionKey[]) {
    const v = copy[k]
    if (v && typeof v === 'object') {
      ;(copy as Record<string, unknown>)[k] = Object.freeze(
        Array.isArray(v) ? ([...(v as readonly string[])] as const) : { ...(v as object) },
      )
    }
  }
  return Object.freeze(copy)
}

interface CapturedEdit {
  readonly index: number
  readonly snapshot: DomLayoutSnapshot
  readonly deferredText?: string | undefined
  readonly tabularText?: string | undefined
  readonly tabularDigits?: readonly GlyphRequest[] | undefined
}

interface BatchSlot {
  active: boolean
  visible: boolean
  scale: number
  quaternion: readonly [number, number, number, number] | undefined
  el: HTMLDivElement | null
  anchor: TextAnchor
  snapshot: DomLayoutSnapshot
  tabularText: string
  dirty: boolean
  tabularDigits: readonly GlyphRequest[] | undefined
  flatState: TabularModule.FlatPatchState | undefined
}

/**
 * Retained high-level controller for rendering many independently placed,
 * live-editable labels in a single GPU draw call. Labels wait at most 3 s for a web font,
 * then take its CSS fallback and are drawn again when the font arrives.
 */
export class TextBatch extends Group {
  readonly renderer: WebGPURenderer
  readonly options: Readonly<TextBatchOptions>
  readonly mesh: Mesh<InstancedBufferGeometry, SdfTextMaterial>

  // Private fields: #ho host, #do doc, #bc baseCss, #bn baseClass, #da anchor, #so snapshotOpts,
  // #at atlas, #ge geometry, #ma material, #rb renderBundle, #sl slots, #mo motion, #an animated,
  // #ld lockedDepth, #cq customScaleOrQuat, #hr hiddenOrRemoved, #am/#ac appendAtlas, #fo fonts,
  // #af atlasFonts, #ta tabular, #fl flat, #dc dirtyCount, #ec extraChars, #ab/#ea abort,
  // #qu queue, #di disposed, #st stats, #tm quietTimer.
  #ho: HTMLDivElement
  #do: Document
  #bc: string
  #bn: string
  #da: TextAnchor
  #so: DomSdfOptions
  #at: SdfAtlas
  #ge: InstancedBufferGeometry
  #ma: SdfTextMaterial
  #rb: BundleGroup | Group | null = null
  #sl: BatchSlot[]
  #mo: SdfMotionOptions | false
  #an: boolean
  #ld: number | null = null
  #cq = false
  #hr = 0
  #am: typeof AppendAtlasModule | null = null
  #ac: Promise<typeof AppendAtlasModule | null> | undefined
  #fo = new Map<string, FontStyleSnapshot>()
  #af: (() => boolean) | undefined
  #ta: TabularModule.TabularLayout | undefined
  #fl: TabularModule.BatchFlatCapture | undefined
  #dc = 0
  #lc = lateFonts
  #ec: readonly string[]
  #ab = new AbortController()
  #ea: (() => void) | undefined
  #qu: Promise<unknown> = Promise.resolve()
  #di = false
  #st: Readonly<TextBatchStats> = EMPTY_STATS
  #tm: ReturnType<typeof setTimeout> | undefined

  private constructor(
    renderer: WebGPURenderer,
    options: Readonly<TextBatchOptions>,
    host: HTMLDivElement,
    doc: Document,
    baseCssText: string,
    baseClassName: string,
    defaultAnchor: TextAnchor,
    snapshotOpts: DomSdfOptions,
    atlas: SdfAtlas,
    geometry: InstancedBufferGeometry,
    material: SdfTextMaterial,
    slots: BatchSlot[],
    motion: SdfMotionOptions | false,
    animated: boolean,
    hasCustomScaleOrQuat: boolean,
    hiddenOrRemovedCount: number,
    extraChars: readonly string[],
    stats: Readonly<TextBatchStats>,
  ) {
    super()
    this.name = 'ultra-text TextBatch'
    this.renderer = renderer
    this.options = options
    this.#ho = host
    this.#do = doc
    this.#bc = baseCssText
    this.#bn = baseClassName
    this.#da = defaultAnchor
    this.#so = snapshotOpts
    this.#at = atlas
    this.#ge = geometry
    this.#ma = material
    this.#sl = slots
    this.#mo = motion
    this.#an = animated
    this.#cq = hasCustomScaleOrQuat
    this.#hr = hiddenOrRemovedCount
    this.#ec = extraChars
    this.#st = stats

    const mesh = new Mesh(geometry, material)
    mesh.name = 'ultra-text TextBatch mesh'
    mesh.castShadow = options.castShadow === true
    mesh.frustumCulled = false
    mesh.renderOrder = 2
    mesh.visible = geometry.instanceCount > 0
    mesh.matrixAutoUpdate = false
    mesh.updateMatrix()
    this.mesh = mesh

    this.#sd(geometry)

    if (
      options.renderBundle &&
      typeof BundleGroup === 'function' &&
      (renderer.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend
    ) {
      let bundle: BundleGroup | Group
      try {
        bundle = Object.assign(new BundleGroup(), { static: false })
      } catch {
        bundle = new Group()
      }
      this.#rb = bundle
      this.#rb.matrixAutoUpdate = false
      this.#rb.add(mesh)
      super.add(this.#rb)
    } else {
      super.add(mesh)
    }
  }

  /** Number of active items in the batch. */
  override get count(): number {
    return countSlots(this.#sl)
  }

  /** Retained statistics for the batch. */
  get stats(): Readonly<TextBatchStats> {
    return this.#st
  }

  /** Live SDF atlas texture shared across all items in the batch. */
  get atlasTexture(): Texture | null {
    return this.#di ? null : this.#at.texture
  }

  /** Creates a new `TextBatch` and builds its shared atlas and batched geometry. */
  static async create(
    renderer: WebGPURenderer,
    items: readonly TextBatchItem[] = [],
    options: TextBatchOptions = {},
  ): Promise<TextBatch> {
    const frozen = freezeOptions(options)
    if (frozen.layout !== undefined && !['dom', 'tabular'].includes(frozen.layout)) {
      throw new RangeError('TextBatch: invalid layout')
    }
    const parent = frozen.parent ?? (globalThis as { document?: Document }).document?.body
    if (!parent?.isConnected) {
      throw new Error('TextBatch: parent must be connected')
    }
    const pixelsPerUnit = frozen.pixelsPerUnit ?? 1
    if (!Number.isFinite(pixelsPerUnit) || pixelsPerUnit <= 0) {
      throw new RangeError('TextBatch: invalid pixelsPerUnit')
    }
    const defaultAnchor = frozen.anchor ?? 'center'
    resolveAnchorFactor(defaultAnchor)

    const doc = parent.ownerDocument
    const baseCssText = frozen.css !== undefined ? cssDeclarations(doc, frozen.css) : ''
    const baseClassName = frozen.cssClass !== undefined ? classNames(frozen.cssClass) : ''

    // Validate before preparing GPU work and reuse the serialized declarations at mount.
    const styles: string[] = []
    for (let i = 0; i < items.length; i++) {
      const item = items[i]!
      if (item.anchor !== undefined) resolveAnchorFactor(item.anchor)
      const css = item.css
      if (css !== undefined) styles[i] = mergeCssText(doc, frozen.css, baseCssText, css)
    }

    const externalSignal = frozen.signal
    if (externalSignal) throwIfAborted(externalSignal)

    const controller = new AbortController()
    const forwardAbort = (): void => {
      controller.abort(externalSignal?.reason ?? abortError())
    }
    externalSignal?.addEventListener('abort', forwardAbort, { once: true })

    const host = doc.createElement('div')
    host.setAttribute('data-ultra-text-host', '')
    host.style.cssText =
      important(
        'position:fixed;left:0;top:0;display:flex;flex-direction:column;align-items:flex-start;width:100%;min-width:1px;min-height:1px;margin:0;padding:0;border:0;clip-path:inset(100%);pointer-events:none;z-index:-2147483648;contain:layout style;-webkit-text-size-adjust:none;-moz-text-size-adjust:none;text-size-adjust:none;',
      ) + 'white-space:pre-wrap;'

    const extraChars = frozen.extraGlyphs ? splitGraphemes(frozen.extraGlyphs) : []

    const snapshotOpts: DomSdfOptions = { includeRootBackground: false }
    copyDefined(
      snapshotOpts as Record<string, unknown>,
      frozen,
      'pixelsPerUnit bakeSize padding maxAtlasSize',
    )

    let atlas: SdfAtlas | null = null
    let packed: ReturnType<typeof createBatchedGlyphGeometry> | undefined
    let material: SdfTextMaterial | null = null
    let batch: TextBatch | undefined

    try {
      prepareBatchAtlas(
        renderer,
        frozen.atlasMode,
        frozen.padding ?? 12,
        frozen.quality === 'high',
        controller.signal,
      )
      const helpersPromise =
        !batchHelpersMod && (items.length > 1 || frozen.layout === 'tabular')
          ? loadBatchHelpers()
          : undefined
      const protoEl = items.length > 1 ? makeBlockEl(doc, baseClassName, baseCssText) : undefined
      const els = new Array<HTMLDivElement>(items.length)
      let group: Element = host
      for (let i = 0; i < items.length; i++) {
        const item = items[i]!
        let el: HTMLDivElement
        if (protoEl && item.cssClass === undefined && styles[i] === undefined) {
          el = protoEl.cloneNode(false) as HTMLDivElement
          if (item.text) el.textContent = item.text
        } else {
          el = makeBlockEl(
            doc,
            mergeClassNames(baseClassName, item.cssClass),
            styles[i] ?? baseCssText,
            item.text,
          )
        }
        if (!(i % GROUP_SIZE)) group = labelParent(host, i)
        group.append(el)
        els[i] = el
      }

      parent.append(host)
      const late = lateFonts
      const helpers = await waitFontsAndHelpers(doc, controller.signal, helpersPromise)
      throwIfAborted(controller.signal)

      const layoutStarted = now()
      const atlasFonts = sameBatchFonts(doc)
      const tabular =
        frozen.layout === 'tabular' && helpers
          ? new helpers.TabularLayout(atlasFonts, sameBatchFonts)
          : undefined
      const slots: BatchSlot[] = []
      const initialPlacements: BatchedGlyphPlacement[] = []
      const requestMap = new Map<string, GlyphRequest>()
      const fonts = new Map<string, FontStyleSnapshot>()
      const rememberFont = ({ shape, font }: GlyphRequest): void => {
        if (extraChars.length && !shape) {
          const source = sourceFonts.get(font) ?? font
          fonts.set(source.key, source)
        }
      }
      let hasCustomScaleOrQuat = false
      let hiddenCount = 0
      let visibleCount = 0
      let flat: TabularModule.BatchFlatCapture | undefined
      let nonTabularCount = 0
      const ensureFlat = (): TabularModule.BatchFlatCapture | undefined => {
        if (!flat && helpers && items.length > 1) {
          flat = new helpers.BatchFlatCapture()
          flat.beginBatch(host, snapshotOpts, atlasFonts)
        }
        return flat
      }
      if (!tabular) ensureFlat()

      tabular?.beginBatch(host, items.length > 1)
      try {
        for (let i = 0; i < items.length; i++) {
          const item = items[i]!
          const el = els[i]!
          const anchor = item.anchor ?? defaultAnchor
          const reused = tabular?.reuseTemplate(el, item.text, anchor)
          let anchored: DomLayoutSnapshot
          let tabularDigits: readonly GlyphRequest[] | undefined
          if (reused) {
            anchored = reused.snapshot
            tabularDigits = reused.digits
          } else {
            const activeFlat = tabular ? (nonTabularCount > 0 ? ensureFlat() : undefined) : flat
            anchored = TextBatch.#ca(el, item.text, anchor, snapshotOpts, activeFlat)
            if (tabular) {
              tabularDigits = tabular.remember(el, item.text, anchored, anchor)
              if (!tabularDigits) nonTabularCount++
            }
          }
          for (const req of anchored.requests) {
            if (!requestMap.has(req.key)) requestMap.set(req.key, req)
            rememberFont(req)
          }
          const [slot, placement] = makeSlotAndPlacement(el, item, anchor, anchored, tabularDigits)
          if (slot.scale !== 1 || slot.quaternion !== undefined) hasCustomScaleOrQuat = true
          if (slot.visible) visibleCount++
          else hiddenCount++
          slots.push(slot)
          initialPlacements.push(placement)
        }
      } finally {
        flat?.endBatch()
        tabular?.endBatch()
      }

      if (extraChars.length > 0) {
        if (fonts.size === 0) {
          const probe = makeBlockEl(doc, baseClassName, baseCssText, extraChars[0])
          host.append(probe)
          try {
            const probeSnap = TextBatch.#ce(probe, probe.textContent, snapshotOpts)
            for (const req of probeSnap.requests) rememberFont(req)
          } finally {
            probe.remove()
          }
        }
        TextBatch.#ae(host, fonts.values(), extraChars, requestMap, frozen.colorGlyphs)
      }
      const layoutReadMs = now() - layoutStarted
      throwIfAborted(controller.signal)

      const motion: SdfMotionOptions | false =
        frozen.motion === false ? false : { mode: 'none', ...frozen.motion }
      const animated = isMotionActive(motion)
      const motionPadding = animated ? (motion === false ? 0 : (motion.strength ?? 18)) : 0
      const pack = (candidate: SdfAtlas) =>
        createBatchedGlyphGeometry(
          slots.map((s) => s.snapshot),
          candidate,
          initialPlacements,
          motionPadding,
          {
            omitUnclipped: !animated && !frozen.vertex,
            omitZeroMeta: !animated && !frozen.vertex,
          },
        )
      let stagedAtlas: SdfAtlas | undefined
      let stagedMs = 0
      const rollback = (): void => {
        packed?.geometry.dispose()
        packed = undefined
        stagedAtlas = undefined
        stagedMs = 0
      }
      const atlasStarted = now()
      atlas = await TextBatch.#ba(
        renderer,
        doc,
        [...requestMap.values()],
        frozen,
        controller.signal,
        true,
        {
          // Pack while the GPU validates the atlas. Material creation waits for the
          // final texture, so custom material callbacks never see speculative state.
          stage(candidate) {
            if (controller.signal.aborted || packed) return
            const start = now()
            try {
              packed = pack(candidate)
              stagedAtlas = candidate
              stagedMs = now() - start
            } catch {
              // A geometry error must not trigger GPU fallback. Retry after validation.
              rollback()
            }
          },
          rollback,
        },
      )
      throwIfAborted(controller.signal)
      if (stagedAtlas !== atlas) rollback()
      const geomStarted = now()
      const atlasBuildMs = Math.max(0, geomStarted - atlasStarted - stagedMs)
      packed ??= pack(atlas)
      const { geometry, maxSequence } = packed
      material = TextBatch.#cm(frozen, atlas, maxSequence, motion, animated)
      throwIfAborted(controller.signal)
      const geometryBuildMs = stagedMs + (now() - geomStarted)

      const stats: Readonly<TextBatchStats> = Object.freeze({
        items: slots.length,
        visibleItems: visibleCount,
        glyphs: geometry.instanceCount,
        draws: geometry.instanceCount > 0 ? 1 : 0,
        atlasWidth: atlas.width,
        atlasHeight: atlas.height,
        atlasMode: atlas.mode,
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        textStorageBytes: sdfStorageBytes(atlas, frozen.quality === 'high'),
      })

      batch = new TextBatch(
        renderer,
        frozen,
        host,
        doc,
        baseCssText,
        baseClassName,
        defaultAnchor,
        snapshotOpts,
        atlas,
        geometry,
        material,
        slots,
        motion,
        animated,
        hasCustomScaleOrQuat,
        hiddenCount,
        extraChars,
        stats,
      )
      batch.#fo = fonts
      batch.#af = atlasFonts
      batch.#ta = tabular
      batch.#fl = tabular ? undefined : flat
      if (late !== lateFonts) batch.#lf()
      if (externalSignal) {
        if (externalSignal.aborted) {
          batch.#ab.abort(externalSignal.reason ?? abortError())
        } else {
          const instance = batch
          const onExternalAbort = (): void => {
            instance.#ab.abort(externalSignal.reason ?? abortError())
          }
          batch.#ea = onExternalAbort
          externalSignal.addEventListener('abort', onExternalAbort, { once: true })
        }
      }
      frozen.onChange?.(batch, 'init')
      batch.#tq()
      return batch
    } catch (error) {
      if (batch && batch.#ea) {
        externalSignal?.removeEventListener('abort', batch.#ea)
        batch.#ea = undefined
      }
      packed?.geometry.dispose()
      material?.dispose()
      atlas?.dispose()
      host.remove()
      throw error
    } finally {
      externalSignal?.removeEventListener('abort', forwardAbort)
    }
  }

  /** Moves item `index` to `(x, y, z)` in batch-local space without DOM reads. */
  setPosition(index: number, x: number, y: number, z: number): this {
    const slot = this.#as(index)
    if (!slot) return this
    const placement: BatchedGlyphPlacement =
      slot.visible && slot.scale === 1 && !slot.quaternion
        ? { position: [x, y, z] }
        : slotPlacement(slot, x, y, z)
    updateBatchedGlyphPlacement(this.#ge, index, placement)
    return this
  }

  /** Updates item `index`'s full placement (`position`, `quaternion`, `scale`) without DOM reads. */
  setPlacement(index: number, placement: BatchedGlyphPlacement): this {
    const slot = this.#as(index)
    if (!slot) return this
    const nextScale = placement.scale ?? 1
    const nextQuat = placement.quaternion ? ([...placement.quaternion] as const) : undefined
    const applied: BatchedGlyphPlacement = slot.visible ? placement : { ...placement, scale: 0 }
    if (!updateBatchedGlyphPlacement(this.#ge, index, applied)) return this
    slot.scale = nextScale
    slot.quaternion = nextQuat
    if (nextScale !== 1 || nextQuat) this.#cq = true
    return this
  }

  /** Bulk-updates `(x, y, z)` positions from a flat buffer without DOM reads. */
  setPositions(
    positions: ArrayLike<number>,
    startOrIndices: number | ArrayLike<number> = 0,
    count?: number,
  ): this {
    this.#aa()
    const ok = updateBatchedGlyphPositions(this.#ge, positions, startOrIndices, count)
    if (!ok) return this
    if (this.#hr > 0 || this.#cq) {
      const indexed = typeof startOrIndices !== 'number'
      const len = count ?? Math.floor(positions.length / 3)
      const transforms = (this.#ge.getAttribute('sdfGroupTransforms') as StorageBufferAttribute)
        .array as Float32Array
      for (let i = 0; i < len; i++) {
        const idx = indexed ? startOrIndices[i]! : startOrIndices + i
        const slot = this.#sl[idx]
        if (!slot) continue
        if (!slot.active || !slot.visible || slot.scale !== 1 || slot.quaternion) {
          const at = idx * 8
          updateBatchedGlyphPlacement(
            this.#ge,
            idx,
            slotPlacement(
              slot,
              transforms[at]!,
              transforms[at + 1]!,
              transforms[at + 2]!,
              slot.active && slot.visible,
            ),
          )
        }
      }
    }
    return this
  }

  /** Shows or hides item `index` in O(1) by toggling its GPU scale in `sdfGroupTransforms`. */
  setVisible(index: number, visible: boolean): this {
    const slot = this.#as(index)
    if (!slot || slot.visible === visible) return this
    const transforms = (this.#ge.getAttribute('sdfGroupTransforms') as StorageBufferAttribute)
      .array as Float32Array
    const at = index * 8
    const ok = updateBatchedGlyphPlacement(
      this.#ge,
      index,
      slotPlacement(slot, transforms[at]!, transforms[at + 1]!, transforms[at + 2]!, visible),
    )
    if (ok) {
      slot.visible = visible
      if (!visible) this.#hr++
      else this.#hr--
      this.#us({ visibleItems: this.#st.visibleItems + (visible ? 1 : -1) })
    }
    return this
  }

  /** Recomputes batch bounding box and sphere from current placements. */
  refitBounds(): this {
    this.#aa()
    refitBatchedGlyphBounds(this.#ge)
    return this
  }

  /** Updates TSL motion uniforms (or swaps in an animated material on first animated mode). */
  setMotion(options: SdfMotionOptions): this {
    this.#aa()
    const nextMotion: SdfMotionOptions =
      this.#mo === false ? { ...options } : { ...this.#mo, ...options }
    if (this.#an) {
      this.#ma.setMotion(options)
      this.#mo = nextMotion
      this.#nu()
      return this
    }
    if (!isMotionActive(nextMotion)) {
      this.#mo = nextMotion
      return this
    }
    const twin = this.#ma.withMotion(nextMotion)
    try {
      const rebuilt = this.#rg(this.#at, nextMotion, true)
      const prevGeom = this.#ge
      const prevMat = this.#ma
      this.#ge = rebuilt.geometry
      this.#ma = twin
      this.mesh.geometry = rebuilt.geometry
      this.mesh.material = twin
      twin.maxSequence.value = rebuilt.maxSequence
      this.#an = true
      this.#mo = nextMotion
      this.#ld = null
      this.#sd(rebuilt.geometry)
      this.mesh.visible = rebuilt.geometry.instanceCount > 0
      this.#nu()
      prevGeom.dispose()
      prevMat.dispose()
      // The rebuild has made the glyphs of a quiet batch again.
      if (this.#tm) this.#tq()
    } catch (error) {
      twin.dispose()
      throw error
    }
    return this
  }

  /**
   * Updates item `index`'s text content, captures only that item's DOM node,
   * and updates the shared atlas and geometry while preserving live transforms.
   */
  async setText(index: number, text: string): Promise<this> {
    return this.setTexts([[index, text]])
  }

  /**
   * Publishes changes in first-index occurrence order. The last string for each index wins.
   * Indices are checked when the operation reaches the front of the queue.
   */
  async setTexts(edits: readonly (readonly [index: number, text: string])[]): Promise<this> {
    // Snapshot mutable caller input before the first await.
    const pending = new Map(edits)
    return this.#en(async () => {
      this.#aa()
      const count = pending.size
      if (!count) return this
      const signal = this.#ab.signal
      throwIfAborted(signal)
      const indices = new Array<number>(count)
      const texts = new Array<string>(count)
      const els = new Array<HTMLDivElement>(count)
      const anchors = new Array<TextAnchor>(count)
      let k = 0
      for (const [index, text] of pending) {
        if (!Number.isInteger(index) || index < 0 || index >= this.#sl.length) {
          throw new RangeError(`TextBatch: index ${index} out of bounds`)
        }
        const slot = this.#sl[index]!
        if (!slot.active || !slot.el) {
          throw new RangeError(`TextBatch: item ${index} removed`)
        }
        indices[k] = index
        texts[k] = text
        els[k] = slot.el
        anchors[k] = slot.anchor
        k++
      }
      const transaction = { published: false }
      const tabular = this.#ta
      if (tabular) {
        const start = now()
        if (!tabular.checkFonts(this.#do)) this.#md()
        const directTabular = this.#dp()
        const digitsList = new Array<readonly GlyphRequest[]>(count)
        const cells = directTabular ? undefined : new Array<TabularModule.DigitLayout>(count)
        let matched = 0
        if (count > 1) tabular.beginBatch(this.#ho)
        try {
          for (let i = 0; i < count; i++) {
            const cell = tabular.validateCell(
              els[i]!,
              texts[i]!,
              this.#sl[indices[i]!]!.snapshot,
              this.#at,
              anchors[i]!,
            )
            if (!cell) break
            if (cells) cells[i] = cell
            digitsList[i] = cell.digits
            matched++
          }
        } finally {
          if (count > 1) tabular.endBatch()
        }
        if (matched === count) {
          const layoutReadMs = now() - start
          if (directTabular) {
            const geomStarted = now()
            if (
              patchTabularBatchedGlyphs(this.#ge, this.#at, this.#sl, indices, texts, digitsList)
            ) {
              for (let i = 0; i < count; i++) {
                const index = indices[i]!
                const text = texts[i]!
                const slot = this.#sl[index]!
                if (slot.dirty) {
                  tabular.pending.set(els[i]!, text)
                } else {
                  slot.dirty = true
                  this.#dc++
                  tabular.publish(els[i]!, text)
                }
                slot.tabularText = text
                slot.tabularDigits = digitsList[i]!
              }
              return this.#pf(layoutReadMs, now() - geomStarted, transaction)
            }
          }
          const captures: CapturedEdit[] = new Array<CapturedEdit>(count)
          for (let i = 0; i < count; i++) {
            const index = indices[i]!
            const text = texts[i]!
            const digits = digitsList[i]!
            captures[i] = {
              index,
              snapshot: tabular.materialize(this.#sl[index]!.snapshot, text, digits, cells?.[i]),
              deferredText: text,
              tabularText: text,
              tabularDigits: digits,
            }
          }
          await this.#cg(captures, layoutReadMs, signal, transaction)
          return this
        }
        // One incompatible edit can affect the whole grid. Measure the group together.
        tabular.sync()
      }
      const helpersPromise = count > 1 && !batchHelpersMod ? loadBatchHelpers() : undefined
      const previous = new Array<string>(count)
      try {
        for (let i = 0; i < count; i++) previous[i] = setElementText(els[i]!, texts[i]!)
        const helpers = await waitFontsAndHelpers(this.#do, signal, helpersPromise)
        throwIfAborted(signal)
        const start = now()
        if (tabular && !tabular.checkFonts(this.#do)) this.#md()
        let captures: CapturedEdit[] | undefined
        const flat =
          count > 1
            ? (this.#fl ??= helpers ? new helpers.BatchFlatCapture() : undefined)
            : undefined
        if (count > 1) {
          tabular?.beginBatch(this.#ho)
          flat?.beginBatch(this.#ho, this.#so, this.#af)
        }
        try {
          if (flat && !tabular && this.#dp()) {
            const patched = flat.tryPatchStatic(
              this.#ge,
              this.#at,
              this.options.colorGlyphs,
              this.#sl,
              indices,
              texts,
              els,
              anchors,
              start,
            )
            if (patched !== null) {
              this.#dc += patched[0]
              return this.#pf(patched[1], patched[2], transaction)
            }
          }
          captures = new Array<CapturedEdit>(count)
          for (let i = 0; i < count; i++) {
            const el = els[i]!
            const text = texts[i]!
            const anchor = anchors[i]!
            const snapshot = TextBatch.#ca(el, text, anchor, this.#so, flat)
            const tabularDigits = tabular?.remember(el, text, snapshot, anchor)
            captures[i] = { index: indices[i]!, snapshot, tabularText: text, tabularDigits }
          }
        } finally {
          flat?.endBatch()
          if (count > 1) tabular?.endBatch()
        }
        await this.#cg(captures, now() - start, signal, transaction)
      } catch (error) {
        if (!transaction.published && !this.#di) {
          for (let i = 0; i < count; i++) setElementText(els[i]!, previous[i]!)
        }
        throw error
      }
      return this
    })
  }

  /** Appends a new item to the batch and returns its stable item index. */
  override add(item: TextBatchItem): Promise<number>
  override add(...object: Object3D[]): this
  override add(
    itemOrObject: TextBatchItem | Object3D,
    ...rest: Object3D[]
  ): Promise<number> | this {
    if ((itemOrObject as { isObject3D?: boolean } | null | undefined)?.isObject3D) {
      return super.add(itemOrObject as Object3D, ...rest)
    }
    const item = itemOrObject as TextBatchItem
    return this.#en(async () => {
      this.#aa()
      if (item.anchor !== undefined) resolveAnchorFactor(item.anchor)
      const style = mergeCssText(this.#do, this.options.css, this.#bc, item.css)
      const opSignal = this.#ab.signal
      const el = makeBlockEl(this.#do, mergeClassNames(this.#bn, item.cssClass), style, item.text)
      this.#ta?.sync()
      const index = this.#sl.length
      labelParent(this.#ho, index).append(el)

      const transaction = { published: false }
      try {
        await waitFontsAndHelpers(this.#do, opSignal)
        throwIfAborted(opSignal)

        const layoutStarted = now()
        const anchor = item.anchor ?? this.#da
        if (
          (this.#ta && !this.#ta.checkFonts(this.#do)) ||
          (!this.#ta && this.#dc > 0 && !this.#af?.())
        ) {
          this.#md()
        }
        const anchored = TextBatch.#ca(el, item.text, anchor, this.#so)
        const tabularDigits = this.#ta?.remember(el, item.text, anchored, anchor)
        const layoutReadMs = now() - layoutStarted

        const [slot, placement] = makeSlotAndPlacement(el, item, anchor, anchored, tabularDigits)
        await this.#cg(
          [{ index, snapshot: anchored, tabularText: item.text, tabularDigits }],
          layoutReadMs,
          opSignal,
          transaction,
          { slot, placement },
        )
      } catch (error) {
        if (!transaction.published) el.remove()
        throw error
      }
      return index
    })
  }

  /** Removes item `index` from the batch, returning `false` if invalid or already removed. */
  override remove(index: number): Promise<boolean>
  override remove(...object: Object3D[]): this
  override remove(indexOrObject: number | Object3D, ...rest: Object3D[]): Promise<boolean> | this {
    if (typeof indexOrObject !== 'number') {
      return super.remove(indexOrObject, ...rest)
    }
    const index = indexOrObject
    return this.#en(
      () =>
        new Promise<boolean>((resolve) => {
          const slot = this.#as(index)
          if (!slot) {
            resolve(false)
            return
          }

          const wasVisible = slot.visible
          slot.active = false
          slot.visible = false
          if (slot.dirty) {
            slot.dirty = false
            slot.flatState = undefined
            this.#dc--
          }
          slot.tabularText = ''
          slot.tabularDigits = undefined
          if (slot.el) this.#ta?.pending.delete(slot.el)
          slot.el?.remove()
          slot.el = null
          slot.snapshot = EMPTY_SNAPSHOT
          if (wasVisible) this.#hr++

          const geomStarted = now()
          const built = this.#rg(this.#at, this.#mo, this.#an)
          const geometryBuildMs = now() - geomStarted
          const prevGeom = this.#ge
          this.#ap(built)
          prevGeom.dispose()

          this.#us({
            items: this.count,
            visibleItems: countSlots(this.#sl, true),
            glyphs: built.geometry.instanceCount,
            draws: built.geometry.instanceCount > 0 ? 1 : 0,
            atlasBuildMs: 0,
            layoutReadMs: 0,
            geometryBuildMs,
          })
          this.options.onChange?.(this, 'remove')
          resolve(true)
        }),
    )
  }

  /** Idempotently releases GPU geometry, material, atlas, and owned DOM elements. */
  override dispose(): void {
    if (this.#di) return
    this.#di = true
    this.#sq()
    if (this.#ea) {
      this.options.signal?.removeEventListener('abort', this.#ea)
      this.#ea = undefined
    }
    this.#ab.abort(abortError('TextBatch disposed'))
    if (this.#rb) {
      this.#rb.remove(this.mesh)
      this.#rb.removeFromParent()
      if ('dispose' in this.#rb && typeof this.#rb.dispose === 'function') {
        this.#rb.dispose()
      }
      this.#rb = null
    } else {
      this.mesh.removeFromParent()
    }
    this.#ge.dispose()
    this.#ma.dispose()
    this.#at.dispose()
    this.#ho.remove()
    this.#sl.length = 0
    this.#fo.clear()
    this.#af = undefined
    this.#ta = undefined
    this.#fl = undefined
    this.#dc = 0
    this.#am = null
    this.#st = EMPTY_STATS
    this.clear()
    super.dispose()
  }

  #aa(): void {
    if (this.#di) throw new Error('TextBatch: disposed')
  }

  #as(index: number): BatchSlot | undefined {
    this.#aa()
    const slot = Number.isInteger(index) && index >= 0 ? this.#sl[index] : undefined
    return slot?.active ? slot : undefined
  }

  /** Three seconds after the last change, lets go of what only a next change needs. */
  #tq(): void {
    this.#sq()
    if (this.#ta || this.#di) return
    const timer = setTimeout(() => {
      import('./batchRest.js')
        .then((m) => m.restBatch(this.#sl, EMPTY_SNAPSHOT, () => this.#tm === timer))
        .catch(() => 0)
    }, 3000)
    this.#tm = timer
  }

  #sq(): void {
    clearTimeout(this.#tm)
    this.#tm = undefined
  }

  #en<T>(fn: () => Promise<T>): Promise<T> {
    const run = (): Promise<T> => {
      this.#sq()
      return fn()
    }
    const next = this.#qu.then(run, run)
    // The operation may have waited for a web font that is still on its way.
    const done = (): void => {
      if (this.#lc !== lateFonts) this.#lf()
      this.#tq()
    }
    this.#qu = next.then(done, done)
    return next
  }

  #nu(): void {
    if (this.#rb && 'isBundleGroup' in this.#rb) this.#rb.needsUpdate = true
  }

  #us(patch: Partial<TextBatchStats>): void {
    this.#st = Object.freeze({ ...this.#st, ...patch })
  }

  #ap(
    built: { geometry: InstancedBufferGeometry; maxSequence: number },
    mat?: SdfTextMaterial | null,
  ): void {
    const geom = built.geometry
    this.#ge = geom
    this.mesh.geometry = geom
    this.mesh.visible = geom.instanceCount > 0
    if (mat) {
      this.#ma = mat
      this.mesh.material = mat
      this.#ld = null
    } else if (this.#an) {
      this.#ma.maxSequence.value = built.maxSequence
    }
    this.#sd(geom)
    this.#nu()
  }

  #sd(geometry: InstancedBufferGeometry): void {
    const depth = uniformDepthOf(geometry)
    if (depth !== this.#ld) {
      this.#ma.lockUniformDepth(depth)
      this.#ld = depth
    }
  }

  #cp(): BatchedGlyphPlacement[] {
    const transforms = (this.#ge.getAttribute('sdfGroupTransforms') as StorageBufferAttribute)
      .array as Float32Array
    const placements = new Array<BatchedGlyphPlacement>(this.#sl.length)
    for (let i = 0; i < this.#sl.length; i++) {
      const slot = this.#sl[i]!
      if (!slot.active) {
        placements[i] = { scale: 0 }
        continue
      }
      const at = i * 8
      placements[i] = slotPlacement(slot, transforms[at]!, transforms[at + 1]!, transforms[at + 2]!)
    }
    return placements
  }

  #md(): void {
    if (this.#dc === 0) return
    for (const slot of this.#sl) {
      if (!slot.dirty) continue
      slot.dirty = false
      const flatState = slot.flatState
      slot.flatState = undefined
      if (!slot.active) continue
      if (flatState && this.#fl && slot.el) {
        slot.snapshot = this.#fl.materializeSlot(slot.el, flatState, slot.anchor)
      } else if (this.#ta && slot.tabularDigits) {
        slot.snapshot = this.#ta.materialize(slot.snapshot, slot.tabularText, slot.tabularDigits)
      }
    }
    this.#dc = 0
  }

  #rg(
    atlas: SdfAtlas,
    motion: SdfMotionOptions | false,
    animated: boolean,
    edits?: readonly CapturedEdit[],
    addition?: BatchedGlyphPlacement,
  ): { geometry: InstancedBufferGeometry; maxSequence: number } {
    this.#md()
    const motionPadding = animated ? (motion === false ? 0 : (motion.strength ?? 18)) : 0
    const snapshots = this.#sl.map((s) => s.snapshot)
    if (edits) for (const edit of edits) snapshots[edit.index] = edit.snapshot
    const placements = this.#cp()
    if (addition) placements.push(addition)
    return createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding, {
      omitUnclipped: !animated && !this.options.vertex,
      omitZeroMeta: !animated && !this.options.vertex,
    })
  }

  async #ga(
    prevAtlas: SdfAtlas,
    edits: readonly CapturedEdit[],
    through: number,
    signal: AbortSignal,
    fonts: ReadonlyMap<string, FontStyleSnapshot>,
  ): Promise<SdfAtlas> {
    const mod =
      this.#am ??
      (await (this.#ac ??= import('../atlas/appendAtlas.js')
        .then((m) => (this.#am = m))
        .catch(() => null)))
    throwIfAborted(signal)

    // A patch may mix faces from two font sets in the live atlas. Once the set
    // changes, restoring the original faces cannot validate the mixed slots.
    if (!this.#af?.()) this.#af = undefined
    let patched: SdfAtlas | null = null
    if (mod) {
      try {
        patched = await mod.appendGlyphs(
          this.renderer,
          this.#do,
          prevAtlas,
          edits[through]!.snapshot.requests,
          {
            ...(this.options.colorGlyphs !== undefined
              ? { colorGlyphs: this.options.colorGlyphs }
              : {}),
            ...(this.options.bakeSize !== undefined ? { bakeSize: this.options.bakeSize } : {}),
          },
          signal,
        )
      } catch (error) {
        if (signal.aborted) throw error
        patched = null
      }
    }
    if (patched) return patched
    throwIfAborted(signal)
    // Only a full repack needs a complete snapshot list. Preserve serial packing order.
    this.#md()
    const snapshots = this.#sl.map((slot) => slot.snapshot)
    for (let i = 0; i <= through; i++) snapshots[edits[i]!.index] = edits[i]!.snapshot
    const requestMap = new Map<string, GlyphRequest>()
    for (const snapshot of snapshots) {
      for (const req of snapshot.requests) requestMap.set(req.key, req)
    }
    if (this.#ec.length > 0) {
      TextBatch.#ae(this.#ho, fonts.values(), this.#ec, requestMap, this.options.colorGlyphs)
    }
    return TextBatch.#ba(
      this.renderer,
      this.#do,
      [...requestMap.values()],
      this.options,
      signal,
      'headroom',
      undefined,
      this.#af?.() ? prevAtlas : undefined,
    )
  }

  #pe(edits: readonly CapturedEdit[], fonts: Map<string, FontStyleSnapshot>): void {
    for (const { index, snapshot, deferredText, tabularText, tabularDigits } of edits) {
      const slot = this.#sl[index]!
      if (slot.dirty) {
        slot.dirty = false
        slot.flatState = undefined
        this.#dc--
      }
      slot.snapshot = snapshot
      if (tabularText !== undefined) slot.tabularText = tabularText
      slot.tabularDigits = tabularDigits
      if (deferredText !== undefined) this.#ta!.publish(slot.el!, deferredText)
    }
    this.#fo = fonts
  }

  async #cg(
    edits: readonly CapturedEdit[],
    layoutReadMs: number,
    signal: AbortSignal,
    transaction: { published: boolean },
    addition?: { slot: BatchSlot; placement: BatchedGlyphPlacement },
    redraw = false,
  ): Promise<void> {
    const prevAtlas = this.#at
    // Without its glyphs the atlas covers nothing, so every one is drawn again.
    let nextAtlas: SdfAtlas = redraw ? { ...prevAtlas, glyphs: new Map() } : prevAtlas
    let atlasBuildMs = 0
    let fonts = this.#fo
    let fontsCloned = false
    let nextGeometry: InstancedBufferGeometry | null = null
    let nextMaterial: SdfTextMaterial | null = null
    try {
      throwIfAborted(signal)
      let lastFont: FontStyleSnapshot | undefined
      const verifiedKeys =
        edits.length > 1 && this.options.colorGlyphs !== 'none' ? new Set<string>() : undefined
      // Grow in input order. Combining misses changes packing and mipmap samples.
      // A repack sees only the edits through its own index, just like serial setText.
      for (let i = 0; i < edits.length; i++) {
        const { requests } = edits[i]!.snapshot
        let covered = true
        for (const req of requests) {
          if (this.#ec.length && !req.shape && req.font !== lastFont) {
            const font = sourceFonts.get(req.font) ?? req.font
            if (!fonts.has(font.key)) {
              if (!fontsCloned) {
                fonts = new Map(fonts)
                fontsCloned = true
              }
              fonts.set(font.key, font)
            }
            lastFont = req.font
          }
          if (covered && verifiedKeys) {
            if (!req.shape && verifiedKeys.has(req.key)) continue
            const slot = nextAtlas.glyphs.get(req.key)
            if (
              slot === undefined ||
              (isColorCandidate(req, this.options.colorGlyphs) && slot.color === undefined)
            ) {
              covered = false
            } else if (!req.shape) {
              verifiedKeys.add(req.key)
            }
          }
        }
        if (
          verifiedKeys ? covered : sdfAtlasCovers(nextAtlas, requests, this.options.colorGlyphs)
        ) {
          continue
        }
        const start = now()
        const previous = nextAtlas
        nextAtlas = await this.#ga(previous, edits, i, signal, fonts)
        if (previous.texture !== prevAtlas.texture && previous.texture !== nextAtlas.texture)
          previous.dispose()
        if (nextAtlas !== previous) verifiedKeys?.clear()
        throwIfAborted(signal)
        atlasBuildMs += now() - start
      }
      const geomStarted = now()
      if (
        !addition &&
        nextAtlas === prevAtlas &&
        this.#dp() &&
        patchBatchedGlyphs(this.#ge, nextAtlas, edits)
      ) {
        this.#pe(edits, fonts)
        this.#pf(layoutReadMs, now() - geomStarted, transaction)
        return
      }
      const needNewMaterial =
        nextAtlas.texture !== prevAtlas.texture ||
        nextAtlas.width !== prevAtlas.width ||
        nextAtlas.height !== prevAtlas.height ||
        nextAtlas.shapeTop !== prevAtlas.shapeTop ||
        nextAtlas.colorLayer?.texture !== prevAtlas.colorLayer?.texture

      // A material made while motion is off cannot take one later: the batch is static again, and
      // the next motion swaps in an animated twin.
      const animated = this.#an && (!needNewMaterial || isMotionActive(this.#mo))
      if (needNewMaterial) {
        // A custom fill can move live labels. Collect placements only after it returns.
        nextMaterial = TextBatch.#cm(this.options, nextAtlas, 0, this.#mo, animated)
        throwIfAborted(signal)
      }
      const built = this.#rg(nextAtlas, this.#mo, animated, edits, addition?.placement)
      nextGeometry = built.geometry
      if (nextMaterial) nextMaterial.maxSequence.value = built.maxSequence
      const geometryBuildMs = now() - geomStarted

      const prevGeom = this.#ge
      const prevMat = this.#ma
      if (addition) {
        const { slot } = addition
        this.#sl.push(slot)
        if (slot.scale !== 1 || slot.quaternion) this.#cq = true
        if (!slot.visible) this.#hr++
      }
      this.#pe(edits, fonts)
      this.#at = nextAtlas
      this.#an = animated
      this.#ap(built, nextMaterial)

      this.#us({
        items: this.count,
        visibleItems: countSlots(this.#sl, true),
        glyphs: nextGeometry.instanceCount,
        draws: nextGeometry.instanceCount > 0 ? 1 : 0,
        atlasWidth: nextAtlas.width,
        atlasHeight: nextAtlas.height,
        atlasMode: nextAtlas.mode,
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        textStorageBytes: sdfStorageBytes(nextAtlas, this.options.quality === 'high'),
      })
      transaction.published = true
      try {
        prevGeom.dispose()
      } finally {
        try {
          if (nextMaterial) prevMat.dispose()
        } finally {
          if (nextAtlas.texture !== prevAtlas.texture) prevAtlas.dispose()
        }
      }
      if (!this.#di) this.options.onChange?.(this, addition ? 'add' : 'setText')
    } catch (error) {
      // A disposal listener or onChange can throw after the replacement became live.
      if (transaction.published) throw error
      nextGeometry?.dispose()
      nextMaterial?.dispose()
      if (nextAtlas.texture !== prevAtlas.texture) nextAtlas.dispose()
      throw error
    }
  }

  /** Draws every text again in a new atlas, once the web fonts it did not wait for are in. */
  #lf = (): void => {
    this.#lc = lateFonts
    const { fonts } = this.#do
    if (fonts.status === 'loading') {
      // Adding the same listener twice adds it once.
      fonts.addEventListener('loadingdone', this.#lf, { once: true, signal: this.#ab.signal })
      return
    }
    void this.#en(async () => {
      this.#aa()
      this.#ta?.sync()
      const edits: CapturedEdit[] = []
      this.#sl.forEach(({ el, anchor }, index) => {
        if (el) {
          edits.push({ index, snapshot: TextBatch.#ca(el, el.textContent, anchor, this.#so) })
        }
      })
      await this.#cg(edits, 0, this.#ab.signal, { published: false }, undefined, true)
      this.#fl = undefined
      this.#af = sameBatchFonts(this.#do)
    }).catch(() => undefined)
  }

  #dp(): boolean {
    return !this.#an && !this.options.vertex && !this.#rb
  }

  #pf(layoutReadMs: number, geometryBuildMs: number, tx: { published: boolean }): this {
    this.#us({ layoutReadMs, geometryBuildMs, atlasBuildMs: 0 })
    // Notify in the same turn as publication. The caller can dispose at the next await.
    tx.published = true
    this.options.onChange?.(this, 'setText')
    return this
  }

  static #ca(
    el: HTMLElement,
    text: string,
    anchor: TextAnchor,
    opts: DomSdfOptions,
    flat?: TabularModule.BatchFlatCapture,
  ): DomLayoutSnapshot {
    return flat
      ? flat.capture(el, text, anchor, (e, t) => TextBatch.#ce(e, t, opts), applySnapshotAnchor)
      : applySnapshotAnchor(TextBatch.#ce(el, text, opts), anchor)
  }

  static #ce(el: HTMLElement, text: string, snapshotOpts: DomSdfOptions): DomLayoutSnapshot {
    if (text.length === 0) return EMPTY_SNAPSHOT
    return withImmutableCapture(() => collectDomSnapshot(el, snapshotOpts)) as DomLayoutSnapshot
  }

  static #ae(
    host: HTMLElement,
    fonts: Iterable<FontStyleSnapshot>,
    chars: readonly string[],
    requestMap: Map<string, GlyphRequest>,
    colorGlyphs: DomSdfOptions['colorGlyphs'],
  ): void {
    const language = languageOf(host)
    for (const { language: tag, ...base } of fonts) {
      // Range tags CJK variants only. A batch may have captured either form first.
      if (tag) base.key = base.key.slice(0, -tag.length - '|lang='.length)
      const latin = localizedFont(base, familyLanguage(base.family, host))
      const requestFont = glyphFontResolver(base, language, latin)
      const emojiFont = /\bemoji\b/i.test(base.family)
      for (const character of chars) {
        const font = requestFont(character)
        const key = `${font.key}\u0000${character}`
        if (requestMap.has(key)) continue
        const req: GlyphRequest = { key, character, font }
        if (emojiFont && !isColorCandidate(req, colorGlyphs ?? 'emoji')) continue
        requestMap.set(key, req)
      }
    }
  }

  static async #ba(
    renderer: WebGPURenderer,
    doc: Document,
    requests: readonly GlyphRequest[],
    options: Readonly<TextBatchOptions>,
    signal: AbortSignal,
    appendable: 'headroom' | boolean,
    provisional?: ProvisionalAtlasHook,
    previousAtlas?: SdfAtlas,
  ): Promise<SdfAtlas> {
    const [isGpuUpload, rasterOptions, atlasOptions] = planBatchAtlasOptions(
      renderer,
      requests,
      options,
      signal,
      appendable,
      previousAtlas,
    )
    const raster = await rasterizeGlyphAtlas(doc, requests, rasterOptions)
    try {
      return await buildSdfAtlas(
        renderer,
        raster,
        atlasOptions,
        isGpuUpload ? provisional : undefined,
      )
    } finally {
      raster.canvas.width = 0
      raster.canvas.height = 0
    }
  }

  static #cm(
    options: Readonly<TextBatchOptions>,
    atlas: SdfAtlas,
    maxSequence: number,
    motion: SdfMotionOptions | false,
    animated: boolean,
  ): SdfTextMaterial {
    const opts: ConstructorParameters<typeof SdfTextMaterial>[0] = {
      atlas: atlas.texture,
      atlasWidth: atlas.width,
      atlasHeight: atlas.height,
      pxRange: atlas.pxRange,
      bakeSize: atlas.bakeSize,
      shapeTop: atlas.shapeTop,
      ...(atlas.colorLayer && options.colorGlyphs !== 'none'
        ? { colorLayer: atlas.colorLayer }
        : {}),
      side: options.side ?? FrontSide,
      castShadow: options.castShadow === true,
      motion: animated ? motion : false,
      maxSequence,
    }
    copyDefined(
      opts as unknown as Record<string, unknown>,
      options,
      'quality tone outline dropShadow fill vertex billboard sizeAttenuation',
    )
    return new SdfTextMaterial(opts)
  }
}
