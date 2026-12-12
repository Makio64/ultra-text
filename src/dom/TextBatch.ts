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
import { buildSdfAtlas, prepareBatchAtlas, type ProvisionalAtlasHook } from '../atlas/buildAtlas.js'
import { isColorCandidate, rasterizeGlyphAtlas, type RasterizeOptions } from '../atlas/rasterize.js'
import {
  createBatchedGlyphGeometry,
  patchBatchedGlyphs,
  refitBatchedGlyphBounds,
  updateBatchedGlyphPlacement,
  updateBatchedGlyphPositions,
} from '../text/glyphGeometry.js'
import { UNIFORM_DEPTH } from '../text/geometryUtils.js'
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
import { snapshotFlags, withImmutableCapture } from './markup.js'
import { collectDomSnapshot } from './snapshot.js'
import { classNames, cssDeclarations, waitForHostFonts } from './textHost.js'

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

const ANCHORS: Readonly<Record<string, readonly [number, number]>> = {
  'bottom-left': [0, 0],
  'bottom-center': [0.5, 0],
  'bottom-right': [1, 0],
  'center-left': [0, 0.5],
  center: [0.5, 0.5],
  'center-right': [1, 0.5],
  'top-left': [0, 1],
  'top-center': [0.5, 1],
  'top-right': [1, 1],
}

function resolveAnchorFactor(anchor: TextAnchor = 'center'): readonly [number, number] {
  if (typeof anchor === 'string') {
    const factor = ANCHORS[anchor]
    if (!factor) throw new RangeError(`TextBatch: unknown anchor "${anchor}"`)
    return factor
  }
  const [x, y] = anchor
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    throw new RangeError('TextBatch: tuple anchor coordinates must be finite numbers')
  }
  return [x, y]
}

function applySnapshotAnchor(snapshot: DomLayoutSnapshot, anchor: TextAnchor): DomLayoutSnapshot {
  const [ax, ay] = resolveAnchorFactor(anchor)
  if (ax === 0 && ay === 0) return snapshot
  const dx = -snapshot.width * ax
  const dy = -snapshot.height * ay
  if (dx === 0 && dy === 0) return snapshot
  const shifted: DomLayoutSnapshot = {
    ...snapshot,
    glyphs: snapshot.glyphs.map((glyph) => ({
      ...glyph,
      originX: glyph.originX + dx,
      lineBottom: glyph.lineBottom + dy,
      clip: [
        glyph.clip[0] + dx,
        glyph.clip[1] + dy,
        glyph.clip[2] + dx,
        glyph.clip[3] + dy,
      ] as const,
      ...(glyph.motionOrigin
        ? {
            motionOrigin: [
              glyph.motionOrigin[0] + dx,
              glyph.motionOrigin[1] + dy,
              glyph.motionOrigin[2],
            ] as const,
          }
        : {}),
    })),
  }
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
  return [...new Set(`${baseClass} ${extra}`.split(/\s+/).filter(Boolean))].join(' ')
}

function copyDefined(
  target: Record<string, unknown>,
  source: object,
  keys: readonly string[],
): void {
  const src = source as Record<string, unknown>
  for (const key of keys) if (src[key] !== undefined) target[key] = src[key]
}

function sdfAtlasCovers(
  atlas: SdfAtlas,
  requests: readonly GlyphRequest[],
  colorGlyphs: DomSdfOptions['colorGlyphs'],
): boolean {
  let bitmap: boolean | undefined
  if (colorGlyphs === 'none') bitmap = requests.some((request) => request.shape?.bitmap)
  return requests.every((request) => {
    const slot = atlas.glyphs.get(request.key)
    return (
      slot !== undefined &&
      !(colorGlyphs === 'none' && bitmap && !request.shape && slot.color) &&
      (!isColorCandidate(request, colorGlyphs) || slot.color !== undefined)
    )
  })
}

function sdfStorageBytes(atlas: SdfAtlas, mipmaps: boolean): number {
  const count = (w: number, h: number, bpp: number): number =>
    w * h * bpp + (mipmaps && (w > 1 || h > 1) ? count(w >> 1 || 1, h >> 1 || 1, bpp) : 0)
  return (
    count(atlas.width, atlas.height, 1) +
    (atlas.colorLayer ? count(atlas.width, atlas.colorLayer.height, 4) : 0)
  )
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

function splitGraphemes(text: string): string[] {
  const clusters =
    typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function'
      ? Array.from(new Intl.Segmenter().segment(text), ({ segment }) => segment)
      : Array.from(text)
  return [...new Set(clusters.filter((ch) => !/^\s$/u.test(ch)))]
}

function freezeOptions(options: TextBatchOptions): Readonly<TextBatchOptions> {
  const copy: TextBatchOptions = { ...options }
  const { css, cssClass, motion, tone, outline, dropShadow } = copy
  if (typeof css === 'object') copy.css = Object.freeze({ ...css })
  if (typeof cssClass === 'object') {
    copy.cssClass = Object.freeze(
      Array.isArray(cssClass) ? [...(cssClass as readonly string[])] : { ...(cssClass as object) },
    )
  }
  if (typeof motion === 'object') copy.motion = Object.freeze({ ...motion })
  if (typeof tone === 'object') copy.tone = Object.freeze({ ...tone })
  if (typeof outline === 'object') copy.outline = Object.freeze({ ...outline })
  if (typeof dropShadow === 'object') copy.dropShadow = Object.freeze({ ...dropShadow })
  return Object.freeze(copy)
}

interface CapturedEdit {
  readonly index: number
  readonly rawSnapshot: DomLayoutSnapshot
  readonly snapshot: DomLayoutSnapshot
}

interface BatchSlot {
  active: boolean
  visible: boolean
  scale: number
  quaternion: readonly [number, number, number, number] | undefined
  el: HTMLDivElement | null
  anchor: TextAnchor
  rawSnapshot: DomLayoutSnapshot
  snapshot: DomLayoutSnapshot
}

/**
 * Retained high-level controller for rendering many independently placed,
 * live-editable labels in a single GPU draw call.
 */
export class TextBatch extends Group {
  readonly renderer: WebGPURenderer
  readonly options: Readonly<TextBatchOptions>
  readonly mesh: Mesh<InstancedBufferGeometry, SdfTextMaterial>

  #host: HTMLDivElement
  #doc: Document
  #baseCssText: string
  #baseClassName: string
  #defaultAnchor: TextAnchor
  #snapshotOpts: DomSdfOptions
  #atlas: SdfAtlas
  #geometry: InstancedBufferGeometry
  #material: SdfTextMaterial
  #renderBundle: BundleGroup | Group | null = null
  #slots: BatchSlot[]
  #motion: SdfMotionOptions | false
  #animated: boolean
  #lockedDepth: number | null = null
  #hasCustomScaleOrQuat = false
  #hiddenOrRemovedCount = 0
  #appendMod: typeof AppendAtlasModule | null = null
  #appendCache: Promise<typeof AppendAtlasModule | null> | undefined
  #fonts = new Map<string, FontStyleSnapshot>()
  #extraChars: readonly string[]
  #abort = new AbortController()
  #queue: Promise<unknown> = Promise.resolve()
  #disposed = false
  #stats: Readonly<TextBatchStats> = EMPTY_STATS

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
    this.#host = host
    this.#doc = doc
    this.#baseCssText = baseCssText
    this.#baseClassName = baseClassName
    this.#defaultAnchor = defaultAnchor
    this.#snapshotOpts = snapshotOpts
    this.#atlas = atlas
    this.#geometry = geometry
    this.#material = material
    this.#slots = slots
    this.#motion = motion
    this.#animated = animated
    this.#hasCustomScaleOrQuat = hasCustomScaleOrQuat
    this.#hiddenOrRemovedCount = hiddenOrRemovedCount
    this.#extraChars = extraChars
    this.#stats = stats

    const mesh = new Mesh(geometry, material)
    mesh.name = 'ultra-text TextBatch mesh'
    mesh.castShadow = options.castShadow === true
    mesh.frustumCulled = false
    mesh.renderOrder = 2
    mesh.visible = geometry.instanceCount > 0
    mesh.matrixAutoUpdate = false
    mesh.updateMatrix()
    this.mesh = mesh

    this.#syncUniformDepth(geometry)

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
      this.#renderBundle = bundle
      this.#renderBundle.matrixAutoUpdate = false
      this.#renderBundle.add(mesh)
      super.add(this.#renderBundle)
    } else {
      super.add(mesh)
    }
  }

  /** Number of active items in the batch. */
  override get count(): number {
    return this.#slots.length - this.#removedCount()
  }

  /** Retained statistics for the batch. */
  get stats(): Readonly<TextBatchStats> {
    return this.#stats
  }

  /** Live SDF atlas texture shared across all items in the batch. */
  get atlasTexture(): Texture | null {
    return this.#disposed ? null : this.#atlas.texture
  }

  /** Creates a new `TextBatch` and builds its shared atlas and batched geometry. */
  static async create(
    renderer: WebGPURenderer,
    items: readonly TextBatchItem[] = [],
    options: TextBatchOptions = {},
  ): Promise<TextBatch> {
    const frozen = freezeOptions(options)
    const parent =
      frozen.parent ??
      (typeof globalThis.document === 'undefined' ? undefined : globalThis.document.body)
    if (!parent?.isConnected) {
      throw new Error(
        'TextBatch: parent must be connected; create batch after document.body is available',
      )
    }
    const pixelsPerUnit = frozen.pixelsPerUnit ?? 1
    if (!Number.isFinite(pixelsPerUnit) || pixelsPerUnit <= 0) {
      throw new RangeError('TextBatch: pixelsPerUnit must be a positive finite number')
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
    if (externalSignal?.aborted) {
      throw externalSignal.reason ?? abortError()
    }

    const controller = new AbortController()
    const forwardAbort = (): void => {
      controller.abort(externalSignal?.reason ?? abortError())
    }
    externalSignal?.addEventListener('abort', forwardAbort, { once: true })

    const host = doc.createElement('div')
    host.setAttribute('data-ultra-text-host', '')
    host.style.cssText =
      'position:fixed;left:0;top:0;display:grid;justify-items:start;align-items:start;width:max-content;max-width:100%;min-width:1px;min-height:1px;margin:0;padding:0;border:0;clip-path:inset(100%);pointer-events:none;z-index:-2147483648;'.replaceAll(
        ';',
        '!important;',
      ) + 'white-space:pre-wrap;'

    const extraChars = frozen.extraGlyphs ? splitGraphemes(frozen.extraGlyphs) : []

    const snapshotOpts: DomSdfOptions = {
      includeRootBackground: false,
      ...(frozen.pixelsPerUnit !== undefined ? { pixelsPerUnit: frozen.pixelsPerUnit } : {}),
      ...(frozen.bakeSize !== undefined ? { bakeSize: frozen.bakeSize } : {}),
      ...(frozen.padding !== undefined ? { padding: frozen.padding } : {}),
      ...(frozen.maxAtlasSize !== undefined ? { maxAtlasSize: frozen.maxAtlasSize } : {}),
    }

    let atlas: SdfAtlas | null = null
    let packed: ReturnType<typeof createBatchedGlyphGeometry> | undefined
    let material: SdfTextMaterial | null = null

    try {
      prepareBatchAtlas(
        renderer,
        frozen.atlasMode,
        frozen.padding ?? 12,
        frozen.quality === 'high',
        controller.signal,
      )
      for (let i = 0; i < items.length; i++) {
        const item = items[i]!
        const el = doc.createElement('div')
        el.setAttribute('data-text-block', '')
        const cls = mergeClassNames(baseClassName, item.cssClass)
        if (cls) el.className = cls
        const style = styles[i] ?? baseCssText
        if (style) el.style.cssText = style
        el.textContent = item.text
        host.append(el)
      }

      parent.append(host)
      await waitForHostFonts(doc, [controller.signal])
      throwIfAborted(controller.signal)

      const layoutStarted = performance.now()
      const slots: BatchSlot[] = []
      const initialPlacements: BatchedGlyphPlacement[] = []
      const requestMap = new Map<string, GlyphRequest>()
      const fonts = new Map<string, FontStyleSnapshot>()
      let hasCustomScaleOrQuat = false
      let hiddenCount = 0
      let visibleCount = 0

      for (let i = 0; i < items.length; i++) {
        const item = items[i]!
        const el = host.children[i] as HTMLDivElement
        const anchor = item.anchor ?? defaultAnchor
        const rawSnapshot = TextBatch.#captureElement(el, item.text, snapshotOpts)
        for (const req of rawSnapshot.requests) {
          requestMap.set(req.key, req)
          if (!req.shape) fonts.set(req.font.key, req.font)
        }
        const anchored = applySnapshotAnchor(rawSnapshot, anchor)

        const scale = item.placement?.scale ?? item.scale ?? 1
        const quaternion = item.placement?.quaternion ?? item.quaternion
        const position = item.placement?.position ?? item.position
        const visible = item.visible !== false
        if (scale !== 1 || quaternion !== undefined) hasCustomScaleOrQuat = true
        if (visible) visibleCount++
        else hiddenCount++

        slots.push({
          active: true,
          visible,
          scale,
          quaternion: quaternion ? ([...quaternion] as const) : undefined,
          el,
          anchor,
          rawSnapshot,
          snapshot: anchored,
        })
        initialPlacements.push({
          ...(position ? { position } : {}),
          ...(quaternion ? { quaternion } : {}),
          scale: visible ? scale : 0,
        })
      }

      if (extraChars.length > 0) {
        if (fonts.size === 0) {
          const probe = doc.createElement('div')
          probe.setAttribute('data-text-block', '')
          if (baseClassName) probe.className = baseClassName
          if (baseCssText) probe.style.cssText = baseCssText
          probe.textContent = extraChars[0]!
          host.append(probe)
          try {
            const probeSnap = TextBatch.#captureElement(probe, probe.textContent, snapshotOpts)
            for (const req of probeSnap.requests) {
              if (!req.shape) fonts.set(req.font.key, req.font)
            }
          } finally {
            probe.remove()
          }
        }
        TextBatch.#appendExtraRequests(fonts.values(), extraChars, requestMap, frozen.colorGlyphs)
      }
      const layoutReadMs = performance.now() - layoutStarted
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
      const atlasStarted = performance.now()
      atlas = await TextBatch.#buildAtlas(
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
            const start = performance.now()
            try {
              packed = pack(candidate)
              stagedAtlas = candidate
              stagedMs = performance.now() - start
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
      const geomStarted = performance.now()
      const atlasBuildMs = Math.max(0, geomStarted - atlasStarted - stagedMs)
      packed ??= pack(atlas)
      const { geometry, maxSequence } = packed
      material = TextBatch.#createMaterial(frozen, atlas, maxSequence, motion, animated)
      throwIfAborted(controller.signal)
      const geometryBuildMs = stagedMs + (performance.now() - geomStarted)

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

      const batch = new TextBatch(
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
      batch.#fonts = fonts
      if (externalSignal) {
        externalSignal.addEventListener(
          'abort',
          () => batch.#abort.abort(externalSignal.reason ?? abortError()),
          { once: true },
        )
      }
      frozen.onChange?.(batch, 'init')
      return batch
    } catch (error) {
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
    this.#assertAlive()
    if (!Number.isInteger(index) || index < 0 || index >= this.#slots.length) return this
    const slot = this.#slots[index]!
    if (!slot.active) return this
    const placement: BatchedGlyphPlacement =
      slot.visible && slot.scale === 1 && !slot.quaternion
        ? { position: [x, y, z] }
        : {
            position: [x, y, z],
            scale: slot.visible ? slot.scale : 0,
            ...(slot.quaternion ? { quaternion: slot.quaternion } : {}),
          }
    updateBatchedGlyphPlacement(this.#geometry, index, placement)
    return this
  }

  /** Updates item `index`'s full placement (`position`, `quaternion`, `scale`) without DOM reads. */
  setPlacement(index: number, placement: BatchedGlyphPlacement): this {
    this.#assertAlive()
    if (!Number.isInteger(index) || index < 0 || index >= this.#slots.length) return this
    const slot = this.#slots[index]!
    if (!slot.active) return this
    const nextScale = placement.scale ?? 1
    const nextQuat = placement.quaternion ? ([...placement.quaternion] as const) : undefined
    const applied: BatchedGlyphPlacement = slot.visible ? placement : { ...placement, scale: 0 }
    if (!updateBatchedGlyphPlacement(this.#geometry, index, applied)) return this
    slot.scale = nextScale
    slot.quaternion = nextQuat
    if (nextScale !== 1 || nextQuat) this.#hasCustomScaleOrQuat = true
    return this
  }

  /** Bulk-updates `(x, y, z)` positions from a flat buffer without DOM reads. */
  setPositions(
    positions: ArrayLike<number>,
    startOrIndices: number | ArrayLike<number> = 0,
    count?: number,
  ): this {
    this.#assertAlive()
    const ok = updateBatchedGlyphPositions(this.#geometry, positions, startOrIndices, count)
    if (!ok) return this
    if (this.#hiddenOrRemovedCount > 0 || this.#hasCustomScaleOrQuat) {
      const indexed = typeof startOrIndices !== 'number'
      const len = count ?? Math.floor(positions.length / 3)
      const transforms = (
        this.#geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
      ).array as Float32Array
      for (let i = 0; i < len; i++) {
        const idx = indexed ? startOrIndices[i]! : startOrIndices + i
        const slot = this.#slots[idx]
        if (!slot) continue
        if (!slot.active || !slot.visible || slot.scale !== 1 || slot.quaternion) {
          const at = idx * 8
          updateBatchedGlyphPlacement(this.#geometry, idx, {
            position: [transforms[at]!, transforms[at + 1]!, transforms[at + 2]!],
            scale: slot.active && slot.visible ? slot.scale : 0,
            ...(slot.quaternion ? { quaternion: slot.quaternion } : {}),
          })
        }
      }
    }
    return this
  }

  /** Shows or hides item `index` in O(1) by toggling its GPU scale in `sdfGroupTransforms`. */
  setVisible(index: number, visible: boolean): this {
    this.#assertAlive()
    if (!Number.isInteger(index) || index < 0 || index >= this.#slots.length) return this
    const slot = this.#slots[index]!
    if (!slot.active || slot.visible === visible) return this
    const transforms = (this.#geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute)
      .array as Float32Array
    const at = index * 8
    const ok = updateBatchedGlyphPlacement(this.#geometry, index, {
      position: [transforms[at]!, transforms[at + 1]!, transforms[at + 2]!],
      scale: visible ? slot.scale : 0,
      ...(slot.quaternion ? { quaternion: slot.quaternion } : {}),
    })
    if (ok) {
      slot.visible = visible
      if (!visible) this.#hiddenOrRemovedCount++
      else this.#hiddenOrRemovedCount--
      this.#stats = Object.freeze({
        ...this.#stats,
        visibleItems: this.#stats.visibleItems + (visible ? 1 : -1),
      })
    }
    return this
  }

  /** Recomputes batch bounding box and sphere from current placements. */
  refitBounds(): this {
    this.#assertAlive()
    refitBatchedGlyphBounds(this.#geometry)
    return this
  }

  /** Updates TSL motion uniforms (or swaps in an animated material on first animated mode). */
  setMotion(options: SdfMotionOptions): this {
    this.#assertAlive()
    const nextMotion: SdfMotionOptions =
      this.#motion === false ? { ...options } : { ...this.#motion, ...options }
    if (this.#animated) {
      this.#material.setMotion(options)
      this.#motion = nextMotion
      if (this.#renderBundle && 'isBundleGroup' in this.#renderBundle) {
        this.#renderBundle.needsUpdate = true
      }
      return this
    }
    if (!isMotionActive(nextMotion)) {
      this.#motion = nextMotion
      return this
    }
    const twin = this.#material.withMotion(nextMotion)
    try {
      const rebuilt = this.#rebuildGeometryForCurrentSlots(this.#atlas, nextMotion, true)
      const prevGeom = this.#geometry
      const prevMat = this.#material
      this.#geometry = rebuilt.geometry
      this.#material = twin
      this.mesh.geometry = rebuilt.geometry
      this.mesh.material = twin
      twin.maxSequence.value = rebuilt.maxSequence
      this.#animated = true
      this.#motion = nextMotion
      this.#lockedDepth = null
      this.#syncUniformDepth(rebuilt.geometry)
      this.mesh.visible = rebuilt.geometry.instanceCount > 0
      if (this.#renderBundle && 'isBundleGroup' in this.#renderBundle) {
        this.#renderBundle.needsUpdate = true
      }
      prevGeom.dispose()
      prevMat.dispose()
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
    return this.#enqueue(async () => {
      this.#assertAlive()
      if (!pending.size) return this
      const signal = this.#opSignal()
      throwIfAborted(signal)
      const changes = Array.from(pending, ([index, text]) => {
        if (!Number.isInteger(index) || index < 0 || index >= this.#slots.length) {
          throw new RangeError(`TextBatch.setText: index ${String(index)} is out of bounds`)
        }
        const slot = this.#slots[index]!
        if (!slot.active || !slot.el) {
          throw new RangeError(`TextBatch.setText: item ${String(index)} has been removed`)
        }
        return { index, text, el: slot.el, anchor: slot.anchor, previous: slot.el.textContent }
      })
      const transaction = { published: false }
      try {
        for (const { el, text } of changes) el.textContent = text
        await waitForHostFonts(this.#doc, [signal])
        throwIfAborted(signal)
        const start = performance.now()
        const captures = changes.map(({ index, el, text, anchor }) => {
          const rawSnapshot = TextBatch.#captureElement(el, text, this.#snapshotOpts)
          return { index, rawSnapshot, snapshot: applySnapshotAnchor(rawSnapshot, anchor) }
        })
        await this.#commitGeometryAndAtlas(captures, performance.now() - start, signal, transaction)
      } catch (error) {
        if (!transaction.published && !this.#disposed) {
          for (const { el, previous } of changes) el.textContent = previous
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
    return this.#enqueue(async () => {
      this.#assertAlive()
      if (item.anchor !== undefined) resolveAnchorFactor(item.anchor)
      const style = mergeCssText(this.#doc, this.options.css, this.#baseCssText, item.css)
      const opSignal = this.#opSignal()
      const el = this.#doc.createElement('div')
      el.setAttribute('data-text-block', '')
      const cls = mergeClassNames(this.#baseClassName, item.cssClass)
      if (cls) el.className = cls
      if (style) el.style.cssText = style
      el.textContent = item.text
      this.#host.append(el)

      const index = this.#slots.length
      const transaction = { published: false }
      try {
        await waitForHostFonts(this.#doc, [opSignal])
        throwIfAborted(opSignal)

        const layoutStarted = performance.now()
        const anchor = item.anchor ?? this.#defaultAnchor
        const rawSnapshot = TextBatch.#captureElement(el, item.text, this.#snapshotOpts)
        const anchored = applySnapshotAnchor(rawSnapshot, anchor)
        const layoutReadMs = performance.now() - layoutStarted

        const scale = item.placement?.scale ?? item.scale ?? 1
        const quaternion = item.placement?.quaternion ?? item.quaternion
        const position = item.placement?.position ?? item.position
        const visible = item.visible !== false
        const slot: BatchSlot = {
          active: true,
          visible,
          scale,
          quaternion: quaternion ? ([...quaternion] as const) : undefined,
          el,
          anchor,
          rawSnapshot,
          snapshot: anchored,
        }
        await this.#commitGeometryAndAtlas(
          [{ index, rawSnapshot, snapshot: anchored }],
          layoutReadMs,
          opSignal,
          transaction,
          {
            slot,
            placement: {
              ...(position ? { position } : {}),
              ...(quaternion ? { quaternion } : {}),
              scale: visible ? scale : 0,
            },
          },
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
    return this.#enqueue(
      () =>
        new Promise<boolean>((resolve) => {
          this.#assertAlive()
          if (!Number.isInteger(index) || index < 0 || index >= this.#slots.length) {
            resolve(false)
            return
          }
          const slot = this.#slots[index]!
          if (!slot.active) {
            resolve(false)
            return
          }

          const wasVisible = slot.visible
          slot.active = false
          slot.visible = false
          slot.el?.remove()
          slot.el = null
          slot.rawSnapshot = EMPTY_SNAPSHOT
          slot.snapshot = EMPTY_SNAPSHOT
          if (wasVisible) this.#hiddenOrRemovedCount++

          const geomStarted = performance.now()
          const built = this.#rebuildGeometryForCurrentSlots(
            this.#atlas,
            this.#motion,
            this.#animated,
          )
          const geometryBuildMs = performance.now() - geomStarted
          const prevGeom = this.#geometry
          this.#geometry = built.geometry
          this.mesh.geometry = built.geometry
          this.mesh.visible = built.geometry.instanceCount > 0
          if (this.#animated) this.#material.maxSequence.value = built.maxSequence
          this.#syncUniformDepth(built.geometry)
          if (this.#renderBundle && 'isBundleGroup' in this.#renderBundle) {
            this.#renderBundle.needsUpdate = true
          }
          prevGeom.dispose()

          this.#stats = Object.freeze({
            ...this.#stats,
            items: this.count,
            visibleItems: this.#visibleCount(),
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
    if (this.#disposed) return
    this.#disposed = true
    this.#abort.abort(abortError('The TextBatch instance was disposed'))
    if (this.#renderBundle) {
      this.#renderBundle.remove(this.mesh)
      this.#renderBundle.removeFromParent()
      if ('dispose' in this.#renderBundle && typeof this.#renderBundle.dispose === 'function') {
        this.#renderBundle.dispose()
      }
      this.#renderBundle = null
    } else {
      this.mesh.removeFromParent()
    }
    this.#geometry.dispose()
    this.#material.dispose()
    this.#atlas.dispose()
    this.#host.remove()
    this.#slots.length = 0
    this.#fonts.clear()
    this.#appendMod = null
    this.#stats = EMPTY_STATS
    this.clear()
    super.dispose()
  }

  #assertAlive(): void {
    if (this.#disposed) throw new Error('TextBatch: this instance is disposed')
  }

  #opSignal(): AbortSignal {
    const ext = this.options.signal
    if (!ext) return this.#abort.signal
    return AbortSignal.any([this.#abort.signal, ext])
  }

  #enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.#queue.then(fn, fn)
    this.#queue = next.then(
      () => undefined,
      () => undefined,
    )
    return next
  }

  #removedCount(): number {
    let removed = 0
    for (const slot of this.#slots) if (!slot.active) removed++
    return removed
  }

  #visibleCount(): number {
    let visible = 0
    for (const slot of this.#slots) if (slot.active && slot.visible) visible++
    return visible
  }

  #syncUniformDepth(geometry: InstancedBufferGeometry): void {
    const depth = (geometry as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH] ?? null
    if (depth !== this.#lockedDepth) {
      this.#material.lockUniformDepth(depth)
      this.#lockedDepth = depth
    }
  }

  #collectPlacements(): BatchedGlyphPlacement[] {
    const transforms = (this.#geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute)
      .array as Float32Array
    const placements = new Array<BatchedGlyphPlacement>(this.#slots.length)
    for (let i = 0; i < this.#slots.length; i++) {
      const slot = this.#slots[i]!
      if (!slot.active) {
        placements[i] = { scale: 0 }
        continue
      }
      const at = i * 8
      placements[i] = {
        position: [transforms[at]!, transforms[at + 1]!, transforms[at + 2]!],
        scale: slot.visible ? slot.scale : 0,
        ...(slot.quaternion ? { quaternion: slot.quaternion } : {}),
      }
    }
    return placements
  }

  #rebuildGeometryForCurrentSlots(
    atlas: SdfAtlas,
    motion: SdfMotionOptions | false,
    animated: boolean,
    edits?: readonly CapturedEdit[],
    addition?: BatchedGlyphPlacement,
  ): { geometry: InstancedBufferGeometry; maxSequence: number } {
    const motionPadding = animated ? (motion === false ? 0 : (motion.strength ?? 18)) : 0
    const snapshots = this.#slots.map((s) => s.snapshot)
    if (edits) for (const edit of edits) snapshots[edit.index] = edit.snapshot
    const placements = this.#collectPlacements()
    if (addition) placements.push(addition)
    return createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding, {
      omitUnclipped: !animated && !this.options.vertex,
      omitZeroMeta: !animated && !this.options.vertex,
    })
  }

  async #growAtlas(
    prevAtlas: SdfAtlas,
    edits: readonly CapturedEdit[],
    through: number,
    signal: AbortSignal,
    fonts: ReadonlyMap<string, FontStyleSnapshot>,
  ): Promise<SdfAtlas> {
    const mod =
      this.#appendMod ??
      (await (this.#appendCache ??= import('../atlas/appendAtlas.js')
        .then((m) => (this.#appendMod = m))
        .catch(() => null)))
    throwIfAborted(signal)

    let patched: SdfAtlas | null = null
    if (mod) {
      try {
        patched = await mod.appendGlyphs(
          this.renderer,
          this.#doc,
          prevAtlas,
          edits[through]!.rawSnapshot.requests,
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
    const snapshots = this.#slots.map((slot) => slot.rawSnapshot)
    for (let i = 0; i <= through; i++) snapshots[edits[i]!.index] = edits[i]!.rawSnapshot
    const requestMap = new Map<string, GlyphRequest>()
    for (const snapshot of snapshots) {
      for (const req of snapshot.requests) requestMap.set(req.key, req)
    }
    if (this.#extraChars.length > 0) {
      TextBatch.#appendExtraRequests(
        fonts.values(),
        this.#extraChars,
        requestMap,
        this.options.colorGlyphs,
      )
    }
    return TextBatch.#buildAtlas(
      this.renderer,
      this.#doc,
      [...requestMap.values()],
      this.options,
      signal,
      'headroom',
    )
  }

  #publishEdits(edits: readonly CapturedEdit[], fonts: Map<string, FontStyleSnapshot>): void {
    for (const { index, rawSnapshot, snapshot } of edits) {
      const slot = this.#slots[index]!
      slot.rawSnapshot = rawSnapshot
      slot.snapshot = snapshot
    }
    this.#fonts = fonts
  }

  async #commitGeometryAndAtlas(
    edits: readonly CapturedEdit[],
    layoutReadMs: number,
    signal: AbortSignal,
    transaction: { published: boolean },
    addition?: { slot: BatchSlot; placement: BatchedGlyphPlacement },
  ): Promise<void> {
    const prevAtlas = this.#atlas
    let nextAtlas = prevAtlas
    let atlasBuildMs = 0
    const fonts = new Map(this.#fonts)
    let nextGeometry: InstancedBufferGeometry | null = null
    let nextMaterial: SdfTextMaterial | null = null
    try {
      throwIfAborted(signal)
      // Grow in input order. Combining misses changes packing and mipmap samples.
      // A repack sees only the edits through its own index, just like serial setText.
      for (let i = 0; i < edits.length; i++) {
        const { rawSnapshot } = edits[i]!
        for (const req of rawSnapshot.requests) if (!req.shape) fonts.set(req.font.key, req.font)
        if (sdfAtlasCovers(nextAtlas, rawSnapshot.requests, this.options.colorGlyphs)) continue
        const start = performance.now()
        const previous = nextAtlas
        nextAtlas = await this.#growAtlas(previous, edits, i, signal, fonts)
        if (previous.texture !== prevAtlas.texture && previous.texture !== nextAtlas.texture)
          previous.dispose()
        throwIfAborted(signal)
        atlasBuildMs += performance.now() - start
      }
      const geomStarted = performance.now()
      if (
        !addition &&
        nextAtlas === prevAtlas &&
        !this.#animated &&
        !this.options.vertex &&
        !this.#renderBundle &&
        patchBatchedGlyphs(this.#geometry, nextAtlas, edits)
      ) {
        this.#publishEdits(edits, fonts)
        this.#stats = Object.freeze({
          ...this.#stats,
          layoutReadMs,
          geometryBuildMs: performance.now() - geomStarted,
          atlasBuildMs: 0,
        })
        // Notify in the same turn as publication. The caller can dispose at the next await.
        transaction.published = true
        this.options.onChange?.(this, 'setText')
        return
      }
      const needNewMaterial =
        nextAtlas.texture !== prevAtlas.texture ||
        nextAtlas.width !== prevAtlas.width ||
        nextAtlas.height !== prevAtlas.height ||
        nextAtlas.shapeTop !== prevAtlas.shapeTop ||
        Boolean(nextAtlas.colorLayer) !== Boolean(prevAtlas.colorLayer) ||
        nextAtlas.colorLayer?.texture !== prevAtlas.colorLayer?.texture

      if (needNewMaterial) {
        // A custom fill can move live labels. Collect placements only after it returns.
        nextMaterial = TextBatch.#createMaterial(
          this.options,
          nextAtlas,
          0,
          this.#motion,
          this.#animated,
        )
        throwIfAborted(signal)
      }
      const built = this.#rebuildGeometryForCurrentSlots(
        nextAtlas,
        this.#motion,
        this.#animated,
        edits,
        addition?.placement,
      )
      nextGeometry = built.geometry
      if (nextMaterial) nextMaterial.maxSequence.value = built.maxSequence
      const geometryBuildMs = performance.now() - geomStarted

      const prevGeom = this.#geometry
      const prevMat = this.#material
      if (addition) {
        const { slot } = addition
        this.#slots.push(slot)
        if (slot.scale !== 1 || slot.quaternion) this.#hasCustomScaleOrQuat = true
        if (!slot.visible) this.#hiddenOrRemovedCount++
      }
      this.#publishEdits(edits, fonts)
      this.#atlas = nextAtlas
      this.#geometry = nextGeometry
      this.mesh.geometry = nextGeometry
      this.mesh.visible = nextGeometry.instanceCount > 0
      if (nextMaterial) {
        this.#material = nextMaterial
        this.mesh.material = nextMaterial
        this.#lockedDepth = null
      } else if (this.#animated) {
        this.#material.maxSequence.value = built.maxSequence
      }
      this.#syncUniformDepth(nextGeometry)
      if (this.#renderBundle && 'isBundleGroup' in this.#renderBundle) {
        this.#renderBundle.needsUpdate = true
      }

      this.#stats = Object.freeze({
        items: this.count,
        visibleItems: this.#visibleCount(),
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
      if (!this.#disposed) this.options.onChange?.(this, addition ? 'add' : 'setText')
    } catch (error) {
      // A disposal listener or onChange can throw after the replacement became live.
      if (transaction.published) throw error
      nextGeometry?.dispose()
      nextMaterial?.dispose()
      if (nextAtlas.texture !== prevAtlas.texture) nextAtlas.dispose()
      throw error
    }
  }

  static #captureElement(
    el: HTMLElement,
    text: string,
    snapshotOpts: DomSdfOptions,
  ): DomLayoutSnapshot {
    if (text.length === 0) return EMPTY_SNAPSHOT
    return withImmutableCapture(() => collectDomSnapshot(el, snapshotOpts)) as DomLayoutSnapshot
  }

  static #appendExtraRequests(
    fonts: Iterable<FontStyleSnapshot>,
    chars: readonly string[],
    requestMap: Map<string, GlyphRequest>,
    colorGlyphs: DomSdfOptions['colorGlyphs'],
  ): void {
    for (const font of fonts) {
      const emojiFont = /\bemoji\b/i.test(font.family)
      for (const character of chars) {
        const key = `${font.key}\u0000${character}`
        if (requestMap.has(key)) continue
        const req: GlyphRequest = { key, character, font }
        if (emojiFont && !isColorCandidate(req, colorGlyphs ?? 'emoji')) continue
        requestMap.set(key, req)
      }
    }
  }

  static async #buildAtlas(
    renderer: WebGPURenderer,
    doc: Document,
    requests: readonly GlyphRequest[],
    options: Readonly<TextBatchOptions>,
    signal: AbortSignal,
    appendable: RasterizeOptions['appendable'],
    provisional?: ProvisionalAtlasHook,
  ): Promise<SdfAtlas> {
    const isWebGpu =
      renderer.initialized &&
      (renderer.backend as { readonly isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend ===
        true
    const cpuRaster = options.atlasMode === 'cpu'
    const isGpuUpload = !cpuRaster && isWebGpu
    const rasterOptions: RasterizeOptions = {
      signal,
      ...(options.quality !== 'high' ? { trimSideBearings: true } : {}),
      appendable,
      ...(isGpuUpload
        ? { gpuUpload: true, deferColorBleed: true }
        : cpuRaster
          ? { gpuUpload: false }
          : {}),
    }
    copyDefined(rasterOptions as Record<string, unknown>, options, [
      'colorGlyphs',
      'bakeSize',
      'padding',
      'maxAtlasSize',
    ])
    const raster = await rasterizeGlyphAtlas(doc, requests, rasterOptions)
    const atlasOptions: Parameters<typeof buildSdfAtlas>[2] = {
      signal,
      mipmaps: options.quality === 'high',
      anisotropy: options.quality === 'high' ? 4 : 1,
      ...(options.atlasMode === undefined ? {} : { mode: options.atlasMode }),
    }
    copyDefined(atlasOptions as Record<string, unknown>, options, ['cpuWorker'])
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

  static #createMaterial(
    options: Readonly<TextBatchOptions>,
    atlas: SdfAtlas,
    maxSequence: number,
    motion: SdfMotionOptions | false,
    animated: boolean,
  ): SdfTextMaterial {
    return new SdfTextMaterial({
      atlas: atlas.texture,
      atlasWidth: atlas.width,
      atlasHeight: atlas.height,
      pxRange: atlas.pxRange,
      bakeSize: atlas.bakeSize,
      shapeTop: atlas.shapeTop,
      ...(atlas.colorLayer && options.colorGlyphs !== 'none'
        ? { colorLayer: atlas.colorLayer }
        : {}),
      ...(options.quality !== undefined ? { quality: options.quality } : {}),
      ...(options.tone !== undefined ? { tone: options.tone } : {}),
      ...(options.outline !== undefined ? { outline: options.outline } : {}),
      ...(options.dropShadow !== undefined ? { dropShadow: options.dropShadow } : {}),
      ...(options.fill !== undefined ? { fill: options.fill } : {}),
      ...(options.vertex !== undefined ? { vertex: options.vertex } : {}),
      ...(options.billboard !== undefined ? { billboard: options.billboard } : {}),
      ...(options.sizeAttenuation !== undefined
        ? { sizeAttenuation: options.sizeAttenuation }
        : {}),
      side: options.side ?? FrontSide,
      castShadow: options.castShadow === true,
      motion: animated ? motion : false,
      maxSequence,
    })
  }
}
