import {
  WebGPUBackend,
  type InstancedBufferGeometry,
  type Side,
  type WebGPURenderer,
} from 'three/webgpu'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  GlyphRequest,
  SdfAtlas,
  SdfMotionOptions,
  TextFill,
  TextToneOptions,
  TextVertex,
  WindfoilOptions,
  WindfoilOutlineProvider,
} from '../types.js'
import type { WindfoilColorPart, WindfoilColorResources } from './color.js'
import { needsRunMotion } from '../text/geometryUtils.js'
import {
  analyticGeometryFits,
  createAnalyticGeometry,
  reflowWindfoilGlyphGeometry,
  updateAnalyticGeometry,
} from './geometry.js'
import { WindfoilMaterial } from './WindfoilMaterial.js'
import {
  preprocessWindfoilGlyphsBatch,
  type WindfoilGlyphHeader,
  type WindfoilPreprocessStats,
} from './preprocessCore.js'
import type { WindfoilSizeSwitch } from './sizeSwitch.js'
import {
  abortable,
  collectMissingRequests,
  createRetainedWindfoilStorage,
  drawnEffects,
  mergePreprocessStats,
  partitionResolvedOutlines,
  resolveOutlineRequestsFast,
  throwIfAborted,
  type TextEffects,
} from './storage.js'
export interface WindfoilBackend {
  readonly kind: 'windfoil' | 'slug'
  readonly layered: boolean
  /**
   * SDF atlas drawn by the companion part: glyphs without outlines plus size-switched glyphs,
   * and with `effects` every drawable outline.
   */
  readonly companion: SdfAtlas | null
  /**
   * The outline and drop shadow that an SDF underlay draws under the analytic glyphs, from
   * their companion slots; null without effects that draw anything.
   */
  readonly effects: TextEffects | null
  readonly color: WindfoilColorPart | null
  /** The `windfoil.sdfBelowPx` switch, or null when no glyph can switch. */
  readonly sizeSwitch: WindfoilSizeSwitch | null
  readonly glyphEm?: boolean
  /** The size-switched layout derived with the backend's current `glyphEm` state. */
  switchedLayout?(snapshot: DomLayoutSnapshot): DomLayoutSnapshot
  covers(key: string): boolean
  /** Whether the Windfoil primary batch draws this glyph. */
  primaryCovers(key: string): boolean
  /** Whether the primary batch or the colour part draws this glyph from its outline. */
  analyticCovers(key: string): boolean
  motionOrdinals(snapshot: DomLayoutSnapshot): Float32Array
  readonly glyphs: ReadonlyMap<string, WindfoilGlyphHeader>
  readonly storageBytes: number
  readonly preprocessStats: WindfoilPreprocessStats
  reflowGeometry(
    geometry: InstancedBufferGeometry,
    snapshot: DomLayoutSnapshot,
    padding: number,
    trustedSameGlyphs?: boolean,
  ): number | null
  contentFits(
    geometry: InstancedBufferGeometry,
    snapshot: DomLayoutSnapshot,
    omitUnclipped?: boolean,
    omitZeroMeta?: boolean,
  ): boolean
  createGeometry(
    snapshot: DomLayoutSnapshot,
    motionPadding: number,
    ordinals?: Float32Array,
    omitUnclipped?: boolean,
    omitZeroMeta?: boolean,
  ): { geometry: InstancedBufferGeometry; maxSequence: number }
  updateGeometry(
    geometry: InstancedBufferGeometry,
    snapshot: DomLayoutSnapshot,
    motionPadding: number,
    ordinals?: Float32Array,
    checked?: boolean,
    omitUnclipped?: boolean,
    omitZeroMeta?: boolean,
  ): number | null
  append?(requests: readonly GlyphRequest[], signal: AbortSignal): Promise<boolean>
  /** Whether geometry carries each glyph's font size, which a tone that dilates reads. */
  setGlyphEm(value: boolean): void
  createMaterial(options: {
    readonly fill?: TextFill
    readonly vertex?: TextVertex
    readonly shadowCutoff?: number
    readonly side?: Side
    /** `false` builds static text, without the motion graph. */
    readonly motion: SdfMotionOptions | false
    readonly maxSequence: number
    readonly layered?: boolean
    readonly clipped?: boolean
    /** Reaches the text ink of the primary batch; colour parts and shapes stay exact. */
    readonly tone?: TextToneOptions | ResolvedTextTone | false
  }): GlyphTextMaterial
  dispose(): void
}

/** Windfoil or Slug options once `DomSdf` or `DomSlug` has chosen the outline provider. */
export type WindfoilBuildOptions = WindfoilOptions & {
  readonly outlineProvider: WindfoilOutlineProvider
  readonly missingGlyphs?: 'skip' | 'error'
}

/** All asynchronous resolution completes before retaining GPU storage. */
export async function buildWindfoilBackend(
  renderer: WebGPURenderer,
  requests: readonly GlyphRequest[],
  options: WindfoilBuildOptions,
  signal: AbortSignal,
  companionBuilder?: {
    build(requests: readonly GlyphRequest[], signal: AbortSignal): Promise<SdfAtlas>
    /** The caller's outline and drop shadow, which the companion then bakes every glyph for. */
    readonly effects?: TextEffects
    readonly headroom?: boolean
  },
): Promise<WindfoilBackend | null> {
  const headroom = companionBuilder?.headroom === true
  const sdfBelow = options.sdfBelowPx
  const switchModule =
    sdfBelow === undefined ? null : await abortable(import('./sizeSwitch.js'), signal)
  // Before init, so an invalid threshold fails even where a fallback would be chosen.
  switchModule?.assertThreshold(sdfBelow)
  if (!(renderer as { initialized?: boolean }).initialized) {
    await abortable(renderer.init(), signal)
    throwIfAborted(signal)
  }
  const fallback = options.fallback === 'sdf' || options.fallback === 'sdf-glyphs'
  const backend = renderer.backend as unknown
  if (
    typeof (WebGPUBackend as unknown) === 'function'
      ? !(backend instanceof WebGPUBackend)
      : (backend as { isWebGPUBackend?: boolean } | null | undefined)?.isWebGPUBackend !== true
  ) {
    if (fallback) return null
    throw new Error(
      'DomSdf: the Windfoil text backend requires WebGPU; set windfoil.fallback to "sdf" to fall back',
    )
  }
  const limits = (
    backend as
      | {
          device?: {
            limits?: {
              maxVertexBuffers?: number
              maxStorageBuffersPerShaderStage?: number
              maxStorageBuffersInFragmentStage?: number
            }
          }
        }
      | null
      | undefined
  )?.device?.limits
  const limit = limits?.maxVertexBuffers ?? 8
  const fragStorage = Math.min(
    limits?.maxStorageBuffersInFragmentStage ?? 8,
    limits?.maxStorageBuffersPerShaderStage ?? 8,
  )
  if (limit < 7 || fragStorage < 2) {
    if (fallback) return null
    throw new Error(
      limit < 7
        ? 'DomSdf: Windfoil requires at least seven vertex buffers'
        : 'DomSdf: Windfoil requires at least two fragment storage buffers',
    )
  }
  const effects = companionBuilder?.effects ? drawnEffects(companionBuilder.effects) : null
  const hasShapes = requests.some((request) => request.shape)
  const extended =
    !!effects ||
    hasShapes ||
    options.fallback === 'sdf-glyphs' ||
    options.compositing === 'shader' ||
    sdfBelow !== undefined
  const extensionsPromise = extended ? abortable(import('./requests.js'), signal) : null
  void extensionsPromise?.catch(() => undefined)
  let extensions = hasShapes && extensionsPromise ? await extensionsPromise : null
  const op = options.outlineProvider as unknown as Record<symbol, unknown>
  const registerEarlyMissing = op[Symbol.for('ultraTextEarlyMissing')] as
    | ((signal: AbortSignal, listener: ((missing: readonly GlyphRequest[]) => void) | null) => void)
    | undefined
  const early: {
    missing: readonly GlyphRequest[] | null
    companion: Promise<{ atlas: SdfAtlas; dispose(): void }> | null
  } = { missing: null, companion: null }
  const disposeEarlyCompanion = (): void => {
    const pending = early.companion
    early.companion = null
    if (pending)
      void pending.then(
        (res) => res.dispose(),
        () => undefined,
      )
  }
  const abortEarly = (): null => {
    disposeEarlyCompanion()
    return null
  }
  try {
    if (
      companionBuilder &&
      !effects &&
      sdfBelow === undefined &&
      options.fallback === 'sdf-glyphs' &&
      extensionsPromise &&
      typeof registerEarlyMissing === 'function'
    ) {
      registerEarlyMissing(signal, (earlyMissing) => {
        if (earlyMissing.length > 0 && earlyMissing.length < requests.length && !signal.aborted) {
          early.missing = earlyMissing
          early.companion = extensionsPromise.then((ext) =>
            ext.buildCompanion(companionBuilder, earlyMissing, signal),
          )
          void early.companion.catch(() => undefined)
        }
      })
    }
    let resolved: Awaited<ReturnType<typeof resolveOutlineRequestsFast>>
    try {
      const res = resolveOutlineRequestsFast(requests, options, signal, extensions)
      resolved = res instanceof Promise ? await res : res
    } finally {
      if (typeof registerEarlyMissing === 'function') {
        registerEarlyMissing(signal, null)
      }
    }
    throwIfAborted(signal)
    extensions ??= extensionsPromise ? await extensionsPromise : null
    const { missing, nonNull, hasLayers, hasClipBox } = partitionResolvedOutlines(resolved)
    if (missing.length) {
      if (
        options.fallback === 'sdf' ||
        (options.fallback === 'sdf-glyphs' && missing.length === resolved.length)
      )
        return abortEarly()
      if (options.fallback !== 'sdf-glyphs' || !companionBuilder)
        throw new Error(
          `DomSdf: Windfoil outlineProvider returned null for ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
        )
    }
    const needsRequests = !extensions && hasClipBox
    const needsLayerNormalization = hasLayers || hasClipBox
    const [lateExtensions, initialLayerModule] =
      needsRequests || needsLayerNormalization
        ? await abortable(
            Promise.all([
              needsRequests ? import('./requests.js') : Promise.resolve(null),
              needsLayerNormalization ? import('./layerNormalization.js') : Promise.resolve(null),
            ]),
            signal,
          )
        : [null, null]
    extensions ??= lateExtensions
    let layerModule = initialLayerModule
    const prepared = preprocessWindfoilGlyphsBatch(nonNull, {
      signal,
      // Colour glyphs the composite shader draws (see buildWindfoilColorResources).
      orientLayers: (outline) => options.compositing === 'shader' || !!outline.clipBox,
      ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
      ...(options.targetPiecesPerBand === undefined
        ? {}
        : { targetPiecesPerBand: options.targetPiecesPerBand }),
    })
    const switchable = companionBuilder
      ? (switchModule?.switchableRequests(resolved, prepared.glyphs) ?? [])
      : []
    // Effects bake every drawable outline for the underlay; an empty one is drawn by nothing.
    const companionReqs = effects
      ? resolved.flatMap((i) =>
          prepared.glyphs.get(i.request.key)?.monotonePieceCount ? [i.request] : [],
        )
      : switchable
    const layered = prepared.layered || missing.length > 0 || companionReqs.length > 0
    if (layered && limit < 8) {
      if (fallback) return abortEarly()
      throw new Error('DomSdf: layered Windfoil requires eight vertex buffers')
    }
    let wantsColor = false
    let wantsComposite = false
    for (const header of prepared.glyphs.values()) {
      if (header.layers && (options.compositing === 'shader' || !!header.clipBox)) {
        wantsComposite = true
        wantsColor = true
        break
      }
      if (!wantsColor && (header.layers?.some((layer) => layer.paintKind === 2) ?? false)) {
        wantsColor = true
      }
    }
    const needFragStorage = wantsComposite ? 5 : wantsColor ? 4 : 2
    if (fragStorage < needFragStorage) {
      if (fallback) return abortEarly()
      throw new Error(`DomSdf: Windfoil requires ${needFragStorage} fragment storage buffers`)
    }
    const colorPromise = wantsColor ? import('./color.js') : null
    void colorPromise?.catch(() => undefined)
    let companionResource: { atlas: SdfAtlas; dispose(): void } | null = null
    if ((missing.length || companionReqs.length) && companionBuilder) {
      const canReuseEarly =
        early.companion !== null &&
        early.missing !== null &&
        companionReqs.length === 0 &&
        missing.length === early.missing.length &&
        missing.every((item, index) => item.request.key === early.missing![index]!.key)
      if (canReuseEarly) {
        companionResource = await abortable(early.companion!, signal)
        early.companion = null
      } else {
        disposeEarlyCompanion()
        companionResource = await extensions!.buildCompanion(
          companionBuilder,
          [...missing.map((item) => item.request), ...companionReqs],
          signal,
        )
      }
    } else {
      disposeEarlyCompanion()
    }
    let companion = companionResource?.atlas ?? null
    const view =
      companion && switchable.length
        ? switchModule!.companionView(
            companion,
            missing.map((item) => item.request.key),
            switchable,
          )
        : null
    if (view && !effects) {
      companion = view.atlas
      if (!companion) companionResource!.dispose()
    }
    let coverage: ReturnType<typeof createRetainedWindfoilStorage> | undefined,
      colorResources: WindfoilColorResources | null = null
    try {
      const colorModule = colorPromise ? await abortable(colorPromise, signal) : null
      throwIfAborted(signal)
      coverage = createRetainedWindfoilStorage(
        renderer,
        prepared,
        headroom ? { minCurveFloats: 4096, minRowUints: 1536, rowAlign: 6 } : false,
      )
      colorResources =
        colorModule?.buildWindfoilColorResources(renderer, prepared, options, coverage, signal) ??
        null
      const glyphs = prepared.glyphs as Map<string, WindfoilGlyphHeader>
      const plainGlyphs = (colorResources?.plainGlyphs ?? prepared.glyphs) as Map<
        string,
        WindfoilGlyphHeader
      >
      let usedCurves = prepared.curves.length
      let usedRows = prepared.rows.length
      let stats = prepared.stats
      const ordinalsCache = new WeakMap<DomLayoutSnapshot, Float32Array>()
      const motionOrdinals = (snapshot: DomLayoutSnapshot): Float32Array => {
        let cached = ordinalsCache.get(snapshot)
        if (!cached) {
          if (extensions) {
            cached = extensions.motionOrdinals(snapshot, glyphs, companion)
          } else {
            const count = snapshot.glyphs.length
            cached = new Float32Array(count)
            for (let i = 0; i < count; i++) cached[i] = i
          }
          ordinalsCache.set(snapshot, cached)
        }
        return cached
      }
      const sizeSwitch = view?.keys.size
        ? switchModule!.createSizeSwitch(sdfBelow!, view.keys, glyphs, motionOrdinals)
        : null
      // A tone that dilates the outline reads each glyph's font size from `sdfMeta.z`: zero or
      // below never switches, so the size switch keeps its own meaning of the sign. An SVG
      // shape has no font size: its outline stays where it is.
      let glyphEm = false
      const switched = (snapshot: DomLayoutSnapshot): DomLayoutSnapshot =>
        sizeSwitch?.layout(snapshot, glyphEm) ?? snapshot
      let geometryLayered = layered,
        disposed = false
      const isDisposed = (): boolean => disposed
      const retained = coverage
      return {
        kind: 'windfoil',
        layered,
        companion,
        effects,
        color: colorResources?.composite ?? null,
        sizeSwitch,
        get glyphEm() {
          return glyphEm
        },
        switchedLayout: switched,
        motionOrdinals,
        glyphs,
        covers(key) {
          return glyphs.has(key) || !!companion?.glyphs.has(key)
        },
        primaryCovers(key) {
          return !!plainGlyphs.get(key)?.monotonePieceCount
        },
        analyticCovers(key) {
          return (
            !!plainGlyphs.get(key)?.monotonePieceCount ||
            !!colorResources?.composite?.glyphs.get(key)?.monotonePieceCount
          )
        },
        storageBytes: coverage.storageBytes + (colorResources?.storageBytes ?? 0),
        get preprocessStats() {
          return stats
        },
        contentFits(geometry, snapshot, omitUnclipped = false, omitZeroMeta = false) {
          return analyticGeometryFits(
            geometry,
            switched(snapshot),
            plainGlyphs,
            glyphEm && !sizeSwitch,
            { omitUnclipped, omitZeroMeta },
          )
        },
        reflowGeometry(this: WindfoilBackend, geometry, snapshot, padding) {
          return reflowWindfoilGlyphGeometry(geometry, snapshot, this, padding, glyphEm)
        },
        createGeometry(snapshot, padding, ordinals, omitUnclipped = false, omitZeroMeta = false) {
          snapshot = switched(snapshot)
          ordinals ??= companion || colorResources?.composite ? motionOrdinals(snapshot) : undefined
          geometryLayered = layered || !!ordinals || needsRunMotion(snapshot)
          if (geometryLayered && limit < 8)
            throw new Error('DomSdf: layered Windfoil requires eight vertex buffers')
          return createAnalyticGeometry(
            snapshot,
            plainGlyphs,
            padding,
            geometryLayered,
            ordinals,
            glyphEm && !sizeSwitch,
            { omitUnclipped, omitZeroMeta },
          )
        },
        updateGeometry(
          geometry,
          snapshot,
          padding,
          ordinals,
          checked = false,
          omitUnclipped = false,
          omitZeroMeta = false,
        ) {
          snapshot = switched(snapshot)
          ordinals ??= companion || colorResources?.composite ? motionOrdinals(snapshot) : undefined
          return updateAnalyticGeometry(
            geometry,
            snapshot,
            plainGlyphs,
            padding,
            ordinals,
            checked,
            glyphEm && !sizeSwitch,
            { omitUnclipped, omitZeroMeta },
          )
        },
        async append(nextRequests, appendSignal) {
          if (disposed || effects) return false
          const missingReqs = collectMissingRequests(
            nextRequests,
            (key) => glyphs.has(key) || !!companion?.glyphs.has(key),
          )
          if (missingReqs.length === 0) return true
          if (!extensions && missingReqs.some((req) => req.shape !== undefined)) {
            extensions = await abortable(import('./requests.js'), appendSignal)
          }
          const deltaRes = resolveOutlineRequestsFast(
            missingReqs,
            options,
            appendSignal,
            extensions,
          )
          const deltaResolved = deltaRes instanceof Promise ? await deltaRes : deltaRes
          throwIfAborted(appendSignal)
          const {
            missing: deltaMissing,
            nonNull,
            hasLayers: deltaHasLayers,
            hasClipBox: deltaHasClipBox,
          } = partitionResolvedOutlines(deltaResolved)
          if (deltaMissing.length > 0) return false
          if (!layerModule && (deltaHasLayers || deltaHasClipBox)) {
            layerModule = await abortable(import('./layerNormalization.js'), appendSignal)
            throwIfAborted(appendSignal)
          }
          const delta = preprocessWindfoilGlyphsBatch(
            nonNull,
            {
              signal: appendSignal,
              orientLayers: (outline) => options.compositing === 'shader' || !!outline.clipBox,
              ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
              ...(options.targetPiecesPerBand === undefined
                ? {}
                : { targetPiecesPerBand: options.targetPiecesPerBand }),
            },
            usedCurves,
            usedRows,
          )
          if (delta.layered && !layered) return false
          if (
            companionBuilder &&
            switchModule &&
            switchModule.switchableRequests(deltaResolved, delta.glyphs).length > 0
          ) {
            return false
          }
          for (const header of delta.glyphs.values()) {
            if (
              (header.layers?.some((layer) => layer.paintKind === 2) ?? false) ||
              (header.layers && (options.compositing === 'shader' || !!header.clipBox))
            ) {
              return false
            }
          }
          if (
            usedCurves + delta.curves.length > retained.curveCapacityFloats ||
            usedRows + delta.rows.length > retained.rowCapacityUints
          ) {
            return false
          }
          throwIfAborted(appendSignal)
          if (isDisposed()) return false
          retained.writeCurves(usedCurves, delta.curves)
          retained.writeRows(usedRows, delta.rows)
          usedCurves += delta.curves.length
          usedRows += delta.rows.length
          for (const [key, header] of delta.glyphs) {
            glyphs.set(key, header)
            if (plainGlyphs !== glyphs) plainGlyphs.set(key, header)
          }
          stats = mergePreprocessStats(stats, delta.stats, glyphs.size)
          return true
        },
        setGlyphEm(value) {
          glyphEm = value
        },
        createMaterial(materialOptions) {
          return new WindfoilMaterial({
            curves: retained.curves,
            rows: retained.rows,
            layered: geometryLayered,
            ...(colorResources ? { paintFunctions: colorResources.paintFunctions } : {}),
            ...materialOptions,
            ...(sizeSwitch ? { keepGlyph: sizeSwitch.windfoil } : {}),
          })
        },
        dispose() {
          if (disposed) return
          disposed = true
          try {
            retained.dispose()
          } finally {
            try {
              colorResources?.dispose()
            } finally {
              companionResource?.dispose()
            }
          }
        },
      }
    } catch (error) {
      try {
        coverage?.dispose()
      } finally {
        try {
          colorResources?.dispose()
        } finally {
          companionResource?.dispose()
        }
      }
      throw error
    }
  } catch (error) {
    disposeEarlyCompanion()
    throw error
  }
}
