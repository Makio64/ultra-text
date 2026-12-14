import { WebGPUBackend, type WebGPURenderer } from 'three/webgpu'
import type {
  DomLayoutSnapshot,
  GlyphRequest,
  GlyphSlot,
  SdfAtlas,
  WindfoilGlyphOutline,
} from '../types.js'
import type { WindfoilColorResources } from '../windfoil/color.js'
import {
  createAnalyticGeometry,
  reflowWindfoilGlyphGeometry,
  updateAnalyticGeometry,
  analyticGeometryFits,
} from '../windfoil/geometry.js'
import { needsRunMotion } from '../text/geometryUtils.js'
import type { WindfoilBackend, WindfoilBuildOptions } from '../windfoil/runtime.js'
import {
  abortable,
  collectMissingRequests,
  createRetainedSlugStorage,
  createRetainedWindfoilStorage,
  drawnEffects,
  mergePreprocessStats,
  partitionResolvedOutlines,
  resolveOutlineRequestsFast,
  throwIfAborted,
  type RetainedSlugStorage,
  type RetainedWindfoilStorage,
  type TextEffects,
} from '../windfoil/storage.js'
import type { WindfoilGlyphHeader } from '../windfoil/preprocessCore.js'
import {
  preprocessSlugGlyphsBatch,
  SLUG_TARGET_PIECES_PER_BAND,
  type SlugPreprocessOptions,
} from './preprocessCore.js'
import { SlugMaterial, type SlugMaterialOptions } from './SlugMaterial.js'

const isPackingRangeError = (error: unknown): boolean =>
  error instanceof RangeError && /1[78]-bit/.test(error.message)

/** All asynchronous resolution completes before retaining GPU storage. */
export async function buildSlugBackend(
  renderer: WebGPURenderer,
  requests: readonly GlyphRequest[],
  options: WindfoilBuildOptions,
  signal: AbortSignal,
  companionBuilder?: {
    build(
      requests: readonly GlyphRequest[],
      signal: AbortSignal,
      appendable?: boolean | 'headroom',
    ): Promise<SdfAtlas>
    append?(
      atlas: SdfAtlas,
      requests: readonly GlyphRequest[],
      signal: AbortSignal,
    ): Promise<SdfAtlas | null>
    /** The caller's outline and drop shadow, which the companion then bakes every glyph for. */
    readonly effects?: TextEffects
    readonly headroom?: boolean
  },
): Promise<WindfoilBackend | null> {
  const headroom = companionBuilder?.headroom === true
  const sdfBelow = options.sdfBelowPx
  const effects = companionBuilder?.effects ? drawnEffects(companionBuilder.effects) : null
  const hasShapes = requests.some((request) => request.shape)
  const extended =
    !!effects ||
    hasShapes ||
    options.fallback === 'sdf-glyphs' ||
    options.compositing === 'shader' ||
    sdfBelow !== undefined
  const switchPromise = sdfBelow === undefined ? null : import('../windfoil/sizeSwitch.js')
  const extensionsPromise = extended ? import('../windfoil/requests.js') : null
  void switchPromise?.catch(() => undefined)
  void extensionsPromise?.catch(() => undefined)
  const validThresholdHint =
    sdfBelow === undefined ||
    (typeof sdfBelow === 'number' && sdfBelow >= 1e-30 && sdfBelow < 2.9e38)
  if (!validThresholdHint) {
    const sw = await abortable(switchPromise!, signal)
    sw.assertThreshold(sdfBelow)
  }
  const initPromise = !(renderer as { initialized?: boolean }).initialized ? renderer.init() : null
  const [switchModule, initialExtensions] = await abortable(
    Promise.all([
      switchPromise ?? Promise.resolve(null),
      hasShapes && extensionsPromise ? extensionsPromise : Promise.resolve(null),
      initPromise ?? Promise.resolve(undefined),
    ]),
    signal,
  )
  throwIfAborted(signal)
  switchModule?.assertThreshold(sdfBelow)
  const fallback = options.fallback === 'sdf' || options.fallback === 'sdf-glyphs'
  const backend = renderer.backend as unknown
  if (
    typeof (WebGPUBackend as unknown) === 'function'
      ? !(backend instanceof WebGPUBackend)
      : (backend as { isWebGPUBackend?: boolean } | null | undefined)?.isWebGPUBackend !== true
  ) {
    if (fallback) return null
    throw new Error(
      'DomSdf: the Slug text backend requires WebGPU; set slug.fallback to "sdf" to fall back',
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
  const needsEightVb = sdfBelow !== undefined && companionBuilder !== undefined
  if (limit < (needsEightVb ? 8 : 7) || fragStorage < 2) {
    if (fallback) return null
    throw new Error(
      limit < 7
        ? 'DomSdf: Slug requires at least seven vertex buffers'
        : limit < 8
          ? 'DomSdf: layered Slug requires eight vertex buffers'
          : 'DomSdf: Slug requires at least two fragment storage buffers',
    )
  }
  const companionAppendable =
    companionBuilder?.append &&
    !effects &&
    (sdfBelow !== undefined || options.fallback === 'sdf-glyphs')
      ? headroom
        ? ('headroom' as const)
        : true
      : undefined
  let extensions = initialExtensions
  const op = options.outlineProvider as unknown as Record<symbol, unknown>
  const registerEarlyMissing = op[Symbol.for('ultraTextEarlyMissing')] as
    | ((
        signal: AbortSignal,
        listener:
          | ((
              missing: readonly GlyphRequest[],
              plain?: readonly GlyphRequest[],
              batchSize?: number,
            ) => void)
          | null,
      ) => void)
    | undefined
  const registerSlugPrecompute = op[Symbol.for('ultraTextSlugPrecompute')] as
    ((signal: AbortSignal, target: number | null) => void) | undefined
  const early: {
    keys: ReadonlySet<string> | null
    companion: Promise<{ atlas: SdfAtlas; dispose(): void }> | null
  } = { keys: null, companion: null }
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
      (sdfBelow !== undefined || options.fallback === 'sdf-glyphs') &&
      extensionsPromise &&
      typeof registerEarlyMissing === 'function'
    ) {
      registerEarlyMissing(signal, (earlyMissing, earlyPlain, batchSize) => {
        if (signal.aborted) return
        let earlyReqs: readonly GlyphRequest[]
        if (sdfBelow !== undefined && switchModule) {
          if (!earlyPlain || batchSize !== requests.length) return
          const dummyOutline = {} as WindfoilGlyphOutline
          const dummyHeader = { monotonePieceCount: 1 } as WindfoilGlyphHeader
          const earlySwitchable = switchModule.switchableRequests(
            earlyPlain.map((request) => ({ request, outline: dummyOutline })),
            new Map(earlyPlain.map((request) => [request.key, dummyHeader])),
          )
          earlyReqs = [...earlyMissing, ...earlySwitchable]
        } else {
          if (earlyMissing.length === 0 || earlyMissing.length >= requests.length) return
          earlyReqs = earlyMissing
        }
        if (earlyReqs.length === 0) return
        early.keys = new Set(earlyReqs.map((req) => req.key))
        early.companion = abortable(extensionsPromise, signal).then((ext) =>
          ext.buildCompanion(companionBuilder, earlyReqs, signal, companionAppendable),
        )
        void early.companion.catch(() => undefined)
      })
    }
    const resolveOutlines = async (
      reqs: readonly GlyphRequest[],
      reqSignal: AbortSignal,
      precomputeSlug: boolean,
      ext: typeof extensions,
    ) => {
      if (precomputeSlug) {
        registerSlugPrecompute?.(
          reqSignal,
          options.targetPiecesPerBand ?? SLUG_TARGET_PIECES_PER_BAND,
        )
      }
      try {
        const res = resolveOutlineRequestsFast(reqs, options, reqSignal, ext)
        return res instanceof Promise ? await res : res
      } finally {
        if (typeof registerEarlyMissing === 'function' && reqSignal === signal) {
          registerEarlyMissing(reqSignal, null)
        }
        registerSlugPrecompute?.(reqSignal, null)
      }
    }
    const resolved = await resolveOutlines(
      requests,
      signal,
      options.compositing !== 'shader',
      extensions,
    )
    throwIfAborted(signal)
    extensions ??= extensionsPromise ? await abortable(extensionsPromise, signal) : null
    const { missing, nonNull, hasLayers, hasClipBox } = partitionResolvedOutlines(resolved)
    const skippedKeys =
      missing.length && !companionBuilder && options.missingGlyphs === 'skip'
        ? new Set(missing.map((item) => item.request.key))
        : null
    if (missing.length && !skippedKeys) {
      if (
        options.fallback === 'sdf' ||
        (options.fallback === 'sdf-glyphs' && missing.length === resolved.length)
      )
        return abortEarly()
      if (options.fallback !== 'sdf-glyphs' || !companionBuilder)
        throw new Error(
          `DomSdf: Slug outlineProvider returned null for ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
        )
    }
    const needsRequests = !extensions && hasClipBox
    const needsLayerNormalization = hasLayers || hasClipBox
    const [lateExtensions, initialLayerModule] =
      needsRequests || needsLayerNormalization
        ? await abortable(
            Promise.all([
              needsRequests ? import('../windfoil/requests.js') : Promise.resolve(null),
              needsLayerNormalization
                ? import('../windfoil/layerNormalization.js')
                : Promise.resolve(null),
            ]),
            signal,
          )
        : [null, null]
    extensions ??= lateExtensions
    let layerModule = initialLayerModule
    // Composite shader path (`compositing: 'shader'` or `clipBox`) uses Windfoil's layer grid
    // and `vec2` curve layout; standard & layered text use Ultra-Slug's `vec4f` dual-band layout.
    const wantsComposite = hasClipBox || (hasLayers && options.compositing === 'shader')
    const prepOpts = (s: AbortSignal) =>
      ({
        signal: s,
        vec4Curves: !wantsComposite,
        normalizeLayers: layerModule?.normalizeLayers,
        targetPiecesPerBand: options.targetPiecesPerBand,
      }) as SlugPreprocessOptions
    let prepared: ReturnType<typeof preprocessSlugGlyphsBatch>
    try {
      prepared = preprocessSlugGlyphsBatch(nonNull, prepOpts(signal))
    } catch (error) {
      if (fallback && isPackingRangeError(error)) return abortEarly()
      throw error
    }
    const switchable = companionBuilder
      ? (switchModule?.switchableRequests(resolved, prepared.glyphs) ?? [])
      : []
    // Effects bake every drawable outline for the underlay; an empty one is drawn by nothing.
    const companionReqs = effects
      ? resolved.flatMap((i) =>
          prepared.glyphs.get(i.request.key)?.monotonePieceCount ? [i.request] : [],
        )
      : switchable
    const layered =
      prepared.layered || (missing.length > 0 && !skippedKeys) || companionReqs.length > 0
    if (layered && limit < 8) {
      if (fallback) return abortEarly()
      throw new Error('DomSdf: layered Slug requires eight vertex buffers')
    }
    const needsColorPaint = (header: WindfoilGlyphHeader): boolean =>
      Boolean(
        header.layers &&
        (header.layers.some((layer) => layer.paintKind === 2) ||
          options.compositing === 'shader' ||
          header.clipBox),
      )
    let wantsColor = false
    for (const header of prepared.glyphs.values()) {
      if (needsColorPaint(header)) {
        wantsColor = true
        break
      }
    }
    const needFragStorage = wantsComposite ? 5 : wantsColor ? 4 : 2
    if (fragStorage < needFragStorage) {
      if (fallback) return abortEarly()
      throw new Error(`DomSdf: Slug requires ${needFragStorage} fragment storage buffers`)
    }
    const colorPromise = wantsColor ? import('../windfoil/color.js') : null
    void colorPromise?.catch(() => undefined)
    let companionResource: { atlas: SdfAtlas; dispose(): void } | null = null
    if ((missing.length || companionReqs.length) && companionBuilder) {
      const expectedCompanionReqs = [...missing.map((item) => item.request), ...companionReqs]
      const canReuseEarly =
        early.companion !== null &&
        early.keys !== null &&
        expectedCompanionReqs.length === early.keys.size &&
        expectedCompanionReqs.every((req) => early.keys!.has(req.key))
      if (canReuseEarly) {
        companionResource = await abortable(early.companion!, signal)
        early.companion = null
      } else {
        disposeEarlyCompanion()
        companionResource = await extensions!.buildCompanion(
          companionBuilder,
          expectedCompanionReqs,
          signal,
          companionAppendable,
        )
      }
    } else {
      disposeEarlyCompanion()
    }
    let rawCompanion: SdfAtlas | null = companionResource?.atlas ?? null
    let companion = rawCompanion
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
      if (!companion) {
        companionResource!.dispose()
        companionResource = null
        rawCompanion = null
      }
    }
    let coverage: RetainedSlugStorage | RetainedWindfoilStorage | undefined,
      colorResources: WindfoilColorResources | null = null
    try {
      const colorModule = colorPromise ? await abortable(colorPromise, signal) : null
      throwIfAborted(signal)
      const storageHeadroom = headroom
        ? { minCurveFloats: 4096, minRowUints: 512, rowAlign: 1, maxCurveFloats: 1 << 19 }
        : false
      coverage = (wantsComposite ? createRetainedWindfoilStorage : createRetainedSlugStorage)(
        renderer,
        prepared,
        storageHeadroom,
      )
      colorResources =
        colorModule?.buildWindfoilColorResources(
          renderer,
          prepared,
          { ...options, compositing: 'layers' },
          coverage,
          signal,
        ) ?? null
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
      let glyphEm = false
      const switched = (snapshot: DomLayoutSnapshot): DomLayoutSnapshot =>
        sizeSwitch?.layout(snapshot, glyphEm) ?? snapshot
      let geometryLayered = layered,
        disposed = false
      const isDisposed = (): boolean => disposed
      const retained = coverage
      return {
        kind: 'slug',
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
          return glyphs.has(key) || !!companion?.glyphs.has(key) || (skippedKeys?.has(key) ?? false)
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
        reflowGeometry(this: WindfoilBackend, geometry, snapshot, padding, trustedSameGlyphs) {
          return reflowWindfoilGlyphGeometry(
            geometry,
            snapshot,
            this,
            padding,
            glyphEm,
            trustedSameGlyphs,
          )
        },
        createGeometry(snapshot, padding, ordinals, omitUnclipped = false, omitZeroMeta = false) {
          snapshot = switched(snapshot)
          ordinals ??= companion || colorResources?.composite ? motionOrdinals(snapshot) : undefined
          geometryLayered = layered || !!ordinals || needsRunMotion(snapshot)
          if (geometryLayered && limit < 8)
            throw new Error('DomSdf: layered Slug requires eight vertex buffers')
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
            (key) => glyphs.has(key) || !!companion?.glyphs.has(key) || !!skippedKeys?.has(key),
          )
          if (missingReqs.length === 0) return true
          if (!extensions && missingReqs.some((req) => req.shape !== undefined)) {
            extensions = await abortable(import('../windfoil/requests.js'), appendSignal)
          }
          const deltaResolved = await resolveOutlines(
            missingReqs,
            appendSignal,
            !wantsComposite,
            extensions,
          )
          throwIfAborted(appendSignal)
          const {
            missing: deltaMissing,
            nonNull,
            hasLayers: deltaHasLayers,
            hasClipBox: deltaHasClipBox,
          } = partitionResolvedOutlines(deltaResolved)
          const canAppendCompanion = Boolean(companionBuilder?.append && rawCompanion && companion)
          if (deltaMissing.length > 0) {
            if (!skippedKeys && !(options.fallback === 'sdf-glyphs' && canAppendCompanion)) {
              return false
            }
          }
          if (nonNull.length === 0) {
            if (skippedKeys) {
              for (const item of deltaMissing) skippedKeys.add(item.request.key)
              return true
            }
            const patched = await companionBuilder!.append!(
              rawCompanion!,
              deltaMissing.map((item) => item.request),
              appendSignal,
            )
            if (!patched) return false
            if (appendSignal.aborted || isDisposed()) {
              if (patched.texture !== rawCompanion!.texture) patched.dispose()
              throwIfAborted(appendSignal)
              return false
            }
            rawCompanion = patched
            const companionGlyphs = companion!.glyphs as Map<string, GlyphSlot>
            for (const item of deltaMissing) {
              const slot = patched.glyphs.get(item.request.key)
              if (slot) companionGlyphs.set(item.request.key, slot)
            }
            return true
          }
          if (!layerModule && (deltaHasLayers || deltaHasClipBox)) {
            layerModule = await abortable(import('../windfoil/layerNormalization.js'), appendSignal)
            throwIfAborted(appendSignal)
          }
          let delta: ReturnType<typeof preprocessSlugGlyphsBatch>
          try {
            delta = preprocessSlugGlyphsBatch(nonNull, prepOpts(appendSignal), usedCurves, usedRows)
          } catch (error) {
            if (isPackingRangeError(error)) return false
            throw error
          }
          if (delta.layered && !prepared.layered) return false
          const deltaSwitchable =
            companionBuilder && switchModule
              ? switchModule.switchableRequests(deltaResolved, delta.glyphs)
              : []
          if (deltaSwitchable.length > 0 && (!sizeSwitch || !canAppendCompanion)) {
            return false
          }
          for (const header of delta.glyphs.values()) {
            if (needsColorPaint(header)) return false
          }
          if (
            usedCurves + delta.curves.length > retained.curveCapacityFloats ||
            usedRows + delta.rows.length > retained.rowCapacityUints
          ) {
            return false
          }
          const companionDelta =
            !skippedKeys && (deltaMissing.length > 0 || deltaSwitchable.length > 0)
              ? [...deltaMissing.map((item) => item.request), ...deltaSwitchable]
              : null
          let patchedCompanion: SdfAtlas | null = null
          if (companionDelta) {
            patchedCompanion = await companionBuilder!.append!(
              rawCompanion!,
              companionDelta,
              appendSignal,
            )
            if (!patchedCompanion) return false
          }
          if (appendSignal.aborted || isDisposed()) {
            if (patchedCompanion && patchedCompanion.texture !== rawCompanion!.texture) {
              patchedCompanion.dispose()
            }
            throwIfAborted(appendSignal)
            return false
          }
          retained.writeCurves(usedCurves, delta.curves)
          retained.writeRows(usedRows, delta.rows)
          usedCurves += delta.curves.length
          usedRows += delta.rows.length
          if (skippedKeys) {
            for (const item of deltaMissing) skippedKeys.add(item.request.key)
          }
          for (const [key, header] of delta.glyphs) {
            glyphs.set(key, header)
            if (plainGlyphs !== glyphs) plainGlyphs.set(key, header)
          }
          if (patchedCompanion) {
            rawCompanion = patchedCompanion
            const companionGlyphs = companion!.glyphs as Map<string, GlyphSlot>
            for (const item of deltaMissing) {
              const slot = patchedCompanion.glyphs.get(item.request.key)
              if (slot) companionGlyphs.set(item.request.key, slot)
            }
            if (deltaSwitchable.length > 0 && sizeSwitch) {
              const addedSwitchKeys: string[] = []
              for (const req of deltaSwitchable) {
                const slot = patchedCompanion.glyphs.get(req.key)
                if (slot && slot.color !== true) {
                  companionGlyphs.set(req.key, slot)
                  addedSwitchKeys.push(req.key)
                }
              }
              if (addedSwitchKeys.length > 0) {
                const addKeys = (sizeSwitch as { addKeys?: (keys: Iterable<string>) => void })
                  .addKeys
                if (addKeys) addKeys.call(sizeSwitch, addedSwitchKeys)
                else for (const key of addedSwitchKeys) (sizeSwitch.keys as Set<string>).add(key)
              }
            }
          }
          stats = mergePreprocessStats(stats, delta.stats, glyphs.size)
          return true
        },
        setGlyphEm(value) {
          glyphEm = value
        },
        createMaterial(materialOptions) {
          return new SlugMaterial({
            curves: retained.curves,
            rows: retained.rows,
            layered: geometryLayered,
            paintLayers: prepared.layered,
            paintFunctions: colorResources?.paintFunctions,
            ...materialOptions,
            keepGlyph: sizeSwitch?.windfoil,
          } as SlugMaterialOptions)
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
