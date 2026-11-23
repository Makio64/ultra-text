import { WebGPUBackend, type WebGPURenderer } from 'three/webgpu'
import type { DomLayoutSnapshot, GlyphRequest, SdfAtlas } from '../types.js'
import type { WindfoilColorResources } from '../windfoil/color.js'
import {
  createWindfoilGlyphGeometry,
  updateWindfoilGlyphGeometry,
  windfoilContentFits,
} from '../windfoil/geometry.js'
import type { WindfoilBackend, WindfoilBuildOptions } from '../windfoil/runtime.js'
import type { WindfoilStorage } from '../windfoil/WindfoilMaterial.js'
import {
  abortable,
  collectMissingRequests,
  createRetainedSlugStorage,
  createRetainedWindfoilStorage,
  drawnEffects,
  mergePreprocessStats,
  resolveOutlineRequests,
  throwIfAborted,
  type RetainedSlugStorage,
  type RetainedWindfoilStorage,
  type TextEffects,
} from '../windfoil/storage.js'
import type { WindfoilGlyphHeader } from '../windfoil/preprocessCore.js'
import { preprocessSlugGlyphsBatch } from './preprocessCore.js'
import { SlugMaterial } from './SlugMaterial.js'

/** All asynchronous resolution completes before retaining GPU storage. */
export async function buildSlugBackend(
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
    sdfBelow === undefined ? null : await abortable(import('../windfoil/sizeSwitch.js'), signal)
  switchModule?.assertThreshold(sdfBelow)
  await abortable(renderer.init(), signal)
  throwIfAborted(signal)
  const fallback = options.fallback === 'sdf' || options.fallback === 'sdf-glyphs'
  if (!(renderer.backend instanceof WebGPUBackend)) {
    if (fallback) return null
    throw new Error(
      'DomSdf: the Slug text backend requires WebGPU; set slug.fallback to "sdf" to fall back',
    )
  }
  const limit =
    (renderer.backend as unknown as { device?: { limits: { maxVertexBuffers: number } } }).device
      ?.limits.maxVertexBuffers ?? 8
  if (limit < 7) {
    if (fallback) return null
    throw new Error('DomSdf: Slug requires at least seven vertex buffers')
  }
  const effects = companionBuilder?.effects ? drawnEffects(companionBuilder.effects) : null
  const extended =
    !!effects ||
    requests.some((request) => request.shape) ||
    options.fallback === 'sdf-glyphs' ||
    options.compositing === 'shader' ||
    sdfBelow !== undefined
  let extensions = extended ? await abortable(import('../windfoil/requests.js'), signal) : null
  const resolved = await resolveOutlineRequests(requests, options, signal, extensions)
  throwIfAborted(signal)
  const missing = resolved.filter((item) => item.outline === null)
  const skippedKeys =
    missing.length && !companionBuilder && options.missingGlyphs === 'skip'
      ? new Set(missing.map((item) => item.request.key))
      : null
  if (missing.length && !skippedKeys) {
    if (
      options.fallback === 'sdf' ||
      (options.fallback === 'sdf-glyphs' && missing.length === resolved.length)
    )
      return null
    if (options.fallback !== 'sdf-glyphs' || !companionBuilder)
      throw new Error(
        `DomSdf: Slug outlineProvider returned null for ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
      )
  }
  const needsRequests = !extensions && resolved.some((item) => item.outline?.clipBox)
  const needsLayerNormalization = resolved.some(
    (item) => item.outline?.layers !== undefined || item.outline?.clipBox !== undefined,
  )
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
  const wantsComposite = resolved.some(
    (item) =>
      item.outline !== null &&
      (item.outline.clipBox !== undefined ||
        (item.outline.layers !== undefined && options.compositing === 'shader')),
  )
  let prepared: ReturnType<typeof preprocessSlugGlyphsBatch>
  try {
    prepared = preprocessSlugGlyphsBatch(
      resolved.filter(
        (item): item is typeof item & { outline: NonNullable<typeof item.outline> } =>
          item.outline !== null,
      ),
      {
        signal,
        vec4Curves: !wantsComposite,
        ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
        ...(options.targetPiecesPerBand === undefined
          ? {}
          : { targetPiecesPerBand: options.targetPiecesPerBand }),
      },
    )
  } catch (error) {
    if (
      error instanceof RangeError &&
      fallback &&
      (error.message.includes('17-bit') || error.message.includes('18-bit'))
    )
      return null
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
    if (fallback) return null
    throw new Error('DomSdf: layered Slug requires eight vertex buffers')
  }
  const wantsColor = [...prepared.glyphs.values()].some(
    (header) =>
      (header.layers?.some((layer) => layer.paintKind === 2) ?? false) ||
      (header.layers && (options.compositing === 'shader' || !!header.clipBox)),
  )
  const colorPromise = wantsColor ? import('../windfoil/color.js') : null
  const companionResource =
    (missing.length || companionReqs.length) && companionBuilder
      ? await extensions!.buildCompanion(
          companionBuilder,
          [...missing.map((item) => item.request), ...companionReqs],
          signal,
        )
      : null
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
  let coverage: RetainedSlugStorage | RetainedWindfoilStorage | undefined,
    colorResources: WindfoilColorResources | null = null
  try {
    const colorModule = colorPromise ? await abortable(colorPromise, signal) : null
    throwIfAborted(signal)
    const storageHeadroom = headroom
      ? { minCurveFloats: 4096, minRowUints: 512, rowAlign: 1, maxCurveFloats: 1 << 19 }
      : false
    coverage = wantsComposite
      ? createRetainedWindfoilStorage(renderer, prepared, storageHeadroom)
      : createRetainedSlugStorage(renderer, prepared, storageHeadroom)
    colorResources =
      colorModule?.buildWindfoilColorResources(
        renderer,
        prepared,
        { ...options, compositing: 'layers' },
        coverage as WindfoilStorage,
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
    const sized = new WeakMap<DomLayoutSnapshot, DomLayoutSnapshot>()
    const withEm = (snapshot: DomLayoutSnapshot): DomLayoutSnapshot => {
      let layout = sized.get(snapshot)
      if (!layout) {
        layout = {
          ...snapshot,
          sizeSwitched: true,
          glyphs: snapshot.glyphs.map((glyph) => ({
            ...glyph,
            switchEm: glyph.shapeGroup === undefined ? -glyph.fontSize : 0,
          })),
        }
        sized.set(snapshot, layout)
      }
      return layout
    }
    const switched = (snapshot: DomLayoutSnapshot): DomLayoutSnapshot => {
      const layout = glyphEm ? withEm(snapshot) : snapshot
      return sizeSwitch?.layout(layout) ?? layout
    }
    let geometryLayered = layered,
      disposed = false
    const retained = coverage
    return {
      kind: 'slug',
      layered,
      companion,
      effects,
      color: colorResources?.composite ?? null,
      sizeSwitch,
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
      contentFits(geometry, snapshot) {
        return windfoilContentFits(geometry, switched(snapshot), plainGlyphs)
      },
      createGeometry(snapshot, padding, ordinals) {
        snapshot = switched(snapshot)
        ordinals ??= companion || colorResources?.composite ? motionOrdinals(snapshot) : undefined
        geometryLayered =
          layered || !!ordinals || snapshot.glyphs.some((glyph) => !!glyph.motionOrigin)
        if (geometryLayered && limit < 8)
          throw new Error('DomSdf: layered Slug requires eight vertex buffers')
        return createWindfoilGlyphGeometry(
          snapshot,
          plainGlyphs,
          padding,
          geometryLayered,
          ordinals,
        )
      },
      updateGeometry(geometry, snapshot, padding, ordinals, checked = false) {
        snapshot = switched(snapshot)
        ordinals ??= companion || colorResources?.composite ? motionOrdinals(snapshot) : undefined
        return updateWindfoilGlyphGeometry(
          geometry,
          snapshot,
          plainGlyphs,
          padding,
          ordinals,
          checked,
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
        const deltaResolved = await resolveOutlineRequests(
          missingReqs,
          options,
          appendSignal,
          extensions,
        )
        throwIfAborted(appendSignal)
        const deltaMissing = deltaResolved.filter((item) => item.outline === null)
        if (deltaMissing.length > 0) {
          if (!skippedKeys || companionBuilder) return false
        }
        const nonNull = deltaResolved.filter(
          (item): item is typeof item & { outline: NonNullable<typeof item.outline> } =>
            item.outline !== null,
        )
        if (nonNull.length === 0) {
          for (const item of deltaMissing) skippedKeys?.add(item.request.key)
          return true
        }
        if (
          !layerModule &&
          nonNull.some(
            (item) => item.outline.layers !== undefined || item.outline.clipBox !== undefined,
          )
        ) {
          layerModule = await abortable(import('../windfoil/layerNormalization.js'), appendSignal)
          throwIfAborted(appendSignal)
        }
        let delta: ReturnType<typeof preprocessSlugGlyphsBatch>
        try {
          delta = preprocessSlugGlyphsBatch(
            nonNull,
            {
              signal: appendSignal,
              vec4Curves: !wantsComposite,
              ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
              ...(options.targetPiecesPerBand === undefined
                ? {}
                : { targetPiecesPerBand: options.targetPiecesPerBand }),
            },
            usedCurves,
            usedRows,
          )
        } catch (error) {
          if (
            error instanceof RangeError &&
            (error.message.includes('17-bit') || error.message.includes('18-bit'))
          )
            return false
          throw error
        }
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
        retained.writeCurves(usedCurves, delta.curves)
        retained.writeRows(usedRows, delta.rows)
        usedCurves += delta.curves.length
        usedRows += delta.rows.length
        for (const item of deltaMissing) skippedKeys?.add(item.request.key)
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
        return new SlugMaterial({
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
        retained.dispose()
        colorResources?.dispose()
        companionResource?.dispose()
      },
    }
  } catch (error) {
    coverage?.dispose()
    colorResources?.dispose()
    companionResource?.dispose()
    throw error
  }
}
