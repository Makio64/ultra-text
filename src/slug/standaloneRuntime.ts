import {
  WebGPUBackend,
  type InstancedBufferGeometry,
  type Side,
  type WebGPURenderer,
} from 'three/webgpu'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { isDomSnapshot, needsRunMotion } from '../text/geometryUtils.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  GlyphRequest,
  SdfMotionOptions,
  TextFill,
  TextToneOptions,
  TextVertex,
  WindfoilOutlineProvider,
} from '../types.js'
import type { WindfoilColorResources } from '../windfoil/color.js'
import {
  createAnalyticGeometry,
  reflowWindfoilGlyphGeometry,
  updateAnalyticGeometry,
  analyticGeometryFits,
} from '../windfoil/geometry.js'
import type { WindfoilGlyphHeader, WindfoilPreprocessStats } from '../windfoil/preprocessCore.js'
import {
  abortable,
  collectMissingRequests,
  createRetainedSlugStorage,
  createRetainedWindfoilStorage,
  mergePreprocessStats,
  partitionResolvedOutlines,
  resolveOutlineRequestsFast,
  throwIfAborted,
  type RetainedSlugStorage,
  type RetainedWindfoilStorage,
} from '../windfoil/storage.js'
import { preprocessSlugGlyphsBatch } from './preprocessCore.js'
import { SlugMaterial } from './SlugMaterial.js'

export interface StandaloneSlugBuildOptions {
  readonly outlineProvider: WindfoilOutlineProvider
  readonly missingGlyphs?: 'skip' | 'error'
  readonly targetPiecesPerBand?: number
}

export interface StandaloneSlugBackend {
  readonly kind: 'slug'
  readonly layered: boolean
  readonly glyphs: ReadonlyMap<string, WindfoilGlyphHeader>
  readonly skippedKeys: ReadonlySet<string>
  readonly storageBytes: number
  readonly preprocessStats: WindfoilPreprocessStats
  covers(key: string): boolean
  analyticCovers(key: string): boolean
  /** @internal Rewrites geometry owned by DomSlug after a width-only change. */
  reflowGeometry(
    geometry: InstancedBufferGeometry,
    snapshot: DomLayoutSnapshot,
    padding: number,
  ): number | null
  contentFits(geometry: InstancedBufferGeometry, snapshot: DomLayoutSnapshot): boolean
  createGeometry(
    snapshot: DomLayoutSnapshot,
    motionPadding: number,
  ): { geometry: InstancedBufferGeometry; maxSequence: number }
  updateGeometry(
    geometry: InstancedBufferGeometry,
    snapshot: DomLayoutSnapshot,
    motionPadding: number,
    checked?: boolean,
  ): number | null
  append?(requests: readonly GlyphRequest[], signal: AbortSignal): Promise<boolean>
  setGlyphEm(value: boolean): void
  createMaterial(options: {
    readonly fill?: TextFill
    readonly vertex?: TextVertex
    readonly shadowCutoff?: number
    readonly side?: Side
    readonly motion: SdfMotionOptions | false
    readonly maxSequence: number
    readonly tone?: TextToneOptions | ResolvedTextTone | false
  }): GlyphTextMaterial
  dispose(): void
}

/** Builds a pure GPU Slug backend without any SDF companion or atlas dependency. */
export async function buildStandaloneSlugBackend(
  renderer: WebGPURenderer,
  requests: readonly GlyphRequest[],
  options: StandaloneSlugBuildOptions,
  signal: AbortSignal,
  headroom = false,
): Promise<StandaloneSlugBackend> {
  if (!(renderer as { initialized?: boolean }).initialized) {
    await abortable(renderer.init(), signal)
    throwIfAborted(signal)
  }
  if (!(renderer.backend instanceof WebGPUBackend)) {
    throw new Error('DomSlug: the Slug text backend requires WebGPU')
  }
  const limit =
    (renderer.backend as unknown as { device?: { limits: { maxVertexBuffers: number } } }).device
      ?.limits.maxVertexBuffers ?? 8
  if (limit < 7) {
    throw new Error('DomSlug: Slug requires at least seven vertex buffers')
  }

  const hasShapes = requests.some((request) => request.shape !== undefined)
  let extensions = hasShapes ? await abortable(import('../windfoil/requests.js'), signal) : null
  const resolvedOrPromise = resolveOutlineRequestsFast(requests, options, signal, extensions)
  const resolved =
    resolvedOrPromise instanceof Promise ? await resolvedOrPromise : resolvedOrPromise
  throwIfAborted(signal)

  const { missing, nonNull, hasLayers, hasClipBox } = partitionResolvedOutlines(resolved)
  const missingMode = options.missingGlyphs ?? 'error'
  if (missing.length > 0 && missingMode === 'error') {
    throw new Error(
      `DomSlug: outlineProvider returned null for ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
    )
  }
  const skippedKeys = new Set<string>()
  for (const item of missing) skippedKeys.add(item.request.key)

  const needsLayerNormalization = hasLayers || hasClipBox
  let layerModule = needsLayerNormalization
    ? await abortable(import('../windfoil/layerNormalization.js'), signal)
    : null

  const wantsComposite = hasClipBox
  const prepared = preprocessSlugGlyphsBatch(nonNull, {
    signal,
    vec4Curves: !wantsComposite,
    ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
    ...(options.targetPiecesPerBand === undefined
      ? {}
      : { targetPiecesPerBand: options.targetPiecesPerBand }),
  })

  const layered = prepared.layered
  if (layered && limit < 8) {
    throw new Error('DomSlug: layered Slug requires eight vertex buffers')
  }

  let wantsColor = false
  for (const header of prepared.glyphs.values()) {
    if (header.layers?.some((layer) => layer.paintKind === 2)) {
      wantsColor = true
      break
    }
  }
  const colorPromise = wantsColor ? import('../windfoil/color.js') : null

  let coverage: RetainedSlugStorage | RetainedWindfoilStorage | undefined
  let colorResources: WindfoilColorResources | null = null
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
        { outlineProvider: options.outlineProvider, compositing: 'layers' },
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

    let glyphEm = false

    let geometryLayered = layered
    let disposed = false
    const retained = coverage
    return {
      kind: 'slug',
      layered,
      glyphs,
      skippedKeys,
      storageBytes: coverage.storageBytes + (colorResources?.storageBytes ?? 0),
      get preprocessStats() {
        return stats
      },
      covers(key) {
        return glyphs.has(key) || skippedKeys.has(key)
      },
      analyticCovers(key) {
        return !!plainGlyphs.get(key)?.monotonePieceCount
      },
      contentFits(geometry, snapshot) {
        if (!geometryLayered && !glyphEm && isDomSnapshot(snapshot) && !needsRunMotion(snapshot)) {
          const count = geometry.instanceCount
          const attrs = geometry.attributes
          if (
            snapshot.glyphs.length === count &&
            attrs['windfoilLayer'] === undefined &&
            attrs['sdfMeta']?.itemSize === 2 &&
            attrs['sdfRect']?.count === count &&
            attrs['sdfClip']?.count === count &&
            attrs['sdfColor']?.count === count &&
            attrs['sdfMeta'].count === count &&
            attrs['windfoilBounds']?.count === count &&
            attrs['windfoilBand']?.count === count
          ) {
            let allPlainSingle = true
            for (const req of snapshot.requests) {
              const header = plainGlyphs.get(req.key)
              if (!header?.monotonePieceCount || (header.layers?.length ?? 1) > 1) {
                allPlainSingle = false
                break
              }
            }
            if (allPlainSingle) return true
          }
        }
        return analyticGeometryFits(geometry, snapshot, plainGlyphs, glyphEm)
      },
      reflowGeometry(this: StandaloneSlugBackend, geometry, snapshot, padding) {
        return reflowWindfoilGlyphGeometry(geometry, snapshot, this, padding, glyphEm)
      },
      createGeometry(snapshot, padding) {
        geometryLayered = layered || needsRunMotion(snapshot)
        if (geometryLayered && limit < 8) {
          throw new Error('DomSlug: layered Slug requires eight vertex buffers')
        }
        return createAnalyticGeometry(
          snapshot,
          plainGlyphs,
          padding,
          geometryLayered,
          undefined,
          glyphEm,
        )
      },
      updateGeometry(geometry, snapshot, padding, checked = false) {
        return updateAnalyticGeometry(
          geometry,
          snapshot,
          plainGlyphs,
          padding,
          undefined,
          checked,
          glyphEm,
        )
      },
      async append(nextRequests, appendSignal) {
        if (disposed) return false
        const missingReqs = collectMissingRequests(
          nextRequests,
          (key) => glyphs.has(key) || skippedKeys.has(key),
        )
        if (missingReqs.length === 0) return true
        if (!extensions && missingReqs.some((req) => req.shape !== undefined)) {
          extensions = await abortable(import('../windfoil/requests.js'), appendSignal)
        }
        const deltaOrPromise = resolveOutlineRequestsFast(
          missingReqs,
          options,
          appendSignal,
          extensions,
        )
        const deltaResolved =
          deltaOrPromise instanceof Promise ? await deltaOrPromise : deltaOrPromise
        throwIfAborted(appendSignal)
        const {
          missing: deltaMissing,
          nonNull,
          hasLayers: deltaHasLayers,
          hasClipBox: deltaHasClipBox,
        } = partitionResolvedOutlines(deltaResolved)
        if (deltaMissing.length > 0 && missingMode === 'error') {
          throw new Error(
            `DomSlug: outlineProvider returned null for ${JSON.stringify(deltaMissing[0]!.request.character)} in ${deltaMissing[0]!.request.font.family}`,
          )
        }
        if (nonNull.length === 0) {
          for (const item of deltaMissing) skippedKeys.add(item.request.key)
          return true
        }
        if (!layerModule && (deltaHasLayers || deltaHasClipBox)) {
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
        for (const header of delta.glyphs.values()) {
          if (
            (header.layers?.some((layer) => layer.paintKind === 2) ?? false) ||
            (header.layers && !!header.clipBox)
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
        for (const item of deltaMissing) skippedKeys.add(item.request.key)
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
        })
      },
      dispose() {
        if (disposed) return
        disposed = true
        retained.dispose()
        colorResources?.dispose()
      },
    }
  } catch (error) {
    coverage?.dispose()
    colorResources?.dispose()
    throw error
  }
}
