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
  SdfMotionOptions,
  TextFill,
  TextToneOptions,
  TextVertex,
  WindfoilOutlineProvider,
} from '../types.js'
import type { WindfoilColorResources } from '../windfoil/color.js'
import {
  createWindfoilGlyphGeometry,
  updateWindfoilGlyphGeometry,
  windfoilContentFits,
} from '../windfoil/geometry.js'
import type { WindfoilGlyphHeader, WindfoilPreprocessStats } from '../windfoil/preprocessCore.js'
import type { WindfoilStorage } from '../windfoil/WindfoilMaterial.js'
import {
  abortable,
  collectMissingRequests,
  createRetainedSlugStorage,
  createRetainedWindfoilStorage,
  mergePreprocessStats,
  resolveOutlineRequests,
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
  await abortable(renderer.init(), signal)
  throwIfAborted(signal)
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
  const resolved = await resolveOutlineRequests(requests, options, signal, extensions)
  throwIfAborted(signal)

  const missing = resolved.filter((item) => item.outline === null)
  const missingMode = options.missingGlyphs ?? 'error'
  if (missing.length > 0 && missingMode === 'error') {
    throw new Error(
      `DomSlug: outlineProvider returned null for ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
    )
  }
  const skippedKeys = new Set(missing.map((item) => item.request.key))

  const needsLayerNormalization = resolved.some(
    (item) => item.outline?.layers !== undefined || item.outline?.clipBox !== undefined,
  )
  let layerModule = needsLayerNormalization
    ? await abortable(import('../windfoil/layerNormalization.js'), signal)
    : null

  const wantsComposite = resolved.some((item) => item.outline?.clipBox !== undefined)
  const prepared = preprocessSlugGlyphsBatch(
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

  const layered = prepared.layered
  if (layered && limit < 8) {
    throw new Error('DomSlug: layered Slug requires eight vertex buffers')
  }

  const wantsColor = [...prepared.glyphs.values()].some(
    (header) => header.layers?.some((layer) => layer.paintKind === 2) ?? false,
  )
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

    let glyphEm = false
    const sized = new WeakMap<DomLayoutSnapshot, DomLayoutSnapshot>()
    const withEm = (snapshot: DomLayoutSnapshot): DomLayoutSnapshot => {
      if (!glyphEm) return snapshot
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
        return windfoilContentFits(geometry, withEm(snapshot), plainGlyphs)
      },
      createGeometry(snapshot, padding) {
        const layout = withEm(snapshot)
        geometryLayered = layered || layout.glyphs.some((glyph) => !!glyph.motionOrigin)
        if (geometryLayered && limit < 8) {
          throw new Error('DomSlug: layered Slug requires eight vertex buffers')
        }
        return createWindfoilGlyphGeometry(layout, plainGlyphs, padding, geometryLayered)
      },
      updateGeometry(geometry, snapshot, padding, checked = false) {
        return updateWindfoilGlyphGeometry(
          geometry,
          withEm(snapshot),
          plainGlyphs,
          padding,
          undefined,
          checked,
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
        const deltaResolved = await resolveOutlineRequests(
          missingReqs,
          options,
          appendSignal,
          extensions,
        )
        throwIfAborted(appendSignal)
        const deltaMissing = deltaResolved.filter((item) => item.outline === null)
        if (deltaMissing.length > 0 && missingMode === 'error') {
          throw new Error(
            `DomSlug: outlineProvider returned null for ${JSON.stringify(deltaMissing[0]!.request.character)} in ${deltaMissing[0]!.request.font.family}`,
          )
        }
        const nonNull = deltaResolved.filter(
          (item): item is typeof item & { outline: NonNullable<typeof item.outline> } =>
            item.outline !== null,
        )
        if (nonNull.length === 0) {
          for (const item of deltaMissing) skippedKeys.add(item.request.key)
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
