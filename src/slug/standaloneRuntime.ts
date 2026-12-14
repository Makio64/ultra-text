import {
  WebGPUBackend,
  type InstancedBufferGeometry,
  type Side,
  type WebGPURenderer,
} from 'three/webgpu'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { needsRunMotion } from '../text/geometryUtils.js'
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
  createRetainedWindfoilStorage,
  mergePreprocessStats,
  partitionResolvedOutlines,
  resolveOutlineRequestsFast,
  throwIfAborted,
  type PartitionedOutlines,
  type RetainedWindfoilStorage,
} from '../windfoil/storage.js'
import {
  preprocessSlugGlyphsBatch,
  SLUG_TARGET_PIECES_PER_BAND,
  type SlugPreprocessOptions,
} from './preprocessCore.js'
import { SlugMaterial, type SlugMaterialOptions } from './SlugMaterial.js'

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
  reflowGeometry?(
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
    omitUnclipped?: boolean,
    omitZeroMeta?: boolean,
    capacity?: number,
  ): { geometry: InstancedBufferGeometry; maxSequence: number }
  updateGeometry(
    geometry: InstancedBufferGeometry,
    snapshot: DomLayoutSnapshot,
    motionPadding: number,
    checked?: boolean,
    omitUnclipped?: boolean,
    omitZeroMeta?: boolean,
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

const slugErr = (msg: string): never => {
  throw new Error(`DomSlug: ${msg}`)
}

const SLUG_HEADROOM = { maxCurveFloats: 1 << 19 } as const

/** @internal Sync-when-possible append hook for `DomSlug` incremental updates. */
export const APPEND_FAST = Symbol.for('ultraTextSlugAppendFast')

/** Builds a pure GPU Slug backend without any SDF companion or atlas dependency. */
export async function buildStandaloneSlugBackend(
  renderer: WebGPURenderer,
  requests: readonly GlyphRequest[],
  options: StandaloneSlugBuildOptions,
  signal: AbortSignal,
  headroom = false,
): Promise<StandaloneSlugBackend> {
  const initPromise = !(renderer as { initialized?: boolean }).initialized
    ? abortable(renderer.init(), signal)
    : null
  void initPromise?.catch(() => undefined)

  const registerSlugPrecompute = (
    options.outlineProvider as unknown as Record<symbol, unknown> | undefined
  )?.[Symbol.for('ultraTextSlugPrecompute')] as
    ((signal: AbortSignal, target: number | null) => void) | undefined
  const slugTarget = options.targetPiecesPerBand ?? SLUG_TARGET_PIECES_PER_BAND

  const resolveBatch = (
    reqs: readonly GlyphRequest[],
    reqSignal: AbortSignal,
    ext: typeof extensions,
  ) => {
    registerSlugPrecompute?.(reqSignal, slugTarget)
    let asyncWait = false
    try {
      const res = resolveOutlineRequestsFast(reqs, options, reqSignal, ext)
      if (res instanceof Promise) {
        asyncWait = true
        return res.finally(() => registerSlugPrecompute?.(reqSignal, null))
      }
      return res
    } finally {
      if (!asyncWait) registerSlugPrecompute?.(reqSignal, null)
    }
  }

  const hasShapes = requests.some((request) => request.shape !== undefined)
  const extensions = hasShapes ? await abortable(import('../windfoil/requests.js'), signal) : null
  const resolvedOrPromise = resolveBatch(requests, signal, extensions)
  const resolved =
    resolvedOrPromise instanceof Promise ? await resolvedOrPromise : resolvedOrPromise
  if (initPromise) await initPromise
  throwIfAborted(signal)
  if (!(renderer.backend instanceof WebGPUBackend)) {
    slugErr('the Slug text backend requires WebGPU')
  }
  const limits = (
    renderer.backend as unknown as {
      device?: {
        limits?: {
          maxVertexBuffers?: number
          maxStorageBuffersPerShaderStage?: number
          maxStorageBuffersInFragmentStage?: number
        }
      }
    }
  ).device?.limits
  const limit = limits?.maxVertexBuffers ?? 8
  const fragStorage = Math.min(
    limits?.maxStorageBuffersInFragmentStage ?? 8,
    limits?.maxStorageBuffersPerShaderStage ?? 8,
  )
  if (limit < 7) slugErr('Slug requires at least seven vertex buffers')
  if (fragStorage < 2) slugErr('Slug requires at least two fragment storage buffers')
  const checkLayered = (isLayered: boolean): void => {
    if (isLayered && limit < 8) slugErr('layered Slug requires eight vertex buffers')
  }
  let mutExtensions = extensions

  const missingMode = options.missingGlyphs ?? 'error'
  const checkMissing = (missing: PartitionedOutlines['missing']): void => {
    if (missing.length > 0 && missingMode === 'error') {
      slugErr(
        `null outline ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
      )
    }
  }

  const { missing, nonNull, hasLayers, hasClipBox } = partitionResolvedOutlines(resolved)
  checkMissing(missing)
  const skippedKeys = new Set<string>()
  for (const item of missing) skippedKeys.add(item.request.key)

  const needsLayerNormalization = hasLayers || hasClipBox
  let layerModule = needsLayerNormalization
    ? await abortable(import('../windfoil/layerNormalization.js'), signal)
    : null

  const wantsComposite = hasClipBox
  const runPreprocess = (
    items: PartitionedOutlines['nonNull'],
    prepSignal: AbortSignal,
    curveOff = 0,
    rowOff = 0,
  ) =>
    preprocessSlugGlyphsBatch(
      items,
      {
        signal: prepSignal,
        vec4Curves: !wantsComposite,
        normalizeLayers: layerModule?.normalizeLayers,
        targetPiecesPerBand: options.targetPiecesPerBand,
      } as SlugPreprocessOptions,
      curveOff,
      rowOff,
    )
  const prepared = runPreprocess(nonNull, signal)

  const layered = prepared.layered
  checkLayered(layered)

  let wantsColor = false
  for (const header of prepared.glyphs.values()) {
    if (header.layers?.some((layer) => layer.paintKind === 2)) {
      wantsColor = true
      break
    }
  }
  const needFrag = wantsComposite ? 5 : wantsColor ? 4 : 2
  if (fragStorage < needFrag) slugErr(`Slug requires ${needFrag} fragment storage buffers`)
  const colorPromise = wantsColor ? import('../windfoil/color.js') : null

  let coverage: RetainedWindfoilStorage | undefined
  let colorResources: WindfoilColorResources | null = null
  try {
    const colorModule = colorPromise ? await abortable(colorPromise, signal) : null
    throwIfAborted(signal)
    coverage = createRetainedWindfoilStorage(renderer, prepared, headroom ? SLUG_HEADROOM : false)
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
    const covers = (key: string): boolean => glyphs.has(key) || skippedKeys.has(key)
    const retained = coverage
    const appendSync = (
      nextRequests: readonly GlyphRequest[],
      appendSignal: AbortSignal,
    ): boolean | Promise<boolean> => {
      if (disposed) return false
      const missingReqs = collectMissingRequests(nextRequests, covers)
      if (missingReqs.length === 0) return true
      const finishResolved = (
        deltaResolved: Awaited<ReturnType<typeof resolveBatch>>,
      ): boolean | Promise<boolean> => {
        throwIfAborted(appendSignal)
        const {
          missing: deltaMissing,
          nonNull,
          hasLayers: deltaHasLayers,
          hasClipBox: deltaHasClipBox,
        } = partitionResolvedOutlines(deltaResolved)
        checkMissing(deltaMissing)
        if (nonNull.length === 0) {
          if (disposed) return false
          for (const item of deltaMissing) skippedKeys.add(item.request.key)
          return true
        }
        const writeDelta = (): boolean => {
          throwIfAborted(appendSignal)
          if (disposed) return false
          let delta: ReturnType<typeof preprocessSlugGlyphsBatch>
          try {
            delta = runPreprocess(nonNull, appendSignal, usedCurves, usedRows)
          } catch (error) {
            if (error instanceof RangeError && /1[78]-bit/.test(error.message)) return false
            throw error
          }
          if (delta.layered && !layered) return false
          for (const header of delta.glyphs.values()) {
            if (
              header.layers &&
              (header.layers.some((layer) => layer.paintKind === 2) || !!header.clipBox)
            ) {
              return false
            }
          }
          if (
            !retained.grow?.(
              usedCurves + delta.curves.length,
              usedRows + delta.rows.length,
              usedCurves,
              usedRows,
              SLUG_HEADROOM,
            )
          ) {
            return false
          }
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
        }
        if (!layerModule && (deltaHasLayers || deltaHasClipBox)) {
          return abortable(import('../windfoil/layerNormalization.js'), appendSignal).then(
            (mod) => {
              layerModule = mod
              return writeDelta()
            },
          )
        }
        return writeDelta()
      }
      if (!mutExtensions && missingReqs.some((req) => req.shape !== undefined)) {
        return (async () => {
          mutExtensions = await abortable(import('../windfoil/requests.js'), appendSignal)
          return finishResolved(await resolveBatch(missingReqs, appendSignal, mutExtensions))
        })()
      }
      const res = resolveBatch(missingReqs, appendSignal, mutExtensions)
      return res instanceof Promise ? res.then(finishResolved) : finishResolved(res)
    }
    const backend: StandaloneSlugBackend & {
      [APPEND_FAST]?: (
        nextRequests: readonly GlyphRequest[],
        appendSignal: AbortSignal,
      ) => boolean | Promise<boolean>
    } = {
      kind: 'slug',
      layered,
      glyphs,
      skippedKeys,
      get storageBytes() {
        return retained.storageBytes + (colorResources?.storageBytes ?? 0)
      },
      get preprocessStats() {
        return stats
      },
      covers,
      analyticCovers(key) {
        return !!plainGlyphs.get(key)?.monotonePieceCount
      },
      contentFits(geometry, snapshot, omitUnclipped, omitZeroMeta) {
        return analyticGeometryFits(geometry, snapshot, plainGlyphs, glyphEm, {
          omitUnclipped,
          omitZeroMeta,
        })
      },
      reflowGeometry(this: StandaloneSlugBackend, geometry, snapshot, padding, trustedSameGlyphs) {
        return reflowWindfoilGlyphGeometry(
          geometry,
          snapshot,
          this,
          padding,
          glyphEm,
          trustedSameGlyphs,
        )
      },
      createGeometry(snapshot, padding, omitUnclipped, omitZeroMeta, capacity) {
        geometryLayered = layered || needsRunMotion(snapshot)
        checkLayered(geometryLayered)
        return createAnalyticGeometry(
          snapshot,
          plainGlyphs,
          padding,
          geometryLayered,
          undefined,
          glyphEm,
          { omitUnclipped, omitZeroMeta, capacity },
        )
      },
      updateGeometry(geometry, snapshot, padding, checked, omitUnclipped, omitZeroMeta) {
        return updateAnalyticGeometry(
          geometry,
          snapshot,
          plainGlyphs,
          padding,
          undefined,
          Boolean(checked),
          glyphEm,
          { omitUnclipped, omitZeroMeta },
        )
      },
      async append(nextRequests, appendSignal) {
        return appendSync(nextRequests, appendSignal)
      },
      [APPEND_FAST]: appendSync,
      setGlyphEm(value) {
        glyphEm = value
      },
      createMaterial(materialOptions) {
        return new SlugMaterial({
          curves: retained.curves,
          rows: retained.rows,
          layered: geometryLayered,
          paintFunctions: colorResources?.paintFunctions,
          ...materialOptions,
        } as SlugMaterialOptions)
      },
      dispose() {
        if (disposed) return
        disposed = true
        try {
          retained.dispose()
        } finally {
          colorResources?.dispose()
        }
      },
    }
    return backend
  } catch (error) {
    try {
      coverage?.dispose()
    } finally {
      colorResources?.dispose()
    }
    throw error
  }
}
