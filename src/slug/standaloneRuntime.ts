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
import { abortable, createWindfoilStorage, throwIfAborted } from '../windfoil/storage.js'
import { preprocessSlugGlyphs } from './preprocessCore.js'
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
  ): number | null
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
  const extensions = hasShapes ? await abortable(import('../windfoil/requests.js'), signal) : null

  let resolved: {
    request: GlyphRequest
    outline: Awaited<ReturnType<WindfoilOutlineProvider>>
  }[]
  if (extensions) {
    resolved = await abortable(
      Promise.all(
        requests.map(async (request) => ({
          request,
          outline: await extensions.resolveShapeRequest(
            request,
            { outlineProvider: options.outlineProvider },
            signal,
          ),
        })),
      ),
      signal,
    )
  } else {
    const syncResolved: {
      request: GlyphRequest
      outline: Awaited<ReturnType<WindfoilOutlineProvider>>
    }[] = []
    let pending:
      | Promise<{
          request: GlyphRequest
          outline: Awaited<ReturnType<WindfoilOutlineProvider>>
        }>[]
      | null = null
    for (const request of requests) {
      const out = options.outlineProvider(request, signal)
      if (out instanceof Promise) {
        pending ??= syncResolved.map((item) => Promise.resolve(item))
        pending.push(out.then((outline) => ({ request, outline })))
      } else if (pending) {
        pending.push(Promise.resolve({ request, outline: out }))
      } else {
        syncResolved.push({ request, outline: out })
      }
    }
    resolved = pending ? await abortable(Promise.all(pending), signal) : syncResolved
  }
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
  const layerModule = needsLayerNormalization
    ? await abortable(import('../windfoil/layerNormalization.js'), signal)
    : null

  const prepared = preprocessSlugGlyphs(
    resolved.filter(
      (item): item is typeof item & { outline: NonNullable<typeof item.outline> } =>
        item.outline !== null,
    ),
    {
      signal,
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

  let coverage: ReturnType<typeof createWindfoilStorage> | undefined
  let colorResources: WindfoilColorResources | null = null
  try {
    const colorModule = colorPromise ? await abortable(colorPromise, signal) : null
    throwIfAborted(signal)
    coverage = createWindfoilStorage(renderer, prepared)
    colorResources =
      colorModule?.buildWindfoilColorResources(
        renderer,
        prepared,
        { outlineProvider: options.outlineProvider, compositing: 'layers' },
        coverage,
        signal,
      ) ?? null
    const plainGlyphs = colorResources?.plainGlyphs ?? prepared.glyphs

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
      glyphs: prepared.glyphs,
      skippedKeys,
      storageBytes: coverage.storageBytes + (colorResources?.storageBytes ?? 0),
      preprocessStats: prepared.stats,
      covers(key) {
        return prepared.glyphs.has(key) || skippedKeys.has(key)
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
      updateGeometry(geometry, snapshot, padding) {
        return updateWindfoilGlyphGeometry(geometry, withEm(snapshot), plainGlyphs, padding)
      },
      setGlyphEm(value) {
        glyphEm = value
      },
      createMaterial(materialOptions) {
        return new SlugMaterial({
          ...retained,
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
