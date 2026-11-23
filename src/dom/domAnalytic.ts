import { Group, Mesh, type InstancedBufferGeometry, type WebGPURenderer } from 'three/webgpu'

import type { createExtraTextParts } from '../windfoil/mixed.js'
import type { WindfoilBackend, WindfoilBuildOptions } from '../windfoil/runtime.js'
import type { TracedOutlines } from '../windfoil/tracedOutlines.js'
import type * as SlugRuntime from '../slug/runtime.js'
import type * as WindfoilRuntime from '../windfoil/runtime.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { RasterizeOptions } from '../atlas/rasterize.js'
import { isAnimatedMotion, type GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { hasDecorations } from '../text/geometryUtils.js'
import type { ReflowState } from '../text/reflow.js'
import type * as ReflowModule from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  SdfAtlas,
  SdfMotionOptions,
  WindfoilOptions,
} from '../types.js'
import type * as DomExtrasModule from './domExtras.js'
import type { ContentExtrasController, StagedExtras } from './domExtras.js'

export interface AnalyticRetainedResult {
  readonly retained: WindfoilBackend | null
  readonly traced: TracedOutlines | null
}

export interface AnalyticBuildCallbacks {
  readonly preloadBackend: Promise<typeof SlugRuntime | typeof WindfoilRuntime | null> | null
  readonly preloadTraced: Promise<typeof TracedOutlinesModule | null> | null
  readonly loadTraced: () => Promise<typeof TracedOutlinesModule>
  readonly buildAtlas: (
    requests: DomLayoutSnapshot['requests'],
    signal: AbortSignal,
    appendable?: RasterizeOptions['appendable'],
  ) => Promise<SdfAtlas>
}

export async function buildDomAnalyticBackend(
  renderer: WebGPURenderer,
  doc: Document,
  snapshot: DomLayoutSnapshot,
  opts: DomSdfOptions,
  backendKind: 'windfoil' | 'slug',
  analytic: WindfoilOptions,
  headroom: boolean,
  existingTraced: TracedOutlines | null,
  resetAtlas: boolean,
  signal: AbortSignal,
  throwIfAborted: (s: AbortSignal) => void,
  callbacks: AnalyticBuildCallbacks,
): Promise<AnalyticRetainedResult> {
  const outlineProvider: unknown = analytic.outlineProvider
  if (outlineProvider !== undefined && typeof outlineProvider !== 'function') {
    throw new TypeError(
      `DomSdf: textBackend "${backendKind}" requires ${backendKind}.outlineProvider`,
    )
  }
  let traced = existingTraced
  let resolved: WindfoilBuildOptions
  if (analytic.outlineProvider) {
    resolved = { ...analytic, outlineProvider: analytic.outlineProvider }
  } else {
    if (!traced) {
      const { createTracedOutlineProvider } =
        (await callbacks.preloadTraced) ?? (await callbacks.loadTraced())
      throwIfAborted(signal)
      traced ??= createTracedOutlineProvider(
        doc,
        opts.colorGlyphs === undefined ? {} : { colorGlyphs: opts.colorGlyphs },
      )
    } else if (resetAtlas) {
      traced.clear()
    }
    resolved = {
      ...analytic,
      fallback: analytic.fallback ?? 'sdf-glyphs',
      outlineProvider: traced.provider,
    }
  }
  const build =
    backendKind === 'slug'
      ? (
          ((await callbacks.preloadBackend) as typeof SlugRuntime | null) ??
          (await import('../slug/runtime.js'))
        ).buildSlugBackend
      : (
          ((await callbacks.preloadBackend) as typeof WindfoilRuntime | null) ??
          (await import('../windfoil/runtime.js'))
        ).buildWindfoilBackend
  const retained = await build(renderer, snapshot.requests, resolved, signal, {
    build: callbacks.buildAtlas,
    effects: opts,
    headroom,
  })
  return { retained, traced }
}

export function loadMixedExtras(): Promise<{ createExtraTextParts: typeof createExtraTextParts }> {
  return import('../windfoil/mixed.js')
}

export interface AnalyticContentBundle {
  readonly g: Group
  readonly m: GlyphTextMaterial
  readonly tg: InstancedBufferGeometry
  readonly a: boolean
  sm(change: SdfMotionOptions, live: SdfMotionOptions): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: WindfoilBackend, motion: SdfMotionOptions): void
  rg(geometry: InstancedBufferGeometry): void
  u(
    snapshot: DomLayoutSnapshot,
    backend: WindfoilBackend,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
  ): boolean
  d(): void
}

const maxSeq = (s: DomLayoutSnapshot): number =>
  s.glyphs.reduce((max, glyph) => Math.max(max, glyph.sequence), 0)

export function createAnalyticContent(
  snapshot: DomLayoutSnapshot,
  backend: WindfoilBackend,
  options: DomSdfOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  makeExtraParts?: typeof createExtraTextParts,
  extrasMod?: typeof DomExtrasModule | null,
): AnalyticContentBundle {
  const materialOptions = { ...options, tone: tone ?? (false as const) }
  const group = new Group()
  group.name = 'ultra-text generated DOM content'
  group.matrixAutoUpdate = false
  group.updateMatrix()

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  const materialMotion = (live: SdfMotionOptions): SdfMotionOptions | false =>
    animated ? live : false
  const { geometry: glyphGeometry, maxSequence } = backend.createGeometry(snapshot, strength)
  const hasExtras = !!(backend.companion ?? backend.color)
  const usesColor = (layout: DomLayoutSnapshot): boolean =>
    !!backend.companion?.colorLayer &&
    (options.colorGlyphs !== 'none' || layout.requests.some((request) => request.shape?.bitmap))
  const colorEnabled = usesColor(snapshot)
  const globalSequence = hasExtras ? maxSeq(snapshot) : maxSequence
  let textMaterial: GlyphTextMaterial
  try {
    textMaterial = backend.createMaterial({
      ...materialOptions,
      maxSequence: hasExtras ? globalSequence : maxSequence,
      motion: materialMotion(motion),
    })
  } catch (error) {
    glyphGeometry.dispose()
    throw error
  }
  let extras: ReturnType<typeof createExtraTextParts> | undefined
  try {
    if (hasExtras)
      extras = makeExtraParts!(snapshot, backend, materialOptions, materialMotion(motion), strength)
  } catch (error) {
    glyphGeometry.dispose()
    textMaterial.dispose()
    throw error
  }
  const text = new Mesh(glyphGeometry, textMaterial)
  text.name = 'ultra-text text'
  text.castShadow = options.castShadow !== false
  text.frustumCulled = false
  text.renderOrder = 2
  text.matrixAutoUpdate = false
  text.updateMatrix()
  group.add(text)

  const ownedMeshes: Mesh[] = [text]
  const disposeMeshes = (): void => {
    for (const mesh of ownedMeshes) {
      mesh.geometry.dispose()
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material])
        material.dispose()
    }
    ownedMeshes.length = 0
    group.clear()
  }
  try {
    if (extras) {
      for (const mesh of extras.meshes) {
        group.add(mesh)
        ownedMeshes.push(mesh)
      }
      extras.mergeRects(snapshot, text.geometry)
    }
  } catch (error) {
    disposeMeshes()
    throw error
  }
  const glyphDrawable = (retained: WindfoilBackend, key: string): boolean =>
    (retained.glyphs.get(key)?.monotonePieceCount ?? 0) > 0 || !!retained.companion?.glyphs.has(key)
  let ce: ContentExtrasController | null = null
  try {
    if (extrasMod) {
      ce = extrasMod.createContentExtras(
        snapshot,
        text.geometry,
        group,
        ownedMeshes,
        options,
        () => animated,
        motion,
        textMaterial.maxSequence.value,
        (key) => glyphDrawable(backend, key),
      )
    }
  } catch (error) {
    disposeMeshes()
    throw error
  }

  const swapGeometry = (mesh: Mesh, geometry: InstancedBufferGeometry): void => {
    const previous = mesh.geometry
    mesh.geometry = geometry
    previous.dispose()
  }
  const setTone = (next: ResolvedTextTone | null): boolean => {
    if (!textMaterial.setTone(next)) return false
    for (const mesh of extras?.meshes ?? []) mesh.material.setTone(next)
    return true
  }
  const toneFits = (next: ResolvedTextTone | null): boolean => {
    const current = textMaterial.tone
    return current && next ? current.fits(next) : !current && !next
  }

  let disposed = false
  return {
    g: group,
    get m(): GlyphTextMaterial {
      return textMaterial
    },
    get a(): boolean {
      return animated
    },
    sm(change, live) {
      if (animated) {
        textMaterial.setMotion(change)
        extras?.setMotion(change)
        ce?.setMotion(change)
        return
      }
      if (!isAnimatedMotion(live)) return
      const decMesh = ce?.decMesh()
      const meshes: Mesh<InstancedBufferGeometry, GlyphTextMaterial>[] = [
        text,
        ...(extras?.meshes ?? []),
        ...(decMesh ? [decMesh] : []),
      ]
      const twins: GlyphTextMaterial[] = []
      try {
        for (const mesh of meshes) twins.push(mesh.material.withMotion(live))
      } catch (error) {
        for (const twin of twins) twin.dispose()
        throw error
      }
      meshes.forEach((mesh, index) => {
        const previous = mesh.material
        mesh.material = twins[index]!
        previous.dispose()
      })
      textMaterial = twins[0]!
      animated = true
    },
    st: setTone,
    ud(layout, retained, liveMotion) {
      ce?.updateDec(
        layout,
        text.geometry,
        animated,
        liveMotion,
        textMaterial.maxSequence.value,
        (key) => glyphDrawable(retained, key),
      )
    },
    get tg(): InstancedBufferGeometry {
      return text.geometry
    },
    rg(geometry) {
      swapGeometry(text, geometry)
    },
    u(nextSnapshot, nextBackend, liveMotion, nextTone) {
      if (
        nextTone !== undefined &&
        (!toneFits(nextTone) || animated !== isAnimatedMotion(liveMotion))
      )
        return false
      if (hasExtras && !extras!.fitsMotion(nextSnapshot)) return false
      if (colorEnabled !== usesColor(nextSnapshot)) return false
      if (
        ce
          ? !ce.fitsLayout(nextSnapshot)
          : nextSnapshot.rects.length > 0 || hasDecorations(nextSnapshot)
      )
        return false
      const strength = liveMotion.strength ?? 18
      const drawable = (key: string): boolean => glyphDrawable(nextBackend, key)
      const decorationsFit = ce ? ce.decorationsFit(nextSnapshot, drawable) : true
      if (hasExtras && !decorationsFit) return false
      const glyphsFit = decorationsFit && nextBackend.contentFits(text.geometry, nextSnapshot)
      let built: { geometry: InstancedBufferGeometry; maxSequence: number } | null = null
      let nextParts: readonly (InstancedBufferGeometry | null)[] = []
      let stagedExtras: StagedExtras | null = null
      const releaseStaged = (): void => {
        built?.geometry.dispose()
        for (const geometry of nextParts) geometry?.dispose()
        stagedExtras?.dispose()
      }
      try {
        nextParts = extras?.prepare(nextSnapshot, strength) ?? []
        if (!glyphsFit) built = nextBackend.createGeometry(nextSnapshot, strength)
        if (ce) {
          stagedExtras = ce.prepare(
            nextSnapshot,
            built?.geometry ?? text.geometry,
            animated,
            liveMotion,
            built?.maxSequence ?? textMaterial.maxSequence.value,
            decorationsFit,
            drawable,
          )
        }
      } catch (error) {
        releaseStaged()
        throw error
      }
      if (built) {
        swapGeometry(text, built.geometry)
        textMaterial.maxSequence.value = built.maxSequence
      } else {
        const maxSequence = nextBackend.updateGeometry(
          text.geometry,
          nextSnapshot,
          strength,
          undefined,
          true,
        )
        if (maxSequence === null) {
          releaseStaged()
          throw new Error('DomSdf: glyph buffers changed during the update')
        }
        textMaterial.maxSequence.value = maxSequence
      }
      if (extras) {
        extras.commit(nextParts, nextSnapshot, strength)
        textMaterial.maxSequence.value = maxSeq(nextSnapshot)
        extras.mergeRects(nextSnapshot, text.geometry)
      }
      ce?.commit(
        stagedExtras!,
        nextSnapshot,
        text.geometry,
        animated,
        liveMotion,
        textMaterial.maxSequence.value,
        drawable,
        swapGeometry,
      )
      if (nextTone !== undefined) setTone(nextTone)
      return true
    },
    d() {
      if (disposed) return
      disposed = true
      disposeMeshes()
    },
  }
}

export function reflowAnalytic(
  snapshot: DomLayoutSnapshot,
  retained: WindfoilBackend,
  content: AnalyticContentBundle,
  width: number,
  motion: SdfMotionOptions,
  rm: typeof ReflowModule,
  reflowState: ReflowState | null,
): {
  readonly width: number
  readonly height: number
  readonly lines: number
  readonly state: ReflowState
} {
  retained.setGlyphEm(!!content.m.tone?.dilates)
  const state = reflowState ?? rm.createReflowState(snapshot)
  const reflowed = rm.reflowSnapshotWithState(snapshot, width, state)
  const strength = motion.strength ?? 18
  if (retained.companion || retained.color) {
    if (!content.u(reflowed, retained, motion))
      throw new Error('DomSdf.reflow: incompatible retained content')
  } else {
    let maxSequence = retained.updateGeometry(content.tg, reflowed, strength)
    if (maxSequence === null) {
      const built = retained.createGeometry(reflowed, strength)
      content.rg(built.geometry)
      maxSequence = built.maxSequence
    }
    content.m.maxSequence.value = maxSequence
    content.ud(reflowed, retained, motion)
  }
  return { width: reflowed.width, height: reflowed.height, lines: reflowed.lineCount, state }
}

export function countAnalyticStats(
  snapshot: DomLayoutSnapshot,
  windfoil: WindfoilBackend,
): readonly [
  glyphs: number,
  shapes: number,
  colorGlyphs: number,
  fallbackGlyphs: number,
  switchableGlyphs: number,
] {
  const glyphs = windfoil.companion?.glyphs
  const switchKeys = windfoil.sizeSwitch?.keys
  let glyphCount = 0
  let shapeCount = 0
  let colorGlyphCount = 0
  let fallbackGlyphCount = 0
  let switchableGlyphCount = 0
  for (const glyph of snapshot.glyphs) {
    if (switchKeys?.has(glyph.glyphKey)) switchableGlyphCount++
    if (glyph.shapeGroup !== undefined) {
      shapeCount++
      continue
    }
    glyphCount++
    const slot = glyphs?.get(glyph.glyphKey)
    if (slot && !windfoil.analyticCovers(glyph.glyphKey)) {
      if (slot.color) colorGlyphCount++
      fallbackGlyphCount++
    }
  }
  return [glyphCount, shapeCount, colorGlyphCount, fallbackGlyphCount, switchableGlyphCount]
}
