import {
  Group,
  Mesh,
  WebGPUBackend,
  type InstancedBufferGeometry,
  type WebGPURenderer,
} from 'three/webgpu'

import type { createExtraTextParts } from '../windfoil/mixed.js'
import type { WindfoilBackend, WindfoilBuildOptions } from '../windfoil/runtime.js'
import type { TracedOutlines } from '../windfoil/tracedOutlines.js'
import type * as SlugRuntime from '../slug/runtime.js'
import type * as WindfoilRuntime from '../windfoil/runtime.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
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

export function resolveAnalyticPlan(
  renderer: WebGPURenderer,
  opts: DomSdfOptions,
  mayAuto: boolean,
  req: 'sdf' | 'windfoil' | 'slug' | 'auto',
): { readonly backendKind: 'sdf' | 'windfoil' | 'slug'; readonly analytic: WindfoilOptions } {
  interface CapBackend {
    readonly isWebGPUBackend?: boolean
    readonly device?: {
      readonly limits?: {
        readonly maxVertexBuffers?: number
        readonly maxStorageBuffersPerShaderStage?: number
        readonly maxStorageBuffersInFragmentStage?: number
      }
    }
  }
  const b = renderer.backend as CapBackend | undefined
  const limits = b?.device?.limits
  const slugOk =
    !!b &&
    (b.isWebGPUBackend === true || b instanceof WebGPUBackend) &&
    (limits?.maxVertexBuffers ?? 8) >= 7 &&
    (limits?.maxStorageBuffersInFragmentStage ?? 8) >= 2 &&
    (limits?.maxStorageBuffersPerShaderStage ?? 8) >= 2
  const backendKind: 'sdf' | 'windfoil' | 'slug' = mayAuto
    ? slugOk
      ? 'slug'
      : 'sdf'
    : (req as 'sdf' | 'windfoil' | 'slug')
  const analytic: WindfoilOptions =
    mayAuto && backendKind === 'slug'
      ? {
          ...opts.windfoil,
          ...opts.slug,
          sdfBelowPx: opts.slug?.sdfBelowPx ?? opts.windfoil?.sdfBelowPx ?? opts.bakeSize ?? 96,
          fallback: 'sdf-glyphs',
        }
      : ((backendKind === 'slug' ? (opts.slug ?? opts.windfoil) : opts.windfoil) ?? {})
  return { backendKind, analytic }
}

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
    appendable?: boolean | 'headroom',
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
  if (analytic.outlineProvider !== undefined && typeof analytic.outlineProvider !== 'function') {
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
    } else if (resetAtlas) traced.clear()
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
  return {
    retained: await build(renderer, snapshot.requests, resolved, signal, {
      build: callbacks.buildAtlas,
      effects: opts,
      headroom,
    }),
    traced,
  }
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
  rf(
    snapshot: DomLayoutSnapshot,
    width: number,
    motion: SdfMotionOptions,
    rm: typeof ReflowModule,
    reflowState: ReflowState | null,
  ): {
    readonly width: number
    readonly height: number
    readonly lines: number
    readonly state: ReflowState
  }
  cs(
    snapshot: DomLayoutSnapshot,
  ): readonly [
    glyphs: number,
    shapes: number,
    colorGlyphs: number,
    fallbackGlyphs: number,
    switchableGlyphs: number,
  ]
  u(
    snapshot: DomLayoutSnapshot,
    backend: WindfoilBackend,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
  ): boolean
  d(): void
}

const hasAttr = (g: InstancedBufferGeometry, n: string): boolean => g.hasAttribute(n)
const maxSeq = (s: DomLayoutSnapshot): number =>
  s.glyphs.reduce((max, glyph) => Math.max(max, glyph.sequence), 0)

export async function applyAnalyticContent(
  snapshot: DomLayoutSnapshot,
  backend: WindfoilBackend,
  options: DomSdfOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  currentContent: AnalyticContentBundle | null,
  canUpdateInPlace: boolean,
  extrasMod: typeof DomExtrasModule | null,
  signal: AbortSignal,
  throwIfAborted: (s: AbortSignal) => void,
): Promise<AnalyticContentBundle | null> {
  backend.setGlyphEm(!!tone?.dilationPx)
  if (canUpdateInPlace && (currentContent?.u(snapshot, backend, motion, tone) ?? false)) return null
  const extra =
    backend.companion || backend.color ? await import('../windfoil/mixed.js') : undefined
  throwIfAborted(signal)
  const makeExtraParts = extra?.createExtraTextParts
  const materialOptions = {
    ...options,
    tone: tone ?? (false as const),
    castShadow: options.castShadow !== false,
  }
  const group = new Group()
  group.name = 'ultra-text generated DOM content'
  group.matrixAutoUpdate = false
  group.updateMatrix()

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  const materialMotion = (live: SdfMotionOptions): SdfMotionOptions | false =>
    animated ? live : false
  const hasExtras = !!(backend.companion ?? backend.color)
  let ce: ContentExtrasController | null = null
  const isPlainStatic = (): boolean =>
    !animated && !hasExtras && !ce && options.fill === undefined && options.vertex === undefined
  const canOmit = isPlainStatic()
  const { geometry: glyphGeometry, maxSequence } = backend.createGeometry(
    snapshot,
    strength,
    undefined,
    canOmit,
    canOmit,
  )
  let materialClipped = !canOmit || hasAttr(glyphGeometry, 'sdfClip')
  let materialMeta = !canOmit || hasAttr(glyphGeometry, 'sdfMeta')
  const usesColor = (layout: DomLayoutSnapshot): boolean =>
    !!backend.companion?.colorLayer &&
    (options.colorGlyphs !== 'none' || layout.requests.some((request) => request.shape?.bitmap))
  const colorEnabled = usesColor(snapshot)
  const globalSequence = hasExtras ? maxSeq(snapshot) : maxSequence
  let textMaterial: GlyphTextMaterial
  try {
    textMaterial = backend.createMaterial({
      ...materialOptions,
      clipped: materialClipped,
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
  const glyphDrawable = (retained: WindfoilBackend, key: string): boolean =>
    (retained.glyphs.get(key)?.monotonePieceCount ?? 0) > 0 || !!retained.companion?.glyphs.has(key)
  try {
    if (extras) {
      for (const mesh of extras.meshes) {
        group.add(mesh)
        ownedMeshes.push(mesh)
      }
      extras.mergeRects(snapshot, text.geometry)
    }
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

  let latestSnapshot = snapshot
  let latestBackend = backend
  let disposed = false
  const bundle: AnalyticContentBundle = {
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
      let rebuiltGeo: InstancedBufferGeometry | null = null
      let rebuiltSeq = textMaterial.maxSequence.value
      if (!hasAttr(text.geometry, 'sdfClip') || !hasAttr(text.geometry, 'sdfMeta')) {
        const built = latestBackend.createGeometry(latestSnapshot, live.strength ?? 18)
        rebuiltGeo = built.geometry
        rebuiltSeq = built.maxSequence
      }
      const decMesh = ce?.decMesh()
      const meshes: Mesh<InstancedBufferGeometry, GlyphTextMaterial>[] = [
        text,
        ...(extras?.meshes ?? []),
        ...(decMesh ? [decMesh] : []),
      ]
      const twins: GlyphTextMaterial[] = []
      try {
        for (const mesh of meshes) {
          if (mesh === text && !materialClipped) {
            const nextMat = latestBackend.createMaterial({
              ...materialOptions,
              clipped: true,
              tone: mesh.material.tone?.resolved ?? false,
              maxSequence: rebuiltGeo ? rebuiltSeq : mesh.material.maxSequence.value,
              motion: live,
            })
            nextMat.side = mesh.material.side
            nextMat.shadowSide = mesh.material.shadowSide
            nextMat.wireframe = mesh.material.wireframe
            nextMat.visible = mesh.material.visible
            twins.push(nextMat)
          } else {
            twins.push(mesh.material.withMotion(live))
          }
        }
      } catch (error) {
        rebuiltGeo?.dispose()
        for (const twin of twins) twin.dispose()
        throw error
      }
      meshes.forEach((mesh, index) => {
        const previous = mesh.material
        mesh.material = twins[index]!
        previous.dispose()
      })
      if (rebuiltGeo) {
        swapGeometry(text, rebuiltGeo)
        twins[0]!.maxSequence.value = rebuiltSeq
        ce?.updateDec(latestSnapshot, text.geometry, true, live, rebuiltSeq, (key) =>
          glyphDrawable(latestBackend, key),
        )
      }
      textMaterial = twins[0]!
      materialClipped = materialMeta = true
      animated = true
    },
    st: setTone,
    ud(layout, retained, liveMotion) {
      latestSnapshot = layout
      latestBackend = retained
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
    rf(snap, width, liveMotion, rm, reflowState) {
      latestBackend.setGlyphEm(!!textMaterial.tone?.dilates)
      const state = reflowState ?? rm.createReflowState(snap)
      const reflowed = rm.reflowSnapshotWithState(snap, width, state)
      const s = liveMotion.strength ?? 18
      if (latestBackend.companion || latestBackend.color) {
        if (!bundle.u(reflowed, latestBackend, liveMotion))
          throw new Error('DomSdf.reflow: incompatible retained content')
      } else {
        let seq = latestBackend.reflowGeometry(text.geometry, reflowed, s)
        if (seq === null) {
          const built = latestBackend.createGeometry(reflowed, s)
          swapGeometry(text, built.geometry)
          seq = built.maxSequence
        }
        textMaterial.maxSequence.value = seq
        bundle.ud(reflowed, latestBackend, liveMotion)
      }
      return { width: reflowed.width, height: reflowed.height, lines: reflowed.lineCount, state }
    },
    cs(snap) {
      const gMap = latestBackend.companion?.glyphs
      const sw = latestBackend.sizeSwitch?.keys
      let gc = 0,
        sc = 0,
        cg = 0,
        fb = 0,
        sk = 0
      for (const glyph of snap.glyphs) {
        if (sw?.has(glyph.glyphKey)) sk++
        if (glyph.shapeGroup !== undefined) {
          sc++
          continue
        }
        gc++
        const slot = gMap?.get(glyph.glyphKey)
        if (slot && !latestBackend.analyticCovers(glyph.glyphKey)) {
          if (slot.color) cg++
          fb++
        }
      }
      return [gc, sc, cg, fb, sk]
    },
    u(nextSnapshot, nextBackend, liveMotion, nextTone) {
      const currentTone = textMaterial.tone
      if (
        nextTone !== undefined &&
        (!(currentTone && nextTone ? currentTone.fits(nextTone) : !currentTone && !nextTone) ||
          animated !== isAnimatedMotion(liveMotion))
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
      const nextCanOmit = isPlainStatic()
      const attrsCompatible =
        (hasAttr(text.geometry, 'sdfClip') || nextCanOmit) &&
        (hasAttr(text.geometry, 'sdfMeta') || nextCanOmit)
      const glyphsFit =
        attrsCompatible &&
        decorationsFit &&
        nextBackend.contentFits(text.geometry, nextSnapshot, nextCanOmit, nextCanOmit)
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
        if (!glyphsFit) {
          built = nextBackend.createGeometry(
            nextSnapshot,
            strength,
            undefined,
            nextCanOmit,
            nextCanOmit,
          )
          if (
            (!materialClipped && hasAttr(built.geometry, 'sdfClip')) ||
            (!materialMeta && hasAttr(built.geometry, 'sdfMeta'))
          ) {
            releaseStaged()
            return false
          }
        }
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
          nextCanOmit,
          nextCanOmit,
        )
        if (maxSequence === null) {
          releaseStaged()
          if (!hasAttr(text.geometry, 'sdfClip') || !hasAttr(text.geometry, 'sdfMeta')) return false
          throw new Error('DomSdf: glyph buffers changed during the update')
        }
        if (
          (!materialClipped && hasAttr(text.geometry, 'sdfClip')) ||
          (!materialMeta && hasAttr(text.geometry, 'sdfMeta'))
        ) {
          releaseStaged()
          return false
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
      latestSnapshot = nextSnapshot
      latestBackend = nextBackend
      if (nextTone !== undefined) setTone(nextTone)
      return true
    },
    d() {
      if (disposed) return
      disposed = true
      disposeMeshes()
    },
  }
  return bundle
}
