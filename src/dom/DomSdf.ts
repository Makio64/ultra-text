import {
  BundleGroup,
  Group,
  Mesh,
  type InstancedBufferGeometry,
  type Object3D,
  type WebGPURenderer,
} from 'three/webgpu'

import type * as AppendAtlas from '../atlas/appendAtlas.js'
import { buildSdfAtlas } from '../atlas/buildAtlas.js'
import { prefersColdCpu } from '../atlas/coldAtlas.js'
import type { PreparedCpuWorker } from '../atlas/cpuWorker.js'
import {
  prepareAtlasDevicePasses,
  prepareAtlasPasses,
  type AtlasDevice,
} from '../atlas/gpuAtlas.js'
import { TILED_MAX_TEXELS } from '../atlas/gpuCommon.js'
import {
  isColorCandidate,
  prewarmColorGlyphs,
  rasterizeGlyphAtlas,
  type RasterizeOptions,
} from '../atlas/rasterize.js'
import { isAnimatedMotion, type GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { SdfTextMaterial } from '../text/SdfTextMaterial.js'
import {
  createGlyphGeometry,
  ensureGlyphMotionAttributes,
  glyphContentFits,
  updateGlyphContent,
  updateGlyphGeometry,
  updateIncrementalGlyphContent,
} from '../text/glyphGeometry.js'
import {
  constantDepth,
  hasDecorations,
  isDomSnapshot,
  needsRunMotion,
  UNIFORM_DEPTH,
} from '../text/geometryUtils.js'
import type * as ReflowModule from '../text/directReflow.js'
import type { ReflowState } from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSdfStats,
  DomTextChangeReason,
  GlyphRequest,
  SdfAtlas,
  SdfDropShadowOptions,
  SdfMotionOptions,
  SdfOutlineOptions,
  SdfTextQuality,
  WindfoilOptions,
} from '../types.js'
import type * as SlugRuntime from '../slug/runtime.js'
import type * as WindfoilRuntime from '../windfoil/runtime.js'
import type { WindfoilBackend } from '../windfoil/runtime.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { PrewarmedTraceWorkers, TracedOutlines } from '../windfoil/tracedOutlines.js'
import type { AnalyticBuildCallbacks, AnalyticContentBundle } from './domAnalytic.js'
import type * as DomAnalyticModule from './domAnalytic.js'
import type { ContentExtrasController, StagedExtras } from './domExtras.js'
import type * as DomExtrasModule from './domExtras.js'
import type * as SvgCaptureModule from './svgCapture.js'
import {
  DEFAULT_RECT_SELECTOR,
  resolveAnchorFactor,
  supportsIncrementalCapture,
  withImmutableCapture,
} from './markup.js'
import { collectDomSnapshot, pendingMultiRoots } from './snapshot.js'
import type * as SnapshotIncrementalModule from './snapshotIncremental.js'
import type { SnapshotIncrementalPatch } from './snapshotIncremental.js'
import { snapshotsEqual } from './snapshotsEqual.js'
import { capturedRootStyles, parseCssColor, resolveDomTextTone } from './tone.js'

const EMPTY_STATS: Readonly<DomSdfStats> = Object.freeze({
  atlasBuildMs: 0,
  layoutReadMs: 0,
  geometryBuildMs: 0,
  glyphs: 0,
  shapes: 0,
  colorGlyphs: 0,
  fallbackGlyphs: 0,
  switchableGlyphs: 0,
  rects: 0,
  lines: 0,
  draws: 0,
  atlasWidth: 0,
  atlasHeight: 0,
  textBackend: 'sdf',
  atlasMode: null,
  textStorageBytes: 0,
})

type RetainedTextBackend = SdfAtlas | WindfoilBackend
type AnalyticPlan = ReturnType<(typeof DomAnalyticModule)['resolveAutoPlan']>

function isWindfoilBackend(backend: RetainedTextBackend): backend is WindfoilBackend {
  return 'kind' in backend
}

const loadTraced = (): Promise<typeof TracedOutlinesModule> =>
  import('../windfoil/tracedOutlines.js')

function sdfStorageBytes(atlas: SdfAtlas, mipmaps: boolean): number {
  const count = (w: number, h: number, bpp: number): number =>
    w * h * bpp + (mipmaps && (w > 1 || h > 1) ? count(w >> 1 || 1, h >> 1 || 1, bpp) : 0)
  return (
    count(atlas.width, atlas.height, 1) +
    (atlas.colorLayer ? count(atlas.width, atlas.colorLayer.height, 4) : 0)
  )
}

interface ContentBundle {
  readonly g: Group | Mesh
  readonly m: GlyphTextMaterial
  readonly tg: InstancedBufferGeometry
  readonly a: boolean
  sm(change: SdfMotionOptions, live: SdfMotionOptions): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: SdfAtlas, motion: SdfMotionOptions): void
  rg(geometry: InstancedBufferGeometry): void
  readonly rf?: undefined
  readonly cs?: undefined
  u(
    snapshot: DomLayoutSnapshot,
    backend: SdfAtlas,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
    patch?: SnapshotIncrementalPatch | null,
    patchMatches?: typeof SnapshotIncrementalModule.patchMatchesPrevSnapshot,
  ): boolean
  d(): void
}

/** Trailing debounce for attribute-only mutations (CSS transitions fire per frame). */
const ATTRIBUTE_DEBOUNCE_MS = 80
/** A perpetually animating page still refreshes at least this often. */
const ATTRIBUTE_MAX_WAIT_MS = 320

export interface DomSdfRebuildOptions {
  /**
   * Regenerate the font atlas even when the requested face/codepoint set has
   * not changed. Use this after a same-family webfont is replaced in place.
   */
  atlas?: boolean
}

function now(): number {
  return performance.now()
}

function prepareCpuAtlas(
  cpuWorker: boolean | undefined,
  expectedTexels: number,
): Promise<PreparedCpuWorker | null> {
  return import('../atlas/cpuAtlas.js')
    .then((mod) => mod.prepareCpuAtlas(cpuWorker, expectedTexels))
    .catch(() => null)
}

const asciiSeen = new Uint8Array(128)

const NOOP_PREWARM = {
  dispose: () => undefined,
}

function estimateAtlasTexels(source: HTMLElement, bakeSize: number, padding: number): number {
  asciiSeen.fill(0)
  let unique = 0
  let remaining = 2048
  let nonAscii: Set<number> | null = null
  let node: Node | null = source.firstChild
  while (node && remaining > 0) {
    const type = node.nodeType
    if (type === 3) {
      const text = (node as Text).data
      const limit = Math.min(text.length, remaining)
      remaining -= limit
      for (let i = 0; i < limit; i++) {
        const code = text.charCodeAt(i)
        if (code < 128) {
          if (code !== 32 && (code < 9 || code > 13) && asciiSeen[code] === 0) {
            asciiSeen[code] = 1
            unique++
          }
        } else if (code !== 160) {
          nonAscii ??= new Set()
          if (!nonAscii.has(code)) {
            nonAscii.add(code)
            unique++
          }
        }
      }
    } else if (type === 1 && node.firstChild) {
      node = node.firstChild
      continue
    }
    while (node && node !== source && !node.nextSibling) node = node.parentNode
    node = node && node !== source ? node.nextSibling : null
  }
  return (
    unique &&
    unique * Math.ceil(bakeSize * 0.55 + padding * 2) * Math.ceil(bakeSize * 0.8 + padding * 2)
  )
}

function copyDefined(
  target: Record<string, unknown>,
  source: object,
  keys: readonly string[],
): void {
  const src = source as Record<string, unknown>
  for (const key of keys) if (src[key] !== undefined) target[key] = src[key]
}

function abortError(message = 'The DOM SDF build was aborted'): DOMException {
  return new DOMException(message, 'AbortError')
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) throw signal.reason ?? abortError()
}

type ResolvedEffectsOptions = Omit<DomSdfOptions, 'outline' | 'dropShadow'> & {
  readonly outline?: SdfOutlineOptions | undefined
  readonly dropShadow?: SdfDropShadowOptions | undefined
}

function sameEffect(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false
  const keys = Object.keys(a)
  return (
    keys.length === Object.keys(b).length &&
    keys.every((k) => (a as Record<string, unknown>)[k] === (b as Record<string, unknown>)[k])
  )
}

function canUpdateGeometryOnly(
  prevSnapshot: DomLayoutSnapshot | null,
  nextSnapshot: DomLayoutSnapshot,
  prevBackend: SdfAtlas | null,
  nextBackend: SdfAtlas,
  prevAtlasSize: number,
): boolean {
  if (
    prevSnapshot === null ||
    prevBackend !== nextBackend ||
    nextBackend.bakeSize !== prevBackend.bakeSize ||
    nextBackend.glyphs.size !== prevAtlasSize
  ) {
    return false
  }
  const prevGlyphs = prevSnapshot.glyphs
  const nextGlyphs = nextSnapshot.glyphs
  const len = nextGlyphs.length
  if (prevGlyphs.length !== len) return false
  for (let i = 0; i < len; i++) {
    const g = nextGlyphs[i]!
    const pg = prevGlyphs[i]!
    if (g === pg) continue
    if (
      g.glyphKey !== pg.glyphKey ||
      g.fontSize !== pg.fontSize ||
      g.baselineOffset !== pg.baselineOffset ||
      g.z !== pg.z ||
      g.switchEm !== pg.switchEm
    ) {
      return false
    }
    const c1 = g.color
    const c2 = pg.color
    if (c1 !== c2 && (c1[0] !== c2[0] || c1[1] !== c2[1] || c1[2] !== c2[2] || c1[3] !== c2[3])) {
      return false
    }
  }
  return true
}

function createContent(
  snapshot: DomLayoutSnapshot,
  backend: SdfAtlas,
  options: ResolvedEffectsOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  extrasMod?: typeof DomExtrasModule | null,
  initialGrowable = false,
): ContentBundle {
  // Every text material shows the tone this capture resolved, not the caller's option.
  const materialOptions = {
    ...options,
    tone: tone ?? (false as const),
    castShadow: options.castShadow !== false,
  }
  const hasExtras = Boolean(extrasMod && (snapshot.rects.length > 0 || hasDecorations(snapshot)))
  const group = hasExtras ? new Group() : null
  if (group) {
    group.name = 'ultra-text generated DOM content'
    group.matrixAutoUpdate = false
    group.updateMatrix()
  }

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  const materialMotion = (live: SdfMotionOptions): SdfMotionOptions | false =>
    animated ? live : false
  let growable = initialGrowable
  const geometryOptions = () => ({
    omitUnclipped: !animated && !options.vertex,
    omitZeroMeta: !animated && !options.vertex,
    headroom: growable,
  })
  const { geometry: glyphGeometry, maxSequence } = createGlyphGeometry(
    snapshot,
    backend,
    strength,
    undefined,
    geometryOptions(),
  )
  let prevSnapshot = snapshot
  let prevBackend = backend
  let prevAtlasSize = backend.glyphs.size
  let canGeomOnly = true
  const usesColor = (layout: DomLayoutSnapshot): boolean =>
    !!backend.colorLayer &&
    (options.colorGlyphs !== 'none' || layout.requests.some((request) => request.shape?.bitmap))
  const colorEnabled = usesColor(snapshot)
  const runMotion = needsRunMotion(snapshot)
  let textMaterial: GlyphTextMaterial
  try {
    textMaterial = new SdfTextMaterial({
      ...materialOptions,
      runMotion,
      ...(colorEnabled ? { colorLayer: backend.colorLayer! } : {}),
      atlas: backend.texture,
      atlasWidth: backend.width,
      atlasHeight: backend.height,
      pxRange: backend.pxRange,
      bakeSize: backend.bakeSize,
      shapeTop: backend.shapeTop,
      maxSequence,
      motion: materialMotion(motion),
    })
  } catch (error) {
    glyphGeometry.dispose()
    throw error
  }
  const text = new Mesh(glyphGeometry, textMaterial)
  text.name = 'ultra-text text'
  text.castShadow = options.castShadow !== false
  text.frustumCulled = false
  text.renderOrder = 2
  text.matrixAutoUpdate = false
  text.updateMatrix()
  group?.add(text)

  let lockedDepth: number | null = null
  const syncUniformDepth = (geom: InstancedBufferGeometry): void => {
    const depth = (geom as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH] ?? null
    if (depth !== lockedDepth) {
      textMaterial.lockUniformDepth(depth)
      lockedDepth = depth
    }
  }
  syncUniformDepth(glyphGeometry)

  const ownedMeshes: Mesh[] = [text]
  const disposeMeshes = (): void => {
    for (const mesh of ownedMeshes) {
      mesh.geometry.dispose()
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material])
        material.dispose()
    }
    ownedMeshes.length = 0
    group?.clear()
  }
  const glyphDrawable = (retained: SdfAtlas, key: string): boolean => retained.glyphs.has(key)
  let ce: ContentExtrasController | null = null
  try {
    if (group && extrasMod) {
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
  const setTone = (next: ResolvedTextTone | null): boolean => textMaterial.setTone(next)
  const toneFits = (next: ResolvedTextTone | null): boolean => {
    const current = textMaterial.tone
    return current && next ? current.fits(next) : !current && !next
  }

  let disposed = false
  return {
    g: group ?? text,
    get m(): GlyphTextMaterial {
      return textMaterial
    },
    get a(): boolean {
      return animated
    },
    sm(change, live) {
      if (animated) {
        textMaterial.setMotion(change)
        ce?.setMotion(change)
        return
      }
      if (!isAnimatedMotion(live)) return
      const decMesh = ce?.decMesh()
      const meshes: Mesh<InstancedBufferGeometry, GlyphTextMaterial>[] = [
        text,
        ...(decMesh ? [decMesh] : []),
      ]
      const twins: GlyphTextMaterial[] = []
      try {
        for (const mesh of meshes) twins.push(mesh.material.withMotion(live))
      } catch (error) {
        for (const twin of twins) twin.dispose()
        throw error
      }
      const addedMotionAttrs = ensureGlyphMotionAttributes(text.geometry, prevSnapshot, prevBackend)
      meshes.forEach((mesh, index) => {
        const previous = mesh.material
        mesh.material = twins[index]!
        previous.dispose()
      })
      if (addedMotionAttrs) {
        ce?.updateDec(prevSnapshot, text.geometry, true, live, twins[0]!.maxSequence.value, (key) =>
          glyphDrawable(prevBackend, key),
        )
      }
      textMaterial = twins[0]!
      animated = true
      lockedDepth = null
      syncUniformDepth(text.geometry)
    },
    st: setTone,
    ud(layout, retained, liveMotion) {
      prevSnapshot = layout
      prevBackend = retained
      canGeomOnly = false
      syncUniformDepth(text.geometry)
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
    rg(geometry: InstancedBufferGeometry): void {
      canGeomOnly = false
      swapGeometry(text, geometry)
      syncUniformDepth(geometry)
    },
    u(
      nextSnapshot: DomLayoutSnapshot,
      nextBackend: SdfAtlas,
      liveMotion: SdfMotionOptions,
      nextTone?: ResolvedTextTone | null,
      patch?: SnapshotIncrementalPatch | null,
      patchMatches?: typeof SnapshotIncrementalModule.patchMatchesPrevSnapshot,
    ) {
      if (
        nextTone !== undefined &&
        (!toneFits(nextTone) || animated !== isAnimatedMotion(liveMotion))
      )
        return false
      if (runMotion !== needsRunMotion(nextSnapshot)) return false
      if (colorEnabled !== usesColor(nextSnapshot)) {
        return false
      }
      if (
        ce
          ? !ce.fitsLayout(nextSnapshot)
          : nextSnapshot.rects.length > 0 || hasDecorations(nextSnapshot)
      ) {
        return false
      }
      const strength = liveMotion.strength ?? 18
      const hasValidPatch = patch != null && patchMatches?.(patch, prevSnapshot) === true
      const sameAtlasLayout =
        nextBackend === prevBackend ||
        (nextBackend.texture === prevBackend.texture &&
          nextBackend.bakeSize === prevBackend.bakeSize &&
          nextBackend.width === prevBackend.width &&
          nextBackend.height === prevBackend.height)
      const runInc = (p: SnapshotIncrementalPatch) =>
        updateIncrementalGlyphContent(text.geometry, {
          snapshot: nextSnapshot,
          atlas: nextBackend,
          motionPadding: strength,
          ...p,
        })
      const runGeom = () =>
        updateGlyphGeometry(text.geometry, nextSnapshot, nextBackend, strength, undefined, true)
      const drawable = (key: string): boolean => glyphDrawable(nextBackend, key)
      let stagedExtras: StagedExtras | null = null
      let colorOnly = false
      let maxSequence: number | null =
        hasValidPatch &&
        sameAtlasLayout &&
        (!ce ||
          (nextSnapshot.rects === prevSnapshot.rects &&
            !ce.decMesh() &&
            !hasDecorations(nextSnapshot)))
          ? patch.geometryOnly && canGeomOnly
            ? runGeom()
            : runInc(patch)
          : null
      if (maxSequence !== null) {
        colorOnly = Boolean(
          (patch as SnapshotIncrementalPatch & { readonly colorOnly?: boolean }).colorOnly,
        )
      } else {
        const decorationsFit = ce ? ce.decorationsFit(nextSnapshot, drawable) : true
        const hasClipAttr = text.geometry.hasAttribute('sdfClip')
        const hasMetaAttr = text.geometry.hasAttribute('sdfMeta')
        const resolvedConstZ =
          !hasMetaAttr && !animated && !options.vertex
            ? hasValidPatch
              ? patch.constZ
              : constantDepth(nextSnapshot.glyphs)
            : undefined
        const attrsCompatible =
          (hasClipAttr || (!animated && !options.vertex)) &&
          (hasMetaAttr || (!animated && !options.vertex && resolvedConstZ !== null))
        const geomOpts = geometryOptions()
        const skipDrawable = !nextSnapshot.textShaping && !options.svg
        const cap =
          (text.geometry.getAttribute('sdfRect') as { count?: number } | undefined)?.count ?? 0
        const oversizedAllDrawable =
          skipDrawable &&
          nextSnapshot.glyphs.length > cap &&
          nextSnapshot.requests.every((r) => drawable(r.key))
        const glyphsFit =
          attrsCompatible &&
          decorationsFit &&
          !oversizedAllDrawable &&
          glyphContentFits(
            text.geometry,
            nextSnapshot,
            nextBackend,
            undefined,
            skipDrawable,
            geomOpts,
          )
        let built: { geometry: InstancedBufferGeometry; maxSequence: number } | null = null
        const releaseStaged = (): void => {
          built?.geometry.dispose()
          stagedExtras?.dispose()
        }
        try {
          if (!glyphsFit) {
            if (nextSnapshot.glyphs.length > cap) growable = true
            const createOpts = geometryOptions()
            built = createGlyphGeometry(
              nextSnapshot,
              nextBackend,
              strength,
              undefined,
              resolvedConstZ !== undefined ? { ...createOpts, constZ: resolvedConstZ } : createOpts,
            )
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
          maxSequence = built.maxSequence
        } else {
          maxSequence = hasValidPatch && sameAtlasLayout ? runInc(patch) : null
          if (maxSequence === null) {
            const geometryOnly =
              canGeomOnly &&
              canUpdateGeometryOnly(
                prevSnapshot,
                nextSnapshot,
                prevBackend,
                nextBackend,
                prevAtlasSize,
              )
            maxSequence = geometryOnly ? runGeom() : null
          }
          maxSequence ??= updateGlyphContent(
            text.geometry,
            nextSnapshot,
            nextBackend,
            strength,
            undefined,
            true,
          )
          if (maxSequence === null) {
            releaseStaged()
            throw new Error('DomSdf: glyph buffers changed during the update')
          }
        }
      }
      if (!colorOnly) {
        textMaterial.maxSequence.value = maxSequence
        syncUniformDepth(text.geometry)
        canGeomOnly = true
      }
      if (stagedExtras) {
        ce!.commit(
          stagedExtras,
          nextSnapshot,
          text.geometry,
          animated,
          liveMotion,
          textMaterial.maxSequence.value,
          drawable,
          swapGeometry,
        )
      }
      prevSnapshot = nextSnapshot
      prevBackend = nextBackend
      prevAtlasSize = nextBackend.glyphs.size
      if (nextTone !== undefined) setTone(nextTone)
      return true
    },
    d(): void {
      if (disposed) return
      disposed = true
      disposeMeshes()
    },
  }
}

function hasOpaqueRootBackdrop(doc: Document, style: CSSStyleDeclaration): boolean {
  const vis = style.visibility
  return (
    style.display !== 'contents' &&
    vis !== 'hidden' &&
    vis !== 'collapse' &&
    (!style.backgroundImage || style.backgroundImage === 'none') &&
    !style.getPropertyValue('background-clip').includes('text') &&
    !style.getPropertyValue('-webkit-background-clip').includes('text') &&
    (parseCssColor(doc, style.backgroundColor)?.[3] ?? 0) >= 1
  )
}

function rootToneModelSignature(style: CSSStyleDeclaration): string {
  return `${style.getPropertyValue('-webkit-font-smoothing')}|${style.getPropertyValue('-moz-osx-font-smoothing')}|${style.getPropertyValue('text-rendering')}`
}

function sdfAtlasCovers(
  atlas: SdfAtlas,
  requests: DomLayoutSnapshot['requests'],
  colorGlyphs: DomSdfOptions['colorGlyphs'],
): boolean {
  let bitmap: boolean | undefined
  if (colorGlyphs === 'none') {
    bitmap = requests.some((request) => request.shape?.bitmap)
  }
  return requests.every((request) => {
    const slot = atlas.glyphs.get(request.key)
    return (
      slot !== undefined &&
      !(colorGlyphs === 'none' && bitmap && !request.shape && slot.color) &&
      (!isColorCandidate(request, colorGlyphs) || slot.color !== undefined)
    )
  })
}

function countFallbackGlyphStats(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas | null | undefined,
): [number, number, number, number, number] {
  let shapes = 0
  let nonShapes = 0
  let colorGlyphs = 0
  const gMap = atlas?.glyphs
  let pk: string | undefined
  let pc = false
  for (const g of snapshot.glyphs) {
    if (g.shapeGroup !== undefined) shapes++
    else {
      nonShapes++
      if (gMap) {
        const k = g.glyphKey
        if (k !== pk) pc = !!gMap.get((pk = k))?.color
        if (pc) colorGlyphs++
      }
    }
  }
  return [nonShapes, shapes, colorGlyphs, 0, 0]
}

export class DomSdf extends Group {
  readonly renderer: WebGPURenderer
  readonly source: HTMLElement
  readonly options: Readonly<DomSdfOptions>
  protected readonly pageBackdrop: boolean = true

  #r: RetainedTextBackend | null = null
  #o = false
  #c: ContentBundle | AnalyticContentBundle | null = null
  #renderBundle: BundleGroup | Group | null = null
  #a: AbortController | null = null
  #g = 0
  #d = false
  #f = 0
  #t = 0
  #ht = 0
  #dl = 0
  #fa = false
  #ro: ResizeObserver | null = null
  #mo: MutationObserver | null = null
  #uf: (() => void) | null = null
  private snapshot: DomLayoutSnapshot | null = null
  #rf: ReflowState | null = null
  #rm: typeof ReflowModule | null = null
  #em: typeof DomExtrasModule | null = null
  #am: typeof DomAnalyticModule | null = null
  #sm: typeof SvgCaptureModule | null = null
  #w = 0
  #h = 0
  #ax = 0
  #ay = 0
  #in = false
  #as = ''
  #ps: DomLayoutSnapshot | null = null
  #cm = false
  #ga = false
  #gp = false
  #apm: typeof AppendAtlas | null = null
  #ac: Promise<typeof AppendAtlas | null> | undefined
  #im: typeof SnapshotIncrementalModule | null = null
  #ic: Promise<typeof SnapshotIncrementalModule | null> | undefined
  #sb = 0
  #st: Readonly<DomSdfStats> = EMPTY_STATS
  #m: SdfMotionOptions
  #to: TracedOutlines | null = null
  #fc: SdfAtlas | null = null
  #lt: ResolvedTextTone | null = null
  #ltr = false
  #lpb = true
  #lrb = ''
  #lrc = ''
  #lrm = ''
  #dh: Set<Node> | null = null
  #dhInvalid = false
  #roDirty = false
  #gg = false
  #fo = false
  #bg = ''
  #smMesh: Object3D | null = null
  #mp: Object3D | null | undefined = undefined
  #pmw = new Float64Array(16)
  #mx = NaN
  #my = 0
  #mz = 0
  #qx = 0
  #qy = 0
  #qz = 0
  #qw = 1
  #sx = 1
  #sy = 1
  #sz = 1

  protected constructor(renderer: WebGPURenderer, source: HTMLElement, options: DomSdfOptions) {
    super()
    this.name = 'ultra-text DOM SDF'
    this.renderer = renderer
    this.source = source
    const copy = { ...options }
    for (const key of [
      'motion',
      'windfoil',
      'slug',
      'svg',
      'tone',
      'outline',
      'dropShadow',
    ] as const) {
      if (typeof copy[key] === 'object')
        (copy as Record<string, unknown>)[key] = Object.freeze({ ...copy[key] })
    }
    const [ax, ay] = resolveAnchorFactor(options.anchor)
    this.#ax = ax
    this.#ay = ay
    if (Array.isArray(copy.anchor)) {
      ;(copy as Record<string, unknown>)['anchor'] = Object.freeze([ax, ay] as const)
    }
    this.options = Object.freeze(copy)
    this.#m = { ...options.motion }
    if (options.selectable) this.source.classList.add('sdf-selectable')
  }

  /**
   * Starts preparing the live SDF atlas pipelines on an initialized WebGPU renderer.
   * Call after `await renderer.init()` so compilation can overlap font loading and scene setup.
   * Atlas creation on the same device reuses the matching pending or completed pipelines.
   */
  static prewarmGpu(
    renderer: WebGPURenderer,
    options: {
      readonly padding?: number
      readonly quality?: SdfTextQuality
      /** Approximate area of the first glyph atlas, in texels. Defaults to 512 × 512. */
      readonly expectedTexels?: number
      readonly signal?: AbortSignal
    } = {},
  ): void {
    if (
      options.signal?.aborted ||
      !renderer.initialized ||
      (renderer.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend !== true
    ) {
      return
    }
    const expectedTexels = options.expectedTexels ?? 512 * 512
    prepareAtlasPasses(
      renderer,
      options.padding,
      options.quality === 'high',
      options.signal,
      expectedTexels > 0 ? expectedTexels : undefined,
    )
  }

  /** @internal Pre-warms GPU atlas passes or CPU SDF workers ahead of `DomSdf.create()`. */
  static prewarm(
    renderer: WebGPURenderer,
    options: {
      readonly atlasMode?: 'gpu' | 'cpu'
      readonly device?: unknown
      readonly padding?: number
      readonly quality?: SdfTextQuality
      readonly expectedTexels?: number
      readonly cpuWorkers?: number
      readonly colorGlyphs?: boolean
      readonly signal?: AbortSignal
    } = {},
  ): { dispose(): void } {
    if (options.colorGlyphs && !options.signal?.aborted) {
      void prewarmColorGlyphs().catch(() => undefined)
    }
    if (options.atlasMode === 'cpu') {
      let disposed = false
      let handle: { dispose(): void } | null = null
      if (!options.signal?.aborted) {
        void import('../atlas/cpuAtlas.js')
          .then(({ loadCpuEncoder }) => loadCpuEncoder())
          .catch(() => undefined)
      }
      if (options.cpuWorkers !== 0 && typeof Worker !== 'undefined' && !options.signal?.aborted) {
        void import('../atlas/cpuAtlas.js')
          .then((mod) => mod.loadCpuWorkers())
          .then(
            ({ prewarmCpuWorkers }) => {
              if (disposed || options.signal?.aborted) return
              handle = prewarmCpuWorkers(options.cpuWorkers ?? 4)
            },
            () => undefined,
          )
      }
      return {
        dispose(): void {
          disposed = true
          handle?.dispose()
          handle = null
        },
      }
    }
    const expected = (options.expectedTexels ?? 0) > 0 ? options.expectedTexels : undefined
    if (!options.signal?.aborted && options.device) {
      prepareAtlasDevicePasses(
        options.device as AtlasDevice,
        options.padding,
        options.quality === 'high',
        options.signal,
        expected,
      )
      return NOOP_PREWARM
    }
    DomSdf.prewarmGpu(renderer, { ...options, expectedTexels: expected ?? 0 })
    return NOOP_PREWARM
  }

  static async create(
    renderer: WebGPURenderer,
    source: HTMLElement,
    options: DomSdfOptions = {},
  ): Promise<DomSdf> {
    const domSdf = new DomSdf(renderer, source, options)
    await domSdf.initialize()
    return domSdf
  }

  protected async initialize(): Promise<void> {
    try {
      await this.rebuild({ atlas: true })
      this.#co()
    } catch (error) {
      this.dispose()
      throw error
    }
  }

  override updateMatrixWorld(force = false): void {
    const children = this.children
    const singleMesh = this.#smMesh
    const cacheable =
      singleMesh !== null &&
      children.length === 1 &&
      children[0] === singleMesh &&
      this.matrixWorldAutoUpdate &&
      this.matrixAutoUpdate &&
      !singleMesh.matrixAutoUpdate &&
      singleMesh.children.length === 0
    if (cacheable && !this.matrixWorldNeedsUpdate && !singleMesh.matrixWorldNeedsUpdate) {
      const parent = this.parent
      const p = this.position
      const q = this.quaternion
      const s = this.scale
      if (
        parent === this.#mp &&
        p.x === this.#mx &&
        p.y === this.#my &&
        p.z === this.#mz &&
        q.x === this.#qx &&
        q.y === this.#qy &&
        q.z === this.#qz &&
        q.w === this.#qw &&
        s.x === this.#sx &&
        s.y === this.#sy &&
        s.z === this.#sz
      ) {
        if (parent === null) {
          if (!force) return
        } else {
          const pe = parent.matrixWorld.elements
          const pmw = this.#pmw
          let sameParentWorld = true
          for (let i = 0; i < 16; i++) {
            if (pe[i] !== pmw[i]) {
              sameParentWorld = false
              break
            }
          }
          if (sameParentWorld) return
        }
      }
    }
    super.updateMatrixWorld(force)
    if (cacheable) {
      const p = this.position
      const q = this.quaternion
      const s = this.scale
      this.#mx = p.x
      this.#my = p.y
      this.#mz = p.z
      this.#qx = q.x
      this.#qy = q.y
      this.#qz = q.z
      this.#qw = q.w
      this.#sx = s.x
      this.#sy = s.y
      this.#sz = s.z
      const parent = this.parent
      this.#mp = parent
      if (parent !== null) {
        this.#pmw.set(parent.matrixWorld.elements)
      }
    } else {
      this.#mp = undefined
    }
  }

  get width(): number {
    return this.#c ? this.#w : 0
  }

  get height(): number {
    return this.#c ? this.#h : 0
  }

  get stats(): Readonly<DomSdfStats> {
    return this.#st
  }

  get atlasTexture(): SdfAtlas['texture'] | null {
    const retained = this.#r
    return retained
      ? isWindfoilBackend(retained)
        ? (retained.companion?.texture ?? null)
        : retained.texture
      : null
  }

  setMotion(options: SdfMotionOptions): this {
    const motion = { ...this.#m, ...options }
    this.#c?.sm(options, motion)
    this.#ub(false)
    this.#m = motion
    return this
  }

  reflow(width: number): this {
    if (this.#d) throw new Error('DomSdf.reflow: this instance is disposed')
    this.#invalidateHints()
    const rm = this.#rm
    if (!this.snapshot || !rm) {
      throw new Error('DomSdf.reflow: create the instance with reflowable: true first')
    }
    if (!this.#r || !this.#c) return this
    const retained = this.#r
    const content = this.#c
    const started = now()
    let rw: number
    let rh: number
    let rl: number
    if (content.rf) {
      let res
      try {
        res = content.rf(this.snapshot, width, this.#m, rm, this.#rf)
      } catch (error) {
        this.#rf = null
        throw error
      }
      this.#rf = res.state
      ;[rw, rh, rl] = [res.width, res.height, res.lines]
    } else {
      const sdfAtlas = retained as SdfAtlas
      const strength = this.#m.strength ?? 18
      const runs = rm.ensureReflowRuns(
        this.snapshot,
        (this.#rf ??= rm.createReflowState(this.snapshot)),
      )
      const direct = rm.reflowGlyphGeometryDirect(
        content.tg,
        this.snapshot,
        sdfAtlas,
        width,
        strength,
        runs,
      )
      if (direct) {
        content.m.maxSequence.value = direct.maxSequence
        content.ud(this.snapshot, sdfAtlas, this.#m)
        ;[rw, rh, rl] = [direct.width, direct.height, direct.lines]
      } else {
        const reflowed = rm.reflowSnapshotWithState(this.snapshot, width, this.#rf)
        let maxSequence = updateGlyphGeometry(content.tg, reflowed, sdfAtlas, strength)
        if (maxSequence === null) {
          const omit = !content.a && !this.options.vertex
          const built = createGlyphGeometry(reflowed, sdfAtlas, strength, undefined, {
            omitUnclipped: omit,
            omitZeroMeta: omit,
          })
          content.rg(built.geometry)
          maxSequence = built.maxSequence
        }
        content.m.maxSequence.value = maxSequence
        content.ud(reflowed, sdfAtlas, this.#m)
        ;[rw, rh, rl] = [reflowed.width, reflowed.height, reflowed.lineCount]
      }
    }
    this.#cm = false
    this.#ps = null
    this.#w = rw
    this.#h = rh
    this.#pa(content.g, rw, rh)
    this.#ub(false)
    this.#st = Object.freeze({
      ...this.#st,
      lines: rl,
      layoutReadMs: 0,
      atlasBuildMs: 0,
      geometryBuildMs: now() - started,
    })
    this.#oc('reflow')
    return this
  }

  async rebuild(rebuildOptions: DomSdfRebuildOptions = {}): Promise<void> {
    const skipYield = this.#fo && !this.#a && this.#c && this.#r && this.#im
    this.#fo = false
    if (this.#d) throw new Error('DomSdf.rebuild: this instance is disposed')
    if (rebuildOptions.atlas === true) this.#invalidateHints()
    const externalSignal = this.options.signal
    if (externalSignal?.aborted) {
      throw externalSignal.reason ?? abortError()
    }

    this.#a?.abort(abortError('Superseded by a newer DOM SDF build'))
    const controller = new AbortController()
    this.#a = controller
    const generation = ++this.#g
    const guard = (): void => {
      throwIfAborted(controller.signal)
      if (generation !== this.#g) throw abortError('Superseded by a newer DOM SDF build')
    }
    const forwardAbort = (): void => {
      controller.abort(externalSignal?.reason ?? abortError())
    }
    externalSignal?.addEventListener('abort', forwardAbort, { once: true })

    let nextRetained: RetainedTextBackend | null = null
    let ownsNextRetained = false
    let appended = false
    let nextContent: ContentBundle | AnalyticContentBundle | null = null
    const staged: { content: ContentBundle | null; atlas: SdfAtlas | null; ms: number } = {
      content: null,
      atlas: null,
      ms: 0,
    }
    const clearStaged = (): void => {
      staged.content?.d()
      staged.content = null
      staged.atlas = null
      staged.ms = 0
    }
    let preparedWorkerPromise: Promise<PreparedCpuWorker | null> | null = null
    let preloadPrewarm: PrewarmedTraceWorkers | null = null
    let finished = false
    const cleanupTracePrewarm = (): void => {
      preloadPrewarm?.dispose()
      preloadPrewarm = null
    }
    controller.signal.addEventListener('abort', cleanupTracePrewarm, { once: true })
    let reflowPromise: Promise<unknown> | null = null
    let forceRootRect = false
    let pendingFa = false
    let consumedHints = false
    try {
      const opts = this.options
      const requestedBackend = opts.textBackend ?? 'sdf'
      const mayAutoAnalytic = requestedBackend === 'auto'
      const initialAnalytic =
        requestedBackend === 'slug' || mayAutoAnalytic
          ? { ...opts.windfoil, ...opts.slug }
          : opts.windfoil
      const initialSdfBelowPx = mayAutoAnalytic
        ? (initialAnalytic?.sdfBelowPx ?? opts.bakeSize ?? 96)
        : (initialAnalytic?.sdfBelowPx ?? opts.slug?.sdfBelowPx)
      const initialFallback = mayAutoAnalytic ? 'sdf-glyphs' : initialAnalytic?.fallback
      const initialSharedAtlas =
        requestedBackend === 'windfoil' || requestedBackend === 'slug'
          ? undefined
          : opts.sharedAtlas
      const explicitSdfNeeds =
        opts.textShaping === 'browser' ||
        opts.outline !== undefined ||
        opts.dropShadow !== undefined ||
        (initialSdfBelowPx !== undefined && initialSdfBelowPx > 0) ||
        (initialFallback !== undefined && initialFallback !== 'error')
      const isWebGpu = (): boolean =>
        this.renderer.initialized &&
        (this.renderer.backend as { readonly isWebGPUBackend?: boolean } | undefined)
          ?.isWebGPUBackend === true
      let estimatedTexels: number | undefined
      let lazyCpu: boolean | undefined
      const estimate = (): number =>
        (estimatedTexels ??= estimateAtlasTexels(
          this.source,
          opts.bakeSize ?? 96,
          opts.padding ?? 12,
        ))
      const cpuUpload = (): boolean =>
        (lazyCpu ??=
          opts.atlasMode === 'cpu' ||
          (prefersColdCpu(
            this.renderer,
            opts.atlasMode,
            opts.quality === 'high',
            opts.padding ?? 12,
          ) &&
            estimate() <= TILED_MAX_TEXELS))
      const prewarmGpu = (useGpu: boolean): void => {
        if (useGpu && !this.#gp && !this.#d && !controller.signal.aborted) {
          this.#gp = true
          prepareAtlasPasses(
            this.renderer,
            opts.padding,
            opts.quality === 'high',
            controller.signal,
            estimate() || undefined,
          )
        }
      }
      const autoKnowsSlug = mayAutoAnalytic && isWebGpu()
      const mayBuildSdf = requestedBackend === 'sdf' || mayAutoAnalytic || explicitSdfNeeds
      const prewarm = mayBuildSdf && !this.#r && !initialSharedAtlas
      const prewarmCpu = prewarm && cpuUpload()
      if (prewarmCpu) preparedWorkerPromise = prepareCpuAtlas(opts.cpuWorker, estimate())
      const pretextPromise =
        opts.layoutEngine === 'pretext' ? import('./pretextLayout.js').catch(() => null) : null
      if (opts.reflowable === true && !this.#rm) {
        reflowPromise = import('../text/directReflow.js').then((mod) => {
          this.#rm = mod
        })
      }

      // The atlas passes' compile is the longest pole of a cold build, so it starts before the
      // first await: the device compiles them while this call reads the DOM. The later
      // `prewarmGpu()` still covers a renderer that only initialises after that await.
      if (prewarm && !prewarmCpu) prewarmGpu(isWebGpu())

      let preloadAnalytic: Promise<typeof DomAnalyticModule> | null = null
      let preloadBackend: Promise<typeof SlugRuntime | typeof WindfoilRuntime | null> | null = null
      let preloadTraced: Promise<typeof TracedOutlinesModule | null> | null = null
      let preloaded = 0
      const startAnalyticPreload = (
        kind: 'slug' | 'windfoil',
        analyticOpts: WindfoilOptions | undefined,
        fallbackOpt = analyticOpts?.fallback,
        belowOpt = analyticOpts?.sdfBelowPx,
      ): void => {
        if (opts.textShaping === 'browser') return
        const hasProvider = !!analyticOpts?.outlineProvider
        // Every new analytic mesh uses mixed.js, even with a supplied outline and no SDF.
        if (!preloadBackend && !this.#c) void import('../windfoil/mixed.js').catch(() => undefined)
        preloadBackend ??= (
          kind === 'slug' ? import('../slug/runtime.js') : import('../windfoil/runtime.js')
        ).catch(() => null)
        if (!hasProvider && !this.#to && !preloadTraced) {
          preloadTraced = import('../windfoil/tracedOutlines.js')
            .then((mod) => {
              if (!finished && !controller.signal.aborted && !this.#d && generation === this.#g) {
                cleanupTracePrewarm()
                preloadPrewarm =
                  (mod as Partial<typeof TracedOutlinesModule>).prewarmTraceWorkers?.(
                    this.source.ownerDocument,
                    2,
                  ) ?? null
              }
              return mod
            })
            .catch(() => null)
        }
        const needsSwitch = belowOpt !== undefined && belowOpt > 0
        if (needsSwitch && !(preloaded & 1)) {
          preloaded |= 1
          void import('../windfoil/sizeSwitch.js').catch(() => undefined)
        }
        if (
          !(preloaded & 2) &&
          (needsSwitch ||
            !hasProvider ||
            fallbackOpt === 'sdf-glyphs' ||
            opts.outline !== undefined ||
            opts.dropShadow !== undefined)
        ) {
          preloaded |= 2
          void import('../windfoil/requests.js').catch(() => undefined)
        }
      }
      if (
        (mayAutoAnalytic || requestedBackend === 'slug' || requestedBackend === 'windfoil') &&
        !this.#am
      ) {
        preloadAnalytic = import('./domAnalytic.js').then((m) => (this.#am = m))
        void preloadAnalytic.catch(() => undefined)
      }
      if (requestedBackend === 'slug' || requestedBackend === 'windfoil' || autoKnowsSlug) {
        startAnalyticPreload(
          requestedBackend === 'windfoil' ? 'windfoil' : 'slug',
          initialAnalytic,
          initialFallback,
          initialSdfBelowPx,
        )
      }

      if (!skipYield) {
        await Promise.resolve()
        guard()
      }

      // Only auto needs the device to choose a backend. For explicit backends the DOM read
      // can run while domAnalytic loads; the backend build joins that import before using it.
      const { backendKind, analytic }: AnalyticPlan = mayAutoAnalytic
        ? await this.#ap(preloadAnalytic, guard)
        : {
            backendKind: requestedBackend,
            analytic:
              (requestedBackend === 'slug' ? (opts.slug ?? opts.windfoil) : opts.windfoil) ?? {},
          }
      const isAnalyticOption = backendKind === 'windfoil' || backendKind === 'slug'

      if (prewarm && !this.#gp && isWebGpu() && !cpuUpload()) prewarmGpu(true)
      if (backendKind !== 'sdf') startAnalyticPreload(backendKind, analytic)
      const svgPromise: Promise<unknown> | null =
        opts.svg && !this.#sm ? import('./svgCapture.js').then((m) => (this.#sm = m)) : null

      if (pretextPromise) {
        await pretextPromise
        guard()
      }

      const layoutStarted = now()
      const previousSnapshot = this.#ps ?? this.snapshot
      const incrementalEligible =
        supportsIncrementalCapture(opts) && !('mock' in collectDomSnapshot)
      const canIncremental =
        incrementalEligible &&
        previousSnapshot !== null &&
        previousSnapshot.blocks.length >= 1 &&
        (pendingMultiRoots.has(previousSnapshot) ||
          (this.#im ? this.#im.hasIncrementalCache(previousSnapshot) : this.#ic !== undefined))
      const incMod =
        this.#im ??
        (canIncremental
          ? await (this.#ic ??= import('./snapshotIncremental.js')
              .then((mod) => (this.#im = mod))
              .catch(() => null))
          : null)
      if (canIncremental) guard()
      const useIncremental =
        canIncremental &&
        incMod !== null &&
        (pendingMultiRoots.has(previousSnapshot) || incMod.hasIncrementalCache(previousSnapshot))
      let dirtyHints: ReadonlySet<Node> | null = null
      if (useIncremental) {
        const pending = (this.#mo as Partial<MutationObserver> | null)?.takeRecords?.()
        if (pending?.length) this.#recordMutations(pending)
        if (!this.#dhInvalid && this.#dh?.size) dirtyHints = this.#dh
      }
      this.#dh = null
      this.#dhInvalid = false
      consumedHints = useIncremental
      forceRootRect = this.#roDirty
      this.#roDirty = false
      this.#ct(false)
      pendingFa = this.#fa
      this.#fa = false
      const forceAtlas = rebuildOptions.atlas === true || pendingFa
      const rawSnap = withImmutableCapture(() =>
        useIncremental
          ? incMod.collectDomSnapshotIncremental(
              this.source,
              opts,
              previousSnapshot,
              dirtyHints,
              forceRootRect,
            )
          : collectDomSnapshot(this.source, opts),
      )
      const snapshot = rawSnap instanceof Promise ? await rawSnap : rawSnap
      const incrementalUsed = useIncremental && incMod.isIncrementalSnapshot(snapshot)
      const patch = incrementalUsed ? incMod.getIncrementalPatch(snapshot) : null
      const resolvedOpts: ResolvedEffectsOptions =
        opts.dropShadow === 'css' || opts.outline === 'css'
          ? {
              ...opts,
              dropShadow: opts.dropShadow === 'css' ? snapshot.dropShadow : opts.dropShadow,
              outline: opts.outline === 'css' ? snapshot.outline : opts.outline,
            }
          : (opts as ResolvedEffectsOptions)
      const tone = this.#rt(snapshot, incrementalUsed, previousSnapshot)
      const layoutReadMs = now() - layoutStarted
      throwIfAborted(controller.signal)

      let extrasPromise: Promise<unknown> | null =
        !this.#em && (snapshot.rects.length > 0 || hasDecorations(snapshot))
          ? import('./domExtras.js').then((mod) => {
              this.#em = mod
            })
          : null
      const ensureLazyMods = async (): Promise<void> => {
        if (!extrasPromise) return
        const p = extrasPromise
        extrasPromise = null
        await p
        guard()
      }

      const retained = this.#r
      const effectsChanged =
        previousSnapshot !== null &&
        ((opts.dropShadow === 'css' &&
          !sameEffect(previousSnapshot.dropShadow, snapshot.dropShadow)) ||
          (opts.outline === 'css' && !sameEffect(previousSnapshot.outline, snapshot.outline)))
      const needsAnalyticUnderlay =
        retained !== null &&
        isWindfoilBackend(retained) &&
        !retained.effects &&
        effectsChanged &&
        (resolvedOpts.outline !== undefined || resolvedOpts.dropShadow !== undefined)
      const canReuseRetainedText =
        !forceAtlas &&
        !needsAnalyticUnderlay &&
        retained !== null &&
        ((patch !== null && !patch.needsRequestRebuild) ||
          this.#as === snapshot.atlasSignature ||
          (isWindfoilBackend(retained)
            ? snapshot.requests.every((request) => retained.covers(request.key))
            : sdfAtlasCovers(retained, snapshot.requests, opts.colorGlyphs)))
      const canCheckSame = canReuseRetainedText && this.#c !== null && this.#cm
      if (
        !incrementalUsed &&
        canCheckSame &&
        previousSnapshot !== null &&
        snapshotsEqual(previousSnapshot, snapshot) &&
        generation === this.#g &&
        this.#c!.st(tone)
      ) {
        this.#st = Object.freeze({
          ...this.#st,
          layoutReadMs,
          atlasBuildMs: 0,
          geometryBuildMs: 0,
        })
        consumedHints = false
        if (opts.svg) {
          if (svgPromise) await svgPromise
          this.#om()
        }
        forceRootRect = false
        pendingFa = false
        return
      }

      let atlasBuildMs = 0
      const sharedAtlas = isAnalyticOption ? undefined : opts.sharedAtlas
      const sharedCovers =
        sharedAtlas !== undefined &&
        sdfAtlasCovers(sharedAtlas, snapshot.requests, opts.colorGlyphs)
      if (canReuseRetainedText) {
        nextRetained = retained
      } else if (sharedCovers) {
        nextRetained = sharedAtlas
        ownsNextRetained = false
      } else {
        const atlasStarted = now()
        // Beside a partial shared atlas, the worker still starts before the raster it waits for.
        if (sharedAtlas && !retained && cpuUpload()) {
          preparedWorkerPromise = prepareCpuAtlas(opts.cpuWorker, estimate())
        }
        if (
          !forceAtlas &&
          retained !== null &&
          (isWindfoilBackend(retained) ? isAnalyticOption : !isAnalyticOption && this.#o)
        ) {
          nextRetained = await this.#ag(retained, snapshot.requests, controller.signal)
          appended = !!nextRetained
        }
        const failedCompanion = this.#fc
        this.#fc = null
        const previousAtlas =
          !forceAtlas && retained !== null && retained !== opts.sharedAtlas
            ? isWindfoilBackend(retained)
              ? (failedCompanion ?? retained.companion ?? undefined)
              : retained
            : undefined
        const buildAtlas = async (
          requests: DomLayoutSnapshot['requests'],
          signal: AbortSignal,
          appendable?: RasterizeOptions['appendable'],
          allowProvisional = false,
        ): Promise<SdfAtlas> => {
          const hasColor = requests.some((request) => isColorCandidate(request, opts.colorGlyphs))
          // Start the optional texture helper with colour detection. buildSdfAtlas still
          // owns the texture and only requires the import if a colour band survives.
          if (hasColor) void import('../atlas/colorTexture.js').catch(() => undefined)
          const cpuRaster =
            opts.atlasMode === 'cpu' ||
            (!hasColor && cpuUpload() && !requests.some((request) => request.shape))
          const isGpuUpload = !cpuRaster && isWebGpu()
          prewarmGpu(isGpuUpload)
          const rasterOptions: RasterizeOptions = {
            signal,
            ...(opts.quality !== 'high' ? { trimSideBearings: true } : {}),
            previousAtlas,
            appendable,
            ...(isGpuUpload
              ? { gpuUpload: true, deferColorBleed: true }
              : cpuRaster
                ? { gpuUpload: false }
                : {}),
          }
          copyDefined(rasterOptions as Record<string, unknown>, opts, [
            'colorGlyphs',
            'bakeSize',
            'padding',
            'maxAtlasSize',
            'adaptiveBakeSize',
          ])
          const raster = await rasterizeGlyphAtlas(
            this.source.ownerDocument,
            requests,
            rasterOptions,
          )
          const atlasOptions: Parameters<typeof buildSdfAtlas>[2] = {
            signal,
            mipmaps: opts.quality === 'high',
            anisotropy: opts.quality === 'high' ? 4 : 1,
            ...(opts.atlasMode === undefined ? {} : { mode: opts.atlasMode }),
          }
          copyDefined(atlasOptions as Record<string, unknown>, opts, ['cpuWorker'])
          try {
            return await buildSdfAtlas(
              this.renderer,
              raster,
              atlasOptions,
              allowProvisional && isGpuUpload
                ? {
                    stage: (provisionalAtlas) => {
                      const waitsForExtras = extrasPromise !== null && !this.#em
                      if (
                        signal.aborted ||
                        generation !== this.#g ||
                        staged.content ||
                        waitsForExtras
                      )
                        return
                      const geometryT0 = now()
                      try {
                        staged.content = createContent(
                          snapshot,
                          provisionalAtlas,
                          resolvedOpts,
                          this.#m,
                          tone,
                          this.#em,
                        )
                        staged.atlas = provisionalAtlas
                        staged.ms = now() - geometryT0
                      } catch {
                        clearStaged()
                      }
                    },
                    rollback: clearStaged,
                  }
                : undefined,
              preparedWorkerPromise ?? undefined,
              true,
            )
          } finally {
            raster.canvas.width = 0
            raster.canvas.height = 0
          }
        }
        if (!appended && isAnalyticOption && opts.textShaping !== 'browser') {
          if (forceAtlas) this.#ga = false
          else if (retained !== null) this.#ga = true
          nextRetained = await this.#ab(
            snapshot,
            resolvedOpts as DomSdfOptions,
            backendKind,
            analytic,
            forceAtlas,
            controller.signal,
            preloadAnalytic,
            {
              preloadBackend,
              preloadTraced,
              loadTraced,
              buildAtlas,
              appendAtlas: (atlas, reqs, sig) => this.#acmp(atlas, reqs, sig),
            },
          )
        }
        if (!appended) {
          nextRetained ??= await buildAtlas(
            snapshot.requests,
            controller.signal,
            this.#ga || this.source.isContentEditable ? 'headroom' : true,
            true,
          )
          ownsNextRetained = true
        }
        atlasBuildMs = Math.max(0, now() - atlasStarted - staged.ms)
      }
      throwIfAborted(controller.signal)
      if (generation !== this.#g || !nextRetained) {
        throw abortError('Superseded by a newer DOM SDF build')
      }

      let geometryBuildMs = 0
      if (
        staged.content !== null &&
        staged.atlas === nextRetained &&
        !isWindfoilBackend(nextRetained)
      ) {
        nextContent = staged.content
        staged.content = null
        staged.atlas = null
        geometryBuildMs = staged.ms
      } else {
        clearStaged()
        if (extrasPromise) await ensureLazyMods()
        if (reflowPromise) await reflowPromise
        if (svgPromise) await svgPromise
        guard()
        const geometryStarted = now()
        const activePatch = this.#cm ? patch : null
        const patchMatchesPrev = activePatch
          ? (incMod?.patchMatchesPrevSnapshot ?? undefined)
          : undefined
        if (isWindfoilBackend(nextRetained)) {
          nextContent = await this.#aa(
            snapshot,
            nextRetained,
            resolvedOpts as DomSdfOptions,
            tone,
            !effectsChanged && (canReuseRetainedText || appended),
            controller.signal,
            preloadAnalytic,
            activePatch,
            patchMatchesPrev,
          )
        } else {
          const sdfBundle = this.#c as ContentBundle | null
          const updatedInPlace =
            !effectsChanged &&
            (canReuseRetainedText || appended) &&
            (sdfBundle?.u(snapshot, nextRetained, this.#m, tone, activePatch, patchMatchesPrev) ??
              false)
          if (!updatedInPlace) {
            this.#gg ||= Boolean(
              sdfBundle &&
              snapshot.glyphs.length >
                ((sdfBundle.tg.getAttribute('sdfRect') as { count?: number } | undefined)?.count ??
                  0),
            )
            nextContent = createContent(
              snapshot,
              nextRetained,
              resolvedOpts,
              this.#m,
              tone,
              this.#em,
              this.#gg,
            )
          }
        }
        geometryBuildMs = now() - geometryStarted
      }
      if (reflowPromise) await reflowPromise
      if (svgPromise) await svgPromise
      throwIfAborted(controller.signal)

      const oldContent = this.#c
      const oldRetained = this.#r
      const ownedPrevious = this.#o
      const activeContent = this.#sw(
        snapshot,
        nextContent,
        nextRetained,
        canReuseRetainedText || appended ? ownedPrevious : ownsNextRetained,
      )
      consumedHints = false
      forceRootRect = false
      pendingFa = false
      this.#cs(
        snapshot,
        previousSnapshot,
        nextRetained,
        activeContent,
        nextRetained !== oldRetained || appended,
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
      )
      nextContent = null
      ownsNextRetained = false
      if (oldContent && oldContent !== activeContent) oldContent.d()
      if (oldRetained && oldRetained !== nextRetained && ownedPrevious && !appended) {
        oldRetained.dispose()
      }
      const committedSnap = this.#ps ?? this.snapshot
      if (
        incrementalEligible &&
        committedSnap &&
        (!incrementalUsed || !this.#im?.hasIncrementalCache(committedSnap))
      ) {
        this.#hy(previousSnapshot !== null)
      }
      const reason: DomTextChangeReason = this.#in ? 'rebuild' : 'init'
      this.#in = true
      this.#oc(reason)
    } catch (error) {
      if (consumedHints) {
        this.#dhInvalid = true
        this.#dh = null
      }
      this.#roDirty ||= forceRootRect
      this.#fa ||= pendingFa
      staged.content?.d()
      nextContent?.d()
      if (ownsNextRetained) nextRetained?.dispose()
      throw error
    } finally {
      finished = true
      cleanupTracePrewarm()
      controller.signal.removeEventListener('abort', cleanupTracePrewarm)
      void preparedWorkerPromise?.then((worker) => worker?.dispose())
      externalSignal?.removeEventListener('abort', forwardAbort)
      if (this.#a === controller) this.#a = null
    }
  }

  /** The analytic module, through the build's preload when it started one. */
  async #lam(preload: Promise<typeof DomAnalyticModule> | null): Promise<typeof DomAnalyticModule> {
    return this.#am ?? (this.#am = await (preload ?? import('./domAnalytic.js')))
  }

  /** The analytic backend plan: initialises an `auto` renderer first so it can tell Slug apart. */
  async #ap(
    preloadAnalytic: Promise<typeof DomAnalyticModule> | null,
    guard: () => void,
  ): Promise<AnalyticPlan> {
    if (!this.renderer.initialized && typeof this.renderer.init === 'function') {
      await this.renderer.init()
      guard()
    }
    const am = await this.#lam(preloadAnalytic)
    guard()
    return am.resolveAutoPlan(this.renderer, this.options)
  }

  /** Loads the optional atlas-append chunk once and patches `atlas` in place. */
  async #patchAtlas(
    atlas: SdfAtlas,
    requests: readonly GlyphRequest[],
    signal: AbortSignal,
  ): Promise<SdfAtlas | null> {
    if (this.#d) return null
    const chunk =
      this.#apm ??
      (await (this.#ac ??= import('../atlas/appendAtlas.js')
        .then((mod) => (this.#apm = mod))
        .catch(() => null)))
    if (!chunk) return null
    this.#ga = true
    return chunk.appendGlyphs(
      this.renderer,
      this.source.ownerDocument,
      atlas,
      requests,
      this.options,
      signal,
    )
  }

  /** Grows the retained text backend in place for new glyphs: null when it has to be rebuilt. */
  async #ag(
    retained: RetainedTextBackend,
    requests: DomLayoutSnapshot['requests'],
    signal: AbortSignal,
  ): Promise<RetainedTextBackend | null> {
    if (isWindfoilBackend(retained)) {
      return this.options.textShaping !== 'browser' &&
        retained.append &&
        (await retained.append(requests, signal))
        ? retained
        : null
    }
    return this.#patchAtlas(retained, requests, signal)
  }

  /** Appends new glyphs into an analytic backend's SDF companion atlas in place. */
  async #acmp(
    atlas: SdfAtlas,
    requests: readonly GlyphRequest[],
    signal: AbortSignal,
  ): Promise<SdfAtlas | null> {
    const patched = await this.#patchAtlas(atlas, requests, signal)
    if (!patched) this.#fc = atlas
    return patched
  }

  /** Builds the Windfoil or Slug backend (and its SDF companion through `callbacks.buildAtlas`). */
  async #ab(
    snapshot: DomLayoutSnapshot,
    opts: DomSdfOptions,
    kind: 'windfoil' | 'slug',
    analytic: WindfoilOptions,
    forceAtlas: boolean,
    signal: AbortSignal,
    preloadAnalytic: Promise<typeof DomAnalyticModule> | null,
    callbacks: AnalyticBuildCallbacks,
  ): Promise<WindfoilBackend | null> {
    const am = await this.#lam(preloadAnalytic)
    throwIfAborted(signal)
    const res = await am.buildDomAnalyticBackend(
      this.renderer,
      this.source.ownerDocument,
      snapshot,
      opts,
      kind,
      analytic,
      this.#ga,
      this.#to,
      forceAtlas,
      signal,
      throwIfAborted,
      callbacks,
    )
    if (res.traced) this.#to = res.traced
    return res.retained
  }

  /** Updates or builds the analytic backend's text content. */
  async #aa(
    snapshot: DomLayoutSnapshot,
    backend: WindfoilBackend,
    opts: DomSdfOptions,
    tone: ResolvedTextTone | null,
    canUpdateInPlace: boolean,
    signal: AbortSignal,
    preloadAnalytic: Promise<typeof DomAnalyticModule> | null,
    patch?: SnapshotIncrementalPatch | null,
    patchMatchesPrev?: typeof SnapshotIncrementalModule.patchMatchesPrevSnapshot,
  ): Promise<AnalyticContentBundle | null> {
    const am = await this.#lam(preloadAnalytic)
    throwIfAborted(signal)
    // In-place writes can precede the awaited commit. A superseding rebuild must
    // refresh the whole geometry until #sw records the matching snapshot.
    if (canUpdateInPlace) this.#cm = false
    return am.applyAnalyticContent(
      snapshot,
      backend,
      opts,
      this.#m,
      tone,
      this.#c as AnalyticContentBundle | null,
      canUpdateInPlace,
      this.#em,
      signal,
      throwIfAborted,
      patch,
      patchMatchesPrev,
    )
  }

  /** The text tone, reused while the root's colours and the page backdrop hold. */
  #rt(
    snapshot: DomLayoutSnapshot,
    incrementalUsed: boolean,
    previousSnapshot: DomLayoutSnapshot | null,
  ): ResolvedTextTone | null {
    const opts = this.options
    const toneOpt = opts.tone
    const explicitModel = typeof toneOpt === 'object' && (toneOpt.model ?? 'auto') !== 'auto'
    const explicitBackdrop = typeof toneOpt === 'object' && (toneOpt.backdrop ?? 'auto') !== 'auto'
    const fixedTone =
      toneOpt === false ||
      (typeof toneOpt === 'object' && ('table' in toneOpt || (explicitModel && explicitBackdrop)))
    const rootStyle = fixedTone ? undefined : capturedRootStyles.get(snapshot.glyphs)?.[1]
    let rootModelSig: string | undefined
    const getRootModelSig = (): string =>
      (rootModelSig ??=
        !fixedTone && !explicitModel && rootStyle ? rootToneModelSignature(rootStyle) : '')
    const rootBg = rootStyle?.backgroundColor ?? ''
    const rootColor = rootStyle?.color ?? ''
    const sameRects =
      snapshot.rects.length === 0 ||
      (previousSnapshot !== null && snapshot.rects === previousSnapshot.rects)
    const canReuseTone =
      this.#ltr &&
      this.#lpb === this.pageBackdrop &&
      (fixedTone ||
        (sameRects &&
          rootStyle !== undefined &&
          rootBg === this.#lrb &&
          rootColor === this.#lrc &&
          (incrementalUsed ||
            ((explicitModel || getRootModelSig() === this.#lrm) &&
              (explicitBackdrop ||
                !this.pageBackdrop ||
                ((opts.includeRootBackground === false || snapshot.rects.length > 0) &&
                  hasOpaqueRootBackdrop(this.source.ownerDocument, rootStyle)))))))
    const tone = canReuseTone
      ? this.#lt
      : resolveDomTextTone(this.source, toneOpt, {
          glyphs: snapshot.glyphs,
          rects: snapshot.rects,
          rootRect:
            opts.includeRootBackground !== false ||
            (snapshot.rects.length > 0 &&
              this.source.matches(opts.rectSelector ?? DEFAULT_RECT_SELECTOR)),
          page: this.pageBackdrop,
          rootStyle,
        })
    if (fixedTone || rootStyle !== undefined) {
      this.#lt = tone
      this.#lpb = this.pageBackdrop
      this.#lrb = rootBg
      this.#lrc = rootColor
      this.#lrm = incrementalUsed && canReuseTone ? this.#lrm : getRootModelSig()
      this.#ltr = true
    } else {
      this.#ltr = false
    }
    return tone
  }

  /** Swaps the new content and backend in: returns the content now shown. */
  #sw(
    snapshot: DomLayoutSnapshot,
    nextContent: ContentBundle | AnalyticContentBundle | null,
    nextRetained: RetainedTextBackend,
    owns: boolean,
  ): ContentBundle | AnalyticContentBundle {
    if (this.#ht !== 0) {
      this.source.ownerDocument.defaultView?.clearTimeout(this.#ht)
      this.#ht = 0
    }
    const oldContent = this.#c
    let activeContent: ContentBundle | AnalyticContentBundle
    if (nextContent) {
      if (oldContent) (this.#renderBundle ?? this).remove(oldContent.g)
      if (
        !this.#renderBundle &&
        this.options.renderBundle &&
        (this.renderer.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend
      ) {
        // Cache the draw commands while keeping Three's transform and material checks active.
        // The shipped Three.js types omit the runtime BundleGroup.static property.
        let bundle: BundleGroup | Group
        if (typeof BundleGroup === 'function') {
          try {
            bundle = Object.assign(new BundleGroup(), { static: false })
          } catch {
            bundle = new Group()
          }
        } else {
          bundle = new Group()
        }
        this.#renderBundle = bundle
        this.#renderBundle.matrixAutoUpdate = false
        this.add(this.#renderBundle)
      }
      ;(this.#renderBundle ?? this).add(nextContent.g)
      this.#c = nextContent
      activeContent = nextContent
      this.#smMesh = (activeContent.g as { isGroup?: boolean }).isGroup ? null : activeContent.g
      this.#mp = undefined
    } else {
      activeContent = oldContent!
    }
    this.#ub(nextContent !== null)
    const reflowable = this.options.reflowable === true
    this.#r = nextRetained
    this.#o = owns
    this.snapshot = reflowable ? snapshot : null
    this.#ps = reflowable ? null : snapshot
    this.#rf = null
    this.#w = snapshot.width
    this.#h = snapshot.height
    this.#pa(activeContent.g, snapshot.width, snapshot.height)
    this.#as = snapshot.atlasSignature
    this.#cm = true
    return activeContent
  }

  #pa(obj: Object3D, width: number, height: number): void {
    const x = this.#ax === 0 || width === 0 ? 0 : -width * this.#ax
    const y = this.#ay === 0 || height === 0 ? 0 : -height * this.#ay
    if (obj.position.x !== x || obj.position.y !== y || obj.position.z !== 0) {
      obj.position.set(x, y, 0)
      obj.updateMatrix()
      this.#mp = undefined
    }
  }

  #oc(reason: DomTextChangeReason): void {
    const onChange = this.options.onChange
    if (!onChange || this.#d) return
    try {
      onChange(this, reason)
    } catch (error) {
      this.options.onError?.(error)
    }
  }

  #ub(force: boolean): void {
    const b = this.#renderBundle
    const c = this.#c
    if (!b || !c) return
    let s = `${c.tg.id}:${c.tg.instanceCount}:${c.m.id}`
    for (const x of c.g.children) s += `,${(x as Partial<Mesh>).geometry?.id ?? ''}`
    if (force || s !== this.#bg) {
      this.#bg = s
      if ('isBundleGroup' in b) b.needsUpdate = true
    }
  }

  /** After a commit: the SVG overlay, traced outlines' retention and the stats. */
  #cs(
    snapshot: DomLayoutSnapshot,
    previousSnapshot: DomLayoutSnapshot | null,
    nextRetained: RetainedTextBackend,
    activeContent: ContentBundle | AnalyticContentBundle,
    storageChanged: boolean,
    atlasBuildMs: number,
    layoutReadMs: number,
    geometryBuildMs: number,
  ): void {
    const opts = this.options
    if (opts.svg) this.#om()
    if (this.#to && snapshot.requests !== previousSnapshot?.requests) {
      this.#to.retain(snapshot.requests.map((request) => request.key))
    }
    const windfoil = isWindfoilBackend(nextRetained) ? nextRetained : null
    const atlas = windfoil ? windfoil.companion : (nextRetained as SdfAtlas)
    let gc: number,
      sc = 0,
      cg = 0,
      fb = 0,
      sk = 0
    if (activeContent.cs) {
      ;[gc, sc, cg, fb, sk] = activeContent.cs(snapshot)
    } else if (
      isDomSnapshot(snapshot) &&
      atlas?.colorLayer === undefined &&
      !opts.svg &&
      !snapshot.textShaping
    ) {
      gc = snapshot.glyphs.length
    } else {
      ;[gc, sc, cg, fb, sk] = countFallbackGlyphStats(snapshot, atlas)
    }
    if (storageChanged) {
      this.#sb = atlas ? sdfStorageBytes(atlas, opts.quality === 'high') : 0
    }
    this.#st = Object.freeze({
      atlasBuildMs,
      layoutReadMs,
      geometryBuildMs,
      glyphs: gc,
      shapes: sc,
      colorGlyphs: cg,
      fallbackGlyphs: fb,
      switchableGlyphs: sk,
      rects: snapshot.rects.length,
      lines: snapshot.lineCount,
      draws: (activeContent.g as { isGroup?: boolean }).isGroup
        ? activeContent.g.children.length
        : 1,
      atlasWidth: atlas?.width ?? 0,
      atlasHeight: atlas?.height ?? 0,
      textBackend: windfoil ? windfoil.kind : ('sdf' as const),
      atlasMode: atlas?.mode ?? null,
      textStorageBytes: (windfoil?.storageBytes ?? 0) + (atlas ? this.#sb : 0),
    })
  }

  /** Cancels the scheduled rebuild (frame or timer) and optionally the incremental cache's hydrate timer. */
  #ct(cancelHydrate = true): void {
    if ((this.#f | this.#t | (cancelHydrate ? this.#ht : 0)) === 0) return
    const view = this.source.ownerDocument.defaultView
    if (!view) return
    if (this.#f !== 0) view.cancelAnimationFrame(this.#f)
    if (this.#t !== 0) view.clearTimeout(this.#t)
    if (cancelHydrate && this.#ht !== 0) {
      view.clearTimeout(this.#ht)
      this.#ht = 0
    }
    this.#f = this.#t = 0
  }

  /** Fills the incremental snapshot cache: on microtask after an edit, 100 ms after a first build. */
  #hy(hadPrevious: boolean): void {
    const opts = this.options
    const committedSnap = this.#ps ?? this.snapshot
    if (
      committedSnap &&
      committedSnap.blocks.length >= 1 &&
      (committedSnap.blocks.length === 1 || pendingMultiRoots.has(committedSnap))
    ) {
      const hydrate = (): void => {
        const run = (mod: typeof SnapshotIncrementalModule | null): void => {
          if (
            !this.#d &&
            committedSnap === (this.#ps ?? this.snapshot) &&
            mod &&
            !mod.hasIncrementalCache(committedSnap)
          ) {
            mod.hydrateIncrementalCache(committedSnap, this.source, opts)
          }
        }
        if (this.#im) run(this.#im)
        else {
          this.#ic ??= import('./snapshotIncremental.js')
            .then((mod) => (this.#im = mod))
            .catch(() => null)
          void this.#ic.then(run)
        }
      }
      const view = this.source.ownerDocument.defaultView
      if (!hadPrevious && view && typeof view.setTimeout === 'function') {
        if (this.#ht !== 0) view.clearTimeout(this.#ht)
        this.#ht = view.setTimeout(() => {
          this.#ht = 0
          hydrate()
        }, 100)
      } else {
        queueMicrotask(hydrate)
      }
    }
  }

  #sr(forceAtlas = false, lazy = false): void {
    if (this.#d) return
    this.#fa ||= forceAtlas
    const view = this.source.ownerDocument.defaultView
    if (!view) return
    if (lazy && this.#f === 0) {
      const nowMs = now()
      if (this.#t !== 0) view.clearTimeout(this.#t)
      else this.#dl = nowMs + ATTRIBUTE_MAX_WAIT_MS
      const delay = Math.min(ATTRIBUTE_DEBOUNCE_MS, Math.max(0, this.#dl - nowMs))
      this.#t = view.setTimeout(() => {
        this.#t = 0
        this.#rr()
      }, delay)
      return
    }
    if (this.#t !== 0) {
      view.clearTimeout(this.#t)
      this.#t = 0
    }
    if (this.#f !== 0) return
    this.#f = view.requestAnimationFrame(() => {
      this.#f = 0
      this.#rr()
    })
  }

  #rr(): void {
    const atlas = this.#fa
    this.#fa = false
    this.#fo = true
    void this.rebuild({ atlas }).catch((error: unknown) => {
      if (error instanceof DOMException && error.name === 'AbortError') return
      this.options.onError?.(error)
    })
  }

  #invalidateHints(): void {
    this.#dhInvalid = true
    this.#dh = null
  }

  #recordMutations(records: readonly MutationRecord[]): void {
    if (this.#dhInvalid) return
    const add = (n: Node): void => {
      ;(this.#dh ??= new Set()).add(n)
    }
    for (const record of records) {
      const target = record.target as Node | undefined
      if (record.type === 'characterData') {
        const parent = target?.parentElement
        if (target?.nodeType === 3 && parent) {
          add(parent)
          continue
        }
      } else if (
        record.type === 'childList' &&
        target?.nodeType === 1 &&
        target !== this.source &&
        (record as Partial<MutationRecord>).addedNodes?.length === 1 &&
        ((record as Partial<MutationRecord>).removedNodes?.length ?? 2) <= 1
      ) {
        const added = record.addedNodes[0]
        const removed = record.removedNodes[0]
        const fc = target.firstChild
        if (
          added?.nodeType === 3 &&
          (removed === undefined || removed.nodeType === 3) &&
          fc !== null &&
          fc === target.lastChild &&
          fc.nodeType === 3
        ) {
          add(target)
          continue
        }
      } else if (
        record.type === 'attributes' &&
        target?.nodeType === 1 &&
        (record.attributeName === 'style' || record.attributeName === 'class')
      ) {
        add(target)
        continue
      }
      this.#invalidateHints()
      return
    }
  }

  #co(): void {
    if (this.options.observe === false || this.#d) return
    const view = this.source.ownerDocument.defaultView
    if (!view) return

    let ro: number[] | undefined
    this.#ro = new ResizeObserver((entries) => {
      const e = entries[entries.length - 1] as Partial<ResizeObserverEntry> | undefined
      const b = e?.borderBoxSize?.[0]
      const r = e?.contentRect
      if (b || r) {
        const v = [b?.inlineSize ?? -1, b?.blockSize ?? -1, r?.width ?? -1, r?.height ?? -1]
        if (ro && v.every((n, i) => Math.abs(n - ro![i]!) <= 0.01)) return
        ro = v
      }
      this.#roDirty = true
      this.#sr()
    })
    this.#ro.observe(this.source)
    this.#mo = new MutationObserver((records) => {
      this.#recordMutations(records)
      this.#sr(
        false,
        records.every((record) => record.type === 'attributes'),
      )
    })
    this.#om()

    const fonts = this.source.ownerDocument.fonts as FontFaceSet | undefined
    if (fonts) {
      const onFontsLoaded = (): void => {
        this.#to?.clear()
        this.#invalidateHints()
        this.#sr(true)
      }
      fonts.addEventListener('loadingdone', onFontsLoaded)
      this.#uf = () => {
        fonts.removeEventListener('loadingdone', onFontsLoaded)
      }
    }
  }

  #om(): void {
    const observer = this.#mo
    if (!observer) return
    observer.disconnect()
    const options = { attributes: true, characterData: true, childList: true, subtree: true }
    observer.observe(this.source, options)
    if (this.options.svg) this.#sm?.observeSvgUses(observer, this.source, options)
  }

  override dispose(): void {
    if (this.#d) return
    this.#d = true
    this.#g++
    this.#a?.abort(abortError('The DOM SDF instance was disposed'))
    this.#ct()
    this.#ro?.disconnect()
    this.#mo?.disconnect()
    this.#uf?.()
    if (this.#c) {
      ;(this.#renderBundle ?? this).remove(this.#c.g)
      this.#c.d()
    }
    if (this.#renderBundle) {
      this.#renderBundle.removeFromParent()
      this.#renderBundle.dispose()
      this.#renderBundle = null
    }
    if (this.#o) this.#r?.dispose()
    this.#to?.clear()
    this.#rf = null
    this.#a =
      this.#ro =
      this.#mo =
      this.#uf =
      this.#c =
      this.#r =
      this.#to =
      this.#fc =
      this.snapshot =
      this.#ps =
        null
    this.#f = this.#t = this.#ht = this.#w = this.#h = this.#sb = 0
    this.#o = this.#cm = this.#ltr = this.#dhInvalid = this.#roDirty = this.#gg = this.#in = false
    this.#dh = null
    this.#bg = ''
    this.#lt = null
    this.#lrb = this.#lrc = ''
    this.#apm = null
    this.#im = null
    this.#ic = undefined
    this.#smMesh = null
    this.#mp = undefined
    this.#mx = NaN
    this.#as = ''
    this.#st = EMPTY_STATS
    this.source.classList.remove('sdf-selectable')
    this.clear()
    super.dispose()
  }
}
