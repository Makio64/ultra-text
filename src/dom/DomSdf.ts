import {
  Group,
  Mesh,
  WebGPUBackend,
  type InstancedBufferGeometry,
  type WebGPURenderer,
} from 'three/webgpu'

import type * as AppendAtlas from '../atlas/appendAtlas.js'
import { buildSdfAtlas } from '../atlas/buildAtlas.js'
import type { PreparedCpuWorker } from '../atlas/cpuWorker.js'
import { prepareAtlasPasses } from '../atlas/gpuAtlas.js'
import { isColorCandidate, rasterizeGlyphAtlas, type RasterizeOptions } from '../atlas/rasterize.js'
import { isAnimatedMotion, type GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { SdfTextMaterial } from '../text/SdfTextMaterial.js'
import {
  createGlyphGeometry,
  glyphContentFits,
  updateGlyphContent,
  updateGlyphGeometry,
} from '../text/glyphGeometry.js'
import { hasDecorations, isDomSnapshot, needsRunMotion } from '../text/geometryUtils.js'
import type * as ReflowModule from '../text/reflow.js'
import type { ReflowState } from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSdfStats,
  SdfAtlas,
  SdfDropShadowOptions,
  SdfMotionOptions,
  SdfOutlineOptions,
  WindfoilOptions,
} from '../types.js'
import type * as SlugRuntime from '../slug/runtime.js'
import type * as WindfoilRuntime from '../windfoil/runtime.js'
import type { WindfoilBackend } from '../windfoil/runtime.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { TracedOutlines } from '../windfoil/tracedOutlines.js'
import type { AnalyticContentBundle } from './domAnalytic.js'
import type * as DomAnalyticModule from './domAnalytic.js'
import type { ContentExtrasController, StagedExtras } from './domExtras.js'
import type * as DomExtrasModule from './domExtras.js'
import type * as SvgCaptureModule from './svgCapture.js'
import { DEFAULT_RECT_SELECTOR, withImmutableCapture } from './markup.js'
import { collectDomSnapshot } from './snapshot.js'
import { snapshotsEqual } from './snapshotsEqual.js'
import { resolveDomTextTone } from './tone.js'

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

function isWindfoilBackend(backend: RetainedTextBackend): backend is WindfoilBackend {
  return 'kind' in backend
}

function isWebGpuSlugCapable(renderer: WebGPURenderer): boolean {
  const backend = renderer.backend as
    | {
        readonly isWebGPUBackend?: boolean
        readonly device?: { readonly limits?: { readonly maxVertexBuffers?: number } }
      }
    | undefined
  return (
    !!backend &&
    (backend.isWebGPUBackend === true || backend instanceof WebGPUBackend) &&
    ((
      backend as {
        readonly device?: { readonly limits?: { readonly maxVertexBuffers?: number } }
      }
    ).device?.limits?.maxVertexBuffers ?? 8) >= 7
  )
}

function sdfStorageBytes(atlas: SdfAtlas, mipmaps: boolean): number {
  const count = (w: number, h: number, bpp: number): number =>
    w * h * bpp + (mipmaps && (w > 1 || h > 1) ? count(w >> 1 || 1, h >> 1 || 1, bpp) : 0)
  return (
    count(atlas.width, atlas.height, 1) +
    (atlas.colorLayer ? count(atlas.width, atlas.colorLayer.height, 4) : 0)
  )
}

interface ContentBundle {
  readonly g: Group
  readonly m: GlyphTextMaterial
  readonly tg: InstancedBufferGeometry
  readonly a: boolean
  sm(change: SdfMotionOptions, live: SdfMotionOptions): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: SdfAtlas, motion: SdfMotionOptions): void
  rg(geometry: InstancedBufferGeometry): void
  u(
    snapshot: DomLayoutSnapshot,
    backend: SdfAtlas,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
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

function prepareCpuAtlas(cpuWorker: boolean | undefined): Promise<PreparedCpuWorker | null> | null {
  const useWorker = cpuWorker !== false && typeof Worker !== 'undefined'
  void import('../atlas/cpuAtlas.js')
    .then((mod) => (useWorker ? undefined : mod.loadCpuEncoder()))
    .catch(() => null)
  return useWorker
    ? import('../atlas/cpuWorker.js')
        .then(({ prepareCpuWorker }) => prepareCpuWorker())
        .catch(() => null)
    : null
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
    if (g.glyphKey !== pg.glyphKey || g.z !== pg.z || g.switchEm !== pg.switchEm) return false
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
): ContentBundle {
  // Every text material shows the tone this capture resolved, not the caller's option.
  const materialOptions = { ...options, tone: tone ?? (false as const) }
  const group = new Group()
  group.name = 'ultra-text generated DOM content'
  group.matrixAutoUpdate = false
  group.updateMatrix()

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  const materialMotion = (live: SdfMotionOptions): SdfMotionOptions | false =>
    animated ? live : false
  const { geometry: glyphGeometry, maxSequence } = createGlyphGeometry(snapshot, backend, strength)
  let prevSnapshot: DomLayoutSnapshot | null = snapshot
  let prevBackend: SdfAtlas | null = backend
  let prevAtlasSize = backend.glyphs.size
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
  const glyphDrawable = (retained: SdfAtlas, key: string): boolean => retained.glyphs.has(key)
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
  const setTone = (next: ResolvedTextTone | null): boolean => textMaterial.setTone(next)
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
      prevSnapshot = null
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
      prevSnapshot = null
      swapGeometry(text, geometry)
    },
    u(
      nextSnapshot: DomLayoutSnapshot,
      nextBackend: SdfAtlas,
      liveMotion: SdfMotionOptions,
      nextTone?: ResolvedTextTone | null,
    ) {
      if (
        nextTone !== undefined &&
        (!toneFits(nextTone) || animated !== isAnimatedMotion(liveMotion))
      )
        return false
      if (runMotion !== needsRunMotion(nextSnapshot)) return false
      if (colorEnabled !== usesColor(nextSnapshot)) return false
      if (
        ce
          ? !ce.fitsLayout(nextSnapshot)
          : nextSnapshot.rects.length > 0 || hasDecorations(nextSnapshot)
      ) {
        return false
      }
      const strength = liveMotion.strength ?? 18
      const drawable = (key: string): boolean => glyphDrawable(nextBackend, key)
      const decorationsFit = ce ? ce.decorationsFit(nextSnapshot, drawable) : true
      const glyphsFit =
        decorationsFit &&
        glyphContentFits(
          text.geometry,
          nextSnapshot,
          nextBackend,
          undefined,
          !nextSnapshot.textShaping && !options.svg,
        )
      let built: { geometry: InstancedBufferGeometry; maxSequence: number } | null = null
      let stagedExtras: StagedExtras | null = null
      const releaseStaged = (): void => {
        built?.geometry.dispose()
        stagedExtras?.dispose()
      }
      try {
        if (!glyphsFit) built = createGlyphGeometry(nextSnapshot, nextBackend, strength)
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
        const geometryOnly = canUpdateGeometryOnly(
          prevSnapshot,
          nextSnapshot,
          prevBackend,
          nextBackend,
          prevAtlasSize,
        )
        let maxSequence = geometryOnly
          ? updateGlyphGeometry(text.geometry, nextSnapshot, nextBackend, strength)
          : null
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
        textMaterial.maxSequence.value = maxSequence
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

export class DomSdf extends Group {
  readonly renderer: WebGPURenderer
  readonly source: HTMLElement
  readonly options: Readonly<DomSdfOptions>
  protected readonly pageBackdrop: boolean = true

  #r: RetainedTextBackend | null = null
  #o = false
  #c: ContentBundle | AnalyticContentBundle | null = null
  #a: AbortController | null = null
  #g = 0
  #d = false
  #f = 0
  #t = 0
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
  #as = ''
  #ps: DomLayoutSnapshot | null = null
  #cm = false
  #ga = false
  #gp = false
  #apm: typeof AppendAtlas | null = null
  #ac: Promise<typeof AppendAtlas | null> | undefined
  #sb = 0
  #st: Readonly<DomSdfStats> = EMPTY_STATS
  #m: SdfMotionOptions
  #to: TracedOutlines | null = null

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
    this.options = Object.freeze(copy)
    this.#m = { ...options.motion }
    if (options.selectable) this.source.classList.add('sdf-selectable')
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
    this.#m = motion
    return this
  }

  reflow(width: number): this {
    if (this.#d) throw new Error('DomSdf.reflow: this instance is disposed')
    const rm = this.#rm
    if (!this.snapshot || !rm) {
      throw new Error('DomSdf.reflow: create the instance with reflowable: true first')
    }
    if (!this.#r || !this.#c) return this
    const retained = this.#r
    const content = this.#c
    const started = now()
    let reflowedWidth: number
    let reflowedHeight: number
    let reflowedLines: number
    if (isWindfoilBackend(retained)) {
      const res = this.#am!.reflowAnalytic(
        this.snapshot,
        retained,
        content as AnalyticContentBundle,
        width,
        this.#m,
        rm,
        this.#rf,
      )
      this.#rf = res.state
      reflowedWidth = res.width
      reflowedHeight = res.height
      reflowedLines = res.lines
    } else {
      const reflowed = rm.reflowSnapshotWithState(
        this.snapshot,
        width,
        (this.#rf ??= rm.createReflowState(this.snapshot)),
      )
      const sdfContent = content as ContentBundle
      const strength = this.#m.strength ?? 18
      let maxSequence = updateGlyphGeometry(sdfContent.tg, reflowed, retained, strength)
      if (maxSequence === null) {
        const built = createGlyphGeometry(reflowed, retained, strength)
        sdfContent.rg(built.geometry)
        maxSequence = built.maxSequence
      }
      sdfContent.m.maxSequence.value = maxSequence
      sdfContent.ud(reflowed, retained, this.#m)
      reflowedWidth = reflowed.width
      reflowedHeight = reflowed.height
      reflowedLines = reflowed.lineCount
    }
    this.#cm = false
    this.#ps = null
    this.#w = reflowedWidth
    this.#h = reflowedHeight
    this.#st = Object.freeze({
      ...this.#st,
      lines: reflowedLines,
      layoutReadMs: 0,
      atlasBuildMs: 0,
      geometryBuildMs: now() - started,
    })
    return this
  }

  async rebuild(rebuildOptions: DomSdfRebuildOptions = {}): Promise<void> {
    if (this.#d) throw new Error('DomSdf.rebuild: this instance is disposed')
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
    let reflowPromise: Promise<unknown> | null = null
    try {
      const opts = this.options
      const requestedBackend = opts.textBackend ?? 'sdf'
      const mayAutoAnalytic = requestedBackend === 'auto'
      const initialAnalytic =
        requestedBackend === 'slug' ? (opts.slug ?? opts.windfoil) : opts.windfoil
      const initialSharedAtlas =
        requestedBackend === 'windfoil' || requestedBackend === 'slug'
          ? undefined
          : opts.sharedAtlas
      const explicitSdfNeeds =
        opts.textShaping === 'browser' ||
        opts.outline !== undefined ||
        opts.dropShadow !== undefined ||
        (initialAnalytic?.sdfBelowPx !== undefined && initialAnalytic.sdfBelowPx > 0) ||
        (initialAnalytic?.fallback !== undefined && initialAnalytic.fallback !== 'error')
      const autoKnowsSlug =
        mayAutoAnalytic && this.renderer.initialized && isWebGpuSlugCapable(this.renderer)
      const mayBuildSdf =
        requestedBackend === 'sdf' || (mayAutoAnalytic && !autoKnowsSlug) || explicitSdfNeeds
      const prewarm = mayBuildSdf && !this.#r && !initialSharedAtlas
      if (prewarm && opts.atlasMode === 'cpu') {
        preparedWorkerPromise = prepareCpuAtlas(opts.cpuWorker)
      }
      if (opts.reflowable === true && !this.#rm) {
        reflowPromise = import('../text/reflow.js').then((mod) => {
          this.#rm = mod
        })
      }

      // The atlas passes' compile is the longest pole of a cold build, so it starts before the
      // first await: the device compiles them while this call reads the DOM. The later
      // `prewarmGpu()` still covers a renderer that only initialises after that await.
      if (
        prewarm &&
        opts.atlasMode !== 'cpu' &&
        this.renderer.initialized &&
        !controller.signal.aborted
      ) {
        const backend = this.renderer.backend as { readonly isWebGPUBackend?: boolean } | undefined
        if (backend?.isWebGPUBackend === true && !this.#gp) {
          this.#gp = true
          prepareAtlasPasses(
            this.renderer,
            opts.padding,
            opts.quality === 'high',
            controller.signal,
          )
        }
      }

      let preloadAnalytic: Promise<typeof DomAnalyticModule> | null = null
      let preloadBackend: Promise<typeof SlugRuntime | typeof WindfoilRuntime | null> | null = null
      let preloadTraced: Promise<typeof TracedOutlinesModule | null> | null = null
      if (
        (requestedBackend === 'slug' || requestedBackend === 'windfoil') &&
        opts.textShaping !== 'browser'
      ) {
        if (!this.#am) {
          preloadAnalytic = import('./domAnalytic.js').then((m) => (this.#am = m))
          void preloadAnalytic.catch(() => undefined)
        }
        preloadBackend = (
          requestedBackend === 'slug'
            ? import('../slug/runtime.js')
            : import('../windfoil/runtime.js')
        ).catch(() => null)
        if (!initialAnalytic?.outlineProvider && !this.#to) {
          preloadTraced = import('../windfoil/tracedOutlines.js').catch(() => null)
        }
      }

      await Promise.resolve()
      guard()

      let backendKind: 'sdf' | 'windfoil' | 'slug'
      if (mayAutoAnalytic) {
        if (!this.renderer.initialized && typeof this.renderer.init === 'function') {
          await this.renderer.init()
          guard()
        }
        backendKind = isWebGpuSlugCapable(this.renderer) ? 'slug' : 'sdf'
      } else {
        backendKind = requestedBackend
      }
      const isAnalyticOption = backendKind === 'windfoil' || backendKind === 'slug'
      const analytic: WindfoilOptions =
        mayAutoAnalytic && backendKind === 'slug'
          ? {
              ...opts.windfoil,
              ...opts.slug,
              sdfBelowPx: opts.slug?.sdfBelowPx ?? opts.windfoil?.sdfBelowPx ?? opts.bakeSize ?? 96,
              fallback: 'sdf-glyphs',
            }
          : ((backendKind === 'slug' ? (opts.slug ?? opts.windfoil) : opts.windfoil) ?? {})

      const gpuUpload =
        opts.atlasMode !== 'cpu' &&
        this.renderer.initialized &&
        (this.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true
      const prewarmGpu = (): void => {
        if (gpuUpload && !this.#gp && !this.#d && !controller.signal.aborted) {
          this.#gp = true
          prepareAtlasPasses(
            this.renderer,
            opts.padding,
            opts.quality === 'high',
            controller.signal,
          )
        }
      }
      if (prewarm) prewarmGpu()
      if (isAnalyticOption && opts.textShaping !== 'browser') {
        if (!this.#am && !preloadAnalytic) {
          preloadAnalytic = import('./domAnalytic.js').then((m) => (this.#am = m))
        }
        preloadBackend ??= (
          backendKind === 'slug' ? import('../slug/runtime.js') : import('../windfoil/runtime.js')
        ).catch(() => null)
        if (!analytic.outlineProvider && !this.#to && !preloadTraced) {
          preloadTraced = import('../windfoil/tracedOutlines.js').catch(() => null)
        }
      }
      const svgPromise =
        opts.svg && !this.#sm ? import('./svgCapture.js').then((m) => (this.#sm = m)) : null

      const layoutStarted = now()
      const snapshot = await withImmutableCapture(() => collectDomSnapshot(this.source, opts))
      const resolvedOpts: ResolvedEffectsOptions =
        opts.dropShadow === 'css' || opts.outline === 'css'
          ? {
              ...opts,
              dropShadow: opts.dropShadow === 'css' ? snapshot.dropShadow : opts.dropShadow,
              outline: opts.outline === 'css' ? snapshot.outline : opts.outline,
            }
          : (opts as ResolvedEffectsOptions)
      const tone = resolveDomTextTone(this.source, opts.tone, {
        glyphs: snapshot.glyphs,
        rects: snapshot.rects,
        rootRect:
          opts.includeRootBackground !== false ||
          (snapshot.rects.length > 0 &&
            this.source.matches(opts.rectSelector ?? DEFAULT_RECT_SELECTOR)),
        page: this.pageBackdrop,
      })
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

      let bitmap: boolean | undefined
      const atlasCovers = (atlas: SdfAtlas): boolean => {
        if (opts.colorGlyphs === 'none') {
          bitmap ??= snapshot.requests.some((request) => request.shape?.bitmap)
        }
        return snapshot.requests.every((request) => {
          const slot = atlas.glyphs.get(request.key)
          return (
            slot !== undefined &&
            !(opts.colorGlyphs === 'none' && bitmap && !request.shape && slot.color) &&
            (!isColorCandidate(request, opts.colorGlyphs) || slot.color !== undefined)
          )
        })
      }
      const retained = this.#r
      const previousSnapshot = this.#ps ?? this.snapshot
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
        rebuildOptions.atlas !== true &&
        !needsAnalyticUnderlay &&
        retained !== null &&
        (this.#as === snapshot.atlasSignature ||
          (isWindfoilBackend(retained)
            ? snapshot.requests.every((request) => retained.covers(request.key))
            : atlasCovers(retained)))
      const canCheckSame = canReuseRetainedText && this.#c !== null && this.#cm
      if (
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
        if (svgPromise) await svgPromise
        if (opts.svg) this.#om()
        return
      }

      let atlasBuildMs = 0
      const sharedAtlas = isAnalyticOption ? undefined : opts.sharedAtlas
      const sharedCovers = sharedAtlas !== undefined && atlasCovers(sharedAtlas)
      if (canReuseRetainedText) {
        nextRetained = retained
      } else if (sharedCovers) {
        nextRetained = sharedAtlas
        ownsNextRetained = false
      } else {
        const atlasStarted = now()
        // Beside a partial shared atlas, the worker still starts before the raster it waits for.
        if (sharedAtlas && !retained && opts.atlasMode === 'cpu') {
          preparedWorkerPromise = prepareCpuAtlas(opts.cpuWorker)
        }
        if (
          isAnalyticOption &&
          opts.textShaping !== 'browser' &&
          rebuildOptions.atlas !== true &&
          retained !== null &&
          isWindfoilBackend(retained) &&
          retained.append &&
          (await retained.append(snapshot.requests, controller.signal))
        ) {
          appended = true
          nextRetained = retained
        } else {
          const appendTo =
            !isAnalyticOption &&
            rebuildOptions.atlas !== true &&
            this.#o &&
            retained &&
            !isWindfoilBackend(retained)
              ? retained
              : null
          const chunk = appendTo
            ? (this.#apm ??
              (await (this.#ac ??= import('../atlas/appendAtlas.js')
                .then((mod) => (this.#apm = mod))
                .catch(() => null))))
            : null
          if (appendTo && chunk) {
            this.#ga = true
            nextRetained = await chunk.appendGlyphs(
              this.renderer,
              this.source.ownerDocument,
              appendTo,
              snapshot.requests,
              opts,
              controller.signal,
            )
            appended = !!nextRetained
          }
        }
        const previousAtlas =
          rebuildOptions.atlas !== true &&
          retained !== null &&
          !isWindfoilBackend(retained) &&
          retained !== opts.sharedAtlas
            ? retained
            : undefined
        const buildAtlas = async (
          requests: DomLayoutSnapshot['requests'],
          signal: AbortSignal,
          appendable?: RasterizeOptions['appendable'],
          allowProvisional = false,
        ): Promise<SdfAtlas> => {
          prewarmGpu()
          const rasterOptions: RasterizeOptions = {
            signal,
            previousAtlas,
            appendable,
            ...(gpuUpload ? { gpuUpload, deferColorBleed: true } : {}),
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
            if (allowProvisional && gpuUpload && opts.quality !== 'high') {
              return await buildSdfAtlas(
                this.renderer,
                raster,
                atlasOptions,
                {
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
                },
                preparedWorkerPromise ?? undefined,
              )
            }
            return await (preparedWorkerPromise
              ? buildSdfAtlas(this.renderer, raster, atlasOptions, undefined, preparedWorkerPromise)
              : buildSdfAtlas(this.renderer, raster, atlasOptions))
          } finally {
            raster.canvas.width = 0
            raster.canvas.height = 0
          }
        }
        if (
          !appended &&
          (backendKind === 'windfoil' || backendKind === 'slug') &&
          opts.textShaping !== 'browser'
        ) {
          if (rebuildOptions.atlas === true) this.#ga = false
          else if (retained !== null) this.#ga = true
          const am = this.#am ?? (this.#am = await (preloadAnalytic ?? import('./domAnalytic.js')))
          throwIfAborted(controller.signal)
          const res = await am.buildDomAnalyticBackend(
            this.renderer,
            this.source.ownerDocument,
            snapshot,
            resolvedOpts as DomSdfOptions,
            backendKind,
            analytic,
            this.#ga,
            this.#to,
            rebuildOptions.atlas === true,
            controller.signal,
            throwIfAborted,
            {
              preloadBackend,
              preloadTraced,
              loadTraced: () => import('../windfoil/tracedOutlines.js'),
              buildAtlas,
            },
          )
          if (res.traced) this.#to = res.traced
          nextRetained = res.retained
        }
        if (!appended) {
          nextRetained ??= await buildAtlas(
            snapshot.requests,
            controller.signal,
            this.#ga ? 'headroom' : true,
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
        await ensureLazyMods()
        const geometryStarted = now()
        if (isWindfoilBackend(nextRetained)) {
          nextRetained.setGlyphEm(!!tone?.dilationPx)
          const am = this.#am ?? (this.#am = await (preloadAnalytic ?? import('./domAnalytic.js')))
          throwIfAborted(controller.signal)
          const analyticBundle = this.#c as AnalyticContentBundle | null
          const updatedInPlace =
            !effectsChanged &&
            (canReuseRetainedText || appended) &&
            (analyticBundle?.u(snapshot, nextRetained, this.#m, tone) ?? false)
          if (!updatedInPlace) {
            const extra =
              nextRetained.companion || nextRetained.color ? await am.loadMixedExtras() : undefined
            throwIfAborted(controller.signal)
            nextContent = am.createAnalyticContent(
              snapshot,
              nextRetained,
              resolvedOpts as DomSdfOptions,
              this.#m,
              tone,
              extra?.createExtraTextParts,
              this.#em,
            )
          }
        } else {
          const sdfBundle = this.#c as ContentBundle | null
          const updatedInPlace =
            !effectsChanged &&
            (canReuseRetainedText || appended) &&
            (sdfBundle?.u(snapshot, nextRetained, this.#m, tone) ?? false)
          if (!updatedInPlace) {
            nextContent = createContent(
              snapshot,
              nextRetained,
              resolvedOpts,
              this.#m,
              tone,
              this.#em,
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
      let activeContent: ContentBundle | AnalyticContentBundle
      if (nextContent) {
        if (oldContent) this.remove(oldContent.g)
        this.add(nextContent.g)
        this.#c = nextContent
        activeContent = nextContent
      } else {
        activeContent = oldContent!
      }
      const ownedPrevious = this.#o
      this.#r = nextRetained
      this.#o = canReuseRetainedText || appended ? ownedPrevious : ownsNextRetained
      this.snapshot = opts.reflowable === true ? snapshot : null
      this.#ps = opts.reflowable === true ? null : snapshot
      this.#rf = null
      this.#w = snapshot.width
      this.#h = snapshot.height
      this.#as = snapshot.atlasSignature
      this.#cm = true
      if (opts.svg) this.#om()
      this.#to?.retain(snapshot.requests.map((request) => request.key))
      const windfoil = isWindfoilBackend(nextRetained) ? nextRetained : null
      const atlas = windfoil ? windfoil.companion : (nextRetained as SdfAtlas)
      let glyphCount = 0
      let shapeCount = 0
      let colorGlyphCount = 0
      let fallbackGlyphCount = 0
      let switchableGlyphCount = 0
      if (windfoil && this.#am) {
        ;[glyphCount, shapeCount, colorGlyphCount, fallbackGlyphCount, switchableGlyphCount] =
          this.#am.countAnalyticStats(snapshot, windfoil)
      } else if (
        isDomSnapshot(snapshot) &&
        atlas?.colorLayer === undefined &&
        !opts.svg &&
        !snapshot.textShaping
      ) {
        glyphCount = snapshot.glyphs.length
      } else {
        const glyphs = atlas?.glyphs
        let prevKey: string | undefined
        let prevColor = false
        for (const glyph of snapshot.glyphs) {
          if (glyph.shapeGroup !== undefined) {
            shapeCount++
          } else {
            glyphCount++
            if (glyphs) {
              const key = glyph.glyphKey
              const isCol =
                key === prevKey
                  ? prevColor
                  : ((prevKey = key), (prevColor = !!glyphs.get(key)?.color))
              if (isCol) colorGlyphCount++
            }
          }
        }
      }
      if (nextRetained !== oldRetained || appended) {
        this.#sb = atlas ? sdfStorageBytes(atlas, opts.quality === 'high') : 0
      }
      this.#st = Object.freeze({
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        glyphs: glyphCount,
        shapes: shapeCount,
        colorGlyphs: colorGlyphCount,
        fallbackGlyphs: fallbackGlyphCount,
        switchableGlyphs: switchableGlyphCount,
        rects: snapshot.rects.length,
        lines: snapshot.lineCount,
        draws: activeContent.g.children.length,
        atlasWidth: atlas?.width ?? 0,
        atlasHeight: atlas?.height ?? 0,
        textBackend: windfoil ? windfoil.kind : ('sdf' as const),
        atlasMode: atlas?.mode ?? null,
        textStorageBytes: (windfoil?.storageBytes ?? 0) + (atlas ? this.#sb : 0),
      })
      nextContent = null
      ownsNextRetained = false
      if (oldContent && oldContent !== activeContent) oldContent.d()
      if (oldRetained && oldRetained !== nextRetained && ownedPrevious && !appended) {
        oldRetained.dispose()
      }
    } catch (error) {
      staged.content?.d()
      nextContent?.d()
      if (ownsNextRetained) nextRetained?.dispose()
      throw error
    } finally {
      void preparedWorkerPromise?.then((worker) => worker?.dispose())
      externalSignal?.removeEventListener('abort', forwardAbort)
      if (this.#a === controller) this.#a = null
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
    void this.rebuild({ atlas }).catch((error: unknown) => {
      if (error instanceof DOMException && error.name === 'AbortError') return
      this.options.onError?.(error)
    })
  }

  #co(): void {
    if (this.options.observe === false || this.#d) return
    const view = this.source.ownerDocument.defaultView
    if (!view) return

    this.#ro = new ResizeObserver(() => {
      this.#sr()
    })
    this.#ro.observe(this.source)
    this.#mo = new MutationObserver((records) => {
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
    const view = this.source.ownerDocument.defaultView
    if (view && this.#f !== 0) view.cancelAnimationFrame(this.#f)
    if (view && this.#t !== 0) view.clearTimeout(this.#t)
    this.#ro?.disconnect()
    this.#mo?.disconnect()
    this.#uf?.()
    if (this.#c) {
      this.remove(this.#c.g)
      this.#c.d()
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
      this.snapshot =
      this.#ps =
        null
    this.#f = this.#t = this.#w = this.#h = this.#sb = 0
    this.#o = this.#cm = false
    this.#apm = null
    this.#as = ''
    this.#st = EMPTY_STATS
    this.source.classList.remove('sdf-selectable')
    this.clear()
    super.dispose()
  }
}
