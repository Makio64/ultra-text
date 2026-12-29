import {
  Group,
  Mesh,
  type InstancedBufferGeometry,
  type Object3D,
  type WebGPURenderer,
} from 'three/webgpu'

import {
  APPEND_FAST,
  buildStandaloneSlugBackend,
  type StandaloneSlugBackend,
} from '../slug/standaloneRuntime.js'
import { hasDecorations, needsRunMotion } from '../text/geometryUtils.js'
import { isAnimatedMotion, type GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import type * as ReflowModule from '../text/reflow.js'
import type { ReflowState } from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSlugOptions,
  DomSlugRebuildOptions,
  DomSlugStats,
  DomTextChangeReason,
  SdfMotionOptions,
} from '../types.js'
import { throwIfAborted } from '../windfoil/abortable.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { PrewarmedTraceWorkers, TracedOutlines } from '../windfoil/tracedOutlines.js'
import type * as DomExtrasModule from './domExtras.js'
import type { ContentExtrasController, StagedExtras } from './domExtras.js'
import { lateFonts, readFirstLayout } from './fontCanvas.js'
import { DEFAULT_RECT_SELECTOR, resolveAnchorFactor, withImmutableCapture } from './markup.js'
import { collectDomSnapshot } from './snapshot.js'
import { snapshotsEqual } from './snapshotsEqual.js'
import type * as SvgCaptureModule from './svgCapture.js'
import { capturedRootStyles, resolveDomTextTone } from './tone.js'

const EMPTY_SLUG_STATS: Readonly<DomSlugStats> = Object.freeze({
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
  textBackend: 'slug',
  atlasMode: null,
  textStorageBytes: 0,
})

const ATTRIBUTE_DEBOUNCE_MS = 80
const ATTRIBUTE_MAX_WAIT_MS = 320

interface SlugContentBundle {
  readonly g: Group
  readonly m: GlyphTextMaterial
  readonly tg: InstancedBufferGeometry
  sm(
    change: SdfMotionOptions,
    live: SdfMotionOptions,
    snapshot?: DomLayoutSnapshot | null,
    backend?: StandaloneSlugBackend | null,
  ): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: StandaloneSlugBackend, motion: SdfMotionOptions): void
  rg(geometry: InstancedBufferGeometry): void
  nc(): boolean
  u(
    snapshot: DomLayoutSnapshot,
    backend: StandaloneSlugBackend,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
    knownHasExtras?: boolean,
  ): boolean
  d(): void
}

function now(): number {
  return performance.now()
}

function abortError(message = 'Aborted'): DOMException {
  return new DOMException(message, 'AbortError')
}

function hasClip(geometry: InstancedBufferGeometry): boolean {
  return geometry.hasAttribute('sdfClip')
}

function slugOmitFlags(animated: boolean, options: DomSlugOptions): readonly [boolean, boolean] {
  const omitMeta = !animated && options.vertex === undefined
  return [omitMeta && options.fill === undefined, omitMeta]
}

function canUpdateGeometryOnly(prev: DomLayoutSnapshot, next: DomLayoutSnapshot): boolean {
  const a = prev.glyphs
  const b = next.glyphs
  if (a.length !== b.length) return false
  for (let i = 0; i < b.length; i++) {
    const g = b[i]!
    const p = a[i]!
    if (g === p) continue
    const c1 = g.color
    const c2 = p.color
    if (
      g.glyphKey !== p.glyphKey ||
      g.fontSize !== p.fontSize ||
      g.baselineOffset !== p.baselineOffset ||
      g.z !== p.z ||
      g.switchEm !== p.switchEm ||
      g.motionOrigin !== undefined ||
      p.motionOrigin !== undefined ||
      (c1 !== c2 && (c1[0] !== c2[0] || c1[1] !== c2[1] || c1[2] !== c2[2] || c1[3] !== c2[3]))
    ) {
      return false
    }
  }
  return true
}

function staticObj(obj: { matrixAutoUpdate: boolean; updateMatrix(): void }): void {
  obj.matrixAutoUpdate = false
  obj.updateMatrix()
}

function createSlugContent(
  snapshot: DomLayoutSnapshot,
  backend: StandaloneSlugBackend,
  options: DomSlugOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  extrasMod?: typeof DomExtrasModule | null,
): SlugContentBundle {
  const group = new Group()
  group.name = 'ultra-text generated DOM Slug content'
  staticObj(group)

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  const runMotion = needsRunMotion(snapshot)
  const [canOmitClip, canOmitMeta] = slugOmitFlags(animated, options)
  const { geometry: glyphGeometry, maxSequence } = backend.createGeometry(
    snapshot,
    strength,
    canOmitClip,
    canOmitMeta,
  )
  let prevSnapshot = snapshot
  let prevBackend = backend
  let prevAtlasSize = backend.glyphs.size
  let canGeomOnly = true
  let growable = false
  let materialClipped = !canOmitClip || hasClip(glyphGeometry)

  const makeMat = (
    matTone: ResolvedTextTone | null | false,
    maxSeq: number,
    matMotion: false | SdfMotionOptions,
    clipped: boolean,
  ): GlyphTextMaterial =>
    backend.createMaterial({
      ...options,
      tone: matTone ?? (false as const),
      clipped,
      maxSequence: maxSeq,
      motion: matMotion,
    } as Parameters<StandaloneSlugBackend['createMaterial']>[0])

  let textMaterial: GlyphTextMaterial
  try {
    textMaterial = makeMat(tone, maxSequence, animated ? motion : false, materialClipped)
  } catch (error) {
    glyphGeometry.dispose()
    throw error
  }

  const text = new Mesh(glyphGeometry, textMaterial)
  text.name = 'ultra-text slug text'
  text.castShadow = options.castShadow !== false
  text.frustumCulled = false
  text.renderOrder = 2
  staticObj(text)
  group.add(text)

  const ownedMeshes: Mesh[] = [text]
  const disposeMeshes = (): void => {
    for (const mesh of ownedMeshes) {
      mesh.geometry.dispose()
      ;(mesh.material as { dispose(): void }).dispose()
    }
    ownedMeshes.length = 0
    group.clear()
  }

  const drawableFor =
    (retained: StandaloneSlugBackend) =>
    (key: string): boolean =>
      (retained.glyphs.get(key)?.monotonePieceCount ?? 0) > 0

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
        drawableFor(backend),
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
    get tg(): InstancedBufferGeometry {
      return text.geometry
    },
    sm(change, live, snapshotRef, retained) {
      if (animated) {
        textMaterial.setMotion(change)
        ce?.setMotion(change)
        return
      }
      if (!isAnimatedMotion(live)) return
      const decMesh = ce?.decMesh()
      const meshes = decMesh ? [text, decMesh] : [text]
      const twins: GlyphTextMaterial[] = []
      let rebuiltGeometry: InstancedBufferGeometry | null = null
      try {
        const tg = text.geometry
        if ((!hasClip(tg) || !tg.hasAttribute('sdfMeta')) && snapshotRef && retained) {
          rebuiltGeometry = retained.createGeometry(
            snapshotRef,
            live.strength ?? 18,
            false,
            false,
          ).geometry
        }
        for (const mesh of meshes) {
          if (mesh === text && !materialClipped) {
            const nextMat = makeMat(
              mesh.material.tone?.resolved ?? false,
              mesh.material.maxSequence.value,
              live,
              true,
            )
            const m = mesh.material
            nextMat.side = m.side
            nextMat.shadowSide = m.shadowSide
            nextMat.wireframe = m.wireframe
            nextMat.visible = m.visible
            twins.push(nextMat)
          } else {
            twins.push(mesh.material.withMotion(live))
          }
        }
      } catch (error) {
        rebuiltGeometry?.dispose()
        for (const twin of twins) twin.dispose()
        throw error
      }
      if (rebuiltGeometry) swapGeometry(text, rebuiltGeometry)
      meshes.forEach((mesh, index) => {
        const previous = mesh.material
        mesh.material = twins[index]!
        previous.dispose()
      })
      textMaterial = twins[0]!
      materialClipped = true
      animated = true
    },
    st: setTone,
    ud(layout, retained, liveMotion) {
      prevSnapshot = layout
      prevBackend = retained
      canGeomOnly = false
      ce?.updateDec(
        layout,
        text.geometry,
        animated,
        liveMotion,
        textMaterial.maxSequence.value,
        drawableFor(retained),
      )
    },
    rg(geometry: InstancedBufferGeometry): void {
      canGeomOnly = false
      swapGeometry(text, geometry)
    },
    nc(): boolean {
      return !materialClipped && hasClip(text.geometry)
    },
    u(nextSnapshot, nextBackend, liveMotion, nextTone, knownHasExtras) {
      if (
        nextTone !== undefined &&
        (!toneFits(nextTone) || animated !== isAnimatedMotion(liveMotion))
      ) {
        return false
      }
      if (runMotion !== needsRunMotion(nextSnapshot)) return false
      if (
        ce
          ? !ce.fitsLayout(nextSnapshot)
          : (knownHasExtras ?? (nextSnapshot.rects.length > 0 || hasDecorations(nextSnapshot)))
      ) {
        return false
      }
      const g = text.geometry
      const nextStrength = liveMotion.strength ?? 18
      const [canOmitClip, canOmitMeta] = slugOmitFlags(animated, options)
      const drawable = drawableFor(nextBackend)
      const decorationsFit = !ce || ce.decorationsFit(nextSnapshot, drawable)
      const glyphsFit =
        decorationsFit && nextBackend.contentFits(g, nextSnapshot, canOmitClip, canOmitMeta)

      let built: { geometry: InstancedBufferGeometry; maxSequence: number } | null = null
      let stagedExtras: StagedExtras | null = null
      const releaseStaged = (): void => {
        const b = built
        built = null
        b?.geometry.dispose()
        const s = stagedExtras
        stagedExtras = null
        s?.dispose()
      }
      try {
        if (!glyphsFit) {
          const n = nextSnapshot.glyphs.length
          growable ||= n > (g.attributes['sdfRect'] as { count: number }).count
          built = nextBackend.createGeometry(
            nextSnapshot,
            nextStrength,
            canOmitClip,
            canOmitMeta,
            growable ? Math.max(n + 32, (n * 5 + 3) >> 2) : undefined,
          )
          if (!materialClipped && hasClip(built.geometry)) {
            releaseStaged()
            return false
          }
        }
        if (ce) {
          stagedExtras = ce.prepare(
            nextSnapshot,
            built?.geometry ?? g,
            animated,
            liveMotion,
            built?.maxSequence ?? textMaterial.maxSequence.value,
            decorationsFit,
            drawable,
          )
        }

        if (built) {
          swapGeometry(text, built.geometry)
          textMaterial.maxSequence.value = built.maxSequence
          built = null
        } else {
          let updatedMax =
            canGeomOnly &&
            prevBackend === nextBackend &&
            nextBackend.glyphs.size === prevAtlasSize &&
            canUpdateGeometryOnly(prevSnapshot, nextSnapshot)
              ? (nextBackend.reflowGeometry?.(g, nextSnapshot, nextStrength, true) ?? null)
              : null
          updatedMax ??= nextBackend.updateGeometry(
            g,
            nextSnapshot,
            nextStrength,
            true,
            canOmitClip,
            canOmitMeta,
          )
          if (updatedMax === null || (!materialClipped && hasClip(g))) {
            releaseStaged()
            if (updatedMax === null && hasClip(g) && g.hasAttribute('sdfMeta')) {
              throw new Error('DomSlug: buffer mismatch')
            }
            return false
          }
          textMaterial.maxSequence.value = updatedMax
        }
        if (ce) {
          ce.commit(
            stagedExtras!,
            nextSnapshot,
            text.geometry,
            animated,
            liveMotion,
            textMaterial.maxSequence.value,
            drawable,
            swapGeometry,
          )
          stagedExtras = null
        }
      } catch (error) {
        releaseStaged()
        throw error
      }
      prevSnapshot = nextSnapshot
      prevBackend = nextBackend
      prevAtlasSize = nextBackend.glyphs.size
      canGeomOnly = true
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

/**
 * Retained Three.js WebGPU/TSL controller for pure GPU Slug quadratic-curve text (`ultra-text/slug`).
 * Excludes all SDF rasterization, JFA atlas compute, and texture state.
 */
export class DomSlug extends Group {
  readonly renderer: WebGPURenderer
  readonly source: HTMLElement
  readonly options: Readonly<DomSlugOptions>
  protected readonly pageBackdrop: boolean = true

  #r: StandaloneSlugBackend | null = null
  #c: SlugContentBundle | null = null
  #a: AbortController | null = null
  #g = 0
  #d = false
  #f = 0
  #t = 0
  #dl = 0
  /** Font arrivals the outlines still have to be read again for. */
  #fa = 0
  #lc = lateFonts
  #ro: ResizeObserver | null = null
  #mo: MutationObserver | null = null
  #uf: (() => void) | null = null
  private snapshot: DomLayoutSnapshot | null = null
  #rf: ReflowState | null = null
  #rm: typeof ReflowModule | null = null
  #em: typeof DomExtrasModule | null = null
  #sm: typeof SvgCaptureModule | null = null
  #w = 0
  #h = 0
  #as = ''
  #ps: DomLayoutSnapshot | null = null
  #cm = false
  #ga = false
  #ax = 0
  #ay = 0
  #in = false
  #st: Readonly<DomSlugStats> = EMPTY_SLUG_STATS
  #m: SdfMotionOptions
  #to: TracedOutlines | null = null
  #pw: PrewarmedTraceWorkers | null = null
  #tl: readonly [ResolvedTextTone | null, boolean, string, string, string] | null = null

  protected constructor(renderer: WebGPURenderer, source: HTMLElement, options: DomSlugOptions) {
    super()
    this.name = 'ultra-text DOM Slug'
    this.renderer = renderer
    this.source = source
    const copy = { ...options }
    for (const key of ['motion', 'slug', 'svg', 'tone'] as const) {
      if (copy[key] && typeof copy[key] === 'object') {
        ;(copy as Record<string, unknown>)[key] = Object.freeze({ ...copy[key] })
      }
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

  static async create(
    renderer: WebGPURenderer,
    source: HTMLElement,
    options: DomSlugOptions = {},
  ): Promise<DomSlug> {
    const domSlug = new DomSlug(renderer, source, options)
    await domSlug.initialize()
    return domSlug
  }

  protected async initialize(): Promise<void> {
    try {
      await this.rebuild({ outlines: true })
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

  get stats(): Readonly<DomSlugStats> {
    return this.#st
  }

  /** Always `null` on `DomSlug`: pure Slug stores curves in GPU buffers, never textures. */
  readonly atlasTexture = null

  setMotion(options: SdfMotionOptions): this {
    const motion = { ...this.#m, ...options }
    this.#c?.sm(options, motion, this.#ps ?? this.snapshot, this.#r)
    this.#m = motion
    return this
  }

  #ss(patch: Partial<DomSlugStats>): void {
    this.#st = Object.freeze({ ...this.#st, ...patch })
  }

  reflow(width: number): this {
    if (this.#d) throw new Error('DomSlug: disposed')
    const rm = this.#rm
    const snap = this.snapshot
    if (!snap || !rm) throw new Error('DomSlug: reflowable required')
    if (!this.#r || !this.#c) return this
    const retained = this.#r
    const content = this.#c
    retained.setGlyphEm(!!content.m.tone?.dilates)

    const started = now()
    const reflowed = rm.reflowSnapshotWithState(
      snap,
      width,
      (this.#rf ??= rm.createReflowState(snap)),
    )
    const strength = this.#m.strength ?? 18
    let maxSequence = retained.reflowGeometry?.(content.tg, reflowed, strength) ?? null
    if (maxSequence === null) {
      const [canOmitClip, canOmitMeta] = slugOmitFlags(isAnimatedMotion(this.#m), this.options)
      const built = retained.createGeometry(reflowed, strength, canOmitClip, canOmitMeta)
      content.rg(built.geometry)
      maxSequence = built.maxSequence
    }
    content.m.maxSequence.value = maxSequence
    content.ud(reflowed, retained, this.#m)
    if (content.nc()) {
      const rebuilt = createSlugContent(
        reflowed,
        retained,
        this.options,
        this.#m,
        content.m.tone?.resolved ?? null,
        this.#em,
      )
      this.#sc(rebuilt)
      content.d()
    }
    this.#cm = false
    this.#ps = null
    this.#w = reflowed.width
    this.#h = reflowed.height
    this.#pa(this.#c.g, reflowed.width, reflowed.height)
    this.#ss({
      lines: reflowed.lineCount,
      layoutReadMs: 0,
      atlasBuildMs: 0,
      geometryBuildMs: now() - started,
    })
    this.#oc('reflow')
    return this
  }

  async rebuild(rebuildOptions: DomSlugRebuildOptions = {}): Promise<void> {
    if (this.#d) throw new Error('DomSlug: disposed')
    const opts = this.options
    const externalSignal = opts.signal
    throwIfAborted(externalSignal)
    if (opts.textShaping === 'browser') throw new Error('DomSlug: textShaping requires SDF')
    const doc = this.source.ownerDocument

    const cleanupPrewarm = (): void => {
      this.#pw?.dispose()
      this.#pw = null
    }
    this.#ct(true)
    this.#dl = 0
    this.#a?.abort(abortError('Superseded'))
    cleanupPrewarm()
    const controller = new AbortController()
    this.#a = controller
    const generation = ++this.#g
    const forwardAbort = (): void => {
      controller.abort(externalSignal?.reason ?? abortError())
    }
    controller.signal.addEventListener('abort', cleanupPrewarm, { once: true })
    externalSignal?.addEventListener('abort', forwardAbort, { once: true })

    let nextRetained: StandaloneSlugBackend | null = null
    let ownsNextRetained = false
    let nextContent: SlugContentBundle | null = null
    const pendingFa = this.#fa
    const forceOutlines =
      rebuildOptions.outlines === true || rebuildOptions.atlas === true || pendingFa > 0
    let reflowPromise: Promise<unknown> | null = null
    let finished = false

    const checkLive = (): void => {
      throwIfAborted(controller.signal)
      if (generation !== this.#g) throw abortError('Superseded')
    }

    const reflowable = opts.reflowable === true
    try {
      if (reflowable && !this.#rm) {
        reflowPromise = import('../text/reflow.js').then((mod) => {
          this.#rm = mod
        })
        void reflowPromise.catch(() => undefined)
      }
      const customProvider = opts.outlineProvider ?? opts.slug?.outlineProvider
      const preloadTraced: Promise<typeof TracedOutlinesModule | null> | null =
        !customProvider && !this.#to
          ? import('../windfoil/tracedOutlines.js')
              .then((mod) => {
                if (!finished && !controller.signal.aborted && !this.#d && generation === this.#g) {
                  this.#pw?.dispose()
                  this.#pw = mod.prewarmTraceWorkers(
                    doc,
                    Math.min(4, Math.max(1, Math.ceil(this.source.textContent.length / 16))),
                  )
                }
                return mod
              })
              .catch(() => null)
          : null

      const svgPromise =
        opts.svg && !this.#sm ? import('./svgCapture.js').then((m) => (this.#sm = m)) : null
      void svgPromise?.catch(() => undefined)

      let layoutStarted = 0
      const read = (): DomLayoutSnapshot | Promise<DomLayoutSnapshot> => {
        layoutStarted = now()
        return withImmutableCapture(() =>
          collectDomSnapshot(this.source, opts as unknown as DomSdfOptions),
        )
      }
      const rawSnapshot = this.snapshot
        ? read()
        : readFirstLayout(this.source, read, controller.signal)
      const snapshot = rawSnapshot instanceof Promise ? await rawSnapshot : rawSnapshot
      const rootStyle =
        opts.tone === false ? undefined : capturedRootStyles.get(snapshot.glyphs)?.[1]
      const modelSig =
        typeof rootStyle?.getPropertyValue === 'function'
          ? `${rootStyle.getPropertyValue('-webkit-font-smoothing')}|${rootStyle.getPropertyValue('-moz-osx-font-smoothing')}|${rootStyle.getPropertyValue('text-rendering')}`
          : ''
      const tl = this.#tl
      const incRoot = opts.includeRootBackground !== false
      const canRoot = !!rootStyle && !snapshot.rects.length && (!this.pageBackdrop || incRoot)
      const bg = rootStyle?.backgroundColor ?? ''
      const fg = rootStyle?.color ?? ''
      const tone =
        opts.tone === false
          ? null
          : tl?.[1] === this.pageBackdrop &&
              canRoot &&
              bg === tl[2] &&
              fg === tl[3] &&
              modelSig === tl[4]
            ? tl[0]
            : resolveDomTextTone(this.source, opts.tone, {
                glyphs: snapshot.glyphs,
                rects: snapshot.rects,
                rootRect:
                  incRoot ||
                  (snapshot.rects.length > 0 &&
                    this.source.matches(opts.rectSelector ?? DEFAULT_RECT_SELECTOR)),
                page: this.pageBackdrop,
                rootStyle,
              })
      this.#tl = canRoot ? [tone, this.pageBackdrop, bg, fg, modelSig] : null
      const layoutReadMs = now() - layoutStarted
      checkLive()

      const snapshotHasExtras = snapshot.rects.length > 0 || hasDecorations(snapshot)
      const extrasPromise: Promise<unknown> | null =
        !this.#em && snapshotHasExtras
          ? import('./domExtras.js').then((mod) => {
              this.#em = mod
            })
          : null
      void extrasPromise?.catch(() => undefined)

      const retained = this.#r
      const canReuseRetainedText =
        !forceOutlines &&
        retained !== null &&
        (this.#as === snapshot.atlasSignature ||
          snapshot.requests.every((request) => retained.covers(request.key)))
      const canCheckSame = canReuseRetainedText && this.#c !== null && this.#cm
      const previousSnapshot = this.#ps ?? this.snapshot
      if (
        canCheckSame &&
        previousSnapshot &&
        snapshotsEqual(previousSnapshot, snapshot) &&
        this.#c!.st(tone)
      ) {
        this.#ss({ layoutReadMs, atlasBuildMs: 0, geometryBuildMs: 0 })
        return
      }

      let appended = false
      let atlasBuildMs = 0
      if (canReuseRetainedText) {
        nextRetained = retained
      } else {
        const buildStarted = now()
        const appendFn = (
          retained as {
            [APPEND_FAST]?: (
              requests: typeof snapshot.requests,
              signal: AbortSignal,
            ) => boolean | Promise<boolean>
          } | null
        )?.[APPEND_FAST]
        const appendResult =
          !forceOutlines && retained
            ? (appendFn ?? retained.append)?.(snapshot.requests, controller.signal)
            : false
        if (appendResult instanceof Promise ? await appendResult : appendResult) {
          appended = true
          nextRetained = retained!
        } else {
          if (forceOutlines) this.#ga = false
          else if (retained !== null) this.#ga = true
          if (customProvider !== undefined && typeof customProvider !== 'function') {
            throw new TypeError('DomSlug: invalid outlineProvider')
          }
          let resolvedProvider = customProvider
          if (!resolvedProvider) {
            if (!this.#to) {
              const { createTracedOutlineProvider } =
                (await preloadTraced) ?? (await import('../windfoil/tracedOutlines.js'))
              checkLive()
              this.#to ??= createTracedOutlineProvider(doc, {
                colorGlyphs: opts.colorGlyphs,
                size: opts.traceSize,
                tolerance: opts.traceTolerance,
              })
            } else if (forceOutlines) {
              this.#to.clear()
            }
            resolvedProvider = this.#to.provider
          }
          const targetPiecesPerBand = opts.targetPiecesPerBand ?? opts.slug?.targetPiecesPerBand
          nextRetained = await buildStandaloneSlugBackend(
            this.renderer,
            snapshot.requests,
            {
              outlineProvider: resolvedProvider,
              missingGlyphs: opts.missingGlyphs ?? (customProvider ? 'error' : 'skip'),
              ...(targetPiecesPerBand === undefined ? {} : { targetPiecesPerBand }),
            },
            controller.signal,
            this.#ga,
          )
          ownsNextRetained = true
        }
        atlasBuildMs = now() - buildStarted
      }
      checkLive()

      if (extrasPromise) {
        await extrasPromise
        checkLive()
      }
      const geometryStarted = now()
      nextRetained.setGlyphEm(!!tone?.dilationPx)
      const updatedInPlace =
        (canReuseRetainedText || appended) &&
        (this.#c?.u(snapshot, nextRetained, this.#m, tone, snapshotHasExtras) ?? false)
      if (!updatedInPlace) {
        nextContent = createSlugContent(snapshot, nextRetained, opts, this.#m, tone, this.#em)
      }
      const geometryBuildMs = now() - geometryStarted
      if (reflowPromise) await reflowPromise
      if (svgPromise) await svgPromise
      throwIfAborted(controller.signal)

      const oldContent = this.#c
      const oldRetained = this.#r
      const activeContent = nextContent ?? oldContent!
      if (nextContent) this.#sc(nextContent)
      this.#r = nextRetained
      this.snapshot = reflowable ? snapshot : null
      this.#ps = reflowable ? null : snapshot
      this.#rf = null
      this.#w = snapshot.width
      this.#h = snapshot.height
      this.#pa(activeContent.g, snapshot.width, snapshot.height)
      this.#as = snapshot.atlasSignature
      this.#cm = true
      // Only now: the build that supersedes this one has to read them again too.
      this.#fa -= pendingFa
      if (opts.svg) this.#om()
      if (this.#to && snapshot.requests !== previousSnapshot?.requests) {
        this.#to.retain(snapshot.requests.map((request) => request.key))
      }

      let glyphCount = snapshot.glyphs.length
      let shapeCount = 0
      let skippedCount = 0
      if (opts.svg || nextRetained.skippedKeys.size > 0) {
        glyphCount = 0
        for (const glyph of snapshot.glyphs) {
          if (glyph.shapeGroup === undefined) {
            glyphCount++
            if (nextRetained.skippedKeys.has(glyph.glyphKey)) skippedCount++
          } else shapeCount++
        }
      }

      this.#ss({
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        glyphs: glyphCount,
        shapes: shapeCount,
        fallbackGlyphs: skippedCount,
        rects: snapshot.rects.length,
        lines: snapshot.lineCount,
        draws: activeContent.g.children.length,
        textStorageBytes: nextRetained.storageBytes,
      })
      nextContent = null
      ownsNextRetained = false
      try {
        if (oldContent && oldContent !== activeContent) oldContent.d()
      } finally {
        if (oldRetained && oldRetained !== nextRetained) oldRetained.dispose()
      }
      const reason: DomTextChangeReason = this.#in ? 'rebuild' : 'init'
      this.#in = true
      this.#oc(reason)
    } catch (error) {
      try {
        nextContent?.d()
      } finally {
        if (ownsNextRetained) nextRetained?.dispose()
      }
      throw error
    } finally {
      finished = true
      cleanupPrewarm()
      controller.signal.removeEventListener('abort', cleanupPrewarm)
      externalSignal?.removeEventListener('abort', forwardAbort)
      if (this.#a === controller) this.#a = null
    }
  }

  #sc(next: SlugContentBundle): void {
    if (this.#c) this.remove(this.#c.g)
    this.add(next.g)
    this.#c = next
  }

  #pa(obj: Object3D, width: number, height: number): void {
    const x = this.#ax === 0 || width === 0 ? 0 : -width * this.#ax
    const y = this.#ay === 0 || height === 0 ? 0 : -height * this.#ay
    if (obj.position.x !== x || obj.position.y !== y || obj.position.z !== 0) {
      obj.position.set(x, y, 0)
      obj.updateMatrix()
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

  #ct(raf = false, view = this.source.ownerDocument.defaultView): void {
    if (!view) return
    if (this.#t) {
      view.clearTimeout(this.#t)
      this.#t = 0
    }
    if (raf && this.#f) {
      view.cancelAnimationFrame(this.#f)
      this.#f = 0
    }
  }

  #sr(forceOutlines = false, lazy = false): void {
    if (this.#d) return
    if (forceOutlines) this.#fa++
    const view = this.source.ownerDocument.defaultView
    if (!view) return
    if (lazy && !this.#f) {
      const nowMs = now()
      this.#ct(false, view)
      if (!this.#dl) this.#dl = nowMs + ATTRIBUTE_MAX_WAIT_MS
      const delay = Math.min(ATTRIBUTE_DEBOUNCE_MS, Math.max(0, this.#dl - nowMs))
      this.#t = view.setTimeout(() => {
        this.#t = 0
        this.#dl = 0
        this.#rr()
      }, delay)
      return
    }
    this.#ct(false, view)
    this.#dl = 0
    if (this.#f) return
    this.#f = view.requestAnimationFrame(() => {
      this.#f = 0
      this.#rr()
    })
  }

  #rr(): void {
    void this.rebuild().catch((error: unknown) => {
      if (error instanceof DOMException && error.name === 'AbortError') return
      this.options.onError?.(error)
    })
  }

  #co(): void {
    const doc = this.source.ownerDocument
    if (this.options.observe === false || this.#d || !doc.defaultView) return

    let rw: number | undefined
    let rh: number | undefined
    this.#ro = new ResizeObserver((entries) => {
      const e = entries.at(-1) as
        { borderBoxSize?: readonly ResizeObserverSize[]; contentRect?: DOMRectReadOnly } | undefined
      if (e) {
        const b = e.borderBoxSize?.[0]
        const w = b?.inlineSize ?? e.contentRect?.width
        const h = b?.blockSize ?? e.contentRect?.height
        if (Math.abs(w! - rw!) < 0.01 && Math.abs(h! - rh!) < 0.01) return
        rw = w
        rh = h
      }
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

    const fonts = doc.fonts as FontFaceSet | undefined
    if (fonts) {
      const onFontsLoaded = (): void => {
        this.#to?.clear()
        this.#sr(true)
      }
      fonts.addEventListener('loadingdone', onFontsLoaded)
      this.#uf = () => {
        fonts.removeEventListener('loadingdone', onFontsLoaded)
      }
      // The first draw did not wait for a font that has arrived since.
      if (this.#lc !== lateFonts && fonts.status !== 'loading') onFontsLoaded()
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
    this.#a?.abort(abortError('Disposed'))
    this.#ct(true)
    this.#ro?.disconnect()
    this.#mo?.disconnect()
    this.#uf?.()
    try {
      if (this.#c) {
        this.remove(this.#c.g)
        this.#c.d()
      }
    } finally {
      try {
        this.#r?.dispose()
      } finally {
        try {
          this.#pw?.dispose()
        } finally {
          this.#to?.clear()
          this.#to?.dispose?.()
        }
      }
    }
    this.#rf =
      this.#pw =
      this.#a =
      this.#ro =
      this.#mo =
      this.#uf =
      this.#c =
      this.#r =
      this.#to =
      this.snapshot =
      this.#ps =
      this.#tl =
        null
    this.#f = this.#t = this.#w = this.#h = 0
    this.#cm = this.#in = false
    this.#as = ''
    this.#st = EMPTY_SLUG_STATS
    this.source.classList.remove('sdf-selectable')
    this.clear()
    super.dispose()
  }
}
