import { Group, Mesh, type InstancedBufferGeometry, type WebGPURenderer } from 'three/webgpu'

import {
  buildStandaloneSlugBackend,
  type StandaloneSlugBackend,
} from '../slug/standaloneRuntime.js'
import {
  canUpdateDecorationGeometry,
  createDecorationGeometry,
  TextDecorationMaterial,
  updateDecorationGeometry,
} from '../text/decorations.js'
import {
  createRectGeometry,
  needsRunMotion,
  rectContentFits,
  updateRectGeometry,
} from '../text/geometry.js'
import { isAnimatedMotion, type GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { createRectMaterial } from '../text/RectMaterial.js'
import { reflowSnapshot } from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSlugOptions,
  DomSlugRebuildOptions,
  DomSlugStats,
  SdfMotionOptions,
} from '../types.js'
import { createTracedOutlineProvider, type TracedOutlines } from '../windfoil/tracedOutlines.js'
import { layoutSignatureOf } from './layoutSignature.js'
import { DEFAULT_RECT_SELECTOR } from './markup.js'
import { collectDomSnapshot } from './snapshot.js'
import { resolveDomTextTone } from './tone.js'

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
  sm(change: SdfMotionOptions, live: SdfMotionOptions): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: StandaloneSlugBackend, motion: SdfMotionOptions): void
  rg(geometry: InstancedBufferGeometry): void
  u(
    snapshot: DomLayoutSnapshot,
    backend: StandaloneSlugBackend,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
  ): boolean
  d(): void
}

function now(): number {
  return performance.now()
}

function abortError(message = 'The DOM Slug build was aborted'): DOMException {
  return new DOMException(message, 'AbortError')
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) throw signal.reason ?? abortError()
}

function createSlugContent(
  snapshot: DomLayoutSnapshot,
  backend: StandaloneSlugBackend,
  options: DomSlugOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
): SlugContentBundle {
  const materialOptions = { ...options, tone: tone ?? (false as const) }
  const group = new Group()
  group.name = 'ultra-text generated DOM Slug content'
  group.matrixAutoUpdate = false
  group.updateMatrix()

  const strength = motion.strength ?? 18
  let animated = isAnimatedMotion(motion)
  const materialMotion = (live: SdfMotionOptions): SdfMotionOptions | false =>
    animated ? live : false
  const runMotion = needsRunMotion(snapshot)
  const { geometry: glyphGeometry, maxSequence } = backend.createGeometry(snapshot, strength)

  let textMaterial: GlyphTextMaterial
  try {
    textMaterial = backend.createMaterial({
      ...materialOptions,
      maxSequence,
      motion: materialMotion(motion),
    })
  } catch (error) {
    glyphGeometry.dispose()
    throw error
  }

  const text = new Mesh(glyphGeometry, textMaterial)
  text.name = 'ultra-text slug text'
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
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        material.dispose()
      }
    }
    ownedMeshes.length = 0
    group.clear()
  }

  let decorations: Mesh<InstancedBufferGeometry, TextDecorationMaterial> | null = null
  const glyphDrawable = (retained: StandaloneSlugBackend, key: string): boolean =>
    (retained.glyphs.get(key)?.monotonePieceCount ?? 0) > 0

  const prepareDecorations = (
    layout: DomLayoutSnapshot,
    retained: StandaloneSlugBackend,
    liveMotion: SdfMotionOptions,
    nextTextGeometry: InstancedBufferGeometry,
    nextSequence: number,
    drawable: (key: string) => boolean = (key) => glyphDrawable(retained, key),
  ): readonly [InstancedBufferGeometry | null, TextDecorationMaterial | null] => {
    const geometry = createDecorationGeometry(
      layout,
      nextTextGeometry,
      drawable,
      liveMotion.strength ?? 18,
    )
    try {
      return [
        geometry,
        geometry && !decorations
          ? new TextDecorationMaterial({
              textShaping: options.textShaping ?? 'none',
              side: options.side,
              vertex: options.vertex,
              motion: materialMotion(liveMotion),
              maxSequence: nextSequence,
            })
          : null,
      ]
    } catch (error) {
      geometry?.dispose()
      throw error
    }
  }

  const commitDecorations = (
    [geometry, material]: ReturnType<typeof prepareDecorations>,
    liveMotion: SdfMotionOptions,
  ): void => {
    if (!geometry) {
      if (decorations) {
        group.remove(decorations)
        ownedMeshes.splice(ownedMeshes.indexOf(decorations), 1)
        decorations.geometry.dispose()
        decorations.material.dispose()
        decorations = null
      }
      return
    }
    if (decorations) {
      const previous = decorations.geometry
      decorations.geometry = geometry
      previous.dispose()
      if (animated) decorations.material.setMotion(liveMotion)
      decorations.material.maxSequence.value = textMaterial.maxSequence.value
    } else {
      decorations = new Mesh(geometry, material!)
      decorations.name = 'ultra-text text decorations'
      decorations.castShadow = options.castShadow !== false
      decorations.renderOrder = 3
      decorations.frustumCulled = false
      group.add(decorations)
      ownedMeshes.push(decorations)
    }
  }

  const updateDecorations = (
    layout: DomLayoutSnapshot,
    retained: StandaloneSlugBackend,
    liveMotion: SdfMotionOptions,
    drawable: (key: string) => boolean = (key) => glyphDrawable(retained, key),
  ): void => {
    if (!decorations) return
    if (
      updateDecorationGeometry(
        decorations.geometry,
        layout,
        text.geometry,
        drawable,
        liveMotion.strength ?? 18,
      )
    ) {
      if (animated) decorations.material.setMotion(liveMotion)
      decorations.material.maxSequence.value = textMaterial.maxSequence.value
      return
    }
    commitDecorations(
      prepareDecorations(
        layout,
        retained,
        liveMotion,
        text.geometry,
        textMaterial.maxSequence.value,
        drawable,
      ),
      liveMotion,
    )
  }

  const addRects = (receiver: boolean, name: string): Mesh | null => {
    const geometry = createRectGeometry(snapshot, receiver)
    if (!geometry) return null
    let mesh: Mesh
    try {
      mesh = new Mesh(geometry, createRectMaterial(receiver, options.shadowFloor))
    } catch (error) {
      geometry.dispose()
      throw error
    }
    mesh.name = name
    mesh.receiveShadow = receiver
    mesh.frustumCulled = true
    mesh.renderOrder = 0
    mesh.matrixAutoUpdate = false
    mesh.updateMatrix()
    group.add(mesh)
    ownedMeshes.push(mesh)
    return mesh
  }

  let plainRects: Mesh | null = null
  let receivers: Mesh | null = null
  try {
    const initialDecorations = prepareDecorations(
      snapshot,
      backend,
      motion,
      text.geometry,
      textMaterial.maxSequence.value,
    )
    if (initialDecorations[0]) commitDecorations(initialDecorations, motion)
    plainRects = addRects(false, 'ultra-text DOM rectangles')
    receivers = addRects(true, 'ultra-text shadow receivers')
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
    sm(change, live) {
      if (animated) {
        textMaterial.setMotion(change)
        decorations?.material.setMotion(change)
        return
      }
      if (!isAnimatedMotion(live)) return
      const meshes: Mesh<InstancedBufferGeometry, GlyphTextMaterial>[] = [
        text,
        ...(decorations ? [decorations] : []),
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
    ud: updateDecorations,
    rg(geometry: InstancedBufferGeometry): void {
      swapGeometry(text, geometry)
    },
    u(nextSnapshot, nextBackend, liveMotion, nextTone) {
      if (
        nextTone !== undefined &&
        (!toneFits(nextTone) || animated !== isAnimatedMotion(liveMotion))
      ) {
        return false
      }
      if (runMotion !== needsRunMotion(nextSnapshot)) return false
      const wantsPlain = nextSnapshot.rects.some((rect) => !rect.receiveShadow)
      const wantsReceivers = nextSnapshot.rects.some((rect) => rect.receiveShadow)
      if (wantsPlain !== (plainRects !== null) || wantsReceivers !== (receivers !== null)) {
        return false
      }
      const nextStrength = liveMotion.strength ?? 18
      const drawable = (key: string): boolean => glyphDrawable(nextBackend, key)
      const decorationsFit = canUpdateDecorationGeometry(
        decorations?.geometry ?? null,
        nextSnapshot,
        drawable,
      )
      const glyphsFit = decorationsFit && nextBackend.contentFits(text.geometry, nextSnapshot)
      const plainFit =
        !plainRects ||
        rectContentFits(plainRects.geometry as InstancedBufferGeometry, nextSnapshot, false)
      const receiverFit =
        !receivers ||
        rectContentFits(receivers.geometry as InstancedBufferGeometry, nextSnapshot, true)

      let built: { geometry: InstancedBufferGeometry; maxSequence: number } | null = null
      let nextPlain: InstancedBufferGeometry | null = null
      let nextReceivers: InstancedBufferGeometry | null = null
      let nextDecorations: ReturnType<typeof prepareDecorations> | null = null
      const releaseStaged = (): void => {
        built?.geometry.dispose()
        nextPlain?.dispose()
        nextReceivers?.dispose()
        nextDecorations?.[0]?.dispose()
        nextDecorations?.[1]?.dispose()
      }
      try {
        if (!glyphsFit) built = nextBackend.createGeometry(nextSnapshot, nextStrength)
        if (plainRects && !plainFit) nextPlain = createRectGeometry(nextSnapshot, false)
        if (receivers && !receiverFit) nextReceivers = createRectGeometry(nextSnapshot, true)
        if (!decorationsFit) {
          const source = built?.geometry ?? text.geometry
          nextDecorations = prepareDecorations(
            nextSnapshot,
            nextBackend,
            liveMotion,
            source,
            built?.maxSequence ?? textMaterial.maxSequence.value,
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
        const updatedMax = nextBackend.updateGeometry(text.geometry, nextSnapshot, nextStrength)
        if (updatedMax === null) {
          releaseStaged()
          throw new Error('DomSlug: glyph buffers changed during the update')
        }
        textMaterial.maxSequence.value = updatedMax
      }
      if (nextDecorations) commitDecorations(nextDecorations, liveMotion)
      else updateDecorations(nextSnapshot, nextBackend, liveMotion, drawable)
      if (plainRects && nextPlain) swapGeometry(plainRects, nextPlain)
      else if (plainRects) {
        updateRectGeometry(plainRects.geometry as InstancedBufferGeometry, nextSnapshot, false)
      }
      if (receivers && nextReceivers) swapGeometry(receivers, nextReceivers)
      else if (receivers) {
        updateRectGeometry(receivers.geometry as InstancedBufferGeometry, nextSnapshot, true)
      }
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
  #fa = false
  #ro: ResizeObserver | null = null
  #mo: MutationObserver | null = null
  #uf: (() => void) | null = null
  private snapshot: DomLayoutSnapshot | null = null
  #w = 0
  #h = 0
  #as = ''
  #ls = ''
  #cm = false
  #st: Readonly<DomSlugStats> = EMPTY_SLUG_STATS
  #m: SdfMotionOptions
  #to: TracedOutlines | null = null

  protected constructor(renderer: WebGPURenderer, source: HTMLElement, options: DomSlugOptions) {
    super()
    this.name = 'ultra-text DOM Slug'
    this.renderer = renderer
    this.source = source
    const copy = { ...options }
    for (const key of ['motion', 'slug', 'svg', 'tone'] as const) {
      if (typeof copy[key] === 'object') {
        ;(copy as Record<string, unknown>)[key] = Object.freeze({ ...copy[key] })
      }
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
    this.#c?.sm(options, motion)
    this.#m = motion
    return this
  }

  reflow(width: number): this {
    if (this.#d) throw new Error('DomSlug.reflow: this instance is disposed')
    if (!this.snapshot) {
      throw new Error('DomSlug.reflow: create the instance with reflowable: true first')
    }
    if (!this.#r || !this.#c) return this
    const retained = this.#r
    const content = this.#c
    retained.setGlyphEm(!!content.m.tone?.dilates)

    const started = now()
    const reflowed = reflowSnapshot(this.snapshot, width)
    const strength = this.#m.strength ?? 18
    let maxSequence = retained.updateGeometry(content.tg, reflowed, strength)
    if (maxSequence === null) {
      const built = retained.createGeometry(reflowed, strength)
      content.rg(built.geometry)
      maxSequence = built.maxSequence
    }
    content.m.maxSequence.value = maxSequence
    content.ud(reflowed, retained, this.#m)
    this.#cm = false
    this.#w = reflowed.width
    this.#h = reflowed.height
    this.#st = Object.freeze({
      ...this.#st,
      lines: reflowed.lineCount,
      layoutReadMs: 0,
      atlasBuildMs: 0,
      geometryBuildMs: now() - started,
    })
    return this
  }

  async rebuild(rebuildOptions: DomSlugRebuildOptions = {}): Promise<void> {
    if (this.#d) throw new Error('DomSlug.rebuild: this instance is disposed')
    const externalSignal = this.options.signal
    if (externalSignal?.aborted) {
      throw externalSignal.reason ?? abortError()
    }
    const opts = this.options
    if (opts.textShaping === 'browser') {
      throw new Error(
        'DomSlug: textShaping "browser" requires an SDF atlas; use "none" (default) for pure Slug outlines',
      )
    }

    this.#a?.abort(abortError('Superseded by a newer DOM Slug build'))
    const controller = new AbortController()
    this.#a = controller
    const generation = ++this.#g
    const forwardAbort = (): void => {
      controller.abort(externalSignal?.reason ?? abortError())
    }
    externalSignal?.addEventListener('abort', forwardAbort, { once: true })

    let nextRetained: StandaloneSlugBackend | null = null
    let ownsNextRetained = false
    let nextContent: SlugContentBundle | null = null
    const forceOutlines = rebuildOptions.outlines === true || rebuildOptions.atlas === true

    try {
      await Promise.resolve()
      throwIfAborted(controller.signal)
      if (generation !== this.#g) {
        throw abortError('Superseded by a newer DOM Slug build')
      }

      const layoutStarted = now()
      const snapshot = await collectDomSnapshot(this.source, opts)
      const tone = resolveDomTextTone(this.source, opts.tone, {
        glyphs: snapshot.glyphs,
        rects: snapshot.rects,
        rootRect:
          opts.includeRootBackground !== false ||
          this.source.matches(opts.rectSelector ?? DEFAULT_RECT_SELECTOR),
        page: this.pageBackdrop,
      })
      const layoutReadMs = now() - layoutStarted
      throwIfAborted(controller.signal)

      const retained = this.#r
      const canReuseRetainedText =
        !forceOutlines &&
        retained !== null &&
        (this.#as === snapshot.atlasSignature ||
          snapshot.requests.every((request) => retained.covers(request.key)))
      const signature =
        canReuseRetainedText && this.#c !== null && this.#cm
          ? layoutSignatureOf(snapshot)
          : undefined

      if (
        canReuseRetainedText &&
        this.#c !== null &&
        this.#cm &&
        signature === this.#ls &&
        generation === this.#g &&
        this.#c.st(tone)
      ) {
        this.#st = Object.freeze({
          ...this.#st,
          layoutReadMs,
          atlasBuildMs: 0,
          geometryBuildMs: 0,
        })
        if (opts.svg) this.#om()
        return
      }

      let atlasBuildMs = 0
      if (canReuseRetainedText) {
        nextRetained = retained
      } else {
        const buildStarted = now()
        const customProvider = opts.outlineProvider ?? opts.slug?.outlineProvider
        if (customProvider !== undefined && typeof customProvider !== 'function') {
          throw new TypeError('DomSlug: outlineProvider must be a function')
        }
        let resolvedProvider = customProvider
        if (!resolvedProvider) {
          if (!this.#to) {
            this.#to = createTracedOutlineProvider(this.source.ownerDocument, {
              ...(opts.colorGlyphs === undefined ? {} : { colorGlyphs: opts.colorGlyphs }),
              ...(opts.traceSize === undefined ? {} : { size: opts.traceSize }),
              ...(opts.traceTolerance === undefined ? {} : { tolerance: opts.traceTolerance }),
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
        )
        ownsNextRetained = true
        atlasBuildMs = now() - buildStarted
      }
      throwIfAborted(controller.signal)
      if (generation !== this.#g) {
        throw abortError('Superseded by a newer DOM Slug build')
      }

      const geometryStarted = now()
      nextRetained.setGlyphEm(!!tone?.dilationPx)
      const updatedInPlace =
        canReuseRetainedText && (this.#c?.u(snapshot, nextRetained, this.#m, tone) ?? false)
      if (!updatedInPlace) {
        nextContent = createSlugContent(snapshot, nextRetained, opts, this.#m, tone)
      }
      const geometryBuildMs = now() - geometryStarted
      throwIfAborted(controller.signal)

      const oldContent = this.#c
      const oldRetained = this.#r
      let activeContent: SlugContentBundle
      if (nextContent) {
        if (oldContent) this.remove(oldContent.g)
        this.add(nextContent.g)
        this.#c = nextContent
        activeContent = nextContent
      } else {
        activeContent = oldContent!
      }
      this.#r = nextRetained
      this.snapshot = opts.reflowable === true ? snapshot : null
      this.#w = snapshot.width
      this.#h = snapshot.height
      this.#as = snapshot.atlasSignature
      this.#ls = signature ?? layoutSignatureOf(snapshot)
      this.#cm = true
      if (opts.svg) this.#om()
      this.#to?.retain(snapshot.requests.map((request) => request.key))

      let glyphCount = 0
      let shapeCount = 0
      let skippedCount = 0
      for (const glyph of snapshot.glyphs) {
        if (glyph.shapeGroup !== undefined) {
          shapeCount++
          continue
        }
        glyphCount++
        if (nextRetained.skippedKeys.has(glyph.glyphKey)) skippedCount++
      }

      this.#st = Object.freeze({
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        glyphs: glyphCount,
        shapes: shapeCount,
        colorGlyphs: 0,
        fallbackGlyphs: skippedCount,
        switchableGlyphs: 0,
        rects: snapshot.rects.length,
        lines: snapshot.lineCount,
        draws: activeContent.g.children.length,
        atlasWidth: 0,
        atlasHeight: 0,
        textBackend: 'slug',
        atlasMode: null,
        textStorageBytes: nextRetained.storageBytes,
      })
      nextContent = null
      ownsNextRetained = false
      if (oldContent && oldContent !== activeContent) oldContent.d()
      if (oldRetained && oldRetained !== nextRetained) oldRetained.dispose()
    } catch (error) {
      nextContent?.d()
      if (ownsNextRetained) nextRetained?.dispose()
      throw error
    } finally {
      externalSignal?.removeEventListener('abort', forwardAbort)
      if (this.#a === controller) this.#a = null
    }
  }

  #sr(forceOutlines = false, lazy = false): void {
    if (this.#d) return
    this.#fa ||= forceOutlines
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
    const outlines = this.#fa
    this.#fa = false
    void this.rebuild({ outlines }).catch((error: unknown) => {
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
    if (!this.options.svg) return
    const seen = new Set<Element>([this.source])
    const pending: Element[] = [this.source]
    while (pending.length) {
      const source = pending.pop()!
      const uses = [...source.querySelectorAll('use')]
      if (source.localName === 'use') uses.unshift(source as SVGUseElement)
      for (const use of uses) {
        const href = use.getAttribute('href') ?? use.getAttribute('xlink:href') ?? ''
        const tree = use.getRootNode() as Document | ShadowRoot
        const target = href.startsWith('#') ? tree.getElementById(href.slice(1)) : null
        if (!target || seen.has(target)) continue
        seen.add(target)
        if (!this.source.contains(target)) observer.observe(target, options)
        pending.push(target)
      }
    }
  }

  override dispose(): void {
    if (this.#d) return
    this.#d = true
    this.#g++
    this.#a?.abort(abortError('The DOM Slug instance was disposed'))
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
    this.#r?.dispose()
    this.#to?.clear()
    this.#a = this.#ro = this.#mo = this.#uf = this.#c = this.#r = this.#to = this.snapshot = null
    this.#f = this.#t = this.#w = this.#h = 0
    this.#cm = false
    this.#as = this.#ls = ''
    this.#st = EMPTY_SLUG_STATS
    this.source.classList.remove('sdf-selectable')
    this.clear()
    super.dispose()
  }
}
