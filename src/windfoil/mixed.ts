import {
  Group,
  InstancedBufferAttribute,
  Mesh,
  type InstancedBufferGeometry,
  type WebGPURenderer,
} from 'three/webgpu'
import type {
  AnalyticBuildCallbacks,
  AnalyticContentBundle,
  AnalyticRetainedResult,
  DomExtrasModuleType,
} from '../dom/domAnalytic.js'
import type * as ReflowModule from '../text/reflow.js'
import type { ReflowState } from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type { ContentExtrasController, StagedExtras } from '../dom/domExtras.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphLayout,
  SdfAtlas,
  SdfDropShadowOptions,
  SdfMotionOptions,
  SdfOutlineOptions,
  WindfoilOptions,
} from '../types.js'
import type { TracedOutlines } from './tracedOutlines.js'
import type { WindfoilBackend, WindfoilBuildOptions } from './runtime.js'
import type { WindfoilGlyphHeader } from './preprocess.js'
import type { GlyphTextMaterial, GlyphKeepHook } from '../text/GlyphTextMaterial.js'
import { isAnimatedMotion } from '../text/GlyphTextMaterial.js'
import {
  createGlyphGeometry,
  glyphContentFits,
  needsRunMotion,
  updateGlyphContent,
} from '../text/geometry.js'
import { SNAPSHOT_FLAG_RUN_MOTION, isUnclippedSnapshot, snapshotFlags } from '../dom/markup.js'
import type { SnapshotIncrementalPatch } from '../dom/snapshotIncremental.js'
import {
  GLYPH_RECTS_KEY,
  UNIFORM_DEPTH,
  attrOf,
  byte,
  flushAttributeUpdate,
  glyphRectTable,
  hasDecorations,
  metaSize,
  setBounds,
} from '../text/geometryUtils.js'
import { SdfTextMaterial } from '../text/SdfTextMaterial.js'
import {
  UNIFORM_EM,
  fillWindfoilGlyphRect,
  fixedGlyphEm,
  headroomGeos,
  invalidateAnalyticGeometry,
} from './geometry.js'

export type AnalyticIncrementalPatch = SnapshotIncrementalPatch & {
  readonly colorOnly?: boolean
}

export type PatchMatchesPrev = (
  patch: SnapshotIncrementalPatch,
  prev: DomLayoutSnapshot | null,
) => boolean

export async function buildAnalytic(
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
  let provider = analytic.outlineProvider
  if (provider !== undefined && typeof provider !== 'function') {
    throw new TypeError(
      `DomSdf: textBackend "${backendKind}" requires ${backendKind}.outlineProvider`,
    )
  }
  let traced = existingTraced
  const createdTraced = !traced && !provider
  let resolved: WindfoilBuildOptions
  if (provider) {
    resolved = { ...analytic, outlineProvider: provider }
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
    provider = traced.provider
    resolved = {
      ...analytic,
      fallback: analytic.fallback ?? 'sdf-glyphs',
      outlineProvider: provider,
    }
  }
  try {
    const build = (await callbacks.preloadBackend) ?? (await callbacks.loadBackend(backendKind))
    return {
      retained: await build(renderer, snapshot.requests, resolved, signal, {
        build: callbacks.buildAtlas,
        ...(callbacks.appendAtlas ? { append: callbacks.appendAtlas } : {}),
        effects: opts,
        headroom,
      }),
      traced,
    }
  } catch (error) {
    if (createdTraced) traced?.dispose?.()
    throw error
  }
}

export async function applyAnalyticContent(
  snapshot: DomLayoutSnapshot,
  backend: WindfoilBackend,
  options: DomSdfOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  currentContent: AnalyticContentBundle | null,
  canUpdateInPlace: boolean,
  extrasMod: DomExtrasModuleType | null,
  signal: AbortSignal,
  throwIfAborted: (s: AbortSignal) => void,
  patch?: AnalyticIncrementalPatch | null,
  patchMatchesPrev?: PatchMatchesPrev | null,
): Promise<AnalyticContentBundle | null> {
  const wantGlyphEm = !!tone?.dilationPx
  const prevGlyphEm = currentContent ? !!currentContent.m.tone?.dilates : null
  if (canUpdateInPlace && currentContent) {
    backend.setGlyphEm(wantGlyphEm)
    let updated: boolean
    try {
      updated = currentContent.u(snapshot, backend, motion, tone, patch, patchMatchesPrev)
    } catch (error) {
      backend.setGlyphEm(prevGlyphEm!)
      throw error
    }
    if (updated) return null
    backend.setGlyphEm(prevGlyphEm!)
  }
  // Keep the cancellation boundary before allocating a replacement mesh.
  await Promise.resolve()
  throwIfAborted(signal)
  return createAnalytic(snapshot, backend, options, motion, tone, extrasMod, prevGlyphEm)
}

export function syncMergedRects(
  ext: ReturnType<typeof createExtraTextParts> | undefined,
  snap: DomLayoutSnapshot,
  geom: InstancedBufferGeometry,
): void {
  if (!ext) return
  if (hasDecorations(snap)) ext.mergeRects(snap, geom)
  else Reflect.deleteProperty(geom.userData, GLYPH_RECTS_KEY)
}

export function canUpdateGeometryOnly(prev: DomLayoutSnapshot, next: DomLayoutSnapshot): boolean {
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

const reqHasShape = new WeakMap<readonly DomLayoutSnapshot['requests'][number][], boolean>()
const growableGeos = new WeakSet<InstancedBufferGeometry>()

export function analyticStats(
  snap: DomLayoutSnapshot,
  backend: WindfoilBackend,
  hasSvg: unknown,
): readonly [number, number, number, number, number] {
  const gMap = backend.companion?.glyphs
  const sw = backend.sizeSwitch?.keys
  if (!gMap?.size && !sw?.size && !hasSvg) {
    let hasShape = reqHasShape.get(snap.requests)
    if (hasShape === undefined) {
      hasShape = snap.requests.some((r) => r.shape)
      reqHasShape.set(snap.requests, hasShape)
    }
    if (!hasShape) return [snap.glyphs.length, 0, 0, 0, 0]
  }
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
    if (slot && !backend.analyticCovers(glyph.glyphKey)) {
      if (slot.color) cg++
      fb++
    }
  }
  return [gc, sc, cg, fb, sk]
}

export function maybeExpandAnalytic(
  prevGeo: InstancedBufferGeometry,
  nextGeo: InstancedBufferGeometry,
  snap: DomLayoutSnapshot,
): void {
  const n = Math.max(snap.glyphs.length, nextGeo.instanceCount)
  const prevCap = (prevGeo.getAttribute('sdfRect') as { count?: number } | undefined)?.count ?? 0
  if ((growableGeos.has(prevGeo) || n > prevCap) && n > 0) {
    expandAnalyticCapacity(nextGeo, Math.max(n + 32, (n * 5 + 3) >> 2))
    growableGeos.add(nextGeo)
  }
}

export function updateOrReflowAnalytic(
  geometry: InstancedBufferGeometry,
  prevSnapshot: DomLayoutSnapshot,
  nextSnapshot: DomLayoutSnapshot,
  prevBackend: WindfoilBackend,
  nextBackend: WindfoilBackend,
  prevAtlasSize: number,
  strength: number,
  plainBundle: boolean,
  omitUnclipped: boolean,
  omitZeroMeta: boolean,
): number | null {
  const seq =
    plainBundle &&
    !nextBackend.layered &&
    nextBackend === prevBackend &&
    nextBackend.glyphs.size === prevAtlasSize &&
    canUpdateGeometryOnly(prevSnapshot, nextSnapshot)
      ? nextBackend.reflowGeometry(geometry, nextSnapshot, strength)
      : null
  return (
    seq ??
    nextBackend.updateGeometry(
      geometry,
      nextSnapshot,
      strength,
      undefined,
      true,
      omitUnclipped,
      omitZeroMeta,
    )
  )
}

export function expandAnalyticCapacity(geometry: InstancedBufferGeometry, cap: number): void {
  const attrs = geometry.attributes
  for (const name of Object.keys(attrs)) {
    const attr = attrs[name]
    if (!(attr instanceof InstancedBufferAttribute) || attr.count >= cap) continue
    const Ctor = attr.array.constructor as new (n: number) => Float32Array | Uint8Array
    const next = new Ctor(cap * attr.itemSize)
    next.set(attr.array)
    geometry.setAttribute(
      name,
      new InstancedBufferAttribute(next, attr.itemSize, attr.normalized, attr.meshPerAttribute),
    )
  }
  const own = geometry.userData['ultraOwnGlyphRects'] as Float32Array | undefined
  if (own && own.length < cap * 4) {
    const nextOwn = new Float32Array(cap * 4)
    nextOwn.set(own)
    geometry.userData['ultraOwnGlyphRects'] = nextOwn
    if (geometry.userData[GLYPH_RECTS_KEY] === own) geometry.userData[GLYPH_RECTS_KEY] = nextOwn
  }
  headroomGeos.add(geometry)
}

function patchMatchesSnapshotStructure(
  patch: AnalyticIncrementalPatch,
  prevSnapshot: DomLayoutSnapshot,
  nextSnapshot: DomLayoutSnapshot,
): boolean {
  const prevGlyphs = prevSnapshot.glyphs
  const nextGlyphs = nextSnapshot.glyphs
  const { dirtyStart, dirtyOldEnd, dirtyNewEnd, prevCount, newCount } = patch
  if (
    dirtyStart < 0 ||
    dirtyOldEnd < dirtyStart ||
    dirtyNewEnd < dirtyStart ||
    dirtyOldEnd > prevCount ||
    prevGlyphs.length !== prevCount ||
    nextGlyphs.length !== newCount ||
    newCount !== prevCount + (dirtyNewEnd - dirtyOldEnd)
  ) {
    return false
  }
  if (
    dirtyStart > 0 &&
    (nextGlyphs[0] !== prevGlyphs[0] || nextGlyphs[dirtyStart - 1] !== prevGlyphs[dirtyStart - 1])
  ) {
    return false
  }
  if (
    dirtyOldEnd < prevCount &&
    (nextGlyphs[dirtyNewEnd] !== prevGlyphs[dirtyOldEnd] ||
      nextGlyphs[newCount - 1] !== prevGlyphs[prevCount - 1])
  ) {
    return false
  }
  return true
}

function incAnalytic(
  geometry: InstancedBufferGeometry,
  prevSnapshot: DomLayoutSnapshot,
  nextSnapshot: DomLayoutSnapshot,
  nextBackend: WindfoilBackend,
  latestBackend: WindfoilBackend,
  motionPadding: number,
  blocked: boolean,
  attrsOk: boolean,
  patch: AnalyticIncrementalPatch,
  patchMatchesPrev?: PatchMatchesPrev | null,
): number | null {
  if (blocked || !attrsOk || nextBackend.layered || nextBackend !== latestBackend) return null
  return updateIncrementalAnalyticGeometry(
    geometry,
    prevSnapshot,
    nextSnapshot,
    nextBackend.glyphs,
    motionPadding,
    !!nextBackend.glyphEm,
    patch,
    patchMatchesPrev,
  )
}

export const ops = [
  incAnalytic,
  maybeExpandAnalytic,
  updateOrReflowAnalytic,
  analyticStats,
  syncMergedRects,
] as const

export function updateIncrementalAnalyticGeometry(
  geometry: InstancedBufferGeometry,
  prevSnapshot: DomLayoutSnapshot,
  nextSnapshot: DomLayoutSnapshot,
  glyphsMap: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  fontEm: boolean,
  patch: AnalyticIncrementalPatch,
  patchMatchesPrev?: PatchMatchesPrev | null,
): number | null {
  if (patchMatchesPrev && !patchMatchesPrev(patch, prevSnapshot)) return null
  if (!patchMatchesSnapshotStructure(patch, prevSnapshot, nextSnapshot)) return null
  const { dirtyStart, dirtyOldEnd, dirtyNewEnd, prevCount, newCount } = patch
  if (
    geometry.instanceCount !== prevCount ||
    geometry.attributes['windfoilLayer'] !== undefined ||
    needsRunMotion(nextSnapshot)
  ) {
    return null
  }
  const rectAttr = attrOf<Float32Array>(geometry, 'sdfRect')
  const colorAttr = attrOf<Uint8Array>(geometry, 'sdfColor')
  const boundsAttr = attrOf<Float32Array>(geometry, 'windfoilBounds')
  const bandAttr = attrOf<Float32Array>(geometry, 'windfoilBand')
  if (
    rectAttr?.itemSize !== 4 ||
    colorAttr?.itemSize !== 4 ||
    boundsAttr?.itemSize !== 4 ||
    bandAttr?.itemSize !== 4
  ) {
    return null
  }
  const capacity = rectAttr.count
  if (
    colorAttr.count !== capacity ||
    boundsAttr.count !== capacity ||
    bandAttr.count !== capacity
  ) {
    return null
  }
  const clipAttr = attrOf<Float32Array>(geometry, 'sdfClip')
  if (clipAttr && (clipAttr.itemSize !== 4 || clipAttr.count !== capacity)) return null
  const metaAttr = attrOf<Float32Array>(geometry, 'sdfMeta')
  const expectedMeta = fontEm ? 3 : metaSize(nextSnapshot)
  if (
    metaAttr
      ? metaAttr.itemSize !== expectedMeta || metaAttr.count !== capacity
      : fontEm
        ? metaSize(nextSnapshot) !== 2
        : expectedMeta !== 2
  ) {
    return null
  }
  const headroom = headroomGeos.has(geometry)
  const minCount = capacity <= 64 ? 0 : headroom ? capacity >> 1 : capacity - (capacity >> 2)
  if (newCount > capacity || (newCount < prevCount && newCount < minCount)) return null

  const delta = dirtyNewEnd - dirtyOldEnd
  const nextGlyphs = nextSnapshot.glyphs
  const ranges = patch.dirtyRanges ?? [dirtyStart, dirtyNewEnd]
  if (patch.colorOnly && delta === 0) {
    const colors = colorAttr.array
    let prevCol: GlyphLayout['color'] | undefined
    let c0 = 0
    let c1 = 0
    let c2 = 0
    let c3 = 0
    for (let j = 0; j < ranges.length; j += 2) {
      let cStart = 0
      let cEnd = -1
      for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
        const col = nextGlyphs[i]!.color
        if (col !== prevCol) {
          prevCol = col
          c0 = byte(col[0])
          c1 = byte(col[1])
          c2 = byte(col[2])
          c3 = byte(col[3])
        }
        const off = i * 4
        if (
          colors[off] !== c0 ||
          colors[off + 1] !== c1 ||
          colors[off + 2] !== c2 ||
          colors[off + 3] !== c3
        ) {
          colors[off] = c0
          colors[off + 1] = c1
          colors[off + 2] = c2
          colors[off + 3] = c3
          if (cEnd < 0) cStart = off
          cEnd = off + 4
        }
      }
      flushAttributeUpdate(colorAttr, cStart, cEnd)
    }
    invalidateAnalyticGeometry(geometry)
    return patch.maxSequence
  }

  const uniformRec = geometry as unknown as Record<symbol, number>
  let nextZ = 0
  let expectedEm = 0
  if (!metaAttr) {
    if (patch.constZ === null) return null
    nextZ = patch.constZ
    if (fontEm) {
      if (newCount === 0) {
        expectedEm = 0
      } else if (patch.dirtyRanges || dirtyStart > 0 || dirtyOldEnd < prevCount) {
        const prevEm = uniformRec[UNIFORM_EM]
        if (prevEm === undefined) return null
        expectedEm = prevEm
      } else {
        expectedEm = fixedGlyphEm(nextGlyphs[dirtyStart]!)
      }
    }
  }

  const checkClip = !clipAttr && !isUnclippedSnapshot(nextSnapshot)
  let prevKey: string | undefined
  let prevHeader: WindfoilGlyphHeader | undefined
  for (let j = 0; j < ranges.length; j += 2) {
    for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
      const glyph = nextGlyphs[i]!
      if (glyph.motionOrigin) return null
      const key = glyph.glyphKey
      const header =
        key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphsMap.get(key)))
      if (!header?.monotonePieceCount || (header.layers?.length ?? 1) > 1) return null
      const layer = header.layers?.[0] ?? header
      if ('paintKind' in layer) return null
      if (!metaAttr) {
        if (glyph.z !== nextZ) return null
        if (fontEm && fixedGlyphEm(glyph) !== expectedEm) return null
      }
      if (checkClip) {
        const scale = glyph.fontSize / header.unitsPerEm
        const baseline = glyph.lineBottom + (glyph.baselineOffset ?? -header.descent * scale)
        const ox = glyph.originX
        const b = layer.bbox
        const c = glyph.clip
        if (
          ox + b[0] * scale < c[0] ||
          baseline + b[1] * scale < c[1] ||
          ox + b[2] * scale > c[2] ||
          baseline + b[3] * scale > c[3]
        ) {
          return null
        }
      }
    }
  }

  invalidateAnalyticGeometry(geometry)
  const rects = rectAttr.array
  const colors = colorAttr.array
  const bounds = boundsAttr.array
  const bands = bandAttr.array
  const clips = clipAttr ? clipAttr.array : null
  const metadata = metaAttr ? metaAttr.array : null

  const trackSameLen = delta === 0
  if (delta !== 0 && dirtyOldEnd < prevCount) {
    rects.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
    colors.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
    bounds.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
    bands.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
    clips?.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
    metadata?.copyWithin(
      dirtyNewEnd * expectedMeta,
      dirtyOldEnd * expectedMeta,
      prevCount * expectedMeta,
    )
  }

  const writeF = (
    arr: Float32Array,
    off: number,
    a: number,
    b: number,
    c: number,
    d: number,
    s: number,
    e: number,
  ): readonly [number, number] => {
    if (trackSameLen) {
      const fa = Math.fround(a),
        fb = Math.fround(b),
        fc = Math.fround(c),
        fd = Math.fround(d)
      if (arr[off] === fa && arr[off + 1] === fb && arr[off + 2] === fc && arr[off + 3] === fd) {
        return [s, e]
      }
      arr[off] = fa
      arr[off + 1] = fb
      arr[off + 2] = fc
      arr[off + 3] = fd
      return [e < 0 ? off : s, off + 4]
    }
    arr[off] = a
    arr[off + 1] = b
    arr[off + 2] = c
    arr[off + 3] = d
    return [s, e]
  }

  prevKey = undefined
  prevHeader = undefined
  let prevCol: GlyphLayout['color'] | undefined
  let c0 = 0,
    c1 = 0,
    c2 = 0,
    c3 = 0
  for (let j = 0; j < ranges.length; j += 2) {
    let rS = 0,
      rE = -1,
      clS = 0,
      clE = -1,
      coS = 0,
      coE = -1,
      mS = 0,
      mE = -1,
      boS = 0,
      boE = -1,
      baS = 0,
      baE = -1
    for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
      const glyph = nextGlyphs[i]!
      const key = glyph.glyphKey
      const header =
        key === prevKey ? prevHeader! : ((prevKey = key), (prevHeader = glyphsMap.get(key)!))
      const layer = header.layers?.[0] ?? header
      const off = i * 4
      const scale = glyph.fontSize / header.unitsPerEm
      const baseline = glyph.lineBottom + (glyph.baselineOffset ?? -header.descent * scale)
      const ox = glyph.originX
      const b = layer.bbox
      ;[rS, rE] = writeF(
        rects,
        off,
        ox + b[0] * scale,
        baseline + b[1] * scale,
        ox + b[2] * scale,
        baseline + b[3] * scale,
        rS,
        rE,
      )
      if (clips) {
        const c = glyph.clip
        ;[clS, clE] = writeF(clips, off, c[0], c[1], c[2], c[3], clS, clE)
      }
      const col = glyph.color
      if (col !== prevCol) {
        prevCol = col
        c0 = byte(col[0])
        c1 = byte(col[1])
        c2 = byte(col[2])
        c3 = byte(col[3])
      }
      if (!trackSameLen) {
        colors[off] = c0
        colors[off + 1] = c1
        colors[off + 2] = c2
        colors[off + 3] = c3
      } else if (
        colors[off] !== c0 ||
        colors[off + 1] !== c1 ||
        colors[off + 2] !== c2 ||
        colors[off + 3] !== c3
      ) {
        colors[off] = c0
        colors[off + 1] = c1
        colors[off + 2] = c2
        colors[off + 3] = c3
        if (coE < 0) coS = off
        coE = off + 4
      }
      if (metadata) {
        const m = i * expectedMeta
        const em = expectedMeta === 3 ? (fontEm ? fixedGlyphEm(glyph) : (glyph.switchEm ?? 0)) : 0
        if (!trackSameLen) {
          metadata[m] = glyph.sequence
          metadata[m + 1] = glyph.z
          if (expectedMeta === 3) metadata[m + 2] = em
        } else if (
          metadata[m] !== Math.fround(glyph.sequence) ||
          metadata[m + 1] !== Math.fround(glyph.z) ||
          (expectedMeta === 3 && metadata[m + 2] !== Math.fround(em))
        ) {
          metadata[m] = glyph.sequence
          metadata[m + 1] = glyph.z
          if (expectedMeta === 3) metadata[m + 2] = em
          if (mE < 0) mS = m
          mE = m + expectedMeta
        }
      }
      ;[boS, boE] = writeF(bounds, off, b[0], b[1], b[2], b[3], boS, boE)
      ;[baS, baE] = writeF(
        bands,
        off,
        layer.rowBase,
        layer.bandCount,
        layer.bandH,
        layer.invH,
        baS,
        baE,
      )
    }
    if (trackSameLen) {
      flushAttributeUpdate(rectAttr, rS, rE)
      if (clipAttr) flushAttributeUpdate(clipAttr, clS, clE)
      flushAttributeUpdate(colorAttr, coS, coE)
      if (metaAttr) flushAttributeUpdate(metaAttr, mS, mE)
      flushAttributeUpdate(boundsAttr, boS, boE)
      flushAttributeUpdate(bandAttr, baS, baE)
    }
  }

  geometry.instanceCount = newCount
  if (!metaAttr) {
    uniformRec[UNIFORM_DEPTH] = nextZ
    if (fontEm) uniformRec[UNIFORM_EM] = expectedEm
  }
  if (!trackSameLen) {
    const fEnd = dirtyOldEnd < prevCount ? newCount : dirtyNewEnd
    flushAttributeUpdate(rectAttr, dirtyStart * 4, fEnd * 4)
    if (clipAttr) flushAttributeUpdate(clipAttr, dirtyStart * 4, fEnd * 4)
    flushAttributeUpdate(colorAttr, dirtyStart * 4, fEnd * 4)
    if (metaAttr) flushAttributeUpdate(metaAttr, dirtyStart * expectedMeta, fEnd * expectedMeta)
    flushAttributeUpdate(boundsAttr, dirtyStart * 4, fEnd * 4)
    flushAttributeUpdate(bandAttr, dirtyStart * 4, fEnd * 4)
  }
  setBounds(
    geometry,
    nextSnapshot.width,
    nextSnapshot.height,
    motionPadding,
    patch.minZ,
    patch.maxZ,
  )
  return patch.maxSequence
}

const scratchRect: [number, number, number, number] = [0, 0, 0, 0]

function maxSequenceOf(glyphs: DomLayoutSnapshot['glyphs']): number {
  let max = 0
  for (let i = 0, len = glyphs.length; i < len; i++) {
    const seq = glyphs[i]!.sequence
    if (seq > max) max = seq
  }
  return max
}

type TextMesh = Mesh<InstancedBufferGeometry, GlyphTextMaterial>
interface Part {
  mesh: TextMesh
  readonly covers: (key: string) => boolean
  readonly build: (snapshot: DomLayoutSnapshot, strength: number) => InstancedBufferGeometry
  readonly fits: (snapshot: DomLayoutSnapshot) => boolean
  readonly fitsMotion: (snapshot: DomLayoutSnapshot) => boolean
  readonly update: (snapshot: DomLayoutSnapshot, strength: number) => void
}
type SdfMaterialEffectsOptions = Omit<DomSdfOptions, 'outline' | 'dropShadow'> & {
  readonly outline?: SdfOutlineOptions
  readonly dropShadow?: SdfDropShadowOptions
}

function resolveSdfEffects(src: DomSdfOptions): SdfMaterialEffectsOptions {
  if (typeof src.outline !== 'string' && typeof src.dropShadow !== 'string') {
    return src as SdfMaterialEffectsOptions
  }
  const { outline, dropShadow, ...rest } = src
  return {
    ...rest,
    ...(typeof outline === 'object' ? { outline } : {}),
    ...(typeof dropShadow === 'object' ? { dropShadow } : {}),
  }
}

/**
 * Optional colour and SDF companions. Loaded only when a backend actually has extra parts.
 * `motion` false builds them static, like the primary; `strength` pads their bounds.
 */
export function createExtraTextParts(
  snapshot: DomLayoutSnapshot,
  backend: WindfoilBackend,
  options: DomSdfOptions,
  motion: SdfMotionOptions | false,
  strength = (motion === false ? undefined : motion.strength) ?? 18,
  omitUnclipped = false,
) {
  const parts: Part[] = []
  const hasMotion = isAnimatedMotion(motion)
  const resolvedMotion = hasMotion ? motion : false
  const sequence = maxSequenceOf(snapshot.glyphs)
  const add = (
    build: Part['build'],
    material: () => GlyphTextMaterial,
    covers: Part['covers'],
    fits: (geometry: InstancedBufferGeometry, layout: DomLayoutSnapshot) => boolean,
    update: (
      geometry: InstancedBufferGeometry,
      layout: DomLayoutSnapshot,
      strength: number,
    ) => unknown,
    name: string,
    order: number,
    cast = true,
    fitsMotion: Part['fitsMotion'] = () => true,
  ): void => {
    const geometry = build(snapshot, strength)
    let mesh: TextMesh
    try {
      mesh = new Mesh(geometry, material())
    } catch (error) {
      geometry.dispose()
      throw error
    }
    mesh.name = name
    mesh.renderOrder = order
    mesh.castShadow = cast && options.castShadow !== false
    mesh.frustumCulled = false
    mesh.matrixAutoUpdate = false
    mesh.updateMatrix()
    const part: Part = {
      mesh,
      covers,
      build,
      fits: (layout) => fits(part.mesh.geometry, layout),
      fitsMotion,
      update: (layout, padding) => {
        update(part.mesh.geometry, layout, padding)
      },
    }
    parts.push(part)
  }
  try {
    const color = backend.color
    if (color)
      add(
        (layout, padding) =>
          color.createGeometry(layout, padding, backend.motionOrdinals(layout)).geometry,
        () => color.createMaterial({ ...options, motion: resolvedMotion, maxSequence: sequence }),
        (key) => !!color.glyphs.get(key)?.monotonePieceCount,
        (geometry, layout) => color.contentFits(geometry, layout),
        (geometry, layout, padding) =>
          color.updateGeometry(geometry, layout, padding, backend.motionOrdinals(layout)),
        'ultra-text Windfoil colour glyphs',
        2.25,
      )
    const atlas = backend.companion
    if (atlas) {
      const sizeSwitch = backend.sizeSwitch
      // Size-switched glyphs share the primary's anchors and carry their switch em.
      const switched = (layout: DomLayoutSnapshot): DomLayoutSnapshot =>
        backend.switchedLayout?.(layout) ?? sizeSwitch?.layout(layout, !!backend.glyphEm) ?? layout
      const addSdf = (
        subAtlas: SdfAtlas,
        matOpts: SdfMaterialEffectsOptions & { readonly underlay?: boolean },
        keepGlyph: GlyphKeepHook | undefined,
        name: string,
        order: number,
        layoutOf = switched,
        cast?: boolean,
        bounds?: (
          geometry: InstancedBufferGeometry,
          layout: DomLayoutSnapshot,
          padding: number,
        ) => void,
      ) => {
        const hasEffects = Boolean(matOpts.outline ?? matOpts.dropShadow)
        const geomOpts = {
          omitUnclipped: omitUnclipped && !hasEffects,
          allowTrimWithRunMotion: Boolean(sizeSwitch && !hasEffects),
        }
        const partRunMotion = hasMotion || needsRunMotion(layoutOf(snapshot))
        add(
          (layout, padding) => {
            const geometry = createGlyphGeometry(
              layoutOf(layout),
              subAtlas,
              padding,
              partRunMotion ? backend.motionOrdinals(layout) : undefined,
              geomOpts,
            ).geometry
            bounds?.(geometry, layout, padding)
            return geometry
          },
          () =>
            new SdfTextMaterial({
              ...matOpts,
              atlas: subAtlas.texture,
              atlasWidth: subAtlas.width,
              atlasHeight: subAtlas.height,
              pxRange: subAtlas.pxRange,
              bakeSize: subAtlas.bakeSize,
              shapeTop: subAtlas.shapeTop,
              motion: resolvedMotion,
              runMotion: partRunMotion,
              maxSequence: sequence,
              ...(keepGlyph ? { keepGlyph } : {}),
              ...(subAtlas.colorLayer &&
              (options.colorGlyphs !== 'none' ||
                snapshot.requests.some((request) => request.shape?.bitmap))
                ? { colorLayer: subAtlas.colorLayer }
                : {}),
            }),
          (key) => subAtlas.glyphs.has(key),
          (geometry, layout) => {
            const partLayout = layoutOf(layout)
            return (
              (partRunMotion || !needsRunMotion(partLayout)) &&
              glyphContentFits(
                geometry,
                partLayout,
                subAtlas,
                partRunMotion ? backend.motionOrdinals(layout) : undefined,
                false,
                geomOpts,
              )
            )
          },
          (geometry, layout, padding) => {
            updateGlyphContent(
              geometry,
              layoutOf(layout),
              subAtlas,
              padding,
              partRunMotion ? backend.motionOrdinals(layout) : undefined,
              true,
              geomOpts,
            )
            bounds?.(geometry, layout, padding)
          },
          name,
          order,
          cast,
          (layout) => partRunMotion || !needsRunMotion(layoutOf(layout)),
        )
      }
      const effects = backend.effects
      if (effects) {
        // The underlay moves with the glyph it outlines: it scales about the primary's or the
        // colour part's anchor, with that part's ordinal, not about the centre of its SDF cell.
        const anchors = new WeakMap<DomLayoutSnapshot, DomLayoutSnapshot>()
        const anchored = (layout: DomLayoutSnapshot): DomLayoutSnapshot => {
          let result = anchors.get(layout)
          if (!result) {
            const base = switched(layout)
            const ordinals = backend.motionOrdinals(layout)
            const srcGlyphs = base.glyphs
            const outGlyphs = new Array<(typeof srcGlyphs)[number]>(srcGlyphs.length)
            let hasMotionOrigin = false
            for (let index = 0; index < srcGlyphs.length; index++) {
              const glyph = srcGlyphs[index]!
              const composite = backend.color?.glyphs.get(glyph.glyphKey)
              const header = composite ?? backend.glyphs.get(glyph.glyphKey)
              if (glyph.motionOrigin || !header) {
                if (glyph.motionOrigin) hasMotionOrigin = true
                outGlyphs[index] = glyph
                continue
              }
              hasMotionOrigin = true
              const [x0, y0, x1, y1] = header.bbox
              const clip = composite?.clipBox
              fillWindfoilGlyphRect(
                glyph,
                header,
                clip
                  ? [
                      Math.max(x0, clip[0]),
                      Math.max(y0, clip[1]),
                      Math.min(x1, clip[2]),
                      Math.min(y1, clip[3]),
                    ]
                  : header.bbox,
                scratchRect,
              )
              outGlyphs[index] = {
                ...glyph,
                motionOrigin: [
                  (scratchRect[0] + scratchRect[2]) / 2,
                  (scratchRect[1] + scratchRect[3]) / 2,
                  ordinals[index]!,
                ],
              }
            }
            result = { ...base, glyphs: outGlyphs }
            const flags = snapshotFlags.get(base)
            if (flags !== undefined) {
              snapshotFlags.set(result, hasMotionOrigin ? flags | SNAPSHOT_FLAG_RUN_MOTION : flags)
            }
            anchors.set(layout, result)
          }
          return result
        }
        // Glyphs that the primary or the colour part draws from outlines keep that exact fill,
        // over an underlay of their ring and shadow at the fill's render order. DomSdf makes it
        // before the fill, so that three draws it first at their shared depth while separate
        // texts still sort by depth. Glyphs without outlines, and size-switched ones while
        // small, stay whole SDF text, effects included.
        const { outline: _outline, dropShadow: _dropShadow, ...plain } = options
        const slots = [...atlas.glyphs]
        const underlaid = slots.filter(([key]) => backend.analyticCovers(key))
        const whole = slots.filter(([key]) => !backend.glyphs.has(key) || sizeSwitch?.keys.has(key))
        if (underlaid.length)
          addSdf(
            { ...atlas, glyphs: new Map(underlaid) },
            resolveSdfEffects({ ...plain, ...effects, underlay: true } as DomSdfOptions),
            sizeSwitch?.windfoil,
            'ultra-text text effects',
            2,
            anchored,
            // Shadow maps take the ring from the underlay, which casts its SDF fill with it so
            // that no crack opens along the ring's inner edge. A drop shadow alone adds nothing.
            !!effects.outline,
            // That shared depth is the projected centre of each geometry's bounding sphere, which
            // three compares before their age. The underlay also holds the colour part's glyphs,
            // which data-sdf-depth may lift or lower: it takes the text's bounds, those of the
            // glyphs the primary draws, so that the two always tie.
            (geometry, layout, padding) => {
              let minZ = 0,
                maxZ = 0
              for (const glyph of layout.glyphs)
                if (backend.primaryCovers(glyph.glyphKey)) {
                  if (glyph.z < minZ) minZ = glyph.z
                  if (glyph.z > maxZ) maxZ = glyph.z
                }
              setBounds(geometry, layout.width, layout.height, padding, minZ, maxZ)
            },
          )
        if (whole.length)
          addSdf(
            { ...atlas, glyphs: new Map(whole) },
            resolveSdfEffects(options),
            sizeSwitch?.sdf,
            'ultra-text fallback glyphs',
            2.5,
          )
      } else {
        addSdf(
          atlas,
          resolveSdfEffects(options),
          sizeSwitch?.sdf,
          'ultra-text fallback glyphs',
          2.5,
        )
      }
    }
  } catch (error) {
    for (const part of parts) {
      part.mesh.geometry.dispose()
      part.mesh.material.dispose()
    }
    throw error
  }
  let mergedBuf: Float32Array | null = null
  let mergedCursors: Uint32Array | null = null
  let mergedSources: ArrayLike<number>[] | null = null
  const meshes = parts.map((part) => part.mesh)
  return {
    meshes,
    /**
     * Moves these parts into the meshes of the ones they replace, and releases what those held.
     * Three draws meshes of one render order and depth by age: a new underlay would cover its text.
     */
    moveInto(old: readonly TextMesh[]): void {
      old.forEach((mesh, index) => {
        const { geometry, material } = mesh
        mesh.geometry = meshes[index]!.geometry
        mesh.material = meshes[index]!.material
        meshes[index] = parts[index]!.mesh = mesh
        geometry.dispose()
        material.dispose()
      })
    },
    /** For animated parts; static ones are swapped whole (see DomSdf's bundle). */
    setMotion(value: SdfMotionOptions) {
      for (const part of parts) part.mesh.material.setMotion(value)
    },
    fitsMotion(layout: DomLayoutSnapshot): boolean {
      return parts.every((part) => part.fitsMotion(layout))
    },
    prepare(
      layout: DomLayoutSnapshot,
      padding: number,
    ): readonly (InstancedBufferGeometry | null)[] {
      const staged: (InstancedBufferGeometry | null)[] = []
      try {
        for (const part of parts)
          staged.push(part.fits(layout) ? null : part.build(layout, padding))
        return staged
      } catch (error) {
        for (const geometry of staged) geometry?.dispose()
        throw error
      }
    },
    commit(
      staged: readonly (InstancedBufferGeometry | null)[],
      layout: DomLayoutSnapshot,
      padding: number,
    ): number {
      const max = maxSequenceOf(layout.glyphs)
      for (let index = 0; index < parts.length; index++) {
        const part = parts[index]!
        const next = staged[index]
        if (next) {
          const old = part.mesh.geometry
          part.mesh.geometry = next
          old.dispose()
        } else part.update(layout, padding)
        part.mesh.material.maxSequence.value = max
      }
      return max
    },
    mergeRects(layout: DomLayoutSnapshot, primary: InstancedBufferGeometry) {
      if (parts.length === 0) {
        const own = primary.userData['ultraOwnGlyphRects'] as Float32Array | undefined
        if (own) primary.userData[GLYPH_RECTS_KEY] = own
        else Reflect.deleteProperty(primary.userData, GLYPH_RECTS_KEY)
        return
      }
      const nSources = 1 + parts.length
      const sources = (mergedSources ??= new Array<ArrayLike<number>>(nSources))
      sources[0] =
        (primary.userData['ultraOwnGlyphRects'] as Float32Array | undefined) ??
        (primary.userData[GLYPH_RECTS_KEY] !== null &&
        primary.userData[GLYPH_RECTS_KEY] === mergedBuf
          ? primary.getAttribute('sdfRect').array
          : glyphRectTable(primary))
      for (let i = 0; i < parts.length; i++) {
        sources[i + 1] = glyphRectTable(parts[i]!.mesh.geometry)
      }
      const cursors = (mergedCursors ??= new Uint32Array(nSources))
      cursors.fill(0)
      const needed = layout.glyphs.length * 4
      if (!mergedBuf || mergedBuf.length < needed) mergedBuf = new Float32Array(needed)
      const result = mergedBuf.length === needed ? mergedBuf : mergedBuf.subarray(0, needed)
      let target = 0
      for (const glyph of layout.glyphs) {
        // A size-switched glyph is held by the primary and the SDF companion: take the
        // primary's ink rect and advance every holder's row.
        let first = -1
        for (let source = 0; source < nSources; source++) {
          const holds =
            source === 0
              ? backend.primaryCovers(glyph.glyphKey)
              : parts[source - 1]!.covers(glyph.glyphKey)
          if (!holds) continue
          const offset = cursors[source]!++ * 4
          if (first >= 0) continue
          first = source
          const src = sources[source]!
          result[target] = src[offset]!
          result[target + 1] = src[offset + 1]!
          result[target + 2] = src[offset + 2]!
          result[target + 3] = src[offset + 3]!
        }
        if (first >= 0) target += 4
      }
      primary.userData[GLYPH_RECTS_KEY] = result
    },
  }
}

const hasGeomAttr = (g: InstancedBufferGeometry, n: string): boolean => g.hasAttribute(n)

export function createAnalytic(
  snapshot: DomLayoutSnapshot,
  backend: WindfoilBackend,
  options: DomSdfOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  extrasMod: DomExtrasModuleType | null,
  prevGlyphEm: boolean | null,
): AnalyticContentBundle {
  const wantGlyphEm = !!tone?.dilationPx
  backend.setGlyphEm(wantGlyphEm)
  try {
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
    const hasDomExtras = Boolean(
      extrasMod && (snapshot.rects.length > 0 || hasDecorations(snapshot)),
    )
    let ce: ContentExtrasController | null = null
    const canOmitClipFor = (): boolean =>
      !animated && options.fill === undefined && options.vertex === undefined
    const canOmitMetaFor = (): boolean =>
      !animated &&
      !hasExtras &&
      !hasDomExtras &&
      options.fill === undefined &&
      options.vertex === undefined
    const canOmitClip = canOmitClipFor()
    const canOmitMeta = canOmitMetaFor()
    const { geometry: glyphGeometry, maxSequence } = backend.createGeometry(
      snapshot,
      strength,
      undefined,
      canOmitClip,
      canOmitMeta,
    )
    let materialClipped = !canOmitClip || hasGeomAttr(glyphGeometry, 'sdfClip')
    let materialMeta = !canOmitMeta || hasGeomAttr(glyphGeometry, 'sdfMeta')
    const usesColor = (layout: DomLayoutSnapshot): boolean =>
      !!backend.companion?.colorLayer &&
      (options.colorGlyphs !== 'none' || layout.requests.some((request) => request.shape?.bitmap))
    const colorEnabled = usesColor(snapshot)
    const globalSequence = hasExtras ? maxSequenceOf(snapshot.glyphs) : maxSequence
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
        extras = createExtraTextParts(
          snapshot,
          backend,
          materialOptions,
          materialMotion(motion),
          strength,
          canOmitClip,
        )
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
    const addParts = (meshes: readonly Mesh[]): void => {
      for (const mesh of meshes) {
        group.add(mesh)
        ownedMeshes.push(mesh)
      }
      // Three.js draws a render bundle's children as they stand here, without sorting them.
      if (options.renderBundle)
        group.children.sort((a, b) => a.renderOrder - b.renderOrder || a.id - b.id)
    }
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
      (retained.glyphs.get(key)?.monotonePieceCount ?? 0) > 0 ||
      !!retained.companion?.glyphs.has(key)
    try {
      if (extras) {
        addParts(extras.meshes)
        syncMergedRects(extras, snapshot, text.geometry)
      }
      if (hasDomExtras && extrasMod) {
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
    const makeClippedMaterial = (
      retained: WindfoilBackend,
      source: GlyphTextMaterial,
      maxSequenceValue: number,
      liveMotion: SdfMotionOptions | false,
    ): GlyphTextMaterial => {
      const nextMat = retained.createMaterial({
        ...materialOptions,
        clipped: true,
        tone: source.tone?.resolved ?? false,
        maxSequence: maxSequenceValue,
        motion: liveMotion,
      })
      nextMat.side = source.side
      nextMat.shadowSide = source.shadowSide
      nextMat.wireframe = source.wireframe
      nextMat.visible = source.visible
      return nextMat
    }

    let latestSnapshot = snapshot
    let latestBackend = backend
    let prevAtlasSize = backend.glyphs.size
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
        if (!hasGeomAttr(text.geometry, 'sdfClip') || !hasGeomAttr(text.geometry, 'sdfMeta')) {
          const built = latestBackend.createGeometry(latestSnapshot, live.strength ?? 18)
          rebuiltGeo = built.geometry
          rebuiltSeq = built.maxSequence
        }
        const rebuildExtras = Boolean(
          extras?.meshes.some(
            (mesh) =>
              mesh.name !== 'ultra-text Windfoil colour glyphs' &&
              (!hasGeomAttr(mesh.geometry, 'sdfRunMotion') ||
                !hasGeomAttr(mesh.geometry, 'sdfClip')),
          ),
        )
        let rebuiltExtras: ReturnType<typeof createExtraTextParts> | undefined
        const decMesh = ce?.decMesh()
        const meshes: Mesh<InstancedBufferGeometry, GlyphTextMaterial>[] = [
          text,
          ...(rebuildExtras ? [] : (extras?.meshes ?? [])),
          ...(decMesh ? [decMesh] : []),
        ]
        const twins: GlyphTextMaterial[] = []
        const targetSeq = hasExtras
          ? maxSequenceOf(latestSnapshot.glyphs)
          : rebuiltGeo
            ? rebuiltSeq
            : textMaterial.maxSequence.value
        try {
          if (rebuildExtras) {
            rebuiltExtras = createExtraTextParts(
              latestSnapshot,
              latestBackend,
              { ...materialOptions, tone: textMaterial.tone?.resolved ?? false },
              live,
              live.strength ?? 18,
              false,
            )
            if (extras?.meshes.length === rebuiltExtras.meshes.length) {
              for (let i = 0; i < rebuiltExtras.meshes.length; i++) {
                const prev = extras.meshes[i]!.material
                const next = rebuiltExtras.meshes[i]!.material
                next.side = prev.side
                next.shadowSide = prev.shadowSide
                next.wireframe = prev.wireframe
                next.visible = prev.visible
              }
            }
          }
          for (const mesh of meshes) {
            if (mesh === text && !materialClipped) {
              twins.push(makeClippedMaterial(latestBackend, mesh.material, targetSeq, live))
            } else {
              twins.push(mesh.material.withMotion(live))
            }
          }
        } catch (error) {
          rebuiltGeo?.dispose()
          if (rebuiltExtras) {
            for (const mesh of rebuiltExtras.meshes) {
              mesh.geometry.dispose()
              mesh.material.dispose()
            }
          }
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
        }
        if (rebuiltExtras) {
          // One backend always yields the same parts, in the same order.
          rebuiltExtras.moveInto(extras!.meshes)
          extras = rebuiltExtras
          syncMergedRects(extras, latestSnapshot, text.geometry)
        } else if (rebuiltGeo && extras) {
          syncMergedRects(extras, latestSnapshot, text.geometry)
        }
        twins[0]!.maxSequence.value = targetSeq
        if (rebuiltGeo || rebuiltExtras) {
          ce?.updateDec(latestSnapshot, text.geometry, true, live, targetSeq, (key) =>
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
        prevAtlasSize = retained.glyphs.size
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
        prevAtlasSize = latestBackend.glyphs.size
      },
      rf(snap, width, liveMotion, rm: typeof ReflowModule, reflowState: ReflowState | null) {
        latestBackend.setGlyphEm(!!textMaterial.tone?.dilates)
        const state = reflowState ?? rm.createReflowState(snap)
        const prevWidth = latestSnapshot.width
        try {
          const reflowed = rm.reflowSnapshotWithState(snap, width, state)
          const s = liveMotion.strength ?? 18
          if (latestBackend.companion || latestBackend.color) {
            if (!bundle.u(reflowed, latestBackend, liveMotion)) {
              const bad = 'DomSdf.reflow: incompatible retained content'
              if (!materialClipped) {
                const nextMat = makeClippedMaterial(
                  latestBackend,
                  textMaterial,
                  textMaterial.maxSequence.value,
                  materialMotion(liveMotion),
                )
                materialClipped = true
                let ok = false
                try {
                  ok = bundle.u(reflowed, latestBackend, liveMotion)
                } catch (error) {
                  materialClipped = false
                  nextMat.dispose()
                  throw error
                }
                if (!ok) {
                  materialClipped = false
                  nextMat.dispose()
                  throw new Error(bad)
                }
                const prevMat = textMaterial
                nextMat.maxSequence.value = prevMat.maxSequence.value
                text.material = nextMat
                textMaterial = nextMat
                prevMat.dispose()
              } else {
                throw new Error(bad)
              }
            }
          } else {
            let seq = latestBackend.reflowGeometry(text.geometry, reflowed, s)
            if (seq === null) {
              const built = latestBackend.createGeometry(
                reflowed,
                s,
                undefined,
                canOmitClipFor(),
                canOmitMetaFor(),
              )
              if (!materialClipped && hasGeomAttr(built.geometry, 'sdfClip')) {
                let nextMat: GlyphTextMaterial
                try {
                  nextMat = makeClippedMaterial(
                    latestBackend,
                    textMaterial,
                    built.maxSequence,
                    materialMotion(liveMotion),
                  )
                } catch (error) {
                  built.geometry.dispose()
                  throw error
                }
                const prevMat = textMaterial
                text.material = nextMat
                textMaterial = nextMat
                prevMat.dispose()
                materialClipped = true
              }
              if (hasGeomAttr(built.geometry, 'sdfMeta')) materialMeta = true
              swapGeometry(text, built.geometry)
              seq = built.maxSequence
            }
            textMaterial.maxSequence.value = seq
            bundle.ud(reflowed, latestBackend, liveMotion)
          }
          return {
            width: reflowed.width,
            height: reflowed.height,
            lines: reflowed.lineCount,
            state,
          }
        } catch (error) {
          if (latestSnapshot.glyphs === state.glyphs) {
            latestSnapshot = rm.reflowSnapshot(snap, prevWidth)
          }
          throw error
        }
      },
      cs(snap) {
        return analyticStats(snap, latestBackend, options.svg)
      },
      u(nextSnapshot, nextBackend, liveMotion, nextTone, patch, patchMatchesPrev) {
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
        if (hasExtras && !decorationsFit && !ce?.decMesh()) return false
        const nextCanOmitClip = canOmitClipFor()
        const nextCanOmitMeta = canOmitMetaFor()
        const attrsCompatible =
          (hasGeomAttr(text.geometry, 'sdfClip') || nextCanOmitClip) &&
          (hasGeomAttr(text.geometry, 'sdfMeta') || nextCanOmitMeta)
        const badAttrs = (g: InstancedBufferGeometry): boolean =>
          (!materialClipped && hasGeomAttr(g, 'sdfClip')) ||
          (!materialMeta && hasGeomAttr(g, 'sdfMeta'))
        const incMax = patch
          ? incAnalytic(
              text.geometry,
              latestSnapshot,
              nextSnapshot,
              nextBackend,
              latestBackend,
              strength,
              hasExtras || !!ce,
              attrsCompatible && decorationsFit,
              patch,
              patchMatchesPrev,
            )
          : null
        if (incMax !== null) {
          if (badAttrs(text.geometry)) return false
          textMaterial.maxSequence.value = incMax
        } else {
          const glyphsFit =
            attrsCompatible &&
            (hasExtras || decorationsFit) &&
            nextBackend.contentFits(text.geometry, nextSnapshot, nextCanOmitClip, nextCanOmitMeta)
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
                nextCanOmitClip,
                nextCanOmitMeta,
              )
              maybeExpandAnalytic(text.geometry, built.geometry, nextSnapshot)
              if (badAttrs(built.geometry)) {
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
                hasExtras ? true : decorationsFit,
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
            const maxSequence = updateOrReflowAnalytic(
              text.geometry,
              latestSnapshot,
              nextSnapshot,
              latestBackend,
              nextBackend,
              prevAtlasSize,
              strength,
              !hasExtras && !ce,
              nextCanOmitClip,
              nextCanOmitMeta,
            )
            if (maxSequence === null) {
              releaseStaged()
              if (!hasGeomAttr(text.geometry, 'sdfClip') || !hasGeomAttr(text.geometry, 'sdfMeta'))
                return false
              throw new Error('DomSdf: glyph buffers changed during the update')
            }
            if (badAttrs(text.geometry)) {
              releaseStaged()
              return false
            }
            textMaterial.maxSequence.value = maxSequence
          }
          if (extras) {
            extras.commit(nextParts, nextSnapshot, strength)
            textMaterial.maxSequence.value = maxSequenceOf(nextSnapshot.glyphs)
            syncMergedRects(extras, nextSnapshot, text.geometry)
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
        }
        latestSnapshot = nextSnapshot
        latestBackend = nextBackend
        prevAtlasSize = nextBackend.glyphs.size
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
  } catch (error) {
    if (prevGlyphEm !== null) backend.setGlyphEm(prevGlyphEm)
    throw error
  }
}
