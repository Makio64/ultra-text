import type { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import type { DomLayoutSnapshot, GlyphLayout, GlyphSlot, SdfAtlas } from '../types.js'
import { atlasRootOf } from '../dom/markup.js'
import {
  attrOf,
  byte,
  constantDepth,
  flushAttributeUpdate,
  instanceAttribute,
  isDomSnapshot,
  isUnclippedSnapshot,
  metaSize,
  needsRunMotion,
  setBounds,
  UNIFORM_DEPTH,
} from './geometryUtils.js'
import {
  batchSummary,
  dirtyBounds,
  flushDirty,
  forgetGlyphLayout,
  headroomGeometries,
  prevBatchCache,
  reflowGeomCache,
  trackGlyphEdits,
  writeDirty4,
  writeGlyphBatch,
  type DepthGeometry,
  type GlyphGeometryOptions,
  type ReflowGeomCache,
} from './glyphGeometry.js'

const badAttr = (a: InstancedBufferAttribute | undefined, size: number, cap: number): boolean =>
  a !== undefined && (a.itemSize !== size || a.count !== cap)

function minRetainedCount(geometry: InstancedBufferGeometry, capacity: number): number {
  return headroomGeometries.has(geometry)
    ? capacity <= 128
      ? 0
      : capacity >> 1
    : capacity - (capacity >> 2)
}

function isGlyphOutsideClip(
  glyph: GlyphLayout,
  slot: GlyphSlot,
  invBakeSize: number,
  shaped: boolean,
): boolean {
  const scale = glyph.fontSize * invBakeSize
  const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
  const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
  const ox = glyph.originX
  const clip = glyph.clip
  return (
    ox + slot.planeX0 * scaleX < clip[0] ||
    baseline + slot.planeY0 * scale < clip[1] ||
    ox + slot.planeX1 * scaleX > clip[2] ||
    baseline + slot.planeY1 * scale > clip[3]
  )
}

function hasClippedGlyph(snapshot: DomLayoutSnapshot, atlas: SdfAtlas): boolean {
  if (isUnclippedSnapshot(snapshot)) return false
  const glyphs = snapshot.glyphs
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  for (let i = 0, total = glyphs.length; i < total; i++) {
    const glyph = glyphs[i]!
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (slot && isGlyphOutsideClip(glyph, slot, invBakeSize, shaped)) return true
  }
  return false
}

function buildReflowGeomCache(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  atlasRoot: ReadonlyMap<string, unknown>,
  instanceCount: number,
  hasClip: boolean,
  metaItemSize: number,
  constZ: number | null,
): ReflowGeomCache | undefined {
  const glyphs = snapshot.glyphs
  const offsets = new Float64Array(instanceCount * 4)
  const origX = new Float64Array(instanceCount)
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  let minZ = 0
  let maxZ = 0
  for (let i = 0; i < instanceCount; i++) {
    const glyph = glyphs[i]!
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) return undefined
    const scale = glyph.fontSize * invBakeSize
    const baseOff = glyph.baselineOffset ?? slot.descent * scale
    const off = i * 4
    origX[i] = glyph.originX
    offsets[off] = slot.planeX0 * scale
    offsets[off + 1] = slot.planeY0 * scale + baseOff
    offsets[off + 2] = slot.planeX1 * scale
    offsets[off + 3] = slot.planeY1 * scale + baseOff
    const z = glyph.z
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  return {
    gl: glyphs,
    rq: snapshot.requests,
    bk: snapshot.blocks,
    ar: atlasRoot,
    bs: atlas.bakeSize,
    ic: instanceCount,
    hc: hasClip,
    mi: metaItemSize,
    rm: false,
    cz: constZ,
    of: offsets,
    ox: origX,
    z0: minZ,
    z1: maxZ,
  }
}

function ensureReflowGeomCache(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  atlasRoot: ReadonlyMap<string, unknown>,
  instanceCount: number,
  hasClip: boolean,
  metaItemSize: number,
  nextZ: number | null | undefined,
  sameGlyphMetrics = false,
): ReflowGeomCache | undefined {
  let cached = reflowGeomCache.get(geometry)
  if (
    !cached ||
    (!sameGlyphMetrics && (cached.rq !== snapshot.requests || cached.bk !== snapshot.blocks)) ||
    cached.ar !== atlasRoot ||
    cached.bs !== atlas.bakeSize ||
    cached.ic !== instanceCount ||
    cached.hc !== hasClip ||
    cached.mi !== metaItemSize ||
    cached.rm ||
    (nextZ === undefined
      ? cached.gl !== snapshot.glyphs || cached.cz === null
      : cached.cz !== nextZ)
  ) {
    const resolvedZ = nextZ === undefined ? constantDepth(snapshot.glyphs) : nextZ
    if (nextZ === undefined && resolvedZ === null) return undefined
    cached = buildReflowGeomCache(
      snapshot,
      atlas,
      atlasRoot,
      instanceCount,
      hasClip,
      metaItemSize,
      resolvedZ,
    )
    if (cached) reflowGeomCache.set(geometry, cached)
    else reflowGeomCache.delete(geometry)
  }
  return cached
}

/** @internal */
export function getDirectReflowTarget(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
): {
  readonly rectAttribute: InstancedBufferAttribute & { array: Float32Array }
  readonly clipAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined
  readonly metaAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined
  readonly metaItemSize: number
  readonly cache: ReflowGeomCache
} | null {
  const glyphs = snapshot.glyphs
  const instanceCount = geometry.instanceCount
  if (
    instanceCount === 0 ||
    glyphs.length !== instanceCount ||
    snapshot.textShaping === 'browser' ||
    snapshot.snapGrid ||
    !isUnclippedSnapshot(snapshot)
  ) {
    return null
  }
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  if (rectAttribute?.itemSize !== 4 || rectAttribute.count < instanceCount) return null
  if (attrOf(geometry, 'sdfRunMotion')) return null
  const capacity = rectAttribute.count
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  if (clipAttribute && (clipAttribute.itemSize !== 4 || clipAttribute.count !== capacity))
    return null
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const metaItemSize = metaAttribute ? metaAttribute.itemSize : 0
  if (
    metaAttribute
      ? (metaItemSize !== 2 && metaItemSize !== 3) || metaAttribute.count !== capacity
      : metaSize(snapshot) !== 2
  ) {
    return null
  }
  // Let the geometry cache resolve depth once per immutable glyph array, even
  // when alignment or multiple paragraphs prevent reusing line breaks.
  const nextZ = metaAttribute ? null : isDomSnapshot(snapshot) ? undefined : constantDepth(glyphs)
  if (!metaAttribute && nextZ === null) return null
  const cached = ensureReflowGeomCache(
    geometry,
    snapshot,
    atlas,
    atlasRootOf(atlas.glyphs),
    instanceCount,
    !!clipAttribute,
    metaItemSize,
    nextZ,
  )
  return cached
    ? { rectAttribute, clipAttribute, metaAttribute, metaItemSize, cache: cached }
    : null
}

/** @internal */
export function finishDirectReflow(
  geometry: InstancedBufferGeometry,
  rectAttribute: InstancedBufferAttribute & { array: Float32Array },
  rStart: number,
  rEnd: number,
  constZ: number | null,
  width: number,
  height: number,
  motionPadding: number,
  minZ: number,
  maxZ: number,
  clipAttribute?: InstancedBufferAttribute & { array: Float32Array },
  cStart = 0,
  cEnd = -1,
  metaAttribute?: InstancedBufferAttribute & { array: Float32Array },
  mStart = 0,
  mEnd = -1,
): void {
  prevBatchCache.delete(geometry)
  if (constZ !== null) (geometry as DepthGeometry)[UNIFORM_DEPTH] = constZ
  flushAttributeUpdate(rectAttribute, rStart, rEnd)
  flushAttributeUpdate(clipAttribute, cStart, cEnd)
  flushAttributeUpdate(metaAttribute, mStart, mEnd)
  setBounds(geometry, width, height, motionPadding, minZ, maxZ)
}

export function updateGlyphGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  sameGlyphMetrics = false,
): number | null {
  const instanceCount = geometry.instanceCount
  const glyphs = snapshot.glyphs
  if (glyphs.length < instanceCount) return null
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  if (rectAttribute?.itemSize !== 4 || rectAttribute.count < instanceCount) {
    return null
  }
  const capacity = rectAttribute.count
  if (
    badAttr(clipAttribute, 4, capacity) ||
    (metaAttribute
      ? (metaAttribute.itemSize !== 2 && metaAttribute.itemSize !== 3) ||
        metaAttribute.count !== capacity
      : metaSize(snapshot) !== 2) ||
    badAttr(runAttribute, 3, capacity)
  ) {
    return null
  }
  const nextZ = metaAttribute ? null : constantDepth(glyphs)
  if (!metaAttribute && nextZ === null) return null
  if (!clipAttribute && hasClippedGlyph(snapshot, atlas)) return null

  if (
    glyphs.length === instanceCount &&
    (sameGlyphMetrics || !isDomSnapshot(snapshot)) &&
    snapshot.textShaping !== 'browser' &&
    !runAttribute &&
    !motionOrdinals
  ) {
    const metaItemSize = metaAttribute ? metaAttribute.itemSize : 0
    const cached = ensureReflowGeomCache(
      geometry,
      snapshot,
      atlas,
      atlasRootOf(atlas.glyphs),
      instanceCount,
      clipAttribute !== undefined,
      metaItemSize,
      nextZ,
      sameGlyphMetrics,
    )
    if (cached) {
      const offsets = cached.of
      const rects = rectAttribute.array
      const clips = clipAttribute ? clipAttribute.array : null
      const metadata = metaAttribute ? metaAttribute.array : null
      dirtyBounds[0] = dirtyBounds[2] = 0
      dirtyBounds[1] = dirtyBounds[3] = -1
      let mStart = 0
      let mEnd = -1
      let maxSequence = 0
      let prevClip: GlyphLayout['clip'] | undefined
      let fc0 = 0
      let fc1 = 0
      let fc2 = 0
      let fc3 = 0

      for (let i = 0; i < instanceCount; i++) {
        const glyph = glyphs[i]!
        const off = i * 4
        const ox = glyph.originX
        const lb = glyph.lineBottom
        writeDirty4(
          rects,
          off,
          Math.fround(ox + offsets[off]!),
          Math.fround(lb + offsets[off + 1]!),
          Math.fround(ox + offsets[off + 2]!),
          Math.fround(lb + offsets[off + 3]!),
          dirtyBounds,
          0,
        )
        if (clips) {
          const clip = glyph.clip
          if (clip !== prevClip) {
            prevClip = clip
            fc0 = Math.fround(clip[0])
            fc1 = Math.fround(clip[1])
            fc2 = Math.fround(clip[2])
            fc3 = Math.fround(clip[3])
          }
          writeDirty4(clips, off, fc0, fc1, fc2, fc3, dirtyBounds, 2)
        }
        const seq = glyph.sequence
        if (metadata) {
          const mOff = i * metaItemSize
          const m0 = Math.fround(seq)
          if (metadata[mOff] !== m0) {
            metadata[mOff] = m0
            if (mEnd < 0) mStart = mOff
            mEnd = mOff + 1
          }
        }
        if (seq > maxSequence) maxSequence = seq
      }
      finishDirectReflow(
        geometry,
        rectAttribute,
        dirtyBounds[0],
        dirtyBounds[1],
        metaAttribute ? null : nextZ,
        snapshot.width,
        snapshot.height,
        motionPadding,
        cached.z0,
        cached.z1,
        clipAttribute,
        dirtyBounds[2],
        dirtyBounds[3],
        metaAttribute,
        mStart,
        mEnd,
      )
      return maxSequence
    }
  }

  return commitGlyphUpdate(
    geometry,
    snapshot,
    atlas,
    motionPadding,
    motionOrdinals,
    rectAttribute,
    clipAttribute,
    metaAttribute,
    runAttribute,
    undefined,
    undefined,
    undefined,
    instanceCount,
    nextZ,
  )
}

function commitGlyphUpdate(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals: Float32Array | undefined,
  rectAttribute: InstancedBufferAttribute & { array: Float32Array },
  clipAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined,
  metaAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined,
  runAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined,
  uvAttribute: (InstancedBufferAttribute & { array: Uint16Array }) | undefined,
  trimAttribute: (InstancedBufferAttribute & { array: Uint16Array }) | undefined,
  colorAttribute: (InstancedBufferAttribute & { array: Uint8Array }) | undefined,
  maxCount: number,
  nextZ: number | null,
  allowResize = false,
): number | null {
  reflowGeomCache.delete(geometry)
  trackGlyphEdits([
    rectAttribute,
    clipAttribute,
    metaAttribute,
    uvAttribute,
    colorAttribute,
    trimAttribute,
    runAttribute,
  ])
  const ok = writeGlyphBatch(
    snapshot,
    atlas,
    rectAttribute.array,
    clipAttribute ? clipAttribute.array : null,
    metaAttribute ? metaAttribute.array : null,
    metaAttribute ? metaAttribute.itemSize : 2,
    runAttribute ? runAttribute.array : null,
    motionOrdinals,
    uvAttribute?.array,
    trimAttribute ? trimAttribute.array : null,
    colorAttribute?.array,
    maxCount,
    dirtyBounds,
    geometry,
  )
  if (!ok || (!allowResize && batchSummary[0] !== maxCount)) {
    trackGlyphEdits(undefined)
    forgetGlyphLayout(geometry)
    return null
  }
  if (allowResize) geometry.instanceCount = batchSummary[0]
  if (!metaAttribute) (geometry as DepthGeometry)[UNIFORM_DEPTH] = nextZ!
  flushDirty()
  setBounds(
    geometry,
    snapshot.width,
    snapshot.height,
    motionPadding,
    batchSummary[2],
    batchSummary[3],
  )
  return batchSummary[1]
}

/** @internal Localized edit descriptor for incremental glyph buffer updates. */
export interface IncrementalGlyphPatch {
  readonly snapshot: DomLayoutSnapshot
  readonly atlas: SdfAtlas
  readonly motionPadding: number
  readonly dirtyStart: number
  readonly dirtyOldEnd: number
  readonly dirtyNewEnd: number
  readonly dirtyRanges?: readonly number[] | undefined
  readonly prevCount: number
  readonly newCount: number
  readonly constZ?: number | null
  readonly maxSequence?: number
  readonly minZ?: number
  readonly maxZ?: number
  readonly colorOnly?: boolean
}

/**
 * @internal Updates only `[dirtyStart, dirtyNewEnd)` glyphs in place, shifting any unchanged
 * trailing instances via `TypedArray.prototype.copyWithin` when `dirtyNewEnd !== dirtyOldEnd`.
 * Returns the updated `maxSequence`, or `null` when the geometry must fall back to a full update
 * or reallocation (capacity exceeded, >25% shrink, missing atlas slot, run motion, or added clip/meta).
 */
export function updateIncrementalGlyphContent(
  geometry: InstancedBufferGeometry,
  patch: IncrementalGlyphPatch,
): number | null {
  const {
    snapshot,
    atlas,
    motionPadding,
    dirtyStart,
    dirtyOldEnd,
    dirtyNewEnd,
    prevCount,
    newCount,
  } = patch
  const glyphs = snapshot.glyphs
  const delta = dirtyNewEnd - dirtyOldEnd
  if (
    dirtyStart < 0 ||
    dirtyOldEnd < dirtyStart ||
    dirtyNewEnd < dirtyStart ||
    prevCount !== geometry.instanceCount ||
    dirtyOldEnd > prevCount ||
    newCount !== prevCount + delta ||
    glyphs.length !== newCount
  ) {
    return null
  }
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  if (rectAttribute?.itemSize !== 4) return null
  const capacity = rectAttribute.count
  const minCount = minRetainedCount(geometry, capacity)
  if (newCount > capacity || (newCount < prevCount && newCount < minCount)) return null

  const uvAttribute = attrOf<Uint16Array>(geometry, 'sdfUvRect')
  const colorAttribute = attrOf<Uint8Array>(geometry, 'sdfColor')
  if (
    uvAttribute?.itemSize !== 4 ||
    uvAttribute.count !== capacity ||
    colorAttribute?.itemSize !== 4 ||
    colorAttribute.count !== capacity
  ) {
    return null
  }
  const ranges = patch.dirtyRanges ?? [dirtyStart, dirtyNewEnd]
  if (patch.colorOnly && delta === 0) {
    const colors = colorAttribute.array
    trackGlyphEdits([colorAttribute])
    for (let j = 0; j < ranges.length; j += 2) {
      for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
        const c = glyphs[i]!.color
        writeDirty4(colors, i * 4, byte(c[0]), byte(c[1]), byte(c[2]), byte(c[3]), dirtyBounds, 0)
      }
    }
    flushDirty()
    const prev = prevBatchCache.get(geometry)
    if (prev && isDomSnapshot(snapshot)) {
      prevBatchCache.set(geometry, [glyphs, prev[1], prev[2], prev[3]])
    }
    return patch.maxSequence ?? 0
  }
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  const trimAttribute = attrOf<Uint16Array>(geometry, 'sdfTrim')
  const expectedMeta = metaSize(snapshot)
  if (
    badAttr(clipAttribute, 4, capacity) ||
    (metaAttribute ? badAttr(metaAttribute, expectedMeta, capacity) : expectedMeta !== 2) ||
    runAttribute ||
    needsRunMotion(snapshot) ||
    badAttr(trimAttribute, 4, capacity)
  ) {
    return null
  }

  let nextZ: number | null = null
  if (!metaAttribute) {
    if (patch.constZ !== undefined) {
      if (patch.constZ === null) return null
      nextZ = patch.constZ
    } else if (newCount === 0) {
      nextZ = 0
    } else if (patch.dirtyRanges || dirtyStart > 0 || dirtyOldEnd < prevCount) {
      const prevZ = (geometry as DepthGeometry)[UNIFORM_DEPTH]
      if (prevZ === undefined) return null
      nextZ = prevZ
    } else {
      nextZ = glyphs[dirtyStart]!.z
    }
  }

  // Preflight all dirty ranges before mutating any buffers so fallback leaves geometry untouched.
  const atlasGlyphs = atlas.glyphs
  const trustUnclipped = !clipAttribute && isUnclippedSnapshot(snapshot)
  const checkClip = !clipAttribute && !trustUnclipped
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  for (let j = 0; j < ranges.length; j += 2) {
    for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
      const glyph = glyphs[i]!
      if (!metaAttribute && glyph.z !== nextZ) return null
      const gKey = glyph.glyphKey
      const slot =
        gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
      if (!slot) return null
      if (checkClip && isGlyphOutsideClip(glyph, slot, invBakeSize, shaped)) return null
    }
  }

  let maxSequence = patch.maxSequence ?? 0
  let minZ = patch.minZ ?? (metaAttribute ? 0 : nextZ!)
  let maxZ = patch.maxZ ?? (metaAttribute ? 0 : nextZ!)
  const needSeq = patch.maxSequence === undefined
  const needZ =
    metaAttribute !== undefined && (patch.minZ === undefined || patch.maxZ === undefined)
  if (needSeq || needZ) {
    for (let i = 0; i < newCount; i++) {
      const g = glyphs[i]!
      if (needSeq && g.sequence > maxSequence) maxSequence = g.sequence
      if (needZ) {
        if (g.z < minZ) minZ = g.z
        if (g.z > maxZ) maxZ = g.z
      }
    }
  }

  reflowGeomCache.delete(geometry)
  const rects = rectAttribute.array
  const uvRects = uvAttribute.array
  const colors = colorAttribute.array
  const clips = clipAttribute ? clipAttribute.array : null
  const metadata = metaAttribute ? metaAttribute.array : null
  const trims = trimAttribute ? trimAttribute.array : null

  if (delta !== 0) {
    if (dirtyOldEnd < prevCount) {
      for (const a of [rects, uvRects, colors, clips, trims]) {
        a?.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
      }
      metadata?.copyWithin(
        dirtyNewEnd * expectedMeta,
        dirtyOldEnd * expectedMeta,
        prevCount * expectedMeta,
      )
    }
    writeGlyphBatch(
      snapshot,
      atlas,
      rects,
      clips,
      metadata,
      expectedMeta,
      null,
      undefined,
      uvRects,
      trims,
      colors,
      capacity,
      null,
      null,
      dirtyStart,
      dirtyStart,
      dirtyNewEnd,
    )
    geometry.instanceCount = newCount
    for (const a of [rectAttribute, clipAttribute, uvAttribute, colorAttribute, trimAttribute]) {
      flushAttributeUpdate(a, dirtyStart * 4, newCount * 4)
    }
    flushAttributeUpdate(metaAttribute, dirtyStart * expectedMeta, newCount * expectedMeta)
  } else {
    trackGlyphEdits([
      rectAttribute,
      clipAttribute,
      metaAttribute,
      uvAttribute,
      colorAttribute,
      trimAttribute,
    ])
    for (let j = 0; j < ranges.length; j += 2) {
      writeGlyphBatch(
        snapshot,
        atlas,
        rects,
        clips,
        metadata,
        expectedMeta,
        null,
        undefined,
        uvRects,
        trims,
        colors,
        capacity,
        dirtyBounds,
        geometry,
        ranges[j],
        ranges[j],
        ranges[j + 1],
      )
    }
    flushDirty()
  }

  if (!metaAttribute) (geometry as DepthGeometry)[UNIFORM_DEPTH] = nextZ!
  if (isDomSnapshot(snapshot)) {
    const flags =
      (shaped ? 1 : 0) |
      (expectedMeta << 2) |
      (clipAttribute ? 0 : 16) |
      (metaAttribute ? 0 : 32) |
      (trimAttribute ? 64 : 0)
    prevBatchCache.set(geometry, [glyphs, atlasRootOf(atlasGlyphs), atlas.bakeSize, flags])
  } else {
    prevBatchCache.delete(geometry)
  }

  const box = geometry.boundingBox
  if (
    !box ||
    !geometry.boundingSphere ||
    box.min.x !== -motionPadding ||
    box.min.y !== -motionPadding ||
    box.min.z !== minZ - motionPadding ||
    box.max.x !== snapshot.width + motionPadding ||
    box.max.y !== snapshot.height + motionPadding ||
    box.max.z !== maxZ + motionPadding
  ) {
    setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  }
  return maxSequence
}

function drawableGlyphCountFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  minCount: number,
  maxCount: number,
): boolean {
  let count = 0
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const atlasGlyphs = atlas.glyphs
  const prev = isDomSnapshot(snapshot) ? prevBatchCache.get(geometry) : undefined
  const prevGlyphs = prev?.[1] === atlasRootOf(atlasGlyphs) ? prev[0] : undefined
  const prevLen = prevGlyphs ? prevGlyphs.length : 0
  let prevKey: string | undefined
  let prevHas = false
  for (let i = 0; i < total; i++) {
    const glyph = glyphs[i]!
    if (i < prevLen && glyph === prevGlyphs![i]) {
      if (++count > maxCount) return false
      continue
    }
    const key = glyph.glyphKey
    const has = key === prevKey ? prevHas : ((prevKey = key), (prevHas = atlasGlyphs.has(key)))
    if (has && ++count > maxCount) return false
  }
  return count >= minCount
}

export function glyphContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionOrdinals?: Float32Array,
  skipDrawableCheck?: boolean,
  options?: GlyphGeometryOptions,
): boolean {
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  if (rectAttribute?.itemSize !== 4) return false
  const capacity = rectAttribute.count
  const minCount = minRetainedCount(geometry, capacity)
  if (snapshot.glyphs.length < minCount) return false
  if (
    !instanceAttribute(geometry, 'sdfUvRect', 4, capacity) ||
    !instanceAttribute(geometry, 'sdfColor', 4, capacity)
  ) {
    return false
  }
  const hasClip = attrOf(geometry, 'sdfClip') !== undefined
  if (hasClip) {
    if (!instanceAttribute(geometry, 'sdfClip', 4, capacity)) return false
  } else if (options?.omitUnclipped === false || hasClippedGlyph(snapshot, atlas)) {
    return false
  }
  const expectedMeta = metaSize(snapshot)
  const hasMeta = attrOf(geometry, 'sdfMeta') !== undefined
  if (hasMeta) {
    if (!instanceAttribute(geometry, 'sdfMeta', expectedMeta, capacity)) return false
  } else if (
    options?.omitZeroMeta === false ||
    expectedMeta !== 2 ||
    constantDepth(snapshot.glyphs) === null
  ) {
    return false
  }
  const run = attrOf(geometry, 'sdfRunMotion')
  const wantsRun = needsRunMotion(snapshot) || !!motionOrdinals
  const trim = attrOf(geometry, 'sdfTrim')
  const trimFits = trim === undefined || instanceAttribute(geometry, 'sdfTrim', 4, capacity)
  const layoutFits = wantsRun
    ? run?.itemSize === 3 &&
      run.count === capacity &&
      (options?.allowTrimWithRunMotion ? trimFits : trim === undefined)
    : run === undefined && trimFits
  return (
    layoutFits &&
    (Boolean(
      skipDrawableCheck && snapshot.glyphs.length >= minCount && snapshot.glyphs.length <= capacity,
    ) ||
      drawableGlyphCountFits(geometry, snapshot, atlas, minCount, capacity))
  )
}

export function updateGlyphContent(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  checked?: boolean,
  options?: GlyphGeometryOptions,
): number | null {
  if (!checked && !glyphContentFits(geometry, snapshot, atlas, motionOrdinals, false, options)) {
    return null
  }
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')!
  const uvAttribute = attrOf<Uint16Array>(geometry, 'sdfUvRect')!
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const colorAttribute = attrOf<Uint8Array>(geometry, 'sdfColor')!
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const nextZ = metaAttribute ? null : constantDepth(snapshot.glyphs)
  if (!metaAttribute && (metaSize(snapshot) !== 2 || nextZ === null)) return null
  return commitGlyphUpdate(
    geometry,
    snapshot,
    atlas,
    motionPadding,
    motionOrdinals,
    rectAttribute,
    clipAttribute,
    metaAttribute,
    attrOf<Float32Array>(geometry, 'sdfRunMotion'),
    uvAttribute,
    attrOf<Uint16Array>(geometry, 'sdfTrim'),
    colorAttribute,
    rectAttribute.count,
    nextZ,
    true,
  )
}

export function canUpdateGeometryOnly(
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
