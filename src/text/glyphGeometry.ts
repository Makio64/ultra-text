import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import { atlasRootOf } from '../dom/markup.js'
import {
  attrOf,
  byte,
  flushAttributeUpdate,
  instanceAttribute,
  isDomSnapshot,
  metaSize,
  needsRunMotion,
  setBounds,
  setUnitQuad,
  writeDirty4,
} from './geometryUtils.js'

import type { DomLayoutSnapshot, GlyphLayout, GlyphSlot, SdfAtlas } from '../types.js'

const prevBatchCache = new WeakMap<
  InstancedBufferGeometry,
  readonly [readonly GlyphLayout[], ReadonlyMap<string, unknown>, number, number]
>()

const clamp16 = (v: number): number => Math.min(65535, Math.max(0, v))

const batchSummary: [number, number, number, number] = [0, 0, 0, 0]

function writeGlyphBatchFresh(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  rects: Float32Array,
  clips: Float32Array,
  metadata: Float32Array,
  metaItemSize: number,
  runMotion: Float32Array | null,
  motionOrdinals: Float32Array | undefined,
  uvRects: Uint16Array,
  trims: Uint16Array | null,
  colors: Uint8Array,
  cache: InstancedBufferGeometry,
): void {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const hasTrims = trims !== null
  const groupMotion = !!runMotion && !motionOrdinals && needsRunMotion(snapshot)
  let groupRepeats = 0
  let previousGroup: number | undefined
  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  let prevUvSlot: GlyphSlot | undefined
  let pu0 = 0
  let pv1 = 0
  let pu1 = 0
  let pv0 = 0
  let pt0 = 0
  let pt1 = 0
  let pt2 = 0
  let pt3 = 0
  let prevColor: GlyphLayout['color'] | undefined
  let c0 = 0
  let c1 = 0
  let c2 = 0
  let c3 = 0
  let prevClip: GlyphLayout['clip'] | undefined
  let fc0 = 0
  let fc1 = 0
  let fc2 = 0
  let fc3 = 0
  const dom = isDomSnapshot(snapshot)
  const root = dom ? atlasRootOf(atlasGlyphs) : null
  const flags = (shaped ? 1 : 0) | (runMotion !== null ? 2 : 0) | (metaItemSize << 2)

  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    // The source ordinal includes missing atlas slots. Each consecutive shape group counts once.
    if (groupMotion) {
      const group = glyph.shapeGroup
      if (group !== undefined && group === previousGroup) groupRepeats++
      previousGroup = group
    }
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) continue
    const index = count++
    const offset = index * 4

    const scale = glyph.fontSize * invBakeSize
    const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
    // Range.getBoundingClientRect() reports the text box, not the line box, so
    // lineBottom already sits on the descender line: adding half the CSS
    // leading back on top of it lifted every glyph off its baseline.
    const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
    const ox = glyph.originX
    const r0 = ox + slot.planeX0 * scaleX
    const r1 = baseline + slot.planeY0 * scale
    const r2 = ox + slot.planeX1 * scaleX
    const r3 = baseline + slot.planeY1 * scale
    rects[offset] = r0
    rects[offset + 1] = r1
    rects[offset + 2] = r2
    rects[offset + 3] = r3

    const clip = glyph.clip
    if (clip !== prevClip) {
      prevClip = clip
      fc0 = clip[0]
      fc1 = clip[1]
      fc2 = clip[2]
      fc3 = clip[3]
    }
    clips[offset] = fc0
    clips[offset + 1] = fc1
    clips[offset + 2] = fc2
    clips[offset + 3] = fc3

    if (slot !== prevUvSlot) {
      prevUvSlot = slot
      pu0 = (slot.u0 * 65535 + 0.5) | 0
      pv1 = (slot.v1 * 65535 + 0.5) | 0
      pu1 = (slot.u1 * 65535 + 0.5) | 0
      pv0 = (slot.v0 * 65535 + 0.5) | 0
      const s = hasTrims ? slot.support : undefined
      pt0 = s ? clamp16(Math.floor(s.u0 * 65535)) : pu0
      pt1 = s ? clamp16(Math.ceil(s.v1 * 65535)) : pv1
      pt2 = s ? clamp16(Math.ceil(s.u1 * 65535)) : pu1
      pt3 = s ? clamp16(Math.floor(s.v0 * 65535)) : pv0
    }
    uvRects[offset] = pu0
    uvRects[offset + 1] = pv1
    uvRects[offset + 2] = pu1
    uvRects[offset + 3] = pv0
    if (hasTrims) {
      trims[offset] = pt0
      trims[offset + 1] = pt1
      trims[offset + 2] = pt2
      trims[offset + 3] = pt3
    }
    const color = glyph.color
    if (color !== prevColor) {
      prevColor = color
      c0 = byte(color[0])
      c1 = byte(color[1])
      c2 = byte(color[2])
      c3 = byte(color[3])
    }
    colors[offset] = c0
    colors[offset + 1] = c1
    colors[offset + 2] = c2
    colors[offset + 3] = c3

    const mOff = index * metaItemSize
    const seq = glyph.sequence
    const z = glyph.z
    metadata[mOff] = seq
    metadata[mOff + 1] = z
    if (metaItemSize === 3) metadata[mOff + 2] = glyph.switchEm ?? 0

    if (runMotion) {
      const rOff = index * 3
      const origin = glyph.motionOrigin
      const motionIndex = origin?.[2] ?? motionOrdinals?.[ordinal] ?? ordinal - groupRepeats
      runMotion[rOff] = origin ? origin[0] : (r0 + r2) * 0.5
      runMotion[rOff + 1] = origin ? origin[1] : (r1 + r3) * 0.5
      runMotion[rOff + 2] = motionIndex
    }
    if (seq > maxSequence) maxSequence = seq
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  if (dom && count === total) prevBatchCache.set(cache, [glyphs, root!, atlas.bakeSize, flags])
  else prevBatchCache.delete(cache)
  batchSummary[0] = count
  batchSummary[1] = maxSequence
  batchSummary[2] = minZ
  batchSummary[3] = maxZ
}

function writeGlyphBatchDirty(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  rects: Float32Array,
  clips: Float32Array,
  metadata: Float32Array,
  metaItemSize: number,
  runMotion: Float32Array | null,
  motionOrdinals: Float32Array | undefined,
  uvRects: Uint16Array | undefined,
  trims: Uint16Array | null,
  colors: Uint8Array | undefined,
  maxCount: number,
  dirty: Int32Array,
  cache: InstancedBufferGeometry,
): boolean {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const packUvs = uvRects !== undefined && colors !== undefined
  const hasTrims = trims !== null
  const groupMotion = !!runMotion && !motionOrdinals && needsRunMotion(snapshot)
  let groupRepeats = 0
  let previousGroup: number | undefined
  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  let prevUvSlot: GlyphSlot | undefined
  let pu0 = 0
  let pv1 = 0
  let pu1 = 0
  let pv0 = 0
  let pt0 = 0
  let pt1 = 0
  let pt2 = 0
  let pt3 = 0
  let prevColor: GlyphLayout['color'] | undefined
  let c0 = 0
  let c1 = 0
  let c2 = 0
  let c3 = 0
  let prevClip: GlyphLayout['clip'] | undefined
  let fc0 = 0
  let fc1 = 0
  let fc2 = 0
  let fc3 = 0
  const dom = isDomSnapshot(snapshot)
  const root = dom ? atlasRootOf(atlasGlyphs) : null
  const flags = (shaped ? 1 : 0) | (runMotion !== null ? 2 : 0) | (metaItemSize << 2)
  const prev = dom ? prevBatchCache.get(cache) : undefined
  let canSkip = prev?.[1] === root && prev[2] === atlas.bakeSize && prev[3] === flags
  const prevGlyphs = canSkip ? prev![0] : undefined
  for (let i = 0; i < 14; i += 2) {
    dirty[i] = 0
    dirty[i + 1] = -1
  }

  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    if (groupMotion) {
      const group = glyph.shapeGroup
      if (group !== undefined && group === previousGroup) groupRepeats++
      previousGroup = group
    }
    if (
      canSkip &&
      count === ordinal &&
      ordinal < prevGlyphs!.length &&
      glyph === prevGlyphs![ordinal]
    ) {
      if (count >= maxCount) {
        prevBatchCache.delete(cache)
        return false
      }
      count++
      if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
      if (glyph.z < minZ) minZ = glyph.z
      if (glyph.z > maxZ) maxZ = glyph.z
      continue
    }
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) {
      canSkip = false
      continue
    }
    if (count >= maxCount) {
      prevBatchCache.delete(cache)
      return false
    }
    const index = count++
    const offset = index * 4

    const scale = glyph.fontSize * invBakeSize
    const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
    const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
    const ox = glyph.originX
    const r0 = Math.fround(ox + slot.planeX0 * scaleX)
    const r1 = Math.fround(baseline + slot.planeY0 * scale)
    const r2 = Math.fround(ox + slot.planeX1 * scaleX)
    const r3 = Math.fround(baseline + slot.planeY1 * scale)
    writeDirty4(rects, offset, r0, r1, r2, r3, dirty, 0)

    const clip = glyph.clip
    if (clip !== prevClip) {
      prevClip = clip
      fc0 = Math.fround(clip[0])
      fc1 = Math.fround(clip[1])
      fc2 = Math.fround(clip[2])
      fc3 = Math.fround(clip[3])
    }
    writeDirty4(clips, offset, fc0, fc1, fc2, fc3, dirty, 2)

    const mOff = index * metaItemSize
    const seq = glyph.sequence
    const z = glyph.z
    if (packUvs) {
      if (slot !== prevUvSlot) {
        prevUvSlot = slot
        pu0 = (slot.u0 * 65535 + 0.5) | 0
        pv1 = (slot.v1 * 65535 + 0.5) | 0
        pu1 = (slot.u1 * 65535 + 0.5) | 0
        pv0 = (slot.v0 * 65535 + 0.5) | 0
        const s = hasTrims ? slot.support : undefined
        pt0 = s ? clamp16(Math.floor(s.u0 * 65535)) : pu0
        pt1 = s ? clamp16(Math.ceil(s.v1 * 65535)) : pv1
        pt2 = s ? clamp16(Math.ceil(s.u1 * 65535)) : pu1
        pt3 = s ? clamp16(Math.floor(s.v0 * 65535)) : pv0
      }
      const color = glyph.color
      if (color !== prevColor) {
        prevColor = color
        c0 = byte(color[0])
        c1 = byte(color[1])
        c2 = byte(color[2])
        c3 = byte(color[3])
      }
      writeDirty4(uvRects, offset, pu0, pv1, pu1, pv0, dirty, 6)
      if (hasTrims) writeDirty4(trims, offset, pt0, pt1, pt2, pt3, dirty, 10)
      writeDirty4(colors, offset, c0, c1, c2, c3, dirty, 8)
      const m0 = Math.fround(seq)
      const m1 = Math.fround(z)
      const m2 = metaItemSize === 3 ? Math.fround(glyph.switchEm ?? 0) : 0
      if (
        metadata[mOff] !== m0 ||
        metadata[mOff + 1] !== m1 ||
        (metaItemSize === 3 && metadata[mOff + 2] !== m2)
      ) {
        metadata[mOff] = m0
        metadata[mOff + 1] = m1
        if (metaItemSize === 3) metadata[mOff + 2] = m2
        if (dirty[5]! < 0) dirty[4] = mOff
        dirty[5] = mOff + metaItemSize
      }
    } else {
      const m0 = Math.fround(seq)
      if (metadata[mOff] !== m0) {
        metadata[mOff] = m0
        if (dirty[5]! < 0) dirty[4] = mOff
        dirty[5] = mOff + 1
      }
    }

    if (runMotion) {
      const rOff = index * 3
      const origin = glyph.motionOrigin
      const motionIndex = origin?.[2] ?? motionOrdinals?.[ordinal] ?? ordinal - groupRepeats
      const rx = Math.fround(origin ? origin[0] : (r0 + r2) * 0.5)
      const ry = Math.fround(origin ? origin[1] : (r1 + r3) * 0.5)
      const rz = Math.fround(motionIndex)
      if (runMotion[rOff] !== rx || runMotion[rOff + 1] !== ry || runMotion[rOff + 2] !== rz) {
        runMotion[rOff] = rx
        runMotion[rOff + 1] = ry
        runMotion[rOff + 2] = rz
        if (dirty[13]! < 0) dirty[12] = rOff
        dirty[13] = rOff + 3
      }
    }
    if (seq > maxSequence) maxSequence = seq
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  if (dom && count === total) prevBatchCache.set(cache, [glyphs, root!, atlas.bakeSize, flags])
  else prevBatchCache.delete(cache)
  batchSummary[0] = count
  batchSummary[1] = maxSequence
  batchSummary[2] = minZ
  batchSummary[3] = maxZ
  return true
}

const dirtyBounds = new Int32Array(14)

function setInstancedAttr(
  geometry: InstancedBufferGeometry,
  name: string,
  array: Float32Array | Uint16Array | Uint8Array,
  count: number,
  total: number,
  size: number,
  normalized: boolean,
): void {
  geometry.setAttribute(
    name,
    new InstancedBufferAttribute(
      count === total ? array : array.subarray(0, count * size),
      size,
      normalized,
    ),
  )
}

export function createGlyphGeometry(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  const hasRunMotion = needsRunMotion(snapshot)
  const total = snapshot.glyphs.length
  const rects = new Float32Array(total * 4)
  const uvRects = new Uint16Array(total * 4)
  const clips = new Float32Array(total * 4)
  const colors = new Uint8Array(total * 4)
  const meta = metaSize(snapshot)
  const metadata = new Float32Array(total * meta)
  const runMotion = hasRunMotion || motionOrdinals ? new Float32Array(total * 3) : null
  const trims = runMotion ? null : new Uint16Array(total * 4)
  const geometry = new InstancedBufferGeometry()
  writeGlyphBatchFresh(
    snapshot,
    atlas,
    rects,
    clips,
    metadata,
    meta,
    runMotion,
    motionOrdinals,
    uvRects,
    trims,
    colors,
    geometry,
  )
  const count = batchSummary[0]
  const maxSequence = batchSummary[1]
  const minZ = batchSummary[2]
  const maxZ = batchSummary[3]

  geometry.name = 'ultra-text instanced glyph quads'
  setUnitQuad(geometry)
  setInstancedAttr(geometry, 'sdfRect', rects, count, total, 4, false)
  setInstancedAttr(geometry, 'sdfUvRect', uvRects, count, total, 4, true)
  setInstancedAttr(geometry, 'sdfClip', clips, count, total, 4, false)
  setInstancedAttr(geometry, 'sdfColor', colors, count, total, 4, true)
  setInstancedAttr(geometry, 'sdfMeta', metadata, count, total, meta, false)
  if (runMotion) setInstancedAttr(geometry, 'sdfRunMotion', runMotion, count, total, 3, false)
  if (trims) setInstancedAttr(geometry, 'sdfTrim', trims, count, total, 4, true)
  geometry.instanceCount = count
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return { geometry, maxSequence }
}

export function updateGlyphGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
): number | null {
  const instanceCount = geometry.instanceCount
  if (snapshot.glyphs.length < instanceCount) return null
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  if (!rectAttribute || !clipAttribute || !metaAttribute) return null
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  const ok = writeGlyphBatchDirty(
    snapshot,
    atlas,
    rectAttribute.array,
    clipAttribute.array,
    metaAttribute.array,
    metaAttribute.itemSize,
    runAttribute ? runAttribute.array : null,
    motionOrdinals,
    undefined,
    null,
    undefined,
    instanceCount,
    dirtyBounds,
    geometry,
  )
  if (!ok || batchSummary[0] !== instanceCount) {
    prevBatchCache.delete(geometry)
    return null
  }

  flushAttributeUpdate(rectAttribute, dirtyBounds[0]!, dirtyBounds[1]!)
  flushAttributeUpdate(clipAttribute, dirtyBounds[2]!, dirtyBounds[3]!)
  flushAttributeUpdate(metaAttribute, dirtyBounds[4]!, dirtyBounds[5]!)
  flushAttributeUpdate(runAttribute, dirtyBounds[12]!, dirtyBounds[13]!)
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

function drawableGlyphCountMatches(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  expectedCount: number,
): boolean {
  let count = 0
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const atlasGlyphs = atlas.glyphs
  const prev = isDomSnapshot(snapshot) ? prevBatchCache.get(geometry) : undefined
  const prevGlyphs =
    prev?.[1] === atlasRootOf(atlasGlyphs) && prev[0].length === total && total === expectedCount
      ? prev[0]
      : undefined
  let prevKey: string | undefined
  let prevHas = false
  if (prevGlyphs !== undefined) {
    for (let i = 0; i < total; i++) {
      const glyph = glyphs[i]!
      if (glyph === prevGlyphs[i]) {
        count++
        continue
      }
      const key = glyph.glyphKey
      const has = key === prevKey ? prevHas : ((prevKey = key), (prevHas = atlasGlyphs.has(key)))
      if (has && ++count > expectedCount) return false
    }
  } else {
    for (let i = 0; i < total; i++) {
      const key = glyphs[i]!.glyphKey
      const has = key === prevKey ? prevHas : ((prevKey = key), (prevHas = atlasGlyphs.has(key)))
      if (has && ++count > expectedCount) return false
    }
  }
  return count === expectedCount
}

export function glyphContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionOrdinals?: Float32Array,
  skipDrawableCheck?: boolean,
): boolean {
  const instanceCount = geometry.instanceCount
  if (snapshot.glyphs.length < instanceCount) return false
  if (
    !instanceAttribute(geometry, 'sdfRect', 4) ||
    !instanceAttribute(geometry, 'sdfUvRect', 4) ||
    !instanceAttribute(geometry, 'sdfClip', 4) ||
    !instanceAttribute(geometry, 'sdfColor', 4)
  ) {
    return false
  }
  if (!instanceAttribute(geometry, 'sdfMeta', metaSize(snapshot))) return false
  const run = attrOf(geometry, 'sdfRunMotion')
  const wantsRun = needsRunMotion(snapshot) || !!motionOrdinals
  const trim = attrOf(geometry, 'sdfTrim')
  const layoutFits = wantsRun
    ? run?.itemSize === 3 && run.count === instanceCount && trim === undefined
    : run === undefined && (trim === undefined || instanceAttribute(geometry, 'sdfTrim', 4))
  return (
    layoutFits &&
    (Boolean(skipDrawableCheck && snapshot.glyphs.length === instanceCount) ||
      drawableGlyphCountMatches(geometry, snapshot, atlas, instanceCount))
  )
}

export function updateGlyphContent(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  checked?: boolean,
): number | null {
  if (!checked && !glyphContentFits(geometry, snapshot, atlas, motionOrdinals)) return null
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')!
  const uvAttribute = attrOf<Uint16Array>(geometry, 'sdfUvRect')!
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')!
  const colorAttribute = attrOf<Uint8Array>(geometry, 'sdfColor')!
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')!
  const trimAttribute = attrOf<Uint16Array>(geometry, 'sdfTrim')
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  writeGlyphBatchDirty(
    snapshot,
    atlas,
    rectAttribute.array,
    clipAttribute.array,
    metaAttribute.array,
    metaAttribute.itemSize,
    runAttribute ? runAttribute.array : null,
    motionOrdinals,
    uvAttribute.array,
    trimAttribute ? trimAttribute.array : null,
    colorAttribute.array,
    Infinity,
    dirtyBounds,
    geometry,
  )
  flushAttributeUpdate(rectAttribute, dirtyBounds[0]!, dirtyBounds[1]!)
  flushAttributeUpdate(clipAttribute, dirtyBounds[2]!, dirtyBounds[3]!)
  flushAttributeUpdate(metaAttribute, dirtyBounds[4]!, dirtyBounds[5]!)
  flushAttributeUpdate(uvAttribute, dirtyBounds[6]!, dirtyBounds[7]!)
  flushAttributeUpdate(colorAttribute, dirtyBounds[8]!, dirtyBounds[9]!)
  flushAttributeUpdate(trimAttribute, dirtyBounds[10]!, dirtyBounds[11]!)
  flushAttributeUpdate(runAttribute, dirtyBounds[12]!, dirtyBounds[13]!)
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
