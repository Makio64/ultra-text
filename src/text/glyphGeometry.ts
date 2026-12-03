import {
  Box3,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Sphere,
  StorageBufferAttribute,
} from 'three/webgpu'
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

import type {
  BatchedGlyphPlacement,
  DomLayoutSnapshot,
  GlyphLayout,
  GlyphSlot,
  SdfAtlas,
} from '../types.js'

const prevBatchCache = new WeakMap<
  InstancedBufferGeometry,
  readonly [readonly GlyphLayout[], ReadonlyMap<string, unknown>, number, number]
>()

const clamp16 = (v: number): number => Math.min(65535, Math.max(0, v))

const batchSummary: [number, number, number, number] = [0, 0, 0, 0]

const dirtyBounds = new Int32Array(14)

function writeGlyphBatch(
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
  dirty: Int32Array | null,
  cache: InstancedBufferGeometry | null,
  base = 0,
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
  // A batch writes many snapshots into one geometry and keeps no per-snapshot skip cache.
  const prev = dirty && dom && cache !== null ? prevBatchCache.get(cache) : undefined
  const limit = maxCount - base
  let canSkip = !!prev && prev[1] === root && prev[2] === atlas.bakeSize && prev[3] === flags
  const prevGlyphs = canSkip ? prev![0] : undefined
  if (dirty) {
    for (let i = 0; i < 14; i += 2) {
      dirty[i] = 0
      dirty[i + 1] = -1
    }
  }

  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    // The source ordinal includes missing atlas slots. Each consecutive shape group counts once.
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
      if (count >= limit) {
        if (cache !== null) prevBatchCache.delete(cache)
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
    if (count >= limit) {
      if (cache !== null) prevBatchCache.delete(cache)
      return false
    }
    const index = base + count++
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
    const clip = glyph.clip
    if (clip !== prevClip) {
      prevClip = clip
      fc0 = dirty ? Math.fround(clip[0]) : clip[0]
      fc1 = dirty ? Math.fround(clip[1]) : clip[1]
      fc2 = dirty ? Math.fround(clip[2]) : clip[2]
      fc3 = dirty ? Math.fround(clip[3]) : clip[3]
    }
    if (dirty) {
      writeDirty4(
        rects,
        offset,
        Math.fround(r0),
        Math.fround(r1),
        Math.fround(r2),
        Math.fround(r3),
        dirty,
        0,
      )
      writeDirty4(clips, offset, fc0, fc1, fc2, fc3, dirty, 2)
    } else {
      rects[offset] = r0
      rects[offset + 1] = r1
      rects[offset + 2] = r2
      rects[offset + 3] = r3
      clips[offset] = fc0
      clips[offset + 1] = fc1
      clips[offset + 2] = fc2
      clips[offset + 3] = fc3
    }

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
      if (dirty) {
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
        colors[offset] = c0
        colors[offset + 1] = c1
        colors[offset + 2] = c2
        colors[offset + 3] = c3
        metadata[mOff] = seq
        metadata[mOff + 1] = z
        if (metaItemSize === 3) metadata[mOff + 2] = glyph.switchEm ?? 0
      }
    } else if (dirty) {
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
      const rx = origin ? origin[0] : (r0 + r2) * 0.5
      const ry = origin ? origin[1] : (r1 + r3) * 0.5
      if (dirty) {
        const fx = Math.fround(rx)
        const fy = Math.fround(ry)
        const fz = Math.fround(motionIndex)
        if (runMotion[rOff] !== fx || runMotion[rOff + 1] !== fy || runMotion[rOff + 2] !== fz) {
          runMotion[rOff] = fx
          runMotion[rOff + 1] = fy
          runMotion[rOff + 2] = fz
          if (dirty[13]! < 0) dirty[12] = rOff
          dirty[13] = rOff + 3
        }
      } else {
        runMotion[rOff] = rx
        runMotion[rOff + 1] = ry
        runMotion[rOff + 2] = motionIndex
      }
    }
    if (seq > maxSequence) maxSequence = seq
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  batchSummary[0] = count
  batchSummary[1] = maxSequence
  batchSummary[2] = minZ
  batchSummary[3] = maxZ
  if (cache !== null) {
    if (dom && count === total) prevBatchCache.set(cache, [glyphs, root!, atlas.bakeSize, flags])
    else prevBatchCache.delete(cache)
  }
  return true
}

function setInstancedAttr(
  geometry: InstancedBufferGeometry,
  name: string,
  array: Float32Array | Uint32Array | Uint16Array | Uint8Array,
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
  writeGlyphBatch(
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
    Infinity,
    null,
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
  const ok = writeGlyphBatch(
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
  for (let i = 0; i < total; i++) {
    const glyph = glyphs[i]!
    if (glyph === prevGlyphs?.[i]) {
      count++
      continue
    }
    const key = glyph.glyphKey
    const has = key === prevKey ? prevHas : ((prevKey = key), (prevHas = atlasGlyphs.has(key)))
    if (has && ++count > expectedCount) return false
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
  writeGlyphBatch(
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
interface BatchedData {
  readonly texts: number
  readonly ranges: Int32Array
  readonly boxes: Float32Array
  readonly padding: number
  readonly transforms: StorageBufferAttribute & { array: Float32Array }
  lastFlushVersion: number
}

const batchedDataMap = new WeakMap<InstancedBufferGeometry, BatchedData>()

/**
 * One text's placement as eight floats: position, uniform scale and a unit quaternion. The
 * quaternion is normalized here, because the vertex stage rotates with the unit-quaternion form.
 * Returns whether any stored float changed.
 */
function resolvePlacement(
  placement: BatchedGlyphPlacement | undefined,
  out: Float32Array,
  at: number,
): boolean {
  const position = placement?.position
  const quaternion = placement?.quaternion
  const px = position ? position[0] : 0
  const py = position ? position[1] : 0
  const pz = position ? position[2] : 0
  const scale = placement?.scale ?? 1
  let qx = 0
  let qy = 0
  let qz = 0
  let qw = 1
  if (quaternion) {
    qx = quaternion[0]
    qy = quaternion[1]
    qz = quaternion[2]
    qw = quaternion[3]
    const lenSq = qx * qx + qy * qy + qz * qz + qw * qw
    if (lenSq !== 1) {
      const length = Math.sqrt(lenSq)
      if (!Number.isFinite(px + py + pz + scale + length) || length === 0) {
        throw new RangeError(
          'ultra-text: a batched glyph placement must be finite, with a non-zero quaternion',
        )
      }
      const inv = 1 / length
      qx *= inv
      qy *= inv
      qz *= inv
      qw *= inv
    } else if (!Number.isFinite(px + py + pz + scale)) {
      throw new RangeError('ultra-text: a batched glyph placement must be finite')
    }
  } else if (!Number.isFinite(px + py + pz + scale)) {
    throw new RangeError('ultra-text: a batched glyph placement must be finite')
  }
  const p0 = out[at]!
  const p1 = out[at + 1]!
  const p2 = out[at + 2]!
  const p3 = out[at + 3]!
  const p4 = out[at + 4]!
  const p5 = out[at + 5]!
  const p6 = out[at + 6]!
  const p7 = out[at + 7]!
  out[at] = px
  out[at + 1] = py
  out[at + 2] = pz
  out[at + 3] = scale
  out[at + 4] = qx
  out[at + 5] = qy
  out[at + 6] = qz
  out[at + 7] = qw
  return (
    out[at] !== p0 ||
    out[at + 1] !== p1 ||
    out[at + 2] !== p2 ||
    out[at + 3] !== p3 ||
    out[at + 4] !== p4 ||
    out[at + 5] !== p5 ||
    out[at + 6] !== p6 ||
    out[at + 7] !== p7
  )
}

/**
 * Grows `box` by the axis-aligned extent of one text's placed capture-local box.
 * Returns whether `box` expanded.
 */
function expandTextBounds(
  box: Box3,
  index: number,
  boxes: Float32Array,
  placements: Float32Array,
  padding: number,
): boolean {
  const b = index * 4
  const at = index * 8
  const px = placements[at]!
  const py = placements[at + 1]!
  const pz = placements[at + 2]!
  const scale = placements[at + 3]!
  const qx = placements[at + 4]!
  const qy = placements[at + 5]!
  const qz = placements[at + 6]!
  const qw = placements[at + 7]!

  const x0 = -padding * scale
  const x1 = (boxes[b]! + padding) * scale
  const y0 = -padding * scale
  const y1 = (boxes[b + 1]! + padding) * scale
  const z0 = (boxes[b + 2]! - padding) * scale
  const z1 = (boxes[b + 3]! + padding) * scale

  let minX: number
  let maxX: number
  let minY: number
  let maxY: number
  let minZ: number
  let maxZ: number

  if (qx === 0 && qy === 0 && qz === 0) {
    if (scale >= 0) {
      minX = px + x0
      maxX = px + x1
      minY = py + y0
      maxY = py + y1
      minZ = pz + z0
      maxZ = pz + z1
    } else {
      minX = px + x1
      maxX = px + x0
      minY = py + y1
      maxY = py + y0
      minZ = pz + z1
      maxZ = pz + z0
    }
  } else {
    // Arvo's rotated-AABB transform: exact tight bounds of all 8 rotated corners.
    const xx = 2 * qx * qx
    const yy = 2 * qy * qy
    const zz = 2 * qz * qz
    const xy = 2 * qx * qy
    const xz = 2 * qx * qz
    const yz = 2 * qy * qz
    const wx = 2 * qw * qx
    const wy = 2 * qw * qy
    const wz = 2 * qw * qz

    const r00 = 1 - yy - zz
    const r01 = xy - wz
    const r02 = xz + wy
    const r10 = xy + wz
    const r11 = 1 - xx - zz
    const r12 = yz - wx
    const r20 = xz - wy
    const r21 = yz + wx
    const r22 = 1 - xx - yy

    const cx = (x0 + x1) * 0.5
    const cy = (y0 + y1) * 0.5
    const cz = (z0 + z1) * 0.5
    const hx = Math.abs(x1 - x0) * 0.5
    const hy = Math.abs(y1 - y0) * 0.5
    const hz = Math.abs(z1 - z0) * 0.5

    const rcx = px + r00 * cx + r01 * cy + r02 * cz
    const rcy = py + r10 * cx + r11 * cy + r12 * cz
    const rcz = pz + r20 * cx + r21 * cy + r22 * cz

    const ehx = Math.abs(r00) * hx + Math.abs(r01) * hy + Math.abs(r02) * hz
    const ehy = Math.abs(r10) * hx + Math.abs(r11) * hy + Math.abs(r12) * hz
    const ehz = Math.abs(r20) * hx + Math.abs(r21) * hy + Math.abs(r22) * hz

    minX = rcx - ehx
    maxX = rcx + ehx
    minY = rcy - ehy
    maxY = rcy + ehy
    minZ = rcz - ehz
    maxZ = rcz + ehz
  }

  const bmin = box.min
  const bmax = box.max
  let grown = false
  if (minX < bmin.x) {
    bmin.x = minX
    grown = true
  }
  if (minY < bmin.y) {
    bmin.y = minY
    grown = true
  }
  if (minZ < bmin.z) {
    bmin.z = minZ
    grown = true
  }
  if (maxX > bmax.x) {
    bmax.x = maxX
    grown = true
  }
  if (maxY > bmax.y) {
    bmax.y = maxY
    grown = true
  }
  if (maxZ > bmax.z) {
    bmax.z = maxZ
    grown = true
  }
  return grown
}

function updateBoundingSphere(box: Box3, sphere: Sphere): void {
  const min = box.min
  const max = box.max
  const dx = max.x - min.x
  const dy = max.y - min.y
  const dz = max.z - min.z
  sphere.center.set((min.x + max.x) * 0.5, (min.y + max.y) * 0.5, (min.z + max.z) * 0.5)
  sphere.radius = Math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5
}

function setBatchedBounds(
  geometry: InstancedBufferGeometry,
  ranges: Int32Array,
  boxes: Float32Array,
  placements: Float32Array,
  texts: number,
  padding: number,
): void {
  const box = (geometry.boundingBox ??= new Box3())
  box.makeEmpty()
  for (let index = 0; index < texts; index++) {
    if (ranges[index * 2 + 1] === ranges[index * 2]) continue
    expandTextBounds(box, index, boxes, placements, padding)
  }
  if (box.isEmpty()) {
    box.min.set(0, 0, 0)
    box.max.set(0, 0, 0)
  }
  updateBoundingSphere(box, (geometry.boundingSphere ??= new Sphere()))
}

function flushStorageUpdate(data: BatchedData, start: number, end: number): void {
  const attr = data.transforms
  const ranges = attr.updateRanges
  const callerUpdated = attr.version > 0 && attr.version !== data.lastFlushVersion
  if (ranges.length === 1 && !callerUpdated) {
    const existing = ranges[0]!
    if (existing.count >= 0) {
      const prevEnd = existing.start + existing.count
      if (start < existing.start) existing.start = start
      if (end > prevEnd) existing.count = end - existing.start
      else existing.count = prevEnd - existing.start
      return
    }
  }
  flushAttributeUpdate(attr, start, end)
  data.lastFlushVersion = attr.version
}

/**
 * Builds the glyph geometry of many texts that share one atlas and one material, so the batch
 * draws in a single call instead of one per text. Each text keeps its own capture-local
 * coordinates, clipping and motion; its placement (`BatchedGlyphPlacement`) moves it into the
 * batch's space through the per-instance `sdfGroupIndex` attribute and per-text
 * `sdfGroupTransforms` storage buffer, which every text material applies where a geometry carries
 * them.
 *
 * The glyph order is the snapshot order, so a text's instances stay contiguous. Glyphs whose
 * atlas slot is missing are skipped, as in `createGlyphGeometry`. Bounds cover every placed
 * text; move texts with `updateBatchedGlyphPlacement` and tighten the bounds afterwards with
 * `refitBatchedGlyphBounds`. Text content changes need a new batch.
 *
 * Motion staggers across the whole batch: without run motion a material indexes glyphs by their
 * global instance, where one mesh per text restarts at zero. Browser-shaped texts keep their own
 * per-text indices through `sdfRunMotion`.
 */
export function createBatchedGlyphGeometry(
  snapshots: readonly DomLayoutSnapshot[],
  atlas: SdfAtlas,
  placements: readonly BatchedGlyphPlacement[],
  motionPadding = 0,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  if (placements.length !== snapshots.length) {
    throw new RangeError(
      `createBatchedGlyphGeometry: ${placements.length} placements for ${snapshots.length} snapshots`,
    )
  }
  let capacity = 0
  let meta: 2 | 3 = 2
  let hasRunMotion = false
  for (const snapshot of snapshots) {
    capacity += snapshot.glyphs.length
    if (metaSize(snapshot) === 3) meta = 3
    if (needsRunMotion(snapshot)) hasRunMotion = true
  }
  const rects = new Float32Array(capacity * 4)
  const uvRects = new Uint16Array(capacity * 4)
  const clips = new Float32Array(capacity * 4)
  const colors = new Uint8Array(capacity * 4)
  const metadata = new Float32Array(capacity * meta)
  const runMotion = hasRunMotion ? new Float32Array(capacity * 3) : null
  const trims = runMotion ? null : new Uint16Array(capacity * 4)
  const groupIndices = new Uint32Array(capacity)
  const texts = snapshots.length
  const ranges = new Int32Array(texts * 2)
  const boxes = new Float32Array(texts * 4)
  const transforms = new Float32Array(Math.max(texts, 1) * 8)
  if (texts === 0) transforms[3] = transforms[7] = 1
  const geometry = new InstancedBufferGeometry()
  let count = 0
  let maxSequence = 0
  for (let index = 0; index < texts; index++) {
    const snapshot = snapshots[index]!
    const start = count
    writeGlyphBatch(
      snapshot,
      atlas,
      rects,
      clips,
      metadata,
      meta,
      runMotion,
      undefined,
      uvRects,
      trims,
      colors,
      Infinity,
      null,
      null,
      count,
    )
    count = start + batchSummary[0]
    ranges[index * 2] = start
    ranges[index * 2 + 1] = count
    const b = index * 4
    boxes[b] = snapshot.width
    boxes[b + 1] = snapshot.height
    boxes[b + 2] = batchSummary[2]
    boxes[b + 3] = batchSummary[3]
    if (batchSummary[1] > maxSequence) maxSequence = batchSummary[1]
    resolvePlacement(placements[index], transforms, index * 8)
    if (count > start) groupIndices.fill(index, start, count)
  }

  geometry.name = 'ultra-text batched instanced glyph quads'
  setUnitQuad(geometry)
  setInstancedAttr(geometry, 'sdfRect', rects, count, capacity, 4, false)
  setInstancedAttr(geometry, 'sdfUvRect', uvRects, count, capacity, 4, true)
  setInstancedAttr(geometry, 'sdfClip', clips, count, capacity, 4, false)
  setInstancedAttr(geometry, 'sdfColor', colors, count, capacity, 4, true)
  setInstancedAttr(geometry, 'sdfMeta', metadata, count, capacity, meta, false)
  if (runMotion) setInstancedAttr(geometry, 'sdfRunMotion', runMotion, count, capacity, 3, false)
  if (trims) setInstancedAttr(geometry, 'sdfTrim', trims, count, capacity, 4, true)
  setInstancedAttr(geometry, 'sdfGroupIndex', groupIndices, count, capacity, 1, false)
  const transformBuffer = new StorageBufferAttribute(transforms, 4) as StorageBufferAttribute & {
    array: Float32Array
  }
  geometry.setAttribute('sdfGroupTransforms', transformBuffer)
  geometry.instanceCount = count
  batchedDataMap.set(geometry, {
    texts,
    ranges,
    boxes,
    padding: motionPadding,
    transforms: transformBuffer,
    lastFlushVersion: 0,
  })
  setBatchedBounds(geometry, ranges, boxes, transforms, texts, motionPadding)
  return { geometry, maxSequence }
}

/**
 * Moves one text of a batch: updates its eight-float transform entry in the per-text storage
 * buffer and uploads only the dirty span. Bounds grow to hold the new placement when the text
 * draws glyphs, which keeps frustum culling correct and is cheap to call every frame;
 * `refitBatchedGlyphBounds` tightens them afterwards.
 * Returns false for a geometry that is not a batch or an index outside it.
 */
export function updateBatchedGlyphPlacement(
  geometry: InstancedBufferGeometry,
  index: number,
  placement: BatchedGlyphPlacement,
): boolean {
  const data = batchedDataMap.get(geometry)
  if (!data) return false
  if (!Number.isInteger(index) || index < 0 || index >= data.texts) return false
  const at = index * 8
  const transforms = data.transforms.array
  const changed = resolvePlacement(placement, transforms, at)
  const start = data.ranges[index * 2]!
  const end = data.ranges[index * 2 + 1]!
  if (end > start && changed) {
    flushStorageUpdate(data, at, at + 8)
    const box = geometry.boundingBox
    if (box && expandTextBounds(box, index, data.boxes, transforms, data.padding)) {
      updateBoundingSphere(box, (geometry.boundingSphere ??= new Sphere()))
    }
  }
  return true
}

/** Recomputes a batch's bounds from every text's current placement. */
export function refitBatchedGlyphBounds(geometry: InstancedBufferGeometry): boolean {
  const data = batchedDataMap.get(geometry)
  if (!data) return false
  setBatchedBounds(
    geometry,
    data.ranges,
    data.boxes,
    data.transforms.array,
    data.texts,
    data.padding,
  )
  return true
}
