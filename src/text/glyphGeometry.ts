import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import {
  attrOf,
  byte,
  instanceAttribute,
  metaSize,
  needsRunMotion,
  setBounds,
  setUnitQuad,
} from './geometryUtils.js'

import type { DomLayoutSnapshot, GlyphLayout, GlyphSlot, SdfAtlas } from '../types.js'

function shapeOrdinals(snapshot: DomLayoutSnapshot): Float32Array | undefined {
  const glyphs = snapshot.glyphs
  if (!glyphs.some((glyph) => glyph.shapeGroup !== undefined)) return undefined
  const out = new Float32Array(glyphs.length)
  let ordinal = -1,
    previous: number | undefined
  for (let index = 0; index < glyphs.length; index++) {
    const glyph = glyphs[index]!
    if (glyph.shapeGroup === undefined || glyph.shapeGroup !== previous) ordinal++
    previous = glyph.shapeGroup
    out[index] = glyph.motionOrigin?.[2] ?? ordinal
  }
  return out
}

const clamp16 = (v: number): number => Math.min(65535, Math.max(0, v))

function writeDirty4(
  arr: Float32Array | Uint16Array | Uint8Array,
  o: number,
  a: number,
  b: number,
  c: number,
  d: number,
  dirty: Int32Array,
  slot: number,
): void {
  if (arr[o] !== a || arr[o + 1] !== b || arr[o + 2] !== c || arr[o + 3] !== d) {
    arr[o] = a
    arr[o + 1] = b
    arr[o + 2] = c
    arr[o + 3] = d
    if (dirty[slot + 1]! < 0) dirty[slot] = o
    dirty[slot + 1] = o + 4
  }
}

function writeGlyphBatch(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  rects: Float32Array,
  clips: Float32Array,
  metadata: Float32Array,
  metaItemSize: number,
  runMotion: Float32Array | null,
  motionOrdinals: Float32Array | undefined,
  uvRects?: Uint16Array,
  trims?: Uint16Array | null,
  colors?: Uint8Array,
  maxCount = Infinity,
  dirty?: Int32Array,
): [number, number, number, number] {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const packUvs = uvRects !== undefined && colors !== undefined
  const hasTrims = trims !== undefined && trims !== null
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
  if (dirty) {
    for (let i = 0; i < 14; i += 2) {
      dirty[i] = 0
      dirty[i + 1] = -1
    }
  }

  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) continue
    if (count >= maxCount) return [-1, 0, 0, 0]
    const index = count++
    const offset = index * 4

    const scale = glyph.fontSize * invBakeSize
    const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
    // Range.getBoundingClientRect() reports the text box, not the line box, so
    // lineBottom already sits on the descender line: adding half the CSS
    // leading back on top of it lifted every glyph off its baseline.
    const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
    const rawR0 = glyph.originX + slot.planeX0 * scaleX
    const rawR1 = baseline + slot.planeY0 * scale
    const rawR2 = glyph.originX + slot.planeX1 * scaleX
    const rawR3 = baseline + slot.planeY1 * scale
    if (dirty) {
      writeDirty4(
        rects,
        offset,
        Math.fround(rawR0),
        Math.fround(rawR1),
        Math.fround(rawR2),
        Math.fround(rawR3),
        dirty,
        0,
      )
    } else {
      rects[offset] = rawR0
      rects[offset + 1] = rawR1
      rects[offset + 2] = rawR2
      rects[offset + 3] = rawR3
    }

    const clip = glyph.clip
    if (clip !== prevClip) {
      prevClip = clip
      fc0 = dirty ? Math.fround(clip[0]) : clip[0]
      fc1 = dirty ? Math.fround(clip[1]) : clip[1]
      fc2 = dirty ? Math.fround(clip[2]) : clip[2]
      fc3 = dirty ? Math.fround(clip[3]) : clip[3]
    }
    if (dirty) {
      writeDirty4(clips, offset, fc0, fc1, fc2, fc3, dirty, 2)
    } else {
      clips[offset] = fc0
      clips[offset + 1] = fc1
      clips[offset + 2] = fc2
      clips[offset + 3] = fc3
    }

    const mOff = index * metaItemSize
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
        const m0 = Math.fround(glyph.sequence)
        const m1 = Math.fround(glyph.z)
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
        metadata[mOff] = glyph.sequence
        metadata[mOff + 1] = glyph.z
        if (metaItemSize === 3) metadata[mOff + 2] = glyph.switchEm ?? 0
      }
    } else if (dirty) {
      const m0 = Math.fround(glyph.sequence)
      if (metadata[mOff] !== m0) {
        metadata[mOff] = m0
        if (dirty[5]! < 0) dirty[4] = mOff
        dirty[5] = mOff + 1
      }
    } else {
      metadata[mOff] = glyph.sequence
    }

    if (runMotion) {
      const rOff = index * 3
      const origin = glyph.motionOrigin
      if (dirty) {
        const rx = Math.fround(origin ? origin[0] : (rects[offset]! + rects[offset + 2]!) * 0.5)
        const ry = Math.fround(origin ? origin[1] : (rects[offset + 1]! + rects[offset + 3]!) * 0.5)
        const rz = Math.fround(origin ? origin[2] : (motionOrdinals?.[ordinal] ?? ordinal))
        if (runMotion[rOff] !== rx || runMotion[rOff + 1] !== ry || runMotion[rOff + 2] !== rz) {
          runMotion[rOff] = rx
          runMotion[rOff + 1] = ry
          runMotion[rOff + 2] = rz
          if (dirty[13]! < 0) dirty[12] = rOff
          dirty[13] = rOff + 3
        }
      } else {
        runMotion[rOff] = origin ? origin[0] : (rects[offset]! + rects[offset + 2]!) * 0.5
        runMotion[rOff + 1] = origin ? origin[1] : (rects[offset + 1]! + rects[offset + 3]!) * 0.5
        runMotion[rOff + 2] = origin ? origin[2] : (motionOrdinals?.[ordinal] ?? ordinal)
      }
    }
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  return [count, maxSequence, minZ, maxZ]
}

const dirtyBounds = new Int32Array(14)

function flushAttributeUpdate(
  attribute: InstancedBufferAttribute | undefined,
  dirtyStart: number,
  dirtyEnd: number,
): void {
  if (!attribute) return
  if (attribute.version === 0) {
    attribute.needsUpdate = true
    return
  }
  if (dirtyEnd <= dirtyStart) return
  let start = dirtyStart
  let end = dirtyEnd
  for (const range of attribute.updateRanges) {
    if (range.count < 0) {
      start = 0
      end = attribute.array.length
      break
    }
    if (range.start < start) start = range.start
    const rangeEnd = range.start + range.count
    if (rangeEnd > end) end = rangeEnd
  }
  attribute.clearUpdateRanges()
  attribute.addUpdateRange(start, end - start)
  attribute.needsUpdate = true
}

export function createGlyphGeometry(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  const hasRunMotion = needsRunMotion(snapshot)
  motionOrdinals ??= hasRunMotion ? shapeOrdinals(snapshot) : undefined
  const total = snapshot.glyphs.length
  const rects = new Float32Array(total * 4)
  const uvRects = new Uint16Array(total * 4)
  const clips = new Float32Array(total * 4)
  const colors = new Uint8Array(total * 4)
  const meta = metaSize(snapshot)
  const metadata = new Float32Array(total * meta)
  const runMotion = hasRunMotion || motionOrdinals ? new Float32Array(total * 3) : null
  const trims = runMotion ? null : new Uint16Array(total * 4)
  const [count, maxSequence, minZ, maxZ] = writeGlyphBatch(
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
  )

  const geometry = new InstancedBufferGeometry()
  geometry.name = 'ultra-text instanced glyph quads'
  setUnitQuad(geometry)
  for (const [name, array, size, normalized] of [
    ['sdfRect', rects, 4, false],
    ['sdfUvRect', uvRects, 4, true],
    ['sdfClip', clips, 4, false],
    ['sdfColor', colors, 4, true],
    ['sdfMeta', metadata, meta, false],
    ['sdfRunMotion', runMotion, 3, false],
    ['sdfTrim', trims, 4, true],
  ] as const) {
    if (array)
      geometry.setAttribute(
        name,
        new InstancedBufferAttribute(
          count === total ? array : array.subarray(0, count * size),
          size,
          normalized,
        ),
      )
  }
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
  motionOrdinals ??= needsRunMotion(snapshot) ? shapeOrdinals(snapshot) : undefined
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  const [count, maxSequence, minZ, maxZ] = writeGlyphBatch(
    snapshot,
    atlas,
    rectAttribute.array,
    clipAttribute.array,
    metaAttribute.array,
    metaAttribute.itemSize,
    runAttribute ? runAttribute.array : null,
    motionOrdinals,
    undefined,
    undefined,
    undefined,
    instanceCount,
    dirtyBounds,
  )
  if (count !== instanceCount) return null

  flushAttributeUpdate(rectAttribute, dirtyBounds[0]!, dirtyBounds[1]!)
  flushAttributeUpdate(clipAttribute, dirtyBounds[2]!, dirtyBounds[3]!)
  flushAttributeUpdate(metaAttribute, dirtyBounds[4]!, dirtyBounds[5]!)
  flushAttributeUpdate(runAttribute, dirtyBounds[12]!, dirtyBounds[13]!)
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return maxSequence
}

function drawableGlyphCountMatches(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  expectedCount: number,
): boolean {
  let count = 0
  for (const glyph of snapshot.glyphs) {
    if (atlas.glyphs.has(glyph.glyphKey) && ++count > expectedCount) return false
  }
  return count === expectedCount
}

export function glyphContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionOrdinals?: Float32Array,
): boolean {
  const instanceCount = geometry.instanceCount
  if (snapshot.glyphs.length < instanceCount) return false
  for (const name of ['sdfRect', 'sdfUvRect', 'sdfClip', 'sdfColor']) {
    if (!instanceAttribute(geometry, name, 4)) return false
  }
  if (!instanceAttribute(geometry, 'sdfMeta', metaSize(snapshot))) return false
  const run = attrOf(geometry, 'sdfRunMotion')
  const wantsRun = needsRunMotion(snapshot) || !!motionOrdinals
  const trim = attrOf(geometry, 'sdfTrim')
  const layoutFits = wantsRun
    ? run?.itemSize === 3 && run.count === instanceCount && trim === undefined
    : run === undefined && (trim === undefined || instanceAttribute(geometry, 'sdfTrim', 4))
  return layoutFits && drawableGlyphCountMatches(snapshot, atlas, instanceCount)
}

export function updateGlyphContent(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  checked?: boolean,
): number | null {
  motionOrdinals ??= needsRunMotion(snapshot) ? shapeOrdinals(snapshot) : undefined
  if (!checked && !glyphContentFits(geometry, snapshot, atlas, motionOrdinals)) return null
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')!
  const uvAttribute = attrOf<Uint16Array>(geometry, 'sdfUvRect')!
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')!
  const colorAttribute = attrOf<Uint8Array>(geometry, 'sdfColor')!
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')!
  const trimAttribute = attrOf<Uint16Array>(geometry, 'sdfTrim')
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  const [, maxSequence, minZ, maxZ] = writeGlyphBatch(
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
  )
  flushAttributeUpdate(rectAttribute, dirtyBounds[0]!, dirtyBounds[1]!)
  flushAttributeUpdate(clipAttribute, dirtyBounds[2]!, dirtyBounds[3]!)
  flushAttributeUpdate(metaAttribute, dirtyBounds[4]!, dirtyBounds[5]!)
  flushAttributeUpdate(uvAttribute, dirtyBounds[6]!, dirtyBounds[7]!)
  flushAttributeUpdate(colorAttribute, dirtyBounds[8]!, dirtyBounds[9]!)
  flushAttributeUpdate(trimAttribute, dirtyBounds[10]!, dirtyBounds[11]!)
  flushAttributeUpdate(runAttribute, dirtyBounds[12]!, dirtyBounds[13]!)
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return maxSequence
}
