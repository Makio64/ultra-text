import {
  Box3,
  Float32BufferAttribute,
  type InstancedBufferAttribute,
  type InstancedBufferGeometry,
  Sphere,
  Uint16BufferAttribute,
} from 'three/webgpu'

import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_RUN_MOTION,
  snapshotFlags,
} from '../dom/markup.js'
import type { DomLayoutSnapshot, GlyphLayout } from '../types.js'

export const GLYPH_RECTS_KEY = 'ultraGlyphRects'

export function glyphRectTable(geometry: InstancedBufferGeometry): ArrayLike<number> {
  return (
    (geometry.userData[GLYPH_RECTS_KEY] as Float32Array | undefined) ??
    geometry.getAttribute('sdfRect').array
  )
}

/** Four element stores: V8 inlines this, where `TypedArray.set` from a tuple is ~2x slower per item. */
export function put4(target: Float32Array, offset: number, source: readonly number[]): void {
  target[offset] = source[0]!
  target[offset + 1] = source[1]!
  target[offset + 2] = source[2]!
  target[offset + 3] = source[3]!
}

export const attrOf = <T extends Float32Array | Uint16Array | Uint8Array>(
  geometry: InstancedBufferGeometry,
  name: string,
): (InstancedBufferAttribute & { array: T }) | undefined =>
  geometry.getAttribute(name) as (InstancedBufferAttribute & { array: T }) | undefined

export function writeDirty4(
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

export function instanceAttribute(
  geometry: InstancedBufferGeometry,
  name: string,
  itemSize: number,
): boolean {
  const attribute = attrOf(geometry, name)
  return attribute?.itemSize === itemSize && attribute.count === geometry.instanceCount
}

/** Whether a snapshot needs shared animation centres and drawable ordinals. */
export function needsRunMotion(snapshot: DomLayoutSnapshot): boolean {
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined) return (flags & SNAPSHOT_FLAG_RUN_MOTION) !== 0
  if (snapshot.textShaping === 'browser') return true
  const glyphs = snapshot.glyphs
  for (let i = 0, len = glyphs.length; i < len; i++) {
    if (glyphs[i]!.motionOrigin !== undefined) return true
  }
  return false
}

/** Whether a snapshot came unmodified from `collectDomSnapshotSync` (safe for pointer-skip caches). */
export function isDomSnapshot(snapshot: DomLayoutSnapshot): boolean {
  return ((snapshotFlags.get(snapshot) ?? 0) & SNAPSHOT_FLAG_IMMUTABLE_DOM) !== 0
}

const SNAPSHOT_FLAG_NO_DECORATIONS = 4

/** Whether any glyph in a snapshot carries inline text decorations. */
export function hasDecorations(snapshot: DomLayoutSnapshot): boolean {
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined && (flags & SNAPSHOT_FLAG_NO_DECORATIONS) !== 0) return false
  for (const glyph of snapshot.glyphs) {
    if (glyph.decorations && glyph.decorations.length > 0) return true
  }
  return false
}

const UNIT_QUAD_POSITIONS = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0])
const UNIT_QUAD_NORMALS = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
const UNIT_QUAD_INDICES = new Uint16Array([0, 1, 2, 0, 2, 3])

// No `uv`: every graph here derives its own texture coordinates from the
// instanced rect attributes, so the unit quad only needs position and the
// normal that the lit shadow receiver samples with.
export function setUnitQuad(geometry: InstancedBufferGeometry): void {
  geometry.setAttribute('position', new Float32BufferAttribute(UNIT_QUAD_POSITIONS, 3))
  geometry.setAttribute('normal', new Float32BufferAttribute(UNIT_QUAD_NORMALS, 3))
  geometry.setIndex(new Uint16BufferAttribute(UNIT_QUAD_INDICES, 1))
}

export function byte(value: number): number {
  return value <= 0 ? 0 : value >= 1 ? 255 : (value * 255 + 0.5) | 0
}

/**
 * `sdfMeta` gains a third component, the switch em, only on size-switch layouts. A switched
 * layout keeps it even when empty: retained materials read three components, and a pipeline
 * built over a two-wide empty batch would outlive the batch it is later updated with.
 */
export function metaSize(snapshot: DomLayoutSnapshot): 2 | 3 {
  if (snapshot.sizeSwitched) return 3
  if (isDomSnapshot(snapshot)) return 2
  const glyphs = snapshot.glyphs
  for (let i = 0, len = glyphs.length; i < len; i++) {
    if (glyphs[i]!.switchEm !== undefined) return 3
  }
  return 2
}

export function writeMeta(
  target: Float32Array,
  index: number,
  size: number,
  glyph: GlyphLayout,
): void {
  const o = index * size
  target[o] = glyph.sequence
  target[o + 1] = glyph.z
  if (size === 3) target[o + 2] = glyph.switchEm ?? 0
}

export function setBounds(
  geometry: InstancedBufferGeometry,
  width: number,
  height: number,
  padding: number,
  minZ: number,
  maxZ: number,
): void {
  const box = (geometry.boundingBox ??= new Box3())
  box.min.set(-padding, -padding, minZ - padding)
  box.max.set(width + padding, height + padding, maxZ + padding)
  box.getBoundingSphere((geometry.boundingSphere ??= new Sphere()))
}

const lastRangeVersion = new WeakMap<InstancedBufferAttribute, number>()

/** Uploads only the coalesced dirty element span, preserving the first and subsequent edits before draw. */
export function flushAttributeUpdate(
  attribute: InstancedBufferAttribute | undefined,
  dirtyStart: number,
  dirtyEnd: number,
): void {
  // Version zero can already be on the GPU. Preserve the first dirty span as well as
  // subsequent ones when several edits happen between draws.
  if (!attribute) return
  let start = dirtyStart
  let end = dirtyEnd
  const callerUpdated =
    attribute.version > 0 && attribute.version !== lastRangeVersion.get(attribute)
  if (dirtyEnd <= dirtyStart) {
    if (callerUpdated) {
      // Keep a pending full upload explicit if the caller adds a partial range before drawing.
      if (attribute.updateRanges.length === 0) attribute.addUpdateRange(0, attribute.array.length)
      lastRangeVersion.set(attribute, attribute.version)
    }
    return
  }
  if (callerUpdated && attribute.updateRanges.length === 0) {
    start = 0
    end = attribute.array.length
  }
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
  lastRangeVersion.set(attribute, attribute.version)
}

/** @internal */
export const prevBatchCache = new WeakMap<
  InstancedBufferGeometry,
  readonly [readonly GlyphLayout[], ReadonlyMap<string, unknown>, number, number]
>()

/** @internal */
export const clamp16 = (v: number): number => Math.min(65535, Math.max(0, v))

/** @internal */
export const batchSummary: [number, number, number, number] = [0, 0, 0, 0]
