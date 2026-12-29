import {
  Box3,
  type BufferAttribute,
  Float32BufferAttribute,
  type InstancedBufferAttribute,
  type InstancedBufferGeometry,
  type InterleavedBuffer,
  Sphere,
  Uint16BufferAttribute,
} from 'three/webgpu'

import { isDomSnapshot } from '../dom/markup.js'
import type { DomLayoutSnapshot, GlyphLayout } from '../types.js'

export {
  hasDecorations,
  isDomSnapshot,
  isUnclippedSnapshot,
  markUnclippedSnapshot,
  needsRunMotion,
} from '../dom/markup.js'

export const UNIFORM_DEPTH = Symbol('ultraUniformDepth')

export function constantDepth(glyphs: readonly GlyphLayout[]): number | null {
  const len = glyphs.length
  if (len === 0) return 0
  const z0 = glyphs[0]!.z
  for (let i = 1; i < len; i++) {
    if (glyphs[i]!.z !== z0) return null
  }
  return z0
}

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
  expectedCount = geometry.instanceCount,
): boolean {
  const attribute = attrOf(geometry, name)
  return attribute?.itemSize === itemSize && attribute.count === expectedCount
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

const lastRangeVersion = new WeakMap<BufferAttribute | InterleavedBuffer, number>()

/** Uploads only the coalesced dirty element span, preserving the first and subsequent edits before draw. */
export function flushAttributeUpdate(
  attribute: BufferAttribute | InterleavedBuffer | undefined,
  dirtyStart: number,
  dirtyEnd: number,
  pooled?: { start: number; count: number },
  deferVersion = false,
): void {
  // Version zero can already be on the GPU. Preserve the first dirty span as well as
  // subsequent ones when several edits happen between draws.
  if (!attribute) return
  const { array, updateRanges: ranges, version } = attribute
  // A nonempty range list already records the caller's pending spans.
  const callerUpdated =
    (ranges.length === 0 || dirtyEnd <= dirtyStart) &&
    version > 0 &&
    version !== lastRangeVersion.get(attribute)
  if (dirtyEnd <= dirtyStart) {
    if (callerUpdated) {
      // Keep a pending full upload explicit if the caller adds a partial range before drawing.
      if (ranges.length === 0) attribute.addUpdateRange(0, array.length)
      lastRangeVersion.set(attribute, version)
    }
    return
  }
  const gap = array instanceof Uint8Array ? 1024 : 256
  let full = callerUpdated
  let reuse = false
  for (let i = ranges.length - 1; !full && i >= 0; i--) {
    const r = ranges[i]!
    const re = r.start + r.count
    if (r.count < 0) full = true
    else if (r.start <= dirtyEnd + gap && dirtyStart <= re + gap) {
      if (r.start < dirtyStart) dirtyStart = r.start
      if (re > dirtyEnd) dirtyEnd = re
      if (ranges.length === 1 && r === pooled) {
        reuse = true
        break
      }
      ranges.splice(i, 1)
    }
  }
  if (!full && ranges.length >= 8) {
    for (const r of ranges) {
      const re = r.start + r.count
      if (r.start < dirtyStart) dirtyStart = r.start
      if (re > dirtyEnd) dirtyEnd = re
    }
    ranges.length = 0
  }
  // Recover the batch's range after scattered edits coalesce into a single upload.
  if (pooled && (reuse || ranges.length === 0)) {
    pooled.start = full ? 0 : dirtyStart
    pooled.count = full ? array.length : dirtyEnd - dirtyStart
    ranges[0] = pooled
  } else if (full) {
    ranges.length = 0
    attribute.addUpdateRange(0, array.length)
  } else {
    ranges.push({ start: dirtyStart, count: dirtyEnd - dirtyStart })
  }
  // Earlier spans in one bulk packet can defer the version bump to its final span.
  if (deferVersion) return
  attribute.needsUpdate = true
  lastRangeVersion.set(attribute, attribute.version)
}
