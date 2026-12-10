import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'

import type { DomLayoutSnapshot } from '../types.js'
import {
  attrOf,
  byte,
  flushAttributeUpdate,
  instanceAttribute,
  put4,
  setBounds,
  setUnitQuad,
  writeDirty4,
} from './geometryUtils.js'

function rectCountFor(snapshot: DomLayoutSnapshot, receiveShadow: boolean): number {
  let count = 0
  for (const rect of snapshot.rects) if (rect.receiveShadow === receiveShadow) count++
  return count
}

// One range per attribute. Multiple edits before a draw accumulate in the attribute itself.
const dirtyBounds = new Int32Array(8)

function markDirty(slot: number, start: number, count: number): void {
  if (dirtyBounds[slot + 1]! < 0) dirtyBounds[slot] = start
  dirtyBounds[slot + 1] = start + count
}

function writeDirtyScalar(array: Float32Array, index: number, value: number, slot: number): void {
  if (Object.is(array[index], Math.fround(value))) return
  array[index] = value
  markDirty(slot, index, 1)
}

function writeRectBatch(
  snapshot: DomLayoutSnapshot,
  receiveShadow: boolean,
  rects: Float32Array,
  colors: Uint8Array,
  radii: Float32Array,
  depths: Float32Array,
  trackChanges = false,
): [number, number] {
  let index = 0
  let minZ = 0
  let maxZ = 0
  for (const item of snapshot.rects) {
    if (item.receiveShadow !== receiveShadow) continue
    const offset = index * 4
    const color = item.color
    const r = byte(color[0]),
      g = byte(color[1]),
      b = byte(color[2]),
      a = byte(color[3])
    if (trackChanges) {
      const rect = item.rect
      if (
        !Object.is(rects[offset], Math.fround(rect[0])) ||
        !Object.is(rects[offset + 1], Math.fround(rect[1])) ||
        !Object.is(rects[offset + 2], Math.fround(rect[2])) ||
        !Object.is(rects[offset + 3], Math.fround(rect[3]))
      ) {
        put4(rects, offset, rect)
        markDirty(0, offset, 4)
      }
      writeDirty4(colors, offset, r, g, b, a, dirtyBounds, 2)
      writeDirtyScalar(radii, index, item.radius, 4)
      writeDirtyScalar(depths, index, item.z, 6)
    } else {
      put4(rects, offset, item.rect)
      colors[offset] = r
      colors[offset + 1] = g
      colors[offset + 2] = b
      colors[offset + 3] = a
      radii[index] = item.radius
      depths[index] = item.z
    }
    if (item.z < minZ) minZ = item.z
    if (item.z > maxZ) maxZ = item.z
    index++
  }
  return [minZ, maxZ]
}

/** True when a rectangle batch has the same instance count and attribute layout. */
export function rectContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  receiveShadow: boolean,
): boolean {
  if (snapshot.rects.length < geometry.instanceCount) return false
  if (
    !instanceAttribute(geometry, 'sdfRect', 4) ||
    !instanceAttribute(geometry, 'sdfColor', 4) ||
    !instanceAttribute(geometry, 'sdfRadius', 1) ||
    !instanceAttribute(geometry, 'sdfZ', 1)
  ) {
    return false
  }
  return rectCountFor(snapshot, receiveShadow) === geometry.instanceCount
}

/** Rewrites a same-count rectangle batch. Returns false without writing when it does not fit. */
export function updateRectGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  receiveShadow: boolean,
): boolean {
  if (!rectContentFits(geometry, snapshot, receiveShadow)) return false
  const rects = attrOf<Float32Array>(geometry, 'sdfRect')!
  const colors = attrOf<Uint8Array>(geometry, 'sdfColor')!
  const radii = attrOf<Float32Array>(geometry, 'sdfRadius')!
  const depths = attrOf<Float32Array>(geometry, 'sdfZ')!
  dirtyBounds.fill(-1)
  const [minZ, maxZ] = writeRectBatch(
    snapshot,
    receiveShadow,
    rects.array,
    colors.array,
    radii.array,
    depths.array,
    true,
  )
  flushAttributeUpdate(rects, dirtyBounds[0]!, dirtyBounds[1]!)
  flushAttributeUpdate(colors, dirtyBounds[2]!, dirtyBounds[3]!)
  flushAttributeUpdate(radii, dirtyBounds[4]!, dirtyBounds[5]!)
  flushAttributeUpdate(depths, dirtyBounds[6]!, dirtyBounds[7]!)
  setBounds(geometry, snapshot.width, snapshot.height, 0, minZ, maxZ)
  return true
}

/**
 * Builds one instanced rectangle batch for a shadow-receiver state: pass
 * `receiveShadow: true` for the lit batch, `false` for the plain one.
 * Returns null when the snapshot has no rectangles in that bucket — callers
 * must handle the empty case instead of creating a zero-instance mesh.
 */
export function createRectGeometry(
  snapshot: DomLayoutSnapshot,
  receiveShadow: boolean,
): InstancedBufferGeometry | null {
  const count = rectCountFor(snapshot, receiveShadow)
  if (count === 0) return null
  const rects = new Float32Array(count * 4)
  const colors = new Uint8Array(count * 4)
  const radii = new Float32Array(count)
  const depths = new Float32Array(count)
  const [minZ, maxZ] = writeRectBatch(snapshot, receiveShadow, rects, colors, radii, depths)

  const geometry = new InstancedBufferGeometry()
  geometry.name = receiveShadow
    ? 'ultra-text instanced shadow-receiving DOM rects'
    : 'ultra-text instanced DOM rects'
  setUnitQuad(geometry)
  geometry.setAttribute('sdfRect', new InstancedBufferAttribute(rects, 4, false))
  geometry.setAttribute('sdfColor', new InstancedBufferAttribute(colors, 4, true))
  geometry.setAttribute('sdfRadius', new InstancedBufferAttribute(radii, 1, false))
  geometry.setAttribute('sdfZ', new InstancedBufferAttribute(depths, 1, false))
  geometry.instanceCount = count
  setBounds(geometry, snapshot.width, snapshot.height, 0, minZ, maxZ)
  return geometry
}
