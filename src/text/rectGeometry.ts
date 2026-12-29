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
const dirtyBounds = /* @__PURE__ */ new Int32Array(8)

function markDirty(slot: number, start: number, count: number): void {
  if (dirtyBounds[slot + 1]! < 0) dirtyBounds[slot] = start
  dirtyBounds[slot + 1] = start + count
}

const sameF32 = (array: Float32Array, index: number, value: number): boolean =>
  Object.is(array[index], Math.fround(value))

function writeDirtyScalar(array: Float32Array, index: number, value: number, slot: number): void {
  if (sameF32(array, index, value)) return
  array[index] = value
  markDirty(slot, index, 1)
}

/** True when a rectangle batch has the same instance count and attribute layout. */
export function rectContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  receiveShadow: boolean,
): boolean {
  const fit = (name: string, size: number) => instanceAttribute(geometry, name, size)
  if (
    snapshot.rects.length < geometry.instanceCount ||
    !fit('sdfRect', 4) ||
    !fit('sdfColor', 4) ||
    !fit('sdfRadius', 1) ||
    !fit('sdfZ', 1)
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
  const rectArray = rects.array
  const colorArray = colors.array
  const radiusArray = radii.array
  const depthArray = depths.array
  let index = 0
  let minZ = 0
  let maxZ = 0
  for (const item of snapshot.rects) {
    if (item.receiveShadow !== receiveShadow) continue
    const offset = index * 4
    const rect = item.rect
    if (
      !sameF32(rectArray, offset, rect[0]) ||
      !sameF32(rectArray, offset + 1, rect[1]) ||
      !sameF32(rectArray, offset + 2, rect[2]) ||
      !sameF32(rectArray, offset + 3, rect[3])
    ) {
      put4(rectArray, offset, rect)
      markDirty(0, offset, 4)
    }
    const color = item.color
    writeDirty4(
      colorArray,
      offset,
      byte(color[0]),
      byte(color[1]),
      byte(color[2]),
      byte(color[3]),
      dirtyBounds,
      2,
    )
    const z = item.z
    writeDirtyScalar(radiusArray, index, item.radius, 4)
    writeDirtyScalar(depthArray, index, z, 6)
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
    index++
  }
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
  let index = 0
  let minZ = 0
  let maxZ = 0
  for (const item of snapshot.rects) {
    if (item.receiveShadow !== receiveShadow) continue
    const offset = index * 4
    const color = item.color
    put4(rects, offset, item.rect)
    colors[offset] = byte(color[0])
    colors[offset + 1] = byte(color[1])
    colors[offset + 2] = byte(color[2])
    colors[offset + 3] = byte(color[3])
    radii[index] = item.radius
    const z = item.z
    depths[index] = z
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
    index++
  }

  const geometry = new InstancedBufferGeometry()
  geometry.name = receiveShadow
    ? 'ultra-text instanced shadow-receiving DOM rects'
    : 'ultra-text instanced DOM rects'
  setUnitQuad(geometry)
  const addAttr = (name: string, array: Float32Array | Uint8Array, size: number, norm = false) =>
    geometry.setAttribute(name, new InstancedBufferAttribute(array, size, norm))
  addAttr('sdfRect', rects, 4)
  addAttr('sdfColor', colors, 4, true)
  addAttr('sdfRadius', radii, 1)
  addAttr('sdfZ', depths, 1)
  geometry.instanceCount = count
  setBounds(geometry, snapshot.width, snapshot.height, 0, minZ, maxZ)
  return geometry
}
