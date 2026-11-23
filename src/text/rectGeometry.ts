import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'

import type { DomLayoutSnapshot } from '../types.js'
import { attrOf, byte, instanceAttribute, put4, setBounds, setUnitQuad } from './geometryUtils.js'

function rectCountFor(snapshot: DomLayoutSnapshot, receiveShadow: boolean): number {
  let count = 0
  for (const rect of snapshot.rects) if (rect.receiveShadow === receiveShadow) count++
  return count
}

function writeRectBatch(
  snapshot: DomLayoutSnapshot,
  receiveShadow: boolean,
  rects: Float32Array,
  colors: Uint8Array,
  radii: Float32Array,
  depths: Float32Array,
): [number, number] {
  let index = 0
  let minZ = 0
  let maxZ = 0
  for (const item of snapshot.rects) {
    if (item.receiveShadow !== receiveShadow) continue
    const offset = index * 4
    put4(rects, offset, item.rect)
    colors[offset] = byte(item.color[0])
    colors[offset + 1] = byte(item.color[1])
    colors[offset + 2] = byte(item.color[2])
    colors[offset + 3] = byte(item.color[3])
    radii[index] = item.radius
    depths[index] = item.z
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
  const [minZ, maxZ] = writeRectBatch(
    snapshot,
    receiveShadow,
    attrOf<Float32Array>(geometry, 'sdfRect')!.array,
    attrOf<Uint8Array>(geometry, 'sdfColor')!.array,
    attrOf<Float32Array>(geometry, 'sdfRadius')!.array,
    attrOf<Float32Array>(geometry, 'sdfZ')!.array,
  )
  for (const name of ['sdfRect', 'sdfColor', 'sdfRadius', 'sdfZ']) {
    attrOf(geometry, name)!.needsUpdate = true
  }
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
  for (const [name, array, size, normalized] of [
    ['sdfRect', rects, 4, false],
    ['sdfColor', colors, 4, true],
    ['sdfRadius', radii, 1, false],
    ['sdfZ', depths, 1, false],
  ] as const) {
    geometry.setAttribute(name, new InstancedBufferAttribute(array, size, normalized))
  }
  geometry.instanceCount = count
  setBounds(geometry, snapshot.width, snapshot.height, 0, minZ, maxZ)
  return geometry
}
