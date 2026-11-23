import type { DomLayoutSnapshot, TextDecorationLayout } from '../types.js'
import {
  byte,
  computeInstanceBounds,
  type VanillaDecorationInstances,
  type VanillaRectInstances,
} from './vanillaBounds.js'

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
    rects[offset] = item.rect[0]
    rects[offset + 1] = item.rect[1]
    rects[offset + 2] = item.rect[2]
    rects[offset + 3] = item.rect[3]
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

/** Packs instanced rectangle attribute arrays for `receiveShadow: false` or `true`. */
export function packRectInstances(
  snapshot: DomLayoutSnapshot,
  receiveShadow = false,
): VanillaRectInstances | null {
  const count = rectCountFor(snapshot, receiveShadow)
  if (count === 0) return null
  const rects = new Float32Array(count * 4)
  const colors = new Uint8Array(count * 4)
  const radii = new Float32Array(count)
  const depths = new Float32Array(count)
  const [minZ, maxZ] = writeRectBatch(snapshot, receiveShadow, rects, colors, radii, depths)
  return {
    count,
    receiveShadow,
    rects,
    colors,
    radii,
    depths,
    bounds: computeInstanceBounds(snapshot.width, snapshot.height, 0, minZ, maxZ),
  }
}

/** Rewrites a same-count rectangle batch in place. Returns `false` when the count changed. */
export function updateRectInstances(
  instances: VanillaRectInstances,
  snapshot: DomLayoutSnapshot,
  receiveShadow = instances.receiveShadow,
): boolean {
  if (rectCountFor(snapshot, receiveShadow) !== instances.count) return false
  const [minZ, maxZ] = writeRectBatch(
    snapshot,
    receiveShadow,
    instances.rects,
    instances.colors,
    instances.radii,
    instances.depths,
  )
  instances.bounds = computeInstanceBounds(snapshot.width, snapshot.height, 0, minZ, maxZ)
  return true
}

type DecorationRecord = readonly [
  stroke: readonly [number, number, number, number],
  rectIndex: number,
  motionIndex: number,
  color: readonly [number, number, number, number],
  clip: readonly [number, number, number, number],
  sequence: number,
  z: number,
  motionOrigin: readonly [number, number, number] | null,
]

function sameDecoration(a: TextDecorationLayout, b: TextDecorationLayout): boolean {
  return (
    a.line === b.line &&
    a.offset === b.offset &&
    a.thickness === b.thickness &&
    a.color.every((v, i) => v === b.color[i])
  )
}

let cachedVanillaRecordsSnapshot: DomLayoutSnapshot | null = null
let cachedVanillaRecordsDrawable: ((key: string) => boolean) | null = null
let cachedVanillaRecords: readonly DecorationRecord[] = []

function decorationRecords(
  snapshot: DomLayoutSnapshot,
  drawable: (key: string) => boolean,
): readonly DecorationRecord[] {
  if (snapshot === cachedVanillaRecordsSnapshot && drawable === cachedVanillaRecordsDrawable) {
    return cachedVanillaRecords
  }
  const glyphs = snapshot.glyphs
  const records: DecorationRecord[] = []
  if (glyphs.some((glyph) => glyph.decorations?.length)) {
    let glyphIndex = 0
    let motionIndex = -1
    let previousGroup: number | undefined
    for (let index = 0; index < glyphs.length; index++) {
      const glyph = glyphs[index]!
      if (!drawable(glyph.glyphKey)) continue
      if (glyph.shapeGroup === undefined || glyph.shapeGroup !== previousGroup) motionIndex++
      previousGroup = glyph.shapeGroup
      const decorations = glyph.decorations
      if (decorations) {
        for (const decoration of decorations) {
          if (decoration.thickness <= 0 || decoration.color[3] <= 0) continue
          const next = glyphs[index + 1]
          let right = glyph.originX + (glyph.decorationWidth ?? Math.abs(glyph.advance))
          if (
            next?.block === glyph.block &&
            next.lineBottom === glyph.lineBottom &&
            next.decorations?.some((candidate) => sameDecoration(decoration, candidate))
          ) {
            right = Math.max(right, next.originX)
          }
          const y = glyph.lineBottom + decoration.offset
          records.push([
            [glyph.originX, y - decoration.thickness / 2, right, y + decoration.thickness / 2],
            glyphIndex,
            glyph.motionOrigin?.[2] ?? motionIndex,
            decoration.color,
            glyph.clip,
            glyph.sequence,
            glyph.z,
            glyph.motionOrigin ?? null,
          ])
        }
      }
      glyphIndex++
    }
  }
  cachedVanillaRecordsSnapshot = snapshot
  cachedVanillaRecordsDrawable = drawable
  return (cachedVanillaRecords = records)
}

function writeDecorationBatch(
  records: readonly DecorationRecord[],
  sourceRects: ArrayLike<number>,
  rects: Float32Array,
  strokes: Float32Array,
  indices: Float32Array,
  colors: Uint8Array,
  clips: Float32Array,
  metadata: Float32Array,
  runMotion: Float32Array | null,
): [number, number] {
  let minZ = 0
  let maxZ = 0
  for (let index = 0; index < records.length; index++) {
    const [stroke, rectIndex, motionIndex, color, clip, sequence, z, motionOrigin] = records[index]!
    const offset = index * 4
    const srcOffset = rectIndex * 4
    rects[offset] = sourceRects[srcOffset] ?? 0
    rects[offset + 1] = sourceRects[srcOffset + 1] ?? 0
    rects[offset + 2] = sourceRects[srcOffset + 2] ?? 0
    rects[offset + 3] = sourceRects[srcOffset + 3] ?? 0
    strokes.set(stroke, offset)
    clips.set(clip, offset)
    indices[index] = motionIndex
    colors[offset] = byte(color[0])
    colors[offset + 1] = byte(color[1])
    colors[offset + 2] = byte(color[2])
    colors[offset + 3] = byte(color[3])
    metadata[index * 2] = sequence
    metadata[index * 2 + 1] = z
    if (runMotion && motionOrigin) runMotion.set(motionOrigin, index * 3)
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  return [minZ, maxZ]
}

export function packDecorationInstances(
  snapshot: DomLayoutSnapshot,
  sourceGlyphRects: ArrayLike<number>,
  drawable: (key: string) => boolean,
  motionPadding = 0,
): VanillaDecorationInstances | null {
  const records = decorationRecords(snapshot, drawable)
  const count = records.length
  if (count === 0) return null
  const rects = new Float32Array(count * 4)
  const decorationRects = new Float32Array(count * 4)
  const decorationIndices = new Float32Array(count)
  const colors = new Uint8Array(count * 4)
  const clips = new Float32Array(count * 4)
  const metadata = new Float32Array(count * 2)
  const runMotion = records.some((record) => record[7] !== null)
    ? new Float32Array(count * 3)
    : null
  const [minZ, maxZ] = writeDecorationBatch(
    records,
    sourceGlyphRects,
    rects,
    decorationRects,
    decorationIndices,
    colors,
    clips,
    metadata,
    runMotion,
  )
  return {
    count,
    rects,
    decorationRects,
    decorationIndices,
    colors,
    clips,
    metadata,
    runMotion,
    bounds: computeInstanceBounds(snapshot.width, snapshot.height, motionPadding, minZ, maxZ),
  }
}

export function updateDecorationInstances(
  instances: VanillaDecorationInstances,
  snapshot: DomLayoutSnapshot,
  sourceGlyphRects: ArrayLike<number>,
  drawable: (key: string) => boolean,
  motionPadding = 0,
): boolean {
  const records = decorationRecords(snapshot, drawable)
  if (records.length === 0 || records.length !== instances.count) return false
  const wantsRun = records.some((record) => record[7] !== null)
  if (wantsRun !== (instances.runMotion !== null)) return false
  const [minZ, maxZ] = writeDecorationBatch(
    records,
    sourceGlyphRects,
    instances.rects,
    instances.decorationRects,
    instances.decorationIndices,
    instances.colors,
    instances.clips,
    instances.metadata,
    instances.runMotion,
  )
  instances.bounds = computeInstanceBounds(
    snapshot.width,
    snapshot.height,
    motionPadding,
    minZ,
    maxZ,
  )
  return true
}
