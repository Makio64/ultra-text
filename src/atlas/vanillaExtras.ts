import { sameDecoration } from '../dom/snapshotsEqual.js'
import type { DomLayoutSnapshot } from '../types.js'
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

interface DecorationLayout {
  count: number
  hasMotion: boolean
  skipped?: Uint8Array
}

function measureDecorations(
  snapshot: DomLayoutSnapshot,
  drawable: (key: string) => boolean,
): DecorationLayout {
  const glyphs = snapshot.glyphs
  const layout: DecorationLayout = { count: 0, hasMotion: false }
  if (!glyphs.some((glyph) => glyph.decorations?.length)) return layout

  for (let i = 0; i < glyphs.length; i++) {
    const glyph = glyphs[i]!
    // Evaluate the caller's predicate once per glyph. Most atlases cover all glyphs.
    if (!drawable(glyph.glyphKey)) {
      const skipped = (layout.skipped ??= new Uint8Array(glyphs.length))
      skipped[i] = 1
      continue
    }
    if (!glyph.decorations) continue
    for (const decoration of glyph.decorations) {
      if (decoration.thickness <= 0 || decoration.color[3] <= 0) continue
      layout.count++
      if (glyph.motionOrigin) layout.hasMotion = true
    }
  }
  return layout
}

function writeDecorationBatch(
  snapshot: DomLayoutSnapshot,
  layout: DecorationLayout,
  sourceRects: ArrayLike<number>,
  target: Omit<VanillaDecorationInstances, 'bounds' | 'count'>,
  motionPadding: number,
): VanillaDecorationInstances['bounds'] {
  const { rects, decorationRects, decorationIndices, colors, clips, metadata, runMotion } = target
  const glyphs = snapshot.glyphs
  let index = 0
  let rectIndex = 0
  let motionIndex = -1
  let previousGroup: number | undefined
  let minZ = 0
  let maxZ = 0
  for (let i = 0; i < glyphs.length; i++) {
    if (layout.skipped?.[i]) continue
    const glyph = glyphs[i]!
    const srcOffset = rectIndex++ * 4
    if (glyph.shapeGroup === undefined || glyph.shapeGroup !== previousGroup) motionIndex++
    previousGroup = glyph.shapeGroup
    if (!glyph.decorations) continue

    const next = glyphs[i + 1]
    const nextDecorations =
      next?.block === glyph.block && next.lineBottom === glyph.lineBottom
        ? next.decorations
        : undefined
    for (const decoration of glyph.decorations) {
      const { color, thickness } = decoration
      if (thickness <= 0 || color[3] <= 0) continue
      const offset = index * 4
      rects[offset] = sourceRects[srcOffset] ?? 0
      rects[offset + 1] = sourceRects[srcOffset + 1] ?? 0
      rects[offset + 2] = sourceRects[srcOffset + 2] ?? 0
      rects[offset + 3] = sourceRects[srcOffset + 3] ?? 0

      let right = glyph.originX + (glyph.decorationWidth ?? Math.abs(glyph.advance))
      if (nextDecorations?.some((candidate) => sameDecoration(decoration, candidate))) {
        right = Math.max(right, next!.originX)
      }
      const y = glyph.lineBottom + decoration.offset
      decorationRects[offset] = glyph.originX
      decorationRects[offset + 1] = y - thickness / 2
      decorationRects[offset + 2] = right
      decorationRects[offset + 3] = y + thickness / 2
      const clip = glyph.clip
      clips[offset] = clip[0]
      clips[offset + 1] = clip[1]
      clips[offset + 2] = clip[2]
      clips[offset + 3] = clip[3]
      const origin = glyph.motionOrigin
      decorationIndices[index] = origin?.[2] ?? motionIndex
      colors[offset] = byte(color[0])
      colors[offset + 1] = byte(color[1])
      colors[offset + 2] = byte(color[2])
      colors[offset + 3] = byte(color[3])
      metadata[index * 2] = glyph.sequence
      metadata[index * 2 + 1] = glyph.z
      if (runMotion) {
        runMotion[index * 3] = origin?.[0] ?? 0
        runMotion[index * 3 + 1] = origin?.[1] ?? 0
        runMotion[index * 3 + 2] = origin?.[2] ?? 0
      }
      if (glyph.z < minZ) minZ = glyph.z
      if (glyph.z > maxZ) maxZ = glyph.z
      index++
    }
  }
  return computeInstanceBounds(snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
}

export function packDecorationInstances(
  snapshot: DomLayoutSnapshot,
  sourceGlyphRects: ArrayLike<number>,
  drawable: (key: string) => boolean,
  motionPadding = 0,
): VanillaDecorationInstances | null {
  const layout = measureDecorations(snapshot, drawable)
  const { count, hasMotion } = layout
  if (count === 0) return null
  const buffers = {
    rects: new Float32Array(count * 4),
    decorationRects: new Float32Array(count * 4),
    decorationIndices: new Float32Array(count),
    colors: new Uint8Array(count * 4),
    clips: new Float32Array(count * 4),
    metadata: new Float32Array(count * 2),
    runMotion: hasMotion ? new Float32Array(count * 3) : null,
  }
  const bounds = writeDecorationBatch(snapshot, layout, sourceGlyphRects, buffers, motionPadding)
  return { count, ...buffers, bounds }
}

export function updateDecorationInstances(
  instances: VanillaDecorationInstances,
  snapshot: DomLayoutSnapshot,
  sourceGlyphRects: ArrayLike<number>,
  drawable: (key: string) => boolean,
  motionPadding = 0,
): boolean {
  const layout = measureDecorations(snapshot, drawable)
  if (
    layout.count === 0 ||
    layout.count !== instances.count ||
    layout.hasMotion !== (instances.runMotion !== null)
  )
    return false
  instances.bounds = writeDecorationBatch(
    snapshot,
    layout,
    sourceGlyphRects,
    instances,
    motionPadding,
  )
  return true
}
