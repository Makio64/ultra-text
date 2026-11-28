import {
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  type Node,
  type NodeBuilder,
} from 'three/webgpu'
import { attribute, float, mix, vec4 } from 'three/tsl'

import { sameDecoration } from '../dom/snapshotsEqual.js'
import type { DomLayoutSnapshot, TextDecorationLayout } from '../types.js'
import { GlyphTextMaterial, type GlyphTextMaterialOptions } from './GlyphTextMaterial.js'
import {
  byte,
  flushAttributeUpdate,
  hasDecorations,
  setBounds,
  setUnitQuad,
  writeDirty4,
} from './geometryUtils.js'

export const GLYPH_RECTS_KEY = 'ultraGlyphRects'
export function glyphRectTable(geometry: InstancedBufferGeometry): ArrayLike<number> {
  return (
    (geometry.userData[GLYPH_RECTS_KEY] as Float32Array | undefined) ??
    geometry.getAttribute('sdfRect').array
  )
}

/** Decoration quads share their source glyph's motion center, index, and clip. */
export class TextDecorationMaterial extends GlyphTextMaterial {
  /**
   * Keeps beauty alpha-blended draws discard-free on TBDR GPUs (`insideClip` gates `colorNode.a`
   * to 0), while depth-writing, wireframe, opaque, and shadow passes retain `maskNode` discard.
   */
  override setupDiffuseColor(builder: NodeBuilder): void {
    const mat = builder.material as {
      depthWrite?: boolean
      wireframe?: boolean
      transparent?: boolean
      isShadowPassMaterial?: boolean
    }
    const dropMask =
      mat.transparent !== false &&
      !mat.depthWrite &&
      !mat.wireframe &&
      !mat.isShadowPassMaterial &&
      this.maskNode !== this.maskShadowNode
    const savedMask = dropMask ? this.maskNode : null
    const savedColor = dropMask ? this.colorNode : null
    if (dropMask) {
      this.maskNode = null
      if (savedColor) {
        const color = savedColor as Node<'vec4'>
        this.colorNode = vec4(
          color.rgb,
          this.insideClip.select(color.a, 0).context({ uniformFlow: true }),
        )
      }
    }
    try {
      super.setupDiffuseColor(builder)
    } finally {
      if (dropMask) {
        this.maskNode = savedMask
        this.colorNode = savedColor
      }
    }
  }

  constructor(options: GlyphTextMaterialOptions) {
    super(
      options,
      (quad, rect, position, _depth, scale) => {
        const decoration = attribute<'vec4'>('decorationRect', 'vec4')
        if (options.motion === false) return mix(decoration.xy, decoration.zw, quad)
        const delta = mix(decoration.xy.sub(rect.xy), decoration.zw.sub(rect.zw), quad)
        return position.add(delta.mul(scale))
      },
      attribute<'float'>('decorationIndex', 'float'),
    )
    this.name = 'ultra-text solid text decorations'
    this.applyCoverage(float(1), float(1), float(0.5))
  }
}

interface DecorationBatch {
  readonly count: number
  readonly hasMotion: boolean
  /** Missing atlas slots, needed to reproduce drawable indices when packing. */
  readonly missing: Uint8Array | undefined
}

function visible(decoration: TextDecorationLayout): boolean {
  return !(decoration.thickness <= 0 || decoration.color[3] <= 0)
}

function measureDecorations(
  snapshot: DomLayoutSnapshot,
  drawable: (key: string) => boolean,
): DecorationBatch {
  let count = 0
  let hasMotion = false
  let missing: Uint8Array | undefined
  if (!hasDecorations(snapshot)) return { count, hasMotion, missing }
  const glyphs = snapshot.glyphs
  for (let i = 0; i < glyphs.length; i++) {
    const glyph = glyphs[i]!
    if (!drawable(glyph.glyphKey)) {
      missing ??= new Uint8Array(glyphs.length)
      missing[i] = 1
      continue
    }
    if (!glyph.decorations) continue
    for (const decoration of glyph.decorations) {
      if (!visible(decoration)) continue
      count++
      if (glyph.motionOrigin) hasMotion = true
    }
  }
  return { count, hasMotion, missing }
}

const DECORATION_ATTRS = [
  'sdfRect',
  'decorationRect',
  'decorationIndex',
  'sdfColor',
  'sdfClip',
  'sdfMeta',
] as const

function decorationAttributesMatch(
  geometry: InstancedBufferGeometry,
  batch: DecorationBatch,
): boolean {
  const count = geometry.instanceCount
  if (!count || batch.count !== count) return false
  if (
    DECORATION_ATTRS.some(
      (name) => (geometry.getAttribute(name) as { count: number } | undefined)?.count !== count,
    )
  )
    return false
  const run = geometry.getAttribute('sdfRunMotion') as { count: number } | undefined
  return batch.hasMotion ? run?.count === count : !run
}

const decorationDirtyBounds = new Int32Array(14)

function markDirty(dirty: Int32Array, slot: number, offset: number, count: number): void {
  if (dirty[slot + 1]! < 0) dirty[slot] = offset
  dirty[slot + 1] = offset + count
}

function writeDecorationBatch(
  snapshot: DomLayoutSnapshot,
  missing: Uint8Array | undefined,
  sourceRects: ArrayLike<number>,
  rects: Float32Array,
  strokes: Float32Array,
  indices: Float32Array,
  colors: Uint8Array,
  clips: Float32Array,
  metadata: Float32Array,
  runMotion: Float32Array | null,
  dirty: Int32Array | null,
): [number, number] {
  if (dirty) {
    for (let i = 0; i < dirty.length; i += 2) {
      dirty[i] = 0
      dirty[i + 1] = -1
    }
  }
  let minZ = 0
  let maxZ = 0
  const glyphs = snapshot.glyphs
  let sourceIndex = 0
  let motionIndex = -1
  let previousGroup: number | undefined
  let index = 0
  for (let i = 0; i < glyphs.length; i++) {
    const glyph = glyphs[i]!
    if (missing?.[i]) continue
    const srcOffset = sourceIndex++ * 4
    if (glyph.shapeGroup === undefined || glyph.shapeGroup !== previousGroup) motionIndex++
    previousGroup = glyph.shapeGroup
    if (!glyph.decorations || glyph.decorations.length === 0) continue
    const next = glyphs[i + 1]
    const nextSameLine = next?.block === glyph.block && next.lineBottom === glyph.lineBottom
    const nextDecs = nextSameLine ? next.decorations : undefined
    const nextOriginX = nextSameLine ? next.originX : 0
    const defaultRight = glyph.originX + (glyph.decorationWidth ?? Math.abs(glyph.advance))
    const clip = glyph.clip
    const seq = glyph.sequence
    const z = glyph.z
    const origin = glyph.motionOrigin
    const motionId = origin?.[2] ?? motionIndex

    for (const decoration of glyph.decorations) {
      if (!visible(decoration)) continue
      let right = defaultRight
      if (nextDecs) {
        for (const candidate of nextDecs) {
          if (sameDecoration(decoration, candidate)) {
            if (nextOriginX > right) right = nextOriginX
            break
          }
        }
      }
      const y = glyph.lineBottom + decoration.offset
      const offset = index * 4
      const color = decoration.color
      if (dirty) {
        writeDirty4(
          rects,
          offset,
          Math.fround(sourceRects[srcOffset] ?? 0),
          Math.fround(sourceRects[srcOffset + 1] ?? 0),
          Math.fround(sourceRects[srcOffset + 2] ?? 0),
          Math.fround(sourceRects[srcOffset + 3] ?? 0),
          dirty,
          0,
        )
        writeDirty4(
          strokes,
          offset,
          Math.fround(glyph.originX),
          Math.fround(y - decoration.thickness / 2),
          Math.fround(right),
          Math.fround(y + decoration.thickness / 2),
          dirty,
          2,
        )
        const idxVal = Math.fround(motionId)
        if (indices[index] !== idxVal) {
          indices[index] = idxVal
          markDirty(dirty, 4, index, 1)
        }
        writeDirty4(
          colors,
          offset,
          byte(color[0]),
          byte(color[1]),
          byte(color[2]),
          byte(color[3]),
          dirty,
          6,
        )
        writeDirty4(
          clips,
          offset,
          Math.fround(clip[0]),
          Math.fround(clip[1]),
          Math.fround(clip[2]),
          Math.fround(clip[3]),
          dirty,
          8,
        )
        const mOff = index * 2
        const m0 = Math.fround(seq)
        const m1 = Math.fround(z)
        if (metadata[mOff] !== m0 || metadata[mOff + 1] !== m1) {
          metadata[mOff] = m0
          metadata[mOff + 1] = m1
          markDirty(dirty, 10, mOff, 2)
        }
        if (runMotion) {
          const rOff = index * 3
          const o0 = Math.fround(origin?.[0] ?? 0)
          const o1 = Math.fround(origin?.[1] ?? 0)
          const o2 = Math.fround(origin?.[2] ?? 0)
          if (runMotion[rOff] !== o0 || runMotion[rOff + 1] !== o1 || runMotion[rOff + 2] !== o2) {
            runMotion[rOff] = o0
            runMotion[rOff + 1] = o1
            runMotion[rOff + 2] = o2
            markDirty(dirty, 12, rOff, 3)
          }
        }
      } else {
        rects[offset] = sourceRects[srcOffset] ?? 0
        rects[offset + 1] = sourceRects[srcOffset + 1] ?? 0
        rects[offset + 2] = sourceRects[srcOffset + 2] ?? 0
        rects[offset + 3] = sourceRects[srcOffset + 3] ?? 0
        colors[offset] = byte(color[0])
        colors[offset + 1] = byte(color[1])
        colors[offset + 2] = byte(color[2])
        colors[offset + 3] = byte(color[3])
        strokes[offset] = glyph.originX
        strokes[offset + 1] = y - decoration.thickness / 2
        strokes[offset + 2] = right
        strokes[offset + 3] = y + decoration.thickness / 2
        clips[offset] = clip[0]
        clips[offset + 1] = clip[1]
        clips[offset + 2] = clip[2]
        clips[offset + 3] = clip[3]
        indices[index] = motionId
        metadata[index * 2] = seq
        metadata[index * 2 + 1] = z
        if (runMotion) {
          const mOffset = index * 3
          runMotion[mOffset] = origin?.[0] ?? 0
          runMotion[mOffset + 1] = origin?.[1] ?? 0
          runMotion[mOffset + 2] = origin?.[2] ?? 0
        }
      }
      if (z < minZ) minZ = z
      if (z > maxZ) maxZ = z
      index++
    }
  }
  return [minZ, maxZ]
}

/**
 * True when an existing decoration batch can reuse its instance buffers.
 * A null geometry matches only an empty decoration list.
 */
export function canUpdateDecorationGeometry(
  geometry: InstancedBufferGeometry | null,
  snapshot: DomLayoutSnapshot,
  drawable: (key: string) => boolean,
): boolean {
  const batch = measureDecorations(snapshot, drawable)
  return geometry ? decorationAttributesMatch(geometry, batch) : !batch.count
}

/** Rewrites a same-count decoration batch from the current glyph rects. */
export function updateDecorationGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  textGeometry: InstancedBufferGeometry,
  drawable: (key: string) => boolean,
  motionPadding: number,
): boolean {
  const batch = measureDecorations(snapshot, drawable)
  if (!decorationAttributesMatch(geometry, batch)) return false
  const rectAttr = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
  const strokeAttr = geometry.getAttribute('decorationRect') as InstancedBufferAttribute
  const indexAttr = geometry.getAttribute('decorationIndex') as InstancedBufferAttribute
  const colorAttr = geometry.getAttribute('sdfColor') as InstancedBufferAttribute
  const clipAttr = geometry.getAttribute('sdfClip') as InstancedBufferAttribute
  const metaAttr = geometry.getAttribute('sdfMeta') as InstancedBufferAttribute
  const runAttr = geometry.getAttribute('sdfRunMotion') as InstancedBufferAttribute | undefined
  const [minZ, maxZ] = writeDecorationBatch(
    snapshot,
    batch.missing,
    glyphRectTable(textGeometry),
    rectAttr.array as Float32Array,
    strokeAttr.array as Float32Array,
    indexAttr.array as Float32Array,
    colorAttr.array as Uint8Array,
    clipAttr.array as Float32Array,
    metaAttr.array as Float32Array,
    runAttr ? (runAttr.array as Float32Array) : null,
    decorationDirtyBounds,
  )
  flushAttributeUpdate(rectAttr, decorationDirtyBounds[0]!, decorationDirtyBounds[1]!)
  flushAttributeUpdate(strokeAttr, decorationDirtyBounds[2]!, decorationDirtyBounds[3]!)
  flushAttributeUpdate(indexAttr, decorationDirtyBounds[4]!, decorationDirtyBounds[5]!)
  flushAttributeUpdate(colorAttr, decorationDirtyBounds[6]!, decorationDirtyBounds[7]!)
  flushAttributeUpdate(clipAttr, decorationDirtyBounds[8]!, decorationDirtyBounds[9]!)
  flushAttributeUpdate(metaAttr, decorationDirtyBounds[10]!, decorationDirtyBounds[11]!)
  if (runAttr) {
    flushAttributeUpdate(runAttr, decorationDirtyBounds[12]!, decorationDirtyBounds[13]!)
  }
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return true
}

export function createDecorationGeometry(
  snapshot: DomLayoutSnapshot,
  textGeometry: InstancedBufferGeometry,
  drawable: (key: string) => boolean,
  motionPadding: number,
): InstancedBufferGeometry | null {
  const batch = measureDecorations(snapshot, drawable)
  const count = batch.count
  if (!count) return null
  const rects = new Float32Array(count * 4)
  const strokes = new Float32Array(count * 4)
  const indices = new Float32Array(count)
  const colors = new Uint8Array(count * 4)
  const clips = new Float32Array(count * 4)
  const metadata = new Float32Array(count * 2)
  const runMotion = batch.hasMotion ? new Float32Array(count * 3) : null
  const [minZ, maxZ] = writeDecorationBatch(
    snapshot,
    batch.missing,
    glyphRectTable(textGeometry),
    rects,
    strokes,
    indices,
    colors,
    clips,
    metadata,
    runMotion,
    null,
  )
  const geometry = new InstancedBufferGeometry()
  geometry.name = 'ultra-text instanced solid text decorations'
  setUnitQuad(geometry)
  const attr = (name: string, a: Float32Array | Uint8Array, n: number, norm = false): void => {
    geometry.setAttribute(name, new InstancedBufferAttribute(a, n, norm))
  }
  attr('sdfRect', rects, 4)
  attr('decorationRect', strokes, 4)
  attr('decorationIndex', indices, 1)
  attr('sdfColor', colors, 4, true)
  attr('sdfClip', clips, 4)
  attr('sdfMeta', metadata, 2)
  if (runMotion) attr('sdfRunMotion', runMotion, 3)
  geometry.instanceCount = count
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return geometry
}
