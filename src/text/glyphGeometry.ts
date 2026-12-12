import {
  Box3,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Sphere,
  StorageBufferAttribute,
} from 'three/webgpu'
import type { LeftWrap } from './directReflow.js'
import { atlasRootOf } from '../dom/markup.js'
import {
  attrOf,
  byte,
  constantDepth,
  flushAttributeUpdate,
  instanceAttribute,
  isDomSnapshot,
  isUnclippedSnapshot,
  metaSize,
  needsRunMotion,
  setBounds,
  setUnitQuad,
  UNIFORM_DEPTH,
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

interface PackedSlot {
  readonly x0: number
  readonly y0: number
  readonly x1: number
  readonly y1: number
  readonly d: number
  readonly u0: number
  readonly u1: number
  readonly t0: number
  readonly t1: number
}

const IS_LITTLE_ENDIAN = /* @__PURE__ */ (() =>
  new Uint8Array(new Uint16Array([1]).buffer)[0] === 1)()

const canFastPack = (u: Uint16Array, t: Uint16Array, c: Uint8Array): boolean =>
  IS_LITTLE_ENDIAN && ((u.byteOffset | t.byteOffset | c.byteOffset) & 3) === 0

const isUnitId = (t: Float32Array, at: number): boolean =>
  t[at + 3] === 1 && t[at + 4] === 0 && t[at + 5] === 0 && t[at + 6] === 0 && t[at + 7] === 1

const badAttr = (a: InstancedBufferAttribute | undefined, size: number, cap: number): boolean =>
  a !== undefined && (a.itemSize !== size || a.count !== cap)

interface ReflowGeomCache {
  lw?: {
    readonly snapshot: DomLayoutSnapshot
    readonly rect: InstancedBufferAttribute
    readonly array: Float32Array
    readonly version: number
    readonly metaVersion: number
    readonly clipVersion: number
    readonly result: LeftWrap
  }
  readonly gl: readonly GlyphLayout[]
  readonly rq: DomLayoutSnapshot['requests']
  readonly bk: DomLayoutSnapshot['blocks']
  readonly ar: ReadonlyMap<string, unknown>
  readonly bs: number
  readonly ic: number
  readonly hc: boolean
  readonly mi: number
  readonly rm: boolean
  readonly cz: number | null
  readonly of: Float64Array
  readonly ox: Float64Array
  readonly z0: number
  readonly z1: number
}

const reflowGeomCache = new WeakMap<InstancedBufferGeometry, ReflowGeomCache>()

const clamp16 = (v: number): number => Math.min(65535, Math.max(0, v))

const packedSlotCache = new WeakMap<GlyphSlot, PackedSlot>()

function packSlot(slot: GlyphSlot): PackedSlot {
  let packed = packedSlotCache.get(slot)
  if (!packed) {
    const pu0 = (slot.u0 * 65535 + 0.5) | 0
    const pv1 = (slot.v1 * 65535 + 0.5) | 0
    const pu1 = (slot.u1 * 65535 + 0.5) | 0
    const pv0 = (slot.v0 * 65535 + 0.5) | 0
    const s = slot.support
    const pt0 = s ? clamp16(Math.floor(s.u0 * 65535)) : pu0
    const pt1 = s ? clamp16(Math.ceil(s.v1 * 65535)) : pv1
    const pt2 = s ? clamp16(Math.ceil(s.u1 * 65535)) : pu1
    const pt3 = s ? clamp16(Math.floor(s.v0 * 65535)) : pv0
    packed = {
      x0: slot.planeX0,
      y0: slot.planeY0,
      x1: slot.planeX1,
      y1: slot.planeY1,
      d: slot.descent,
      u0: (pu0 | (pv1 << 16)) >>> 0,
      u1: (pu1 | (pv0 << 16)) >>> 0,
      t0: (pt0 | (pt1 << 16)) >>> 0,
      t1: (pt2 | (pt3 << 16)) >>> 0,
    }
    packedSlotCache.set(slot, packed)
  }
  return packed
}

const batchSummary: [number, number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0, 0]
const headroomGeometries = /* @__PURE__ */ new WeakMap<InstancedBufferGeometry, true>()

const dirtyBounds = /* @__PURE__ */ new Int32Array(14)
let dirtyAttrs: (InstancedBufferAttribute | undefined)[] | undefined

function markDirty(dirty: Int32Array, slot: number, o: number, len: number): void {
  const end = dirty[slot + 1]!
  if (end < 0) {
    dirty[slot] = o
    dirty[slot + 1] = o + len
    return
  }
  const attr = dirtyAttrs?.[slot >> 1]
  if (attr && o - end > (attr.array instanceof Uint8Array ? 1024 : 256)) {
    flushAttributeUpdate(attr, dirty[slot]!, end)
    dirty[slot] = o
  }
  dirty[slot + 1] = o + len
}

function flushDirty(): void {
  for (let i = 0; i < dirtyAttrs!.length; i++) {
    flushAttributeUpdate(dirtyAttrs![i], dirtyBounds[i * 2]!, dirtyBounds[i * 2 + 1]!)
  }
  dirtyAttrs = undefined
}

function minRetainedCount(geometry: InstancedBufferGeometry, capacity: number): number {
  return headroomGeometries.has(geometry)
    ? capacity <= 128
      ? 0
      : capacity >> 1
    : capacity - (capacity >> 2)
}

type DepthGeometry = InstancedBufferGeometry & {
  [UNIFORM_DEPTH]?: number
}

export interface GlyphGeometryOptions {
  /**
   * Omit `sdfClip` when every drawn glyph rect lies inside its clip box.
   * Defaults to `false` on `createGlyphGeometry` and `motionPadding === 0` on
   * `createBatchedGlyphGeometry`.
   */
  readonly omitUnclipped?: boolean
  /**
   * Omit `sdfMeta` when `!sizeSwitched` and every drawn glyph shares a constant `z`.
   * Defaults to `false` on `createGlyphGeometry` and `motionPadding === 0` on
   * `createBatchedGlyphGeometry`.
   */
  readonly omitZeroMeta?: boolean
  /** @internal Caller-provided uniform `z` (when known) to skip a `constantDepth` scan. */
  readonly constZ?: number | null
  /**
   * Allocate and update `sdfTrim` alongside `sdfRunMotion` (7 vertex buffers unclipped,
   * 8 clipped). Defaults to `false`.
   */
  readonly allowTrimWithRunMotion?: boolean
  /** @internal Optional headroom capacity for growing text buffers without reallocation. */
  readonly capacity?: number
  /** @internal Allocates growth headroom (`max(total + 32, ceil(total * 1.25))`). */
  readonly headroom?: boolean
}

function isGlyphOutsideClip(
  glyph: GlyphLayout,
  slot: GlyphSlot,
  invBakeSize: number,
  shaped: boolean,
): boolean {
  const scale = glyph.fontSize * invBakeSize
  const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
  const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
  const ox = glyph.originX
  const clip = glyph.clip
  return (
    ox + slot.planeX0 * scaleX < clip[0] ||
    baseline + slot.planeY0 * scale < clip[1] ||
    ox + slot.planeX1 * scaleX > clip[2] ||
    baseline + slot.planeY1 * scale > clip[3]
  )
}

function hasClippedGlyph(snapshot: DomLayoutSnapshot, atlas: SdfAtlas): boolean {
  if (isUnclippedSnapshot(snapshot)) return false
  const glyphs = snapshot.glyphs
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  for (let i = 0, total = glyphs.length; i < total; i++) {
    const glyph = glyphs[i]!
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (slot && isGlyphOutsideClip(glyph, slot, invBakeSize, shaped)) return true
  }
  return false
}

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
    markDirty(dirty, slot, o, 4)
  }
}

function writeFastPackedGlyphs(
  snapshots: readonly DomLayoutSnapshot[],
  atlas: SdfAtlas,
  rects: Float32Array,
  uvRects: Uint16Array,
  trims: Uint16Array,
  colors: Uint8Array,
  groupIndices: Uint32Array | null = null,
  ranges: Int32Array | null = null,
  boxes: Float32Array | null = null,
  base = 0,
  startOrdinal = 0,
  endOrdinal = -1,
  limit = Infinity,
): boolean {
  const atlasGlyphs = atlas.glyphs
  const invBakeSize = 1 / atlas.bakeSize
  const uv32 = new Uint32Array(uvRects.buffer, uvRects.byteOffset, uvRects.byteLength >>> 2)
  const tr32 = new Uint32Array(trims.buffer, trims.byteOffset, trims.byteLength >>> 2)
  const col32 = new Uint32Array(colors.buffer, colors.byteOffset, colors.byteLength >>> 2)
  const sLen = snapshots.length
  const slotCache =
    sLen > 1 ||
    (sLen === 1 && (endOrdinal >= 0 ? endOrdinal - startOrdinal : snapshots[0]!.glyphs.length) > 24)
      ? new Map<string, PackedSlot | null>()
      : null
  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let firstZ = 0
  let varyZ = 0
  let sawClipped = 0
  let prevKey: string | undefined
  let slot: PackedSlot | null = null
  let prevColor: GlyphLayout['color'] | undefined
  let c32 = 0
  for (let s = 0; s < sLen; s++) {
    const snapshot = snapshots[s]!
    const glyphs = snapshot.glyphs
    const trustUnclipped = isUnclippedSnapshot(snapshot)
    const from = endOrdinal >= 0 ? startOrdinal : 0
    const to = endOrdinal >= 0 ? endOrdinal : glyphs.length
    const snapStart = base + count
    let snapMinZ = 0
    let snapMaxZ = 0
    for (let ordinal = from; ordinal < to; ordinal++) {
      const glyph = glyphs[ordinal]!
      const gKey = glyph.glyphKey
      if (gKey !== prevKey) {
        prevKey = gKey
        const hit = slotCache?.get(gKey)
        if (hit !== undefined) {
          slot = hit
        } else {
          const raw = atlasGlyphs.get(gKey)
          slot = raw ? packSlot(raw) : null
          slotCache?.set(gKey, slot)
        }
      }
      if (!slot) continue
      if (count >= limit) return false
      const idx = base + count++
      const offset = idx << 2
      const scale = glyph.fontSize * invBakeSize
      const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.d * scale)
      const ox = glyph.originX
      const r0 = ox + slot.x0 * scale
      const r1 = baseline + slot.y0 * scale
      const r2 = ox + slot.x1 * scale
      const r3 = baseline + slot.y1 * scale
      rects[offset] = r0
      rects[offset + 1] = r1
      rects[offset + 2] = r2
      rects[offset + 3] = r3
      if (!trustUnclipped) {
        const clip = glyph.clip
        if (r0 < clip[0] || r1 < clip[1] || r2 > clip[2] || r3 > clip[3]) sawClipped = 1
      }
      const color = glyph.color
      if (color !== prevColor) {
        prevColor = color
        c32 =
          (byte(color[0]) |
            (byte(color[1]) << 8) |
            (byte(color[2]) << 16) |
            (byte(color[3]) << 24)) >>>
          0
      }
      const i2 = idx << 1
      uv32[i2] = slot.u0
      uv32[i2 + 1] = slot.u1
      tr32[i2] = slot.t0
      tr32[i2 + 1] = slot.t1
      col32[idx] = c32
      if (groupIndices) groupIndices[idx] = s
      const seq = glyph.sequence
      const z = glyph.z
      if (seq > maxSequence) maxSequence = seq
      if (z !== firstZ) {
        if (count === 1) firstZ = z
        else varyZ = 1
        if (z < minZ) minZ = z
        if (z > maxZ) maxZ = z
      }
      if (boxes && z !== 0) {
        if (z < snapMinZ) snapMinZ = z
        if (z > snapMaxZ) snapMaxZ = z
      }
    }
    if (ranges) {
      ranges[s * 2] = snapStart
      ranges[s * 2 + 1] = base + count
    }
    if (boxes) {
      const b = s * 4
      boxes[b] = snapshot.width
      boxes[b + 1] = snapshot.height
      boxes[b + 2] = snapMinZ
      boxes[b + 3] = snapMaxZ
    }
  }
  batchSummary[0] = count
  batchSummary[1] = maxSequence
  batchSummary[2] = minZ
  batchSummary[3] = maxZ
  batchSummary[4] = sawClipped
  batchSummary[5] = firstZ
  batchSummary[6] = varyZ
  return true
}

function writeClipAndMeta(
  snapshots: readonly DomLayoutSnapshot[],
  atlas: SdfAtlas,
  clips: Float32Array | null,
  metadata: Float32Array | null,
  metaItemSize: number,
  limit: number,
): void {
  const atlasGlyphs = atlas.glyphs
  let written = 0
  let prevKey: string | undefined
  let prevHas = false
  for (const snapshot of snapshots) {
    const glyphs = snapshot.glyphs
    for (let i = 0, len = glyphs.length; i < len && written < limit; i++) {
      const glyph = glyphs[i]!
      const key = glyph.glyphKey
      const has = key === prevKey ? prevHas : ((prevKey = key), (prevHas = atlasGlyphs.has(key)))
      if (!has) continue
      if (clips) {
        const clip = glyph.clip
        const cOff = written * 4
        clips[cOff] = clip[0]
        clips[cOff + 1] = clip[1]
        clips[cOff + 2] = clip[2]
        clips[cOff + 3] = clip[3]
      }
      if (metadata) {
        const mOff = written * metaItemSize
        metadata[mOff] = glyph.sequence
        metadata[mOff + 1] = glyph.z
        if (metaItemSize === 3) metadata[mOff + 2] = glyph.switchEm ?? 0
      }
      written++
    }
  }
}

function writeGlyphBatch(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  rects: Float32Array,
  clips: Float32Array | null,
  metadata: Float32Array | null,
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
  startOrdinal = 0,
  endOrdinal = snapshot.glyphs.length,
): boolean {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const packUvs = uvRects !== undefined && colors !== undefined
  const hasTrims = trims !== null
  const hasClips = clips !== null
  const hasMeta = metadata !== null
  const trustUnclipped = isUnclippedSnapshot(snapshot)
  const groupMotion = !!runMotion && !motionOrdinals && needsRunMotion(snapshot)
  let groupRepeats = 0
  let previousGroup: number | undefined
  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let firstZ = 0
  let varyZ = 0
  let sawClipped = 0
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
  const dom = cache !== null && isDomSnapshot(snapshot)
  const root = dom ? atlasRootOf(atlasGlyphs) : null
  const flags =
    cache !== null
      ? (shaped ? 1 : 0) |
        (runMotion !== null ? 2 : 0) |
        (metaItemSize << 2) |
        (hasClips ? 0 : 16) |
        (hasMeta ? 0 : 32) |
        (hasTrims ? 64 : 0)
      : 0
  // A batch writes many snapshots into one geometry and keeps no per-snapshot skip cache.
  const prev = dirty && dom && base === startOrdinal ? prevBatchCache.get(cache) : undefined
  const limit = maxCount - base
  let canSkip = !!prev && prev[1] === root && prev[2] === atlas.bakeSize && prev[3] === flags
  const prevGlyphs = canSkip ? prev![0] : undefined

  if (
    !dirty &&
    !canSkip &&
    !groupMotion &&
    packUvs &&
    hasTrims &&
    !hasClips &&
    !hasMeta &&
    !shaped &&
    !runMotion &&
    canFastPack(uvRects, trims, colors)
  ) {
    if (
      !writeFastPackedGlyphs(
        [snapshot],
        atlas,
        rects,
        uvRects,
        trims,
        colors,
        null,
        null,
        null,
        base,
        startOrdinal,
        endOrdinal,
        limit,
      )
    ) {
      return false
    }
    if (cache !== null) {
      if (dom && batchSummary[0] === total) {
        prevBatchCache.set(cache, [glyphs, root!, atlas.bakeSize, flags])
      } else {
        prevBatchCache.delete(cache)
      }
    }
    return true
  } else {
    for (let ordinal = startOrdinal; ordinal < endOrdinal; ordinal++) {
      const glyph = glyphs[ordinal]!
      // The source ordinal includes missing atlas slots. Each consecutive shape group counts once.
      if (groupMotion) {
        const group = glyph.shapeGroup
        if (group !== undefined && group === previousGroup) groupRepeats++
        previousGroup = group
      }
      if (
        canSkip &&
        base + count === ordinal &&
        ordinal < prevGlyphs!.length &&
        glyph === prevGlyphs![ordinal]
      ) {
        if (count >= limit) return false
        count++
        if (startOrdinal === 0) {
          if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
          if (glyph.z < minZ) minZ = glyph.z
          if (glyph.z > maxZ) maxZ = glyph.z
        }
        continue
      }
      const gKey = glyph.glyphKey
      const slot =
        gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
      if (!slot) {
        canSkip = false
        continue
      }
      if (count >= limit) return false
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
      } else {
        rects[offset] = r0
        rects[offset + 1] = r1
        rects[offset + 2] = r2
        rects[offset + 3] = r3
      }
      const clip = glyph.clip
      if (hasClips) {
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
      } else if (
        !trustUnclipped &&
        (r0 < clip[0] || r1 < clip[1] || r2 > clip[2] || r3 > clip[3])
      ) {
        if (dirty) return false
        sawClipped = 1
      }

      const mOff = index * metaItemSize
      const seq = glyph.sequence
      const z = glyph.z
      if (packUvs) {
        if (slot !== prevUvSlot) {
          prevUvSlot = slot
          const packed = packSlot(slot)
          pu0 = packed.u0 & 0xffff
          pv1 = packed.u0 >>> 16
          pu1 = packed.u1 & 0xffff
          pv0 = packed.u1 >>> 16
          if (hasTrims) {
            pt0 = packed.t0 & 0xffff
            pt1 = packed.t0 >>> 16
            pt2 = packed.t1 & 0xffff
            pt3 = packed.t1 >>> 16
          }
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
        }
      }
      if (hasMeta) {
        if (!dirty) {
          metadata[mOff] = seq
          if (packUvs) {
            metadata[mOff + 1] = z
            if (metaItemSize === 3) metadata[mOff + 2] = glyph.switchEm ?? 0
          }
        } else {
          const m0 = Math.fround(seq)
          const m1 = packUvs ? Math.fround(z) : 0
          const m2 = packUvs && metaItemSize === 3 ? Math.fround(glyph.switchEm ?? 0) : 0
          if (
            metadata[mOff] !== m0 ||
            (packUvs &&
              (metadata[mOff + 1] !== m1 || (metaItemSize === 3 && metadata[mOff + 2] !== m2)))
          ) {
            metadata[mOff] = m0
            if (packUvs) {
              metadata[mOff + 1] = m1
              if (metaItemSize === 3) metadata[mOff + 2] = m2
            }
            markDirty(dirty, 4, mOff, packUvs ? metaItemSize : 1)
          }
        }
      }

      if (runMotion) {
        const rOff = index * 3
        const origin = glyph.motionOrigin
        const motionIndex = origin?.[2] ?? motionOrdinals?.[ordinal] ?? ordinal - groupRepeats
        const x = origin ? origin[0] : (r0 + r2) * 0.5
        const y = origin ? origin[1] : (r1 + r3) * 0.5
        if (!dirty) {
          runMotion[rOff] = x
          runMotion[rOff + 1] = y
          runMotion[rOff + 2] = motionIndex
        } else {
          const fx = Math.fround(x)
          const fy = Math.fround(y)
          const fz = Math.fround(motionIndex)
          if (runMotion[rOff] !== fx || runMotion[rOff + 1] !== fy || runMotion[rOff + 2] !== fz) {
            runMotion[rOff] = fx
            runMotion[rOff + 1] = fy
            runMotion[rOff + 2] = fz
            markDirty(dirty, 12, rOff, 3)
          }
        }
      }
      if (seq > maxSequence) maxSequence = seq
      if (z !== firstZ) {
        if (count === 1) firstZ = z
        else varyZ = 1
        if (z < minZ) minZ = z
        if (z > maxZ) maxZ = z
      }
    }
  }
  batchSummary[0] = count
  batchSummary[1] = maxSequence
  batchSummary[2] = minZ
  batchSummary[3] = maxZ
  batchSummary[4] = sawClipped
  batchSummary[5] = firstZ
  batchSummary[6] = varyZ
  if (cache !== null && startOrdinal === 0 && endOrdinal === total) {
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

function allocateGlyphArrays(
  capacity: number,
  omitClip: boolean,
  metadataSize: number | null,
  hasRunMotion: boolean,
  allowTrimWithRunMotion = false,
) {
  const runMotion = hasRunMotion ? new Float32Array(capacity * 3) : null
  return {
    rects: new Float32Array(capacity * 4),
    uvRects: new Uint16Array(capacity * 4),
    clips: omitClip ? null : new Float32Array(capacity * 4),
    colors: new Uint8Array(capacity * 4),
    metadata: metadataSize !== null ? new Float32Array(capacity * metadataSize) : null,
    runMotion,
    trims: runMotion && !allowTrimWithRunMotion ? null : new Uint16Array(capacity * 4),
  }
}

function finishGlyphAttributes(
  geometry: InstancedBufferGeometry,
  snapshots: readonly DomLayoutSnapshot[],
  atlas: SdfAtlas,
  count: number,
  capacity: number,
  rects: Float32Array,
  uvRects: Uint16Array,
  clips: Float32Array | null,
  sawClipped: boolean | number,
  colors: Uint8Array,
  metadata: Float32Array | null,
  meta: number,
  constZ: number | null,
  runMotion: Float32Array | null,
  trims: Uint16Array | null,
  keepCapacity = false,
): void {
  const attrCount = keepCapacity ? capacity : count
  let resolvedClips = clips
  let resolvedMeta = metadata
  const needClips = !resolvedClips && Boolean(sawClipped)
  const needMeta = !resolvedMeta && constZ === null
  if (needClips || needMeta) {
    if (needClips) resolvedClips = new Float32Array(attrCount * 4)
    if (needMeta) resolvedMeta = new Float32Array(attrCount * meta)
    writeClipAndMeta(
      snapshots,
      atlas,
      needClips ? resolvedClips : null,
      needMeta ? resolvedMeta : null,
      meta,
      count,
    )
    prevBatchCache.delete(geometry)
  }
  setUnitQuad(geometry)
  setInstancedAttr(geometry, 'sdfRect', rects, attrCount, capacity, 4, false)
  setInstancedAttr(geometry, 'sdfUvRect', uvRects, attrCount, capacity, 4, true)
  if (resolvedClips) {
    setInstancedAttr(
      geometry,
      'sdfClip',
      resolvedClips,
      attrCount,
      clips || keepCapacity ? capacity : count,
      4,
      false,
    )
  }
  setInstancedAttr(geometry, 'sdfColor', colors, attrCount, capacity, 4, true)
  if (resolvedMeta) {
    setInstancedAttr(
      geometry,
      'sdfMeta',
      resolvedMeta,
      attrCount,
      metadata || keepCapacity ? capacity : count,
      meta,
      false,
    )
  } else {
    ;(geometry as DepthGeometry)[UNIFORM_DEPTH] = constZ!
  }
  if (runMotion)
    setInstancedAttr(geometry, 'sdfRunMotion', runMotion, attrCount, capacity, 3, false)
  if (trims) setInstancedAttr(geometry, 'sdfTrim', trims, attrCount, capacity, 4, true)
  geometry.instanceCount = count
}

export function createGlyphGeometry(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  options?: GlyphGeometryOptions,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  const hasRunMotion = needsRunMotion(snapshot) || !!motionOrdinals
  const total = snapshot.glyphs.length
  const c = options?.headroom ? Math.max(total + 32, Math.ceil(total * 1.25)) : options?.capacity
  const cap = c && c > total ? c : total
  const keepCapacity = cap > total
  const meta = metaSize(snapshot)
  const wantOmitMeta = options?.omitZeroMeta === true && meta === 2
  const knownConstZ = wantOmitMeta ? options.constZ : null
  const omitMeta = wantOmitMeta && knownConstZ !== null
  const { rects, uvRects, clips, colors, metadata, runMotion, trims } = allocateGlyphArrays(
    cap,
    options?.omitUnclipped === true,
    omitMeta ? null : meta,
    hasRunMotion,
    options?.allowTrimWithRunMotion === true,
  )
  const geometry = new InstancedBufferGeometry()
  if (keepCapacity) headroomGeometries.set(geometry, true)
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
  const constZ = omitMeta ? (knownConstZ ?? (batchSummary[6] ? null : batchSummary[5])) : null
  geometry.name = 'ultra-text instanced glyph quads'
  finishGlyphAttributes(
    geometry,
    [snapshot],
    atlas,
    batchSummary[0],
    cap,
    rects,
    uvRects,
    clips,
    batchSummary[4],
    colors,
    metadata,
    meta,
    constZ,
    runMotion,
    trims,
    keepCapacity,
  )
  setBounds(
    geometry,
    snapshot.width,
    snapshot.height,
    motionPadding,
    batchSummary[2],
    batchSummary[3],
  )
  return { geometry, maxSequence: batchSummary[1] }
}

/**
 * @internal Restores `sdfClip` and `sdfMeta` on an existing static glyph geometry before switching
 * to animated or fallback materials, preserving geometry identity without full reallocation.
 */
export function ensureGlyphMotionAttributes(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
): boolean {
  const needClip = !geometry.hasAttribute('sdfClip')
  const needMeta = !geometry.hasAttribute('sdfMeta')
  if (!needClip && !needMeta) return false
  const count = geometry.instanceCount
  const capacity = attrOf(geometry, 'sdfRect')?.count ?? count
  const metaItemSize = metaSize(snapshot)
  const clips = needClip ? new Float32Array(capacity * 4) : null
  const metadata = needMeta ? new Float32Array(capacity * metaItemSize) : null
  writeClipAndMeta([snapshot], atlas, clips, metadata, metaItemSize, count)
  if (clips) geometry.setAttribute('sdfClip', new InstancedBufferAttribute(clips, 4))
  if (metadata) {
    geometry.setAttribute('sdfMeta', new InstancedBufferAttribute(metadata, metaItemSize))
    Reflect.deleteProperty(geometry, UNIFORM_DEPTH)
  }
  prevBatchCache.delete(geometry)
  reflowGeomCache.delete(geometry)
  return true
}

function buildReflowGeomCache(
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  atlasRoot: ReadonlyMap<string, unknown>,
  instanceCount: number,
  hasClip: boolean,
  metaItemSize: number,
  constZ: number | null,
): ReflowGeomCache | undefined {
  const glyphs = snapshot.glyphs
  const offsets = new Float64Array(instanceCount * 4)
  const origX = new Float64Array(instanceCount)
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  let minZ = 0
  let maxZ = 0
  for (let i = 0; i < instanceCount; i++) {
    const glyph = glyphs[i]!
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) return undefined
    const scale = glyph.fontSize * invBakeSize
    const baseOff = glyph.baselineOffset ?? slot.descent * scale
    const off = i * 4
    origX[i] = glyph.originX
    offsets[off] = slot.planeX0 * scale
    offsets[off + 1] = slot.planeY0 * scale + baseOff
    offsets[off + 2] = slot.planeX1 * scale
    offsets[off + 3] = slot.planeY1 * scale + baseOff
    const z = glyph.z
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  return {
    gl: glyphs,
    rq: snapshot.requests,
    bk: snapshot.blocks,
    ar: atlasRoot,
    bs: atlas.bakeSize,
    ic: instanceCount,
    hc: hasClip,
    mi: metaItemSize,
    rm: false,
    cz: constZ,
    of: offsets,
    ox: origX,
    z0: minZ,
    z1: maxZ,
  }
}

function ensureReflowGeomCache(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  atlasRoot: ReadonlyMap<string, unknown>,
  instanceCount: number,
  hasClip: boolean,
  metaItemSize: number,
  nextZ: number | null | undefined,
  sameGlyphMetrics = false,
): ReflowGeomCache | undefined {
  let cached = reflowGeomCache.get(geometry)
  if (
    !cached ||
    (!sameGlyphMetrics && (cached.rq !== snapshot.requests || cached.bk !== snapshot.blocks)) ||
    cached.ar !== atlasRoot ||
    cached.bs !== atlas.bakeSize ||
    cached.ic !== instanceCount ||
    cached.hc !== hasClip ||
    cached.mi !== metaItemSize ||
    cached.rm ||
    (nextZ === undefined
      ? cached.gl !== snapshot.glyphs || cached.cz === null
      : cached.cz !== nextZ)
  ) {
    const resolvedZ = nextZ === undefined ? constantDepth(snapshot.glyphs) : nextZ
    if (nextZ === undefined && resolvedZ === null) return undefined
    cached = buildReflowGeomCache(
      snapshot,
      atlas,
      atlasRoot,
      instanceCount,
      hasClip,
      metaItemSize,
      resolvedZ,
    )
    if (cached) reflowGeomCache.set(geometry, cached)
    else reflowGeomCache.delete(geometry)
  }
  return cached
}

/** @internal */
export function getDirectReflowTarget(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
): {
  readonly rectAttribute: InstancedBufferAttribute & { array: Float32Array }
  readonly clipAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined
  readonly metaAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined
  readonly metaItemSize: number
  readonly cache: ReflowGeomCache
} | null {
  const glyphs = snapshot.glyphs
  const instanceCount = geometry.instanceCount
  if (
    instanceCount === 0 ||
    glyphs.length !== instanceCount ||
    snapshot.textShaping === 'browser' ||
    snapshot.snapGrid ||
    !isUnclippedSnapshot(snapshot)
  ) {
    return null
  }
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  if (rectAttribute?.itemSize !== 4 || rectAttribute.count < instanceCount) return null
  if (attrOf(geometry, 'sdfRunMotion')) return null
  const capacity = rectAttribute.count
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  if (clipAttribute && (clipAttribute.itemSize !== 4 || clipAttribute.count !== capacity))
    return null
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const metaItemSize = metaAttribute ? metaAttribute.itemSize : 0
  if (
    metaAttribute
      ? (metaItemSize !== 2 && metaItemSize !== 3) || metaAttribute.count !== capacity
      : metaSize(snapshot) !== 2
  ) {
    return null
  }
  const previous = reflowGeomCache.get(geometry)
  const nextZ = metaAttribute
    ? null
    : previous?.lw?.snapshot === snapshot
      ? previous.cz
      : constantDepth(glyphs)
  if (!metaAttribute && nextZ === null) return null
  const cached = ensureReflowGeomCache(
    geometry,
    snapshot,
    atlas,
    atlasRootOf(atlas.glyphs),
    instanceCount,
    !!clipAttribute,
    metaItemSize,
    nextZ,
  )
  return cached
    ? { rectAttribute, clipAttribute, metaAttribute, metaItemSize, cache: cached }
    : null
}

/** @internal */
export function finishDirectReflow(
  geometry: InstancedBufferGeometry,
  rectAttribute: InstancedBufferAttribute & { array: Float32Array },
  rStart: number,
  rEnd: number,
  constZ: number | null,
  width: number,
  height: number,
  motionPadding: number,
  minZ: number,
  maxZ: number,
  clipAttribute?: InstancedBufferAttribute & { array: Float32Array },
  cStart = 0,
  cEnd = -1,
  metaAttribute?: InstancedBufferAttribute & { array: Float32Array },
  mStart = 0,
  mEnd = -1,
): void {
  prevBatchCache.delete(geometry)
  if (constZ !== null) (geometry as DepthGeometry)[UNIFORM_DEPTH] = constZ
  flushAttributeUpdate(rectAttribute, rStart, rEnd)
  flushAttributeUpdate(clipAttribute, cStart, cEnd)
  flushAttributeUpdate(metaAttribute, mStart, mEnd)
  setBounds(geometry, width, height, motionPadding, minZ, maxZ)
}

export function updateGlyphGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  sameGlyphMetrics = false,
): number | null {
  const instanceCount = geometry.instanceCount
  const glyphs = snapshot.glyphs
  if (glyphs.length < instanceCount) return null
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  if (rectAttribute?.itemSize !== 4 || rectAttribute.count < instanceCount) {
    return null
  }
  const capacity = rectAttribute.count
  if (
    badAttr(clipAttribute, 4, capacity) ||
    (metaAttribute
      ? (metaAttribute.itemSize !== 2 && metaAttribute.itemSize !== 3) ||
        metaAttribute.count !== capacity
      : metaSize(snapshot) !== 2) ||
    badAttr(runAttribute, 3, capacity)
  ) {
    return null
  }
  const nextZ = metaAttribute ? null : constantDepth(glyphs)
  if (!metaAttribute && nextZ === null) return null
  if (!clipAttribute && hasClippedGlyph(snapshot, atlas)) return null

  if (
    glyphs.length === instanceCount &&
    (sameGlyphMetrics || !isDomSnapshot(snapshot)) &&
    snapshot.textShaping !== 'browser' &&
    !runAttribute &&
    !motionOrdinals
  ) {
    const metaItemSize = metaAttribute ? metaAttribute.itemSize : 0
    const cached = ensureReflowGeomCache(
      geometry,
      snapshot,
      atlas,
      atlasRootOf(atlas.glyphs),
      instanceCount,
      clipAttribute !== undefined,
      metaItemSize,
      nextZ,
      sameGlyphMetrics,
    )
    if (cached) {
      const offsets = cached.of
      const rects = rectAttribute.array
      const clips = clipAttribute ? clipAttribute.array : null
      const metadata = metaAttribute ? metaAttribute.array : null
      dirtyBounds[0] = dirtyBounds[2] = 0
      dirtyBounds[1] = dirtyBounds[3] = -1
      let mStart = 0
      let mEnd = -1
      let maxSequence = 0
      let prevClip: GlyphLayout['clip'] | undefined
      let fc0 = 0
      let fc1 = 0
      let fc2 = 0
      let fc3 = 0

      for (let i = 0; i < instanceCount; i++) {
        const glyph = glyphs[i]!
        const off = i * 4
        const ox = glyph.originX
        const lb = glyph.lineBottom
        writeDirty4(
          rects,
          off,
          Math.fround(ox + offsets[off]!),
          Math.fround(lb + offsets[off + 1]!),
          Math.fround(ox + offsets[off + 2]!),
          Math.fround(lb + offsets[off + 3]!),
          dirtyBounds,
          0,
        )
        if (clips) {
          const clip = glyph.clip
          if (clip !== prevClip) {
            prevClip = clip
            fc0 = Math.fround(clip[0])
            fc1 = Math.fround(clip[1])
            fc2 = Math.fround(clip[2])
            fc3 = Math.fround(clip[3])
          }
          writeDirty4(clips, off, fc0, fc1, fc2, fc3, dirtyBounds, 2)
        }
        const seq = glyph.sequence
        if (metadata) {
          const mOff = i * metaItemSize
          const m0 = Math.fround(seq)
          if (metadata[mOff] !== m0) {
            metadata[mOff] = m0
            if (mEnd < 0) mStart = mOff
            mEnd = mOff + 1
          }
        }
        if (seq > maxSequence) maxSequence = seq
      }
      finishDirectReflow(
        geometry,
        rectAttribute,
        dirtyBounds[0],
        dirtyBounds[1],
        metaAttribute ? null : nextZ,
        snapshot.width,
        snapshot.height,
        motionPadding,
        cached.z0,
        cached.z1,
        clipAttribute,
        dirtyBounds[2],
        dirtyBounds[3],
        metaAttribute,
        mStart,
        mEnd,
      )
      return maxSequence
    }
  }

  return commitGlyphUpdate(
    geometry,
    snapshot,
    atlas,
    motionPadding,
    motionOrdinals,
    rectAttribute,
    clipAttribute,
    metaAttribute,
    runAttribute,
    undefined,
    undefined,
    undefined,
    instanceCount,
    nextZ,
  )
}

function commitGlyphUpdate(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals: Float32Array | undefined,
  rectAttribute: InstancedBufferAttribute & { array: Float32Array },
  clipAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined,
  metaAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined,
  runAttribute: (InstancedBufferAttribute & { array: Float32Array }) | undefined,
  uvAttribute: (InstancedBufferAttribute & { array: Uint16Array }) | undefined,
  trimAttribute: (InstancedBufferAttribute & { array: Uint16Array }) | undefined,
  colorAttribute: (InstancedBufferAttribute & { array: Uint8Array }) | undefined,
  maxCount: number,
  nextZ: number | null,
  allowResize = false,
): number | null {
  reflowGeomCache.delete(geometry)
  dirtyAttrs = [
    rectAttribute,
    clipAttribute,
    metaAttribute,
    uvAttribute,
    colorAttribute,
    trimAttribute,
    runAttribute,
  ]
  dirtyBounds.fill(-1)
  const ok = writeGlyphBatch(
    snapshot,
    atlas,
    rectAttribute.array,
    clipAttribute ? clipAttribute.array : null,
    metaAttribute ? metaAttribute.array : null,
    metaAttribute ? metaAttribute.itemSize : 2,
    runAttribute ? runAttribute.array : null,
    motionOrdinals,
    uvAttribute?.array,
    trimAttribute ? trimAttribute.array : null,
    colorAttribute?.array,
    maxCount,
    dirtyBounds,
    geometry,
  )
  if (!ok || (!allowResize && batchSummary[0] !== maxCount)) {
    dirtyAttrs = undefined
    prevBatchCache.delete(geometry)
    reflowGeomCache.delete(geometry)
    return null
  }
  if (allowResize) geometry.instanceCount = batchSummary[0]
  if (!metaAttribute) (geometry as DepthGeometry)[UNIFORM_DEPTH] = nextZ!
  flushDirty()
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

/** @internal Localized edit descriptor for incremental glyph buffer updates. */
export interface IncrementalGlyphPatch {
  readonly snapshot: DomLayoutSnapshot
  readonly atlas: SdfAtlas
  readonly motionPadding: number
  readonly dirtyStart: number
  readonly dirtyOldEnd: number
  readonly dirtyNewEnd: number
  readonly dirtyRanges?: readonly number[] | undefined
  readonly prevCount: number
  readonly newCount: number
  readonly constZ?: number | null
  readonly maxSequence?: number
  readonly minZ?: number
  readonly maxZ?: number
  readonly colorOnly?: boolean
}

/**
 * @internal Updates only `[dirtyStart, dirtyNewEnd)` glyphs in place, shifting any unchanged
 * trailing instances via `TypedArray.prototype.copyWithin` when `dirtyNewEnd !== dirtyOldEnd`.
 * Returns the updated `maxSequence`, or `null` when the geometry must fall back to a full update
 * or reallocation (capacity exceeded, >25% shrink, missing atlas slot, run motion, or added clip/meta).
 */
export function updateIncrementalGlyphContent(
  geometry: InstancedBufferGeometry,
  patch: IncrementalGlyphPatch,
): number | null {
  const {
    snapshot,
    atlas,
    motionPadding,
    dirtyStart,
    dirtyOldEnd,
    dirtyNewEnd,
    prevCount,
    newCount,
  } = patch
  const glyphs = snapshot.glyphs
  const delta = dirtyNewEnd - dirtyOldEnd
  if (
    dirtyStart < 0 ||
    dirtyOldEnd < dirtyStart ||
    dirtyNewEnd < dirtyStart ||
    prevCount !== geometry.instanceCount ||
    dirtyOldEnd > prevCount ||
    newCount !== prevCount + delta ||
    glyphs.length !== newCount
  ) {
    return null
  }
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  if (rectAttribute?.itemSize !== 4) return null
  const capacity = rectAttribute.count
  const minCount = minRetainedCount(geometry, capacity)
  if (newCount > capacity || (newCount < prevCount && newCount < minCount)) return null

  const uvAttribute = attrOf<Uint16Array>(geometry, 'sdfUvRect')
  const colorAttribute = attrOf<Uint8Array>(geometry, 'sdfColor')
  if (
    uvAttribute?.itemSize !== 4 ||
    uvAttribute.count !== capacity ||
    colorAttribute?.itemSize !== 4 ||
    colorAttribute.count !== capacity
  ) {
    return null
  }
  const ranges = patch.dirtyRanges ?? [dirtyStart, dirtyNewEnd]
  if (patch.colorOnly && delta === 0) {
    const colors = colorAttribute.array
    dirtyBounds.fill(-1)
    dirtyAttrs = [colorAttribute]
    for (let j = 0; j < ranges.length; j += 2) {
      for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
        const c = glyphs[i]!.color
        writeDirty4(colors, i * 4, byte(c[0]), byte(c[1]), byte(c[2]), byte(c[3]), dirtyBounds, 0)
      }
    }
    flushDirty()
    const prev = prevBatchCache.get(geometry)
    if (prev && isDomSnapshot(snapshot)) {
      prevBatchCache.set(geometry, [glyphs, prev[1], prev[2], prev[3]])
    }
    return patch.maxSequence ?? 0
  }
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const runAttribute = attrOf<Float32Array>(geometry, 'sdfRunMotion')
  const trimAttribute = attrOf<Uint16Array>(geometry, 'sdfTrim')
  const expectedMeta = metaSize(snapshot)
  if (
    badAttr(clipAttribute, 4, capacity) ||
    (metaAttribute ? badAttr(metaAttribute, expectedMeta, capacity) : expectedMeta !== 2) ||
    runAttribute ||
    needsRunMotion(snapshot) ||
    badAttr(trimAttribute, 4, capacity)
  ) {
    return null
  }

  let nextZ: number | null = null
  if (!metaAttribute) {
    if (patch.constZ !== undefined) {
      if (patch.constZ === null) return null
      nextZ = patch.constZ
    } else if (newCount === 0) {
      nextZ = 0
    } else if (patch.dirtyRanges || dirtyStart > 0 || dirtyOldEnd < prevCount) {
      const prevZ = (geometry as DepthGeometry)[UNIFORM_DEPTH]
      if (prevZ === undefined) return null
      nextZ = prevZ
    } else {
      nextZ = glyphs[dirtyStart]!.z
    }
  }

  // Preflight all dirty ranges before mutating any buffers so fallback leaves geometry untouched.
  const atlasGlyphs = atlas.glyphs
  const trustUnclipped = !clipAttribute && isUnclippedSnapshot(snapshot)
  const checkClip = !clipAttribute && !trustUnclipped
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  for (let j = 0; j < ranges.length; j += 2) {
    for (let i = ranges[j]!; i < ranges[j + 1]!; i++) {
      const glyph = glyphs[i]!
      if (!metaAttribute && glyph.z !== nextZ) return null
      const gKey = glyph.glyphKey
      const slot =
        gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
      if (!slot) return null
      if (checkClip && isGlyphOutsideClip(glyph, slot, invBakeSize, shaped)) return null
    }
  }

  let maxSequence = patch.maxSequence ?? 0
  let minZ = patch.minZ ?? (metaAttribute ? 0 : nextZ!)
  let maxZ = patch.maxZ ?? (metaAttribute ? 0 : nextZ!)
  const needSeq = patch.maxSequence === undefined
  const needZ =
    metaAttribute !== undefined && (patch.minZ === undefined || patch.maxZ === undefined)
  if (needSeq || needZ) {
    for (let i = 0; i < newCount; i++) {
      const g = glyphs[i]!
      if (needSeq && g.sequence > maxSequence) maxSequence = g.sequence
      if (needZ) {
        if (g.z < minZ) minZ = g.z
        if (g.z > maxZ) maxZ = g.z
      }
    }
  }

  reflowGeomCache.delete(geometry)
  const rects = rectAttribute.array
  const uvRects = uvAttribute.array
  const colors = colorAttribute.array
  const clips = clipAttribute ? clipAttribute.array : null
  const metadata = metaAttribute ? metaAttribute.array : null
  const trims = trimAttribute ? trimAttribute.array : null

  if (delta !== 0) {
    if (dirtyOldEnd < prevCount) {
      for (const a of [rects, uvRects, colors, clips, trims]) {
        a?.copyWithin(dirtyNewEnd * 4, dirtyOldEnd * 4, prevCount * 4)
      }
      metadata?.copyWithin(
        dirtyNewEnd * expectedMeta,
        dirtyOldEnd * expectedMeta,
        prevCount * expectedMeta,
      )
    }
    writeGlyphBatch(
      snapshot,
      atlas,
      rects,
      clips,
      metadata,
      expectedMeta,
      null,
      undefined,
      uvRects,
      trims,
      colors,
      capacity,
      null,
      null,
      dirtyStart,
      dirtyStart,
      dirtyNewEnd,
    )
    geometry.instanceCount = newCount
    for (const a of [rectAttribute, clipAttribute, uvAttribute, colorAttribute, trimAttribute]) {
      flushAttributeUpdate(a, dirtyStart * 4, newCount * 4)
    }
    flushAttributeUpdate(metaAttribute, dirtyStart * expectedMeta, newCount * expectedMeta)
  } else {
    dirtyAttrs = [
      rectAttribute,
      clipAttribute,
      metaAttribute,
      uvAttribute,
      colorAttribute,
      trimAttribute,
    ]
    dirtyBounds.fill(-1)
    for (let j = 0; j < ranges.length; j += 2) {
      writeGlyphBatch(
        snapshot,
        atlas,
        rects,
        clips,
        metadata,
        expectedMeta,
        null,
        undefined,
        uvRects,
        trims,
        colors,
        capacity,
        dirtyBounds,
        geometry,
        ranges[j],
        ranges[j],
        ranges[j + 1],
      )
    }
    flushDirty()
  }

  if (!metaAttribute) (geometry as DepthGeometry)[UNIFORM_DEPTH] = nextZ!
  if (isDomSnapshot(snapshot)) {
    const flags =
      (shaped ? 1 : 0) |
      (expectedMeta << 2) |
      (clipAttribute ? 0 : 16) |
      (metaAttribute ? 0 : 32) |
      (trimAttribute ? 64 : 0)
    prevBatchCache.set(geometry, [glyphs, atlasRootOf(atlasGlyphs), atlas.bakeSize, flags])
  } else {
    prevBatchCache.delete(geometry)
  }

  const box = geometry.boundingBox
  if (
    !box ||
    !geometry.boundingSphere ||
    box.min.x !== -motionPadding ||
    box.min.y !== -motionPadding ||
    box.min.z !== minZ - motionPadding ||
    box.max.x !== snapshot.width + motionPadding ||
    box.max.y !== snapshot.height + motionPadding ||
    box.max.z !== maxZ + motionPadding
  ) {
    setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  }
  return maxSequence
}

function drawableGlyphCountFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  minCount: number,
  maxCount: number,
): boolean {
  let count = 0
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const atlasGlyphs = atlas.glyphs
  const prev = isDomSnapshot(snapshot) ? prevBatchCache.get(geometry) : undefined
  const prevGlyphs = prev?.[1] === atlasRootOf(atlasGlyphs) ? prev[0] : undefined
  const prevLen = prevGlyphs ? prevGlyphs.length : 0
  let prevKey: string | undefined
  let prevHas = false
  for (let i = 0; i < total; i++) {
    const glyph = glyphs[i]!
    if (i < prevLen && glyph === prevGlyphs![i]) {
      if (++count > maxCount) return false
      continue
    }
    const key = glyph.glyphKey
    const has = key === prevKey ? prevHas : ((prevKey = key), (prevHas = atlasGlyphs.has(key)))
    if (has && ++count > maxCount) return false
  }
  return count >= minCount
}

export function glyphContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionOrdinals?: Float32Array,
  skipDrawableCheck?: boolean,
  options?: GlyphGeometryOptions,
): boolean {
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')
  if (rectAttribute?.itemSize !== 4) return false
  const capacity = rectAttribute.count
  const minCount = minRetainedCount(geometry, capacity)
  if (snapshot.glyphs.length < minCount) return false
  if (
    !instanceAttribute(geometry, 'sdfUvRect', 4, capacity) ||
    !instanceAttribute(geometry, 'sdfColor', 4, capacity)
  ) {
    return false
  }
  const hasClip = attrOf(geometry, 'sdfClip') !== undefined
  if (hasClip) {
    if (!instanceAttribute(geometry, 'sdfClip', 4, capacity)) return false
  } else if (options?.omitUnclipped === false || hasClippedGlyph(snapshot, atlas)) {
    return false
  }
  const expectedMeta = metaSize(snapshot)
  const hasMeta = attrOf(geometry, 'sdfMeta') !== undefined
  if (hasMeta) {
    if (!instanceAttribute(geometry, 'sdfMeta', expectedMeta, capacity)) return false
  } else if (
    options?.omitZeroMeta === false ||
    expectedMeta !== 2 ||
    constantDepth(snapshot.glyphs) === null
  ) {
    return false
  }
  const run = attrOf(geometry, 'sdfRunMotion')
  const wantsRun = needsRunMotion(snapshot) || !!motionOrdinals
  const trim = attrOf(geometry, 'sdfTrim')
  const trimFits = trim === undefined || instanceAttribute(geometry, 'sdfTrim', 4, capacity)
  const layoutFits = wantsRun
    ? run?.itemSize === 3 &&
      run.count === capacity &&
      (options?.allowTrimWithRunMotion ? trimFits : trim === undefined)
    : run === undefined && trimFits
  return (
    layoutFits &&
    (Boolean(
      skipDrawableCheck && snapshot.glyphs.length >= minCount && snapshot.glyphs.length <= capacity,
    ) ||
      drawableGlyphCountFits(geometry, snapshot, atlas, minCount, capacity))
  )
}

export function updateGlyphContent(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  atlas: SdfAtlas,
  motionPadding: number,
  motionOrdinals?: Float32Array,
  checked?: boolean,
  options?: GlyphGeometryOptions,
): number | null {
  if (!checked && !glyphContentFits(geometry, snapshot, atlas, motionOrdinals, false, options)) {
    return null
  }
  const rectAttribute = attrOf<Float32Array>(geometry, 'sdfRect')!
  const uvAttribute = attrOf<Uint16Array>(geometry, 'sdfUvRect')!
  const clipAttribute = attrOf<Float32Array>(geometry, 'sdfClip')
  const colorAttribute = attrOf<Uint8Array>(geometry, 'sdfColor')!
  const metaAttribute = attrOf<Float32Array>(geometry, 'sdfMeta')
  const nextZ = metaAttribute ? null : constantDepth(snapshot.glyphs)
  if (!metaAttribute && (metaSize(snapshot) !== 2 || nextZ === null)) return null
  return commitGlyphUpdate(
    geometry,
    snapshot,
    atlas,
    motionPadding,
    motionOrdinals,
    rectAttribute,
    clipAttribute,
    metaAttribute,
    attrOf<Float32Array>(geometry, 'sdfRunMotion'),
    uvAttribute,
    attrOf<Uint16Array>(geometry, 'sdfTrim'),
    colorAttribute,
    rectAttribute.count,
    nextZ,
    true,
  )
}
interface BatchedData {
  readonly n: number
  readonly r: Int32Array
  readonly b: Float32Array
  readonly p: number
  readonly t: StorageBufferAttribute & { array: Float32Array }
  readonly ta: Float32Array
  readonly ur: { start: number; count: number }[]
  readonly u0: { start: number; count: number }
  readonly ne: boolean
  readonly mw: number
  readonly mh: number
  readonly lz: number
  readonly hz: number
  ui: boolean
  sp: Sphere | null
  sd: boolean
  box: Box3 | null
  x0: number
  y0: number
  z0: number
  x1: number
  y1: number
  z1: number
  s0: number
  s1: number
  s2: number
  s3: number
  s4: number
  s5: number
}

const BATCHED_DATA = Symbol('ultraBatchedGlyphData')
type BatchedGeometry = InstancedBufferGeometry & {
  [BATCHED_DATA]?: BatchedData
}

const finite3 = (x: number, y: number, z: number): void => {
  if ((x + y + z) * 0 !== 0) {
    throw new RangeError('ultra-text: a batched glyph placement must be finite')
  }
}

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
  const px = position ? Math.fround(position[0]) : 0
  const py = position ? Math.fround(position[1]) : 0
  const pz = position ? Math.fround(position[2]) : 0
  const scale = Math.fround(placement?.scale ?? 1)
  finite3(px + scale, py, pz)
  if (!quaternion && scale === 1) {
    const p0 = out[at]!
    const p1 = out[at + 1]!
    const p2 = out[at + 2]!
    const wasId = isUnitId(out, at)
    out[at] = px
    out[at + 1] = py
    out[at + 2] = pz
    if (!wasId) {
      out[at + 3] = 1
      out[at + 4] = out[at + 5] = out[at + 6] = 0
      out[at + 7] = 1
      return true
    }
    return out[at] !== p0 || out[at + 1] !== p1 || out[at + 2] !== p2
  }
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
      if (!Number.isFinite(length) || length === 0) {
        throw new RangeError(
          'ultra-text: a batched glyph placement must be finite, with a non-zero quaternion',
        )
      }
      const inv = 1 / length
      qx *= inv
      qy *= inv
      qz *= inv
      qw *= inv
    }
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

  const pad = padding * scale
  const x0 = -pad
  const x1 = boxes[b]! * scale + pad
  const y0 = -pad
  const y1 = boxes[b + 1]! * scale + pad
  const z0 = boxes[b + 2]! * scale - pad
  const z1 = boxes[b + 3]! * scale + pad

  let minX: number
  let maxX: number
  let minY: number
  let maxY: number
  let minZ: number
  let maxZ: number

  if (qx === 0 && qy === 0 && qz === 0) {
    const pos = scale >= 0
    minX = px + (pos ? x0 : x1)
    maxX = px + (pos ? x1 : x0)
    minY = py + (pos ? y0 : y1)
    maxY = py + (pos ? y1 : y0)
    minZ = pz + (pos ? z0 : z1)
    maxZ = pz + (pos ? z1 : z0)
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

function syncBatchedBoxCache(data: BatchedData, box: Box3): void {
  const minX = box.min.x
  const minY = box.min.y
  const minZ = box.min.z
  const maxX = box.max.x
  const maxY = box.max.y
  const maxZ = box.max.z
  const pad = data.p
  data.box = box
  data.x0 = minX
  data.y0 = minY
  data.z0 = minZ
  data.x1 = maxX
  data.y1 = maxY
  data.z1 = maxZ
  data.s0 = minX + pad
  data.s1 = minY + pad
  data.s2 = minZ + pad - data.lz
  data.s3 = maxX - pad - data.mw
  data.s4 = maxY - pad - data.mh
  data.s5 = maxZ - pad - data.hz
}

function setBatchedBounds(geometry: InstancedBufferGeometry, data: BatchedData): void {
  const box = (geometry.boundingBox ??= new Box3())
  box.makeEmpty()
  const { r: ranges, b: boxes, t: transforms, n: texts, p: padding, ne } = data
  const placements = transforms.array
  for (let index = 0; index < texts; index++) {
    if (!ne && ranges[index * 2 + 1] === ranges[index * 2]) continue
    expandTextBounds(box, index, boxes, placements, padding)
  }
  if (box.isEmpty()) {
    box.min.set(0, 0, 0)
    box.max.set(0, 0, 0)
  }
  syncBatchedBoxCache(data, box)
  box.getBoundingSphere((geometry.boundingSphere ??= new Sphere()))
}

function flushStorageUpdate(data: BatchedData, start: number, count = 8): void {
  const ranges = data.ur
  const range = data.u0
  const reuse = ranges.length === 0 || (ranges.length === 1 && ranges[0] === range)
  flushAttributeUpdate(data.t, start, start + count)
  if (reuse && ranges.length === 1) {
    Object.assign(range, ranges[0])
    ranges[0] = range
  }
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
  options?: GlyphGeometryOptions,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  if (placements.length !== snapshots.length) {
    throw new RangeError(
      `createBatchedGlyphGeometry: ${placements.length} placements for ${snapshots.length} snapshots`,
    )
  }
  let capacity = 0
  let meta: 2 | 3 = 2
  let hasRunMotion = false
  let anyShaped = false
  const texts = snapshots.length
  for (let i = 0; i < texts; i++) {
    const snapshot = snapshots[i]!
    capacity += snapshot.glyphs.length
    if (meta === 2 && metaSize(snapshot) === 3) meta = 3
    if (!hasRunMotion && needsRunMotion(snapshot)) hasRunMotion = true
    if (!anyShaped && snapshot.textShaping === 'browser') anyShaped = true
  }
  const omitClip = options?.omitUnclipped ?? motionPadding === 0
  const omitMeta = (options?.omitZeroMeta ?? motionPadding === 0) && meta === 2
  const { rects, uvRects, clips, colors, metadata, runMotion, trims } = allocateGlyphArrays(
    capacity,
    omitClip,
    omitMeta ? null : meta,
    hasRunMotion,
  )
  const groupIndices = new Uint32Array(capacity)
  const ranges = new Int32Array(texts * 2)
  const boxes = new Float32Array(texts * 4)
  const transforms = new Float32Array(Math.max(texts, 1) * 8)
  if (texts === 0) transforms[3] = transforms[7] = 1
  const geometry = new InstancedBufferGeometry()
  let count = 0
  let maxSequence = 0
  let sawClipped = false
  let allNonEmpty = true
  let allUnitIdentity = true
  let maxLocalW = 0
  let maxLocalH = 0
  let minLocalZ = 0
  let maxLocalZ = 0
  let resolvedZ: number | null
  const fastBatch =
    !hasRunMotion &&
    !anyShaped &&
    !clips &&
    !metadata &&
    trims !== null &&
    canFastPack(uvRects, trims, colors)
  if (fastBatch) {
    writeFastPackedGlyphs(
      snapshots,
      atlas,
      rects,
      uvRects,
      trims,
      colors,
      groupIndices,
      ranges,
      boxes,
    )
    count = batchSummary[0]
    maxSequence = batchSummary[1]
    sawClipped = batchSummary[4] !== 0
    resolvedZ = omitMeta ? (batchSummary[6] ? null : batchSummary[5]) : null
  } else {
    let batchConstZ: number | undefined
    let sawVaryingZ = false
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
      if (batchSummary[4]) sawClipped = true
      const drawn = batchSummary[0]
      count = start + drawn
      ranges[index * 2] = start
      ranges[index * 2 + 1] = count
      const b = index * 4
      boxes[b] = snapshot.width
      boxes[b + 1] = snapshot.height
      boxes[b + 2] = batchSummary[2]
      boxes[b + 3] = batchSummary[3]
      if (batchSummary[1] > maxSequence) maxSequence = batchSummary[1]
      if (drawn > 0) {
        groupIndices.fill(index, start, count)
        if (omitMeta && !sawVaryingZ) {
          if (batchSummary[6]) sawVaryingZ = true
          else if (batchConstZ === undefined) batchConstZ = batchSummary[5]
          else if (batchConstZ !== batchSummary[5]) sawVaryingZ = true
        }
      }
    }
    resolvedZ = omitMeta ? (sawVaryingZ ? null : (batchConstZ ?? 0)) : null
  }
  for (let index = 0; index < texts; index++) {
    const b = index * 4
    if (ranges[index * 2 + 1]! > ranges[index * 2]!) {
      const bw = boxes[b]!
      const bh = boxes[b + 1]!
      const bz0 = boxes[b + 2]!
      const bz1 = boxes[b + 3]!
      if (bw > maxLocalW) maxLocalW = bw
      if (bh > maxLocalH) maxLocalH = bh
      if (bz0 < minLocalZ) minLocalZ = bz0
      if (bz1 > maxLocalZ) maxLocalZ = bz1
    } else {
      allNonEmpty = false
    }
    const at = index * 8
    resolvePlacement(placements[index], transforms, at)
    if (allUnitIdentity && !isUnitId(transforms, at)) allUnitIdentity = false
  }

  geometry.name = 'ultra-text batched instanced glyph quads'
  finishGlyphAttributes(
    geometry,
    snapshots,
    atlas,
    count,
    capacity,
    rects,
    uvRects,
    clips,
    sawClipped,
    colors,
    metadata,
    meta,
    resolvedZ,
    runMotion,
    trims,
  )
  setInstancedAttr(geometry, 'sdfGroupIndex', groupIndices, count, capacity, 1, false)
  const transformBuffer = new StorageBufferAttribute(transforms, 4) as StorageBufferAttribute & {
    array: Float32Array
  }
  geometry.setAttribute('sdfGroupTransforms', transformBuffer)
  const sphere = new Sphere()
  const data: BatchedData = {
    n: texts,
    r: ranges,
    b: boxes,
    p: motionPadding,
    t: transformBuffer,
    ta: transforms,
    ur: transformBuffer.updateRanges,
    u0: { start: 0, count: 0 },
    ne: allNonEmpty,
    mw: maxLocalW,
    mh: maxLocalH,
    lz: minLocalZ,
    hz: maxLocalZ,
    ui: allUnitIdentity,
    sp: sphere,
    sd: false,
    box: null,
    x0: 0,
    y0: 0,
    z0: 0,
    x1: 0,
    y1: 0,
    z1: 0,
    s0: 0,
    s1: 0,
    s2: 0,
    s3: 0,
    s4: 0,
    s5: 0,
  }
  ;(geometry as BatchedGeometry)[BATCHED_DATA] = data
  Object.defineProperty(geometry, 'boundingSphere', {
    configurable: true,
    enumerable: true,
    get(): Sphere | null {
      if (data.sd && data.sp && geometry.boundingBox) {
        geometry.boundingBox.getBoundingSphere(data.sp)
        data.sd = false
      }
      return data.sp
    },
    set(value: Sphere | null) {
      data.sp = value
      data.sd = false
    },
  })
  setBatchedBounds(geometry, data)
  return { geometry, maxSequence }
}

function expandZeroPadBounds(
  data: BatchedData,
  box: Box3,
  index: number,
  fx: number,
  fy: number,
  fz: number,
): boolean {
  const b = index * 4
  const boxes = data.b
  const x1 = fx + boxes[b]!
  const y1 = fy + boxes[b + 1]!
  const z0 = fz + boxes[b + 2]!
  const z1 = fz + boxes[b + 3]!
  let grown = false
  if (fx < data.x0) {
    data.x0 = fx
    data.s0 = fx
    box.min.x = fx
    grown = true
  }
  if (fy < data.y0) {
    data.y0 = fy
    data.s1 = fy
    box.min.y = fy
    grown = true
  }
  if (z0 < data.z0) {
    data.z0 = z0
    data.s2 = z0 - data.lz
    box.min.z = z0
    grown = true
  }
  if (x1 > data.x1) {
    data.x1 = x1
    data.s3 = x1 - data.mw
    box.max.x = x1
    grown = true
  }
  if (y1 > data.y1) {
    data.y1 = y1
    data.s4 = y1 - data.mh
    box.max.y = y1
    grown = true
  }
  if (z1 > data.z1) {
    data.z1 = z1
    data.s5 = z1 - data.hz
    box.max.z = z1
    grown = true
  }
  return grown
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
  const data = (geometry as BatchedGeometry)[BATCHED_DATA]
  if (!data || typeof index !== 'number' || (index | 0) !== index || index < 0 || index >= data.n) {
    return false
  }
  const at = index * 8
  const transforms = data.ta
  if (
    !placement.quaternion &&
    (placement.scale === undefined || placement.scale === 1) &&
    (data.ui || isUnitId(transforms, at))
  ) {
    const pos = placement.position as
      { 0?: number; 1?: number; 2?: number; x?: number; y?: number; z?: number } | undefined
    const fx = pos ? Math.fround(pos[0] ?? pos.x ?? 0) : 0
    const fy = pos ? Math.fround(pos[1] ?? pos.y ?? 0) : 0
    const fz = pos ? Math.fround(pos[2] ?? pos.z ?? 0) : 0
    finite3(fx, fy, fz)
    if (fx === transforms[at]! && fy === transforms[at + 1]! && fz === transforms[at + 2]!) {
      return true
    }
    transforms[at] = fx
    transforms[at + 1] = fy
    transforms[at + 2] = fz
    if (data.ne || data.r[index * 2 + 1]! > data.r[index * 2]!) {
      flushStorageUpdate(data, at, 3)
      const box = geometry.boundingBox
      if (
        box &&
        (box !== data.box ||
          fx < data.s0 ||
          fx > data.s3 ||
          fy < data.s1 ||
          fy > data.s4 ||
          fz < data.s2 ||
          fz > data.s5)
      ) {
        const zeroPad = box === data.box && data.p === 0
        const grown = zeroPad
          ? expandZeroPadBounds(data, box, index, fx, fy, fz)
          : expandTextBounds(box, index, data.b, transforms, data.p)
        if (grown) data.sd = true
        if (!zeroPad && (grown || box !== data.box)) syncBatchedBoxCache(data, box)
      }
    }
    return true
  }
  const hasEntry = data.ne || data.r[index * 2 + 1]! > data.r[index * 2]!
  const changed = resolvePlacement(placement, transforms, at)
  if (data.ui && !isUnitId(transforms, at)) data.ui = false
  if (changed && hasEntry) {
    flushStorageUpdate(data, at)
    const box = geometry.boundingBox
    if (box) {
      const grown = expandTextBounds(box, index, data.b, transforms, data.p)
      if (grown) data.sd = true
      if (grown || box !== data.box) syncBatchedBoxCache(data, box)
    }
  }
  return true
}

/**
 * Bulk-writes `(x, y, z)` triples from a flat `ArrayLike<number>` into a batched geometry's
 * per-text storage buffer as unit-identity placements. Pass a numeric start for consecutive
 * texts, or one text index per triple for scattered writes. Repeated indices take the last
 * supplied position. Pending changes share one upload range.
 * Returns false if the geometry is not a batch or the index/count range is invalid.
 */
export function updateBatchedGlyphPositions(
  geometry: InstancedBufferGeometry,
  positions: ArrayLike<number>,
  startIndex: number | ArrayLike<number> = 0,
  count?: number,
): boolean {
  const data = (geometry as BatchedGeometry)[BATCHED_DATA]
  if (!data) return false
  const indexed = typeof startIndex !== 'number'
  let indices = indexed ? startIndex : null
  const start = indexed ? 0 : startIndex
  const length = count ?? positions.length / 3
  if (
    !Number.isInteger(start) ||
    start < 0 ||
    !Number.isInteger(length) ||
    length < 0 ||
    !Number.isSafeInteger(positions.length) ||
    positions.length < length * 3
  )
    return false
  if (indexed) {
    if (
      !indices ||
      !Number.isSafeInteger(indices.length) ||
      indices.length < length ||
      (count === undefined && indices.length !== length)
    )
      return false
    // Ordinary typed packets cannot change these IDs during the write. Other sources
    // can expose accessors, shared memory or a view into the destination transforms.
    const stable =
      ArrayBuffer.isView(indices) &&
      ArrayBuffer.isView(positions) &&
      !(indices instanceof DataView) &&
      !(positions instanceof DataView) &&
      indices.buffer instanceof ArrayBuffer &&
      indices.buffer !== data.ta.buffer
    const verified: number[] | null = stable ? null : []
    for (let i = 0; i < length; i++) {
      const index = indices[i]!
      if (!Number.isInteger(index) || index < 0 || index >= data.n) return false
      if (verified) verified.push(index)
    }
    if (verified) indices = verified
  } else if (start + length > data.n) return false
  if (length === 0) return true

  const transforms = data.ta
  if (ArrayBuffer.isView(positions) && positions.buffer === transforms.buffer)
    positions = Float32Array.from(positions)
  const box = geometry.boundingBox
  const fast = data.p === 0 && box !== null && box === data.box
  const { x0: minX, s3: safeMaxX, y0: minY, s4: safeMaxY, s2: safeMinZ, s5: safeMaxZ } = data
  const reset = !data.ui
  let first = data.n
  let last = -1
  let grown = false
  let i = 0
  // Keep the contiguous identity path as a strided copy without per-label index lookups.
  const contiguous = !indices && data.ne && !reset && fast
  try {
    if (contiguous) {
      for (let at = start * 8, src = 0; i < length; i++, at += 8, src += 3) {
        const x = Math.fround(positions[src]!)
        const y = Math.fround(positions[src + 1]!)
        const z = Math.fround(positions[src + 2]!)
        if (!Number.isFinite(x + y + z)) break
        transforms[at] = x
        transforms[at + 1] = y
        transforms[at + 2] = z
        if (
          (x < minX || x > safeMaxX || y < minY || y > safeMaxY || z < safeMinZ || z > safeMaxZ) &&
          expandZeroPadBounds(data, box, start + i, x, y, z)
        )
          grown = true
      }
    } else {
      for (; i < length; i++) {
        const index = indices ? indices[i]! : start + i
        const at = index * 8
        const src = i * 3
        const x = Math.fround(positions[src]!)
        const y = Math.fround(positions[src + 1]!)
        const z = Math.fround(positions[src + 2]!)
        if (!Number.isFinite(x + y + z)) break
        transforms[at] = x
        transforms[at + 1] = y
        transforms[at + 2] = z
        if (reset) {
          transforms[at + 3] = 1
          transforms[at + 4] = 0
          transforms[at + 5] = 0
          transforms[at + 6] = 0
          transforms[at + 7] = 1
        }
        if (!data.ne && data.r[index * 2 + 1] === data.r[index * 2]) continue
        if (index < first) first = index
        if (index > last) last = index
        if (fast) {
          if (
            (x < minX ||
              x > safeMaxX ||
              y < minY ||
              y > safeMaxY ||
              z < safeMinZ ||
              z > safeMaxZ) &&
            expandZeroPadBounds(data, box, index, x, y, z)
          )
            grown = true
        } else if (box && expandTextBounds(box, index, data.b, transforms, data.p)) grown = true
      }
    }
  } finally {
    if (contiguous) {
      first = start
      last = start + i - 1
    } else if (!fast && box && (grown || box !== data.box)) syncBatchedBoxCache(data, box)
    if (!indices && start === 0 && i === data.n) data.ui = true
    if (last >= first)
      flushStorageUpdate(data, first * 8, (last - first) * 8 + (indices && !reset ? 3 : 8))
    if (grown) data.sd = true
  }
  // The valid prefix has already been written and its pending upload and bounds updated.
  if (i !== length) throw new RangeError('ultra-text: a batched glyph placement must be finite')
  return true
}

/** Recomputes a batch's bounds from every text's current placement. */
export function refitBatchedGlyphBounds(geometry: InstancedBufferGeometry): boolean {
  const data = (geometry as BatchedGeometry)[BATCHED_DATA]
  if (!data) return false
  data.sd = false
  setBatchedBounds(geometry, data)
  return true
}

/**
 * Reuse a static batch only if its ranges, bounds and shader attributes stay valid.
 * Pack into scratch first so a late mismatch never leaves half an edit on the GPU.
 */
export function patchBatchedGlyphs(
  geometry: BatchedGeometry,
  atlas: SdfAtlas,
  edits: readonly { readonly index: number; readonly snapshot: DomLayoutSnapshot }[],
): boolean {
  const data = geometry[BATCHED_DATA]
  const depth = (geometry as DepthGeometry)[UNIFORM_DEPTH]
  const fits = (name: string, type: typeof Float32Array | typeof Uint16Array | typeof Uint8Array) =>
    instanceAttribute(geometry, name, 4) && attrOf(geometry, name)!.array instanceof type
  if (
    !data ||
    data.p ||
    depth === undefined ||
    geometry.hasAttribute('sdfClip') ||
    geometry.hasAttribute('sdfMeta') ||
    geometry.hasAttribute('sdfRunMotion') ||
    !instanceAttribute(geometry, 'sdfGroupIndex', 1) ||
    geometry.getAttribute('sdfGroupTransforms') !== data.t ||
    !fits('sdfRect', Float32Array) ||
    !fits('sdfUvRect', Uint16Array) ||
    !fits('sdfTrim', Uint16Array) ||
    !fits('sdfColor', Uint8Array)
  )
    return false

  const ranges = data.r
  let count = 0
  const snapshots: DomLayoutSnapshot[] = []
  for (const { index, snapshot } of edits) {
    const b = index * 4
    if (
      Math.fround(snapshot.width) !== data.b[b] ||
      Math.fround(snapshot.height) !== data.b[b + 1] ||
      snapshot.glyphs.length !== ranges[index * 2 + 1]! - ranges[index * 2]! ||
      snapshot.textShaping === 'browser' ||
      metaSize(snapshot) === 3 ||
      needsRunMotion(snapshot)
    )
      return false
    snapshots.push(snapshot)
    count += snapshot.glyphs.length
  }
  const { rects, uvRects, trims, colors } = allocateGlyphArrays(count, true, null, false)
  if (!trims || !canFastPack(uvRects, trims, colors)) return false
  writeFastPackedGlyphs(snapshots, atlas, rects, uvRects, trims, colors)
  if (batchSummary[0] !== count || batchSummary[4] || batchSummary[5] !== depth || batchSummary[6])
    return false

  // Align writes to whole glyphs, including packed u8 and u16 attributes.
  function scatter(key: string, src: Float32Array | Uint16Array | Uint8Array): void {
    const attr = attrOf(geometry, key)!
    const dst = attr.array
    let offset = 0,
      lo = Infinity,
      hi = 0
    for (const { index } of edits) {
      const start = ranges[index * 2]! * 4,
        end = ranges[index * 2 + 1]! * 4
      for (let p = start; p < end; p++, offset++) {
        if (dst[p] !== src[offset]) {
          dst[p] = src[offset]!
          if (p < lo) lo = p
          if (p >= hi) hi = p + 1
        }
      }
      // The uploader coalesces nearby edits and caps its queue at eight ranges.
      // Keep distant labels separate for small groups without flooding dense updates.
      if (hi && edits.length <= 8) {
        flushAttributeUpdate(attr, lo & ~3, (hi + 3) & ~3)
        lo = Infinity
        hi = 0
      }
    }
    if (hi) flushAttributeUpdate(attr, lo & ~3, (hi + 3) & ~3)
  }
  scatter('sdfRect', rects)
  scatter('sdfUvRect', uvRects)
  scatter('sdfTrim', trims)
  scatter('sdfColor', colors)
  return true
}
