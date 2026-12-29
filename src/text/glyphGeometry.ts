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
  DomSdfOptions,
  GlyphLayout,
  GlyphRequest,
  GlyphSlot,
  SdfAtlas,
} from '../types.js'

export const prevBatchCache = new WeakMap<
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

export interface ReflowGeomCache {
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

export const reflowGeomCache = new WeakMap<InstancedBufferGeometry, ReflowGeomCache>()

// A static copy shares geometry indefinitely. Drop cached glyph arrays so
// the DOM styles keyed by those arrays can be collected with the source.
/** @internal */
export function forgetGlyphLayout(geometry: InstancedBufferGeometry): void {
  prevBatchCache.delete(geometry)
  reflowGeomCache.delete(geometry)
}

const clamp16 = (v: number): number => Math.min(65535, Math.max(0, v))

const packedSlotCache = new WeakMap<GlyphSlot, PackedSlot>()

function packSlot(slot: GlyphSlot): PackedSlot {
  let packed = packedSlotCache.get(slot)
  if (!packed) {
    const pu0 = (slot.u0 * 65535 + 0.5) | 0
    const pv1 = (slot.v1 * 65535 + 0.5) | 0
    const pu1 = (slot.u1 * 65535 + 0.5) | 0
    const pv0 = (slot.v0 * 65535 + 0.5) | 0
    const u0 = (pu0 | (pv1 << 16)) >>> 0
    const u1 = (pu1 | (pv0 << 16)) >>> 0
    const s = slot.support
    packed = {
      x0: slot.planeX0,
      y0: slot.planeY0,
      x1: slot.planeX1,
      y1: slot.planeY1,
      d: slot.descent,
      u0,
      u1,
      t0: s
        ? (clamp16(Math.floor(s.u0 * 65535)) | (clamp16(Math.ceil(s.v1 * 65535)) << 16)) >>> 0
        : u0,
      t1: s
        ? (clamp16(Math.ceil(s.u1 * 65535)) | (clamp16(Math.floor(s.v0 * 65535)) << 16)) >>> 0
        : u1,
    }
    packedSlotCache.set(slot, packed)
  }
  return packed
}

/** Glyphs drawn, last sequence, z range, whether one was clipped, first z, whether z varies. */
export let batchSummary: readonly [number, number, number, number, number, number, number] = [
  0, 0, 0, 0, 0, 0, 0,
]
export const headroomGeometries = /* @__PURE__ */ new WeakMap<InstancedBufferGeometry, true>()

export const dirtyBounds = /* @__PURE__ */ new Int32Array(14)
let dirtyAttrs: (InstancedBufferAttribute | undefined)[] | undefined

export function trackGlyphEdits(
  attributes: (InstancedBufferAttribute | undefined)[] | undefined,
): void {
  dirtyAttrs = attributes
  dirtyBounds.fill(-1)
}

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

export function flushDirty(): void {
  for (let i = 0; i < dirtyAttrs!.length; i++) {
    flushAttributeUpdate(dirtyAttrs![i], dirtyBounds[i * 2]!, dirtyBounds[i * 2 + 1]!)
  }
  dirtyAttrs = undefined
}

export type DepthGeometry = InstancedBufferGeometry & {
  [UNIFORM_DEPTH]?: number
}

/** @internal Reads the locked uniform depth metadata on a glyph geometry, if present. */
export function uniformDepthOf(geometry: InstancedBufferGeometry): number | null {
  return (geometry as DepthGeometry)[UNIFORM_DEPTH] ?? null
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
    markDirty(dirty, slot, o, 4)
  }
}

/** The same for the first `size` of three floats. */
function writeDirtyFloats(
  arr: Float32Array,
  o: number,
  size: number,
  a: number,
  b: number,
  c: number,
  dirty: Int32Array,
  slot: number,
): void {
  a = Math.fround(a)
  b = Math.fround(b)
  c = Math.fround(c)
  if (arr[o] !== a || (size > 1 && arr[o + 1] !== b) || (size > 2 && arr[o + 2] !== c)) {
    arr[o] = a
    if (size > 1) arr[o + 1] = b
    if (size > 2) arr[o + 2] = c
    markDirty(dirty, slot, o, size)
  }
}

const u32View = (array: ArrayBufferView): Uint32Array =>
  new Uint32Array(array.buffer, array.byteOffset, array.byteLength >>> 2)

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
  const uv32 = u32View(uvRects)
  const tr32 = u32View(trims)
  const col32 = u32View(colors)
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
  batchSummary = [count, maxSequence, minZ, maxZ, sawClipped, firstZ, varyZ]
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

export function writeGlyphBatch(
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
          fc0 = Math.fround(clip[0])
          fc1 = Math.fround(clip[1])
          fc2 = Math.fround(clip[2])
          fc3 = Math.fround(clip[3])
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
        const mOff = index * metaItemSize
        const size = packUvs ? metaItemSize : 1
        if (dirty) {
          writeDirtyFloats(metadata, mOff, size, seq, z, glyph.switchEm ?? 0, dirty, 4)
        } else {
          metadata[mOff] = seq
          if (size > 1) metadata[mOff + 1] = z
          if (size > 2) metadata[mOff + 2] = glyph.switchEm ?? 0
        }
      }

      if (runMotion) {
        const rOff = index * 3
        const origin = glyph.motionOrigin
        const motionIndex = origin?.[2] ?? motionOrdinals?.[ordinal] ?? ordinal - groupRepeats
        const x = origin ? origin[0] : (r0 + r2) * 0.5
        const y = origin ? origin[1] : (r1 + r3) * 0.5
        if (dirty) {
          writeDirtyFloats(runMotion, rOff, 3, x, y, motionIndex, dirty, 12)
        } else {
          runMotion[rOff] = x
          runMotion[rOff + 1] = y
          runMotion[rOff + 2] = motionIndex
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
  batchSummary = [count, maxSequence, minZ, maxZ, sawClipped, firstZ, varyZ]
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
  size: number,
  normalized = false,
): void {
  const length = count * size
  geometry.setAttribute(
    name,
    new InstancedBufferAttribute(
      array.length === length ? array : array.subarray(0, length),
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
  attrCount: number,
  arrays: ReturnType<typeof allocateGlyphArrays>,
  sawClipped: boolean | number,
  meta: number,
  constZ: number | null,
): void {
  let resolvedClips = arrays.clips
  let resolvedMeta = arrays.metadata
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
  const set = (
    name: string,
    array: Float32Array | Uint16Array | Uint8Array | null,
    size: number,
    normalized?: boolean,
  ) => array && setInstancedAttr(geometry, name, array, attrCount, size, normalized)
  set('sdfRect', arrays.rects, 4)
  set('sdfUvRect', arrays.uvRects, 4, true)
  set('sdfClip', resolvedClips, 4)
  set('sdfColor', arrays.colors, 4, true)
  set('sdfMeta', resolvedMeta, meta)
  if (!resolvedMeta) (geometry as DepthGeometry)[UNIFORM_DEPTH] = constZ!
  set('sdfRunMotion', arrays.runMotion, 3)
  set('sdfTrim', arrays.trims, 4, true)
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
  const arrays = allocateGlyphArrays(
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
    arrays.rects,
    arrays.clips,
    arrays.metadata,
    meta,
    arrays.runMotion,
    motionOrdinals,
    arrays.uvRects,
    arrays.trims,
    arrays.colors,
    Infinity,
    null,
    geometry,
  )
  const [count, maxSequence, minZ, maxZ, sawClipped, firstZ, varyZ] = batchSummary
  const constZ = omitMeta ? (knownConstZ ?? (varyZ ? null : firstZ)) : null
  geometry.name = 'ultra-text instanced glyph quads'
  const attrCount = keepCapacity ? cap : count
  finishGlyphAttributes(
    geometry,
    [snapshot],
    atlas,
    count,
    attrCount,
    arrays,
    sawClipped,
    meta,
    constZ,
  )
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return { geometry, maxSequence }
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
  forgetGlyphLayout(geometry)
  return true
}

interface BatchedData {
  readonly n: number
  readonly r: Int32Array
  readonly b: Float32Array
  readonly p: number
  readonly t: StorageBufferAttribute & { array: Float32Array }
  readonly ta: Float32Array
  readonly u0: { start: number; count: number }
  readonly ne: boolean
  mw: number
  mh: number
  readonly lz: number
  readonly hz: number
  ui: boolean
  sp: Sphere | null
  sd: boolean
  box: Box3 | null
  s0: number
  s1: number
  s2: number
  s3: number
  s4: number
  s5: number
  uv32?: Uint32Array
  tr32?: Uint32Array
  tabOk?: WeakSet<DomLayoutSnapshot>
  flatOk?: WeakSet<DomLayoutSnapshot>
}

const BATCHED_DATA = Symbol('ultraBatchedGlyphData')
type BatchedGeometry = InstancedBufferGeometry & {
  [BATCHED_DATA]?: BatchedData
}

const PLACEMENT_ERR =
  'ultra-text: a batched glyph placement must be finite, with a non-zero quaternion'

const finite3 = (x: number, y: number, z: number): void => {
  if ((x + y + z) * 0 !== 0) {
    throw new RangeError(PLACEMENT_ERR)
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
        throw new RangeError(PLACEMENT_ERR)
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
    px !== p0 ||
    py !== p1 ||
    pz !== p2 ||
    scale !== p3 ||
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

  const { min, max } = box
  const grown =
    minX < min.x || minY < min.y || minZ < min.z || maxX > max.x || maxY > max.y || maxZ > max.z
  if (grown) {
    min.set(Math.min(min.x, minX), Math.min(min.y, minY), Math.min(min.z, minZ))
    max.set(Math.max(max.x, maxX), Math.max(max.y, maxY), Math.max(max.z, maxZ))
  }
  return grown
}

function syncBatchedBoxCache(data: BatchedData, box: Box3): void {
  const { min, max } = box
  const pad = data.p
  data.box = box
  data.s0 = min.x + pad
  data.s1 = min.y + pad
  data.s2 = min.z + pad - data.lz
  data.s3 = max.x - pad - data.mw
  data.s4 = max.y - pad - data.mh
  data.s5 = max.z - pad - data.hz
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
  flushAttributeUpdate(data.t, start, start + count, data.u0)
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
  const arrays = allocateGlyphArrays(capacity, omitClip, omitMeta ? null : meta, hasRunMotion)
  const { rects, uvRects, clips, colors, metadata, runMotion, trims } = arrays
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
    count,
    arrays,
    sawClipped,
    meta,
    resolvedZ,
  )
  setInstancedAttr(geometry, 'sdfGroupIndex', groupIndices, count, 1)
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

/** `expandTextBounds` for a text at scale 1 without rotation or padding: a cheap test first. */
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
  const { min, max } = box
  if (
    fx >= min.x &&
    fy >= min.y &&
    fz + boxes[b + 2]! >= min.z &&
    fx + boxes[b]! <= max.x &&
    fy + boxes[b + 1]! <= max.y &&
    fz + boxes[b + 3]! <= max.z
  )
    return false
  expandTextBounds(box, index, boxes, data.ta, 0)
  syncBatchedBoxCache(data, box)
  return true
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

// Skip equal ends of a dense packet. Object.is preserves signed zero, and a non-finite
// value must still reach the writer so it throws after committing the valid prefix.
function findChangedPosition(
  positions: Float32Array,
  transforms: Float32Array,
  start: number,
  i: number,
  end: number,
  step: number,
): number {
  for (
    let src = i * 3, at = (start + i) * 8;
    i !== end;
    i += step, src += step * 3, at += step * 8
  ) {
    const x = positions[src]!
    const y = positions[src + 1]!
    const z = positions[src + 2]!
    if (
      !Object.is(x, transforms[at]) ||
      !Object.is(y, transforms[at + 1]) ||
      !Object.is(z, transforms[at + 2]) ||
      !Number.isFinite(x + y + z)
    )
      break
  }
  return i
}

// Match flushAttributeUpdate's 1 KiB gap and eight-range cap. Keep seven completed
// runs in scratch space and one open run. The validated indices are stable here.
const sparseSpans = new Uint32Array(14)

function flushPositions(
  data: BatchedData,
  indices: ArrayLike<number> | null,
  count: number,
  first: number,
  last: number,
  width: number,
): void {
  // Avoid another pass over dense packets. Empty labels have no upload and are
  // already excluded from first/last, so retain that span for mixed batches.
  if (indices && data.ne && last - first > 32 && count * 2 < last - first) {
    let lo = indices[0]!
    let hi = lo
    let used = 0
    for (let k = 1; k < count; k++) {
      const id = indices[k]!
      if (id < lo - 32 || id > hi + 32) {
        if (used === sparseSpans.length) {
          flushStorageUpdate(data, first * 8, (last - first) * 8 + width)
          return
        }
        sparseSpans[used++] = lo
        sparseSpans[used++] = hi
        lo = hi = id
      } else if (id > hi) hi = id
      else if (id < lo) lo = id
    }
    // Coalesce pending and overlapping edits, bumping the version just once per packet.
    for (let k = 0; k < used; k += 2) {
      flushAttributeUpdate(
        data.t,
        sparseSpans[k]! * 8,
        sparseSpans[k + 1]! * 8 + width,
        data.u0,
        true,
      )
    }
    first = lo
    last = hi
  }
  flushStorageUpdate(data, first * 8, (last - first) * 8 + width)
}

/**
 * Bulk-writes `(x, y, z)` triples from a flat `ArrayLike<number>` into a batched geometry's
 * per-text storage buffer as unit-identity placements. Pass a numeric start for consecutive
 * texts, or one text index per triple for scattered writes. Repeated indices take the last
 * supplied position. Nearby edits share an upload range.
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
  let length = count ?? positions.length / 3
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
  const { s0: minX, s3: safeMaxX, s1: minY, s4: safeMaxY, s2: safeMinZ, s5: safeMaxZ } = data
  const reset = !data.ui
  let first = data.n
  let last = -1
  let grown = false
  let i = 0
  // Only inspect ordinary packed inputs out of order. Generic accessors and shared
  // memory retain their single forward read, and non-identity transforms still reset.
  // When both endpoint X values moved, the full span is dirty and no scan is needed.
  if (
    length >= 32 &&
    !indices &&
    !reset &&
    data.ne &&
    box &&
    box === data.box &&
    ArrayBuffer.isView(positions) &&
    positions instanceof Float32Array &&
    positions.buffer instanceof ArrayBuffer &&
    (positions[0] === transforms[start * 8] ||
      positions[length * 3 - 3] === transforms[(start + length - 1) * 8])
  ) {
    i = findChangedPosition(positions, transforms, start, 0, length, 1)
    if (i === length) return true
    length = findChangedPosition(positions, transforms, start, length - 1, i, -1) + 1
  }
  const from = i
  // Keep the contiguous identity path as a strided copy without per-label index lookups.
  const contiguous = !indices && data.ne && !reset && fast
  try {
    if (contiguous) {
      for (let at = (start + i) * 8, src = i * 3; i < length; i++, at += 8, src += 3) {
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
          transforms[at + 4] = transforms[at + 5] = transforms[at + 6] = 0
          transforms[at + 7] = 1
        }
        if (!data.ne && data.r[index * 2 + 1] === data.r[index * 2]) continue
        if (index < first) first = index
        if (index > last) last = index
        // For motion-padded labels, test the largest local extents before doing an exact
        // fit. Keep the padding arithmetic in the same order as expandTextBounds, and
        // check the stored scale and rotation in case a caller edited the buffer.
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
        } else if (
          box &&
          (!isUnitId(transforms, at) ||
            x - data.p < box.min.x ||
            x + (data.mw + data.p) > box.max.x ||
            y - data.p < box.min.y ||
            y + (data.mh + data.p) > box.max.y ||
            z + (data.lz - data.p) < box.min.z ||
            z + (data.hz + data.p) > box.max.z) &&
          expandTextBounds(box, index, data.b, transforms, data.p)
        )
          grown = true
      }
    }
  } finally {
    if (contiguous) {
      first = start + from
      last = start + i - 1
    } else if (!fast && box && (grown || box !== data.box)) syncBatchedBoxCache(data, box)
    if (!indices && start === 0 && i === data.n) data.ui = true
    if (last >= first) flushPositions(data, indices, i, first, last, indices && !reset ? 3 : 8)
    if (grown) data.sd = true
  }
  // The valid prefix has already been written and its pending upload and bounds updated.
  if (i !== length) throw new RangeError(PLACEMENT_ERR)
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

const MAX_PATCH_SCRATCH = 65536
let patchScratchCap = 0
let patchRects: Float32Array | undefined
let patchUvs: Uint16Array | undefined
let patchTrims: Uint16Array | undefined
let patchColors: Uint8Array | undefined

function borrowPatchScratch(count: number) {
  if (count > MAX_PATCH_SCRATCH) {
    return allocateGlyphArrays(count, true, null, false)
  }
  if (count > patchScratchCap || !patchRects) {
    let cap = patchScratchCap || 256
    while (cap < count) cap *= 2
    patchScratchCap = Math.min(cap, MAX_PATCH_SCRATCH)
    patchRects = new Float32Array(patchScratchCap * 4)
    patchUvs = new Uint16Array(patchScratchCap * 4)
    patchTrims = new Uint16Array(patchScratchCap * 4)
    patchColors = new Uint8Array(patchScratchCap * 4)
  }
  const n = count * 4
  return {
    rects: patchRects.subarray(0, n),
    uvRects: patchUvs!.subarray(0, n),
    trims: patchTrims!.subarray(0, n),
    colors: patchColors!.subarray(0, n),
  }
}

function staticPatchTarget(
  geometry: BatchedGeometry,
): { readonly data: BatchedData; readonly depth: number } | null {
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
    return null
  return { data, depth }
}

/**
 * @internal Reuse a static batch only if its ranges, bounds and shader attributes stay valid.
 * Pack into scratch first so a late mismatch never leaves half an edit on the GPU.
 */
export function patchBatchedGlyphs(
  geometry: BatchedGeometry,
  atlas: SdfAtlas,
  edits: readonly { readonly index: number; readonly snapshot: DomLayoutSnapshot }[],
): boolean {
  const target = staticPatchTarget(geometry)
  if (!target) return false
  const { data, depth } = target

  const ranges = data.r
  let count = 0
  const snapshots = new Array<DomLayoutSnapshot>(edits.length)
  for (let i = 0; i < edits.length; i++) {
    const { index, snapshot } = edits[i]!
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
    snapshots[i] = snapshot
    count += snapshot.glyphs.length
  }
  const { rects, uvRects, trims, colors } = borrowPatchScratch(count)
  if (!trims || !canFastPack(uvRects, trims, colors)) return false
  writeFastPackedGlyphs(snapshots, atlas, rects, uvRects, trims, colors)
  if (batchSummary[0] !== count || batchSummary[4] || batchSummary[5] !== depth || batchSummary[6])
    return false

  // Align writes to whole glyphs, including packed u8 and u16 attributes.
  function scatter(
    key: string,
    src: Float32Array | Uint16Array | Uint8Array,
    elemPerU32: 0 | 2 | 4,
  ): void {
    const attr = attrOf(geometry, key)!
    const rawDst = attr.array
    const use32 =
      Boolean(elemPerU32) &&
      IS_LITTLE_ENDIAN &&
      ((rawDst.byteOffset | rawDst.byteLength | src.byteOffset) & 3) === 0
    const dst = use32 ? u32View(rawDst) : rawDst
    const s = use32 ? u32View(src) : src
    const shift = use32 ? (elemPerU32 === 4 ? 0 : 1) : 2
    let offset = 0,
      lo = Infinity,
      hi = 0
    for (const { index } of edits) {
      const start = ranges[index * 2]! << shift
      const end = ranges[index * 2 + 1]! << shift
      for (let p = start; p < end; p++, offset++) {
        if (dst[p] !== s[offset]) {
          dst[p] = s[offset]!
          if (p < lo) lo = p
          if (p >= hi) hi = p + 1
        }
      }
      // The uploader coalesces nearby edits and caps its queue at eight ranges.
      // Keep distant labels separate for small groups without flooding dense updates.
      if (hi && edits.length <= 8) {
        flushAttributeUpdate(attr, (lo << (2 - shift)) & ~3, ((hi << (2 - shift)) + 3) & ~3)
        lo = Infinity
        hi = 0
      }
    }
    if (hi) flushAttributeUpdate(attr, (lo << (2 - shift)) & ~3, ((hi << (2 - shift)) + 3) & ~3)
  }
  scatter('sdfRect', rects, 0)
  scatter('sdfUvRect', uvRects, 2)
  scatter('sdfTrim', trims, 2)
  scatter('sdfColor', colors, 4)
  return true
}

interface StaticBatchedPatchTarget {
  readonly data: BatchedData
  readonly depth: number
  readonly rectAttr: InstancedBufferAttribute
  readonly uvAttr: InstancedBufferAttribute
  readonly trimAttr: InstancedBufferAttribute
  readonly rects: Float32Array
  readonly uv32: Uint32Array
  readonly tr32: Uint32Array
}

function getStaticBatchedPatchTarget(geometry: BatchedGeometry): StaticBatchedPatchTarget | null {
  const target = staticPatchTarget(geometry)
  if (!target) return null
  const rectAttr = attrOf(geometry, 'sdfRect')!
  const uvAttr = attrOf(geometry, 'sdfUvRect')!
  const trimAttr = attrOf(geometry, 'sdfTrim')!
  const rects = rectAttr.array as Float32Array
  const rawUv = uvAttr.array as Uint16Array
  const rawTrim = trimAttr.array as Uint16Array
  if (!IS_LITTLE_ENDIAN || ((rawUv.byteOffset | rawTrim.byteOffset) & 3) !== 0) return null
  const { data, depth } = target
  const uv32 = data.uv32?.buffer === rawUv.buffer ? data.uv32 : (data.uv32 = u32View(rawUv))
  const tr32 = data.tr32?.buffer === rawTrim.buffer ? data.tr32 : (data.tr32 = u32View(rawTrim))
  return { data, depth, rectAttr, uvAttr, trimAttr, rects, uv32, tr32 }
}

function flushBatchedGlyphRange(
  target: Pick<StaticBatchedPatchTarget, 'rectAttr' | 'uvAttr' | 'trimAttr'>,
  loIdx: number,
  hiIdx: number,
): void {
  const from = loIdx << 2
  const to = hiIdx << 2
  flushAttributeUpdate(target.rectAttr, from, to)
  flushAttributeUpdate(target.uvAttr, from, to)
  flushAttributeUpdate(target.trimAttr, from, to)
}

/** @internal */
export interface TabularPatchSlot {
  readonly snapshot: DomLayoutSnapshot
  readonly tabularText: string
}

/**
 * @internal Directly patches `sdfRect`, `sdfUvRect`, and `sdfTrim` in-place for validated
 * fixed-grid numeric edits, skipping unchanged digits and `sdfColor` with zero allocations.
 */
export function patchTabularBatchedGlyphs(
  geometry: BatchedGeometry,
  atlas: SdfAtlas,
  slots: readonly TabularPatchSlot[],
  indices: readonly number[],
  texts: readonly string[],
  digitsList: readonly (readonly GlyphRequest[])[],
): boolean {
  const count = indices.length
  if (count === 0) return staticPatchTarget(geometry) !== null
  const target = getStaticBatchedPatchTarget(geometry)
  if (!target) return false
  const { data, depth, rects, uv32, tr32 } = target
  const ranges = data.r
  const atlasGlyphs = atlas.glyphs
  const invBakeSize = 1 / atlas.bakeSize
  const tabOk = (data.tabOk ??= new WeakSet())

  let lastDigits: readonly GlyphRequest[] | undefined
  let lastTable: PackedSlot[] | undefined
  let tableMap: Map<readonly GlyphRequest[], PackedSlot[]> | undefined
  const getTable = (digits: readonly GlyphRequest[]): PackedSlot[] | null => {
    if (digits === lastDigits) return lastTable!
    let table = tableMap?.get(digits)
    if (!table) {
      table = new Array<PackedSlot>(10)
      for (let d = 0; d < 10; d++) {
        const raw = atlasGlyphs.get(digits[d]!.key)
        if (!raw) return null
        table[d] = packSlot(raw)
      }
      if (lastDigits) (tableMap ??= new Map([[lastDigits, lastTable!]])).set(digits, table)
    }
    lastDigits = digits
    lastTable = table
    return table
  }

  for (let i = 0; i < count; i++) {
    const index = indices[i]!
    const text = texts[i]!
    const slotItem = slots[index]!
    const snapshot = slotItem.snapshot
    const prevText = slotItem.tabularText
    const digits = digitsList[i]!
    const start = ranges[index * 2]!
    const end = ranges[index * 2 + 1]!
    const glyphs = snapshot.glyphs
    const len = text.length
    if (len !== end - start || len !== glyphs.length || prevText.length !== len) return false
    const table = getTable(digits)
    if (!table) return false
    if (tabOk.has(snapshot)) continue
    const b = index * 4
    if (
      Math.fround(snapshot.width) !== data.b[b] ||
      Math.fround(snapshot.height) !== data.b[b + 1] ||
      snapshot.textShaping === 'browser' ||
      metaSize(snapshot) === 3 ||
      needsRunMotion(snapshot)
    )
      return false
    const trustUnclipped = isUnclippedSnapshot(snapshot)
    for (let j = 0; j < len; j++) {
      const glyph = glyphs[j]!
      if (glyph.z !== depth) return false
      if (!trustUnclipped) {
        const slot = table[text.charCodeAt(j) - 48]!
        const scale = glyph.fontSize * invBakeSize
        const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.d * scale)
        const ox = glyph.originX
        const clip = glyph.clip
        if (
          ox + slot.x0 * scale < clip[0] ||
          baseline + slot.y0 * scale < clip[1] ||
          ox + slot.x1 * scale > clip[2] ||
          baseline + slot.y1 * scale > clip[3]
        )
          return false
      }
    }
    if (trustUnclipped) tabOk.add(snapshot)
  }

  let lastScaleDigits: readonly GlyphRequest[] | undefined
  let lastScaleSize = -1
  let lastScaled: Float64Array | undefined
  let scaledMap: Map<readonly GlyphRequest[], Map<number, Float64Array>> | undefined
  const getScaled = (
    digits: readonly GlyphRequest[],
    table: PackedSlot[],
    fontSize: number,
  ): Float64Array => {
    if (digits === lastScaleDigits && fontSize === lastScaleSize) return lastScaled!
    let bySize = scaledMap?.get(digits)
    let arr = bySize?.get(fontSize)
    if (!arr) {
      arr = new Float64Array(40)
      const scale = fontSize * invBakeSize
      for (let d = 0; d < 10; d++) {
        const s = table[d]!
        const d4 = d << 2
        arr[d4] = s.x0 * scale
        arr[d4 + 1] = s.y0 * scale
        arr[d4 + 2] = s.x1 * scale
        arr[d4 + 3] = s.y1 * scale
      }
      if (lastScaleDigits) {
        scaledMap ??= new Map<readonly GlyphRequest[], Map<number, Float64Array>>([
          [lastScaleDigits, new Map<number, Float64Array>([[lastScaleSize, lastScaled!]])],
        ])
        bySize ??= scaledMap.get(digits)
        if (!bySize) scaledMap.set(digits, (bySize = new Map<number, Float64Array>()))
        bySize.set(fontSize, arr)
      }
    }
    lastScaleDigits = digits
    lastScaleSize = fontSize
    lastScaled = arr
    return arr
  }

  let lo = Infinity
  let hi = 0
  for (let i = 0; i < count; i++) {
    const index = indices[i]!
    const text = texts[i]!
    const slotItem = slots[index]!
    const prevText = slotItem.tabularText
    const digits = digitsList[i]!
    const table = getTable(digits)!
    const start = ranges[index * 2]!
    const glyphs = slotItem.snapshot.glyphs
    const g0 = glyphs[0]!
    const fs0 = g0.fontSize
    const lb0 = g0.lineBottom
    const bo0 = g0.baselineOffset
    const hasBo0 = bo0 !== undefined
    const base0 = hasBo0 ? lb0 + bo0 : 0
    const scaled0 = getScaled(digits, table, fs0)
    const len = text.length
    for (let j = 0; j < len; j++) {
      const d = text.charCodeAt(j) - 48
      if (prevText.charCodeAt(j) - 48 === d) continue
      const slot = table[d]!
      const glyph = glyphs[j]!
      const gFs = glyph.fontSize
      let sc = scaled0
      let base = base0
      if (!hasBo0 || gFs !== fs0 || glyph.lineBottom !== lb0 || glyph.baselineOffset !== bo0) {
        sc = gFs === fs0 ? scaled0 : getScaled(digits, table, gFs)
        base = glyph.lineBottom + (glyph.baselineOffset ?? slot.d * (gFs * invBakeSize))
      }
      const d4 = d << 2
      const ox = glyph.originX
      const idx = start + j
      const o = idx << 2
      rects[o] = ox + sc[d4]!
      rects[o + 1] = base + sc[d4 + 1]!
      rects[o + 2] = ox + sc[d4 + 2]!
      rects[o + 3] = base + sc[d4 + 3]!
      const i2 = idx << 1
      uv32[i2] = slot.u0
      uv32[i2 + 1] = slot.u1
      tr32[i2] = slot.t0
      tr32[i2 + 1] = slot.t1
      if (idx < lo) lo = idx
      if (idx >= hi) hi = idx + 1
    }
    if (hi > lo && count <= 8) {
      flushBatchedGlyphRange(target, lo, hi)
      lo = Infinity
      hi = 0
    }
  }
  if (hi > lo) flushBatchedGlyphRange(target, lo, hi)
  return true
}

/** @internal Static `q64` group descriptors consumed by `patchFlatBatchedGlyphs`. */
export interface FlatBatchGroupDesc {
  readonly z: number
  readonly color: readonly [number, number, number, number]
  readonly prefix: string
  readonly fontSize: number
  readonly invScale: number
  readonly boxBottomOff: number
  readonly asciiWidths: Float64Array
  readonly bos: readonly (number | undefined)[]
}

/** @internal Deferred snapshot state tuple for zero-snapshot static GPU patching. */
export type FlatBatchPatchState<G extends FlatBatchGroupDesc = FlatBatchGroupDesc> = [
  group: G,
  text: string,
  rootBottom: number,
  rw: number,
  rh: number,
  boIdx: number,
]

/** @internal Slot shape accepted by `patchFlatBatchedGlyphs`. */
export interface FlatBatchPatchSlot<G extends FlatBatchGroupDesc = FlatBatchGroupDesc> {
  readonly snapshot: DomLayoutSnapshot
  dirty: boolean
  flatState?: FlatBatchPatchState<G> | undefined
}

interface FlatAtlasSlotCache {
  atlas: SdfAtlas
  size: number
  mode: DomSdfOptions['colorGlyphs']
  slots: (PackedSlot | null | undefined)[]
  scaled: Float64Array
}

const flatSlotCaches = /* @__PURE__ */ new WeakMap<FlatBatchGroupDesc, FlatAtlasSlotCache>()

const sameRgba = (
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): boolean => a === b || (a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3])

/**
 * @internal Directly patches static batched GPU glyph buffers (`sdfRect`, `sdfUvRect`,
 * `sdfTrim`, and `boxes`) in-place for validated `q64` ASCII runs without building
 * intermediate `DomLayoutSnapshot` objects, returning newly marked dirty slot count or `-1`.
 */
export function patchFlatBatchedGlyphs<G extends FlatBatchGroupDesc>(
  geometry: BatchedGeometry,
  atlas: SdfAtlas,
  colorGlyphs: DomSdfOptions['colorGlyphs'],
  slots: readonly FlatBatchPatchSlot<G>[],
  indices: readonly number[],
  texts: readonly string[],
  metrics: Float64Array,
  bottoms: Float64Array,
  boIndices: Uint8Array,
  groups: readonly G[],
): number {
  const count = indices.length
  if (count === 0 || colorGlyphs === 'all') return -1
  const target = getStaticBatchedPatchTarget(geometry)
  if (!target) return -1
  const { data, depth, rects, uv32, tr32 } = target
  const ranges = data.r
  const boxes = data.b
  const flatOk = (data.flatOk ??= new WeakSet())
  const atlasGlyphs = atlas.glyphs
  const atlasSize = atlasGlyphs.size
  const invBakeSize = 1 / atlas.bakeSize

  let lastGroup: G | undefined
  let cache: FlatAtlasSlotCache | undefined
  let fontScale = 0
  const cacheList = new Array<FlatAtlasSlotCache>(count)

  // Phase 1: validate every slot, glyph range, depth/clip/color, and atlas entry before mutating.
  for (let i = 0; i < count; i++) {
    const idx = indices[i]!
    const text = texts[i]!
    const len = text.length
    const group = groups[i]!
    if (len === 0 || group.z !== depth || len !== ranges[idx * 2 + 1]! - ranges[idx * 2]!) {
      return -1
    }
    const slot = slots[idx]!
    if (slot.dirty) {
      if (!slot.flatState || !sameRgba(slot.flatState[0].color, group.color)) return -1
    } else {
      const snap = slot.snapshot
      const glyphs = snap.glyphs
      if (glyphs.length !== len || !sameRgba(glyphs[0]!.color, group.color)) return -1
      if (!flatOk.has(snap)) {
        if (
          snap.textShaping === 'browser' ||
          metaSize(snap) === 3 ||
          needsRunMotion(snap) ||
          !isUnclippedSnapshot(snap)
        ) {
          return -1
        }
        const c0 = glyphs[0]!.color
        for (let j = 0; j < len; j++) {
          if (glyphs[j]!.z !== depth || !sameRgba(glyphs[j]!.color, c0)) return -1
        }
        flatOk.add(snap)
      }
    }

    if (group !== lastGroup) {
      let c = flatSlotCaches.get(group)
      if (!c) {
        c = {
          atlas,
          size: atlasSize,
          mode: colorGlyphs,
          slots: new Array<PackedSlot | null | undefined>(128),
          scaled: new Float64Array(512),
        }
        flatSlotCaches.set(group, c)
      } else if (c.atlas !== atlas || c.size !== atlasSize || c.mode !== colorGlyphs) {
        c.atlas = atlas
        c.size = atlasSize
        c.mode = colorGlyphs
        c.slots.fill(undefined)
      }
      cache = c
      fontScale = group.fontSize * group.invScale * invBakeSize
      lastGroup = group
    }
    cacheList[i] = cache!

    const { slots: aSlots, scaled: aScaled } = cache!
    const prefix = group.prefix
    for (let j = 0; j < len; j++) {
      const c = text.charCodeAt(j)
      let ps = aSlots[c]
      if (ps === undefined) {
        const raw = atlasGlyphs.get(`${prefix}\u0000${String.fromCharCode(c)}`)
        if (!raw || raw.color !== undefined) {
          aSlots[c] = null
          return -1
        }
        ps = packSlot(raw)
        aSlots[c] = ps
        const c4 = c << 2
        aScaled[c4] = ps.x0 * fontScale
        aScaled[c4 + 1] = ps.y0 * fontScale
        aScaled[c4 + 2] = ps.x1 * fontScale
        aScaled[c4 + 3] = ps.y1 * fontScale
      } else if (ps === null) {
        return -1
      }
    }
  }

  // Phase 2: all checks passed — commit bounds, packed GPU quads, and deferred slot state.
  let boundsChanged = false
  let newlyDirty = 0
  let lo = Infinity
  let hi = 0
  for (let i = 0; i < count; i++) {
    const idx = indices[i]!
    const text = texts[i]!
    const len = text.length
    const group = groups[i]!
    const m4 = i << 2
    const rw = metrics[m4]!
    const rh = metrics[m4 + 1]!
    const dx = metrics[m4 + 2]!
    const dy = metrics[m4 + 3]!
    const b = idx << 2
    const fw = Math.fround(rw)
    const fh = Math.fround(rh)
    if (fw !== boxes[b] || fh !== boxes[b + 1]) {
      boxes[b] = fw
      boxes[b + 1] = fh
      if (fw > data.mw) data.mw = fw
      if (fh > data.mh) data.mh = fh
      boundsChanged = true
    }
    const { invScale, boxBottomOff, asciiWidths, fontSize, bos } = group
    const lb = boxBottomOff * invScale + dy
    const boIdx = boIndices[i]!
    const bo = bos[boIdx]
    const hasBo = bo !== undefined
    const base0 = hasBo ? lb + bo : 0
    const scale = fontSize * invScale * invBakeSize
    const { slots: aSlots, scaled: aScaled } = cacheList[i]!
    const start = ranges[idx * 2]!
    let pen = 0

    for (let j = 0; j < len; j++) {
      const c = text.charCodeAt(j)
      const ps = aSlots[c]!
      const ox = (Math.floor(pen * 64) / 64) * invScale + dx
      const base = hasBo ? base0 : lb + ps.d * scale
      const c4 = c << 2
      const gIdx = start + j
      const o = gIdx << 2
      rects[o] = ox + aScaled[c4]!
      rects[o + 1] = base + aScaled[c4 + 1]!
      rects[o + 2] = ox + aScaled[c4 + 2]!
      rects[o + 3] = base + aScaled[c4 + 3]!
      const i2 = gIdx << 1
      uv32[i2] = ps.u0
      uv32[i2 + 1] = ps.u1
      tr32[i2] = ps.t0
      tr32[i2 + 1] = ps.t1
      if (gIdx < lo) lo = gIdx
      if (gIdx >= hi) hi = gIdx + 1
      pen += asciiWidths[c]!
    }
    const slot = slots[idx]!
    const st = slot.flatState
    const rootBottom = bottoms[i]!
    if (st) {
      st[0] = group
      st[1] = text
      st[2] = rootBottom
      st[3] = rw
      st[4] = rh
      st[5] = boIdx
    } else {
      slot.flatState = [group, text, rootBottom, rw, rh, boIdx]
    }
    if (!slot.dirty) {
      slot.dirty = true
      newlyDirty++
    }
    if (hi > lo && count <= 8) {
      flushBatchedGlyphRange(target, lo, hi)
      lo = Infinity
      hi = 0
    }
  }
  if (hi > lo) flushBatchedGlyphRange(target, lo, hi)
  if (boundsChanged) refitBatchedGlyphBounds(geometry)
  return newlyDirty
}
