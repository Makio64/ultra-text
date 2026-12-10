import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import { isDomSnapshot, snapshotFlags } from '../dom/markup.js'
import {
  byte,
  constantDepth,
  flushAttributeUpdate,
  GLYPH_RECTS_KEY,
  isUnclippedSnapshot,
  metaSize,
  needsRunMotion,
  setBounds,
  setUnitQuad,
  UNIFORM_DEPTH,
} from '../text/geometryUtils.js'
import type {
  DomLayoutSnapshot,
  GlyphLayout,
  GlyphRequest,
  TextBlockLayout,
  WindfoilBoundingBox,
} from '../types.js'
import type { WindfoilGlyphHeader, WindfoilLayerHeader } from './preprocess.js'

export const UNIFORM_EM = Symbol('ultraUniformEm')

interface UniformMeta {
  readonly z: number
  readonly em: number
}

function uniformMeta(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  fontEm: boolean,
): UniformMeta | null {
  if (metaSize(snapshot) !== 2) return null
  const z = constantDepth(snapshot.glyphs)
  if (z === null) return null
  if (!fontEm) return { z, em: 0 }
  let em: number | null = null
  let prevKey: string | undefined
  let prevDrawable = false
  for (const glyph of snapshot.glyphs) {
    const key = glyph.glyphKey
    const drawable =
      key === prevKey
        ? prevDrawable
        : ((prevKey = key), (prevDrawable = Boolean(glyphs.get(key)?.monotonePieceCount)))
    if (!drawable) continue
    const next = fixedGlyphEm(glyph)
    if (em === null) em = next
    else if (em !== next) return null
  }
  return { z, em: em ?? 0 }
}

function setUniformMeta(geometry: InstancedBufferGeometry, uniform: UniformMeta): void {
  const rec = geometry as unknown as Record<symbol, number>
  rec[UNIFORM_DEPTH] = uniform.z
  rec[UNIFORM_EM] = uniform.em
}

// [glyphs, glyphCount, glyphsMap, requests, blocks, flags]
type PrevWindfoilBatch = [
  readonly GlyphLayout[] | null,
  number,
  ReadonlyMap<string, WindfoilGlyphHeader>,
  readonly GlyphRequest[],
  readonly TextBlockLayout[],
  number,
]

type ReflowSlugGeomCache = readonly [
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  requests: readonly GlyphRequest[],
  blocks: readonly TextBlockLayout[],
  glyphCount: number,
  instanceCount: number,
  capacity: number,
  fontEm: boolean,
  sig: number,
  uniform: UniformMeta | null,
  deltas: Float32Array,
  glyphIdx: Int32Array | null,
]

const prevWindfoilCache = new WeakMap<InstancedBufferGeometry, PrevWindfoilBatch>()
const reflowSlugCache = new WeakMap<InstancedBufferGeometry, ReflowSlugGeomCache>()

const batchFlags = (
  metaSizeVal: number,
  fontEm: boolean,
  layered: boolean,
  hasOrdinals: boolean,
): number => (metaSizeVal << 4) | (fontEm ? 4 : 0) | (layered ? 2 : 0) | (hasOrdinals ? 1 : 0)

function saveBatchCache(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  metaSizeVal: number,
  fontEm: boolean,
  layered: boolean,
  hasOrdinals: boolean,
): void {
  prevWindfoilCache.set(geometry, [
    isDomSnapshot(snapshot) ? snapshot.glyphs : null,
    snapshot.glyphs.length,
    glyphs,
    snapshot.requests,
    snapshot.blocks,
    batchFlags(metaSizeVal, fontEm, layered, hasOrdinals),
  ])
}

const ATTRIBUTES = [
  'sdfRect',
  'sdfClip',
  'sdfColor',
  'sdfMeta',
  'windfoilBounds',
  'windfoilBand',
] as const
const LAYERED_ATTRIBUTES = [...ATTRIBUTES, 'windfoilLayer'] as const

const SLOT_RECT = 0
const SLOT_CLIP = 1
const SLOT_COLOR = 2
const SLOT_META = 3
const SLOT_BOUNDS = 4
const SLOT_BAND = 5
const SLOT_LAYER = 6
const dirtyBounds = new Int32Array(14)

function recordDirty(slot: number, start: number, end: number): void {
  const base = slot * 2
  if (dirtyBounds[base + 1]! < 0) dirtyBounds[base] = start
  dirtyBounds[base + 1] = end
}

function writeF32(
  target: Float32Array | Uint8Array,
  offset: number,
  a: number,
  b: number,
  c: number,
  d: number,
  trackDirty: boolean,
  slot: number,
): void {
  if (trackDirty) {
    const fa = Math.fround(a)
    const fb = Math.fround(b)
    const fc = Math.fround(c)
    const fd = Math.fround(d)
    if (
      target[offset] !== fa ||
      target[offset + 1] !== fb ||
      target[offset + 2] !== fc ||
      target[offset + 3] !== fd
    ) {
      target[offset] = fa
      target[offset + 1] = fb
      target[offset + 2] = fc
      target[offset + 3] = fd
      recordDirty(slot, offset, offset + 4)
    }
    return
  }
  target[offset] = a
  target[offset + 1] = b
  target[offset + 2] = c
  target[offset + 3] = d
}

export interface MutableWindfoilAttributes {
  readonly rects: Float32Array
  clips: Float32Array | null
  readonly colors: Uint8Array
  readonly metadata: Float32Array | null
  /** Components per `sdfMeta` entry; `3` carries the size-switch em. Defaults to `2`. */
  readonly metaSize?: number
  readonly fontEm?: boolean
  readonly bounds: Float32Array
  readonly bands: Float32Array
  readonly layers?: Float32Array
  readonly glyphRects?: Float32Array
}

export interface AnalyticGeometryOptions {
  /** Omit `sdfClip` when every drawable glyph fits inside its clip rect. */
  readonly omitUnclipped?: boolean
  /** Omit `sdfMeta` when every glyph shares a constant depth (and constant `em` if `fontEm`). */
  readonly omitZeroMeta?: boolean
}

const scratchRect: [number, number, number, number] = [0, 0, 0, 0]

export function fillWindfoilGlyphRect(
  glyph: GlyphLayout,
  header: WindfoilGlyphHeader,
  bbox: WindfoilBoundingBox = header.bbox,
  out: [number, number, number, number] = scratchRect,
): [number, number, number, number] {
  const scale = glyph.fontSize / header.unitsPerEm
  const baseline = glyph.lineBottom + (glyph.baselineOffset ?? -header.descent * scale)
  out[0] = glyph.originX + bbox[0] * scale
  out[1] = baseline + bbox[1] * scale
  out[2] = glyph.originX + bbox[2] * scale
  out[3] = baseline + bbox[3] * scale
  return out
}

export function windfoilGlyphRect(
  glyph: GlyphLayout,
  header: WindfoilGlyphHeader,
  bbox: WindfoilBoundingBox = header.bbox,
): readonly [number, number, number, number] {
  return fillWindfoilGlyphRect(glyph, header, bbox, [0, 0, 0, 0])
}

/** The negative font size feeds tone dilation while keeping the analytic batch selected. */
export function fixedGlyphEm(glyph: GlyphLayout): number {
  return glyph.shapeGroup === undefined ? -glyph.fontSize : 0
}

function writeInstance(
  glyph: GlyphLayout,
  header: WindfoilGlyphHeader,
  layer: WindfoilGlyphHeader | WindfoilLayerHeader,
  index: number,
  ordinal: number,
  attributes: MutableWindfoilAttributes,
  c0: number,
  c1: number,
  c2: number,
  c3: number,
  glyphRect?: readonly [number, number, number, number],
  trackDirty = false,
): void {
  const offset = index * 4
  const scale = glyph.fontSize / header.unitsPerEm
  const baseline = glyph.lineBottom + (glyph.baselineOffset ?? -header.descent * scale)
  const ox = glyph.originX
  const lBox = layer.bbox
  const b0 = lBox[0],
    b1 = lBox[1],
    b2 = lBox[2],
    b3 = lBox[3]
  writeF32(
    attributes.rects,
    offset,
    ox + b0 * scale,
    baseline + b1 * scale,
    ox + b2 * scale,
    baseline + b3 * scale,
    trackDirty,
    SLOT_RECT,
  )
  if (attributes.clips) {
    const c = glyph.clip
    writeF32(attributes.clips, offset, c[0], c[1], c[2], c[3], trackDirty, SLOT_CLIP)
  }
  writeF32(attributes.colors, offset, c0, c1, c2, c3, trackDirty, SLOT_COLOR)
  const metadata = attributes.metadata
  if (metadata) {
    const metaSizeValue = attributes.metaSize ?? 2
    const m = index * metaSizeValue
    let em = 0
    if (metaSizeValue === 3) em = attributes.fontEm ? fixedGlyphEm(glyph) : (glyph.switchEm ?? 0)
    if (
      !trackDirty ||
      metadata[m] !== Math.fround(glyph.sequence) ||
      metadata[m + 1] !== Math.fround(glyph.z) ||
      (metaSizeValue === 3 && metadata[m + 2] !== Math.fround(em))
    ) {
      metadata[m] = glyph.sequence
      metadata[m + 1] = glyph.z
      if (metaSizeValue === 3) metadata[m + 2] = em
      if (trackDirty) recordDirty(SLOT_META, m, m + metaSizeValue)
    }
  }
  writeF32(attributes.bounds, offset, b0, b1, b2, b3, trackDirty, SLOT_BOUNDS)
  writeF32(
    attributes.bands,
    offset,
    layer.rowBase,
    layer.bandCount,
    layer.bandH,
    layer.invH,
    trackDirty,
    SLOT_BAND,
  )
  const layers = attributes.layers
  if (layers) {
    const paint = 'paintKind' in layer ? layer : null
    const rect = glyphRect ?? fillWindfoilGlyphRect(glyph, header, header.bbox, scratchRect)
    const mo = glyph.motionOrigin
    writeF32(
      layers,
      offset,
      mo ? mo[0] : (rect[0] + rect[2]) / 2,
      mo ? mo[1] : (rect[1] + rect[3]) / 2,
      ordinal,
      paint?.paintKind === 2 ? 2 + (paint.paintIndex ?? 0) : (paint?.paintKind ?? 0),
      trackDirty,
      SLOT_LAYER,
    )
  }
}

/** Shared by text and shape geometry; one layer adds only one vertex attribute. */
export function writeLayerInstance(
  glyph: GlyphLayout,
  header: WindfoilGlyphHeader,
  layer: WindfoilGlyphHeader | WindfoilLayerHeader,
  index: number,
  ordinal: number,
  attributes: MutableWindfoilAttributes,
  glyphRect?: readonly [number, number, number, number],
  trackDirty = false,
): void {
  const paint = 'paintKind' in layer ? layer : null
  const rgb = paint?.paintKind === 1 ? paint.rgba : glyph.color
  writeInstance(
    glyph,
    header,
    layer,
    index,
    ordinal,
    attributes,
    byte(rgb[0]),
    byte(rgb[1]),
    byte(rgb[2]),
    byte(glyph.color[3] * (paint ? paint.rgba[3] : 1)),
    glyphRect,
    trackDirty,
  )
}

function countLayeredLayout(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
): { instances: number; drawable: number } {
  let instances = 0,
    drawable = 0,
    prevKey: string | undefined,
    prevHeader: WindfoilGlyphHeader | undefined
  for (const glyph of snapshot.glyphs) {
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
    if (header?.monotonePieceCount) {
      drawable++
      instances += header.layers?.length ?? 1
    }
  }
  return { instances, drawable }
}

function outsideClip(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  c: readonly [number, number, number, number],
): boolean {
  return x0 < c[0] || y0 < c[1] || x1 > c[2] || y1 > c[3]
}

function hasAnyClippedGlyph(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  layered: boolean,
): boolean {
  let prevKey: string | undefined
  let prevHeader: WindfoilGlyphHeader | undefined
  for (const glyph of snapshot.glyphs) {
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
    if (!header?.monotonePieceCount) continue
    const s = glyph.fontSize / header.unitsPerEm
    const y = glyph.lineBottom + (glyph.baselineOffset ?? -header.descent * s)
    const ox = glyph.originX
    const c = glyph.clip
    const list = layered ? header.layers : undefined
    const n = list ? list.length : 1
    for (let j = 0; j < n; j++) {
      const b = (list ? list[j]! : (header.layers?.[0] ?? header)).bbox
      if (outsideClip(ox + b[0] * s, y + b[1] * s, ox + b[2] * s, y + b[3] * s, c)) {
        return true
      }
    }
  }
  return false
}

function writeGeometry(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  attributes: MutableWindfoilAttributes,
  ordinals?: Float32Array,
  trackDirty = false,
  prev?: PrevWindfoilBatch,
): { instances: number; maxSequence: number; minZ: number; maxZ: number } {
  let instance = 0,
    drawable = 0,
    maxSequence = 0,
    minZ = 0,
    maxZ = 0
  let prevKey: string | undefined
  let prevHeader: WindfoilGlyphHeader | undefined
  let prevColor: GlyphLayout['color'] | undefined
  let pc0 = 0
  let pc1 = 0
  let pc2 = 0
  let pc3 = 0
  const glyphList = snapshot.glyphs
  const prevGlyphs =
    trackDirty &&
    prev &&
    !attributes.layers &&
    !attributes.glyphRects &&
    prev[2] === glyphs &&
    prev[5] ===
      batchFlags(attributes.metaSize ?? 2, Boolean(attributes.fontEm), false, Boolean(ordinals))
      ? prev[0]
      : null
  let canSkip = prevGlyphs !== null
  for (let i = 0; i < glyphList.length; i++) {
    const glyph = glyphList[i]!
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
    if (!header?.monotonePieceCount) {
      if (canSkip && (i >= prevGlyphs!.length || glyph !== prevGlyphs![i])) canSkip = false
      continue
    }
    if (canSkip && i < prevGlyphs!.length && glyph === prevGlyphs![i]) {
      instance++
      drawable++
      if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
      if (glyph.z < minZ) minZ = glyph.z
      if (glyph.z > maxZ) maxZ = glyph.z
      continue
    }
    canSkip = false
    const ordinal = ordinals?.[i] ?? glyph.motionOrigin?.[2] ?? drawable
    const rect =
      attributes.layers || attributes.glyphRects
        ? fillWindfoilGlyphRect(glyph, header, header.bbox, scratchRect)
        : undefined
    if (attributes.glyphRects && rect) {
      const rectOffset = drawable * 4
      attributes.glyphRects[rectOffset] = rect[0]
      attributes.glyphRects[rectOffset + 1] = rect[1]
      attributes.glyphRects[rectOffset + 2] = rect[2]
      attributes.glyphRects[rectOffset + 3] = rect[3]
    }
    if (attributes.layers && header.layers) {
      for (const layer of header.layers) {
        writeLayerInstance(glyph, header, layer, instance++, ordinal, attributes, rect, trackDirty)
      }
    } else {
      const layer = header.layers?.[0] ?? header
      if ('paintKind' in layer) {
        writeLayerInstance(glyph, header, layer, instance++, ordinal, attributes, rect, trackDirty)
      } else {
        const color = glyph.color
        if (color !== prevColor) {
          prevColor = color
          pc0 = byte(color[0])
          pc1 = byte(color[1])
          pc2 = byte(color[2])
          pc3 = byte(color[3])
        }
        writeInstance(
          glyph,
          header,
          layer,
          instance++,
          ordinal,
          attributes,
          pc0,
          pc1,
          pc2,
          pc3,
          rect,
          trackDirty,
        )
      }
    }
    drawable++
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  return { instances: instance, maxSequence, minZ, maxZ }
}

function setInstancedAttr(
  geometry: InstancedBufferGeometry,
  name: string,
  array: Float32Array | Uint8Array,
  count: number,
  total: number,
  size: number,
  normalized = false,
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

/** Ordinary outlines retain the original six instance attributes. */
export function createWindfoilGlyphGeometry(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  layered = false,
  ordinals?: Float32Array,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  return createAnalyticGeometry(snapshot, glyphs, motionPadding, layered, ordinals, false)
}

function needsClipBuffer(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  layered: boolean,
  omitUnclipped: boolean,
): boolean {
  return (
    !omitUnclipped ||
    (!isUnclippedSnapshot(snapshot) && hasAnyClippedGlyph(snapshot, glyphs, layered))
  )
}

function finishAnalyticBatch(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  padding: number,
  result: { instances: number; maxSequence: number; minZ: number; maxZ: number },
  metaSizeVal: number,
  fontEm: boolean,
  layered: boolean,
  hasOrdinals: boolean,
): void {
  setBounds(geometry, snapshot.width, snapshot.height, padding, result.minZ, result.maxZ)
  saveBatchCache(geometry, snapshot, glyphs, metaSizeVal, fontEm, layered, hasOrdinals)
}

const makeAttrView = (
  rects: Float32Array,
  clips: Float32Array | null,
  colors: Uint8Array,
  metadata: Float32Array | null,
  metaSizeVal: number,
  fontEm: boolean,
  bounds: Float32Array,
  bands: Float32Array,
  layers?: Float32Array,
  glyphRects?: Float32Array,
): MutableWindfoilAttributes => ({
  rects,
  clips,
  colors,
  metadata,
  metaSize: metaSizeVal,
  fontEm,
  bounds,
  bands,
  ...(layers && glyphRects ? { layers, glyphRects } : {}),
})

function attrsMatchCapacity(
  attrs: Record<string, { count: number } | undefined>,
  capacity: number,
  layered: boolean,
  hasClip: boolean,
  hasMeta: boolean,
): boolean {
  for (const name of layered ? LAYERED_ATTRIBUTES : ATTRIBUTES) {
    if ((name === 'sdfClip' && !hasClip) || (name === 'sdfMeta' && !hasMeta)) continue
    if (attrs[name]?.count !== capacity) return false
  }
  return true
}

export function createAnalyticGeometry(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  layered: boolean,
  ordinals: Float32Array | undefined,
  fontEm: boolean,
  options?: AnalyticGeometryOptions,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  layered ||= !!ordinals || snapshot.glyphs.some((glyph) => !!glyph.motionOrigin)
  const needsClip = needsClipBuffer(snapshot, glyphs, layered, options?.omitUnclipped === true)
  const uniform = options?.omitZeroMeta === true ? uniformMeta(snapshot, glyphs, fontEm) : null
  const meta = uniform ? 0 : fontEm ? 3 : metaSize(snapshot)
  let count: number
  let layers: Float32Array | undefined
  let glyphRects: Float32Array | undefined
  if (layered) {
    const counted = countLayeredLayout(snapshot, glyphs)
    count = counted.instances
    layers = new Float32Array(count * 4)
    glyphRects = new Float32Array(counted.drawable * 4)
  } else {
    count = snapshot.glyphs.length
  }
  const total = count
  const rects = new Float32Array(count * 4)
  const clips: Float32Array | null = needsClip ? new Float32Array(count * 4) : null
  const colors = new Uint8Array(count * 4)
  const metadata: Float32Array | null = uniform ? null : new Float32Array(count * meta)
  const bounds = new Float32Array(count * 4)
  const bands = new Float32Array(count * 4)
  const result = writeGeometry(
    snapshot,
    glyphs,
    makeAttrView(rects, clips, colors, metadata, meta, fontEm, bounds, bands, layers, glyphRects),
    ordinals,
  )
  if (!layered && result.instances < count) count = result.instances
  const geometry = new InstancedBufferGeometry()
  geometry.name = 'ultra-text instanced Windfoil glyph quads'
  setUnitQuad(geometry)
  setInstancedAttr(geometry, 'sdfRect', rects, count, total, 4)
  if (clips) setInstancedAttr(geometry, 'sdfClip', clips, count, total, 4)
  setInstancedAttr(geometry, 'sdfColor', colors, count, total, 4, true)
  if (metadata) setInstancedAttr(geometry, 'sdfMeta', metadata, count, total, meta)
  else setUniformMeta(geometry, uniform!)
  setInstancedAttr(geometry, 'windfoilBounds', bounds, count, total, 4)
  setInstancedAttr(geometry, 'windfoilBand', bands, count, total, 4)
  if (layers) {
    geometry.setAttribute('windfoilLayer', new InstancedBufferAttribute(layers, 4))
    geometry.userData[GLYPH_RECTS_KEY] = glyphRects
    geometry.userData['ultraOwnGlyphRects'] = glyphRects
  }
  geometry.instanceCount = count
  finishAnalyticBatch(
    geometry,
    snapshot,
    glyphs,
    motionPadding,
    result,
    meta,
    fontEm,
    Boolean(layers),
    Boolean(ordinals),
  )
  return { geometry, maxSequence: result.maxSequence }
}

export function windfoilContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
): boolean {
  return analyticGeometryFits(geometry, snapshot, glyphs, false)
}

export function analyticGeometryFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  fontEm: boolean,
  options?: AnalyticGeometryOptions,
): boolean {
  const attrs = geometry.attributes
  const hasClip = !!attrs['sdfClip']
  if (!hasClip && options?.omitUnclipped !== true) return false
  const hasMeta = !!attrs['sdfMeta']
  if (!hasMeta && options?.omitZeroMeta !== true) return false
  const layered = !!attrs['windfoilLayer']
  const rectAttr = attrs['sdfRect']
  if (!rectAttr) return false
  const capacity = rectAttr.count
  if (
    (layered && capacity !== geometry.instanceCount) ||
    !attrsMatchCapacity(attrs, capacity, layered, hasClip, hasMeta)
  ) {
    return false
  }
  const metaSizeVal = fontEm ? 3 : metaSize(snapshot)
  if (hasMeta && attrs['sdfMeta']?.itemSize !== metaSizeVal) return false
  const minCount = layered ? capacity : capacity - (capacity >> 2)
  if (
    !layered &&
    !needsRunMotion(snapshot) &&
    snapshot.glyphs.length >= minCount &&
    snapshot.glyphs.length <= capacity
  ) {
    const prev = prevWindfoilCache.get(geometry)
    if (
      prev &&
      (prev[5] & 8) !== 0 &&
      prev[2] === glyphs &&
      prev[3] === snapshot.requests &&
      prev[4] === snapshot.blocks &&
      prev[1] === snapshot.glyphs.length &&
      snapshotFlags.has(snapshot)
    ) {
      return true
    }
    if (isDomSnapshot(snapshot) && snapshot.requests.length > 0) {
      let allPlainSingle = true
      for (const req of snapshot.requests) {
        const header = glyphs.get(req.key)
        if (!header?.monotonePieceCount || (header.layers?.length ?? 1) > 1) {
          allPlainSingle = false
          break
        }
      }
      if (allPlainSingle) return true
    }
  }
  let instances = 0,
    drawable = 0,
    prevKey: string | undefined,
    prevHeader: WindfoilGlyphHeader | undefined
  for (const glyph of snapshot.glyphs) {
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
    const layers = header?.layers?.length ?? 1
    if (!layered && (glyph.motionOrigin || layers > 1)) return false
    if (header?.monotonePieceCount) {
      drawable++
      instances += layered ? layers : 1
      if (instances > capacity) return false
    }
  }
  return (
    instances >= minCount &&
    instances <= capacity &&
    (!layered ||
      (geometry.userData['ultraOwnGlyphRects'] as Float32Array | undefined)?.length ===
        drawable * 4)
  )
}

/** A width change moves single-layer glyphs while keeping their paint and curve data. */
export function reflowWindfoilGlyphGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  backend: {
    readonly layered: boolean
    readonly glyphs: ReadonlyMap<string, WindfoilGlyphHeader>
    updateGeometry(
      geometry: InstancedBufferGeometry,
      snapshot: DomLayoutSnapshot,
      padding: number,
    ): number | null
  },
  padding: number,
  glyphEm: boolean,
): number | null {
  const glyphs = backend.glyphs
  const attrs = geometry.attributes
  const clips = attrs['sdfClip'] as InstancedBufferAttribute | undefined
  const meta = attrs['sdfMeta'] as InstancedBufferAttribute | undefined
  const rects = attrs['sdfRect'] as InstancedBufferAttribute | undefined
  if (backend.layered || attrs['windfoilLayer'] !== undefined || !rects) {
    return backend.updateGeometry(geometry, snapshot, padding)
  }
  const gList = snapshot.glyphs
  const gLen = gList.length
  const instanceCount = geometry.instanceCount
  const capacity = rects.count
  const cached = reflowSlugCache.get(geometry)
  const metaSizeVal = meta?.itemSize ?? 0
  const sig = (glyphEm ? 8 : 0) | (clips ? 4 : 0) | metaSizeVal
  let cache =
    cached?.[0] === glyphs &&
    cached[1] === snapshot.requests &&
    cached[2] === snapshot.blocks &&
    cached[3] === gLen &&
    cached[4] === instanceCount &&
    cached[5] === capacity &&
    cached[6] === glyphEm &&
    cached[7] === sig
      ? cached
      : null

  if (!cache) {
    const minCount = capacity - (capacity >> 2)
    if (
      instanceCount < minCount ||
      instanceCount > capacity ||
      (meta !== undefined && metaSizeVal !== (glyphEm ? 3 : metaSize(snapshot))) ||
      !attrsMatchCapacity(attrs, capacity, false, !!clips, !!meta)
    ) {
      return backend.updateGeometry(geometry, snapshot, padding)
    }
    const uniform = meta ? null : uniformMeta(snapshot, glyphs, glyphEm)
    if (!meta && !uniform) return null
    const deltas = new Float32Array(instanceCount * 4)
    let glyphIdx: Int32Array | null = null
    let count = 0
    let prevKey: string | undefined
    let prevHeader: WindfoilGlyphHeader | undefined
    for (let i = 0; i < gLen; i++) {
      const glyph = gList[i]!
      const key = glyph.glyphKey
      const header =
        key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
      if (
        glyph.motionOrigin ||
        (header &&
          ((header.layers?.length ?? 1) > 1 ||
            (header.monotonePieceCount && count >= instanceCount)))
      ) {
        return backend.updateGeometry(geometry, snapshot, padding)
      }
      if (!header?.monotonePieceCount) continue
      if (!glyphIdx && i !== count) {
        glyphIdx = new Int32Array(instanceCount)
        for (let k = 0; k < count; k++) glyphIdx[k] = k
      }
      if (glyphIdx) glyphIdx[count] = i
      const bbox = header.layers?.[0]?.bbox ?? header.bbox
      const scale = glyph.fontSize / header.unitsPerEm
      const baseOff = glyph.baselineOffset ?? -header.descent * scale
      const d = count * 4
      deltas[d] = bbox[0] * scale
      deltas[d + 1] = baseOff + bbox[1] * scale
      deltas[d + 2] = bbox[2] * scale
      deltas[d + 3] = baseOff + bbox[3] * scale
      count++
    }
    if (count !== instanceCount) return backend.updateGeometry(geometry, snapshot, padding)
    cache = [
      glyphs,
      snapshot.requests,
      snapshot.blocks,
      gLen,
      instanceCount,
      capacity,
      glyphEm,
      sig,
      uniform,
      deltas,
      glyphIdx,
    ]
    reflowSlugCache.set(geometry, cache)
  }

  const uniformCached = cache[8]
  const deltas = cache[9]
  const glyphIdx = cache[10]
  if (!clips && !isUnclippedSnapshot(snapshot)) {
    for (let i = 0; i < instanceCount; i++) {
      const glyph = gList[glyphIdx ? glyphIdx[i]! : i]!
      const ox = glyph.originX
      const lb = glyph.lineBottom
      const c = glyph.clip
      const d = i * 4
      if (
        outsideClip(
          ox + deltas[d]!,
          lb + deltas[d + 1]!,
          ox + deltas[d + 2]!,
          lb + deltas[d + 3]!,
          c,
        )
      ) {
        return null
      }
    }
  }
  prevWindfoilCache.delete(geometry)

  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let metaStart = 0
  let metaEnd = -1
  if (clips) dirtyBounds.fill(-1, 2, 4)
  const rectsArr = rects.array as Float32Array
  const clipsArr = clips ? (clips.array as Float32Array) : null
  const metaArr = meta ? (meta.array as Float32Array) : null
  for (let i = 0; i < instanceCount; i++) {
    const glyph = gList[glyphIdx ? glyphIdx[i]! : i]!
    const ox = glyph.originX
    const lb = glyph.lineBottom
    const offset = i * 4
    rectsArr[offset] = ox + deltas[offset]!
    rectsArr[offset + 1] = lb + deltas[offset + 1]!
    rectsArr[offset + 2] = ox + deltas[offset + 2]!
    rectsArr[offset + 3] = lb + deltas[offset + 3]!
    if (clipsArr) {
      const clip = glyph.clip
      writeF32(clipsArr, offset, clip[0], clip[1], clip[2], clip[3], true, SLOT_CLIP)
    }
    if (metaArr) {
      const sequence = Math.fround(glyph.sequence)
      const m = i * metaSizeVal
      if (metaArr[m] !== sequence) {
        metaArr[m] = sequence
        if (metaEnd < 0) metaStart = m
        metaEnd = m + 1
      }
    }
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  if (!meta) {
    const uniform =
      minZ === maxZ && minZ === uniformCached!.z
        ? uniformCached!
        : uniformMeta(snapshot, glyphs, glyphEm)
    if (!uniform) return null
    setUniformMeta(geometry, uniform)
  }
  flushAttributeUpdate(rects, 0, instanceCount * 4)
  if (clips)
    flushAttributeUpdate(clips, dirtyBounds[SLOT_CLIP * 2]!, dirtyBounds[SLOT_CLIP * 2 + 1]!)
  if (meta) flushAttributeUpdate(meta, metaStart, metaEnd)
  setBounds(geometry, snapshot.width, snapshot.height, padding, minZ, maxZ)
  return maxSequence
}

export function updateWindfoilGlyphGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  ordinals?: Float32Array,
  checked = false,
): number | null {
  return updateAnalyticGeometry(geometry, snapshot, glyphs, motionPadding, ordinals, checked, false)
}

export function updateAnalyticGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  ordinals: Float32Array | undefined,
  checked: boolean,
  fontEm: boolean,
  options?: AnalyticGeometryOptions,
): number | null {
  if (!checked && !analyticGeometryFits(geometry, snapshot, glyphs, fontEm, options)) return null
  reflowSlugCache.delete(geometry)
  const attrs = geometry.attributes
  const rectAttr = attrs['sdfRect'] as InstancedBufferAttribute
  const clipAttr = attrs['sdfClip'] as InstancedBufferAttribute | undefined
  const colorAttr = attrs['sdfColor'] as InstancedBufferAttribute
  const metaAttr = attrs['sdfMeta'] as InstancedBufferAttribute | undefined
  const boundsAttr = attrs['windfoilBounds'] as InstancedBufferAttribute
  const bandAttr = attrs['windfoilBand'] as InstancedBufferAttribute
  const layer = attrs['windfoilLayer'] as InstancedBufferAttribute | undefined
  if (
    !clipAttr &&
    needsClipBuffer(snapshot, glyphs, Boolean(layer), options?.omitUnclipped === true)
  ) {
    return null
  }
  const uniform =
    !metaAttr && options?.omitZeroMeta === true ? uniformMeta(snapshot, glyphs, fontEm) : null
  if (!metaAttr && !uniform) return null
  dirtyBounds.fill(-1)
  const domSnap = isDomSnapshot(snapshot)
  const metaItemSize = metaAttr?.itemSize ?? 0
  const result = writeGeometry(
    snapshot,
    glyphs,
    makeAttrView(
      rectAttr.array as Float32Array,
      clipAttr ? (clipAttr.array as Float32Array) : null,
      colorAttr.array as Uint8Array,
      metaAttr ? (metaAttr.array as Float32Array) : null,
      metaItemSize,
      fontEm,
      boundsAttr.array as Float32Array,
      bandAttr.array as Float32Array,
      layer ? (layer.array as Float32Array) : undefined,
      layer ? (geometry.userData['ultraOwnGlyphRects'] as Float32Array) : undefined,
    ),
    ordinals,
    true,
    domSnap ? prevWindfoilCache.get(geometry) : undefined,
  )
  const capacity = rectAttr.count
  const minCount = layer || ordinals ? capacity : capacity - (capacity >> 2)
  if (result.instances < minCount || result.instances > capacity) {
    prevWindfoilCache.delete(geometry)
    return null
  }
  if (!layer && !ordinals) geometry.instanceCount = result.instances
  if (uniform) setUniformMeta(geometry, uniform)
  finishAnalyticBatch(
    geometry,
    snapshot,
    glyphs,
    motionPadding,
    result,
    metaItemSize,
    fontEm,
    Boolean(layer),
    Boolean(ordinals),
  )
  const list = layer ? LAYERED_ATTRIBUTES : ATTRIBUTES
  for (let i = 0; i < list.length; i++) {
    if ((i === SLOT_CLIP && !clipAttr) || (i === SLOT_META && !metaAttr)) continue
    flushAttributeUpdate(
      attrs[list[i]!] as InstancedBufferAttribute,
      dirtyBounds[i * 2]!,
      dirtyBounds[i * 2 + 1]!,
    )
  }
  return result.maxSequence
}
