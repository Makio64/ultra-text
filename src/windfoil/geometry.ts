import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import {
  byte,
  flushAttributeUpdate,
  isDomSnapshot,
  metaSize,
  needsRunMotion,
  setBounds,
  setUnitQuad,
} from '../text/geometryUtils.js'
import { GLYPH_RECTS_KEY } from '../text/decorations.js'
import type { DomLayoutSnapshot, GlyphLayout, WindfoilBoundingBox } from '../types.js'
import type { WindfoilGlyphHeader, WindfoilLayerHeader } from './preprocess.js'

interface PrevWindfoilBatch {
  readonly glyphs: readonly GlyphLayout[]
  readonly glyphsMap: ReadonlyMap<string, WindfoilGlyphHeader>
  readonly metaSize: number
  readonly fontEm: boolean
  readonly layered: boolean
  readonly hasOrdinals: boolean
  readonly allSingleDrawn: boolean
}

const prevWindfoilCache = new WeakMap<InstancedBufferGeometry, PrevWindfoilBatch>()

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
const DIRTY_UNSET = 0x7fffffff
const dirtyBounds = new Int32Array(14)

function resetDirtyBounds(): void {
  for (let slot = 0; slot < 7; slot++) {
    const base = slot * 2
    dirtyBounds[base] = DIRTY_UNSET
    dirtyBounds[base + 1] = 0
  }
}

function recordDirty(slot: number, start: number, end: number): void {
  const base = slot * 2
  if (start < dirtyBounds[base]!) dirtyBounds[base] = start
  if (end > dirtyBounds[base + 1]!) dirtyBounds[base + 1] = end
}

function writeFloat4(
  target: Float32Array,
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
      target[offset] === fa &&
      target[offset + 1] === fb &&
      target[offset + 2] === fc &&
      target[offset + 3] === fd
    ) {
      return
    }
    target[offset] = fa
    target[offset + 1] = fb
    target[offset + 2] = fc
    target[offset + 3] = fd
    recordDirty(slot, offset, offset + 4)
    return
  }
  target[offset] = a
  target[offset + 1] = b
  target[offset + 2] = c
  target[offset + 3] = d
}

export interface MutableWindfoilAttributes {
  readonly rects: Float32Array
  readonly clips: Float32Array
  readonly colors: Uint8Array
  readonly metadata: Float32Array
  /** Components per `sdfMeta` entry; `3` carries the size-switch em. Defaults to `2`. */
  readonly metaSize?: number
  readonly fontEm?: boolean
  readonly bounds: Float32Array
  readonly bands: Float32Array
  readonly layers?: Float32Array
  readonly glyphRects?: Float32Array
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
  fc0: number,
  fc1: number,
  fc2: number,
  fc3: number,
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
  writeFloat4(
    attributes.rects,
    offset,
    ox + b0 * scale,
    baseline + b1 * scale,
    ox + b2 * scale,
    baseline + b3 * scale,
    trackDirty,
    SLOT_RECT,
  )
  writeFloat4(attributes.clips, offset, fc0, fc1, fc2, fc3, trackDirty, SLOT_CLIP)
  const colors = attributes.colors
  if (trackDirty) {
    if (
      colors[offset] !== c0 ||
      colors[offset + 1] !== c1 ||
      colors[offset + 2] !== c2 ||
      colors[offset + 3] !== c3
    ) {
      colors[offset] = c0
      colors[offset + 1] = c1
      colors[offset + 2] = c2
      colors[offset + 3] = c3
      recordDirty(SLOT_COLOR, offset, offset + 4)
    }
  } else {
    colors[offset] = c0
    colors[offset + 1] = c1
    colors[offset + 2] = c2
    colors[offset + 3] = c3
  }
  const metaSizeValue = attributes.metaSize ?? 2
  const metadata = attributes.metadata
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
  writeFloat4(attributes.bounds, offset, b0, b1, b2, b3, trackDirty, SLOT_BOUNDS)
  writeFloat4(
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
    writeFloat4(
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
  const clip = glyph.clip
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
    clip[0],
    clip[1],
    clip[2],
    clip[3],
    glyphRect,
    trackDirty,
  )
}

function countLayout(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  layered: boolean,
): { instances: number; drawable: number } {
  let instances = 0,
    drawable = 0
  for (const glyph of snapshot.glyphs) {
    const header = glyphs.get(glyph.glyphKey)
    if (header?.monotonePieceCount) {
      drawable++
      instances += layered ? (header.layers?.length ?? 1) : 1
    }
  }
  return { instances, drawable }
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
  let prevClip: GlyphLayout['clip'] | undefined
  let fc0 = 0
  let fc1 = 0
  let fc2 = 0
  let fc3 = 0
  const glyphList = snapshot.glyphs
  let canSkip =
    trackDirty &&
    prev !== undefined &&
    prev.allSingleDrawn &&
    !prev.layered &&
    !attributes.layers &&
    prev.glyphsMap === glyphs &&
    prev.metaSize === (attributes.metaSize ?? 2) &&
    prev.fontEm === Boolean(attributes.fontEm) &&
    prev.hasOrdinals === Boolean(ordinals)
  const prevGlyphs = canSkip ? prev!.glyphs : undefined
  for (let i = 0; i < glyphList.length; i++) {
    const glyph = glyphList[i]!
    if (
      canSkip &&
      instance === i &&
      drawable === i &&
      i < prevGlyphs!.length &&
      glyph === prevGlyphs![i]
    ) {
      instance++
      drawable++
      if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
      if (glyph.z < minZ) minZ = glyph.z
      if (glyph.z > maxZ) maxZ = glyph.z
      continue
    }
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
    if (!header?.monotonePieceCount) {
      canSkip = false
      continue
    }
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
    const clip = glyph.clip
    if (clip !== prevClip) {
      prevClip = clip
      fc0 = trackDirty ? Math.fround(clip[0]) : clip[0]
      fc1 = trackDirty ? Math.fround(clip[1]) : clip[1]
      fc2 = trackDirty ? Math.fround(clip[2]) : clip[2]
      fc3 = trackDirty ? Math.fround(clip[3]) : clip[3]
    }
    if (attributes.layers && header.layers) {
      for (const layer of header.layers) {
        writeLayerInstance(glyph, header, layer, instance++, ordinal, attributes, rect, trackDirty)
      }
    } else {
      const layer = header.layers?.[0] ?? header
      const paint = 'paintKind' in layer ? layer : null
      if (paint) {
        const rgb = paint.paintKind === 1 ? paint.rgba : glyph.color
        writeInstance(
          glyph,
          header,
          layer,
          instance++,
          ordinal,
          attributes,
          byte(rgb[0]),
          byte(rgb[1]),
          byte(rgb[2]),
          byte(glyph.color[3] * paint.rgba[3]),
          fc0,
          fc1,
          fc2,
          fc3,
          rect,
          trackDirty,
        )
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
          fc0,
          fc1,
          fc2,
          fc3,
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

export function createAnalyticGeometry(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  layered: boolean,
  ordinals: Float32Array | undefined,
  fontEm: boolean,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  layered ||= !!ordinals || snapshot.glyphs.some((glyph) => !!glyph.motionOrigin)
  const meta = fontEm ? 3 : metaSize(snapshot)
  let count: number
  let rects: Float32Array
  let clips: Float32Array
  let colors: Uint8Array
  let metadata: Float32Array
  let bounds: Float32Array
  let bands: Float32Array
  let layers: Float32Array | undefined
  let glyphRects: Float32Array | undefined
  if (layered) {
    const counted = countLayout(snapshot, glyphs, true)
    count = counted.instances
    rects = new Float32Array(count * 4)
    clips = new Float32Array(count * 4)
    colors = new Uint8Array(count * 4)
    metadata = new Float32Array(count * meta)
    bounds = new Float32Array(count * 4)
    bands = new Float32Array(count * 4)
    layers = new Float32Array(count * 4)
    glyphRects = new Float32Array(counted.drawable * 4)
  } else {
    const total = snapshot.glyphs.length
    count = total
    rects = new Float32Array(total * 4)
    clips = new Float32Array(total * 4)
    colors = new Uint8Array(total * 4)
    metadata = new Float32Array(total * meta)
    bounds = new Float32Array(total * 4)
    bands = new Float32Array(total * 4)
  }
  const result = writeGeometry(
    snapshot,
    glyphs,
    {
      rects,
      clips,
      colors,
      metadata,
      metaSize: meta,
      fontEm,
      bounds,
      bands,
      ...(layers && glyphRects ? { layers, glyphRects } : {}),
    },
    ordinals,
  )
  if (!layered && result.instances < count) {
    count = result.instances
    rects = rects.subarray(0, count * 4)
    clips = clips.subarray(0, count * 4)
    colors = colors.subarray(0, count * 4)
    metadata = metadata.subarray(0, count * meta)
    bounds = bounds.subarray(0, count * 4)
    bands = bands.subarray(0, count * 4)
  }
  const geometry = new InstancedBufferGeometry()
  geometry.name = 'ultra-text instanced Windfoil glyph quads'
  setUnitQuad(geometry)
  for (const [name, data, size, normalized] of [
    ['sdfRect', rects, 4, false],
    ['sdfClip', clips, 4, false],
    ['sdfColor', colors, 4, true],
    ['sdfMeta', metadata, meta, false],
    ['windfoilBounds', bounds, 4, false],
    ['windfoilBand', bands, 4, false],
  ] as const)
    geometry.setAttribute(name, new InstancedBufferAttribute(data, size, normalized))
  if (layers) {
    geometry.setAttribute('windfoilLayer', new InstancedBufferAttribute(layers, 4))
    geometry.userData[GLYPH_RECTS_KEY] = glyphRects
    geometry.userData['ultraOwnGlyphRects'] = glyphRects
  }
  geometry.instanceCount = count
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, result.minZ, result.maxZ)
  if (isDomSnapshot(snapshot)) {
    prevWindfoilCache.set(geometry, {
      glyphs: snapshot.glyphs,
      glyphsMap: glyphs,
      metaSize: meta,
      fontEm,
      layered: Boolean(layers),
      hasOrdinals: Boolean(ordinals),
      allSingleDrawn: !layers && result.instances === snapshot.glyphs.length,
    })
  }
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
): boolean {
  const attrs = geometry.attributes
  const layered = attrs['windfoilLayer'] !== undefined
  const names = layered ? LAYERED_ATTRIBUTES : ATTRIBUTES
  const count = geometry.instanceCount
  for (const name of names) {
    if (attrs[name]?.count !== count) return false
  }
  const metaSizeVal = fontEm ? 3 : metaSize(snapshot)
  if (attrs['sdfMeta']?.itemSize !== metaSizeVal) return false
  if (
    !layered &&
    isDomSnapshot(snapshot) &&
    !needsRunMotion(snapshot) &&
    snapshot.glyphs.length === count
  ) {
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
  let instances = 0,
    drawable = 0
  for (const glyph of snapshot.glyphs) {
    const header = glyphs.get(glyph.glyphKey)
    const layers = header?.layers?.length ?? 1
    if (!layered && (glyph.motionOrigin || layers > 1)) return false
    if (header?.monotonePieceCount) {
      drawable++
      instances += layered ? layers : 1
    }
  }
  return (
    instances === count &&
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
  if (
    backend.layered ||
    geometry.hasAttribute('windfoilLayer') ||
    !analyticGeometryFits(geometry, snapshot, glyphs, glyphEm)
  )
    return backend.updateGeometry(geometry, snapshot, padding)
  prevWindfoilCache.delete(geometry)
  const rects = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
  const clips = geometry.getAttribute('sdfClip') as InstancedBufferAttribute
  const meta = geometry.getAttribute('sdfMeta') as InstancedBufferAttribute
  let count = 0,
    maxSequence = 0,
    minZ = 0,
    maxZ = 0
  resetDirtyBounds()
  for (const glyph of snapshot.glyphs) {
    const header = glyphs.get(glyph.glyphKey)
    if (!header?.monotonePieceCount) continue
    const bbox = header.layers?.[0]?.bbox ?? header.bbox
    const rect = fillWindfoilGlyphRect(glyph, header, bbox)
    const offset = count * 4
    writeFloat4(
      rects.array as Float32Array,
      offset,
      rect[0],
      rect[1],
      rect[2],
      rect[3],
      true,
      SLOT_RECT,
    )
    const clip = glyph.clip
    writeFloat4(
      clips.array as Float32Array,
      offset,
      clip[0],
      clip[1],
      clip[2],
      clip[3],
      true,
      SLOT_CLIP,
    )
    const sequence = Math.fround(glyph.sequence)
    const m = count++ * meta.itemSize
    if (meta.array[m] !== sequence) {
      meta.array[m] = sequence
      recordDirty(SLOT_META, m, m + 1)
    }
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  flushAttributeUpdate(rects, dirtyBounds[SLOT_RECT * 2]!, dirtyBounds[SLOT_RECT * 2 + 1]!)
  flushAttributeUpdate(clips, dirtyBounds[SLOT_CLIP * 2]!, dirtyBounds[SLOT_CLIP * 2 + 1]!)
  flushAttributeUpdate(meta, dirtyBounds[SLOT_META * 2]!, dirtyBounds[SLOT_META * 2 + 1]!)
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
): number | null {
  if (!checked && !analyticGeometryFits(geometry, snapshot, glyphs, fontEm)) return null
  const rectAttr = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
  const clipAttr = geometry.getAttribute('sdfClip') as InstancedBufferAttribute
  const colorAttr = geometry.getAttribute('sdfColor') as InstancedBufferAttribute
  const metaAttr = geometry.getAttribute('sdfMeta') as InstancedBufferAttribute
  const boundsAttr = geometry.getAttribute('windfoilBounds') as InstancedBufferAttribute
  const bandAttr = geometry.getAttribute('windfoilBand') as InstancedBufferAttribute
  const layer = geometry.attributes['windfoilLayer'] as InstancedBufferAttribute | undefined
  resetDirtyBounds()
  const domSnap = isDomSnapshot(snapshot)
  const metaItemSize = metaAttr.itemSize
  const result = writeGeometry(
    snapshot,
    glyphs,
    {
      rects: rectAttr.array as Float32Array,
      clips: clipAttr.array as Float32Array,
      colors: colorAttr.array as Uint8Array,
      metadata: metaAttr.array as Float32Array,
      metaSize: metaItemSize,
      fontEm,
      bounds: boundsAttr.array as Float32Array,
      bands: bandAttr.array as Float32Array,
      ...(layer
        ? {
            layers: layer.array as Float32Array,
            glyphRects: geometry.userData['ultraOwnGlyphRects'] as Float32Array,
          }
        : {}),
    },
    ordinals,
    true,
    domSnap ? prevWindfoilCache.get(geometry) : undefined,
  )
  if (domSnap) {
    prevWindfoilCache.set(geometry, {
      glyphs: snapshot.glyphs,
      glyphsMap: glyphs,
      metaSize: metaItemSize,
      fontEm,
      layered: Boolean(layer),
      hasOrdinals: Boolean(ordinals),
      allSingleDrawn: !layer && result.instances === snapshot.glyphs.length,
    })
  } else {
    prevWindfoilCache.delete(geometry)
  }
  const list = layer ? LAYERED_ATTRIBUTES : ATTRIBUTES
  for (let i = 0; i < list.length; i++) {
    const attribute = geometry.getAttribute(list[i]!) as InstancedBufferAttribute
    flushAttributeUpdate(attribute, dirtyBounds[i * 2]!, dirtyBounds[i * 2 + 1]!)
  }
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, result.minZ, result.maxZ)
  return result.maxSequence
}
