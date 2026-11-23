import { InstancedBufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import { byte, metaSize, setBounds, setUnitQuad, writeMeta } from '../text/geometryUtils.js'
import { GLYPH_RECTS_KEY } from '../text/decorations.js'
import type { DomLayoutSnapshot, GlyphLayout, WindfoilBoundingBox } from '../types.js'
import type { WindfoilGlyphHeader, WindfoilLayerHeader } from './preprocess.js'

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

function flushAttributeUpdate(
  attribute: InstancedBufferAttribute,
  dirtyStart: number,
  dirtyEnd: number,
): void {
  if (attribute.version === 0) {
    attribute.needsUpdate = true
    return
  }
  if (dirtyEnd <= dirtyStart) return
  let start = dirtyStart
  let end = dirtyEnd
  for (const range of attribute.updateRanges) {
    if (range.count < 0) {
      start = 0
      end = attribute.array.length
      break
    }
    if (range.start < start) start = range.start
    const rangeEnd = range.start + range.count
    if (rangeEnd > end) end = rangeEnd
  }
  attribute.clearUpdateRanges()
  attribute.addUpdateRange(start, end - start)
  attribute.needsUpdate = true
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
  const clip = glyph.clip
  writeFloat4(attributes.clips, offset, clip[0], clip[1], clip[2], clip[3], trackDirty, SLOT_CLIP)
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
  if (trackDirty) {
    const mOffset = index * metaSizeValue
    const seq = Math.fround(glyph.sequence)
    const gz = Math.fround(glyph.z)
    const sw = metaSizeValue === 3 ? Math.fround(glyph.switchEm ?? 0) : 0
    if (
      metadata[mOffset] !== seq ||
      metadata[mOffset + 1] !== gz ||
      (metaSizeValue === 3 && metadata[mOffset + 2] !== sw)
    ) {
      writeMeta(metadata, index, metaSizeValue, glyph)
      recordDirty(SLOT_META, mOffset, mOffset + metaSizeValue)
    }
  } else {
    writeMeta(metadata, index, metaSizeValue, glyph)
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
  for (let i = 0; i < glyphList.length; i++) {
    const glyph = glyphList[i]!
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
    if (!header?.monotonePieceCount) continue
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
  layered ||= !!ordinals || snapshot.glyphs.some((glyph) => !!glyph.motionOrigin)
  const meta = metaSize(snapshot)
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
  return { geometry, maxSequence: result.maxSequence }
}

export function windfoilContentFits(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
): boolean {
  const layered =
    (geometry.getAttribute('windfoilLayer') as InstancedBufferAttribute | undefined) !== undefined
  const names = layered ? LAYERED_ATTRIBUTES : ATTRIBUTES
  for (const name of names) {
    if (
      (geometry.getAttribute(name) as InstancedBufferAttribute | undefined)?.count !==
      geometry.instanceCount
    )
      return false
  }
  if (
    (geometry.getAttribute('sdfMeta') as InstancedBufferAttribute).itemSize !== metaSize(snapshot)
  )
    return false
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
    instances === geometry.instanceCount &&
    (!layered ||
      (geometry.userData['ultraOwnGlyphRects'] as Float32Array | undefined)?.length ===
        drawable * 4)
  )
}

export function updateWindfoilGlyphGeometry(
  geometry: InstancedBufferGeometry,
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  motionPadding: number,
  ordinals?: Float32Array,
  checked = false,
): number | null {
  if (!checked && !windfoilContentFits(geometry, snapshot, glyphs)) return null
  const array = (name: string): Float32Array => geometry.getAttribute(name).array as Float32Array
  const layer = geometry.getAttribute('windfoilLayer') as InstancedBufferAttribute | undefined
  const trackDirty =
    (geometry.getAttribute('sdfRect') as InstancedBufferAttribute).version > 0 ||
    (geometry.getAttribute('sdfClip') as InstancedBufferAttribute).version > 0 ||
    (geometry.getAttribute('sdfColor') as InstancedBufferAttribute).version > 0 ||
    (geometry.getAttribute('sdfMeta') as InstancedBufferAttribute).version > 0 ||
    (geometry.getAttribute('windfoilBounds') as InstancedBufferAttribute).version > 0 ||
    (geometry.getAttribute('windfoilBand') as InstancedBufferAttribute).version > 0 ||
    (layer?.version ?? 0) > 0
  if (trackDirty) resetDirtyBounds()
  const result = writeGeometry(
    snapshot,
    glyphs,
    {
      rects: array('sdfRect'),
      clips: array('sdfClip'),
      colors: geometry.getAttribute('sdfColor').array as Uint8Array,
      metadata: array('sdfMeta'),
      metaSize: geometry.getAttribute('sdfMeta').itemSize,
      bounds: array('windfoilBounds'),
      bands: array('windfoilBand'),
      ...(layer
        ? {
            layers: layer.array as Float32Array,
            glyphRects: geometry.userData['ultraOwnGlyphRects'] as Float32Array,
          }
        : {}),
    },
    ordinals,
    trackDirty,
  )
  const list = layer ? LAYERED_ATTRIBUTES : ATTRIBUTES
  if (trackDirty) {
    for (let i = 0; i < list.length; i++) {
      const attribute = geometry.getAttribute(list[i]!) as InstancedBufferAttribute
      const base = i * 2
      flushAttributeUpdate(attribute, dirtyBounds[base]!, dirtyBounds[base + 1]!)
    }
  } else {
    for (const name of list)
      (geometry.getAttribute(name) as InstancedBufferAttribute).needsUpdate = true
  }
  setBounds(geometry, snapshot.width, snapshot.height, motionPadding, result.minZ, result.maxZ)
  return result.maxSequence
}
