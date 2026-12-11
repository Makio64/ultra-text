import {
  Box3,
  Color,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Sphere,
  SRGBColorSpace,
} from 'three/webgpu'
import type { GlyphLayout, WindfoilShapeInstance } from '../types.js'
import { byte, flushAttributeUpdate, setUnitQuad } from '../text/geometryUtils.js'
import type { WindfoilGlyphHeader } from './preprocess.js'
export function validateShapeInstances(
  instances: readonly WindfoilShapeInstance[],
  headers: ReadonlyMap<string, unknown>,
): void {
  let lastShape = ''
  for (let index = 0; index < instances.length; index++) {
    const instance = instances[index]!
    if (instance.shape !== lastShape) {
      if (!headers.has(instance.shape))
        throw new TypeError(`instances[${index}].shape is not an outline key`)
      lastShape = instance.shape
    }
    if (
      !Number.isFinite(instance.x) ||
      !Number.isFinite(instance.y) ||
      !Number.isFinite(instance.size) ||
      !Number.isFinite(instance.z ?? 0) ||
      !Number.isFinite(instance.sequence ?? 0) ||
      instance.size <= 0
    )
      throw new RangeError(`instances[${index}] requires finite coordinates and positive size`)
    const opacity = instance.opacity ?? 1
    if (!Number.isFinite(opacity) || opacity < 0 || opacity > 1)
      throw new RangeError(`instances[${index}].opacity must be in [0, 1]`)
    const clip = instance.clip
    if (
      clip &&
      ((clip as readonly number[]).length !== 4 ||
        !Number.isFinite(clip[0]) ||
        !Number.isFinite(clip[1]) ||
        !Number.isFinite(clip[2]) ||
        !Number.isFinite(clip[3]) ||
        clip[0] > clip[2] ||
        clip[1] > clip[3])
    )
      throw new RangeError(`instances[${index}].clip must be an ordered finite rectangle`)
  }
}
const DEFAULT_CLIP = [-1e7, -1e7, 1e7, 1e7] as const
const DEFAULT_RGB = [1, 1, 1] as const
const sharedColor = new Color()
const sharedRgb = { r: 1, g: 1, b: 1 }
const colorCache = new Map<string | number, readonly [number, number, number]>()

function resolveInstanceRgb(
  input: WindfoilShapeInstance['color'],
): readonly [number, number, number] {
  if (input === undefined || input === 0xffffff) return DEFAULT_RGB
  const cached = colorCache.get(input as string | number)
  if (cached) return cached
  sharedColor.set(input).getRGB(sharedRgb, SRGBColorSpace)
  const rgb: readonly [number, number, number] = [sharedRgb.r, sharedRgb.g, sharedRgb.b]
  if (typeof input !== 'object') {
    if (colorCache.size > 999) colorCache.clear()
    colorCache.set(input, rgb)
  }
  return rgb
}

function countInstances(
  instances: readonly WindfoilShapeInstance[],
  headers: ReadonlyMap<string, WindfoilGlyphHeader>,
  layered: boolean,
): number {
  let total = 0
  let lastShape = ''
  let lastCount = 0
  for (const instance of instances) {
    if (instance.shape !== lastShape) {
      lastShape = instance.shape
      const header = headers.get(lastShape)!
      lastCount = header.monotonePieceCount ? (layered ? (header.layers?.length ?? 1) : 1) : 0
    }
    total += lastCount
  }
  return total
}
/** Instance fields as the shared glyph layout used by layer and composite geometry. */
export function shapeGlyphs(instances: readonly WindfoilShapeInstance[]): GlyphLayout[] {
  const n = instances.length
  const out = new Array<GlyphLayout>(n)
  for (let i = 0; i < n; i++) {
    const instance = instances[i]!
    const rgb = resolveInstanceRgb(instance.color)
    out[i] = {
      glyphKey: instance.shape,
      fontSize: instance.size,
      originX: instance.x,
      lineBottom: instance.y,
      advance: 0,
      block: 0,
      breakBefore: 'none',
      clip: instance.clip ?? DEFAULT_CLIP,
      color: [rgb[0], rgb[1], rgb[2], instance.opacity ?? 1],
      sequence: instance.sequence ?? 0,
      z: instance.z ?? 0,
    }
  }
  return out
}
function applyShapeBounds(
  geometry: InstancedBufferGeometry,
  count: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): void {
  const bbox = geometry.boundingBox ?? new Box3()
  if (count === 0) {
    bbox.min.set(0, 0, 0)
    bbox.max.set(0, 0, 0)
  } else {
    bbox.min.set(minX, minY, minZ)
    bbox.max.set(maxX, maxY, maxZ)
  }
  geometry.boundingBox = bbox
  geometry.boundingSphere = bbox.getBoundingSphere(geometry.boundingSphere ?? new Sphere())
}

/** Tight local bounds of every written quad, at its instance depth. */
export function setShapeBounds(geometry: InstancedBufferGeometry): void {
  const rects = geometry.getAttribute('sdfRect').array as Float32Array,
    meta = geometry.getAttribute('sdfMeta').array as Float32Array,
    count = geometry.instanceCount
  if (count === 0) {
    applyShapeBounds(geometry, 0, 0, 0, 0, 0, 0, 0)
    return
  }
  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity,
    maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity
  for (let i = 0; i < count; i++) {
    const r = i * 4,
      z = meta[i * 2 + 1]!,
      x0 = rects[r]!,
      y0 = rects[r + 1]!,
      x1 = rects[r + 2]!,
      y1 = rects[r + 3]!
    if (x0 < minX) minX = x0
    if (x1 < minX) minX = x1
    if (x0 > maxX) maxX = x0
    if (x1 > maxX) maxX = x1
    if (y0 < minY) minY = y0
    if (y1 < minY) minY = y1
    if (y0 > maxY) maxY = y0
    if (y1 > maxY) maxY = y1
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  applyShapeBounds(geometry, count, minX, minY, minZ, maxX, maxY, maxZ)
}
const SLOT_RECT = 0
const SLOT_CLIP = 1
const SLOT_COLOR = 2
const SLOT_META = 3
const SLOT_BOUNDS = 4
const SLOT_BAND = 5
const SLOT_LAYER = 6
const dirtyBounds = new Int32Array(14)

function writeDirtyF32_4(
  arr: Float32Array,
  o: number,
  a: number,
  b: number,
  c: number,
  d: number,
  slot: number,
): void {
  const fa = Math.fround(a)
  const fb = Math.fround(b)
  const fc = Math.fround(c)
  const fd = Math.fround(d)
  if (arr[o] !== fa || arr[o + 1] !== fb || arr[o + 2] !== fc || arr[o + 3] !== fd) {
    arr[o] = fa
    arr[o + 1] = fb
    arr[o + 2] = fc
    arr[o + 3] = fd
    const base = slot * 2
    if (dirtyBounds[base + 1]! < 0) dirtyBounds[base] = o
    dirtyBounds[base + 1] = o + 4
  }
}

interface ShapeAttributes {
  readonly rects: Float32Array
  readonly clips: Float32Array
  readonly colors: Uint8Array
  readonly metadata: Float32Array
  readonly bounds: Float32Array
  readonly bands: Float32Array
  readonly layers?: Float32Array | undefined
}

function writeInstances(
  instances: readonly WindfoilShapeInstance[],
  headers: ReadonlyMap<string, WindfoilGlyphHeader>,
  attrs: ShapeAttributes,
  trackDirty: boolean,
): {
  maxSequence: number
  minX: number
  minY: number
  minZ: number
  maxX: number
  maxY: number
  maxZ: number
} {
  let index = 0,
    maxSequence = 0,
    minX = Infinity,
    minY = Infinity,
    minZ = Infinity,
    maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity
  const rects = attrs.rects
  const clips = attrs.clips
  const colors = attrs.colors
  const metadata = attrs.metadata
  const bounds = attrs.bounds
  const bands = attrs.bands
  const layers = attrs.layers
  const hasLayers = Boolean(layers)
  let lastShape = ''
  let lastHeader: WindfoilGlyphHeader | undefined
  let lastColorInput: WindfoilShapeInstance['color'] | undefined
  let lastRgb: readonly [number, number, number] = DEFAULT_RGB
  if (trackDirty) dirtyBounds.fill(-1)

  for (let ordinal = 0; ordinal < instances.length; ordinal++) {
    const instance = instances[ordinal]!
    const header =
      instance.shape === lastShape
        ? lastHeader!
        : ((lastShape = instance.shape), (lastHeader = headers.get(lastShape)!))
    if (!header.monotonePieceCount) continue
    const sequence = instance.sequence ?? 0
    const z = instance.z ?? 0
    const colorInput = instance.color
    const instanceRgb =
      colorInput === lastColorInput
        ? lastRgb
        : ((lastColorInput = colorInput), (lastRgb = resolveInstanceRgb(colorInput)))
    const instanceAlpha = instance.opacity ?? 1
    const clip = instance.clip ?? DEFAULT_CLIP
    const cl0 = clip[0],
      cl1 = clip[1],
      cl2 = clip[2],
      cl3 = clip[3]
    const scale = instance.size / header.unitsPerEm
    const baseline = instance.y - header.descent * scale
    const ox = instance.x
    let cx = 0,
      cy = 0
    if (hasLayers) {
      const hBox = header.bbox
      cx = (ox + hBox[0] * scale + ox + hBox[2] * scale) / 2
      cy = (baseline + hBox[1] * scale + baseline + hBox[3] * scale) / 2
    }
    const layerList = hasLayers ? header.layers : undefined
    const layerCount = layerList ? layerList.length : 1
    for (let l = 0; l < layerCount; l++) {
      const layer = layerList ? layerList[l]! : header
      const offset = index * 4
      const lBox = layer.bbox
      const b0 = lBox[0],
        b1 = lBox[1],
        b2 = lBox[2],
        b3 = lBox[3]
      const rx0 = ox + b0 * scale,
        ry0 = baseline + b1 * scale,
        rx1 = ox + b2 * scale,
        ry1 = baseline + b3 * scale
      const paint = 'paintKind' in layer ? layer : null
      const rgb = paint?.paintKind === 1 ? paint.rgba : instanceRgb
      const c0 = byte(rgb[0]),
        c1 = byte(rgb[1]),
        c2 = byte(rgb[2]),
        c3 = byte(instanceAlpha * (paint ? paint.rgba[3] : 1))
      const m = index * 2
      if (trackDirty) {
        writeDirtyF32_4(rects, offset, rx0, ry0, rx1, ry1, SLOT_RECT)
        writeDirtyF32_4(clips, offset, cl0, cl1, cl2, cl3, SLOT_CLIP)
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
          if (dirtyBounds[SLOT_COLOR * 2 + 1]! < 0) dirtyBounds[SLOT_COLOR * 2] = offset
          dirtyBounds[SLOT_COLOR * 2 + 1] = offset + 4
        }
        const fseq = Math.fround(sequence)
        const fz = Math.fround(z)
        if (metadata[m] !== fseq || metadata[m + 1] !== fz) {
          metadata[m] = fseq
          metadata[m + 1] = fz
          if (dirtyBounds[SLOT_META * 2 + 1]! < 0) dirtyBounds[SLOT_META * 2] = m
          dirtyBounds[SLOT_META * 2 + 1] = m + 2
        }
        writeDirtyF32_4(bounds, offset, b0, b1, b2, b3, SLOT_BOUNDS)
        writeDirtyF32_4(
          bands,
          offset,
          layer.rowBase,
          layer.bandCount,
          layer.bandH,
          layer.invH,
          SLOT_BAND,
        )
        if (layers) {
          writeDirtyF32_4(
            layers,
            offset,
            cx,
            cy,
            ordinal,
            paint?.paintKind === 2 ? 2 + (paint.paintIndex ?? 0) : (paint?.paintKind ?? 0),
            SLOT_LAYER,
          )
        }
      } else {
        rects[offset] = rx0
        rects[offset + 1] = ry0
        rects[offset + 2] = rx1
        rects[offset + 3] = ry1
        clips[offset] = cl0
        clips[offset + 1] = cl1
        clips[offset + 2] = cl2
        clips[offset + 3] = cl3
        colors[offset] = c0
        colors[offset + 1] = c1
        colors[offset + 2] = c2
        colors[offset + 3] = c3
        metadata[m] = sequence
        metadata[m + 1] = z
        bounds[offset] = b0
        bounds[offset + 1] = b1
        bounds[offset + 2] = b2
        bounds[offset + 3] = b3
        bands[offset] = layer.rowBase
        bands[offset + 1] = layer.bandCount
        bands[offset + 2] = layer.bandH
        bands[offset + 3] = layer.invH
        if (layers) {
          layers[offset] = cx
          layers[offset + 1] = cy
          layers[offset + 2] = ordinal
          layers[offset + 3] =
            paint?.paintKind === 2 ? 2 + (paint.paintIndex ?? 0) : (paint?.paintKind ?? 0)
        }
      }
      const x0 = rects[offset]!,
        y0 = rects[offset + 1]!,
        x1 = rects[offset + 2]!,
        y1 = rects[offset + 3]!
      if (x0 < minX) minX = x0
      if (x1 < minX) minX = x1
      if (x0 > maxX) maxX = x0
      if (x1 > maxX) maxX = x1
      if (y0 < minY) minY = y0
      if (y1 < minY) minY = y1
      if (y0 > maxY) maxY = y0
      if (y1 > maxY) maxY = y1
      index++
    }
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
    if (sequence > maxSequence) maxSequence = sequence
  }
  return { maxSequence, minX, minY, minZ, maxX, maxY, maxZ }
}
export function createWindfoilShapeGeometry(
  instances: readonly WindfoilShapeInstance[],
  headers: ReadonlyMap<string, WindfoilGlyphHeader>,
  layered = false,
): { geometry: InstancedBufferGeometry; maxSequence: number } {
  const count = countInstances(instances, headers, layered)
  const rects = new Float32Array(count * 4)
  const clips = new Float32Array(count * 4)
  const colors = new Uint8Array(count * 4)
  const metadata = new Float32Array(count * 2)
  const bounds = new Float32Array(count * 4)
  const bands = new Float32Array(count * 4)
  const layers = layered ? new Float32Array(count * 4) : undefined
  const written = writeInstances(
    instances,
    headers,
    { rects, clips, colors, metadata, bounds, bands, layers },
    false,
  )
  const geometry = new InstancedBufferGeometry()
  geometry.name = 'ultra-text instanced Windfoil shape quads'
  setUnitQuad(geometry)
  geometry.setAttribute('sdfRect', new InstancedBufferAttribute(rects, 4, false))
  geometry.setAttribute('sdfClip', new InstancedBufferAttribute(clips, 4, false))
  geometry.setAttribute('sdfColor', new InstancedBufferAttribute(colors, 4, true))
  geometry.setAttribute('sdfMeta', new InstancedBufferAttribute(metadata, 2, false))
  geometry.setAttribute('windfoilBounds', new InstancedBufferAttribute(bounds, 4, false))
  geometry.setAttribute('windfoilBand', new InstancedBufferAttribute(bands, 4, false))
  if (layers) geometry.setAttribute('windfoilLayer', new InstancedBufferAttribute(layers, 4, false))
  geometry.instanceCount = count
  applyShapeBounds(
    geometry,
    count,
    written.minX,
    written.minY,
    written.minZ,
    written.maxX,
    written.maxY,
    written.maxZ,
  )
  return { geometry, maxSequence: written.maxSequence }
}
export function updateWindfoilShapeGeometry(
  geometry: InstancedBufferGeometry,
  instances: readonly WindfoilShapeInstance[],
  headers: ReadonlyMap<string, WindfoilGlyphHeader>,
): number | null {
  const layerAttr = geometry.getAttribute('windfoilLayer') as InstancedBufferAttribute | undefined
  const count = countInstances(instances, headers, !!layerAttr)
  if (geometry.instanceCount !== count) return null
  const attrs = geometry.attributes
  const rectAttr = attrs['sdfRect'] as InstancedBufferAttribute
  const clipAttr = attrs['sdfClip'] as InstancedBufferAttribute
  const colorAttr = attrs['sdfColor'] as InstancedBufferAttribute
  const metaAttr = attrs['sdfMeta'] as InstancedBufferAttribute
  const boundsAttr = attrs['windfoilBounds'] as InstancedBufferAttribute
  const bandAttr = attrs['windfoilBand'] as InstancedBufferAttribute
  const written = writeInstances(
    instances,
    headers,
    {
      rects: rectAttr.array as Float32Array,
      clips: clipAttr.array as Float32Array,
      colors: colorAttr.array as Uint8Array,
      metadata: metaAttr.array as Float32Array,
      bounds: boundsAttr.array as Float32Array,
      bands: bandAttr.array as Float32Array,
      layers: layerAttr ? (layerAttr.array as Float32Array) : undefined,
    },
    true,
  )
  if (dirtyBounds[1]! > dirtyBounds[0]! || rectAttr.version > 0)
    flushAttributeUpdate(rectAttr, dirtyBounds[0]!, dirtyBounds[1]!)
  if (dirtyBounds[3]! > dirtyBounds[2]! || clipAttr.version > 0)
    flushAttributeUpdate(clipAttr, dirtyBounds[2]!, dirtyBounds[3]!)
  if (dirtyBounds[5]! > dirtyBounds[4]! || colorAttr.version > 0)
    flushAttributeUpdate(colorAttr, dirtyBounds[4]!, dirtyBounds[5]!)
  if (dirtyBounds[7]! > dirtyBounds[6]! || metaAttr.version > 0)
    flushAttributeUpdate(metaAttr, dirtyBounds[6]!, dirtyBounds[7]!)
  if (dirtyBounds[9]! > dirtyBounds[8]! || boundsAttr.version > 0)
    flushAttributeUpdate(boundsAttr, dirtyBounds[8]!, dirtyBounds[9]!)
  if (dirtyBounds[11]! > dirtyBounds[10]! || bandAttr.version > 0)
    flushAttributeUpdate(bandAttr, dirtyBounds[10]!, dirtyBounds[11]!)
  if (layerAttr && (dirtyBounds[13]! > dirtyBounds[12]! || layerAttr.version > 0))
    flushAttributeUpdate(layerAttr, dirtyBounds[12]!, dirtyBounds[13]!)
  applyShapeBounds(
    geometry,
    count,
    written.minX,
    written.minY,
    written.minZ,
    written.maxX,
    written.maxY,
    written.maxZ,
  )
  return written.maxSequence
}
