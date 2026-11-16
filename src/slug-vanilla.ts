import { layoutSignatureOf } from './dom/layoutSignature.js'
import { collectDomSnapshot } from './dom/snapshot.js'
import { classNames, copyTextOptions, createTextSource, cssDeclarations } from './dom/textHost.js'
import {
  backdropCurve,
  resolveDomTextTone,
  resolveTextTone,
  srgbEncode,
  toneCoverage,
  toneLightness,
  type ResolvedTextTone,
  type TextToneCapture,
  type TextToneContext,
} from './dom/tone.js'
import { preprocessSlugGlyphs } from './slug/preprocessCore.js'
import {
  createTrueTypeOutlineProvider,
  parseTrueTypeFont,
  type TrueTypeFont,
  type TrueTypeFontSource,
} from './slug/truetype.js'
import { reflowSnapshot, snapGlyph } from './text/reflow.js'
import type {
  ColorGlyphMode,
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSdfStats,
  DomSvgOptions,
  DomTextBackend,
  DomTextLayoutEngine,
  DomTextStats,
  FontStyleSnapshot,
  GlyphBreak,
  GlyphLayout,
  GlyphRequest,
  GlyphShape,
  GlyphShapePath,
  GlyphShapeStroke,
  RectLayout,
  SdfAnimationMode,
  SdfMotionOptions,
  SvgEmojiOutlineProviderOptions,
  SvgToWindfoilOptions,
  TextBlockLayout,
  TextClass,
  TextCss,
  TextDecorationLayout,
  TextToneModel,
  TextToneOptions,
  WindfoilAffine,
  WindfoilBoundingBox,
  WindfoilColorStop,
  WindfoilEmBox,
  WindfoilExtendMode,
  WindfoilForegroundPaint,
  WindfoilGlyphOutline,
  WindfoilGradientBase,
  WindfoilGradientPaint,
  WindfoilLinearGradientPaint,
  WindfoilOutlineLayer,
  WindfoilOutlineProvider,
  WindfoilPaint,
  WindfoilQuadratic,
  WindfoilRadialGradientPaint,
  WindfoilSolidPaint,
  WindfoilSvgLayer,
  WindfoilSvgPaint,
  WindfoilSvgPath,
  WindfoilSvgResult,
  WindfoilSvgSource,
  WindfoilSvgWarning,
  WindfoilSvgWarningCode,
  WindfoilSweepGradientPaint,
} from './types.js'
import { createSvgEmojiOutlineProvider } from './windfoil/emoji.js'
import type {
  WindfoilGlyphHeader,
  WindfoilGlyphSource,
  WindfoilLayerHeader,
  WindfoilPreprocessOptions,
  WindfoilPreprocessResult,
  WindfoilPreprocessStats,
} from './windfoil/outlineValidation.js'
import { svgToWindfoilOutlines } from './windfoil/svg/convert.js'
import { windfoilOutlineFromSvgPaths } from './windfoil/svg/pathConverter.js'
import {
  createTracedOutlineProvider,
  type TracedOutlineOptions,
  type TracedOutlines,
} from './windfoil/tracedOutlines.js'

export {
  backdropCurve,
  collectDomSnapshot,
  createSvgEmojiOutlineProvider,
  createTracedOutlineProvider,
  createTrueTypeOutlineProvider,
  layoutSignatureOf,
  parseTrueTypeFont,
  preprocessSlugGlyphs,
  reflowSnapshot,
  resolveDomTextTone,
  resolveTextTone,
  snapGlyph,
  srgbEncode,
  svgToWindfoilOutlines,
  toneCoverage,
  toneLightness,
  windfoilOutlineFromSvgPaths,
}

export type {
  ColorGlyphMode,
  DomLayoutSnapshot,
  DomSdfStats,
  DomSvgOptions,
  DomTextBackend,
  DomTextLayoutEngine,
  DomTextStats,
  FontStyleSnapshot,
  GlyphBreak,
  GlyphLayout,
  GlyphRequest,
  GlyphShape,
  GlyphShapePath,
  GlyphShapeStroke,
  RectLayout,
  ResolvedTextTone,
  SdfAnimationMode,
  SdfMotionOptions,
  SvgEmojiOutlineProviderOptions,
  SvgToWindfoilOptions,
  TextBlockLayout,
  TextClass,
  TextCss,
  TextDecorationLayout,
  TextToneCapture,
  TextToneContext,
  TextToneModel,
  TextToneOptions,
  TracedOutlineOptions,
  TracedOutlines,
  TrueTypeFont,
  TrueTypeFontSource,
  WindfoilAffine,
  WindfoilBoundingBox,
  WindfoilColorStop,
  WindfoilEmBox,
  WindfoilExtendMode,
  WindfoilForegroundPaint,
  WindfoilGlyphHeader as SlugGlyphHeader,
  WindfoilGlyphOutline,
  WindfoilGlyphSource as SlugGlyphSource,
  WindfoilGradientBase,
  WindfoilGradientPaint,
  WindfoilLayerHeader as SlugLayerHeader,
  WindfoilLinearGradientPaint,
  WindfoilOutlineLayer,
  WindfoilOutlineProvider,
  WindfoilPaint,
  WindfoilPreprocessOptions as PreprocessSlugOptions,
  WindfoilPreprocessResult as PreparedSlugAtlas,
  WindfoilPreprocessStats as SlugPreprocessStats,
  WindfoilQuadratic,
  WindfoilRadialGradientPaint,
  WindfoilSolidPaint,
  WindfoilSvgLayer,
  WindfoilSvgPaint,
  WindfoilSvgPath,
  WindfoilSvgResult,
  WindfoilSvgSource,
  WindfoilSvgWarning,
  WindfoilSvgWarningCode,
  WindfoilSweepGradientPaint,
}

// ============================================================================
// Structural WebGPU Handles (Zero Three.js, Zero @webgpu/types Required)
// ============================================================================

export interface VanillaGpuBuffer {
  readonly label?: string
  readonly size?: number
  readonly usage?: number
  destroy(): void
}

export interface VanillaSlugGpuRenderPass {
  setPipeline(pipeline: unknown): void
  setBindGroup(index: number, bindGroup: unknown): void
  setVertexBuffer(slot: number, buffer: VanillaGpuBuffer, offset?: number, size?: number): void
  draw(
    vertexCount: number,
    instanceCount?: number,
    firstVertex?: number,
    firstInstance?: number,
  ): void
}

export interface VanillaSlugGpuDevice {
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number
    readonly maxBufferSize?: number
    readonly maxVertexBuffers?: number
  }
  createBuffer(descriptor: {
    label?: string
    size: number
    usage: number
    mappedAtCreation?: boolean
  }): VanillaGpuBuffer
  createShaderModule(descriptor: { label?: string; code: string }): unknown
  createRenderPipeline(descriptor: {
    label?: string
    layout: 'auto'
    vertex: {
      module: unknown
      entryPoint: string
      buffers?: readonly {
        arrayStride: number
        stepMode?: 'vertex' | 'instance'
        attributes: readonly {
          shaderLocation: number
          offset: number
          format: string
        }[]
      }[]
    }
    fragment: {
      module: unknown
      entryPoint: string
      targets: readonly {
        format: string
        blend?: {
          color: { srcFactor: string; dstFactor: string; operation?: string }
          alpha: { srcFactor: string; dstFactor: string; operation?: string }
        }
      }[]
    }
    primitive?: { topology?: string; cullMode?: string }
    depthStencil?: {
      format: string
      depthWriteEnabled?: boolean
      depthCompare?: string
    }
    multisample?: { count?: number }
  }): { getBindGroupLayout(index: number): unknown }
  createBindGroup(descriptor: {
    label?: string
    layout: unknown
    entries: readonly { binding: number; resource: unknown }[]
  }): unknown
  readonly queue: {
    writeBuffer(
      buffer: VanillaGpuBuffer,
      bufferOffset: number,
      data: ArrayBufferView,
      dataOffset?: number,
      size?: number,
    ): void
  }
}

export type VanillaSlugGpuDeviceSource =
  | VanillaSlugGpuDevice
  | { readonly device?: VanillaSlugGpuDevice | null | undefined }
  | null
  | undefined

function resolveSlugGpuDevice(source: VanillaSlugGpuDeviceSource): VanillaSlugGpuDevice | null {
  if (!source) return null
  if ('createBuffer' in source && typeof source.createBuffer === 'function') return source
  return 'device' in source ? (source.device ?? null) : null
}

const DEFAULT_BUF_USAGE = {
  COPY_SRC: 4,
  COPY_DST: 8,
  INDEX: 16,
  VERTEX: 32,
  UNIFORM: 64,
  STORAGE: 128,
}
const bufUsageOf = (): typeof DEFAULT_BUF_USAGE =>
  (globalThis as { GPUBufferUsage?: typeof DEFAULT_BUF_USAGE }).GPUBufferUsage ?? DEFAULT_BUF_USAGE

function align4Bytes(byteLength: number): number {
  return Math.max(16, (byteLength + 3) & ~3)
}

function createStorageBuffer(
  device: VanillaSlugGpuDevice,
  label: string,
  data: Float32Array | Uint32Array,
): VanillaGpuBuffer {
  const usage = bufUsageOf()
  const byteLength = align4Bytes(data.byteLength)
  const buffer = device.createBuffer({
    label,
    size: byteLength,
    usage: usage.STORAGE | usage.COPY_DST,
  })
  if (data.byteLength > 0) {
    device.queue.writeBuffer(buffer, 0, data)
  }
  return buffer
}

// ============================================================================
// Pure CPU + WebGPU Slug Curve & Band Storage Builder
// ============================================================================

export interface BuildVanillaSlugAtlasOptions {
  /**
   * Maps a captured CSS font request to quadratic outlines. When omitted and a
   * `document` is available, `buildVanillaSlugAtlas` traces glyphs from the
   * browser's Canvas 2D rendering using `createTracedOutlineProvider`.
   */
  outlineProvider?: WindfoilOutlineProvider
  /** Document used by the built-in Canvas 2D outline tracer when `outlineProvider` is omitted. */
  document?: Document
  /** How to handle `null` outlines: `'skip'` (default for traced outlines) or `'error'`. */
  missingGlyphs?: 'skip' | 'error'
  /** Target monotone-piece count per Slug band. Defaults to `2`. */
  targetPiecesPerBand?: number
  /** Trace resolution in pixels per em when using built-in traced outlines. Defaults to `256`. */
  traceSize?: number
  /** Quadratic curve fit tolerance in trace pixels when using built-in traced outlines. Defaults to `0.25`. */
  traceTolerance?: number
  /** Colour-glyph classification for built-in traced outlines. Defaults to `'emoji'`. */
  colorGlyphs?: ColorGlyphMode
  signal?: AbortSignal
}

export interface VanillaSlugAtlas {
  /** Packed SoA `[p1, p3] | [p2]` `vec2f` control points (`Float32Array`). */
  readonly curves: Float32Array
  /** Packed single-word `uint32` Slug band headers (`Uint32Array`). */
  readonly rows: Uint32Array
  /** Retained GPU storage buffer for `curves` when built with a `GPUDevice`. */
  readonly curvesBuffer?: VanillaGpuBuffer
  /** Retained GPU storage buffer for `rows` when built with a `GPUDevice`. */
  readonly rowsBuffer?: VanillaGpuBuffer
  /** Glyph and shape headers keyed by `GlyphRequest.key`. */
  readonly glyphs: ReadonlyMap<string, WindfoilGlyphHeader>
  /** Keys skipped when `missingGlyphs: 'skip'` is active. */
  readonly skippedKeys: ReadonlySet<string>
  readonly layered: boolean
  readonly stats: WindfoilPreprocessStats
  /** Logical byte length of `curves` + `rows`. */
  readonly byteLength: number
  covers(key: string): boolean
  dispose(): void
}

function makeAbortError(message = 'The Slug operation was aborted'): Error {
  if (typeof DOMException !== 'undefined') return new DOMException(message, 'AbortError')
  const error = new Error(message)
  error.name = 'AbortError'
  return error
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === 'AbortError'
}

export async function buildVanillaSlugAtlas(
  deviceOrRenderer: VanillaSlugGpuDeviceSource,
  requests: readonly GlyphRequest[],
  options: BuildVanillaSlugAtlasOptions = {},
): Promise<VanillaSlugAtlas> {
  const signal = options.signal ?? new AbortController().signal
  signal.throwIfAborted()
  const device = resolveSlugGpuDevice(deviceOrRenderer)

  let provider = options.outlineProvider
  if (provider !== undefined && typeof provider !== 'function') {
    throw new TypeError('buildVanillaSlugAtlas: outlineProvider must be a function')
  }
  if (!provider) {
    const doc =
      options.document ??
      (typeof globalThis.document === 'undefined' ? undefined : globalThis.document)
    if (!doc) {
      throw new Error(
        'buildVanillaSlugAtlas: provide an outlineProvider (e.g. createTrueTypeOutlineProvider) or a DOM document',
      )
    }
    const tracer = createTracedOutlineProvider(doc, {
      ...(options.colorGlyphs === undefined ? {} : { colorGlyphs: options.colorGlyphs }),
      ...(options.traceSize === undefined ? {} : { size: options.traceSize }),
      ...(options.traceTolerance === undefined ? {} : { tolerance: options.traceTolerance }),
    })
    provider = tracer.provider
  }

  const hasShapes = requests.some((request) => request.shape !== undefined)
  const resolved: { request: GlyphRequest; outline: WindfoilGlyphOutline | null }[] = []
  for (const request of requests) {
    signal.throwIfAborted()
    if (request.shape) {
      const shape = request.shape
      if (shape.bitmap || shape.paths.some((path) => path.stroke ?? path.clip)) {
        resolved.push({ request, outline: null })
      } else {
        const svg = svgToWindfoilOutlines(shape.paths, {
          em: { unitsPerEm: 1000, ascent: shape.box[1], descent: 0, advance: shape.box[0] },
          viewBox: [0, 0, shape.box[0], shape.box[1]],
          preserveAspectRatio: 'none',
        })
        resolved.push({
          request,
          outline: svg.warnings.some((w) => w.code === 'evenodd-ambiguous') ? null : svg.outline,
        })
      }
      continue
    }
    const out = await provider(request, signal)
    resolved.push({ request, outline: out })
  }
  signal.throwIfAborted()

  const missing = resolved.filter((item) => item.outline === null)
  const missingMode = options.missingGlyphs ?? (options.outlineProvider ? 'error' : 'skip')
  if (missing.length > 0 && missingMode === 'error') {
    throw new Error(
      `buildVanillaSlugAtlas: outlineProvider returned null for ${JSON.stringify(missing[0]!.request.character)} in ${missing[0]!.request.font.family}`,
    )
  }
  const skippedKeys = new Set(missing.map((item) => item.request.key))

  const needsLayers = resolved.some(
    (item) => item.outline?.layers !== undefined || item.outline?.clipBox !== undefined,
  )
  const layerModule = needsLayers ? await import('./windfoil/layerNormalization.js') : null
  signal.throwIfAborted()

  if (hasShapes) {
    // Inline SVG outlines already carry normalized em boxes.
  }

  const prepared = preprocessSlugGlyphs(
    resolved.filter(
      (item): item is { request: GlyphRequest; outline: WindfoilGlyphOutline } =>
        item.outline !== null,
    ),
    {
      signal,
      ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
      ...(options.targetPiecesPerBand === undefined
        ? {}
        : { targetPiecesPerBand: options.targetPiecesPerBand }),
    },
  )

  let curvesBuffer: VanillaGpuBuffer | undefined
  let rowsBuffer: VanillaGpuBuffer | undefined
  if (device) {
    try {
      curvesBuffer = createStorageBuffer(device, 'ultra-slug-curves', prepared.curves)
      rowsBuffer = createStorageBuffer(device, 'ultra-slug-rows', prepared.rows)
    } catch (error) {
      curvesBuffer?.destroy()
      rowsBuffer?.destroy()
      throw error
    }
  }

  let disposed = false
  const byteLength = prepared.curves.byteLength + prepared.rows.byteLength
  return {
    curves: prepared.curves,
    rows: prepared.rows,
    ...(curvesBuffer ? { curvesBuffer } : {}),
    ...(rowsBuffer ? { rowsBuffer } : {}),
    glyphs: prepared.glyphs,
    skippedKeys,
    layered: prepared.layered,
    stats: prepared.stats,
    byteLength,
    covers(key: string): boolean {
      return prepared.glyphs.has(key) || skippedKeys.has(key)
    },
    dispose(): void {
      if (disposed) return
      disposed = true
      curvesBuffer?.destroy()
      rowsBuffer?.destroy()
    },
  }
}

export { buildVanillaSlugAtlas as buildSlugAtlas }

// ============================================================================
// Pure Typed-Array Instance Packers & In-Place Updaters
// ============================================================================

export const UNIT_QUAD_POSITIONS = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0])
export const UNIT_QUAD_NORMALS = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
export const UNIT_QUAD_INDICES = new Uint16Array([0, 1, 2, 0, 2, 3])

export interface VanillaBounds {
  readonly min: readonly [x: number, y: number, z: number]
  readonly max: readonly [x: number, y: number, z: number]
  readonly center: readonly [x: number, y: number, z: number]
  readonly radius: number
}

export function computeInstanceBounds(
  width: number,
  height: number,
  padding = 0,
  minZ = 0,
  maxZ = 0,
): VanillaBounds {
  const minX = -padding
  const minY = -padding
  const minBoundZ = minZ - padding
  const maxX = width + padding
  const maxY = height + padding
  const maxBoundZ = maxZ + padding
  const cx = (minX + maxX) * 0.5
  const cy = (minY + maxY) * 0.5
  const cz = (minBoundZ + maxBoundZ) * 0.5
  const dx = maxX - cx
  const dy = maxY - cy
  const dz = maxBoundZ - cz
  return {
    min: [minX, minY, minBoundZ],
    max: [maxX, maxY, maxBoundZ],
    center: [cx, cy, cz],
    radius: Math.sqrt(dx * dx + dy * dy + dz * dz),
  }
}

export interface VanillaSlugGlyphInstances {
  count: number
  drawableCount: number
  layered: boolean
  maxSequence: number
  /** `[x0, y0, x1, y1]` per instance in local capture units (`count * 4`). */
  rects: Float32Array
  /** `[x0, y0, x1, y1]` clip box per instance (`count * 4`). */
  clips: Float32Array
  /** Normalized `unorm8` `[r, g, b, a]` per instance (`count * 4`). */
  colors: Uint8Array
  /** `[sequence, z]` or `[sequence, z, switchEm]` per instance (`count * metaItemSize`). */
  metadata: Float32Array
  metaItemSize: 2 | 3
  /** `[b0, b1, b2, b3]` glyph outline box in font units (`count * 4`). */
  glyphBounds: Float32Array
  /** `[rowBase, packedCounts, vBandW, invHBandH]` Slug band parameters (`count * 4`). */
  bands: Float32Array
  /** `[originX, originY, ordinal, paint]` when `layered` is `true`, otherwise `null`. */
  layers: Float32Array | null
  /** `[x0, y0, x1, y1]` per drawable glyph (`drawableCount * 4`), used by decoration packers. */
  glyphRects: Float32Array
  bounds: VanillaBounds
}

export interface VanillaRectInstances {
  count: number
  readonly receiveShadow: boolean
  rects: Float32Array
  colors: Uint8Array
  radii: Float32Array
  depths: Float32Array
  bounds: VanillaBounds
}

export interface VanillaDecorationInstances {
  count: number
  rects: Float32Array
  decorationRects: Float32Array
  decorationIndices: Float32Array
  colors: Uint8Array
  clips: Float32Array
  metadata: Float32Array
  runMotion: Float32Array | null
  bounds: VanillaBounds
}

function byte(value: number): number {
  if (value <= 0) return 0
  if (value >= 1) return 255
  return (value * 255 + 0.5) | 0
}

function metaSize(snapshot: DomLayoutSnapshot): 2 | 3 {
  return snapshot.sizeSwitched || snapshot.glyphs.some((glyph) => glyph.switchEm !== undefined)
    ? 3
    : 2
}

const scratchSlugRect: [number, number, number, number] = [0, 0, 0, 0]

function fillSlugGlyphRect(
  glyph: GlyphLayout,
  header: WindfoilGlyphHeader,
  out: [number, number, number, number] = scratchSlugRect,
): [number, number, number, number] {
  const scale = glyph.fontSize / header.unitsPerEm
  const baseline = glyph.lineBottom + (glyph.baselineOffset ?? -header.descent * scale)
  const bbox = header.bbox
  out[0] = glyph.originX + bbox[0] * scale
  out[1] = baseline + bbox[1] * scale
  out[2] = glyph.originX + bbox[2] * scale
  out[3] = baseline + bbox[3] * scale
  return out
}

function writeSlugLayer(
  glyph: GlyphLayout,
  header: WindfoilGlyphHeader,
  layer: WindfoilGlyphHeader | WindfoilLayerHeader,
  index: number,
  ordinal: number,
  target: VanillaSlugGlyphInstances,
  glyphRect?: readonly [number, number, number, number],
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

  const rects = target.rects
  rects[offset] = ox + b0 * scale
  rects[offset + 1] = baseline + b1 * scale
  rects[offset + 2] = ox + b2 * scale
  rects[offset + 3] = baseline + b3 * scale

  const clips = target.clips
  const clip = glyph.clip
  clips[offset] = clip[0]
  clips[offset + 1] = clip[1]
  clips[offset + 2] = clip[2]
  clips[offset + 3] = clip[3]

  const paint = 'paintKind' in layer ? layer : null
  const rgb = paint?.paintKind === 1 ? paint.rgba : glyph.color
  const colors = target.colors
  colors[offset] = byte(rgb[0])
  colors[offset + 1] = byte(rgb[1])
  colors[offset + 2] = byte(rgb[2])
  colors[offset + 3] = byte(glyph.color[3] * (paint ? paint.rgba[3] : 1))

  const metaOffset = index * target.metaItemSize
  target.metadata[metaOffset] = glyph.sequence
  if (target.metaItemSize > 1) {
    target.metadata[metaOffset + 1] = glyph.z
  }
  if (target.metaItemSize === 3) {
    target.metadata[metaOffset + 2] = glyph.switchEm ?? 0
  }

  const bounds = target.glyphBounds
  bounds[offset] = b0
  bounds[offset + 1] = b1
  bounds[offset + 2] = b2
  bounds[offset + 3] = b3

  const bands = target.bands
  bands[offset] = layer.rowBase
  bands[offset + 1] = layer.bandCount
  bands[offset + 2] = layer.bandH
  bands[offset + 3] = layer.invH

  const layers = target.layers
  if (layers) {
    const rect = glyphRect ?? fillSlugGlyphRect(glyph, header, scratchSlugRect)
    const mo = glyph.motionOrigin
    layers[offset] = mo ? mo[0] : (rect[0] + rect[2]) * 0.5
    layers[offset + 1] = mo ? mo[1] : (rect[1] + rect[3]) * 0.5
    layers[offset + 2] = ordinal
    layers[offset + 3] =
      paint?.paintKind === 2 ? 2 + (paint.paintIndex ?? 0) : (paint?.paintKind ?? 0)
  }
}

function countSlugLayout(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  layered: boolean,
): { instances: number; drawable: number } {
  let instances = 0
  let drawable = 0
  for (const glyph of snapshot.glyphs) {
    const header = glyphs.get(glyph.glyphKey)
    if (header?.monotonePieceCount) {
      drawable++
      instances += layered ? (header.layers?.length ?? 1) : 1
    }
  }
  return { instances, drawable }
}

function populateSlugInstances(
  snapshot: DomLayoutSnapshot,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  target: VanillaSlugGlyphInstances,
): { maxSequence: number; minZ: number; maxZ: number } {
  let instance = 0
  let drawable = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  for (const glyph of snapshot.glyphs) {
    const header = glyphs.get(glyph.glyphKey)
    if (!header?.monotonePieceCount) continue
    const ordinal = glyph.motionOrigin?.[2] ?? drawable
    const rect = fillSlugGlyphRect(glyph, header, scratchSlugRect)
    const rectOffset = drawable * 4
    target.glyphRects[rectOffset] = rect[0]
    target.glyphRects[rectOffset + 1] = rect[1]
    target.glyphRects[rectOffset + 2] = rect[2]
    target.glyphRects[rectOffset + 3] = rect[3]

    if (target.layers && header.layers) {
      for (const layer of header.layers) {
        writeSlugLayer(glyph, header, layer, instance++, ordinal, target, rect)
      }
    } else {
      writeSlugLayer(glyph, header, header.layers?.[0] ?? header, instance++, ordinal, target, rect)
    }
    drawable++
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  return { maxSequence, minZ, maxZ }
}

export function packSlugGlyphInstances(
  snapshot: DomLayoutSnapshot,
  atlas: Pick<VanillaSlugAtlas, 'glyphs' | 'layered'>,
  motionPadding = 0,
): VanillaSlugGlyphInstances {
  const layered = atlas.layered || snapshot.glyphs.some((glyph) => !!glyph.motionOrigin)
  const { instances: count, drawable } = countSlugLayout(snapshot, atlas.glyphs, layered)
  const metaItemSize = metaSize(snapshot)
  const out: VanillaSlugGlyphInstances = {
    count,
    drawableCount: drawable,
    layered,
    maxSequence: 0,
    rects: new Float32Array(count * 4),
    clips: new Float32Array(count * 4),
    colors: new Uint8Array(count * 4),
    metadata: new Float32Array(count * metaItemSize),
    metaItemSize,
    glyphBounds: new Float32Array(count * 4),
    bands: new Float32Array(count * 4),
    layers: layered ? new Float32Array(count * 4) : null,
    glyphRects: new Float32Array(drawable * 4),
    bounds: computeInstanceBounds(snapshot.width, snapshot.height, motionPadding, 0, 0),
  }
  const { maxSequence, minZ, maxZ } = populateSlugInstances(snapshot, atlas.glyphs, out)
  out.maxSequence = maxSequence
  out.bounds = computeInstanceBounds(snapshot.width, snapshot.height, motionPadding, minZ, maxZ)
  return out
}

export function updateSlugGlyphInstances(
  instances: VanillaSlugGlyphInstances,
  snapshot: DomLayoutSnapshot,
  atlas: Pick<VanillaSlugAtlas, 'glyphs' | 'layered'>,
  motionPadding = 0,
): number | null {
  const layered = atlas.layered || snapshot.glyphs.some((glyph) => !!glyph.motionOrigin)
  if (layered !== instances.layered || metaSize(snapshot) !== instances.metaItemSize) return null
  const { instances: count, drawable } = countSlugLayout(snapshot, atlas.glyphs, layered)
  if (count !== instances.count || drawable !== instances.drawableCount) return null
  const { maxSequence, minZ, maxZ } = populateSlugInstances(snapshot, atlas.glyphs, instances)
  instances.maxSequence = maxSequence
  instances.bounds = computeInstanceBounds(
    snapshot.width,
    snapshot.height,
    motionPadding,
    minZ,
    maxZ,
  )
  return maxSequence
}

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

function decorationRecords(
  snapshot: DomLayoutSnapshot,
  drawable: (key: string) => boolean,
): readonly DecorationRecord[] {
  const glyphs = snapshot.glyphs
  const records: DecorationRecord[] = []
  if (!glyphs.some((glyph) => glyph.decorations?.length)) return records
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
  return records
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

// ============================================================================
// Standalone Raw WGSL Dual-Ray Slug Shader & WebGPU Pipeline Helper
// ============================================================================

/**
 * Standalone WGSL vertex + fragment shader implementing Ultra-Text's dual-ray
 * SoA GPU Slug evaluator (`slugVert` + `slugFrag`) with perspective-safe
 * Jacobian quad skirting, single-word packed band headers, De Casteljau clipped
 * endpoint early-out, and Lengyel ray reliability weighting.
 *
 * Bind group 0 layout:
 * - `@binding(0) var<uniform> slugUniforms: SlugUniforms` (96 bytes: `mvp`, `viewportAndSkirt`, `tintAndFlags`)
 * - `@binding(1) var<storage, read> slugCurves: array<vec2f>`
 * - `@binding(2) var<storage, read> slugRows: array<u32>`
 *
 * Draw call: `pass.draw(6, instances.count)` (6 vertices generated procedurally per instance).
 */
export const SLUG_WGSL = /* wgsl */ `
struct SlugUniforms {
  mvp: mat4x4f,
  viewportAndSkirt: vec4f,
  tintAndFlags: vec4f,
}

@group(0) @binding(0) var<uniform> slugUniforms: SlugUniforms;
@group(0) @binding(1) var<storage, read> slugCurves: array<vec2f>;
@group(0) @binding(2) var<storage, read> slugRows: array<u32>;

struct SlugVSIn {
  @builtin(vertex_index) vertexIndex: u32,
  @location(0) rect: vec4f,
  @location(1) clip: vec4f,
  @location(2) color: vec4f,
  @location(3) glyphBounds: vec4f,
  @location(4) rawBand: vec4f,
  @location(5) sdfMeta: vec4f,
}

struct SlugVSOut {
  @builtin(position) position: vec4f,
  @location(0) glyphPos: vec2f,
  @location(1) localPos: vec2f,
  @location(2) @interpolate(flat, either) clip: vec4f,
  @location(3) @interpolate(flat, either) color: vec4f,
  @location(4) @interpolate(flat, either) band: vec4f,
  @location(5) @interpolate(flat, either) bandOrigin: vec4f,
}

fn slug_vertex_skirt(
  mvp: mat4x4f,
  viewport: vec2f,
  quad: vec2f,
  position: vec2f,
  depth: f32,
  skirt: f32,
) -> vec2f {
  let colX = mvp[0];
  let colY = mvp[1];
  let clip = mvp * vec4f(position, depth, 1.0);
  let safeW = max(clip.w, 1e-6);
  let sx = (colX.xy * safeW - clip.xy * colX.w) * viewport;
  let sy = (colY.xy * safeW - clip.xy * colY.w) * viewport;
  let absDet = max(abs(fma(sx.x, sy.y, -sx.y * sy.x)), 1e-20);
  let u = fma(quad, vec2f(2.0), vec2f(-1.0)) * vec2f(length(sy), length(sx)) * (skirt * 2.0 * safeW * safeW);
  let mult = max(clip.w, 0.0) / max(fma(-u.x, colX.w, fma(-u.y, colY.w, absDet * clip.w)), absDet * safeW * 0.0625);
  return u * mult;
}

@vertex
fn slugVert(input: SlugVSIn) -> SlugVSOut {
  let vi = input.vertexIndex;
  let quad = vec2f(
    select(0.0, 1.0, (vi == 1u) || (vi == 2u) || (vi == 4u)),
    select(0.0, 1.0, (vi >= 2u) && (vi != 3u)),
  );
  let baseLocal = mix(input.rect.xy, input.rect.zw, quad);
  let depth = input.sdfMeta.y;
  let viewport = max(slugUniforms.viewportAndSkirt.xy, vec2f(1.0));
  let skirt = slugUniforms.viewportAndSkirt.z;
  let localOffset = slug_vertex_skirt(slugUniforms.mvp, viewport, quad, baseLocal, depth, skirt);
  let expandedLocal = baseLocal + localOffset;
  let localSize = max(input.rect.zw - input.rect.xy, vec2f(1e-6));
  let boundsSize = input.glyphBounds.zw - input.glyphBounds.xy;

  let packedCounts = u32(input.rawBand.y);
  let hBandCount = packedCounts & 255u;
  let vBandCount = packedCounts >> 8u;

  var out: SlugVSOut;
  out.position = slugUniforms.mvp * vec4f(expandedLocal, depth, 1.0);
  out.glyphPos = input.glyphBounds.xy + boundsSize * (quad + localOffset / localSize);
  out.localPos = expandedLocal;
  out.clip = input.clip;
  out.color = vec4f(input.color.rgb * slugUniforms.tintAndFlags.rgb, input.color.a * slugUniforms.viewportAndSkirt.w);
  out.band = vec4f(input.rawBand.x, input.rawBand.x + f32(hBandCount), input.rawBand.z, input.rawBand.w);
  out.bandOrigin = vec4f(
    -input.glyphBounds.y * input.rawBand.w,
    input.glyphBounds.z * input.rawBand.z,
    f32(max(hBandCount, 1u) - 1u),
    f32(max(vBandCount, 1u) - 1u),
  );
  return out;
}

fn slug_pixel_metrics_auto(p: vec2f) -> vec4f {
  let dx = dpdx(p);
  let dy = dpdy(p);
  let lenSq = max(vec2f(fma(dx.x, dx.x, dy.x * dy.x), fma(dx.y, dx.y, dy.y * dy.y)), vec2f(1e-18));
  let inv = inverseSqrt(lenSq);
  return vec4f(lenSq * (inv * 0.5), inv);
}

fn slug_band_active(packedRow: u32, span: vec2f) -> bool {
  return (packedRow & 63u) > 0u && span.x > f32((packedRow >> 6u) & 15u) && span.y > f32((packedRow >> 10u) & 3u);
}

fn slug_solve_straddle(c1: vec2f, c2: vec2f, c3: vec2f, xLo: f32, dy1: f32, s: f32, invDiam: f32) -> vec2f {
  let b = c1 - c2;
  let a = (c3 - c2) + b;
  let d = sqrt(max(fma(-a.y, dy1, b.y * b.y), 1e-24));
  let t = dy1 / fma(s, d, b.y);
  let u = saturate(fma(fma(a.x, t, -2.0 * b.x), t, c1.x - xLo) * invDiam);
  return vec2f(s * u, fma(-u, u, u));
}

fn slug_gather_ray(
  rowBase: u32,
  maxBand: f32,
  bf: f32,
  uSpan: vec2f,
  rc: vec2f,
  halfPx: f32,
  invDiam: f32,
) -> vec2f {
  var cw = vec2f(0.0);
  if (bf >= -1e-4 && bf <= maxBand + 1.0001) {
    let bi = u32(clamp(bf, 0.0, maxBand));
    let packedRow = slugRows[rowBase + bi];
    if (slug_band_active(packedRow, uSpan)) {
      let count = packedRow & 63u;
      let start = packedRow >> 12u;
      let c2Base = start + (count << 1u);
      let xLo = rc.x - halfPx;
      let xHi = rc.x + halfPx;
      for (var i = 0u; i < count; i++) {
        let base = start + (i << 1u);
        let c1 = slugCurves[base];
        let c3 = slugCurves[base + 1u];
        if (max(c1.x, c3.x) <= xLo) {
          break;
        }
        let dy1 = c1.y - rc.y;
        let dy3 = c3.y - rc.y;
        let u1 = bitcast<u32>(dy1);
        let u3 = bitcast<u32>(dy3);
        if ((u1 ^ u3) < 0x80000000u) {
          continue;
        }
        let s = bitcast<f32>((u1 & 0x80000000u) | 0x3f800000u);
        if (min(c1.x, c3.x) >= xHi) {
          cw.x += s;
          continue;
        }
        let c2 = slugCurves[c2Base + i];
        let hit = slug_solve_straddle(c1, c2, c3, xLo, dy1, s, invDiam);
        cw.x += hit.x;
        cw.y = max(cw.y, hit.y);
      }
    }
  }
  return cw;
}

fn slug_combine_rays(xc: vec2f, yc: vec2f) -> f32 {
  let ax = abs(xc.x);
  let ay = abs(yc.x);
  let wx = xc.y * xc.y;
  let wy = yc.y * yc.y;
  let weighted = fma(ax, wx, ay * wy) / max(wx + wy, 1e-12);
  return saturate(max(weighted, min(ax, ay)));
}

@fragment
fn slugFrag(input: SlugVSOut) -> @location(0) vec4f {
  if (
    input.localPos.x < input.clip.x ||
    input.localPos.x > input.clip.z ||
    input.localPos.y < input.clip.y ||
    input.localPos.y > input.clip.w
  ) {
    discard;
  }
  let metrics = slug_pixel_metrics_auto(input.glyphPos);
  let center = input.glyphPos;
  let bf = vec2f(
    fma(center.y, input.band.w, input.bandOrigin.x),
    input.bandOrigin.y - center.x * input.band.z,
  );
  let totalBands = input.bandOrigin.zw + vec2f(1.0);
  let scale4 = vec2f(4.0) / totalBands;
  let halfBand = vec2f(metrics.y * input.band.w, metrics.x * input.band.z) + vec2f(1e-4);
  let spanA = (bf + halfBand) * scale4;
  let spanB = (totalBands - bf + halfBand) * scale4;
  let xc = slug_gather_ray(
    u32(input.band.x),
    input.bandOrigin.z,
    bf.x,
    vec2f(spanB.y * 4.0, spanA.y),
    center,
    metrics.x,
    metrics.z,
  );
  let yc = slug_gather_ray(
    u32(input.band.y),
    input.bandOrigin.w,
    bf.y,
    vec2f(spanA.x * 4.0, spanB.x),
    vec2f(center.y, -center.x),
    metrics.y,
    metrics.w,
  );
  let coverage = slug_combine_rays(xc, yc);
  let alpha = coverage * input.color.a;
  if (alpha < 0.001953125) {
    discard;
  }
  return vec4f(input.color.rgb * alpha, alpha);
}
`

export interface VanillaSlugPipelineOptions {
  /** Color target format (e.g. `navigator.gpu.getPreferredCanvasFormat()`). Defaults to `'bgra8unorm'`. */
  format?: string
  /** Optional depth-stencil attachment format. */
  depthFormat?: string
  depthWriteEnabled?: boolean
  depthCompare?: string
  sampleCount?: number
  cullMode?: 'none' | 'front' | 'back'
  metaItemSize?: 1 | 2 | 3
}

export interface VanillaSlugGpuInstances {
  readonly count: number
  readonly rects: VanillaGpuBuffer
  readonly clips: VanillaGpuBuffer
  readonly colors: VanillaGpuBuffer
  readonly glyphBounds: VanillaGpuBuffer
  readonly bands: VanillaGpuBuffer
  readonly metadata: VanillaGpuBuffer
  update(instances: VanillaSlugGlyphInstances): void
  dispose(): void
}

export interface VanillaSlugDrawUniforms {
  /** Column-major `4x4` model-view-projection matrix (`Float32Array` of 16 floats). */
  mvp: ArrayLike<number>
  viewportWidth: number
  viewportHeight: number
  /** Quad AA skirt in device pixels. Defaults to `0.75`. */
  skirtPx?: number
  opacity?: number
  tint?: readonly [r: number, g: number, b: number]
}

export interface VanillaSlugPipeline {
  readonly pipeline: { getBindGroupLayout(index: number): unknown }
  readonly uniformBuffer: VanillaGpuBuffer
  writeUniforms(uniforms: VanillaSlugDrawUniforms): void
  createBindGroup(atlas: Pick<VanillaSlugAtlas, 'curvesBuffer' | 'rowsBuffer'>): unknown
  draw(
    pass: VanillaSlugGpuRenderPass,
    bindGroup: unknown,
    gpuInstances: VanillaSlugGpuInstances,
  ): void
  dispose(): void
}

/** Uploads packed `VanillaSlugGlyphInstances` into 6 instanced `GPUBuffer`s for `SLUG_WGSL`. */
export function uploadSlugGlyphBuffers(
  device: VanillaSlugGpuDevice,
  instances: VanillaSlugGlyphInstances,
): VanillaSlugGpuInstances {
  const usage = bufUsageOf()
  const vtxUsage = usage.VERTEX | usage.COPY_DST
  const make = (label: string, view: ArrayBufferView): VanillaGpuBuffer => {
    const buffer = device.createBuffer({
      label,
      size: align4Bytes(view.byteLength),
      usage: vtxUsage,
    })
    if (view.byteLength > 0) device.queue.writeBuffer(buffer, 0, view)
    return buffer
  }
  const expandMeta = (src: VanillaSlugGlyphInstances): Float32Array => {
    if (src.metaItemSize >= 2) return src.metadata
    const padded = new Float32Array(src.count * 2)
    for (let i = 0; i < src.count; i++) padded[i * 2] = src.metadata[i] ?? 0
    return padded
  }
  const rects = make('ultra-slug-rects', instances.rects)
  const clips = make('ultra-slug-clips', instances.clips)
  const colors = make('ultra-slug-colors', instances.colors)
  const glyphBounds = make('ultra-slug-bounds', instances.glyphBounds)
  const bands = make('ultra-slug-bands', instances.bands)
  const metadata = make('ultra-slug-meta', expandMeta(instances))
  let count = instances.count
  let disposed = false
  return {
    get count(): number {
      return count
    },
    rects,
    clips,
    colors,
    glyphBounds,
    bands,
    metadata,
    update(next: VanillaSlugGlyphInstances): void {
      if (disposed) return
      count = next.count
      if (next.rects.byteLength > 0) device.queue.writeBuffer(rects, 0, next.rects)
      if (next.clips.byteLength > 0) device.queue.writeBuffer(clips, 0, next.clips)
      if (next.colors.byteLength > 0) device.queue.writeBuffer(colors, 0, next.colors)
      if (next.glyphBounds.byteLength > 0)
        device.queue.writeBuffer(glyphBounds, 0, next.glyphBounds)
      if (next.bands.byteLength > 0) device.queue.writeBuffer(bands, 0, next.bands)
      const nextMeta = expandMeta(next)
      if (nextMeta.byteLength > 0) device.queue.writeBuffer(metadata, 0, nextMeta)
    },
    dispose(): void {
      if (disposed) return
      disposed = true
      rects.destroy()
      clips.destroy()
      colors.destroy()
      glyphBounds.destroy()
      bands.destroy()
      metadata.destroy()
    },
  }
}

/** Creates a ready-to-draw premultiplied-alpha WebGPU render pipeline for `SLUG_WGSL`. */
export function createVanillaSlugPipeline(
  device: VanillaSlugGpuDevice,
  options: VanillaSlugPipelineOptions = {},
): VanillaSlugPipeline {
  const usage = bufUsageOf()
  const format = options.format ?? 'bgra8unorm'
  const metaStride = (options.metaItemSize ?? 2) * 4
  const module = device.createShaderModule({ label: 'ultra-slug-wgsl', code: SLUG_WGSL })
  const pipeline = device.createRenderPipeline({
    label: 'ultra-slug-pipeline',
    layout: 'auto',
    vertex: {
      module,
      entryPoint: 'slugVert',
      buffers: [
        {
          arrayStride: 16,
          stepMode: 'instance',
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: 16,
          stepMode: 'instance',
          attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: 4,
          stepMode: 'instance',
          attributes: [{ shaderLocation: 2, offset: 0, format: 'unorm8x4' }],
        },
        {
          arrayStride: 16,
          stepMode: 'instance',
          attributes: [{ shaderLocation: 3, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: 16,
          stepMode: 'instance',
          attributes: [{ shaderLocation: 4, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: metaStride,
          stepMode: 'instance',
          attributes: [
            {
              shaderLocation: 5,
              offset: 0,
              format: options.metaItemSize === 1 ? 'float32' : 'float32x2',
            },
          ],
        },
      ],
    },
    fragment: {
      module,
      entryPoint: 'slugFrag',
      targets: [
        {
          format,
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        },
      ],
    },
    primitive: { topology: 'triangle-list', cullMode: options.cullMode ?? 'none' },
    ...(options.depthFormat
      ? {
          depthStencil: {
            format: options.depthFormat,
            depthWriteEnabled: options.depthWriteEnabled ?? false,
            depthCompare: options.depthCompare ?? 'less-equal',
          },
        }
      : {}),
    ...(options.sampleCount === undefined ? {} : { multisample: { count: options.sampleCount } }),
  })

  const uniformData = new Float32Array(24)
  const uniformBuffer = device.createBuffer({
    label: 'ultra-slug-uniforms',
    size: uniformData.byteLength,
    usage: usage.UNIFORM | usage.COPY_DST,
  })
  let disposed = false

  return {
    pipeline,
    uniformBuffer,
    writeUniforms(uniforms: VanillaSlugDrawUniforms): void {
      if (disposed) return
      for (let i = 0; i < 16; i++) uniformData[i] = uniforms.mvp[i] ?? 0
      uniformData[16] = uniforms.viewportWidth
      uniformData[17] = uniforms.viewportHeight
      uniformData[18] = uniforms.skirtPx ?? 0.75
      uniformData[19] = uniforms.opacity ?? 1
      uniformData[20] = uniforms.tint?.[0] ?? 1
      uniformData[21] = uniforms.tint?.[1] ?? 1
      uniformData[22] = uniforms.tint?.[2] ?? 1
      uniformData[23] = 0
      device.queue.writeBuffer(uniformBuffer, 0, uniformData)
    },
    createBindGroup(atlas: Pick<VanillaSlugAtlas, 'curvesBuffer' | 'rowsBuffer'>): unknown {
      if (!atlas.curvesBuffer || !atlas.rowsBuffer) {
        throw new Error(
          'createVanillaSlugPipeline.createBindGroup: atlas has no GPU storage buffers; pass a GPUDevice to buildVanillaSlugAtlas',
        )
      }
      return device.createBindGroup({
        label: 'ultra-slug-bind-group',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: { buffer: atlas.curvesBuffer } },
          { binding: 2, resource: { buffer: atlas.rowsBuffer } },
        ],
      })
    },
    draw(
      pass: VanillaSlugGpuRenderPass,
      bindGroup: unknown,
      gpuInstances: VanillaSlugGpuInstances,
    ): void {
      if (gpuInstances.count === 0) return
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.setVertexBuffer(0, gpuInstances.rects)
      pass.setVertexBuffer(1, gpuInstances.clips)
      pass.setVertexBuffer(2, gpuInstances.colors)
      pass.setVertexBuffer(3, gpuInstances.glyphBounds)
      pass.setVertexBuffer(4, gpuInstances.bands)
      pass.setVertexBuffer(5, gpuInstances.metadata)
      pass.draw(6, gpuInstances.count)
    },
    dispose(): void {
      if (disposed) return
      disposed = true
      uniformBuffer.destroy()
    },
  }
}

// ============================================================================
// Retained Engine-Agnostic Controllers: VanillaDomSlug & VanillaSlugText
// ============================================================================

export type VanillaSlugChangeReason = 'create' | 'rebuild' | 'reflow' | 'motion' | 'dispose'

export interface VanillaDomSlugRebuildOptions {
  outlines?: boolean
  atlas?: boolean
  signal?: AbortSignal
}

export interface VanillaDomSlugOptions {
  colorGlyphs?: ColorGlyphMode
  svg?: boolean | DomSvgOptions
  tone?: TextToneOptions | false
  layoutEngine?: DomTextLayoutEngine
  textSelector?: string
  rectSelector?: string
  ignoreSelector?: string
  includeRootBackground?: boolean
  extraGlyphs?: string
  pixelsPerUnit?: number
  pixelSnap?: boolean
  textDepth?: number
  rectDepth?: number
  panelDepth?: number
  cjkLineBreaking?: boolean
  rtlReflow?: boolean
  reshape?: (text: string) => string
  selectable?: boolean
  motion?: SdfMotionOptions
  reflowable?: boolean
  observe?: boolean
  signal?: AbortSignal
  onError?: (error: unknown) => void
  outlineProvider?: WindfoilOutlineProvider
  missingGlyphs?: 'skip' | 'error'
  targetPiecesPerBand?: number
  traceSize?: number
  traceTolerance?: number
  /** Optional shared `VanillaSlugAtlas` across multiple `VanillaDomSlug` instances. */
  sharedAtlas?: VanillaSlugAtlas
  /** Called after initial creation, rebuild, reflow, motion update, or disposal. */
  onChange?: (instance: VanillaDomSlug, reason: VanillaSlugChangeReason) => void
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function linkAbortSignals(...signals: (AbortSignal | undefined)[]): [AbortController, () => void] {
  const controller = new AbortController()
  const active = signals.filter((signal): signal is AbortSignal => signal !== undefined)
  for (const signal of active) {
    if (signal.aborted) {
      controller.abort(signal.reason ?? makeAbortError())
      return [controller, (): void => undefined]
    }
  }
  const listeners = active.map((signal) => {
    const onAbort = (): void => {
      controller.abort(signal.reason ?? makeAbortError())
    }
    signal.addEventListener('abort', onAbort, { once: true })
    return [signal, onAbort] as const
  })
  return [
    controller,
    (): void => {
      for (const [signal, onAbort] of listeners) {
        signal.removeEventListener('abort', onAbort)
      }
    },
  ]
}

async function waitForDocumentFonts(document: Document, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted()
  const fonts = document.fonts as FontFaceSet | undefined
  if (!fonts) return
  if (!signal) {
    await Promise.resolve(fonts.ready)
    return
  }
  await new Promise<void>((resolve, reject) => {
    const onAbort = (): void => {
      reject(
        signal.reason instanceof Error
          ? signal.reason
          : makeAbortError(String(signal.reason ?? '')),
      )
    }
    signal.addEventListener('abort', onAbort, { once: true })
    void Promise.resolve(fonts.ready).then(
      () => {
        signal.removeEventListener('abort', onAbort)
        resolve()
      },
      (error: unknown) => {
        signal.removeEventListener('abort', onAbort)
        reject(error instanceof Error ? error : new Error(String(error)))
      },
    )
  })
}

export class VanillaDomSlug {
  readonly element: HTMLElement
  readonly device: VanillaSlugGpuDevice | null
  readonly options: Readonly<VanillaDomSlugOptions>

  glyphs!: VanillaSlugGlyphInstances
  plainRects: VanillaRectInstances | null = null
  litRects: VanillaRectInstances | null = null
  decorations: VanillaDecorationInstances | null = null
  tone: ResolvedTextTone | null = null
  motion: Required<SdfMotionOptions>

  #a!: VanillaSlugAtlas
  #s: DomLayoutSnapshot | null = null
  #as = ''
  #ls = ''
  #o = true
  #st!: DomSdfStats
  #to: TracedOutlines | null = null
  #ro: ResizeObserver | null = null
  #mo: MutationObserver | null = null
  #uf: (() => void) | null = null
  #f: number | null = null
  #ac: AbortController | null = null
  #rv = 0
  #av = 0
  #sel = false
  #d = false
  #cbs = new Set<(instance: VanillaDomSlug, reason: VanillaSlugChangeReason) => void>()

  protected constructor(
    element: HTMLElement,
    deviceOrRenderer: VanillaSlugGpuDeviceSource,
    options: VanillaDomSlugOptions,
  ) {
    this.element = element
    this.device = resolveSlugGpuDevice(deviceOrRenderer)
    this.options = Object.freeze({ ...options })
    this.motion = {
      enabled: options.motion?.enabled ?? true,
      mode: options.motion?.mode ?? 'slide-up',
      strength: Math.max(0, options.motion?.strength ?? 18),
      speed: Math.max(0, options.motion?.speed ?? 1.35),
      stagger: Math.max(0, options.motion?.stagger ?? 0.045),
    }
    if (options.onChange) this.#cbs.add(options.onChange)
  }

  static async create(
    element: HTMLElement,
    deviceOrRenderer?: VanillaSlugGpuDeviceSource,
    options: VanillaDomSlugOptions = {},
  ): Promise<VanillaDomSlug> {
    if (!element.isConnected) {
      throw new Error('VanillaDomSlug.create requires a connected HTMLElement')
    }
    options.signal?.throwIfAborted()
    const instance = new VanillaDomSlug(element, deviceOrRenderer, options)
    try {
      instance.applySelectableAttribute()
      await instance.rebuild(options.signal ? { signal: options.signal } : {})
      instance.setupObservers()
      instance.notify('create')
      return instance
    } catch (error) {
      instance.dispose()
      throw error
    }
  }

  get atlas(): VanillaSlugAtlas {
    return this.#a
  }

  /** Alias for `element` matching `DomSlug.source`. */
  get source(): HTMLElement {
    return this.element
  }

  get stats(): Readonly<DomSdfStats> {
    return this.#st
  }

  get snapshot(): DomLayoutSnapshot | null {
    return this.#s
  }

  get width(): number {
    return this.#s?.width ?? 0
  }

  get height(): number {
    return this.#s?.height ?? 0
  }

  get isDisposed(): boolean {
    return this.#d
  }

  subscribe(
    listener: (instance: VanillaDomSlug, reason: VanillaSlugChangeReason) => void,
  ): () => void {
    this.#cbs.add(listener)
    return (): void => {
      this.#cbs.delete(listener)
    }
  }

  reflow(width: number): this {
    if (this.#d) throw new Error('Cannot reflow a disposed VanillaDomSlug instance')
    if (this.options.reflowable !== true || !this.#s) {
      throw new Error('VanillaDomSlug.reflow requires { reflowable: true } at creation time')
    }
    if (!Number.isFinite(width) || width <= 0) {
      throw new RangeError('VanillaDomSlug.reflow: width must be a positive finite number')
    }
    const geometryStart = nowMs()
    const nextSnapshot = reflowSnapshot(this.#s, width)
    const motionPadding = Math.max(0, this.motion.strength)
    if (updateSlugGlyphInstances(this.glyphs, nextSnapshot, this.#a, motionPadding) === null) {
      this.glyphs = packSlugGlyphInstances(nextSnapshot, this.#a, motionPadding)
    }
    if (this.decorations) {
      const drawable = (key: string): boolean =>
        (this.#a.glyphs.get(key)?.monotonePieceCount ?? 0) > 0
      if (
        !updateDecorationInstances(
          this.decorations,
          nextSnapshot,
          this.glyphs.glyphRects,
          drawable,
          motionPadding,
        )
      ) {
        this.decorations = packDecorationInstances(
          nextSnapshot,
          this.glyphs.glyphRects,
          drawable,
          motionPadding,
        )
      }
    }
    const geometryBuildMs = nowMs() - geometryStart
    this.#s = nextSnapshot
    this.#ls = ''
    const draws =
      (this.plainRects ? 1 : 0) +
      (this.litRects ? 1 : 0) +
      (this.glyphs.count > 0 ? 1 : 0) +
      (this.decorations ? 1 : 0)
    this.#st = Object.freeze({
      ...this.#st,
      atlasBuildMs: 0,
      layoutReadMs: 0,
      geometryBuildMs,
      lines: nextSnapshot.lineCount,
      draws,
    })
    this.notify('reflow')
    return this
  }

  setMotion(motion: SdfMotionOptions): this {
    if (this.#d) return this
    const previousStrength = this.motion.strength
    this.motion = {
      enabled: motion.enabled ?? this.motion.enabled,
      mode: motion.mode ?? this.motion.mode,
      strength: Math.max(0, motion.strength ?? this.motion.strength),
      speed: Math.max(0, motion.speed ?? this.motion.speed),
      stagger: Math.max(0, motion.stagger ?? this.motion.stagger),
    }
    if (this.motion.strength !== previousStrength && this.#s) {
      let minZ = 0
      let maxZ = 0
      for (const glyph of this.#s.glyphs) {
        if (glyph.z < minZ) minZ = glyph.z
        if (glyph.z > maxZ) maxZ = glyph.z
      }
      this.glyphs.bounds = computeInstanceBounds(
        this.#s.width,
        this.#s.height,
        this.motion.strength,
        minZ,
        maxZ,
      )
    }
    this.notify('motion')
    return this
  }

  async rebuild(rebuildOptions: VanillaDomSlugRebuildOptions = {}): Promise<this> {
    if (this.#d) throw new Error('Cannot rebuild a disposed VanillaDomSlug instance')
    if (!this.element.isConnected) {
      throw new Error('Cannot rebuild VanillaDomSlug when the source element is disconnected')
    }

    const version = ++this.#rv
    this.#ac?.abort(makeAbortError())
    const [controller, unlinkSignals] = linkAbortSignals(this.options.signal, rebuildOptions.signal)
    this.#ac = controller
    const { signal } = controller
    const forceOutlines = rebuildOptions.outlines === true || rebuildOptions.atlas === true

    let nextAtlas: VanillaSlugAtlas | undefined
    let nextOwnsAtlas = true

    try {
      await waitForDocumentFonts(this.element.ownerDocument, signal)
      signal.throwIfAborted()

      const opts = this.options
      const sharedAtlas = opts.sharedAtlas
      const currentAtlas = this.#a as VanillaSlugAtlas | undefined

      const layoutStart = nowMs()
      const snapshotOptions: DomSdfOptions = {
        ...(opts.colorGlyphs === undefined ? {} : { colorGlyphs: opts.colorGlyphs }),
        ...(opts.svg === undefined ? {} : { svg: opts.svg }),
        ...(opts.tone === undefined ? {} : { tone: opts.tone }),
        ...(opts.layoutEngine === undefined ? {} : { layoutEngine: opts.layoutEngine }),
        ...(opts.textSelector === undefined ? {} : { textSelector: opts.textSelector }),
        ...(opts.rectSelector === undefined ? {} : { rectSelector: opts.rectSelector }),
        ...(opts.ignoreSelector === undefined ? {} : { ignoreSelector: opts.ignoreSelector }),
        ...(opts.includeRootBackground === undefined
          ? {}
          : { includeRootBackground: opts.includeRootBackground }),
        ...(opts.extraGlyphs === undefined ? {} : { extraGlyphs: opts.extraGlyphs }),
        ...(opts.pixelsPerUnit === undefined ? {} : { pixelsPerUnit: opts.pixelsPerUnit }),
        ...(opts.pixelSnap === undefined ? {} : { pixelSnap: opts.pixelSnap }),
        ...(opts.textDepth === undefined ? {} : { textDepth: opts.textDepth }),
        ...(opts.rectDepth === undefined ? {} : { rectDepth: opts.rectDepth }),
        ...(opts.panelDepth === undefined ? {} : { panelDepth: opts.panelDepth }),
        ...(opts.cjkLineBreaking === undefined ? {} : { cjkLineBreaking: opts.cjkLineBreaking }),
        ...(opts.rtlReflow === undefined ? {} : { rtlReflow: opts.rtlReflow }),
        ...(opts.reshape === undefined ? {} : { reshape: opts.reshape }),
        ...(opts.reflowable === undefined ? {} : { reflowable: opts.reflowable }),
        signal,
      }
      const snapshot = await collectDomSnapshot(this.element, snapshotOptions)
      const layoutReadMs = nowMs() - layoutStart
      signal.throwIfAborted()
      const nextTone = this.resolveCaptureTone(snapshot)

      const canUseSharedAtlas = Boolean(
        !forceOutlines && sharedAtlas && snapshot.requests.every((r) => sharedAtlas.covers(r.key)),
      )
      const canReusePrivateAtlas = Boolean(
        !forceOutlines &&
        !canUseSharedAtlas &&
        currentAtlas &&
        this.#o &&
        (this.#as === snapshot.atlasSignature ||
          snapshot.requests.every((r) => currentAtlas.covers(r.key))),
      )

      const nextLayoutSignature = layoutSignatureOf(snapshot)
      if (this.#ls === '' && this.#s) {
        this.#ls = layoutSignatureOf(this.#s)
      }
      if (
        (canUseSharedAtlas || canReusePrivateAtlas) &&
        this.#ls !== '' &&
        nextLayoutSignature === this.#ls
      ) {
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition
        if (version !== this.#rv || this.#d) throw makeAbortError()
        this.tone = nextTone
        this.#s = snapshot
        this.#st = Object.freeze({
          ...this.#st,
          atlasBuildMs: 0,
          layoutReadMs,
          geometryBuildMs: 0,
        })
        this.notify('rebuild')
        return this
      }

      const atlasStart = nowMs()
      if (canUseSharedAtlas && sharedAtlas) {
        nextAtlas = sharedAtlas
        nextOwnsAtlas = false
      } else if (canReusePrivateAtlas && currentAtlas) {
        nextAtlas = currentAtlas
        nextOwnsAtlas = true
      } else {
        let provider = opts.outlineProvider
        if (!provider) {
          if (!this.#to) {
            this.#to = createTracedOutlineProvider(this.element.ownerDocument, {
              ...(opts.colorGlyphs === undefined ? {} : { colorGlyphs: opts.colorGlyphs }),
              ...(opts.traceSize === undefined ? {} : { size: opts.traceSize }),
              ...(opts.traceTolerance === undefined ? {} : { tolerance: opts.traceTolerance }),
            })
          } else if (forceOutlines) {
            this.#to.clear()
          }
          provider = this.#to.provider
        }
        nextAtlas = await buildVanillaSlugAtlas(this.device, snapshot.requests, {
          outlineProvider: provider,
          missingGlyphs: opts.missingGlyphs ?? (opts.outlineProvider ? 'error' : 'skip'),
          ...(opts.targetPiecesPerBand === undefined
            ? {}
            : { targetPiecesPerBand: opts.targetPiecesPerBand }),
          signal,
        })
        nextOwnsAtlas = true
      }
      const atlasBuildMs = canUseSharedAtlas || canReusePrivateAtlas ? 0 : nowMs() - atlasStart
      signal.throwIfAborted()

      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition
      if (version !== this.#rv || this.#d) throw makeAbortError()

      const resolvedAtlas = nextAtlas
      const geometryStart = nowMs()
      const motionPadding = Math.max(0, this.motion.strength)
      const drawable = (key: string): boolean =>
        (resolvedAtlas.glyphs.get(key)?.monotonePieceCount ?? 0) > 0

      const currentGlyphs = this.glyphs as VanillaSlugGlyphInstances | undefined
      if (
        !currentGlyphs ||
        updateSlugGlyphInstances(currentGlyphs, snapshot, resolvedAtlas, motionPadding) === null
      ) {
        this.glyphs = packSlugGlyphInstances(snapshot, resolvedAtlas, motionPadding)
      }

      if (!this.plainRects || !updateRectInstances(this.plainRects, snapshot, false)) {
        this.plainRects = packRectInstances(snapshot, false)
      }
      if (!this.litRects || !updateRectInstances(this.litRects, snapshot, true)) {
        this.litRects = packRectInstances(snapshot, true)
      }
      if (
        !this.decorations ||
        !updateDecorationInstances(
          this.decorations,
          snapshot,
          this.glyphs.glyphRects,
          drawable,
          motionPadding,
        )
      ) {
        this.decorations = packDecorationInstances(
          snapshot,
          this.glyphs.glyphRects,
          drawable,
          motionPadding,
        )
      }
      const geometryBuildMs = nowMs() - geometryStart

      const previousAtlas = this.#a as VanillaSlugAtlas | undefined
      const previousOwnsAtlas = this.#o
      this.#a = resolvedAtlas
      this.#o = nextOwnsAtlas
      this.tone = nextTone
      this.#s = snapshot
      if (!canUseSharedAtlas && !canReusePrivateAtlas) {
        this.#as = snapshot.atlasSignature
      }
      this.#ls = nextLayoutSignature
      this.#av = version
      this.#to?.retain(snapshot.requests.map((request) => request.key))

      let textGlyphs = 0
      let shapes = 0
      let skipped = 0
      for (const glyph of snapshot.glyphs) {
        if (glyph.shapeGroup !== undefined) shapes++
        else {
          textGlyphs++
          if (resolvedAtlas.skippedKeys.has(glyph.glyphKey)) skipped++
        }
      }
      const draws =
        (this.plainRects ? 1 : 0) +
        (this.litRects ? 1 : 0) +
        (this.glyphs.count > 0 ? 1 : 0) +
        (this.decorations ? 1 : 0)

      this.#st = Object.freeze({
        colorGlyphs: 0,
        shapes,
        fallbackGlyphs: skipped,
        switchableGlyphs: 0,
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        glyphs: textGlyphs,
        rects: snapshot.rects.length,
        lines: snapshot.lineCount,
        draws,
        atlasWidth: 0,
        atlasHeight: 0,
        textBackend: 'slug',
        atlasMode: null,
        textStorageBytes: resolvedAtlas.byteLength,
      })

      if (previousAtlas && previousOwnsAtlas && previousAtlas !== resolvedAtlas) {
        previousAtlas.dispose()
      }
      if (this.#av > 1) this.notify('rebuild')
      return this
    } catch (error) {
      if (nextAtlas && nextOwnsAtlas && nextAtlas !== (this.#a as VanillaSlugAtlas | undefined)) {
        nextAtlas.dispose()
      }
      throw error
    } finally {
      unlinkSignals()
      if (this.#ac === controller) this.#ac = null
    }
  }

  dispose(): void {
    if (this.#d) return
    this.#d = true
    this.#ac?.abort(makeAbortError())
    this.#ac = null
    if (this.#f !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.#f)
      this.#f = null
    }
    this.#ro?.disconnect()
    this.#ro = null
    this.#mo?.disconnect()
    this.#mo = null
    this.#uf?.()
    this.#uf = null
    this.#to?.clear()
    this.#to = null
    if (this.#sel) {
      this.element.classList.remove('sdf-selectable')
      this.#sel = false
    }
    const currentAtlas = this.#a as VanillaSlugAtlas | undefined
    if (currentAtlas && this.#o) {
      currentAtlas.dispose()
    }
    this.#s = null
    this.notify('dispose')
    this.#cbs.clear()
  }

  protected resolveCaptureTone(snapshot: DomLayoutSnapshot): ResolvedTextTone | null {
    return resolveDomTextTone(this.element, this.options.tone, {
      glyphs: snapshot.glyphs,
      rects: snapshot.rects,
      rootRect: this.options.includeRootBackground !== false,
    })
  }

  protected notify(reason: VanillaSlugChangeReason): void {
    for (const listener of this.#cbs) {
      listener(this, reason)
    }
  }

  protected applySelectableAttribute(): void {
    if (this.options.selectable !== true) return
    if (!this.element.classList.contains('sdf-selectable')) {
      this.element.classList.add('sdf-selectable')
      this.#sel = true
    }
  }

  protected setupObservers(): void {
    if (this.options.observe === false || this.#d) return
    const schedule = (forceOutlines = false): void => {
      if (this.#d || this.#f !== null) return
      if (typeof requestAnimationFrame === 'function') {
        this.#f = requestAnimationFrame(() => {
          this.#f = null
          if (this.#d || !this.element.isConnected) return
          void this.rebuild(forceOutlines ? { outlines: true } : {}).catch((error: unknown) => {
            if (!isAbortError(error)) this.options.onError?.(error)
          })
        })
      }
    }
    if (typeof ResizeObserver !== 'undefined') {
      this.#ro = new ResizeObserver(() => schedule(false))
      this.#ro.observe(this.element)
    }
    if (typeof MutationObserver !== 'undefined') {
      this.#mo = new MutationObserver(() => schedule(false))
      this.#mo.observe(this.element, {
        subtree: true,
        childList: true,
        characterData: true,
        attributes: true,
        attributeFilter: ['style', 'class', 'dir', 'lang', 'data-text-depth', 'data-sdf-depth'],
      })
    }
    const fonts = this.element.ownerDocument.fonts as FontFaceSet | undefined
    if (fonts && typeof fonts.addEventListener === 'function') {
      const onFonts = (): void => {
        this.#to?.clear()
        schedule(true)
      }
      fonts.addEventListener('loadingdone', onFonts)
      this.#uf = (): void => {
        fonts.removeEventListener('loadingdone', onFonts)
      }
    }
  }
}

export { VanillaDomSlug as DomSlug, VanillaDomSlug as DomText, VanillaDomSlug as VanillaDomText }

export interface VanillaSlugTextOptions extends VanillaDomSlugOptions {
  device?: VanillaSlugGpuDeviceSource
  renderer?: VanillaSlugGpuDeviceSource
  css?: TextCss
  cssClass?: TextClass
  parent?: HTMLElement
}

function stripTextOnlyOptions(options: VanillaSlugTextOptions): VanillaDomSlugOptions {
  const domOptions: VanillaSlugTextOptions = { ...options }
  delete domOptions.css
  delete domOptions.cssClass
  delete domOptions.parent
  delete domOptions.device
  delete domOptions.renderer
  return domOptions
}

export class VanillaSlugText extends VanillaDomSlug {
  readonly ready: Promise<this>
  readonly #host: HTMLElement
  #t: string

  constructor(text: string, options: VanillaSlugTextOptions = {}) {
    options.signal?.throwIfAborted()
    const [parent, host, source] = createTextSource(text, options)
    parent.append(host)
    try {
      super(
        source,
        options.device ?? options.renderer,
        stripTextOnlyOptions(copyTextOptions(options)),
      )
    } catch (error) {
      host.remove()
      throw error
    }
    this.#host = host
    this.#t = text
    this.ready = this.#p(options.signal)
  }

  async #p(signal?: AbortSignal): Promise<this> {
    try {
      await this.rebuild(signal ? { signal } : {})
      this.setupObservers()
      this.notify('create')
      return this
    } catch (error) {
      this.dispose()
      throw error
    }
  }

  static override create(text: string, options?: VanillaSlugTextOptions): Promise<VanillaSlugText>
  static override create(
    element: HTMLElement,
    deviceOrRenderer?: VanillaSlugGpuDeviceSource,
    options?: VanillaDomSlugOptions,
  ): Promise<VanillaDomSlug>
  static override async create(
    textOrElement: string | HTMLElement,
    optionsOrDevice?: VanillaSlugTextOptions | VanillaSlugGpuDeviceSource,
    maybeOptions?: VanillaDomSlugOptions,
  ): Promise<VanillaDomSlug> {
    if (typeof textOrElement === 'string') {
      const instance = new VanillaSlugText(
        textOrElement,
        (optionsOrDevice as VanillaSlugTextOptions | undefined) ?? {},
      )
      return instance.ready
    }
    return super.create(textOrElement, optionsOrDevice as VanillaSlugGpuDeviceSource, maybeOptions)
  }

  get text(): string {
    return this.#t
  }

  set text(value: string) {
    this.#t = value
    if (!this.isDisposed) this.element.textContent = value
  }

  async setText(value: string, options?: VanillaDomSlugRebuildOptions): Promise<this> {
    this.text = value
    return this.rebuild(options)
  }

  async setCss(css: TextCss | undefined, options?: VanillaDomSlugRebuildOptions): Promise<this> {
    if (!this.isDisposed) {
      this.element.style.cssText =
        css === undefined ? '' : cssDeclarations(this.element.ownerDocument, css)
    }
    return this.rebuild(options)
  }

  async setClass(
    cssClass: TextClass | undefined,
    options?: VanillaDomSlugRebuildOptions,
  ): Promise<this> {
    if (!this.isDisposed) {
      this.element.className = cssClass === undefined ? '' : classNames(cssClass)
    }
    return this.rebuild(options)
  }

  override dispose(): void {
    const wasDisposed = this.isDisposed
    super.dispose()
    if (!wasDisposed) this.#host.remove()
  }

  protected override resolveCaptureTone(snapshot: DomLayoutSnapshot): ResolvedTextTone | null {
    return resolveDomTextTone(this.element, this.options.tone, {
      glyphs: snapshot.glyphs,
      rects: snapshot.rects,
      rootRect: this.options.includeRootBackground !== false,
      page: false,
    })
  }
}

export { VanillaSlugText as SlugText, VanillaSlugText as Text, VanillaSlugText as VanillaText }
