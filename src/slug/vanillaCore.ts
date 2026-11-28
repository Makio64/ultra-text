import { packDecorationInstances, updateDecorationInstances } from '../atlas/vanillaExtras.js'
import { layoutSignatureOf } from '../dom/layoutSignature.js'
import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_RUN_MOTION,
  snapshotFlags,
} from '../dom/markup.js'
import { collectDomSnapshot } from '../dom/snapshot.js'
import { classNames, copyTextOptions, createTextSource, cssDeclarations } from '../dom/textHost.js'
import { resolveDomTextTone, type ResolvedTextTone } from '../dom/tone.js'
import { preprocessSlugGlyphsBatch } from './preprocessCore.js'
import type * as TextReflow from '../text/reflow.js'
import type { ReflowState } from '../text/reflow.js'
import type {
  ColorGlyphMode,
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSdfStats,
  DomSvgOptions,
  DomTextLayoutEngine,
  GlyphLayout,
  GlyphRequest,
  GlyphShapePath,
  SdfMotionOptions,
  SvgToWindfoilOptions,
  TextClass,
  TextCss,
  TextToneOptions,
  WindfoilGlyphOutline,
  WindfoilOutlineProvider,
  WindfoilSvgResult,
} from '../types.js'
import type {
  WindfoilGlyphHeader,
  WindfoilLayerHeader,
  WindfoilPreprocessStats,
} from '../windfoil/outlineValidation.js'
import { storeOutline, type ResolvedOutline } from '../windfoil/resolveOutline.js'
import type { TracedOutlines } from '../windfoil/tracedOutlines.js'

export { packDecorationInstances, updateDecorationInstances }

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
  createBindGroupLayout?(descriptor: {
    label?: string
    entries: readonly {
      binding: number
      visibility: number
      buffer?: { type: string }
    }[]
  }): unknown
  createPipelineLayout?(descriptor: {
    label?: string
    bindGroupLayouts: readonly unknown[]
  }): unknown
  createRenderPipeline(descriptor: {
    label?: string
    layout: unknown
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
  createRenderPipelineAsync?(descriptor: {
    label?: string
    layout: unknown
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
  }): Promise<{ getBindGroupLayout(index: number): unknown }>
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
  byteCapacity = data.byteLength,
): VanillaGpuBuffer {
  const usage = bufUsageOf()
  const byteLength = align4Bytes(byteCapacity)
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

const slugAtlasAppenders = new WeakMap<
  VanillaSlugAtlas,
  (requests: readonly GlyphRequest[], signal: AbortSignal) => Promise<boolean>
>()

async function resolveVanillaSlugOutlines(
  requests: readonly GlyphRequest[],
  provider: WindfoilOutlineProvider,
  signal: AbortSignal,
): Promise<ResolvedOutline[]> {
  const resolved = new Array<ResolvedOutline>(requests.length)
  let svgToOutlines:
    | ((paths: readonly GlyphShapePath[], options?: SvgToWindfoilOptions) => WindfoilSvgResult)
    | undefined
  const pending: Promise<void>[] = []
  try {
    for (let i = 0; i < requests.length; i++) {
      signal.throwIfAborted()
      const request = requests[i]!
      if (request.shape) {
        const shape = request.shape
        if (shape.bitmap || shape.paths.some((path) => path.stroke ?? path.clip)) {
          resolved[i] = { request, outline: null }
        } else {
          if (!svgToOutlines) {
            // Observe earlier provider rejections while the SVG converter loads.
            if (pending.length) void Promise.allSettled(pending)
            ;({ svgToWindfoilOutlines: svgToOutlines } = await import('../windfoil/svg/convert.js'))
            signal.throwIfAborted()
          }
          const svg = svgToOutlines(shape.paths, {
            em: { unitsPerEm: 1000, ascent: shape.box[1], descent: 0, advance: shape.box[0] },
            viewBox: [0, 0, shape.box[0], shape.box[1]],
            preserveAspectRatio: 'none',
          })
          resolved[i] = {
            request,
            outline: svg.warnings.some((w) => w.code === 'evenodd-ambiguous') ? null : svg.outline,
          }
        }
        continue
      }
      const wait = storeOutline(resolved, i, request, provider(request, signal))
      if (wait) pending.push(wait)
    }
    if (pending.length) await Promise.all(pending)
    signal.throwIfAborted()
  } catch (error) {
    if (pending.length) void Promise.allSettled(pending)
    throw error
  }
  return resolved
}

export async function buildVanillaSlugAtlas(
  deviceOrRenderer: VanillaSlugGpuDeviceSource,
  requests: readonly GlyphRequest[],
  options: BuildVanillaSlugAtlasOptions = {},
): Promise<VanillaSlugAtlas> {
  return buildVanillaSlugAtlasInternal(deviceOrRenderer, requests, options, false)
}

async function buildVanillaSlugAtlasInternal(
  deviceOrRenderer: VanillaSlugGpuDeviceSource,
  requests: readonly GlyphRequest[],
  options: BuildVanillaSlugAtlasOptions = {},
  headroom = false,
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
    const { createTracedOutlineProvider } = await import('../windfoil/tracedOutlines.js')
    signal.throwIfAborted()
    const tracer = createTracedOutlineProvider(doc, {
      ...(options.colorGlyphs === undefined ? {} : { colorGlyphs: options.colorGlyphs }),
      ...(options.traceSize === undefined ? {} : { size: options.traceSize }),
      ...(options.traceTolerance === undefined ? {} : { tolerance: options.traceTolerance }),
    })
    provider = tracer.provider
  }

  const resolved = await resolveVanillaSlugOutlines(requests, provider, signal)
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
  let layerModule = needsLayers ? await import('../windfoil/layerNormalization.js') : null
  signal.throwIfAborted()

  const prepared = preprocessSlugGlyphsBatch(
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

  const glyphs = prepared.glyphs as Map<string, WindfoilGlyphHeader>
  const withHeadroom = headroom && device !== null
  const capCurves = withHeadroom
    ? Math.max(
        prepared.curves.length,
        Math.min(
          Math.max(Math.ceil(prepared.curves.length * 1.5), prepared.curves.length + 4096) & ~3,
          1 << 19,
        ),
      )
    : prepared.curves.length
  const capRows = withHeadroom
    ? Math.max(Math.ceil(prepared.rows.length * 1.5), prepared.rows.length + 512)
    : prepared.rows.length
  const fullCurves = withHeadroom ? new Float32Array(capCurves) : prepared.curves
  const fullRows = withHeadroom ? new Uint32Array(capRows) : prepared.rows
  if (withHeadroom) {
    fullCurves.set(prepared.curves)
    fullRows.set(prepared.rows)
  }
  let usedCurves = prepared.curves.length
  let usedRows = prepared.rows.length
  let stats = prepared.stats

  let curvesBuffer: VanillaGpuBuffer | undefined
  let rowsBuffer: VanillaGpuBuffer | undefined
  if (device) {
    try {
      curvesBuffer = createStorageBuffer(
        device,
        'ultra-slug-curves',
        prepared.curves,
        fullCurves.byteLength,
      )
      rowsBuffer = createStorageBuffer(
        device,
        'ultra-slug-rows',
        prepared.rows,
        fullRows.byteLength,
      )
    } catch (error) {
      curvesBuffer?.destroy()
      rowsBuffer?.destroy()
      throw error
    }
  }

  let disposed = false
  const atlas: VanillaSlugAtlas = {
    get curves() {
      return withHeadroom ? fullCurves.subarray(0, usedCurves) : fullCurves
    },
    get rows() {
      return withHeadroom ? fullRows.subarray(0, usedRows) : fullRows
    },
    ...(curvesBuffer ? { curvesBuffer } : {}),
    ...(rowsBuffer ? { rowsBuffer } : {}),
    glyphs,
    skippedKeys,
    layered: prepared.layered,
    get stats() {
      return stats
    },
    get byteLength() {
      return usedCurves * 4 + usedRows * 4
    },
    covers(key: string): boolean {
      return glyphs.has(key) || skippedKeys.has(key)
    },
    dispose(): void {
      if (disposed) return
      disposed = true
      curvesBuffer?.destroy()
      rowsBuffer?.destroy()
    },
  }

  if (withHeadroom && curvesBuffer && rowsBuffer) {
    const resolvedProvider = provider
    const dev = device
    slugAtlasAppenders.set(atlas, async (nextRequests, appendSignal) => {
      if (disposed) return false
      const missingReqs: GlyphRequest[] = []
      const seen = new Set<string>()
      for (const req of nextRequests) {
        if (seen.has(req.key) || glyphs.has(req.key) || skippedKeys.has(req.key)) continue
        seen.add(req.key)
        missingReqs.push(req)
      }
      if (missingReqs.length === 0) return true
      const deltaResolved = await resolveVanillaSlugOutlines(
        missingReqs,
        resolvedProvider,
        appendSignal,
      )
      const deltaMissing = deltaResolved.filter((item) => item.outline === null)
      if (deltaMissing.length > 0 && missingMode === 'error') {
        throw new Error(
          `buildVanillaSlugAtlas: outlineProvider returned null for ${JSON.stringify(deltaMissing[0]!.request.character)} in ${deltaMissing[0]!.request.font.family}`,
        )
      }
      const nonNull = deltaResolved.filter(
        (item): item is { request: GlyphRequest; outline: WindfoilGlyphOutline } =>
          item.outline !== null,
      )
      if (nonNull.length === 0) {
        for (const item of deltaMissing) skippedKeys.add(item.request.key)
        return true
      }
      if (
        !layerModule &&
        nonNull.some(
          (item) => item.outline.layers !== undefined || item.outline.clipBox !== undefined,
        )
      ) {
        layerModule = await import('../windfoil/layerNormalization.js')
        appendSignal.throwIfAborted()
      }
      let delta: ReturnType<typeof preprocessSlugGlyphsBatch>
      try {
        delta = preprocessSlugGlyphsBatch(
          nonNull,
          {
            signal: appendSignal,
            ...(layerModule ? { normalizeLayers: layerModule.normalizeLayers } : {}),
            ...(options.targetPiecesPerBand === undefined
              ? {}
              : { targetPiecesPerBand: options.targetPiecesPerBand }),
          },
          usedCurves,
          usedRows,
        )
      } catch (error) {
        if (
          error instanceof RangeError &&
          (error.message.includes('17-bit') || error.message.includes('18-bit'))
        )
          return false
        throw error
      }
      if (delta.layered && !prepared.layered) return false
      if (usedCurves + delta.curves.length > capCurves || usedRows + delta.rows.length > capRows) {
        return false
      }
      appendSignal.throwIfAborted()
      if (delta.curves.length > 0) {
        fullCurves.set(delta.curves, usedCurves)
        dev.queue.writeBuffer(curvesBuffer, usedCurves * 4, delta.curves)
        usedCurves += delta.curves.length
      }
      if (delta.rows.length > 0) {
        fullRows.set(delta.rows, usedRows)
        dev.queue.writeBuffer(rowsBuffer, usedRows * 4, delta.rows)
        usedRows += delta.rows.length
      }
      for (const item of deltaMissing) skippedKeys.add(item.request.key)
      for (const [key, header] of delta.glyphs) glyphs.set(key, header)
      const totalPieces = stats.monotonePieces + delta.stats.monotonePieces
      const totalBanded = stats.bandedPieces + delta.stats.bandedPieces
      stats = {
        paintLayers: stats.paintLayers + delta.stats.paintLayers,
        uniqueGlyphs: glyphs.size,
        monotonePieces: totalPieces,
        bandCount: stats.bandCount + delta.stats.bandCount,
        bandedPieces: totalBanded,
        duplication: totalPieces > 0 ? totalBanded / totalPieces : stats.duplication,
      }
      return true
    })
  }

  return atlas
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

function isVanillaDomSnapshot(snapshot: DomLayoutSnapshot): boolean {
  return ((snapshotFlags.get(snapshot) ?? 0) & SNAPSHOT_FLAG_IMMUTABLE_DOM) !== 0
}

function needsVanillaRunMotion(snapshot: DomLayoutSnapshot): boolean {
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined) return (flags & SNAPSHOT_FLAG_RUN_MOTION) !== 0
  return (
    snapshot.textShaping === 'browser' ||
    snapshot.glyphs.some((glyph) => glyph.motionOrigin !== undefined)
  )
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

function measureSlugLayout(
  snapshot: DomLayoutSnapshot,
  atlas: Pick<VanillaSlugAtlas, 'glyphs' | 'layered'>,
): { count: number; drawable: number; metaItemSize: 2 | 3; layered: boolean } {
  let layered = atlas.layered
  let metaItemSize: 2 | 3 = snapshot.sizeSwitched ? 3 : 2
  if (
    !layered &&
    metaItemSize === 2 &&
    isVanillaDomSnapshot(snapshot) &&
    !needsVanillaRunMotion(snapshot)
  ) {
    let allPlainSingle = true
    for (const req of snapshot.requests) {
      const h = atlas.glyphs.get(req.key)
      if (!h?.monotonePieceCount || (h.layers?.length ?? 1) > 1) {
        allPlainSingle = false
        break
      }
    }
    if (allPlainSingle) {
      const len = snapshot.glyphs.length
      return { count: len, drawable: len, metaItemSize: 2, layered: false }
    }
  }
  let layerCount = 0
  let drawable = 0
  let prevKey: string | undefined
  let prevHeader: WindfoilGlyphHeader | undefined
  for (const glyph of snapshot.glyphs) {
    if (glyph.motionOrigin) layered = true
    if (glyph.switchEm !== undefined) metaItemSize = 3
    const key = glyph.glyphKey
    const header =
      key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = atlas.glyphs.get(key)))
    if (header?.monotonePieceCount) {
      drawable++
      layerCount += header.layers?.length ?? 1
    }
  }
  return { count: layered ? layerCount : drawable, drawable, metaItemSize, layered }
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
  let prevKey: string | undefined
  let prevHeader: WindfoilGlyphHeader | undefined
  for (const glyph of snapshot.glyphs) {
    const key = glyph.glyphKey
    const header = key === prevKey ? prevHeader : ((prevKey = key), (prevHeader = glyphs.get(key)))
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
  const { count, drawable, metaItemSize, layered } = measureSlugLayout(snapshot, atlas)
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
  const { count, drawable, metaItemSize, layered } = measureSlugLayout(snapshot, atlas)
  if (
    count !== instances.count ||
    drawable !== instances.drawableCount ||
    metaItemSize !== instances.metaItemSize ||
    layered !== instances.layered
  )
    return null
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
 * - `@binding(1) var<storage, read> slugCurves: array<vec4f>`
 * - `@binding(2) var<storage, read> slugRows: array<u32>`
 *
 * Draw call: `pass.draw(6, instances.count)` (6 vertices generated procedurally per instance).
 */
const SLUG_WGSL_DISCARD_TAIL = `
  if (alpha < 0.001953125) {
    discard;
  }`

export const SLUG_WGSL = /* wgsl */ `
struct SlugUniforms {
  mvp: mat4x4f,
  viewportAndSkirt: vec4f,
  tintAndFlags: vec4f,
}

@group(0) @binding(0) var<uniform> slugUniforms: SlugUniforms;
@group(0) @binding(1) var<storage, read> slugCurves: array<vec4f>;
@group(0) @binding(2) var<storage, read> slugRows: array<u32>;

struct SlugVSOut {
  @builtin(position) position: vec4f,
  @location(0) glyphPos: vec2f,
  @location(1) localPos: vec2f,
  @location(2) @interpolate(flat, either) clip: vec4f,
  @location(3) @interpolate(flat, either) color: vec4f,
  @location(4) @interpolate(flat, either) bandScale: vec4f,
  @location(5) @interpolate(flat, either) bandOrigin: vec4f,
  @location(6) @interpolate(flat, either) bandRows: vec2u,
}

fn slug_vertex_skirt(
  colX: vec4f,
  colY: vec4f,
  clip: vec4f,
  viewport: vec2f,
  quad: vec2f,
  skirt: f32,
) -> vec2f {
  let safeW = max(clip.w, 1e-6);
  let sx = (colX.xy * safeW - clip.xy * colX.w) * viewport;
  let sy = (colY.xy * safeW - clip.xy * colY.w) * viewport;
  let absDet = max(abs(fma(sx.x, sy.y, -sx.y * sy.x)), 1e-20);
  let u = fma(quad, vec2f(2.0), vec2f(-1.0)) * vec2f(length(sy), length(sx)) * (skirt * 2.0 * safeW * safeW);
  let mult = max(clip.w, 0.0) / max(fma(-u.x, colX.w, fma(-u.y, colY.w, absDet * clip.w)), absDet * safeW * 0.0625);
  return u * mult;
}

@vertex
fn slugVert(
  @builtin(vertex_index) vertexIndex: u32,
  @location(0) rect: vec4f,
  @location(1) clip: vec4f,
  @location(2) color: vec4f,
  @location(3) glyphBounds: vec4f,
  @location(4) rawBand: vec4f,
  @location(5) sdfMeta: vec4f,
) -> SlugVSOut {
  let vi = vertexIndex;
  let quad = vec2f(
    select(0.0, 1.0, (vi == 1u) || (vi == 2u) || (vi == 4u)),
    select(0.0, 1.0, (vi >= 2u) && (vi != 3u)),
  );
  let baseLocal = mix(rect.xy, rect.zw, quad);
  let depth = sdfMeta.y;
  let viewport = max(slugUniforms.viewportAndSkirt.xy, vec2f(1.0));
  let skirt = slugUniforms.viewportAndSkirt.z;
  let colX = slugUniforms.mvp[0];
  let colY = slugUniforms.mvp[1];
  let clip0 = colX * baseLocal.x + colY * baseLocal.y + slugUniforms.mvp[2] * depth + slugUniforms.mvp[3];
  let localOffset = slug_vertex_skirt(colX, colY, clip0, viewport, quad, skirt);
  let expandedLocal = baseLocal + localOffset;
  let localSize = max(rect.zw - rect.xy, vec2f(1e-6));
  let boundsSize = glyphBounds.zw - glyphBounds.xy;

  let packedCounts = u32(rawBand.y);
  let hBandCount = max(packedCounts & 255u, 1u);
  let vBandCount = max(packedCounts >> 8u, 1u);
  let hRowBase = u32(rawBand.x);

  var out: SlugVSOut;
  let emptyClip = clip.x > clip.z || clip.y > clip.w;
  out.position = select(clip0 + colX * localOffset.x + colY * localOffset.y, vec4f(0.0, 0.0, 2.0, 1.0), emptyClip);
  out.glyphPos = glyphBounds.xy + boundsSize * (quad + localOffset / localSize);
  out.localPos = expandedLocal;
  out.clip = clip;
  out.color = vec4f(color.rgb * slugUniforms.tintAndFlags.rgb, color.a * slugUniforms.viewportAndSkirt.w);
  out.bandScale = vec4f(rawBand.z, rawBand.w, f32(hBandCount - 1u), f32(vBandCount - 1u));
  out.bandOrigin = vec4f(
    -glyphBounds.y * rawBand.w,
    glyphBounds.z * rawBand.z,
    16.0 / f32(hBandCount),
    16.0 / f32(vBandCount),
  );
  out.bandRows = vec2u(hRowBase, hRowBase + hBandCount);
  return out;
}

fn slug_pixel_metrics_auto(p: vec2f) -> vec4f {
  let dx = dpdx(p);
  let dy = dpdy(p);
  let lenSq = max(vec2f(fma(dx.x, dx.x, dy.x * dy.x), fma(dx.y, dx.y, dy.y * dy.y)), vec2f(1e-18));
  let inv = inverseSqrt(lenSq);
  return vec4f(lenSq * (inv * 0.5), inv);
}

fn slug_band_active(
  packedRow: u32,
  orthoBf: f32,
  orthoHalf: f32,
  orthoScale16: f32,
  flip: bool,
) -> bool {
  if ((packedRow & 63u) == 0u) {
    return false;
  }
  let lo = (orthoBf + orthoHalf) * orthoScale16;
  let hi = fma(orthoHalf - orthoBf, orthoScale16, 16.0);
  let qMin = f32((packedRow >> 6u) & 15u);
  let qMax = f32((packedRow >> 10u) & 15u);
  return select(lo > qMin && hi > qMax, hi > qMin && lo > qMax, flip);
}

fn slug_solve_linear_straddle(c1: vec2f, c3: vec2f, xLo: f32, dy1: f32, dy3: f32, s: f32, invDiam: f32) -> vec2f {
  let t = dy1 / (dy1 - dy3);
  let u = saturate(fma(c3.x - c1.x, t, c1.x - xLo) * invDiam);
  return vec2f(s * u, fma(-u, u, u));
}

fn slug_solve_straddle(c1: vec2f, c2: vec2f, c3: vec2f, xLo: f32, dy1: f32, s: f32, invDiam: f32) -> vec2f {
  let b = c1 - c2;
  let a = (c3 - c2) + b;
  let d = sqrt(max(fma(-a.y, dy1, b.y * b.y), 1e-24));
  let t = dy1 / fma(s, d, b.y);
  let u = saturate(fma(fma(a.x, t, -2.0 * b.x), t, c1.x - xLo) * invDiam);
  return vec2f(s * u, fma(-u, u, u));
}

fn slug_gather_band(
  packedRow: u32,
  rc: vec2f,
  halfPx: f32,
  halfPy: f32,
  invDiam: f32,
) -> vec3f {
  var cw = vec2f(0.0);
  var touched = 0.0;
  let count = packedRow & 63u;
  let start = packedRow >> 15u;
  let allLinear = (packedRow & 0x4000u) != 0u;
  let c2Base = start + count;
  let xLo = rc.x - halfPx;
  let xHi = rc.x + halfPx;
  for (var i = 0u; i < count; i++) {
    let curve = slugCurves[start + i];
    let c1 = curve.xy;
    let c3 = curve.zw;
    if (max(c1.x, c3.x) <= xLo) {
      break;
    }
    let dy1 = c1.y - rc.y;
    let dy3 = c3.y - rc.y;
    touched = select(touched, 1.0, min(abs(dy1), abs(dy3)) <= halfPy);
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
    touched = 1.0;
    var hit: vec2f;
    if (allLinear) {
      hit = slug_solve_linear_straddle(c1, c3, xLo, dy1, dy3, s, invDiam);
    } else {
      let c2Pair = slugCurves[c2Base + (i >> 1u)];
      let c2 = select(c2Pair.xy, c2Pair.zw, (i & 1u) != 0u);
      hit = slug_solve_straddle(c1, c2, c3, xLo, dy1, s, invDiam);
    }
    cw.x += hit.x;
    cw.y = max(cw.y, hit.y);
  }
  return vec3f(cw, touched);
}

fn slug_combine_rays(xc: vec2f, yc: vec2f) -> f32 {
  let ax = abs(xc.x);
  let ay = abs(yc.x);
  let wx2 = xc.y * xc.y;
  let wy2 = yc.y * yc.y;
  let wx = wx2 * wx2;
  let wy = wy2 * wy2;
  let weighted = fma(ax, wx, ay * wy) / max(wx + wy, 1e-24);
  return saturate(max(weighted, min(ax, ay)));
}

@fragment
fn slugFrag(input: SlugVSOut) -> @location(0) vec4f {
  let metrics = slug_pixel_metrics_auto(input.glyphPos);
  let insideClip =
    input.localPos.x >= input.clip.x &&
    input.localPos.x <= input.clip.z &&
    input.localPos.y >= input.clip.y &&
    input.localPos.y <= input.clip.w;
  var coverage = 0.0;
  if (insideClip) {
    let center = input.glyphPos;
    let maxBands = input.bandScale.zw;
    let bf = vec2f(
      fma(center.y, input.bandScale.y, input.bandOrigin.x),
      fma(-center.x, input.bandScale.x, input.bandOrigin.y),
    );
    let halfBand = fma(metrics.yx, input.bandScale.yx, vec2f(1e-4));
    let scale16 = input.bandOrigin.zw;

    var xc = vec2f(0.0);
    var earlyZero = false;
    if (bf.x >= -1e-4 && bf.x <= maxBands.x + 1.0001) {
      let hBi = u32(clamp(bf.x, 0.0, maxBands.x));
      let hPackedRow = slugRows[input.bandRows.x + hBi];
      let hInterior = abs((bf.x - f32(hBi)) - 0.5) <= 0.5 - halfBand.x;
      if (slug_band_active(hPackedRow, bf.y, halfBand.y, scale16.y, true)) {
        let hRes = slug_gather_band(hPackedRow, center, metrics.x, metrics.y, metrics.z);
        xc = hRes.xy;
        if (hInterior && hRes.z == 0.0 && (hPackedRow & 63u) < 63u) {
          earlyZero = true;
          coverage = saturate(abs(xc.x));
        }
      } else if (hInterior) {
        earlyZero = true;
      }
    }

    if (!earlyZero) {
      var yc = vec2f(0.0);
      if (bf.y >= -1e-4 && bf.y <= maxBands.y + 1.0001) {
        let vBi = u32(clamp(bf.y, 0.0, maxBands.y));
        let vPackedRow = slugRows[input.bandRows.y + vBi];
        if (slug_band_active(vPackedRow, bf.x, halfBand.x, scale16.x, false)) {
          yc = slug_gather_band(
            vPackedRow,
            vec2f(center.y, -center.x),
            metrics.y,
            0.0,
            metrics.w,
          ).xy;
        }
      }
      coverage = slug_combine_rays(xc, yc);
    }
  }
  let alpha = coverage * input.color.a;${SLUG_WGSL_DISCARD_TAIL}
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
  /** Strip comments and excess whitespace before `createShaderModule`. Defaults to `true`. */
  minifyWgsl?: boolean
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
  let metaStaging: Float32Array | null = null
  const expandMeta = (src: VanillaSlugGlyphInstances): Float32Array => {
    if (src.metaItemSize >= 2) return src.metadata
    const needed = src.count * 2
    if (!metaStaging || metaStaging.length < needed) {
      metaStaging = new Float32Array(needed)
    }
    for (let i = 0; i < src.count; i++) metaStaging[i * 2] = src.metadata[i] ?? 0
    return metaStaging.subarray(0, needed)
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

/** Strips line comments and excess whitespace from WGSL while keeping all token boundaries intact. */
export function minifySlugWgsl(code: string): string {
  return code
    .replace(/\/\/[^\n]*/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n[ \t]+/g, '\n')
    .replace(/\n{2,}/g, '\n')
    .trim()
}

const DEFAULT_SHADER_STAGE = { VERTEX: 1, FRAGMENT: 2 }
const shaderStageOf = (): typeof DEFAULT_SHADER_STAGE =>
  (globalThis as { GPUShaderStage?: typeof DEFAULT_SHADER_STAGE }).GPUShaderStage ??
  DEFAULT_SHADER_STAGE

const slugDeviceLayouts = new WeakMap<
  VanillaSlugGpuDevice,
  { readonly bindGroupLayout: unknown; readonly pipelineLayout: unknown }
>()

function getExplicitSlugLayouts(
  device: VanillaSlugGpuDevice,
): { readonly bindGroupLayout: unknown; readonly pipelineLayout: unknown } | null {
  let cached = slugDeviceLayouts.get(device)
  if (cached) return cached
  if (
    typeof device.createBindGroupLayout !== 'function' ||
    typeof device.createPipelineLayout !== 'function'
  ) {
    return null
  }
  const stage = shaderStageOf()
  const bindGroupLayout = device.createBindGroupLayout({
    label: 'ultra-slug-bind-group-layout',
    entries: [
      { binding: 0, visibility: stage.VERTEX | stage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: stage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: stage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    ],
  })
  const pipelineLayout = device.createPipelineLayout({
    label: 'ultra-slug-pipeline-layout',
    bindGroupLayouts: [bindGroupLayout],
  })
  cached = { bindGroupLayout, pipelineLayout }
  slugDeviceLayouts.set(device, cached)
  return cached
}

function buildSlugPipelineDescriptor(
  device: VanillaSlugGpuDevice,
  options: VanillaSlugPipelineOptions,
) {
  const format = options.format ?? 'bgra8unorm'
  const metaStride = (options.metaItemSize ?? 2) * 4
  const rawCode = options.depthWriteEnabled
    ? SLUG_WGSL
    : SLUG_WGSL.replace(SLUG_WGSL_DISCARD_TAIL, '')
  const code = options.minifyWgsl === false ? rawCode : minifySlugWgsl(rawCode)
  const module = device.createShaderModule({ label: 'ultra-slug-wgsl', code })
  const explicitLayouts = getExplicitSlugLayouts(device)
  return {
    label: 'ultra-slug-pipeline',
    layout: explicitLayouts ? explicitLayouts.pipelineLayout : ('auto' as const),
    vertex: {
      module,
      entryPoint: 'slugVert',
      buffers: [
        {
          arrayStride: 16,
          stepMode: 'instance' as const,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: 16,
          stepMode: 'instance' as const,
          attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: 4,
          stepMode: 'instance' as const,
          attributes: [{ shaderLocation: 2, offset: 0, format: 'unorm8x4' }],
        },
        {
          arrayStride: 16,
          stepMode: 'instance' as const,
          attributes: [{ shaderLocation: 3, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: 16,
          stepMode: 'instance' as const,
          attributes: [{ shaderLocation: 4, offset: 0, format: 'float32x4' }],
        },
        {
          arrayStride: metaStride,
          stepMode: 'instance' as const,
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
  }
}

function wrapVanillaSlugPipeline(
  device: VanillaSlugGpuDevice,
  pipeline: { getBindGroupLayout(index: number): unknown },
): VanillaSlugPipeline {
  const usage = bufUsageOf()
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
      const bindGroupLayout =
        getExplicitSlugLayouts(device)?.bindGroupLayout ?? pipeline.getBindGroupLayout(0)
      return device.createBindGroup({
        label: 'ultra-slug-bind-group',
        layout: bindGroupLayout,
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

/** Creates a ready-to-draw premultiplied-alpha WebGPU render pipeline for `SLUG_WGSL`. */
export function createVanillaSlugPipeline(
  device: VanillaSlugGpuDevice,
  options: VanillaSlugPipelineOptions = {},
): VanillaSlugPipeline {
  const pipeline = device.createRenderPipeline(buildSlugPipelineDescriptor(device, options))
  return wrapVanillaSlugPipeline(device, pipeline)
}

/** Creates a ready-to-draw premultiplied-alpha WebGPU render pipeline asynchronously when supported. */
export async function createVanillaSlugPipelineAsync(
  device: VanillaSlugGpuDevice,
  options: VanillaSlugPipelineOptions = {},
): Promise<VanillaSlugPipeline> {
  const descriptor = buildSlugPipelineDescriptor(device, options)
  const pipeline = device.createRenderPipelineAsync
    ? await device.createRenderPipelineAsync(descriptor)
    : device.createRenderPipeline(descriptor)
  return wrapVanillaSlugPipeline(device, pipeline)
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
  #rs: DomLayoutSnapshot | null = null
  #rf: ReflowState | null = null
  #rm: typeof TextReflow | null = null
  #w = 0
  #h = 0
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
  #ga = false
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
    // An observed snapshot must remain stable across later resizes.
    if (this.#rs) this.#rf = null
    return this.#rs ?? this.#s
  }

  get width(): number {
    return this.#w
  }

  get height(): number {
    return this.#h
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
    const reflow = this.#rm
    if (this.options.reflowable !== true || !this.#s || !reflow) {
      throw new Error('VanillaDomSlug.reflow requires { reflowable: true } at creation time')
    }
    if (!Number.isFinite(width) || width <= 0) {
      throw new RangeError('VanillaDomSlug.reflow: width must be a positive finite number')
    }
    const geometryStart = nowMs()
    let nextSnapshot: DomLayoutSnapshot
    try {
      nextSnapshot = reflow.reflowSnapshotWithState(
        this.#s,
        width,
        (this.#rf ??= reflow.createReflowState(this.#s)),
      )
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
    } catch (error) {
      // A failed pack may have overwritten a previously unobserved snapshot's working glyphs.
      if (this.#rs && this.#rs.glyphs === this.#rf?.glyphs) {
        this.#rs = reflow.reflowSnapshot(this.#s, this.#w)
      }
      this.#rf = null
      throw error
    }
    const geometryBuildMs = nowMs() - geometryStart
    this.#rs = nextSnapshot
    this.#w = nextSnapshot.width
    this.#h = nextSnapshot.height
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
      this.glyphs.bounds = computeInstanceBounds(this.#w, this.#h, this.motion.strength, minZ, maxZ)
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
      const [snapshot, reflowMod] = await Promise.all([
        collectDomSnapshot(this.element, snapshotOptions),
        opts.reflowable === true && !this.#rm ? import('../text/reflow.js') : undefined,
      ])
      const layoutReadMs = nowMs() - layoutStart
      signal.throwIfAborted()
      if (reflowMod) this.#rm = reflowMod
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
        this.#ls = layoutSignatureOf(this.#rs ?? this.#s)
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
        this.#rs = null
        this.#rf = null
        this.#w = snapshot.width
        this.#h = snapshot.height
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
      } else if (
        !forceOutlines &&
        currentAtlas &&
        this.#o &&
        (await slugAtlasAppenders.get(currentAtlas)?.(snapshot.requests, signal))
      ) {
        nextAtlas = currentAtlas
        nextOwnsAtlas = true
      } else {
        if (forceOutlines) this.#ga = false
        else if (currentAtlas !== undefined) this.#ga = true
        let provider = opts.outlineProvider
        if (!provider) {
          if (!this.#to) {
            const { createTracedOutlineProvider } = await import('../windfoil/tracedOutlines.js')
            signal.throwIfAborted()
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
        nextAtlas = await buildVanillaSlugAtlasInternal(
          this.device,
          snapshot.requests,
          {
            outlineProvider: provider,
            missingGlyphs: opts.missingGlyphs ?? (opts.outlineProvider ? 'error' : 'skip'),
            ...(opts.targetPiecesPerBand === undefined
              ? {}
              : { targetPiecesPerBand: opts.targetPiecesPerBand }),
            signal,
          },
          this.#ga,
        )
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
      this.#rs = null
      this.#rf = null
      this.#w = snapshot.width
      this.#h = snapshot.height
      if (!canUseSharedAtlas && !canReusePrivateAtlas) {
        this.#as = snapshot.atlasSignature
      }
      this.#ls = nextLayoutSignature
      this.#av = version
      if (this.#to) this.#to.retain(snapshot.requests.map((request) => request.key))

      let textGlyphs = 0
      let shapes = 0
      let skipped = 0
      if (
        isVanillaDomSnapshot(snapshot) &&
        resolvedAtlas.skippedKeys.size === 0 &&
        !snapshot.requests.some((request) => request.shape !== undefined)
      ) {
        textGlyphs = snapshot.glyphs.length
      } else {
        for (const glyph of snapshot.glyphs) {
          if (glyph.shapeGroup !== undefined) shapes++
          else {
            textGlyphs++
            if (resolvedAtlas.skippedKeys.has(glyph.glyphKey)) skipped++
          }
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
    this.#rs = null
    this.#rf = null
    this.#w = 0
    this.#h = 0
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
