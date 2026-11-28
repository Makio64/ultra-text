import type * as ReflowMod from '../text/reflow.js'
import type { ReflowState } from '../text/reflow.js'
import type {
  BuildSdfAtlasOptions,
  ColorGlyphMode,
  DomLayoutSnapshot,
  DomSdfOptions,
  DomSdfStats,
  GlyphLayout,
  GlyphSlot,
  RasterAtlas,
  SdfMotionOptions,
  TextClass,
  TextCss,
} from '../types.js'
import { layoutSignatureOf } from '../dom/layoutSignature.js'
import { collectDomSnapshot } from '../dom/snapshot.js'
import { resolveDomTextTone, type ResolvedTextTone } from '../dom/tone.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import {
  checkCommonAtlasLimits,
  edtRadius,
  encodeJfaWork,
  flushDeferredColorBleed,
  getDeviceGpuPool,
  getJfaLayouts,
  openErrorScopes,
  peekDeferredColorBleed,
  selectAtlasMode,
  selectWorkgroupDimension,
  storageBufferFits,
  supportsDirectStore as hasDirectStoreFeature,
  takeDeferredColorBleed,
  type AtlasModeKind,
  type CommonJfaPipelines,
  type JfaPipelineLayouts,
} from './gpuCommon.js'
import { buildJfaWgsl } from './jfaWgsl.js'
import { isColorCandidate, rasterizeGlyphAtlas, type ShapeRows } from './rasterize.js'
import type * as VanillaExtrasMod from './vanillaExtras.js'
import {
  byte,
  computeInstanceBounds,
  type VanillaBounds,
  type VanillaDecorationInstances,
  type VanillaGlyphInstances,
  type VanillaRectInstances,
} from './vanillaBounds.js'
import {
  bufUsageOf,
  canUseSpdMips,
  createGpuColorLayer,
  encodeMipmapChain,
  encodeSpdMipmapChain,
  encodeVanillaGpuColorLayer,
  getDeviceMipPipeline,
  getDeviceSpdMipPipeline,
  mipCount,
  resolveGpuDevice,
  texUsageOf,
  vanillaMipPipelines,
  vanillaSpdPipelines,
  type VanillaGpuDevice,
  type VanillaGpuDeviceSource,
  type VanillaGpuTexture,
  type VanillaSdfAtlas,
  type VanillaSdfColorLayer,
} from './vanillaGpuHelpers.js'

export {
  computeInstanceBounds,
  type VanillaBounds,
  type VanillaDecorationInstances,
  type VanillaGlyphInstances,
  type VanillaGpuDevice,
  type VanillaGpuDeviceSource,
  type VanillaGpuTexture,
  type VanillaRectInstances,
  type VanillaSdfAtlas,
  type VanillaSdfColorLayer,
}

type ComputePipeline = ReturnType<VanillaGpuDevice['createComputePipeline']>
type RenderPipeline = ReturnType<VanillaGpuDevice['createRenderPipeline']>
type CachedDevicePipelines = CommonJfaPipelines<ComputePipeline, RenderPipeline>

interface VanillaDevicePipelineCache {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly includeWideTiled: boolean
  readonly layouts: JfaPipelineLayouts | null
  readonly module: unknown
  sep12?: {
    readonly sepHorizPx12: ComputePipeline
    readonly sepVertPx12: ComputePipeline
  }
  tiledStore?: ComputePipeline
  tiledStoreWide?: ComputePipeline
  multi?: {
    readonly sepHoriz: ComputePipeline
    readonly sepVertStore: ComputePipeline | null
    readonly resolve: RenderPipeline | null
  }
}

const devicePipelines = new WeakMap<VanillaGpuDevice, VanillaDevicePipelineCache>()

function getDevicePipelines(device: VanillaGpuDevice, mode: AtlasModeKind): CachedDevicePipelines {
  const directStore = hasDirectStoreFeature(device.features)
  const workgroupDim = selectWorkgroupDimension(device.limits)
  const needWideTiled = mode === 'tiled32'
  let cache = devicePipelines.get(device)
  if (
    cache?.directStore !== directStore ||
    cache.workgroupDim !== workgroupDim ||
    (needWideTiled && !cache.includeWideTiled)
  ) {
    const includeWideTiled = needWideTiled || !storageBufferFits(device.limits, 4096, 4096)
    cache = {
      workgroupDim,
      directStore,
      includeWideTiled,
      layouts: getJfaLayouts(device),
      module: device.createShaderModule({
        code: buildJfaWgsl(workgroupDim, directStore, true, includeWideTiled),
      }),
    }
    devicePipelines.set(device, cache)
  }
  const { layouts, module } = cache
  const wrap = (
    tiledStore: ComputePipeline | null,
    tiledStoreWide: ComputePipeline | null,
    multi?: NonNullable<VanillaDevicePipelineCache['multi']>,
    sep12?: NonNullable<VanillaDevicePipelineCache['sep12']>,
  ): CachedDevicePipelines => ({
    workgroupDim,
    directStore,
    layouts,
    sepHoriz: multi?.sepHoriz ?? null,
    sepVertStore: multi?.sepVertStore ?? null,
    sepHorizPx12: sep12?.sepHorizPx12 ?? null,
    sepVertPx12: sep12?.sepVertPx12 ?? null,
    tiledStore,
    tiledStoreWide,
    resolve: multi?.resolve ?? null,
  })
  const computeSync = (entryPoint: string, layout: unknown) =>
    device.createComputePipeline({ layout, compute: { module, entryPoint } })

  if (mode === 'sep12') {
    if (cache.sep12) return wrap(null, null, undefined, cache.sep12)
    const sep12 = (cache.sep12 = {
      sepHorizPx12: computeSync('sepHorizPx12', layouts ? layouts.sepHorizPipeline : 'auto'),
      sepVertPx12: computeSync('sepVertPx12', layouts ? layouts.sepVertStorePipeline : 'auto'),
    })
    return wrap(null, null, undefined, sep12)
  }
  if (mode === 'tiled12') {
    if (cache.tiledStore) return wrap(cache.tiledStore, null)
    return wrap(
      (cache.tiledStore = computeSync('tiledStoreMain', layouts ? layouts.tiledPipeline : 'auto')),
      null,
    )
  }
  if (mode === 'tiled32') {
    if (cache.tiledStoreWide) return wrap(null, cache.tiledStoreWide)
    return wrap(
      null,
      (cache.tiledStoreWide = computeSync(
        'tiledStoreWideMain',
        layouts ? layouts.tiledPipeline : 'auto',
      )),
    )
  }
  if (cache.multi) return wrap(null, null, cache.multi)
  const resolveDesc = {
    layout: layouts ? layouts.resolvePipeline : ('auto' as const),
    vertex: { module, entryPoint: 'fullscreenVert' },
    fragment: {
      module,
      entryPoint: 'resolveFrag',
      targets: [{ format: 'r8unorm' }],
    },
  }
  const horizLayout = layouts ? layouts.sepHorizPipeline : 'auto'
  const vertLayout = layouts ? layouts.sepVertStorePipeline : 'auto'
  const multi = (cache.multi = {
    sepHoriz: computeSync('sepHorizMain', horizLayout),
    sepVertStore: directStore ? computeSync('sepVertStoreMain', vertLayout) : null,
    resolve: directStore ? null : device.createRenderPipeline(resolveDesc),
  })
  return wrap(null, null, multi)
}

export async function buildVanillaGpuSdfAtlas(
  device: VanillaGpuDevice,
  raster: RasterAtlas,
  options: Omit<BuildSdfAtlasOptions, 'mode'> = {},
): Promise<VanillaSdfAtlas> {
  options.signal?.throwIfAborted()
  const { width, height } = raster
  const radius = edtRadius(raster.pxRange)
  const directStore = hasDirectStoreFeature(device.features)
  const mode = selectAtlasMode(directStore, raster.pxRange, device.limits, width, height)
  checkCommonAtlasLimits(
    'buildVanillaGpuSdfAtlas',
    device.limits,
    width,
    height,
    radius,
    directStore,
    '',
    mode,
  )

  const bufUsage = bufUsageOf()
  const texUsage = texUsageOf()
  const scopes = openErrorScopes(device)
  const mipmaps = options.mipmaps === true
  const mipLevelCount = mipCount(width, height, mipmaps)

  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  let outputTexture: VanillaGpuTexture | undefined
  let gpuColorLayer: VanillaSdfColorLayer | undefined
  const transient: { destroy(): void }[] = []
  const deferredBleed = raster.colorBand ? peekDeferredColorBleed(raster.colorBand.data) : undefined

  try {
    const workgroupDim = selectWorkgroupDimension(device.limits)
    const useSpdMips = mipLevelCount > 1 && canUseSpdMips(device, directStore, workgroupDim)
    const pipelines = getDevicePipelines(device, mode)
    const spd = useSpdMips ? await getDeviceSpdMipPipeline(device) : null
    outputTexture = device.createTexture({
      size: [width, height],
      mipLevelCount,
      format: 'r8unorm',
      usage:
        texUsage.RENDER_ATTACHMENT |
        texUsage.TEXTURE_BINDING |
        texUsage.COPY_SRC |
        (pipelines.directStore ? (texUsage.STORAGE_BINDING ?? 0) : 0),
    })

    const encoder = device.createCommandEncoder()
    encodeJfaWork(
      device,
      encoder,
      pipelines,
      raster.canvas,
      width,
      height,
      raster.pxRange,
      radius,
      outputTexture,
      transient,
      bufUsage,
      texUsage,
      pool,
    )

    if (mipLevelCount > 1) {
      if (spd) {
        encodeSpdMipmapChain(
          device,
          encoder,
          outputTexture,
          width,
          height,
          mipLevelCount,
          spd,
          pool,
        )
      } else {
        const mip = getDeviceMipPipeline(device, 'r8unorm')
        encodeMipmapChain(
          device,
          encoder,
          outputTexture,
          mipLevelCount,
          mip.pipeline,
          mip.sampler,
          mip.layout,
        )
      }
    }

    if (deferredBleed && raster.colorBand) {
      gpuColorLayer = encodeVanillaGpuColorLayer(
        device,
        encoder,
        width,
        raster.colorBand,
        deferredBleed,
        mipmaps,
        pool,
        transient,
      )
    }

    device.queue.submit([encoder.finish()])
    pool.resetRing()
  } catch (error) {
    void scopes.close()
    pool.endBuild(transient, false, true)
    gpuColorLayer?.gpuTexture?.destroy()
    outputTexture?.destroy()
    throw error
  }

  const rejection = await scopes.close()
  if (rejection !== null) {
    pool.endBuild(transient, false, true)
    devicePipelines.delete(device)
    vanillaMipPipelines.delete(device)
    vanillaSpdPipelines.get(device)?.dummyTexture.destroy()
    vanillaSpdPipelines.delete(device)
    gpuColorLayer?.gpuTexture?.destroy()
    outputTexture.destroy()
    throw new Error(`buildVanillaGpuSdfAtlas: the device rejected the atlas passes: ${rejection}`)
  }
  pool.endBuild(transient, retainPool, false)
  if (gpuColorLayer && raster.colorBand) takeDeferredColorBleed(raster.colorBand.data)

  let colorLayer: VanillaSdfColorLayer | undefined
  try {
    options.signal?.throwIfAborted()
    colorLayer =
      gpuColorLayer ??
      (raster.colorBand ? createGpuColorLayer(device, width, raster.colorBand, mipmaps) : undefined)
    const retainedTexture = outputTexture
    let disposed = false
    const { shapeTop } = raster as RasterAtlas & ShapeRows
    return {
      ...(shapeTop === undefined ? {} : { shapeTop }),
      ...(colorLayer ? { colorLayer } : {}),
      gpuTexture: retainedTexture,
      width,
      height,
      pxRange: raster.pxRange,
      bakeSize: raster.bakeSize,
      glyphs: raster.glyphs,
      mode: 'gpu',
      mipmaps,
      anisotropy: mipmaps ? Math.max(1, options.anisotropy ?? 1) : 1,
      dispose(): void {
        if (disposed) return
        disposed = true
        colorLayer?.gpuTexture?.destroy()
        retainedTexture.destroy()
      },
    }
  } catch (error) {
    ;(colorLayer ?? gpuColorLayer)?.gpuTexture?.destroy()
    outputTexture.destroy()
    throw error
  }
}

let warnedVanillaGpuFallback = false

/**
 * Engine-agnostic SDF atlas builder. Accepts a `GPUDevice`, an object holding `{ device }`
 * (such as a Mini3 `Renderer`), or `null`/`undefined` for CPU generation.
 * In `'auto'` mode (default), tries the WebGPU JFA path when a device is provided and falls
 * back to the exact CPU EDT encoder if the device is absent or rejects the passes.
 */
export async function buildVanillaSdfAtlas(
  deviceOrRenderer: VanillaGpuDeviceSource,
  raster: RasterAtlas,
  options: BuildSdfAtlasOptions = {},
  /** @internal */
  preparedWorker?: PreparedCpuWorker | null,
): Promise<VanillaSdfAtlas> {
  options.signal?.throwIfAborted()
  const mode = options.mode ?? 'auto'
  const device = resolveGpuDevice(deviceOrRenderer)

  if (mode === 'cpu') {
    if (raster.colorBand) flushDeferredColorBleed(raster.colorBand.data)
    const { buildVanillaCpuSdfAtlas } = await import('./vanillaCpuAtlas.js')
    return buildVanillaCpuSdfAtlas(raster, { ...options, device }, preparedWorker)
  }
  if (!device) {
    if (mode === 'gpu') {
      preparedWorker?.dispose()
      throw new Error(
        'buildVanillaSdfAtlas: mode "gpu" requires a WebGPU GPUDevice; use mode "auto" or "cpu" without a device',
      )
    }
    if (raster.colorBand) flushDeferredColorBleed(raster.colorBand.data)
    const { buildVanillaCpuSdfAtlas } = await import('./vanillaCpuAtlas.js')
    return buildVanillaCpuSdfAtlas(raster, options, preparedWorker)
  }

  if (mode === 'gpu') {
    preparedWorker?.dispose()
    return buildVanillaGpuSdfAtlas(device, raster, options)
  }

  try {
    const built = await buildVanillaGpuSdfAtlas(device, raster, options)
    preparedWorker?.dispose()
    return built
  } catch (error) {
    options.signal?.throwIfAborted()
    if (!warnedVanillaGpuFallback) {
      warnedVanillaGpuFallback = true
      console.warn(
        '[ultra-text] WebGPU JFA atlas generation failed; falling back to the CPU EDT generator.',
        error,
      )
    }
    if (raster.colorBand) flushDeferredColorBleed(raster.colorBand.data)
    const { buildVanillaCpuSdfAtlas } = await import('./vanillaCpuAtlas.js')
    return buildVanillaCpuSdfAtlas(raster, { ...options, device }, preparedWorker)
  }
}

export { buildVanillaSdfAtlas as buildSdfAtlas }

// ============================================================================
// Pure Typed-Array Instance Buffer Packers & In-Place Updaters
// ============================================================================

/** Unit quad vertex positions (`[0,0,0, 1,0,0, 1,1,0, 0,1,0]`, 4 vertices × 3 floats). */
export const UNIT_QUAD_POSITIONS = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0])

/** Unit quad vertex normals (`[0,0,1, ...]`, 4 vertices × 3 floats). */
export const UNIT_QUAD_NORMALS = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1])

/** Unit quad triangle indices (`[0, 1, 2, 0, 2, 3]`, 6 uint16 indices). */
export const UNIT_QUAD_INDICES = new Uint16Array([0, 1, 2, 0, 2, 3])

function measureGlyphLayout(snapshot: DomLayoutSnapshot): {
  hasMotion: boolean
  metaItemSize: 2 | 3
} {
  let hasMotion = snapshot.textShaping === 'browser'
  let metaItemSize: 2 | 3 = snapshot.sizeSwitched ? 3 : 2
  for (const glyph of snapshot.glyphs) {
    if (hasMotion && metaItemSize === 3) break
    if (glyph.motionOrigin !== undefined) hasMotion = true
    if (glyph.switchEm !== undefined) metaItemSize = 3
  }
  return { hasMotion, metaItemSize }
}

function writeMeta(target: Float32Array, index: number, size: number, glyph: GlyphLayout): void {
  target[index * size] = glyph.sequence
  target[index * size + 1] = glyph.z
  if (size === 3) target[index * size + 2] = glyph.switchEm ?? 0
}

function needsRunMotion(snapshot: DomLayoutSnapshot): boolean {
  return (
    snapshot.textShaping === 'browser' ||
    snapshot.glyphs.some((glyph) => glyph.motionOrigin !== undefined)
  )
}

function writeUvRect(target: Uint16Array, offset: number, slot: GlyphSlot): void {
  target[offset] = (slot.u0 * 65535 + 0.5) | 0
  target[offset + 1] = (slot.v1 * 65535 + 0.5) | 0
  target[offset + 2] = (slot.u1 * 65535 + 0.5) | 0
  target[offset + 3] = (slot.v0 * 65535 + 0.5) | 0
}

const unorm16Floor = (value: number): number =>
  Math.min(65535, Math.max(0, Math.floor(value * 65535)))

const unorm16Ceil = (value: number): number =>
  Math.min(65535, Math.max(0, Math.ceil(value * 65535)))

function writeTrim(target: Uint16Array, offset: number, slot: GlyphSlot, uvRects: Uint16Array) {
  const support = slot.support
  if (!support) {
    target[offset] = uvRects[offset]!
    target[offset + 1] = uvRects[offset + 1]!
    target[offset + 2] = uvRects[offset + 2]!
    target[offset + 3] = uvRects[offset + 3]!
    return
  }
  target[offset] = unorm16Floor(support.u0)
  target[offset + 1] = unorm16Ceil(support.v1)
  target[offset + 2] = unorm16Ceil(support.u1)
  target[offset + 3] = unorm16Floor(support.v0)
}

function writeGlyphRect(
  rects: Float32Array,
  offset: number,
  glyph: GlyphLayout,
  slot: GlyphSlot,
  bakeSize: number,
  shaped: boolean,
): void {
  const scale = glyph.fontSize / bakeSize
  const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
  const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
  rects[offset] = glyph.originX + slot.planeX0 * scaleX
  rects[offset + 1] = baseline + slot.planeY0 * scale
  rects[offset + 2] = glyph.originX + slot.planeX1 * scaleX
  rects[offset + 3] = baseline + slot.planeY1 * scale
}

export type GlyphAtlasLookup = Pick<VanillaSdfAtlas, 'bakeSize' | 'glyphs'>

function writeVanillaRunMotion(
  runMotion: Float32Array,
  index: number,
  ordinal: number,
  glyph: GlyphLayout,
  rects: Float32Array,
  offset: number,
): void {
  const rOffset = index * 3
  const origin = glyph.motionOrigin
  runMotion[rOffset] = origin ? origin[0] : (rects[offset]! + rects[offset + 2]!) * 0.5
  runMotion[rOffset + 1] = origin ? origin[1] : (rects[offset + 1]! + rects[offset + 3]!) * 0.5
  runMotion[rOffset + 2] = origin ? origin[2] : ordinal
}

function writeVanillaGlyphBatch(
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  rects: Float32Array,
  uvRects: Uint16Array,
  trims: Uint16Array | null,
  clips: Float32Array,
  colors: Uint8Array,
  metadata: Float32Array,
  metaItemSize: number,
  runMotion: Float32Array | null,
  motionOrdinals: Float32Array | undefined,
): [number, number, number, number] {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const shaped = snapshot.textShaping === 'browser'
  const bakeSize = atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const groupMotion = runMotion !== null && motionOrdinals === undefined
  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let previousGroup: number | undefined
  let grouped = 0
  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    if (groupMotion) {
      if (glyph.shapeGroup !== undefined && glyph.shapeGroup === previousGroup) grouped++
      previousGroup = glyph.shapeGroup
    }
    const slot = atlasGlyphs.get(glyph.glyphKey)
    if (!slot) continue
    const index = count++
    const offset = index * 4
    writeGlyphRect(rects, offset, glyph, slot, bakeSize, shaped)
    writeUvRect(uvRects, offset, slot)
    if (trims) writeTrim(trims, offset, slot, uvRects)
    const clip = glyph.clip
    clips[offset] = clip[0]
    clips[offset + 1] = clip[1]
    clips[offset + 2] = clip[2]
    clips[offset + 3] = clip[3]
    const color = glyph.color
    colors[offset] = byte(color[0])
    colors[offset + 1] = byte(color[1])
    colors[offset + 2] = byte(color[2])
    colors[offset + 3] = byte(color[3])
    writeMeta(metadata, index, metaItemSize, glyph)
    if (runMotion) {
      writeVanillaRunMotion(
        runMotion,
        index,
        motionOrdinals?.[ordinal] ?? ordinal - grouped,
        glyph,
        rects,
        offset,
      )
    }
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  return [count, maxSequence, minZ, maxZ]
}

/** Packs instanced glyph attribute arrays from a layout snapshot and SDF atlas. */
export function packGlyphInstances(
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  motionPadding = 0,
  motionOrdinals?: Float32Array,
): VanillaGlyphInstances {
  const { hasMotion, metaItemSize } = measureGlyphLayout(snapshot)
  const total = snapshot.glyphs.length
  const rects = new Float32Array(total * 4)
  const uvRects = new Uint16Array(total * 4)
  const clips = new Float32Array(total * 4)
  const colors = new Uint8Array(total * 4)
  const metadata = new Float32Array(total * metaItemSize)
  const runMotion = hasMotion || motionOrdinals ? new Float32Array(total * 3) : null
  const trims = runMotion ? null : new Uint16Array(total * 4)
  const [count, maxSequence, minZ, maxZ] = writeVanillaGlyphBatch(
    snapshot,
    atlas,
    rects,
    uvRects,
    trims,
    clips,
    colors,
    metadata,
    metaItemSize,
    runMotion,
    motionOrdinals,
  )

  const full = count === total
  return {
    count,
    maxSequence,
    rects: full ? rects : rects.subarray(0, count * 4),
    uvRects: full ? uvRects : uvRects.subarray(0, count * 4),
    trims: trims ? (full ? trims : trims.subarray(0, count * 4)) : null,
    clips: full ? clips : clips.subarray(0, count * 4),
    colors: full ? colors : colors.subarray(0, count * 4),
    metadata: full ? metadata : metadata.subarray(0, count * metaItemSize),
    metaItemSize,
    runMotion: runMotion ? (full ? runMotion : runMotion.subarray(0, count * 3)) : null,
    bounds: computeInstanceBounds(snapshot.width, snapshot.height, motionPadding, minZ, maxZ),
  }
}

/**
 * Rewrites the glyph instance arrays that change on a reflow (`rects`, `clips`, `metadata`,
 * `runMotion`, `bounds`) in place without reallocating. Returns `maxSequence`, or `null` when
 * the glyph count no longer matches.
 */
export function updateGlyphInstances(
  instances: VanillaGlyphInstances,
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  motionPadding = 0,
  motionOrdinals?: Float32Array,
): number | null {
  const { rects, clips, metadata, metaItemSize, runMotion, count: instanceCount } = instances
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  if (total < instanceCount) return null
  const groupMotion = runMotion !== null && motionOrdinals === undefined && needsRunMotion(snapshot)
  const shaped = snapshot.textShaping === 'browser'
  const bakeSize = atlas.bakeSize
  const atlasGlyphs = atlas.glyphs

  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let previousGroup: number | undefined
  let grouped = 0
  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    if (groupMotion) {
      if (glyph.shapeGroup !== undefined && glyph.shapeGroup === previousGroup) grouped++
      previousGroup = glyph.shapeGroup
    }
    const slot = atlasGlyphs.get(glyph.glyphKey)
    if (!slot) continue
    if (count >= instanceCount) return null
    const index = count++
    const offset = index * 4
    writeGlyphRect(rects, offset, glyph, slot, bakeSize, shaped)
    const clip = glyph.clip
    clips[offset] = clip[0]
    clips[offset + 1] = clip[1]
    clips[offset + 2] = clip[2]
    clips[offset + 3] = clip[3]
    metadata[index * metaItemSize] = glyph.sequence
    if (runMotion) {
      writeVanillaRunMotion(
        runMotion,
        index,
        motionOrdinals?.[ordinal] ?? ordinal - grouped,
        glyph,
        rects,
        offset,
      )
    }
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  if (count !== instanceCount) return null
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

/**
 * Rewrites all glyph instance arrays in place when the drawable count and layout match.
 * Returns `maxSequence`, or `null` without mutating when the buffers do not fit.
 */
export function updateGlyphContentInstances(
  instances: VanillaGlyphInstances,
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  motionPadding = 0,
  motionOrdinals?: Float32Array,
): number | null {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const expectedCount = instances.count
  if (total < expectedCount) return null
  const { hasMotion, metaItemSize } = measureGlyphLayout(snapshot)
  if (metaItemSize !== instances.metaItemSize) return null
  const wantsRun = hasMotion || !!motionOrdinals
  if (wantsRun !== (instances.runMotion !== null)) return null
  const atlasGlyphs = atlas.glyphs
  let drawable = 0
  for (let i = 0; i < total; i++) {
    if (atlasGlyphs.has(glyphs[i]!.glyphKey)) {
      drawable++
      if (drawable > expectedCount) return null
    } else if (drawable + (total - 1 - i) < expectedCount) {
      return null
    }
  }
  if (drawable !== expectedCount) return null

  const [, maxSequence, minZ, maxZ] = writeVanillaGlyphBatch(
    snapshot,
    atlas,
    instances.rects,
    instances.uvRects,
    instances.trims,
    instances.clips,
    instances.colors,
    instances.metadata,
    instances.metaItemSize,
    instances.runMotion,
    motionOrdinals,
  )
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

// ============================================================================
// Retained Engine-Agnostic Controllers: VanillaDomText & VanillaText
// ============================================================================

export interface VanillaDomTextRebuildOptions {
  signal?: AbortSignal
}

export type VanillaChangeReason = 'create' | 'rebuild' | 'reflow' | 'motion' | 'dispose'

/** Options for `VanillaDomText` (`DomText` / `DomSdf` in `ultra-text/vanilla`). */
export interface VanillaDomTextOptions extends Omit<
  DomSdfOptions,
  'fill' | 'vertex' | 'sharedAtlas' | 'side' | 'textBackend' | 'windfoil'
> {
  /** Optional shared `VanillaSdfAtlas` across multiple `VanillaDomText` instances. */
  sharedAtlas?: VanillaSdfAtlas
  /** Called after initial creation, rebuild, reflow, motion update, or disposal. */
  onChange?: (instance: VanillaDomText, reason: VanillaChangeReason) => void
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function makeAbortError(): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException('The operation was aborted', 'AbortError')
  }
  const error = new Error('The operation was aborted')
  error.name = 'AbortError'
  return error
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === 'AbortError'
}

function linkAbortSignals(...signals: (AbortSignal | undefined)[]): [AbortController, () => void] {
  const controller = new AbortController()
  const activeSignals = signals.filter((signal): signal is AbortSignal => signal !== undefined)
  for (const signal of activeSignals) {
    if (signal.aborted) {
      controller.abort(signal.reason ?? makeAbortError())
      return [controller, (): void => undefined]
    }
  }
  const listeners = activeSignals.map((signal) => {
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
          : new DOMException(String(signal.reason ?? 'The operation was aborted'), 'AbortError'),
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

function hasAllGlyphs(
  atlas: VanillaSdfAtlas,
  snapshot: DomLayoutSnapshot,
  colorGlyphsOption: ColorGlyphMode | undefined,
): boolean {
  const bitmap =
    colorGlyphsOption === 'none' && snapshot.requests.some((request) => request.shape?.bitmap)
  return snapshot.requests.every((request) => {
    const slot = atlas.glyphs.get(request.key)
    return (
      slot !== undefined &&
      !(colorGlyphsOption === 'none' && bitmap && !request.shape && slot.color) &&
      (!isColorCandidate(request, colorGlyphsOption) || slot.color !== undefined)
    )
  })
}

export class VanillaDomText {
  readonly element: HTMLElement
  readonly device: VanillaGpuDevice | null
  readonly options: Readonly<VanillaDomTextOptions>

  glyphs!: VanillaGlyphInstances
  plainRects: VanillaRectInstances | null = null
  litRects: VanillaRectInstances | null = null
  decorations: VanillaDecorationInstances | null = null
  tone: ResolvedTextTone | null = null
  motion: Required<SdfMotionOptions>

  #a!: VanillaSdfAtlas
  #s: DomLayoutSnapshot | null = null
  #rs: DomLayoutSnapshot | null = null
  #rf: ReflowState | null = null
  #rm: typeof ReflowMod | null = null
  #ex: typeof VanillaExtrasMod | null = null
  #w = 0
  #h = 0
  #as = ''
  #ls = ''
  #o = true
  #st!: DomSdfStats
  #ro: ResizeObserver | null = null
  #mo: MutationObserver | null = null
  #uf: (() => void) | null = null
  #f: number | null = null
  #ac: AbortController | null = null
  #rv = 0
  #av = 0
  #sel = false
  #d = false
  #cbs = new Set<(instance: VanillaDomText, reason: VanillaChangeReason) => void>()

  protected constructor(
    element: HTMLElement,
    deviceOrRenderer: VanillaGpuDeviceSource,
    options: VanillaDomTextOptions,
  ) {
    this.element = element
    this.device = resolveGpuDevice(deviceOrRenderer)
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
    deviceOrRenderer?: VanillaGpuDeviceSource,
    options: VanillaDomTextOptions = {},
  ): Promise<VanillaDomText> {
    if (!element.isConnected) {
      throw new Error('VanillaDomText.create requires a connected HTMLElement')
    }
    options.signal?.throwIfAborted()
    if (
      options.sharedAtlas &&
      (options.sharedAtlas.mipmaps !== (options.quality === 'high') ||
        ((options.colorGlyphs ?? 'emoji') !== 'none') !== Boolean(options.sharedAtlas.colorLayer))
    ) {
      throw new Error('VanillaDomText: sharedAtlas must match quality and colorGlyphs options')
    }

    const instance = new VanillaDomText(element, deviceOrRenderer, options)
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

  get atlas(): VanillaSdfAtlas {
    return this.#a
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

  subscribe(listener: (instance: VanillaDomText, reason: VanillaChangeReason) => void): () => void {
    this.#cbs.add(listener)
    return (): void => {
      this.#cbs.delete(listener)
    }
  }

  reflow(width: number): this {
    if (this.#d) {
      throw new Error('Cannot reflow a disposed VanillaDomText instance')
    }
    if (this.options.reflowable !== true || !this.#s) {
      throw new Error('VanillaDomText.reflow requires { reflowable: true } at creation time')
    }
    if (this.#s.textShaping === 'browser') {
      throw new Error(
        'VanillaDomText.reflow does not support textShaping: "browser"; call rebuild() after resizing',
      )
    }
    if (!Number.isFinite(width) || width <= 0) {
      throw new RangeError('VanillaDomText.reflow: width must be a positive finite number')
    }
    const reflowMod = this.#rm!
    const geometryStart = nowMs()
    let nextSnapshot: DomLayoutSnapshot
    try {
      nextSnapshot = reflowMod.reflowSnapshotWithState(
        this.#s,
        width,
        (this.#rf ??= reflowMod.createReflowState(this.#s)),
      )
      const motionPadding = Math.max(0, this.motion.strength)
      const maxSequence = updateGlyphInstances(this.glyphs, nextSnapshot, this.#a, motionPadding)
      if (maxSequence === null) {
        this.glyphs = packGlyphInstances(nextSnapshot, this.#a, motionPadding)
      }
      if (this.decorations) {
        const extras = this.#ex!
        const drawable = (key: string): boolean => this.#a.glyphs.has(key)
        if (
          !extras.updateDecorationInstances(
            this.decorations,
            nextSnapshot,
            this.glyphs.rects,
            drawable,
            motionPadding,
          )
        ) {
          this.decorations = extras.packDecorationInstances(
            nextSnapshot,
            this.glyphs.rects,
            drawable,
            motionPadding,
          )
        }
      }
    } catch (error) {
      // A failed pack may have overwritten a previously unobserved snapshot's working glyphs.
      if (this.#rs && this.#rs.glyphs === this.#rf?.glyphs) {
        this.#rs = reflowMod.reflowSnapshot(this.#s, this.#w)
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
      const padding = this.motion.strength
      let minZ = 0
      let maxZ = 0
      for (const glyph of this.#s.glyphs) {
        if (glyph.z < minZ) minZ = glyph.z
        if (glyph.z > maxZ) maxZ = glyph.z
      }
      this.glyphs.bounds = computeInstanceBounds(this.#w, this.#h, padding, minZ, maxZ)
    }
    this.notify('motion')
    return this
  }

  async rebuild(rebuildOptions: VanillaDomTextRebuildOptions = {}): Promise<this> {
    if (this.#d) {
      throw new Error('Cannot rebuild a disposed VanillaDomText instance')
    }
    if (!this.element.isConnected) {
      throw new Error('Cannot rebuild VanillaDomText when the source element is disconnected')
    }

    const version = ++this.#rv
    this.#ac?.abort(makeAbortError())
    const [controller, unlinkSignals] = linkAbortSignals(this.options.signal, rebuildOptions.signal)
    this.#ac = controller
    const { signal } = controller

    let nextAtlas: VanillaSdfAtlas | undefined
    let nextOwnsAtlas = true
    let preparedWorkerPromise: Promise<PreparedCpuWorker | null> | undefined
    let consumedWorker = false

    try {
      const opts = this.options
      const reflowPromise =
        opts.reflowable === true && !this.#rm
          ? import('../text/reflow.js').then((mod) => {
              this.#rm = mod
            })
          : undefined
      await waitForDocumentFonts(this.element.ownerDocument, signal)
      signal.throwIfAborted()

      const { device } = this
      const sharedAtlas = opts.sharedAtlas
      const currentAtlas = this.#a as VanillaSdfAtlas | undefined
      const gpuUpload = opts.atlasMode !== 'cpu' && typeof device?.createShaderModule === 'function'
      const prewarmMode = gpuUpload
        ? selectAtlasMode(hasDirectStoreFeature(device.features), opts.padding, device.limits)
        : 'multi'
      const cached = gpuUpload ? devicePipelines.get(device) : undefined
      const needsPrepare =
        gpuUpload &&
        (prewarmMode === 'tiled32'
          ? !cached?.tiledStoreWide
          : prewarmMode === 'sep12'
            ? !cached?.sep12
            : prewarmMode === 'tiled12'
              ? !cached?.tiledStore
              : !cached?.multi)
      if (needsPrepare && !sharedAtlas && !currentAtlas) {
        try {
          getDevicePipelines(device, prewarmMode)
          device.queue.submit([])
        } catch {
          // Deferred to buildVanillaSdfAtlas error handling.
        }
      } else if (
        !gpuUpload &&
        !sharedAtlas &&
        !currentAtlas &&
        opts.cpuWorker !== false &&
        typeof Worker !== 'undefined'
      ) {
        preparedWorkerPromise = import('./cpuWorker.js')
          .then((mod) => mod.prepareCpuWorker())
          .catch(() => null)
      }

      const layoutStart = nowMs()
      const snapshotOptions: DomSdfOptions = {
        ...(opts as Omit<VanillaDomTextOptions, 'sharedAtlas' | 'onChange'>),
        signal,
      }
      const snapshot = await collectDomSnapshot(this.element, snapshotOptions)
      const layoutReadMs = nowMs() - layoutStart
      signal.throwIfAborted()
      const hasRects = snapshot.rects.length > 0
      const hasDecorations = snapshot.glyphs.some((glyph) => Boolean(glyph.decorations?.length))
      const extrasPromise =
        (hasRects || hasDecorations) && !this.#ex
          ? import('./vanillaExtras.js').then((mod) => {
              this.#ex = mod
            })
          : undefined
      const nextTone = this.resolveCaptureTone(snapshot)

      const canUseSharedAtlas = Boolean(
        sharedAtlas && hasAllGlyphs(sharedAtlas, snapshot, opts.colorGlyphs),
      )
      const canReusePrivateAtlas = Boolean(
        !canUseSharedAtlas &&
        currentAtlas &&
        this.#o &&
        (this.#as === snapshot.atlasSignature ||
          hasAllGlyphs(currentAtlas, snapshot, opts.colorGlyphs)),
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
        if (reflowPromise) await reflowPromise
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition
        if (version !== this.#rv || this.#d) {
          throw makeAbortError()
        }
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
      const highQuality = opts.quality === 'high'
      if (canUseSharedAtlas && sharedAtlas) {
        nextAtlas = sharedAtlas
        nextOwnsAtlas = false
      } else if (canReusePrivateAtlas && currentAtlas) {
        nextAtlas = currentAtlas
        nextOwnsAtlas = true
      } else {
        const raster = await rasterizeGlyphAtlas(this.element.ownerDocument, snapshot.requests, {
          ...opts,
          previousAtlas: currentAtlas !== sharedAtlas ? currentAtlas : undefined,
          ...(gpuUpload ? { gpuUpload, deferColorBleed: true } : {}),
          signal,
        })
        signal.throwIfAborted()
        const preparedWorker = preparedWorkerPromise ? await preparedWorkerPromise : undefined
        consumedWorker = true
        nextAtlas = await buildVanillaSdfAtlas(
          device,
          raster,
          {
            ...(opts.cpuWorker === undefined ? {} : { cpuWorker: opts.cpuWorker }),
            mode: opts.atlasMode ?? 'auto',
            mipmaps: highQuality,
            anisotropy: highQuality ? 4 : 1,
            signal,
          },
          preparedWorker,
        )
        ;(nextAtlas as VanillaSdfAtlas & { colorGlyphs?: ColorGlyphMode }).colorGlyphs =
          opts.colorGlyphs ?? 'emoji'
        nextOwnsAtlas = true
      }
      const atlasBuildMs = canUseSharedAtlas || canReusePrivateAtlas ? 0 : nowMs() - atlasStart
      if (extrasPromise) await extrasPromise
      if (reflowPromise) await reflowPromise
      signal.throwIfAborted()

      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition
      if (version !== this.#rv || this.#d) {
        throw makeAbortError()
      }

      const resolvedAtlas = nextAtlas
      const geometryStart = nowMs()
      const motionPadding = Math.max(0, this.motion.strength)
      const drawable = (key: string): boolean => resolvedAtlas.glyphs.has(key)

      const currentGlyphs = this.glyphs as VanillaGlyphInstances | undefined
      if (
        !currentGlyphs ||
        updateGlyphContentInstances(currentGlyphs, snapshot, resolvedAtlas, motionPadding) === null
      ) {
        this.glyphs = packGlyphInstances(snapshot, resolvedAtlas, motionPadding)
      }

      if (hasRects) {
        const extras = this.#ex!
        if (!this.plainRects || !extras.updateRectInstances(this.plainRects, snapshot, false)) {
          this.plainRects = extras.packRectInstances(snapshot, false)
        }
        if (!this.litRects || !extras.updateRectInstances(this.litRects, snapshot, true)) {
          this.litRects = extras.packRectInstances(snapshot, true)
        }
      } else {
        this.plainRects = null
        this.litRects = null
      }

      if (hasDecorations) {
        const extras = this.#ex!
        if (
          !this.decorations ||
          !extras.updateDecorationInstances(
            this.decorations,
            snapshot,
            this.glyphs.rects,
            drawable,
            motionPadding,
          )
        ) {
          this.decorations = extras.packDecorationInstances(
            snapshot,
            this.glyphs.rects,
            drawable,
            motionPadding,
          )
        }
      } else {
        this.decorations = null
      }
      const geometryBuildMs = nowMs() - geometryStart

      const previousAtlas = this.#a as VanillaSdfAtlas | undefined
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

      let textGlyphs = 0
      let shapes = 0
      let colorGlyphCount = 0
      for (const glyph of snapshot.glyphs) {
        if (glyph.shapeGroup !== undefined) shapes++
        else {
          textGlyphs++
          if (resolvedAtlas.glyphs.get(glyph.glyphKey)?.color) colorGlyphCount++
        }
      }
      const mipFactor = highQuality ? 4 / 3 : 1
      const colorBytes = resolvedAtlas.colorLayer
        ? resolvedAtlas.width * resolvedAtlas.colorLayer.height * 4
        : 0
      const textStorageBytes = Math.round(
        (resolvedAtlas.width * resolvedAtlas.height + colorBytes) * mipFactor,
      )
      const draws =
        (this.plainRects ? 1 : 0) +
        (this.litRects ? 1 : 0) +
        (this.glyphs.count > 0 ? 1 : 0) +
        (this.decorations ? 1 : 0)

      this.#st = Object.freeze({
        colorGlyphs: colorGlyphCount,
        shapes,
        fallbackGlyphs: 0,
        switchableGlyphs: 0,
        atlasBuildMs,
        layoutReadMs,
        geometryBuildMs,
        glyphs: textGlyphs,
        rects: snapshot.rects.length,
        lines: snapshot.lineCount,
        draws,
        atlasWidth: resolvedAtlas.width,
        atlasHeight: resolvedAtlas.height,
        textBackend: 'sdf',
        atlasMode: resolvedAtlas.mode,
        textStorageBytes,
      })

      if (previousAtlas && previousOwnsAtlas && previousAtlas !== resolvedAtlas) {
        previousAtlas.dispose()
      }
      if (this.#av > 1) {
        this.notify('rebuild')
      }
      return this
    } catch (error) {
      if (nextAtlas && nextOwnsAtlas && nextAtlas !== (this.#a as VanillaSdfAtlas | undefined)) {
        nextAtlas.dispose()
      }
      throw error
    } finally {
      if (preparedWorkerPromise && !consumedWorker) {
        void preparedWorkerPromise.then((worker) => worker?.dispose())
      }
      unlinkSignals()
      if (this.#ac === controller) {
        this.#ac = null
      }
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
    if (this.#sel) {
      this.element.classList.remove('sdf-selectable')
      this.#sel = false
    }
    const currentAtlas = this.#a as VanillaSdfAtlas | undefined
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

  protected notify(reason: VanillaChangeReason): void {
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
    const schedule = (): void => {
      if (this.#d || this.#f !== null) return
      if (typeof requestAnimationFrame === 'function') {
        this.#f = requestAnimationFrame(() => {
          this.#f = null
          if (this.#d || !this.element.isConnected) return
          void this.rebuild().catch((error: unknown) => {
            if (!isAbortError(error)) {
              this.options.onError?.(error)
            }
          })
        })
      }
    }
    if (typeof ResizeObserver !== 'undefined') {
      this.#ro = new ResizeObserver(schedule)
      this.#ro.observe(this.element)
    }
    if (typeof MutationObserver !== 'undefined') {
      this.#mo = new MutationObserver(schedule)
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
      fonts.addEventListener('loadingdone', schedule)
      this.#uf = (): void => {
        fonts.removeEventListener('loadingdone', schedule)
      }
    }
  }
}

export { VanillaDomText as DomSdf, VanillaDomText as DomText }

export interface VanillaTextOptions extends VanillaDomTextOptions {
  device?: VanillaGpuDeviceSource
  renderer?: VanillaGpuDeviceSource
  css?: TextCss
  cssClass?: TextClass
  parent?: HTMLElement
}

const UNITLESS_CSS = new Set(
  'aspect-ratio columns column-count fill-opacity flex flex-grow flex-shrink font-weight grid-column grid-row line-clamp line-height opacity order orphans scale stroke-opacity tab-size widows z-index zoom'.split(
    ' ',
  ),
)

const BASE_TEXT_STYLE: Readonly<Record<string, string>> = {
  position: 'fixed',
  left: '0',
  top: '0',
  margin: '0',
  pointerEvents: 'none',
  userSelect: 'none',
  webkitUserSelect: 'none',
  // Clipped, not `visibility: hidden`: the capture skips hidden elements, so a hidden source gave
  // a text without glyphs. The Three.js `Text` hides its host the same way (dom/textHost.ts).
  clipPath: 'inset(100%)',
  zIndex: '-2147483648',
}

function kebabProperty(name: string): string {
  if (name.startsWith('--')) return name
  return name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)
}

function applyBaseStyle(element: HTMLElement): void {
  for (const [property, value] of Object.entries(BASE_TEXT_STYLE)) {
    element.style.setProperty(kebabProperty(property), value)
  }
}

function applyTextCss(element: HTMLElement, css: TextCss | undefined): void {
  element.removeAttribute('style')
  if (typeof css === 'string') {
    element.style.cssText = css
  } else if (css) {
    for (const [rawName, rawValue] of Object.entries(css)) {
      if (rawValue === undefined || rawValue === null) continue
      const property = kebabProperty(rawName)
      const value =
        typeof rawValue === 'number' && !property.startsWith('--') && !UNITLESS_CSS.has(property)
          ? `${String(rawValue)}px`
          : String(rawValue)
      element.style.setProperty(property, value)
    }
  }
  applyBaseStyle(element)
}

function classTokens(cssClass: TextClass | undefined): string[] {
  if (!cssClass) return []
  const raw =
    typeof cssClass === 'string'
      ? [cssClass]
      : Array.isArray(cssClass)
        ? (cssClass as readonly string[])
        : Object.entries(cssClass)
            .filter(([, enabled]) => Boolean(enabled))
            .map(([name]) => name)
  return raw.flatMap((entry) => entry.split(/\s+/)).filter(Boolean)
}

function createOwnedTextElement(text: string, options: VanillaTextOptions): HTMLElement {
  const parent = options.parent ?? (typeof document !== 'undefined' ? document.body : null)
  if (!parent?.isConnected) {
    throw new Error('VanillaText requires a connected parent element or document.body')
  }
  const element = parent.ownerDocument.createElement('div')
  element.setAttribute('data-sdf-block', '')
  element.setAttribute('aria-hidden', 'true')
  element.textContent = text
  applyTextCss(element, options.css)
  parent.appendChild(element)
  return element
}

function stripTextOnlyOptions(options: VanillaTextOptions): VanillaDomTextOptions {
  const domOptions: VanillaTextOptions = { ...options }
  delete domOptions.css
  delete domOptions.cssClass
  delete domOptions.parent
  delete domOptions.device
  delete domOptions.renderer
  return domOptions
}

export class VanillaText extends VanillaDomText {
  readonly ready: Promise<this>
  #t: string
  #c: string[] = []

  constructor(text: string, options: VanillaTextOptions = {}) {
    options.signal?.throwIfAborted()
    const element = createOwnedTextElement(text, options)
    super(element, options.device ?? options.renderer, stripTextOnlyOptions(options))
    this.#t = text
    this.#acls(options.cssClass)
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

  static override create(text: string, options?: VanillaTextOptions): Promise<VanillaText>
  static override create(
    element: HTMLElement,
    deviceOrRenderer?: VanillaGpuDeviceSource,
    options?: VanillaDomTextOptions,
  ): Promise<VanillaDomText>
  static override async create(
    textOrElement: string | HTMLElement,
    optionsOrDevice?: VanillaTextOptions | VanillaGpuDeviceSource,
    maybeOptions?: VanillaDomTextOptions,
  ): Promise<VanillaDomText> {
    if (typeof textOrElement === 'string') {
      const instance = new VanillaText(
        textOrElement,
        (optionsOrDevice as VanillaTextOptions | undefined) ?? {},
      )
      return instance.ready
    }
    return super.create(textOrElement, optionsOrDevice as VanillaGpuDeviceSource, maybeOptions)
  }

  get text(): string {
    return this.#t
  }

  set text(value: string) {
    this.#t = value
    if (!this.isDisposed) {
      this.element.textContent = value
    }
  }

  async setText(value: string, options?: VanillaDomTextRebuildOptions): Promise<this> {
    this.text = value
    return this.rebuild(options)
  }

  async setCss(css: TextCss | undefined, options?: VanillaDomTextRebuildOptions): Promise<this> {
    if (!this.isDisposed) applyTextCss(this.element, css)
    return this.rebuild(options)
  }

  async setClass(
    cssClass: TextClass | undefined,
    options?: VanillaDomTextRebuildOptions,
  ): Promise<this> {
    if (!this.isDisposed) this.#acls(cssClass)
    return this.rebuild(options)
  }

  override dispose(): void {
    const wasDisposed = this.isDisposed
    super.dispose()
    if (!wasDisposed) {
      this.element.remove()
    }
  }

  protected override resolveCaptureTone(snapshot: DomLayoutSnapshot): ResolvedTextTone | null {
    return resolveDomTextTone(this.element, this.options.tone, {
      glyphs: snapshot.glyphs,
      rects: snapshot.rects,
      rootRect: this.options.includeRootBackground !== false,
      page: false,
    })
  }

  #acls(cssClass: TextClass | undefined): void {
    if (this.#c.length > 0) {
      this.element.classList.remove(...this.#c)
    }
    this.#c = classTokens(cssClass)
    if (this.#c.length > 0) {
      this.element.classList.add(...this.#c)
    }
  }
}

export { VanillaText as Text }
