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
import { isUnclippedSnapshot, withImmutableCapture } from '../dom/markup.js'
import { collectDomSnapshot } from '../dom/snapshot.js'
import { snapshotsEqual } from '../dom/snapshotsEqual.js'
import { resolveDomTextTone, type ResolvedTextTone } from '../dom/tone.js'
import { gpuAtlasDevices, prefersColdCpuDevice, type ColdAtlasDevice } from './coldAtlas.js'
import type { PreparedCpuWorker } from './cpuWorker.js'
import { shouldUseCpuWorker } from './cpuWorkerPolicy.js'
import {
  canUseGpuColorBleed,
  checkCommonAtlasLimits,
  deleteJfaDeviceCache,
  edtRadius,
  flushDeferredColorBleed,
  getJfaDeviceCache,
  getSyncJfaPipelines,
  loadJfaWgsl,
  openErrorScopes,
  peekDeferredColorBleed,
  prepareJfaDevicePasses,
  selectAtlasMode,
  selectWorkgroupDimension,
  shouldUseTiledStrips,
  startAsyncJfaPipelines,
  supportsAsyncAtlasPipelines,
  supportsDirectStore as hasDirectStoreFeature,
  takeDeferredColorBleed,
  TILED_MAX_TEXELS,
} from './gpuCommon.js'
import { encodeJfaWork, getDeviceGpuPool } from './gpuUpload.js'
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
  createGpuColorLayer,
  mipCount,
  resolveGpuDevice,
  texUsageOf,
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

function estimateTexels(element?: HTMLElement, bakeSize = 96, padding = 12): number {
  const text = element?.textContent
  return text && text.length > 48
    ? new Set(text.slice(0, 4096)).size * (bakeSize + padding * 2) ** 2 * 0.75
    : 0
}

/** Starts what a device's first atlas waits for, while the caller reads the DOM. */
function prepareAtlasPasses(
  device: VanillaGpuDevice,
  pxRange = 12,
  mipmaps = false,
  element?: HTMLElement,
  bakeSize = 96,
): void {
  gpuAtlasDevices.add(device)
  const directStore = hasDirectStoreFeature(device.features)
  const workgroupDim = selectWorkgroupDimension(device.limits)
  if (mipmaps) {
    void import('./gpuMipmaps.js')
      .then((mipMod) =>
        mipMod.canUseSpdMips(device, directStore, workgroupDim)
          ? mipMod.prepareSpdMipPipelineAsync(device)
          : mipMod.prepareMipPipelineAsync(device, 'r8unorm'),
      )
      .catch(() => undefined)
  }
  const expectedTexels = estimateTexels(element, bakeSize, pxRange)
  const side = expectedTexels > 0 ? Math.ceil(Math.sqrt(expectedTexels)) : 0
  const mode = selectAtlasMode(directStore, pxRange, device.limits, side, side)
  const strip = expectedTexels > 0 && shouldUseTiledStrips(device, mode, side, side)
  const compile = (): void => {
    try {
      if (prepareJfaDevicePasses(device, workgroupDim, directStore, mode, strip)) {
        device.queue.submit([])
      }
    } catch {
      // Deferred to buildVanillaSdfAtlas error handling.
    }
  }
  const loading = loadJfaWgsl(device, directStore, mode)
  if (loading) void loading.then(compile, () => undefined)
  else compile()
}

export async function buildVanillaGpuSdfAtlas(
  device: VanillaGpuDevice,
  raster: RasterAtlas,
  options: Omit<BuildSdfAtlasOptions, 'mode'> = {},
): Promise<VanillaSdfAtlas> {
  options.signal?.throwIfAborted()
  gpuAtlasDevices.add(device)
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

  const mipmaps = options.mipmaps === true
  const mipLevelCount = mipCount(width, height, mipmaps)
  const rawBleed = raster.colorBand ? peekDeferredColorBleed(raster.colorBand.data) : undefined
  const deferredBleed =
    rawBleed && canUseGpuColorBleed(device.limits, rawBleed.width, rawBleed.height)
      ? rawBleed
      : undefined
  const [, mipMod, bleedMod] = await Promise.all([
    loadJfaWgsl(device, directStore, mode),
    mipmaps ? import('./gpuMipmaps.js') : undefined,
    deferredBleed ? import('./gpuColorBleed.js') : undefined,
  ])

  const workgroupDim = selectWorkgroupDimension(device.limits)
  const strip = shouldUseTiledStrips(device, mode, width, height)
  const useSpdMips = !!mipMod?.canUseSpdMips(device, directStore, workgroupDim)
  const jfaCache = getJfaDeviceCache(device, workgroupDim, directStore)
  let prebuiltJfa = strip ? jfaCache?.stripBuilt : jfaCache?.built[mode]
  const jfaInFlight =
    (strip ? jfaCache?.stripPending : jfaCache?.pending[mode]) ??
    (!prebuiltJfa && supportsAsyncAtlasPipelines(device, directStore)
      ? startAsyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
      : undefined)
  const [resolvedJfa] = await Promise.all([
    jfaInFlight,
    mipMod
      ? useSpdMips
        ? mipMod.prepareSpdMipPipelineAsync(device)
        : mipMod.prepareMipPipelineAsync(device, 'r8unorm')
      : undefined,
    bleedMod ? bleedMod.prepareBleedPipelinesAsync(device) : undefined,
    raster.colorBand && mipMod
      ? mipMod.prepareMipPipelineAsync(device, 'rgba8unorm-srgb')
      : undefined,
  ])
  if (resolvedJfa) prebuiltJfa = resolvedJfa

  const bufUsage = bufUsageOf()
  const texUsage = texUsageOf()
  const scopes = openErrorScopes(device)
  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  let outputTexture: VanillaGpuTexture | undefined
  let gpuColorLayer: VanillaSdfColorLayer | undefined
  const transient: { destroy(): void }[] = []

  try {
    const pipelines =
      prebuiltJfa ?? getSyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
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

    if (useSpdMips) {
      mipMod!.encodeSpdMipmapChain(
        device,
        encoder,
        outputTexture,
        width,
        height,
        mipLevelCount,
        mipMod!.getDeviceSpdMipPipeline(device),
        pool,
      )
    } else {
      mipMod?.encodeMipmapChain(device, encoder, outputTexture, mipLevelCount, 'r8unorm')
    }

    if (deferredBleed && raster.colorBand && bleedMod) {
      const { data, top, height: bandHeight } = raster.colorBand
      const gpuTexture = bleedMod.encodeGpuColorBleed(
        device,
        encoder,
        deferredBleed,
        pool,
        transient,
        mipMod,
      )
      gpuColorLayer = { data, gpuTexture, width, top, height: bandHeight }
    }

    device.queue.submit([encoder.finish()])
    pool.resetRing()
  } catch (error) {
    void scopes.close()
    pool.endBuild(transient, false, true)
    try {
      gpuColorLayer?.gpuTexture?.destroy()
    } finally {
      outputTexture?.destroy()
    }
    throw error
  }

  const rejection = await scopes.close()
  if (rejection !== null) {
    pool.endBuild(transient, false, true)
    deleteJfaDeviceCache(device)
    mipMod?.clearDeviceMipPipelines(device)
    try {
      gpuColorLayer?.gpuTexture?.destroy()
    } finally {
      outputTexture.destroy()
    }
    throw new Error(`buildVanillaGpuSdfAtlas: the device rejected the atlas passes: ${rejection}`)
  }
  pool.endBuild(transient, retainPool, false)
  if (gpuColorLayer && raster.colorBand) takeDeferredColorBleed(raster.colorBand.data)

  let colorLayer: VanillaSdfColorLayer | undefined
  try {
    options.signal?.throwIfAborted()
    colorLayer =
      gpuColorLayer ??
      (raster.colorBand
        ? (flushDeferredColorBleed(raster.colorBand.data),
          createGpuColorLayer(device, width, raster.colorBand, mipMod))
        : undefined)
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
        try {
          colorLayer?.gpuTexture?.destroy()
        } finally {
          retainedTexture.destroy()
        }
      },
    }
  } catch (error) {
    try {
      ;(colorLayer ?? gpuColorLayer)?.gpuTexture?.destroy()
    } finally {
      outputTexture.destroy()
    }
    throw error
  }
}

let warnedVanillaGpuFallback = false

/**
 * Engine-agnostic SDF atlas builder. Accepts a `GPUDevice`, an object holding `{ device }`
 * (such as an engine's renderer), or `null`/`undefined` for CPU generation.
 * In `'auto'` mode (default), can choose CPU for small, cold monochrome atlases on Windows,
 * and otherwise tries the WebGPU JFA path when a device is provided, falling back to the
 * exact CPU EDT encoder if the device is absent or rejects the passes.
 */
export async function buildVanillaSdfAtlas(
  deviceOrRenderer: VanillaGpuDeviceSource,
  raster: RasterAtlas,
  options: BuildSdfAtlasOptions = {},
  /** @internal */
  preparedWorker?: PreparedCpuWorker | null,
  /** @internal */
  controllerPolicy = false,
): Promise<VanillaSdfAtlas> {
  if (options.signal?.aborted) {
    preparedWorker?.dispose()
    options.signal.throwIfAborted()
  }
  const mode = options.mode ?? 'auto'
  const device = resolveGpuDevice(deviceOrRenderer)

  const fallbackCpu = async (withDevice: boolean, useWorkerPolicy = controllerPolicy) => {
    try {
      if (raster.colorBand) flushDeferredColorBleed(raster.colorBand.data)
      const { buildVanillaCpuSdfAtlas } = await import('./vanillaCpuAtlas.js')
      return await buildVanillaCpuSdfAtlas(
        raster,
        withDevice ? { ...options, device } : options,
        preparedWorker,
        useWorkerPolicy,
      )
    } catch (error) {
      preparedWorker?.dispose()
      throw error
    }
  }
  if (mode === 'cpu') return fallbackCpu(true)
  if (!device) {
    if (mode === 'gpu') {
      preparedWorker?.dispose()
      throw new Error(
        'buildVanillaSdfAtlas: mode "gpu" requires a WebGPU GPUDevice; use mode "auto" or "cpu" without a device',
      )
    }
    return fallbackCpu(false)
  }

  if (mode === 'gpu') {
    preparedWorker?.dispose()
    return buildVanillaGpuSdfAtlas(device, raster, options)
  }

  if (
    !raster.colorBand &&
    !('shapeTop' in raster) &&
    raster.width * raster.height <= TILED_MAX_TEXELS &&
    prefersColdCpuDevice(device as ColdAtlasDevice, mode, options.mipmaps === true, raster.pxRange)
  ) {
    try {
      return await fallbackCpu(true, true)
    } catch {
      preparedWorker?.dispose()
      options.signal?.throwIfAborted()
      return buildVanillaGpuSdfAtlas(device, raster, options)
    }
  }

  try {
    const built = await buildVanillaGpuSdfAtlas(device, raster, options)
    preparedWorker?.dispose()
    return built
  } catch (error) {
    if (options.signal?.aborted) {
      preparedWorker?.dispose()
      options.signal.throwIfAborted()
    }
    if (!warnedVanillaGpuFallback) {
      warnedVanillaGpuFallback = true
      console.warn(
        '[ultra-text] WebGPU JFA atlas generation failed; falling back to the CPU EDT generator.',
        error,
      )
    }
    return fallbackCpu(true)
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

export interface VanillaPackOptions {
  /** Omit `clips` when every drawn glyph rect lies inside its clip box. Defaults to `false`. */
  readonly omitUnclipped?: boolean
  /** Omit `metadata` when `!sizeSwitched` and every drawn glyph shares a constant `z`. Defaults to `false`. */
  readonly omitZeroMeta?: boolean
  /** Optional instance capacity headroom for in-place growth in `updateGlyphContentInstances`. */
  readonly capacity?: number
}

export interface VanillaGlyphDirtyRanges {
  readonly rects: readonly [number, number]
  readonly uvRects: readonly [number, number]
  readonly trims: readonly [number, number]
  readonly clips: readonly [number, number]
  readonly colors: readonly [number, number]
  readonly metadata: readonly [number, number]
  readonly runMotion: readonly [number, number]
}

interface VanillaGlyphBacking {
  readonly capacity: number
  readonly hasHeadroom: boolean
  readonly rects: Float32Array
  readonly uvRects: Uint16Array
  readonly trims: Uint16Array | null
  readonly clips: Float32Array | null
  readonly colors: Uint8Array
  readonly metadata: Float32Array | null
  readonly runMotion: Float32Array | null
}

const glyphBackings = new WeakMap<VanillaGlyphInstances, VanillaGlyphBacking>()
const glyphDirtyRanges = new WeakMap<VanillaGlyphInstances, VanillaGlyphDirtyRanges>()
const exposedSnapshots = new WeakSet<DomLayoutSnapshot>()

/** @internal Returns per-attribute `[start, end)` scalar dirty ranges from the latest in-place update. */
export function getGlyphDirtyRanges(
  instances: VanillaGlyphInstances,
): VanillaGlyphDirtyRanges | null {
  return glyphDirtyRanges.get(instances) ?? null
}

const vDirtyBounds = new Int32Array(14)
const UNCHANGED_RANGE: readonly [number, number] = [0, -1]

function markVDirty(slot: number, start: number, end: number): void {
  const b = slot * 2
  if (vDirtyBounds[b + 1]! < 0) vDirtyBounds[b] = start
  vDirtyBounds[b + 1] = end
}

function writeVFloat4(
  arr: Float32Array,
  off: number,
  a: number,
  b: number,
  c: number,
  d: number,
  cmp: boolean,
  track: boolean,
  slot: number,
): void {
  if (cmp) {
    const fa = Math.fround(a),
      fb = Math.fround(b),
      fc = Math.fround(c),
      fd = Math.fround(d)
    if (arr[off] === fa && arr[off + 1] === fb && arr[off + 2] === fc && arr[off + 3] === fd) {
      return
    }
    arr[off] = fa
    arr[off + 1] = fb
    arr[off + 2] = fc
    arr[off + 3] = fd
    markVDirty(slot, off, off + 4)
    return
  }
  arr[off] = a
  arr[off + 1] = b
  arr[off + 2] = c
  arr[off + 3] = d
  if (track) markVDirty(slot, off, off + 4)
}

function writeVU16_4(
  arr: Uint16Array,
  off: number,
  a: number,
  b: number,
  c: number,
  d: number,
  cmp: boolean,
  track: boolean,
  slot: number,
): void {
  if (!cmp || arr[off] !== a || arr[off + 1] !== b || arr[off + 2] !== c || arr[off + 3] !== d) {
    arr[off] = a
    arr[off + 1] = b
    arr[off + 2] = c
    arr[off + 3] = d
    if (track) markVDirty(slot, off, off + 4)
  }
}

function vDirtySnapshot(): VanillaGlyphDirtyRanges {
  const r = (slot: number): readonly [number, number] =>
    vDirtyBounds[slot * 2 + 1]! < 0
      ? UNCHANGED_RANGE
      : [vDirtyBounds[slot * 2]!, vDirtyBounds[slot * 2 + 1]!]
  return {
    rects: r(0),
    clips: r(1),
    uvRects: r(2),
    trims: r(3),
    colors: r(4),
    metadata: r(5),
    runMotion: r(6),
  }
}

function constantDepth(glyphs: readonly GlyphLayout[]): number | null {
  const len = glyphs.length
  if (len === 0) return 0
  const z0 = glyphs[0]!.z
  for (let i = 1; i < len; i++) {
    if (glyphs[i]!.z !== z0) return null
  }
  return z0
}

function hasClippedGlyph(snapshot: DomLayoutSnapshot, atlas: GlyphAtlasLookup): boolean {
  if (isUnclippedSnapshot(snapshot)) return false
  const glyphs = snapshot.glyphs
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  for (const glyph of glyphs) {
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) continue
    const scale = glyph.fontSize * invBakeSize
    const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
    const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
    const r0 = glyph.originX + slot.planeX0 * scaleX
    const r1 = baseline + slot.planeY0 * scale
    const r2 = glyph.originX + slot.planeX1 * scaleX
    const r3 = baseline + slot.planeY1 * scale
    const clip = glyph.clip
    if (r0 < clip[0] || r1 < clip[1] || r2 > clip[2] || r3 > clip[3]) return true
  }
  return false
}

function measureGlyphLayout(snapshot: DomLayoutSnapshot): {
  hasMotion: boolean
  metaItemSize: 2 | 3
  constZ: number | null
} {
  const glyphs = snapshot.glyphs
  const len = glyphs.length
  let hasMotion = snapshot.textShaping === 'browser'
  let metaItemSize: 2 | 3 = snapshot.sizeSwitched ? 3 : 2
  if (len === 0) return { hasMotion, metaItemSize, constZ: 0 }
  const z0 = glyphs[0]!.z
  let sameZ = true
  for (let i = 0; i < len; i++) {
    const glyph = glyphs[i]!
    if (glyph.z !== z0) sameZ = false
    if (glyph.motionOrigin !== undefined) hasMotion = true
    if (glyph.switchEm !== undefined) metaItemSize = 3
  }
  return { hasMotion, metaItemSize, constZ: sameZ ? z0 : null }
}

const unorm16Floor = (value: number): number =>
  Math.min(65535, Math.max(0, Math.floor(value * 65535)))

const unorm16Ceil = (value: number): number =>
  Math.min(65535, Math.max(0, Math.ceil(value * 65535)))

export type GlyphAtlasLookup = Pick<VanillaSdfAtlas, 'bakeSize' | 'glyphs'>

const vanillaBatchSummary: [number, number, number, number, number] = [0, 0, 0, 0, 0]

function writeVanillaRunMotion(
  runMotion: Float32Array,
  index: number,
  ordinal: number,
  glyph: GlyphLayout,
  rects: Float32Array,
  offset: number,
  cmp = false,
  track = false,
): void {
  const rOffset = index * 3
  const origin = glyph.motionOrigin
  const x = origin ? origin[0] : (rects[offset]! + rects[offset + 2]!) * 0.5
  const y = origin ? origin[1] : (rects[offset + 1]! + rects[offset + 3]!) * 0.5
  const z = origin ? origin[2] : ordinal
  if (cmp) {
    const fx = Math.fround(x),
      fy = Math.fround(y),
      fz = Math.fround(z)
    if (
      runMotion[rOffset] === fx &&
      runMotion[rOffset + 1] === fy &&
      runMotion[rOffset + 2] === fz
    ) {
      return
    }
    runMotion[rOffset] = fx
    runMotion[rOffset + 1] = fy
    runMotion[rOffset + 2] = fz
    markVDirty(6, rOffset, rOffset + 3)
    return
  }
  runMotion[rOffset] = x
  runMotion[rOffset + 1] = y
  runMotion[rOffset + 2] = z
  if (track) markVDirty(6, rOffset, rOffset + 3)
}

function writeVanillaGlyphBatch(
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  rects: Float32Array,
  uvRects: Uint16Array | null,
  trims: Uint16Array | null,
  clips: Float32Array | null,
  colors: Uint8Array | null,
  metadata: Float32Array | null,
  metaItemSize: number,
  runMotion: Float32Array | null,
  motionOrdinals: Float32Array | undefined,
  maxCount = Infinity,
  trackDirty = false,
  prevCount = 0,
): [number, number, number, number, number] | null {
  if (trackDirty) {
    for (let i = 0; i < 14; i += 2) {
      vDirtyBounds[i] = 0
      vDirtyBounds[i + 1] = -1
    }
  }
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const shaped = snapshot.textShaping === 'browser'
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const trustUnclipped = isUnclippedSnapshot(snapshot)
  const groupMotion =
    runMotion !== null &&
    motionOrdinals === undefined &&
    (uvRects !== null || measureGlyphLayout(snapshot).hasMotion)
  let count = 0
  let maxSequence = 0
  let minZ = 0
  let maxZ = 0
  let sawClipped = 0
  let previousGroup: number | undefined
  let grouped = 0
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
  for (let ordinal = 0; ordinal < total; ordinal++) {
    const glyph = glyphs[ordinal]!
    if (groupMotion) {
      if (glyph.shapeGroup !== undefined && glyph.shapeGroup === previousGroup) grouped++
      previousGroup = glyph.shapeGroup
    }
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) continue
    if (count >= maxCount) return null
    const index = count++
    const cmp = trackDirty && index < prevCount
    const offset = index * 4
    const scale = glyph.fontSize * invBakeSize
    const scaleX = shaped && slot.advance > 0 ? glyph.advance / slot.advance : scale
    const baseline = glyph.lineBottom + (glyph.baselineOffset ?? slot.descent * scale)
    const r0 = glyph.originX + slot.planeX0 * scaleX
    const r1 = baseline + slot.planeY0 * scale
    const r2 = glyph.originX + slot.planeX1 * scaleX
    const r3 = baseline + slot.planeY1 * scale
    writeVFloat4(rects, offset, r0, r1, r2, r3, cmp, trackDirty, 0)
    const clip = glyph.clip
    if (clips) {
      writeVFloat4(clips, offset, clip[0], clip[1], clip[2], clip[3], cmp, trackDirty, 1)
    } else if (!trustUnclipped && !sawClipped) {
      if (r0 < clip[0] || r1 < clip[1] || r2 > clip[2] || r3 > clip[3]) {
        sawClipped = 1
      }
    }
    if (uvRects) {
      if (slot !== prevUvSlot) {
        prevUvSlot = slot
        pu0 = (slot.u0 * 65535 + 0.5) | 0
        pv1 = (slot.v1 * 65535 + 0.5) | 0
        pu1 = (slot.u1 * 65535 + 0.5) | 0
        pv0 = (slot.v0 * 65535 + 0.5) | 0
        const s = trims ? slot.support : undefined
        pt0 = s ? unorm16Floor(s.u0) : pu0
        pt1 = s ? unorm16Ceil(s.v1) : pv1
        pt2 = s ? unorm16Ceil(s.u1) : pu1
        pt3 = s ? unorm16Floor(s.v0) : pv0
      }
      writeVU16_4(uvRects, offset, pu0, pv1, pu1, pv0, cmp, trackDirty, 2)
      if (trims) {
        writeVU16_4(trims, offset, pt0, pt1, pt2, pt3, cmp, trackDirty, 3)
      }
      const color = glyph.color
      if (color !== prevColor) {
        prevColor = color
        c0 = byte(color[0])
        c1 = byte(color[1])
        c2 = byte(color[2])
        c3 = byte(color[3])
      }
      const cArr = colors!
      if (
        !cmp ||
        cArr[offset] !== c0 ||
        cArr[offset + 1] !== c1 ||
        cArr[offset + 2] !== c2 ||
        cArr[offset + 3] !== c3
      ) {
        cArr[offset] = c0
        cArr[offset + 1] = c1
        cArr[offset + 2] = c2
        cArr[offset + 3] = c3
        if (trackDirty) markVDirty(4, offset, offset + 4)
      }
      if (metadata) {
        const mOff = index * metaItemSize
        const sVal = glyph.sequence
        const zVal = glyph.z
        const emVal = metaItemSize === 3 ? (glyph.switchEm ?? 0) : 0
        if (
          !cmp ||
          metadata[mOff] !== Math.fround(sVal) ||
          metadata[mOff + 1] !== Math.fround(zVal) ||
          (metaItemSize === 3 && metadata[mOff + 2] !== Math.fround(emVal))
        ) {
          metadata[mOff] = sVal
          metadata[mOff + 1] = zVal
          if (metaItemSize === 3) metadata[mOff + 2] = emVal
          if (trackDirty) markVDirty(5, mOff, mOff + metaItemSize)
        }
      }
    } else if (metadata) {
      const mOff = index * metaItemSize
      const sVal = glyph.sequence
      if (!cmp || metadata[mOff] !== Math.fround(sVal)) {
        metadata[mOff] = sVal
        if (trackDirty) markVDirty(5, mOff, mOff + 1)
      }
    }
    if (runMotion) {
      writeVanillaRunMotion(
        runMotion,
        index,
        motionOrdinals?.[ordinal] ?? ordinal - grouped,
        glyph,
        rects,
        offset,
        cmp,
        trackDirty,
      )
    }
    if (glyph.sequence > maxSequence) maxSequence = glyph.sequence
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  vanillaBatchSummary[0] = count
  vanillaBatchSummary[1] = maxSequence
  vanillaBatchSummary[2] = minZ
  vanillaBatchSummary[3] = maxZ
  vanillaBatchSummary[4] = sawClipped
  return vanillaBatchSummary
}

function fillVanillaClips(
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  count: number,
): Float32Array {
  const clips = new Float32Array(count * 4)
  const atlasGlyphs = atlas.glyphs
  const glyphs = snapshot.glyphs
  let prevKey: string | undefined
  let prevHas = false
  let index = 0
  for (let i = 0; i < glyphs.length && index < count; i++) {
    const glyph = glyphs[i]!
    const gKey = glyph.glyphKey
    const has = gKey === prevKey ? prevHas : ((prevKey = gKey), (prevHas = atlasGlyphs.has(gKey)))
    if (!has) continue
    const offset = index++ * 4
    const clip = glyph.clip
    clips[offset] = clip[0]
    clips[offset + 1] = clip[1]
    clips[offset + 2] = clip[2]
    clips[offset + 3] = clip[3]
  }
  return clips
}

/** Packs instanced glyph attribute arrays from a layout snapshot and SDF atlas. */
export function packGlyphInstances(
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  motionPadding = 0,
  motionOrdinals?: Float32Array,
  options?: VanillaPackOptions,
): VanillaGlyphInstances {
  const { hasMotion, metaItemSize, constZ: measuredZ } = measureGlyphLayout(snapshot)
  const requestedCap = options?.capacity ?? 0
  const total = Math.max(snapshot.glyphs.length, requestedCap)
  const hasHeadroom = requestedCap > snapshot.glyphs.length
  const constZ = options?.omitZeroMeta === true && metaItemSize === 2 ? measuredZ : null
  const omitClip = options?.omitUnclipped === true
  const rects = new Float32Array(total * 4)
  const uvRects = new Uint16Array(total * 4)
  let clips: Float32Array | null = omitClip ? null : new Float32Array(total * 4)
  const colors = new Uint8Array(total * 4)
  const metadata = constZ !== null ? null : new Float32Array(total * metaItemSize)
  const runMotion = hasMotion || motionOrdinals ? new Float32Array(total * 3) : null
  const trims = runMotion ? null : new Uint16Array(total * 4)
  const [count, maxSequence, minZ, maxZ, sawClipped] = writeVanillaGlyphBatch(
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
  )!
  if (!clips && sawClipped) {
    const filled = fillVanillaClips(snapshot, atlas, count)
    if (hasHeadroom && total > count) {
      clips = new Float32Array(total * 4)
      clips.set(filled)
    } else {
      clips = filled
    }
  }

  const full = count === total
  const cut = <T extends Float32Array | Uint16Array | Uint8Array>(a: T, stride: number): T =>
    full ? a : (a.subarray(0, count * stride) as T)
  const packed: VanillaGlyphInstances = {
    count,
    maxSequence,
    rects: cut(rects, 4),
    uvRects: cut(uvRects, 4),
    trims: trims ? cut(trims, 4) : null,
    clips: clips ? cut(clips, 4) : null,
    colors: cut(colors, 4),
    metadata: metadata ? cut(metadata, metaItemSize) : null,
    metaItemSize,
    ...(constZ !== null ? { uniformZ: constZ } : {}),
    runMotion: runMotion ? cut(runMotion, 3) : null,
    bounds: computeInstanceBounds(snapshot.width, snapshot.height, motionPadding, minZ, maxZ),
  }
  glyphBackings.set(packed, {
    capacity: hasHeadroom ? total : count,
    hasHeadroom,
    rects,
    uvRects,
    trims,
    clips,
    colors,
    metadata,
    runMotion,
  })
  return packed
}

function finishUpdate(
  instances: VanillaGlyphInstances,
  snapshot: DomLayoutSnapshot,
  motionPadding: number,
  [, maxSequence, minZ, maxZ]: readonly [number, number, number, number, number?],
  uniformZ?: number,
): number {
  instances.maxSequence = maxSequence
  if (uniformZ !== undefined) instances.uniformZ = uniformZ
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
 * Rewrites the glyph instance arrays that change on a reflow (`rects`, `clips`, `metadata`,
 * `runMotion`, `bounds`) in place without reallocating. Returns `maxSequence`, or `null` when
 * the glyph count or layout no longer matches.
 */
export function updateGlyphInstances(
  instances: VanillaGlyphInstances,
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  motionPadding = 0,
  motionOrdinals?: Float32Array,
  options?: VanillaPackOptions,
): number | null {
  const { rects, clips, metadata, metaItemSize, runMotion, count: instanceCount } = instances
  if (snapshot.glyphs.length < instanceCount) return null
  if (!clips && (options?.omitUnclipped === false || hasClippedGlyph(snapshot, atlas))) {
    return null
  }
  let nextZ: number | undefined
  if (!metadata) {
    if (options?.omitZeroMeta === false || metaItemSize !== 2 || snapshot.sizeSwitched) return null
    const z = constantDepth(snapshot.glyphs)
    if (z === null) return null
    nextZ = z
  }
  const result = writeVanillaGlyphBatch(
    snapshot,
    atlas,
    rects,
    null,
    null,
    clips,
    null,
    metadata,
    metaItemSize,
    runMotion,
    motionOrdinals,
    instanceCount,
    true,
    instanceCount,
  )
  if (result?.[0] !== instanceCount) return null
  glyphDirtyRanges.set(instances, vDirtySnapshot())
  return finishUpdate(instances, snapshot, motionPadding, result, nextZ)
}

/**
 * Rewrites all glyph instance arrays in place when the drawable count fits within capacity.
 * Returns `maxSequence`, or `null` without mutating when the buffers do not fit.
 */
export function updateGlyphContentInstances(
  instances: VanillaGlyphInstances,
  snapshot: DomLayoutSnapshot,
  atlas: GlyphAtlasLookup,
  motionPadding = 0,
  motionOrdinals?: Float32Array,
  options?: VanillaPackOptions,
): number | null {
  const glyphs = snapshot.glyphs
  const total = glyphs.length
  const backing = glyphBackings.get(instances)
  const capacity = backing ? backing.capacity : instances.count
  const prevCount = instances.count
  const minCount = backing?.hasHeadroom
    ? capacity <= 64
      ? 0
      : capacity >> 1
    : capacity - (capacity >> 2)
  if (total < minCount) return null
  if (!instances.clips && options?.omitUnclipped === false) return null
  if (!instances.metadata && (options?.omitZeroMeta === false || instances.metaItemSize !== 2)) {
    return null
  }
  const atlasGlyphs = atlas.glyphs
  let drawable = 0
  let prevKey: string | undefined
  let prevHas = false
  let hasMotion = snapshot.textShaping === 'browser'
  let metaItemSize: 2 | 3 = snapshot.sizeSwitched ? 3 : 2
  const z0 = glyphs[0]?.z ?? 0
  let sameZ = true
  for (let i = 0; i < total; i++) {
    const glyph = glyphs[i]!
    if (glyph.z !== z0) sameZ = false
    if (glyph.motionOrigin !== undefined) hasMotion = true
    if (glyph.switchEm !== undefined) metaItemSize = 3
    const gKey = glyph.glyphKey
    const has = gKey === prevKey ? prevHas : ((prevKey = gKey), (prevHas = atlasGlyphs.has(gKey)))
    if (has) {
      drawable++
      if (drawable > capacity) return null
    } else if (drawable + (total - 1 - i) < minCount) {
      return null
    }
  }
  if (drawable < minCount || drawable > capacity) return null
  if (metaItemSize !== instances.metaItemSize) return null
  const wantsRun = hasMotion || !!motionOrdinals
  if (wantsRun !== (instances.runMotion !== null)) return null
  if (!instances.clips && hasClippedGlyph(snapshot, atlas)) return null
  let nextZ: number | undefined
  if (!instances.metadata) {
    if (!sameZ) return null
    nextZ = z0
  }

  const rectsBuf = backing ? backing.rects : instances.rects
  const uvBuf = backing ? backing.uvRects : instances.uvRects
  const trimsBuf = backing ? backing.trims : instances.trims
  const clipsBuf = backing ? backing.clips : instances.clips
  const colorsBuf = backing ? backing.colors : instances.colors
  const metaBuf = backing ? backing.metadata : instances.metadata
  const runBuf = backing ? backing.runMotion : instances.runMotion
  const result = writeVanillaGlyphBatch(
    snapshot,
    atlas,
    rectsBuf,
    uvBuf,
    trimsBuf,
    clipsBuf,
    colorsBuf,
    metaBuf,
    instances.metaItemSize,
    runBuf,
    motionOrdinals,
    capacity,
    true,
    prevCount,
  )!
  if (backing && drawable !== prevCount) {
    const cut = <T extends Float32Array | Uint16Array | Uint8Array>(a: T, s: number): T =>
      drawable === a.length / s ? a : (a.subarray(0, drawable * s) as T)
    instances.count = drawable
    instances.rects = cut(rectsBuf, 4)
    instances.uvRects = cut(uvBuf, 4)
    instances.trims = trimsBuf ? cut(trimsBuf, 4) : null
    instances.clips = clipsBuf ? cut(clipsBuf, 4) : null
    instances.colors = cut(colorsBuf, 4)
    instances.metadata = metaBuf ? cut(metaBuf, instances.metaItemSize) : null
    instances.runMotion = runBuf ? cut(runBuf, 3) : null
  }
  glyphDirtyRanges.set(instances, vDirtySnapshot())
  return finishUpdate(instances, snapshot, motionPadding, result, nextZ)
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
  | 'anchor'
  | 'fill'
  | 'onChange'
  | 'vertex'
  | 'renderBundle'
  | 'sharedAtlas'
  | 'side'
  | 'textBackend'
  | 'windfoil'
> {
  /** Optional shared `VanillaSdfAtlas` across multiple `VanillaDomText` instances. */
  sharedAtlas?: VanillaSdfAtlas
  /** Called after initial creation, rebuild, reflow, motion update, or disposal. */
  onChange?: (instance: VanillaDomText, reason: VanillaChangeReason) => void
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function makeAbortError(reason?: unknown): Error {
  if (reason instanceof Error) return reason
  const msg = typeof reason === 'string' ? reason : 'The operation was aborted'
  if (typeof DOMException !== 'undefined') return new DOMException(msg, 'AbortError')
  const error = new Error(msg)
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
      controller.abort(makeAbortError(signal.reason))
      return [controller, (): void => undefined]
    }
  }
  const listeners = activeSignals.map((signal) => {
    const onAbort = (): void => {
      controller.abort(makeAbortError(signal.reason))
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
      reject(makeAbortError(signal.reason))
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
      !(bitmap && !request.shape && slot.color) &&
      (!isColorCandidate(request, colorGlyphsOption) || slot.color !== undefined)
    )
  })
}

function syncDecorations(
  extras: typeof VanillaExtrasMod,
  current: VanillaDecorationInstances | null,
  snapshot: DomLayoutSnapshot,
  rects: Float32Array,
  atlas: VanillaSdfAtlas,
  motionPadding: number,
): VanillaDecorationInstances | null {
  const drawable = (key: string): boolean => atlas.glyphs.has(key)
  if (
    current &&
    extras.updateDecorationInstances(current, snapshot, rects, drawable, motionPadding)
  ) {
    return current
  }
  return extras.packDecorationInstances(snapshot, rects, drawable, motionPadding)
}

function drawCountOf(text: VanillaDomText): number {
  return (
    (text.plainRects ? 1 : 0) +
    (text.litRects ? 1 : 0) +
    (text.glyphs.count > 0 ? 1 : 0) +
    (text.decorations ? 1 : 0)
  )
}

const DEFAULT_MOTION: Required<SdfMotionOptions> = {
  enabled: true,
  mode: 'none',
  strength: 18,
  speed: 1.35,
  stagger: 0.045,
}

function resolveMotion(
  motion?: SdfMotionOptions,
  base: Required<SdfMotionOptions> = DEFAULT_MOTION,
): Required<SdfMotionOptions> {
  return {
    enabled: motion?.enabled ?? base.enabled,
    mode: motion?.mode ?? base.mode,
    strength: Math.max(0, motion?.strength ?? base.strength),
    speed: Math.max(0, motion?.speed ?? base.speed),
    stagger: Math.max(0, motion?.stagger ?? base.stagger),
  }
}

interface VanillaReflowCache {
  readonly snapshot: DomLayoutSnapshot
  readonly atlas: VanillaSdfAtlas
  readonly instances: VanillaGlyphInstances
  readonly offsets: Float64Array
  readonly minZ: number
  readonly maxZ: number
}

function buildVanillaReflowCache(
  snapshot: DomLayoutSnapshot,
  atlas: VanillaSdfAtlas,
  instances: VanillaGlyphInstances,
): VanillaReflowCache | null {
  const glyphs = snapshot.glyphs
  const count = instances.count
  if (glyphs.length !== count) return null
  const invBakeSize = 1 / atlas.bakeSize
  const atlasGlyphs = atlas.glyphs
  const offsets = new Float64Array(count * 5)
  let minZ = 0
  let maxZ = 0
  let prevKey: string | undefined
  let prevSlot: GlyphSlot | undefined
  for (let i = 0; i < count; i++) {
    const glyph = glyphs[i]!
    const gKey = glyph.glyphKey
    const slot =
      gKey === prevKey ? prevSlot : ((prevKey = gKey), (prevSlot = atlasGlyphs.get(gKey)))
    if (!slot) return null
    const scale = glyph.fontSize * invBakeSize
    const j = i * 5
    offsets[j] = slot.planeX0 * scale
    offsets[j + 1] = slot.planeY0 * scale
    offsets[j + 2] = slot.planeX1 * scale
    offsets[j + 3] = slot.planeY1 * scale
    offsets[j + 4] = glyph.baselineOffset ?? slot.descent * scale
    if (glyph.z < minZ) minZ = glyph.z
    if (glyph.z > maxZ) maxZ = glyph.z
  }
  return { snapshot, atlas, instances, offsets, minZ, maxZ }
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
  #rc: VanillaReflowCache | null = null
  #rm: typeof ReflowMod | null = null
  #ex: typeof VanillaExtrasMod | null = null
  #w = 0
  #h = 0
  #as = ''
  #gh = false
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
    this.motion = resolveMotion(options.motion)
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
        (options.colorGlyphs !== 'none') !== Boolean(options.sharedAtlas.colorLayer))
    ) {
      throw new Error('VanillaDomText: sharedAtlas must match quality and colorGlyphs options')
    }

    const instance = new VanillaDomText(element, deviceOrRenderer, options)
    instance.applySelectableAttribute()
    return instance.initInstance(options.signal)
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
    const out = this.#rs ?? this.#s
    if (out) exposedSnapshots.add(out)
    return out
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
      const animated = this.motion.enabled && this.motion.mode !== 'none'
      const packOptions: VanillaPackOptions = { omitUnclipped: !animated, omitZeroMeta: !animated }
      const g = this.glyphs
      let maxSequence: number | null = null
      if (
        !animated &&
        g.clips === null &&
        g.metadata === null &&
        g.runMotion === null &&
        !this.#s.snapGrid &&
        isUnclippedSnapshot(this.#s)
      ) {
        let rc = this.#rc
        if (rc?.snapshot !== this.#s || rc.atlas !== this.#a || rc.instances !== g) {
          rc = this.#rc = buildVanillaReflowCache(this.#s, this.#a, g)
        }
        if (rc && nextSnapshot.glyphs.length === g.count) {
          const rects = g.rects
          const offsets = rc.offsets
          const glyphs = nextSnapshot.glyphs
          const count = g.count
          let seq = 0
          let rS = 0,
            rE = -1
          for (let i = 0, o = 0, j = 0; i < count; i++, o += 4, j += 5) {
            const gl = glyphs[i]!
            const lb = gl.lineBottom + offsets[j + 4]!
            const r0 = Math.fround(gl.originX + offsets[j]!),
              r1 = Math.fround(lb + offsets[j + 1]!),
              r2 = Math.fround(gl.originX + offsets[j + 2]!),
              r3 = Math.fround(lb + offsets[j + 3]!)
            if (
              rects[o] !== r0 ||
              rects[o + 1] !== r1 ||
              rects[o + 2] !== r2 ||
              rects[o + 3] !== r3
            ) {
              rects[o] = r0
              rects[o + 1] = r1
              rects[o + 2] = r2
              rects[o + 3] = r3
              if (rE < 0) rS = o
              rE = o + 4
            }
            if (gl.sequence > seq) seq = gl.sequence
          }
          glyphDirtyRanges.set(g, {
            rects: rE < 0 ? UNCHANGED_RANGE : [rS, rE],
            uvRects: UNCHANGED_RANGE,
            trims: UNCHANGED_RANGE,
            clips: UNCHANGED_RANGE,
            colors: UNCHANGED_RANGE,
            metadata: UNCHANGED_RANGE,
            runMotion: UNCHANGED_RANGE,
          })
          g.maxSequence = seq
          g.bounds = computeInstanceBounds(
            nextSnapshot.width,
            nextSnapshot.height,
            motionPadding,
            rc.minZ,
            rc.maxZ,
          )
          maxSequence = seq
        }
      }
      maxSequence ??= updateGlyphInstances(
        g,
        nextSnapshot,
        this.#a,
        motionPadding,
        undefined,
        packOptions,
      )
      if (maxSequence === null) {
        this.#rc = null
        this.glyphs = packGlyphInstances(
          nextSnapshot,
          this.#a,
          motionPadding,
          undefined,
          packOptions,
        )
      }
      if (this.decorations) {
        this.decorations = syncDecorations(
          this.#ex!,
          this.decorations,
          nextSnapshot,
          this.glyphs.rects,
          this.#a,
          motionPadding,
        )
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
    this.#st = Object.freeze({
      ...this.#st,
      atlasBuildMs: 0,
      layoutReadMs: 0,
      geometryBuildMs,
      lines: nextSnapshot.lineCount,
      draws: drawCountOf(this),
    })
    this.notify('reflow')
    return this
  }

  setMotion(motion: SdfMotionOptions): this {
    if (this.#d) return this
    const previousStrength = this.motion.strength
    this.motion = resolveMotion(motion, this.motion)
    const animated = this.motion.enabled && this.motion.mode !== 'none'
    const currentSnapshot = this.#rs ?? this.#s
    if (
      animated &&
      currentSnapshot &&
      (this.glyphs.metadata === null || this.glyphs.clips === null)
    ) {
      this.#rc = null
      this.glyphs = packGlyphInstances(currentSnapshot, this.#a, this.motion.strength, undefined, {
        omitUnclipped: false,
        omitZeroMeta: false,
      })
    } else if (this.motion.strength !== previousStrength && this.#s) {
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
    const checkActive = (): void => {
      if (version !== this.#rv || this.#d) throw makeAbortError()
    }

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
      void reflowPromise?.catch(() => undefined)
      const doc = this.element.ownerDocument
      if ((doc.fonts as FontFaceSet | undefined)?.status !== 'loaded') {
        await waitForDocumentFonts(doc, signal)
        signal.throwIfAborted()
      } else {
        signal.throwIfAborted()
      }

      const { device } = this
      const sharedAtlas = opts.sharedAtlas
      const currentAtlas = this.#a as VanillaSdfAtlas | undefined
      const highQuality = opts.quality === 'high'
      const expectedTexels = estimateTexels(this.element, opts.bakeSize, opts.padding)
      const hasGpuShader = typeof device?.createShaderModule === 'function'
      const cpuCandidate =
        hasGpuShader &&
        prefersColdCpuDevice(
          device as ColdAtlasDevice,
          opts.atlasMode,
          highQuality,
          opts.padding ?? 12,
        ) &&
        expectedTexels <= TILED_MAX_TEXELS
      const useCpu = opts.atlasMode === 'cpu' || cpuCandidate || !hasGpuShader
      if (!sharedAtlas && !currentAtlas) {
        if (!useCpu) {
          prepareAtlasPasses(device, opts.padding, highQuality, this.element, opts.bakeSize)
        } else {
          const useWorker = shouldUseCpuWorker(expectedTexels, opts.cpuWorker)
          void import('./vanillaCpuAtlas.js')
            .then((mod) => (useWorker ? undefined : mod.loadVanillaCpuEncoder()))
            .catch(() => null)
          if (useWorker) {
            preparedWorkerPromise = import('./cpuWorker.js')
              .then((mod) => mod.prepareCpuWorker())
              .catch(() => null)
          }
        }
      }

      const layoutStart = nowMs()
      const snapshot = await withImmutableCapture(() =>
        collectDomSnapshot(this.element, {
          ...(opts as Omit<VanillaDomTextOptions, 'sharedAtlas' | 'onChange'>),
          signal,
        }),
      )
      const layoutReadMs = nowMs() - layoutStart
      signal.throwIfAborted()
      const hasRects = snapshot.rects.length > 0
      const hasDecorations = snapshot.glyphs.some((glyph) => glyph.decorations?.length)
      const extrasPromise =
        (hasRects || hasDecorations) && !this.#ex
          ? import('./vanillaExtras.js').then((mod) => {
              this.#ex = mod
            })
          : undefined
      void extrasPromise?.catch(() => undefined)
      const nextTone = this.resolveCaptureTone(snapshot)

      const reuseShared = Boolean(
        sharedAtlas && hasAllGlyphs(sharedAtlas, snapshot, opts.colorGlyphs),
      )
      const reusePrivate = Boolean(
        !reuseShared &&
        currentAtlas &&
        this.#o &&
        (this.#as === snapshot.atlasSignature ||
          hasAllGlyphs(currentAtlas, snapshot, opts.colorGlyphs)),
      )
      const reusedAtlas = reuseShared ? sharedAtlas : reusePrivate ? currentAtlas : undefined

      const previousSnapshot = this.#rs ?? this.#s
      if (
        reusedAtlas &&
        previousSnapshot !== null &&
        previousSnapshot !== snapshot &&
        !exposedSnapshots.has(previousSnapshot) &&
        snapshotsEqual(previousSnapshot, snapshot)
      ) {
        if (reflowPromise) await reflowPromise
        checkActive()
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
      if (reusedAtlas) {
        nextAtlas = reusedAtlas
        nextOwnsAtlas = !reuseShared
      } else {
        const cpuRaster =
          useCpu &&
          (opts.atlasMode === 'cpu' ||
            !hasGpuShader ||
            !snapshot.requests.some(
              (request) => Boolean(request.shape) || isColorCandidate(request, opts.colorGlyphs),
            ))
        const gpuUpload = !cpuRaster && hasGpuShader
        if (gpuUpload && useCpu) {
          prepareAtlasPasses(device, opts.padding, highQuality, this.element, opts.bakeSize)
        }
        const raster = await rasterizeGlyphAtlas(this.element.ownerDocument, snapshot.requests, {
          ...opts,
          trimSideBearings: !highQuality,
          previousAtlas: currentAtlas !== sharedAtlas ? currentAtlas : undefined,
          gpuUpload,
          ...(gpuUpload ? { deferColorBleed: true } : {}),
          signal,
        })
        try {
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
            true,
          )
          ;(nextAtlas as VanillaSdfAtlas & { colorGlyphs?: ColorGlyphMode }).colorGlyphs =
            opts.colorGlyphs ?? 'emoji'
          nextOwnsAtlas = true
        } finally {
          raster.canvas.width = 0
          raster.canvas.height = 0
        }
      }
      const atlasBuildMs = reusedAtlas ? 0 : nowMs() - atlasStart
      if (extrasPromise) await extrasPromise
      if (reflowPromise) await reflowPromise
      signal.throwIfAborted()
      checkActive()

      const geometryStart = nowMs()
      const currentGlyphs = this.glyphs as VanillaGlyphInstances | undefined
      const animated = this.motion.enabled && this.motion.mode !== 'none'
      const packOptions: VanillaPackOptions = { omitUnclipped: !animated, omitZeroMeta: !animated }
      if (
        !currentGlyphs ||
        updateGlyphContentInstances(
          currentGlyphs,
          snapshot,
          nextAtlas,
          this.motion.strength,
          undefined,
          packOptions,
        ) === null
      ) {
        this.#rc = null
        if (
          currentGlyphs &&
          snapshot.glyphs.length >
            (glyphBackings.get(currentGlyphs)?.capacity ?? currentGlyphs.count)
        ) {
          this.#gh = true
        }
        const n = snapshot.glyphs.length
        this.glyphs = packGlyphInstances(snapshot, nextAtlas, this.motion.strength, undefined, {
          ...packOptions,
          ...(this.#gh && n > 0 ? { capacity: Math.max(n + 32, Math.ceil(n * 1.25)) } : {}),
        })
      }
      if (hasRects) {
        const extras = this.#ex!
        const syncRect = (cur: VanillaRectInstances | null, lit: boolean) =>
          cur && extras.updateRectInstances(cur, snapshot, lit)
            ? cur
            : extras.packRectInstances(snapshot, lit)
        this.plainRects = syncRect(this.plainRects, false)
        this.litRects = syncRect(this.litRects, true)
      } else {
        this.plainRects = null
        this.litRects = null
      }
      this.decorations = hasDecorations
        ? syncDecorations(
            this.#ex!,
            this.decorations,
            snapshot,
            this.glyphs.rects,
            nextAtlas,
            this.motion.strength,
          )
        : null
      const geometryBuildMs = nowMs() - geometryStart

      const previousAtlas = this.#a as VanillaSdfAtlas | undefined
      const previousOwnsAtlas = this.#o
      this.#a = nextAtlas
      this.#o = nextOwnsAtlas
      this.tone = nextTone
      this.#s = snapshot
      this.#rs = null
      this.#rf = null
      this.#rc = null
      this.#w = snapshot.width
      this.#h = snapshot.height
      if (!reusedAtlas) {
        this.#as = snapshot.atlasSignature
      }
      this.#av = version

      let textGlyphs = 0
      let shapes = 0
      let colorGlyphCount = 0
      const hasColorLayer = Boolean(nextAtlas.colorLayer)
      if (!hasColorLayer && !snapshot.requests.some((r) => r.shape !== undefined)) {
        textGlyphs = snapshot.glyphs.length
      } else {
        const glyphs = snapshot.glyphs
        const atlasGlyphs = nextAtlas.glyphs
        let prevKey: string | undefined
        let prevColor = false
        for (const glyph of glyphs) {
          if (glyph.shapeGroup !== undefined) shapes++
          else {
            textGlyphs++
            if (hasColorLayer) {
              const k = glyph.glyphKey
              if (k !== prevKey) prevColor = Boolean(atlasGlyphs.get((prevKey = k))?.color)
              if (prevColor) colorGlyphCount++
            }
          }
        }
      }
      const mipFactor = highQuality ? 4 / 3 : 1
      const colorBytes = nextAtlas.colorLayer
        ? nextAtlas.width * nextAtlas.colorLayer.height * 4
        : 0
      const textStorageBytes = Math.round(
        (nextAtlas.width * nextAtlas.height + colorBytes) * mipFactor,
      )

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
        draws: drawCountOf(this),
        atlasWidth: nextAtlas.width,
        atlasHeight: nextAtlas.height,
        textBackend: 'sdf',
        atlasMode: nextAtlas.mode,
        textStorageBytes,
      })

      if (previousAtlas && previousOwnsAtlas && previousAtlas !== nextAtlas) {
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
    this.#rc = null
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

  protected async initInstance(signal?: AbortSignal): Promise<this> {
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
  'pointer-events': 'none',
  'user-select': 'none',
  '-webkit-user-select': 'none',
  // Clipped, not `visibility: hidden`: the capture skips hidden elements, so a hidden source gave
  // a text without glyphs. The Three.js `Text` hides its host the same way (dom/textHost.ts).
  'clip-path': 'inset(100%)',
  'z-index': '-2147483648',
  '-webkit-text-size-adjust': 'none',
  '-moz-text-size-adjust': 'none',
  'text-size-adjust': 'none',
}

function kebabProperty(name: string): string {
  if (name.startsWith('--')) return name
  return name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)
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
  for (const [property, value] of Object.entries(BASE_TEXT_STYLE)) {
    element.style.setProperty(property, value)
  }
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
    try {
      this.#acls(options.cssClass)
    } catch (error) {
      this.dispose()
      throw error
    }
    this.ready = this.initInstance(options.signal)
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
