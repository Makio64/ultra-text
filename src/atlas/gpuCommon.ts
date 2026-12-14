import { buildTier1JfaWgsl, buildTiled12StripWgsl } from './jfaWgslCore.js'
import type { buildFallbackJfaWgsl } from './jfaWgslFallback.js'

export const mipCount = (w: number, h: number, mipmaps: boolean): number =>
  mipmaps ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1

export const MIN_WORKGROUP_DIMENSION = 8
export const CORE_WORKGROUP_DIMENSION = 16
export const SEED_BYTES_PER_TEXEL = 4
export const COMPUTE_STORAGE_BUFFERS = 1
export const FRAGMENT_STORAGE_BUFFERS = 1
export const TILED_DEFAULT_PX_RANGE = 12
export const TILED_MAX_PX_RANGE = 32
export const TILED_MAX_TEXELS = 1_048_576
export const TILED_STRIP_MIN_TEXELS = 65_536
/**
 * Up to this many texels a tiled atlas reaches the GPU in one `copyExternalImageToTexture`.
 * Every such call has a fixed cost whatever its rectangle: about 2 ms on the main thread in
 * Safari, a canvas snapshot and a blit in Chrome's GPU process. The upload has one channel, so
 * a whole atlas costs what four RGBA strips did. Larger tiled atlases, which only devices
 * without a fitting seed buffer build, are still sliced into four strips.
 */
export const TILED_SINGLE_UPLOAD_MAX_TEXELS = TILED_MAX_TEXELS
export const GLOBAL_MAX_EDT_RADIUS = 65

export type AtlasModeKind = 'sep12' | 'tiled12' | 'tiled32' | 'multi'

export type AtlasErrorFilter = 'validation' | 'out-of-memory' | 'internal'

const ERROR_FILTERS: readonly AtlasErrorFilter[] = ['validation', 'out-of-memory', 'internal']

export interface AtlasDeviceLimitsLike {
  readonly maxStorageBufferBindingSize?: number
  readonly maxBufferSize?: number
  readonly maxComputeInvocationsPerWorkgroup?: number
  readonly maxComputeWorkgroupSizeX?: number
  readonly maxComputeWorkgroupSizeY?: number
  readonly maxComputeWorkgroupStorageSize?: number
  readonly maxStorageBuffersPerShaderStage?: number
  readonly maxStorageBuffersInFragmentStage?: number
  readonly maxStorageTexturesPerShaderStage?: number
  readonly maxTextureDimension2D?: number
  readonly minUniformBufferOffsetAlignment?: number
}

export interface UsageGlobals {
  GPUBufferUsage?: { COPY_DST: number; UNIFORM: number; STORAGE: number }
  GPUTextureUsage?: {
    COPY_SRC: number
    COPY_DST: number
    TEXTURE_BINDING: number
    STORAGE_BINDING?: number
    RENDER_ATTACHMENT: number
  }
}

export interface CommonPipelineLike {
  getBindGroupLayout(index: number): unknown
}

export interface CommonBufferLike {
  destroy(): void
}

export interface CommonTextureLike {
  createView(descriptor?: { baseMipLevel?: number; mipLevelCount?: number }): unknown
  destroy(): void
}

export interface CommonCommandEncoderLike {
  beginComputePass(): {
    setPipeline(pipeline: CommonPipelineLike): void
    setBindGroup(index: number, bindGroup: unknown): void
    dispatchWorkgroups(x: number, y: number): void
    end(): void
  }
  beginRenderPass(descriptor: {
    colorAttachments: { view: unknown; loadOp: 'clear'; storeOp: 'store' }[]
  }): {
    setPipeline(pipeline: CommonPipelineLike): void
    setBindGroup(index: number, bindGroup: unknown): void
    draw(vertexCount: number): void
    end(): void
  }
  finish?(): unknown
}

export interface CommonJfaDeviceLike {
  readonly limits?: AtlasDeviceLimitsLike
  createBuffer(descriptor: { size: number; usage: number }): CommonBufferLike
  createTexture(descriptor: {
    size: [number, number]
    mipLevelCount?: number
    format: string
    usage: number
  }): CommonTextureLike
  createBindGroupLayout?(descriptor: object): unknown
  createPipelineLayout?(descriptor: { bindGroupLayouts: unknown[] }): unknown
  createBindGroup(descriptor: {
    layout: unknown
    entries: { binding: number; resource: unknown }[]
  }): unknown
  createCommandEncoder?(): CommonCommandEncoderLike & { finish(): unknown }
  readonly queue: {
    writeBuffer(
      buffer: CommonBufferLike,
      offset: number,
      data: BufferSource | ArrayBufferView,
    ): void
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; origin?: [number, number]; flipY: boolean },
      destination: { texture: CommonTextureLike; premultipliedAlpha: boolean },
      size: [number, number],
    ): void
    submit?(commandBuffers: unknown[]): void
  }
}

export interface JfaPipelineLayouts {
  readonly tiledGroup: unknown
  readonly tiledPipeline: unknown
  readonly tiledStripGroup: unknown
  readonly tiledStripPipeline: unknown
  readonly sepHorizGroup: unknown
  readonly sepHorizPipeline: unknown
  readonly sepVertStoreGroup: unknown
  readonly sepVertStorePipeline: unknown
  readonly resolveGroup: unknown
  readonly resolvePipeline: unknown
}

/** What a pass binds: the prefix of its two layouts in {@link JfaPipelineLayouts}. */
export type JfaPassKind = 'tiled' | 'tiledStrip' | 'sepHoriz' | 'sepVertStore' | 'resolve'

/** The compiled passes of one atlas mode. */
export interface CommonJfaPipelines {
  readonly mode: AtlasModeKind
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly layouts: JfaPipelineLayouts | null
  /** The tiled pass alone, or the horizontal pass and the vertical (or resolve) one. */
  readonly passes: readonly CommonPipelineLike[]
}

function bufferFits(limits: AtlasDeviceLimitsLike, bytes: number): boolean {
  return (
    (limits.maxStorageBufferBindingSize === undefined ||
      bytes <= limits.maxStorageBufferBindingSize) &&
    (limits.maxBufferSize === undefined || bytes <= limits.maxBufferSize)
  )
}

export function storageBufferFits(
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
): boolean {
  if (!limits || width <= 0 || height <= 0) return true
  const storageStage = limits.maxStorageBuffersPerShaderStage
  return (
    (storageStage === undefined || storageStage >= COMPUTE_STORAGE_BUFFERS) &&
    bufferFits(limits, width * height * SEED_BYTES_PER_TEXEL)
  )
}

export function canUseGpuColorBleed(
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
): boolean {
  if (width <= 0 || height <= 0) return false
  if (!limits) return true
  return (
    (limits.maxComputeInvocationsPerWorkgroup ?? 256) >= 64 &&
    (limits.maxComputeWorkgroupSizeX ?? 256) >= 64 &&
    (limits.maxStorageBuffersPerShaderStage ?? 8) >= 2 &&
    (limits.maxStorageBuffersInFragmentStage ?? 8) >= 2 &&
    bufferFits(limits, width * height * SEED_BYTES_PER_TEXEL)
  )
}

export function selectAtlasMode(
  directStore: boolean,
  pxRange: number | undefined,
  limits?: AtlasDeviceLimitsLike,
  width = 0,
  height = 0,
): AtlasModeKind {
  if (!directStore) return 'multi'
  const workgroupDim = selectWorkgroupDimension(limits)
  if (pxRange === undefined || pxRange <= TILED_DEFAULT_PX_RANGE) {
    if (
      workgroupDim === CORE_WORKGROUP_DIMENSION &&
      (limits?.maxComputeWorkgroupSizeX ?? 256) >= 64 &&
      width * height > TILED_MAX_TEXELS &&
      storageBufferFits(limits, width, height)
    ) {
      return 'sep12'
    }
    return 'tiled12'
  }
  const tiled32WgBytes = workgroupDim === CORE_WORKGROUP_DIMENSION ? 13_264 : 9_056
  if (
    pxRange <= TILED_MAX_PX_RANGE &&
    !storageBufferFits(limits, width, height) &&
    (limits?.maxComputeWorkgroupStorageSize ?? 16_384) >= tiled32WgBytes
  ) {
    return 'tiled32'
  }
  return 'multi'
}

const KERNEL_NEEDS = [
  ['maxComputeInvocationsPerWorkgroup', MIN_WORKGROUP_DIMENSION ** 2],
  ['maxComputeWorkgroupSizeX', MIN_WORKGROUP_DIMENSION],
  ['maxComputeWorkgroupSizeY', MIN_WORKGROUP_DIMENSION],
  ['maxStorageBuffersPerShaderStage', COMPUTE_STORAGE_BUFFERS],
] as const satisfies readonly (readonly [keyof AtlasDeviceLimitsLike, number])[]

export function selectWorkgroupDimension(limits?: AtlasDeviceLimitsLike): 8 | 16 {
  const inv = limits?.maxComputeInvocationsPerWorkgroup ?? 256
  const wx = limits?.maxComputeWorkgroupSizeX ?? 256
  const wy = limits?.maxComputeWorkgroupSizeY ?? 256
  return inv >= CORE_WORKGROUP_DIMENSION ** 2 &&
    wx >= CORE_WORKGROUP_DIMENSION &&
    wy >= CORE_WORKGROUP_DIMENSION
    ? CORE_WORKGROUP_DIMENSION
    : MIN_WORKGROUP_DIMENSION
}

export function supportsDirectStore(features?: { has(name: string): boolean }): boolean {
  const textures = (globalThis as UsageGlobals).GPUTextureUsage
  return (
    typeof textures?.STORAGE_BINDING === 'number' &&
    textures.STORAGE_BINDING > 0 &&
    Boolean(features?.has('texture-formats-tier1'))
  )
}

export function edtRadius(pxRange: number): number {
  return Math.ceil(pxRange * 0.5) + 1
}

export function checkCommonAtlasLimits(
  caller: string,
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
  radius: number,
  directStore: boolean,
  cpuHint = '',
  mode?: AtlasModeKind,
): void {
  if (radius > GLOBAL_MAX_EDT_RADIUS) {
    throw new RangeError(`${caller}: pxRange exceeds fixed-point jump range${cpuHint}`)
  }
  if (!limits) return
  const tiledOnly =
    mode !== undefined ? mode === 'tiled12' || mode === 'tiled32' : directStore && radius <= 7
  const needs = tiledOnly ? KERNEL_NEEDS.slice(0, 3) : KERNEL_NEEDS
  for (const [name, need] of needs) {
    const value = limits[name]
    if (value !== undefined && value < need) {
      throw new RangeError(`${caller}: ${name}=${value}, needs ${need}${cpuHint}`)
    }
  }
  if ((mode === 'multi' || mode === 'sep12') && (limits.maxComputeWorkgroupSizeX ?? 256) < 64) {
    throw new RangeError(
      `${caller}: maxComputeWorkgroupSizeX=${limits.maxComputeWorkgroupSizeX}, needs 64${cpuHint}`,
    )
  }
  if (!directStore) {
    const fragBuffers = limits.maxStorageBuffersInFragmentStage
    if (fragBuffers !== undefined && fragBuffers < FRAGMENT_STORAGE_BUFFERS) {
      throw new RangeError(
        `${caller}: maxStorageBuffersInFragmentStage=${fragBuffers}, needs ${FRAGMENT_STORAGE_BUFFERS}${cpuHint}`,
      )
    }
  }
  const largest = limits.maxTextureDimension2D
  if (largest !== undefined && Math.max(width, height) > largest) {
    throw new RangeError(
      `${caller}: ${width}×${height} exceeds maxTextureDimension2D=${largest}${cpuHint ? '; lower maxAtlasSize' : ''}`,
    )
  }
  const storageErr = () =>
    new RangeError(
      `${caller}: ${width}×${height} exceeds storage-buffer limits${cpuHint ? `${cpuHint} or lower maxAtlasSize` : ''}`,
    )
  if (tiledOnly) {
    if (limits.maxBufferSize !== undefined && 16 > limits.maxBufferSize) throw storageErr()
    return
  }
  if (!bufferFits(limits, width * height * SEED_BYTES_PER_TEXEL)) throw storageErr()
}

export function openErrorScopes(device: {
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}): { close(): Promise<string | null> } {
  const push = device.pushErrorScope
  const pop = device.popErrorScope
  if (typeof push !== 'function' || typeof pop !== 'function') {
    return { close: () => Promise.resolve(null) }
  }
  let pushed = 0
  try {
    for (const filter of ERROR_FILTERS) {
      push.call(device, filter)
      pushed++
    }
  } catch (error: unknown) {
    // Drain any already-pushed scopes in LIFO order before propagating so the device scope stack stays balanced.
    for (let i = 0; i < pushed; i++) {
      try {
        void pop.call(device)
      } catch {
        // Ignore cleanup pop failures while already handling pushErrorScope error.
      }
    }
    throw error
  }
  return {
    close() {
      return Promise.all(Array.from({ length: pushed }, () => pop.call(device))).then(
        (errors) => {
          const error = errors.find(Boolean)
          return error ? (error.message ?? 'unknown GPU error') : null
        },
        (error: unknown) => String(error),
      )
    },
  }
}

const jfaLayouts = new WeakMap<object, JfaPipelineLayouts>()

export function getJfaLayouts(device: CommonJfaDeviceLike): JfaPipelineLayouts | null {
  const cached = jfaLayouts.get(device)
  if (cached) return cached
  if (
    typeof device.createBindGroupLayout !== 'function' ||
    typeof device.createPipelineLayout !== 'function'
  ) {
    return null
  }
  const bgl = (...entries: object[]) => device.createBindGroupLayout!({ entries })
  const pl = (layout: unknown) => device.createPipelineLayout!({ bindGroupLayouts: [layout] })
  const COMPUTE = 4
  const FRAGMENT = 2
  const uniform = (visibility: number, minBindingSize = 16) => ({
    binding: 0,
    visibility,
    buffer: { type: 'uniform', minBindingSize },
  })
  const tex1 = {
    binding: 1,
    visibility: COMPUTE,
    texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
  }
  const out2 = {
    binding: 2,
    visibility: COMPUTE,
    storageTexture: { format: 'r8unorm', access: 'write-only', viewDimension: '2d' },
  }
  const ro = (visibility: number) => ({
    binding: 1,
    visibility,
    buffer: { type: 'read-only-storage' },
  })
  let tiledGroup: unknown
  let tiledPipeline: unknown
  let tiledStripGroup: unknown
  let tiledStripPipeline: unknown
  let sepHorizGroup: unknown
  let sepHorizPipeline: unknown
  let sepVertStoreGroup: unknown
  let sepVertStorePipeline: unknown
  let resolveGroup: unknown
  let resolvePipeline: unknown

  const built: JfaPipelineLayouts = {
    get tiledGroup() {
      return (tiledGroup ??= bgl(uniform(COMPUTE), tex1, out2))
    },
    get tiledPipeline() {
      return (tiledPipeline ??= pl(built.tiledGroup))
    },
    get tiledStripGroup() {
      return (tiledStripGroup ??= bgl(uniform(COMPUTE, 32), tex1, out2))
    },
    get tiledStripPipeline() {
      return (tiledStripPipeline ??= pl(built.tiledStripGroup))
    },
    get sepHorizGroup() {
      return (sepHorizGroup ??= bgl(uniform(COMPUTE), tex1, {
        binding: 2,
        visibility: COMPUTE,
        buffer: { type: 'storage' },
      }))
    },
    get sepHorizPipeline() {
      return (sepHorizPipeline ??= pl(built.sepHorizGroup))
    },
    get sepVertStoreGroup() {
      return (sepVertStoreGroup ??= bgl(uniform(COMPUTE), ro(COMPUTE), out2))
    },
    get sepVertStorePipeline() {
      return (sepVertStorePipeline ??= pl(built.sepVertStoreGroup))
    },
    get resolveGroup() {
      return (resolveGroup ??= bgl(uniform(FRAGMENT, 16), ro(FRAGMENT)))
    },
    get resolvePipeline() {
      return (resolvePipeline ??= pl(built.resolveGroup))
    },
  }
  jfaLayouts.set(device, built)
  jfaLayoutSetters.set(built, {
    seedTiled(group, pipeline, isStrip) {
      if (isStrip) {
        tiledStripGroup ??= group
        tiledStripPipeline ??= pipeline
      } else {
        tiledGroup ??= group
        tiledPipeline ??= pipeline
      }
    },
    clearTiled(group, pipeline, isStrip) {
      if (isStrip) {
        if (tiledStripGroup === group) tiledStripGroup = undefined
        if (tiledStripPipeline === pipeline) tiledStripPipeline = undefined
      } else {
        if (tiledGroup === group) tiledGroup = undefined
        if (tiledPipeline === pipeline) tiledPipeline = undefined
      }
    },
  })
  return built
}

export function shouldUseTiledStrips(
  device: CommonJfaDeviceLike,
  mode: AtlasModeKind,
  width: number,
  height: number,
): boolean {
  return (
    mode === 'tiled12' &&
    width * height > TILED_STRIP_MIN_TEXELS &&
    typeof device.createCommandEncoder === 'function' &&
    typeof device.queue.submit === 'function'
  )
}

/** Deferred CPU dilation payload when GPU color-band bleed will run on the GPU device. */
export interface DeferredColorBleed {
  readonly white: Uint8ClampedArray
  readonly black: Uint8ClampedArray
  readonly width: number
  readonly height: number
  readonly pxRange: number
  readonly applyCpu: () => void
}

interface ColorBleedState {
  readonly bleeds: WeakMap<Uint8Array, DeferredColorBleed>
  readonly ready: WeakMap<Uint8Array, CommonTextureLike>
}

const COLOR_BLEED_STATE_KEY = Symbol.for('ultra-text.gpuColorBleed')

function colorBleedState(): ColorBleedState {
  const g = globalThis as Record<symbol, ColorBleedState | undefined>
  return (g[COLOR_BLEED_STATE_KEY] ??= {
    bleeds: new WeakMap(),
    ready: new WeakMap(),
  })
}

const takeFrom = <T>(map: WeakMap<Uint8Array, T>, data: Uint8Array): T | undefined => {
  const entry = map.get(data)
  if (entry) map.delete(data)
  return entry
}

export function registerDeferredColorBleed(data: Uint8Array, entry: DeferredColorBleed): void {
  colorBleedState().bleeds.set(data, entry)
}

export function peekDeferredColorBleed(data: Uint8Array): DeferredColorBleed | undefined {
  return colorBleedState().bleeds.get(data)
}

export function takeDeferredColorBleed(data: Uint8Array): DeferredColorBleed | undefined {
  return takeFrom(colorBleedState().bleeds, data)
}

export function flushDeferredColorBleed(data: Uint8Array): void {
  takeDeferredColorBleed(data)?.applyCpu()
}

export function putReadyGpuColorTexture(data: Uint8Array, texture: CommonTextureLike): void {
  colorBleedState().ready.set(data, texture)
}

export function takeReadyGpuColorTexture(data: Uint8Array): CommonTextureLike | undefined {
  return takeFrom(colorBleedState().ready, data)
}

interface ComputePassDescriptor {
  layout: unknown
  compute: { module: unknown; entryPoint: string }
}

interface ResolvePassDescriptor {
  layout: unknown
  vertex: { module: unknown; entryPoint: string }
  fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
}

export interface JfaDeviceFull extends CommonJfaDeviceLike {
  createShaderModule(descriptor: { label?: string; code: string }): unknown
  createComputePipeline(descriptor: ComputePassDescriptor): CommonPipelineLike
  createRenderPipeline(descriptor: ResolvePassDescriptor): CommonPipelineLike
  createComputePipelineAsync?(descriptor: ComputePassDescriptor): Promise<CommonPipelineLike>
  createRenderPipelineAsync?(descriptor: ResolvePassDescriptor): Promise<CommonPipelineLike>
}

/** The device calls of the colour bleed and of the mip passes. */
export interface ColorBleedDeviceLike extends JfaDeviceFull {
  createSampler(descriptor?: {
    minFilter?: 'nearest' | 'linear'
    magFilter?: 'nearest' | 'linear'
  }): unknown
  readonly queue: CommonJfaDeviceLike['queue'] & {
    writeTexture(
      destination: { texture: CommonTextureLike; mipLevel?: number },
      data: BufferSource | ArrayBufferView,
      dataLayout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
      size: [number, number],
    ): void
  }
}

/** A device's atlas passes: one shader module, and the passes of each mode made from it so far. */
export interface JfaDeviceCache {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  includeWideTiled: boolean
  module?: unknown
  stripModule?: unknown
  readonly layouts: JfaPipelineLayouts | null
  readonly built: Partial<Record<AtlasModeKind, CommonJfaPipelines>>
  readonly pending: Partial<Record<AtlasModeKind, Promise<CommonJfaPipelines> | undefined>>
  stripBuilt?: CommonJfaPipelines | undefined
  stripPending?: Promise<CommonJfaPipelines> | undefined
  /** @internal */
  proven?: number
}

const jfaDeviceCaches = new WeakMap<object, JfaDeviceCache>()
const JFA_MODE_BIT: Record<AtlasModeKind, number> = { sep12: 1, tiled12: 2, tiled32: 4, multi: 8 }
const jfaProvenBit = (mode: AtlasModeKind, strip: boolean): number =>
  strip ? JFA_MODE_BIT[mode] << 4 : JFA_MODE_BIT[mode]
const PREWARMED_ATLAS_KEY = Symbol.for('ultraTextPrewarmedAtlas')
const consumedPrewarmedTiled = new WeakSet<object>()
const jfaLayoutSetters = new WeakMap<
  JfaPipelineLayouts,
  {
    seedTiled(group: unknown, pipeline: unknown, strip: boolean): void
    clearTiled(group: unknown, pipeline: unknown, strip: boolean): void
  }
>()

interface PrewarmedTiledEntry {
  readonly workgroupDim: 8 | 16
  readonly groupLayout?: unknown
  readonly pipelineLayout?: unknown
  readonly module?: unknown
  readonly promise?: Promise<CommonPipelineLike>
  readonly proven?: boolean | Promise<boolean>
}

interface PrewarmedAtlasMap {
  readonly tiledStrip?: PrewarmedTiledEntry
  readonly tiled12?: PrewarmedTiledEntry
}

/** The WGSL that only some devices and modes need, once {@link loadJfaWgsl} has fetched it. */
let fallbackWgsl: typeof buildFallbackJfaWgsl | undefined

function needsWideTiled(device: CommonJfaDeviceLike, mode: AtlasModeKind): boolean {
  return mode === 'tiled32' || (mode !== 'tiled12' && !storageBufferFits(device.limits, 4096, 4096))
}

/**
 * Fetches the WGSL of the passes a device makes for `mode` when the core module does not hold it:
 * the resolve render pass, or the wide tiled kernel. `undefined` when there is nothing to wait for.
 */
export function loadJfaWgsl(
  device: CommonJfaDeviceLike,
  directStore: boolean,
  mode: AtlasModeKind,
): Promise<void> | undefined {
  if (fallbackWgsl || (directStore && !needsWideTiled(device, mode))) return undefined
  return import('./jfaWgslFallback.js').then((mod) => {
    fallbackWgsl = mod.buildFallbackJfaWgsl
  })
}

/** The device's passes, if it has any and they were made for the same limits and features. */
export function getJfaDeviceCache(
  device: object,
  workgroupDim: 8 | 16,
  directStore: boolean,
): JfaDeviceCache | undefined {
  const cache = jfaDeviceCaches.get(device)
  return cache?.workgroupDim === workgroupDim && cache.directStore === directStore
    ? cache
    : undefined
}

export function deleteJfaDeviceCache(device: object): void {
  jfaDeviceCaches.delete(device)
}

function ensureJfaModule(
  cache: JfaDeviceCache,
  device: JfaDeviceFull,
  mode: AtlasModeKind,
  strip = false,
): unknown {
  if (strip) {
    return (cache.stripModule ??= device.createShaderModule({
      label: 'ultra-text atlas strip',
      code: buildTiled12StripWgsl(cache.workgroupDim),
    }))
  }
  const includeWideTiled = needsWideTiled(device, mode)
  if (cache.module && (!includeWideTiled || cache.includeWideTiled)) return cache.module
  const combinedWide = cache.includeWideTiled || includeWideTiled
  const code =
    cache.directStore && !combinedWide
      ? buildTier1JfaWgsl(cache.workgroupDim)
      : fallbackWgsl!(cache.workgroupDim, cache.directStore, combinedWide)
  cache.includeWideTiled = combinedWide
  return (cache.module = device.createShaderModule({ label: 'ultra-text atlas', code }))
}

function getPrewarmedTiled(
  device: object,
  workgroupDim: 8 | 16,
  directStore: boolean,
  strip: boolean,
): PrewarmedTiledEntry | undefined {
  if (!directStore) return undefined
  const bucket = (device as Record<symbol, PrewarmedAtlasMap | undefined>)[PREWARMED_ATLAS_KEY]
  const entry = strip ? bucket?.tiledStrip : bucket?.tiled12
  if (
    entry?.workgroupDim !== workgroupDim ||
    consumedPrewarmedTiled.has(entry) ||
    !entry.module ||
    typeof entry.promise?.then !== 'function'
  ) {
    return undefined
  }
  return entry
}

export function hasPrewarmedTiled(
  device: object,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip: boolean,
): boolean {
  return (
    mode === 'tiled12' && getPrewarmedTiled(device, workgroupDim, directStore, strip) !== undefined
  )
}

export function isJfaModeProven(
  cache: JfaDeviceCache | undefined,
  mode: AtlasModeKind,
  strip: boolean,
): boolean {
  return Boolean((cache?.proven ?? 0) & jfaProvenBit(mode, strip))
}

export function isPrewarmedTiledProven(
  cache: JfaDeviceCache | undefined,
  mode: AtlasModeKind,
  strip: boolean,
): boolean {
  return mode === 'tiled12' && isJfaModeProven(cache, mode, strip)
}

export function markJfaModeProven(
  cache: JfaDeviceCache | undefined,
  mode: AtlasModeKind,
  strip: boolean,
): void {
  if (!cache || !(strip ? cache.stripBuilt : cache.built[mode])) return
  cache.proven = (cache.proven ?? 0) | jfaProvenBit(mode, strip)
}

export function hasPendingPrewarmedTiledProven(
  cache: JfaDeviceCache | undefined,
  mode: AtlasModeKind,
): boolean {
  return Boolean(mode === 'tiled12' && (cache?.proven ?? 0) & 256)
}

function clearPendingJfa(
  cache: JfaDeviceCache,
  mode: AtlasModeKind,
  strip: boolean,
  job: Promise<CommonJfaPipelines>,
): void {
  if (strip) {
    if (cache.stripPending === job) cache.stripPending = undefined
  } else if (cache.pending[mode] === job) {
    cache.pending[mode] = undefined
  }
}

function adoptPrewarmedTiled(cache: JfaDeviceCache, device: JfaDeviceFull, strip: boolean): void {
  if (
    strip ? cache.stripBuilt || cache.stripPending : cache.built.tiled12 || cache.pending.tiled12
  ) {
    return
  }
  const entry = getPrewarmedTiled(device, cache.workgroupDim, cache.directStore, strip)
  if (!entry) return
  consumedPrewarmedTiled.add(entry)
  if (strip) cache.stripModule = entry.module
  else cache.module ??= entry.module
  const setter = cache.layouts ? jfaLayoutSetters.get(cache.layouts) : undefined
  const hasLayouts = entry.groupLayout != null && entry.pipelineLayout != null
  if (hasLayouts) setter?.seedTiled(entry.groupLayout, entry.pipelineLayout, strip)
  let prewarmFailed = false
  const bit = jfaProvenBit('tiled12', strip)
  const setFlags = (fn: (cur: number) => number) => {
    cache.proven = fn(cache.proven ?? 0)
  }
  if (entry.proven === true) {
    setFlags((f) => f | bit)
  } else if (typeof (entry.proven as PromiseLike<boolean> | undefined)?.then === 'function') {
    setFlags((f) => f | 256)
    void (entry.proven as Promise<unknown>).then(
      (ok) =>
        setFlags(
          (f) =>
            (f & ~256) |
            (ok === true && !prewarmFailed && jfaDeviceCaches.get(device) === cache ? bit : 0),
        ),
      () => setFlags((f) => f & ~256),
    )
  }
  const adopted = entry.promise!.then(
    (pipeline) => {
      clearPendingJfa(cache, 'tiled12', strip, adopted)
      return keepJfaPasses(cache, 'tiled12', [pipeline], strip)
    },
    () => {
      prewarmFailed = true
      setFlags((f) => f & ~bit)
      clearPendingJfa(cache, 'tiled12', strip, adopted)
      if (strip) {
        if (cache.stripModule === entry.module) cache.stripModule = undefined
      } else if (cache.module === entry.module) {
        cache.module = undefined
      }
      if (hasLayouts) setter?.clearTiled(entry.groupLayout, entry.pipelineLayout, strip)
      return supportsAsyncAtlasPipelines(device, cache.directStore)
        ? startAsyncJfaPipelines(device, cache.workgroupDim, cache.directStore, 'tiled12', strip)
        : Promise.resolve(
            getSyncJfaPipelines(device, cache.workgroupDim, cache.directStore, 'tiled12', strip),
          )
    },
  )
  if (strip) cache.stripPending = adopted
  else cache.pending.tiled12 = adopted
  adopted.catch(() => undefined)
}

export function getOrCreateJfaDeviceCache(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  compileModule = true,
  strip = false,
): JfaDeviceCache {
  const existing = getJfaDeviceCache(device, workgroupDim, directStore)
  if (existing) {
    if (mode === 'tiled12') adoptPrewarmedTiled(existing, device, strip)
    if (compileModule) ensureJfaModule(existing, device, mode, strip)
    return existing
  }
  const cache: JfaDeviceCache = {
    workgroupDim,
    directStore,
    includeWideTiled: false,
    layouts: getJfaLayouts(device),
    built: {},
    pending: {},
  }
  jfaDeviceCaches.set(device, cache)
  if (mode === 'tiled12') adoptPrewarmedTiled(cache, device, strip)
  if (compileModule) ensureJfaModule(cache, device, mode, strip)
  return cache
}

/** The passes of each mode in order: what they bind, and their entry point. */
const MODE_PASSES: Record<AtlasModeKind, readonly (readonly [JfaPassKind, string])[]> = {
  sep12: [
    ['sepHoriz', 'sepHorizPx12'],
    ['sepVertStore', 'sepVertPx12'],
  ],
  tiled12: [['tiled', 'tiledStoreMain']],
  tiled32: [['tiled', 'tiledStoreWideMain']],
  multi: [
    ['sepHoriz', 'sepHorizMain'],
    ['sepVertStore', 'sepVertStoreMain'],
  ],
}

/** Makes the passes of `mode` in order, through the sync or async pipeline calls of the device. */
export function makeJfaPasses<T>(
  { directStore, layouts, module, stripModule }: JfaDeviceCache,
  mode: AtlasModeKind,
  compute: (descriptor: ComputePassDescriptor) => T,
  render: (descriptor: ResolvePassDescriptor) => T,
  strip = false,
): T[] {
  if (strip) {
    if (!stripModule) throw new Error('makeJfaPasses: missing JFA strip shader module')
    return [
      compute({
        layout: layouts?.tiledStripPipeline ?? 'auto',
        compute: { module: stripModule, entryPoint: 'tiledStoreStripMain' },
      }),
    ]
  }
  if (!module) throw new Error('makeJfaPasses: missing JFA shader module')
  return MODE_PASSES[mode].map(([kind, entryPoint]) => {
    if (kind !== 'sepVertStore' || directStore) {
      return compute({
        layout: layouts?.[`${kind}Pipeline`] ?? 'auto',
        compute: { module, entryPoint },
      })
    }
    return render({
      layout: layouts?.resolvePipeline ?? 'auto',
      vertex: { module, entryPoint: 'fullscreenVert' },
      fragment: {
        module,
        entryPoint: 'resolveFrag',
        targets: [{ format: 'r8unorm' }],
      },
    })
  })
}

export function keepJfaPasses(
  cache: JfaDeviceCache,
  mode: AtlasModeKind,
  passes: readonly CommonPipelineLike[],
  strip = false,
): CommonJfaPipelines {
  const { workgroupDim, directStore, layouts, built } = cache
  const result: CommonJfaPipelines = { mode, workgroupDim, directStore, layouts, passes }
  if (strip) return (cache.stripBuilt = result)
  return (built[mode] = result)
}

function runMakeJfaPasses(
  cache: JfaDeviceCache,
  device: JfaDeviceFull,
  mode: AtlasModeKind,
  isAsync: boolean,
  strip = false,
) {
  ensureJfaModule(cache, device, mode, strip)
  return makeJfaPasses(
    cache,
    mode,
    (d) => (isAsync ? device.createComputePipelineAsync!(d) : device.createComputePipeline(d)),
    (d) => (isAsync ? device.createRenderPipelineAsync!(d) : device.createRenderPipeline(d)),
    strip,
  )
}

export function getSyncJfaPipelines(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip = false,
): CommonJfaPipelines {
  const cache = getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, true, strip)
  const existing = strip ? cache.stripBuilt : cache.built[mode]
  return (
    existing ??
    keepJfaPasses(
      cache,
      mode,
      runMakeJfaPasses(cache, device, mode, false, strip) as CommonPipelineLike[],
      strip,
    )
  )
}

export function supportsAsyncAtlasPipelines(device: JfaDeviceFull, directStore: boolean): boolean {
  return (
    typeof device.createComputePipelineAsync === 'function' &&
    (directStore || typeof device.createRenderPipelineAsync === 'function')
  )
}

export function startAsyncJfaPipelines(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip = false,
): Promise<CommonJfaPipelines> {
  const cache = getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, true, strip)
  const existing = strip ? cache.stripBuilt : cache.built[mode]
  if (existing) return Promise.resolve(existing)
  const pending = strip ? cache.stripPending : cache.pending[mode]
  if (pending) return pending
  const building = Promise.all(
    runMakeJfaPasses(cache, device, mode, true, strip) as Promise<CommonPipelineLike>[],
  ).then(
    (passes) => keepJfaPasses(cache, mode, passes, strip),
    (error: unknown) => {
      clearPendingJfa(cache, mode, strip, building)
      throw error
    },
  )
  if (strip) cache.stripPending = building
  else cache.pending[mode] = building
  building.catch(() => undefined)
  return building
}

export function prepareJfaDevicePasses(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip = false,
): boolean {
  const existing = getJfaDeviceCache(device, workgroupDim, directStore)
  const hasPass = (c: JfaDeviceCache | undefined) =>
    strip ? (c?.stripBuilt ?? c?.stripPending) : (c?.built[mode] ?? c?.pending[mode])
  if (hasPass(existing)) return false
  if (hasPrewarmedTiled(device, workgroupDim, directStore, mode, strip)) {
    const cache = getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, false, strip)
    if (hasPass(cache)) return false
  }
  if (supportsAsyncAtlasPipelines(device, directStore)) {
    void startAsyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
  } else {
    getSyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
  }
  return true
}
