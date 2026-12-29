import { buildSepWgsl, buildTiledWgsl } from './jfaWgslCore.js'

export const mipCount = (w: number, h: number, mipmaps: boolean): number =>
  mipmaps ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1

export const MIN_WORKGROUP_DIMENSION = 8
export const CORE_WORKGROUP_DIMENSION = 16
export const COMPUTE_STORAGE_BUFFERS = 1
export const FRAGMENT_STORAGE_BUFFERS = 1
export const TILED_DEFAULT_PX_RANGE = 12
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

export type AtlasModeKind = 'sep12' | 'tiled12' | 'multi'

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
    colorAttachments: { view: unknown; loadOp: 'clear' | 'load'; storeOp: 'store' }[]
  }): {
    setPipeline(pipeline: CommonPipelineLike): void
    setBindGroup(index: number, bindGroup: unknown): void
    setScissorRect?(x: number, y: number, width: number, height: number): void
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
  group(kind: JfaPassKind): unknown
  pipeline(kind: JfaPassKind): unknown
  seedTiled(group: unknown, pipeline: unknown, strip: boolean): void
  clearTiled(group: unknown, pipeline: unknown, strip: boolean): void
}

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

/**
 * Seeds of a two-pass atlas live in a ring of rows: a band of rows is written, read by the second
 * pass, and its place is used again. The buffer then stops growing with the atlas.
 */
export const SEED_RING_BYTES = 4 * 1024 * 1024
const SEED_RING_MIN_ROWS = 256

export interface SeedRing {
  /** Size of the buffer. */
  readonly bytes: number
  /** What a row's number is masked with to find its place. */
  readonly mask: number
  /** Rows the second pass writes at a time: whole workgroups, also of the 4-row first pass. */
  readonly band: number
}

export function seedRing(width: number, height: number, radius: number): SeedRing {
  const fits = Math.floor(Math.log2(SEED_RING_BYTES / (width * 4)))
  const rows = Math.max(SEED_RING_MIN_ROWS, 2 ** fits)
  return rows >= height
    ? { bytes: width * height * 4, mask: 2 ** Math.ceil(Math.log2(height)) - 1, band: height }
    : {
        bytes: width * rows * 4,
        mask: rows - 1,
        band: Math.floor((rows - 2 * radius - 3) / 16) * 16,
      }
}

function bufferFits(limits: AtlasDeviceLimitsLike, bytes: number): boolean {
  return (
    (limits.maxStorageBufferBindingSize === undefined ||
      bytes <= limits.maxStorageBufferBindingSize) &&
    (limits.maxBufferSize === undefined || bytes <= limits.maxBufferSize)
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
    bufferFits(limits, width * height * 4)
  )
}

export function selectAtlasMode(
  directStore: boolean,
  pxRange: number | undefined,
  limits?: AtlasDeviceLimitsLike,
  width = 0,
  height = 0,
): AtlasModeKind {
  if (pxRange !== undefined && pxRange > TILED_DEFAULT_PX_RANGE) return 'multi'
  if (
    (!directStore ||
      (width * height > TILED_MAX_TEXELS &&
        (limits?.maxStorageBuffersPerShaderStage ?? 8) >= COMPUTE_STORAGE_BUFFERS)) &&
    selectWorkgroupDimension(limits) === CORE_WORKGROUP_DIMENSION &&
    (limits?.maxComputeWorkgroupSizeX ?? 256) >= 64
  ) {
    return 'sep12'
  }
  if (directStore) return 'tiled12'
  return 'multi'
}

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
  const tiledOnly = mode !== undefined ? mode === 'tiled12' : directStore && radius <= 7
  const requireLimit = (name: keyof AtlasDeviceLimitsLike, need: number) => {
    const value = limits[name]
    if (value !== undefined && value < need) {
      throw new RangeError(`${caller}: ${name}=${value}, needs ${need}${cpuHint}`)
    }
  }
  requireLimit('maxComputeInvocationsPerWorkgroup', MIN_WORKGROUP_DIMENSION ** 2)
  requireLimit('maxComputeWorkgroupSizeX', MIN_WORKGROUP_DIMENSION)
  requireLimit('maxComputeWorkgroupSizeY', MIN_WORKGROUP_DIMENSION)
  if (!tiledOnly) requireLimit('maxStorageBuffersPerShaderStage', COMPUTE_STORAGE_BUFFERS)
  if (mode === 'multi' || mode === 'sep12') requireLimit('maxComputeWorkgroupSizeX', 64)
  if (!directStore) requireLimit('maxStorageBuffersInFragmentStage', FRAGMENT_STORAGE_BUFFERS)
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
  if (!bufferFits(limits, seedRing(width, height, radius).bytes)) throw storageErr()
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
  // Cache per kind so preparing the common tiled path never allocates
  // descriptors or layouts for strip, separable or render passes.
  const groups: Partial<Record<JfaPassKind, unknown>> = {}
  const pipelines: Partial<Record<JfaPassKind, unknown>> = {}
  const makeGroup = (kind: JfaPassKind) => {
    const visibility = kind === 'resolve' ? 2 : 4
    const entries: object[] = [
      {
        binding: 0,
        visibility,
        buffer: { type: 'uniform', minBindingSize: kind === 'tiled' ? 16 : 32 },
      },
      kind === 'resolve' || kind === 'sepVertStore'
        ? { binding: 1, visibility, buffer: { type: 'read-only-storage' } }
        : {
            binding: 1,
            visibility,
            texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
          },
    ]
    if (kind !== 'resolve') {
      entries.push(
        kind === 'sepHoriz'
          ? { binding: 2, visibility, buffer: { type: 'storage' } }
          : {
              binding: 2,
              visibility,
              storageTexture: { format: 'r8unorm', access: 'write-only', viewDimension: '2d' },
            },
      )
    }
    return device.createBindGroupLayout!({ entries })
  }
  const built: JfaPipelineLayouts = {
    group(kind) {
      return (groups[kind] ??= makeGroup(kind))
    },
    pipeline(kind) {
      return (pipelines[kind] ??= device.createPipelineLayout!({
        bindGroupLayouts: [this.group(kind)],
      }))
    },
    seedTiled(group, pipeline, strip) {
      const kind = strip ? 'tiledStrip' : 'tiled'
      groups[kind] ??= group
      pipelines[kind] ??= pipeline
    },
    clearTiled(group, pipeline, strip) {
      const kind = strip ? 'tiledStrip' : 'tiled'
      if (groups[kind] === group) groups[kind] = undefined
      if (pipelines[kind] === pipeline) pipelines[kind] = undefined
    },
  }
  jfaLayouts.set(device, built)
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

/** A device's atlas passes: the shader module and the passes of each mode used so far. */
export interface JfaDeviceCache {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly modules: Partial<Record<AtlasModeKind | 'tiledStrip', unknown>>
  readonly layouts: JfaPipelineLayouts | null
  readonly built: Partial<Record<AtlasModeKind | 'tiledStrip', CommonJfaPipelines>>
  readonly pending: Partial<
    Record<AtlasModeKind | 'tiledStrip', Promise<CommonJfaPipelines> | undefined>
  >
  /** @internal */
  proven?: number
}

const jfaDeviceCaches = new WeakMap<object, JfaDeviceCache>()
const JFA_MODE_BIT: Record<AtlasModeKind, number> = { sep12: 1, tiled12: 2, multi: 8 }
const jfaProvenBit = (mode: AtlasModeKind, strip: boolean): number =>
  strip ? JFA_MODE_BIT[mode] << 4 : JFA_MODE_BIT[mode]
const PREWARMED_ATLAS_KEY = Symbol.for('ultraTextPrewarmedAtlas')
const consumedPrewarmedTiled = new WeakSet<object>()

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
  const key = strip ? 'tiledStrip' : mode
  return (cache.modules[key] ??= device.createShaderModule({
    label: strip ? 'ultra-text atlas strip' : 'ultra-text atlas',
    code:
      mode === 'tiled12'
        ? buildTiledWgsl(cache.workgroupDim, strip)
        : buildSepWgsl(cache.workgroupDim, mode === 'sep12', cache.directStore),
  }))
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
  if (!cache?.built[strip ? 'tiledStrip' : mode]) return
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
  key: AtlasModeKind | 'tiledStrip',
  job: Promise<CommonJfaPipelines>,
): void {
  if (cache.pending[key] === job) cache.pending[key] = undefined
}

function adoptPrewarmedTiled(cache: JfaDeviceCache, device: JfaDeviceFull, strip: boolean): void {
  const key = strip ? 'tiledStrip' : 'tiled12'
  if (cache.built[key] || cache.pending[key]) return
  const entry = getPrewarmedTiled(device, cache.workgroupDim, cache.directStore, strip)
  if (!entry) return
  consumedPrewarmedTiled.add(entry)
  cache.modules[key] ??= entry.module
  const hasLayouts = entry.groupLayout != null && entry.pipelineLayout != null
  if (hasLayouts) cache.layouts?.seedTiled(entry.groupLayout, entry.pipelineLayout, strip)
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
      clearPendingJfa(cache, key, adopted)
      return keepJfaPasses(cache, 'tiled12', [pipeline], strip)
    },
    () => {
      prewarmFailed = true
      setFlags((f) => f & ~bit)
      clearPendingJfa(cache, key, adopted)
      if (cache.modules[key] === entry.module) cache.modules[key] = undefined
      if (hasLayouts) cache.layouts?.clearTiled(entry.groupLayout, entry.pipelineLayout, strip)
      return supportsAsyncAtlasPipelines(device, cache.directStore)
        ? startAsyncJfaPipelines(device, cache.workgroupDim, cache.directStore, 'tiled12', strip)
        : Promise.resolve(
            getSyncJfaPipelines(device, cache.workgroupDim, cache.directStore, 'tiled12', strip),
          )
    },
  )
  cache.pending[key] = adopted
  adopted.catch(() => undefined)
}

export function getOrCreateJfaDeviceCache(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip = false,
): JfaDeviceCache {
  let cache = getJfaDeviceCache(device, workgroupDim, directStore)
  if (!cache) {
    cache = {
      workgroupDim,
      directStore,
      modules: {},
      layouts: getJfaLayouts(device),
      built: {},
      pending: {},
    }
    jfaDeviceCaches.set(device, cache)
  }
  if (mode === 'tiled12') adoptPrewarmedTiled(cache, device, strip)
  return cache
}

/** The passes of each mode in order: what they bind, and their entry point. */
const MODE_PASSES: Record<
  AtlasModeKind | 'tiledStrip',
  readonly (readonly [JfaPassKind, string])[]
> = {
  sep12: [
    ['sepHoriz', 'sepHorizPx12'],
    ['sepVertStore', 'sepVertPx12'],
  ],
  tiled12: [['tiled', 'tiledStoreMain']],
  tiledStrip: [['tiledStrip', 'tiledStoreStripMain']],
  multi: [
    ['sepHoriz', 'sepHorizMain'],
    ['sepVertStore', 'sepVertStoreMain'],
  ],
}

/** Makes the passes of `mode` in order, through the sync or async pipeline calls of the device. */
function runMakeJfaPasses(
  cache: JfaDeviceCache,
  device: JfaDeviceFull,
  mode: AtlasModeKind,
  isAsync: boolean,
  strip: boolean,
) {
  const { directStore, layouts } = cache
  const module = ensureJfaModule(cache, device, mode, strip)
  if (!module) throw new Error('makeJfaPasses: missing JFA shader module')
  return MODE_PASSES[strip ? 'tiledStrip' : mode].map(([kind, entryPoint]) => {
    if (kind !== 'sepVertStore' || directStore) {
      const pass = {
        layout: layouts?.pipeline(kind) ?? 'auto',
        compute: { module, entryPoint },
      }
      return isAsync ? device.createComputePipelineAsync!(pass) : device.createComputePipeline(pass)
    }
    const resolve = {
      layout: layouts?.pipeline('resolve') ?? 'auto',
      vertex: { module, entryPoint: 'fullscreenVert' },
      fragment: {
        module,
        entryPoint: 'resolveFrag',
        targets: [{ format: 'r8unorm' }],
      },
    }
    return isAsync
      ? device.createRenderPipelineAsync!(resolve)
      : device.createRenderPipeline(resolve)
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
  return (built[strip ? 'tiledStrip' : mode] = result)
}

export function getSyncJfaPipelines(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip = false,
): CommonJfaPipelines {
  const cache = getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, strip)
  const key = strip ? 'tiledStrip' : mode
  const existing = cache.built[key]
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
  const cache = getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, strip)
  const key = strip ? 'tiledStrip' : mode
  const existing = cache.built[key]
  if (existing) return Promise.resolve(existing)
  const pending = cache.pending[key]
  if (pending) return pending
  const building = Promise.all(
    runMakeJfaPasses(cache, device, mode, true, strip) as Promise<CommonPipelineLike>[],
  ).then(
    (passes) => keepJfaPasses(cache, mode, passes, strip),
    (error: unknown) => {
      clearPendingJfa(cache, key, building)
      throw error
    },
  )
  cache.pending[key] = building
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
  const key = strip ? 'tiledStrip' : mode
  const hasPass = (c: JfaDeviceCache | undefined) => c?.built[key] ?? c?.pending[key]
  if (hasPass(existing)) return false
  if (hasPrewarmedTiled(device, workgroupDim, directStore, mode, strip)) {
    const cache = getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, strip)
    if (hasPass(cache)) return false
  }
  if (supportsAsyncAtlasPipelines(device, directStore)) {
    void startAsyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
  } else {
    getSyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
  }
  return true
}
