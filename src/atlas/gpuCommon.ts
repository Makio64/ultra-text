import type { RasterColorBand } from '../types.js'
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
  readonly features?: { has(name: string): boolean }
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

export type JfaPassKind = 'tiled' | 'tiledStrip' | 'sepHoriz' | 'sepVertStore' | 'resolve'

/** What a device compiles for one atlas mode. A tiled atlas uploaded in strips has its own pass. */
export type JfaPassesKey = AtlasModeKind | 'tiledStrip'

/** The compiled tiled pass alone, or the horizontal pass and the vertical (or resolve) one. */
export type BuiltJfaPasses = readonly CommonPipelineLike[]

export interface JfaPasses {
  built?: BuiltJfaPasses
  pending?: Promise<BuiltJfaPasses>
  /** They ran on this device without an error. */
  proven?: boolean
  /** The page script that started them has yet to hear whether they did. */
  proving?: boolean
}

/** What a device can run, and the atlas passes that it compiled so far. */
export interface JfaDeviceCache {
  readonly workgroupDim: 8 | 16
  /** Whether a compute pass can write an r8unorm texture. */
  readonly directStore: boolean
  readonly passes: Partial<Record<JfaPassesKey, JfaPasses | undefined>>
  /** The layouts of a pass, undefined where the device makes no explicit ones. */
  group(kind: JfaPassKind): unknown
  pipelineLayout(kind: JfaPassKind): unknown
  setLayouts(kind: JfaPassKind, group?: unknown, pipeline?: unknown): void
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

/** The first limit of the device that is lower than what `needs` asks for. */
function missedLimit(
  limits: AtlasDeviceLimitsLike | undefined,
  needs: AtlasDeviceLimitsLike,
): string | undefined {
  for (const [name, need] of Object.entries(needs) as [keyof AtlasDeviceLimitsLike, number][]) {
    const value = limits?.[name]
    if (value !== undefined && value < need) return `${name}=${value}, needs ${need}`
  }
  return undefined
}

export function canUseGpuColorBleed(
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
): boolean {
  const bytes = width * height * 4
  return (
    width > 0 &&
    height > 0 &&
    !missedLimit(limits, {
      maxComputeInvocationsPerWorkgroup: 64,
      maxComputeWorkgroupSizeX: 64,
      maxStorageBuffersPerShaderStage: 2,
      maxStorageBuffersInFragmentStage: 2,
      maxStorageBufferBindingSize: bytes,
      maxBufferSize: bytes,
    })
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

/** The passes for an atlas of this size on the device. */
export function selectJfaPasses(
  device: CommonJfaDeviceLike,
  { directStore }: JfaDeviceCache,
  pxRange: number | undefined,
  width: number,
  height: number,
): JfaPassesKey {
  const mode = selectAtlasMode(directStore, pxRange, device.limits, width, height)
  return mode === 'tiled12' && width * height > TILED_STRIP_MIN_TEXELS ? 'tiledStrip' : mode
}

const isTiled = (key: JfaPassesKey): boolean => key === 'tiled12' || key === 'tiledStrip'

export function checkCommonAtlasLimits(
  caller: string,
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
  pxRange: number,
  directStore: boolean,
  key: JfaPassesKey,
  cpuHint = '',
): void {
  const fail = (problem: string): never => {
    throw new RangeError(`${caller}: ${problem}`)
  }
  const radius = edtRadius(pxRange)
  if (radius > GLOBAL_MAX_EDT_RADIUS) fail(`pxRange exceeds fixed-point jump range${cpuHint}`)
  const tiled = isTiled(key)
  const missed = missedLimit(limits, {
    maxComputeInvocationsPerWorkgroup: MIN_WORKGROUP_DIMENSION ** 2,
    maxComputeWorkgroupSizeX: tiled ? MIN_WORKGROUP_DIMENSION : 64,
    maxComputeWorkgroupSizeY: MIN_WORKGROUP_DIMENSION,
    maxStorageBuffersPerShaderStage: tiled ? 0 : COMPUTE_STORAGE_BUFFERS,
    maxStorageBuffersInFragmentStage: directStore ? 0 : FRAGMENT_STORAGE_BUFFERS,
  })
  if (missed) fail(missed + cpuHint)
  if (missedLimit(limits, { maxTextureDimension2D: Math.max(width, height) })) {
    fail(
      `${width}×${height} exceeds maxTextureDimension2D=${limits!.maxTextureDimension2D}${cpuHint && '; lower maxAtlasSize'}`,
    )
  }
  const { bytes } = seedRing(width, height, radius)
  if (!tiled && missedLimit(limits, { maxStorageBufferBindingSize: bytes, maxBufferSize: bytes })) {
    fail(
      `${width}×${height} exceeds storage-buffer limits${cpuHint && `${cpuHint} or lower maxAtlasSize`}`,
    )
  }
}

/** Opens the device's error scopes. What it returns closes them and tells what they caught. */
export function openErrorScopes(device: {
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}): () => Promise<string | null> {
  const { pushErrorScope: push, popErrorScope: pop } = device
  if (!push || !pop) return () => Promise.resolve(null)
  let pushed = 0
  const close = async (): Promise<string | null> => {
    try {
      const errors = await Promise.all(Array.from({ length: pushed }, () => pop.call(device)))
      const error = errors.find(Boolean)
      return error ? (error.message ?? 'unknown GPU error') : null
    } catch (error: unknown) {
      return String(error)
    }
  }
  try {
    for (const filter of ERROR_FILTERS) {
      push.call(device, filter)
      pushed++
    }
  } catch (error: unknown) {
    // The scopes that did open must not stay on the device's stack.
    void close()
    throw error
  }
  return close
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

/** The bleed of a colour band that was left to the GPU, if this device can run it. */
export function usableColorBleed(
  device: CommonJfaDeviceLike,
  band: RasterColorBand | undefined,
): DeferredColorBleed | undefined {
  const bleed = band && peekDeferredColorBleed(band.data)
  return bleed && canUseGpuColorBleed(device.limits, bleed.width, bleed.height) ? bleed : undefined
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

const jfaDeviceCaches = new WeakMap<object, JfaDeviceCache>()
const PREWARMED_ATLAS_KEY = Symbol.for('ultraTextPrewarmedAtlas')
const consumedPrewarmed = new WeakSet<object>()

interface PrewarmedTiledEntry {
  readonly workgroupDim: 8 | 16
  readonly groupLayout?: unknown
  readonly pipelineLayout?: unknown
  readonly promise?: Promise<CommonPipelineLike>
  readonly proven?: boolean | Promise<boolean>
}

type PrewarmedAtlasMap = Partial<Record<JfaPassesKey, PrewarmedTiledEntry>>

/** What a pass binds after its parameters. */
function passResources(kind: JfaPassKind): object[] {
  // Defaults are written out: start-up recordings compare the text of the layouts.
  const texture = { texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }
  const field = {
    storageTexture: { format: 'r8unorm', access: 'write-only', viewDimension: '2d' },
  }
  const seeds = { buffer: { type: 'read-only-storage' } }
  if (kind === 'sepHoriz') return [texture, { buffer: { type: 'storage' } }]
  if (kind === 'sepVertStore') return [seeds, field]
  return kind === 'resolve' ? [seeds] : [texture, field]
}

/** The device's passes, made for its present limits and features. */
export function getJfaDeviceCache(device: CommonJfaDeviceLike): JfaDeviceCache {
  const workgroupDim = selectWorkgroupDimension(device.limits)
  const directStore = supportsDirectStore(device.features)
  const cached = jfaDeviceCaches.get(device)
  if (cached?.workgroupDim === workgroupDim && cached.directStore === directStore) return cached
  // Made one by one, so that the common tiled pass pays for no layout but its own.
  const groups: Partial<Record<JfaPassKind, unknown>> = {}
  const pipelines: Partial<Record<JfaPassKind, unknown>> = {}
  const cache: JfaDeviceCache = {
    workgroupDim,
    directStore,
    passes: {},
    group(kind) {
      const visibility = kind === 'resolve' ? 2 : 4
      const params = { buffer: { type: 'uniform', minBindingSize: kind === 'tiled' ? 16 : 32 } }
      return (groups[kind] ??= device.createBindGroupLayout?.({
        entries: [params, ...passResources(kind)].map((resource, binding) => ({
          binding,
          visibility,
          ...resource,
        })),
      }))
    },
    pipelineLayout(kind) {
      return (pipelines[kind] ??= device.createPipelineLayout?.({
        bindGroupLayouts: [cache.group(kind)],
      }))
    },
    setLayouts(kind, group, pipeline) {
      groups[kind] = group
      pipelines[kind] = pipeline
    },
  }
  jfaDeviceCaches.set(device, cache)
  return cache
}

export function deleteJfaDeviceCache(device: object): void {
  jfaDeviceCaches.delete(device)
}

/**
 * The tiled pass that a page's early script started for the device's workgroup size. Each of its
 * entries is taken once.
 */
function adoptPrewarmed(
  device: JfaDeviceFull,
  cache: JfaDeviceCache,
  key: JfaPassesKey,
): JfaPasses | undefined {
  const entry = isTiled(key)
    ? (device as unknown as Record<symbol, PrewarmedAtlasMap | undefined>)[PREWARMED_ATLAS_KEY]?.[
        key
      ]
    : undefined
  if (
    entry?.workgroupDim !== cache.workgroupDim ||
    consumedPrewarmed.has(entry) ||
    typeof entry.promise?.then !== 'function'
  ) {
    return undefined
  }
  consumedPrewarmed.add(entry)
  const { groupLayout, pipelineLayout, proven } = entry
  const kind = key === 'tiledStrip' ? key : 'tiled'
  if (groupLayout && pipelineLayout) cache.setLayouts(kind, groupLayout, pipelineLayout)
  const passes: JfaPasses = {
    proven: proven === true,
    pending: entry.promise.then(
      (pipeline) => (passes.built = [pipeline]),
      () => {
        cache.setLayouts(kind)
        const { built, pending } = compileJfaPasses(device, cache, key)
        return built ?? pending!
      },
    ),
  }
  passes.pending!.catch(() => undefined)
  if (proven && proven !== true) {
    passes.proving = true
    void proven.then(
      (ok) => {
        passes.proven = ok
        passes.proving = false
      },
      () => {
        passes.proving = false
      },
    )
  }
  return passes
}

/** The passes of `key` that the device has or compiles, or that a page's early script started. */
export function knownJfaPasses(
  device: JfaDeviceFull,
  cache: JfaDeviceCache,
  key: JfaPassesKey,
): JfaPasses | undefined {
  return (cache.passes[key] ??= adoptPrewarmed(device, cache, key))
}

export function supportsAsyncAtlasPipelines(device: JfaDeviceFull, directStore: boolean): boolean {
  return (
    typeof device.createComputePipelineAsync === 'function' &&
    (directStore || typeof device.createRenderPipelineAsync === 'function')
  )
}

/** Compiles the passes of `key`, in the background if the device can. */
export function compileJfaPasses(
  device: JfaDeviceFull,
  cache: JfaDeviceCache,
  key: JfaPassesKey,
): JfaPasses {
  const { workgroupDim, directStore } = cache
  const isAsync = supportsAsyncAtlasPipelines(device, directStore)
  const strip = key === 'tiledStrip'
  const px12 = key === 'sep12'
  const module = device.createShaderModule({
    label: strip ? 'ultra-text atlas strip' : 'ultra-text atlas',
    code: isTiled(key)
      ? buildTiledWgsl(workgroupDim, strip)
      : buildSepWgsl(workgroupDim, px12, directStore),
  })
  const compute = (kind: JfaPassKind, entryPoint: string) => {
    const pass = {
      layout: cache.pipelineLayout(kind) ?? 'auto',
      compute: { module, entryPoint },
    }
    return isAsync ? device.createComputePipelineAsync!(pass) : device.createComputePipeline(pass)
  }
  const resolve = () => {
    const pass = {
      layout: cache.pipelineLayout('resolve') ?? 'auto',
      vertex: { module, entryPoint: 'fullscreenVert' },
      fragment: { module, entryPoint: 'resolveFrag', targets: [{ format: 'r8unorm' }] },
    }
    return isAsync ? device.createRenderPipelineAsync!(pass) : device.createRenderPipeline(pass)
  }
  const made = isTiled(key)
    ? [strip ? compute(key, 'tiledStoreStripMain') : compute('tiled', 'tiledStoreMain')]
    : [
        compute('sepHoriz', px12 ? 'sepHorizPx12' : 'sepHorizMain'),
        directStore
          ? compute('sepVertStore', px12 ? 'sepVertPx12' : 'sepVertStoreMain')
          : resolve(),
      ]
  const passes: JfaPasses = {}
  if (isAsync) {
    passes.pending = Promise.all(made as Promise<CommonPipelineLike>[]).then(
      (built) => (passes.built = built),
      (error: unknown) => {
        cache.passes[key] = undefined
        throw error
      },
    )
    passes.pending.catch(() => undefined)
  } else {
    passes.built = made as BuiltJfaPasses
  }
  return (cache.passes[key] = passes)
}

/** Starts compiling the passes of `key`, unless the device has them or does so already. */
export function prepareJfaDevicePasses(
  device: JfaDeviceFull,
  cache: JfaDeviceCache,
  key: JfaPassesKey,
): boolean {
  if (knownJfaPasses(device, cache, key)) return false
  compileJfaPasses(device, cache, key)
  return true
}
