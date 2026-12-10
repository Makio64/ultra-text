import { buildTier1JfaWgsl, buildTiled12StripWgsl } from './jfaWgslCore.js'
import type { buildFallbackJfaWgsl } from './jfaWgslFallback.js'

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
type JfaPassKind = 'tiled' | 'tiledStrip' | 'sepHoriz' | 'sepVertStore' | 'resolve'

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

const POOL_MAX_PER_CLASS = 2
const POOL_MAX_IDLE_BYTES = 96 * 1024 * 1024
export const POOL_IDLE_TRIM_MS = 5000
export const POOL_RING_BYTES = 4 * 1024
export const POOL_STAGING_ROUND = 64

const align4Bytes = (n: number): number => Math.ceil(n / 4) * 4

export function poolSizeClass(size: number, maxBufferSize = Infinity): number {
  const need = Math.max(256, align4Bytes(size))
  const pow2 = 2 ** Math.ceil(Math.log2(need))
  let b = pow2 <= maxBufferSize ? pow2 : need
  if (b >= 512 * 1024) {
    b = size <= (b * 11) / 16 ? (b * 11) / 16 : size <= (b * 3) / 4 ? (b * 3) / 4 : b
  }
  return b
}

export interface AtlasGpuPoolStats {
  readonly liveBuffers: number
  readonly liveTextures: number
  readonly liveBytes: number
  readonly idleBytes: number
  readonly createdBuffers: number
  readonly createdTextures: number
  readonly reused: number
  readonly idle: number
  readonly live: number
}

interface PoolIdleItem {
  readonly resource: CommonBufferLike | CommonTextureLike
  readonly key: string
  readonly bytes: number
  readonly time: number
}

interface PoolResourceMeta {
  readonly key: string
  readonly bytes: number
  readonly kind: 'Buffers' | 'Textures'
}

export interface AtlasGpuPool {
  beginBuild(): boolean
  endBuild(transient: readonly { destroy(): void }[], retain: boolean, failed?: boolean): void
  buffer(size: number, usage: number): CommonBufferLike
  uploadTexture(width: number, height: number, format: string, usage: number): CommonTextureLike
  ringAlloc(bytes: number, usage: number): { buffer: CommonBufferLike; offset: number }
  resetRing(): void
  discardRing(): void
  give(resource: CommonBufferLike | CommonTextureLike | null | undefined): void
  discard(resource: CommonBufferLike | CommonTextureLike | null | undefined): void
  trim(all?: boolean): void
  stats(): AtlasGpuPoolStats
  destroy(): void
}

export function createGpuPool(
  device: CommonJfaDeviceLike,
  options: {
    readonly now?: () => number
    readonly setTimer?: (fn: () => void, ms: number) => unknown
    readonly clearTimer?: (id: unknown) => void
  } = {},
): AtlasGpuPool {
  const now = options.now ?? (() => performance.now())
  const setTimer = options.setTimer ?? ((fn, ms) => setTimeout(fn, ms))
  const clearTimer =
    options.clearTimer ?? ((id) => clearTimeout(id as ReturnType<typeof setTimeout>))
  const maxBuf = device.limits?.maxBufferSize ?? Infinity
  const maxStorageBuf = device.limits?.maxStorageBufferBindingSize ?? maxBuf
  const maxDim = device.limits?.maxTextureDimension2D ?? Infinity
  const ringBytes = Math.min(POOL_RING_BYTES, maxBuf)
  const align = Math.max(256, device.limits?.minUniformBufferOffsetAlignment ?? 256)

  const idle = new Map<string, PoolIdleItem[]>()
  const meta = new WeakMap<object, PoolResourceMeta>()
  const counters = {
    liveBuffers: 0,
    liveTextures: 0,
    liveBytes: 0,
    idleBytes: 0,
    createdBuffers: 0,
    createdTextures: 0,
    reused: 0,
  }
  let ringBuffers: CommonBufferLike[] = []
  let ringIndex = 0
  let ringOffset = 0
  let timer: unknown = null
  let destroyed = false
  let builds = 0
  let activeBuilds = 0
  let warm = false
  let lastBuildTime = now()

  const lend = (m: PoolResourceMeta, sign: number): void => {
    counters[`live${m.kind}`] += sign
    counters.liveBytes += sign * m.bytes
  }

  const lendOut = <T extends CommonBufferLike | CommonTextureLike>(
    key: string,
    bytes: number,
    kind: PoolResourceMeta['kind'],
    make: () => T,
  ): T => {
    const list = idle.get(key)
    const item = list?.pop()
    let resource: T
    if (item) {
      if (!list!.length) idle.delete(key)
      counters.idleBytes -= item.bytes
      counters.reused++
      resource = item.resource as T
    } else {
      resource = make()
      meta.set(resource, { key, bytes, kind })
      counters[`created${kind}`]++
    }
    lend(meta.get(resource)!, 1)
    return resource
  }

  const arm = (): void => {
    if (timer !== null || destroyed || (!idle.size && !warm && builds === 0)) return
    const id = setTimer(() => {
      timer = null
      trim(false)
    }, POOL_IDLE_TRIM_MS)
    ;(id as { unref?: () => void } | null)?.unref?.()
    timer = id
  }

  function discardRing(): void {
    for (const b of ringBuffers) b.destroy()
    ringBuffers = []
    resetRing()
  }

  function resetRing(): void {
    ringIndex = 0
    ringOffset = 0
  }

  function give(resource: CommonBufferLike | CommonTextureLike | null | undefined): void {
    if (!resource) return
    const m = meta.get(resource)
    const list = m ? (idle.get(m.key) ?? []) : undefined
    if (
      !m ||
      !list ||
      destroyed ||
      list.length >= POOL_MAX_PER_CLASS ||
      counters.idleBytes + m.bytes > POOL_MAX_IDLE_BYTES
    ) {
      discard(resource)
      return
    }
    lend(m, -1)
    list.push({ resource, key: m.key, bytes: m.bytes, time: now() })
    idle.set(m.key, list)
    counters.idleBytes += m.bytes
    arm()
  }

  function discard(resource: CommonBufferLike | CommonTextureLike | null | undefined): void {
    if (!resource) return
    const m = meta.get(resource)
    if (m) {
      lend(m, -1)
      meta.delete(resource)
    }
    resource.destroy()
  }

  function trim(all = true): void {
    const t = now()
    for (const [key, list] of idle) {
      const keep = list.filter((item) => {
        if (!all && t - item.time < POOL_IDLE_TRIM_MS) return true
        counters.idleBytes -= item.bytes
        item.resource.destroy()
        return false
      })
      if (keep.length) idle.set(key, keep)
      else idle.delete(key)
    }
    if (
      counters.liveBuffers === 0 &&
      counters.liveTextures === 0 &&
      idle.size === 0 &&
      (all || t - lastBuildTime >= POOL_IDLE_TRIM_MS)
    ) {
      discardRing()
      warm = false
      builds = 0
    }
    arm()
  }

  return {
    beginBuild() {
      activeBuilds++
      lastBuildTime = now()
      if (builds === 0 && !warm && idle.size === 0) {
        builds = 1
        return false
      }
      builds++
      warm = true
      return true
    },
    endBuild(transient, retain, failed = false) {
      activeBuilds = Math.max(0, activeBuilds - 1)
      lastBuildTime = now()
      const drop = failed || !retain
      for (const resource of transient) (drop ? discard : give)(resource)
      if (drop && activeBuilds === 0 && (failed || !warm)) discardRing()
      else resetRing()
      arm()
    },
    buffer(size, usage) {
      const bufUsage = (globalThis as UsageGlobals).GPUBufferUsage
      const isStorage = bufUsage ? (usage & bufUsage.STORAGE) !== 0 : (usage & 128) !== 0
      const limit = isStorage ? Math.min(maxBuf, maxStorageBuf) : maxBuf
      const bytes =
        warm || builds === 0 ? poolSizeClass(size, limit) : Math.max(256, align4Bytes(size))
      return lendOut(`b|${usage}|${bytes}`, bytes, 'Buffers', () =>
        device.createBuffer({ size: bytes, usage }),
      )
    },
    uploadTexture(width, height, format, usage) {
      const round = warm || builds === 0
      const w = round
        ? Math.min(maxDim, Math.ceil(width / POOL_STAGING_ROUND) * POOL_STAGING_ROUND)
        : Math.min(maxDim, width)
      const h = round
        ? Math.min(maxDim, Math.ceil(height / POOL_STAGING_ROUND) * POOL_STAGING_ROUND)
        : Math.min(maxDim, height)
      const bpp = format === 'r8unorm' ? 1 : 4
      return lendOut(`t|${format}|${usage}|${w}|${h}`, w * h * bpp, 'Textures', () =>
        device.createTexture({ size: [w, h], format, usage }),
      )
    },
    ringAlloc(bytes, usage) {
      const aligned = Math.ceil(bytes / align) * align
      const size = aligned <= ringBytes || bytes > ringBytes ? aligned : align4Bytes(bytes)
      if (size > ringBytes) {
        const buffer = device.createBuffer({ size, usage })
        ringBuffers.push(buffer)
        return { buffer, offset: 0 }
      }
      if (ringOffset + size > ringBytes) {
        ringIndex++
        ringOffset = 0
      }
      const buffer = (ringBuffers[ringIndex] ??= device.createBuffer({ size: ringBytes, usage }))
      const offset = ringOffset
      ringOffset += size
      return { buffer, offset }
    },
    resetRing,
    discardRing,
    give,
    discard,
    trim,
    stats() {
      let idleCount = 0
      for (const list of idle.values()) idleCount += list.length
      return { ...counters, idle: idleCount, live: counters.liveBuffers + counters.liveTextures }
    },
    destroy() {
      if (destroyed) return
      trim(true)
      destroyed = true
      if (timer !== null) clearTimer(timer)
      timer = null
      discardRing()
    },
  }
}

const devicePools = new WeakMap<object, AtlasGpuPool>()
const jfaLayouts = new WeakMap<object, JfaPipelineLayouts>()

export function getDeviceGpuPool(device: CommonJfaDeviceLike): AtlasGpuPool {
  let pool = devicePools.get(device)
  if (!pool) devicePools.set(device, (pool = createGpuPool(device)))
  return pool
}

/** @internal Trims or destroys pooled GPU resources for a device (used in tests and cleanup). */
export function trimDeviceGpuPool(device: CommonJfaDeviceLike, all = true): void {
  devicePools.get(device)?.trim(all)
}

/** @internal Destroys a device's entire GPU resource pool including its uniform ring. */
export function destroyDeviceGpuPool(device: CommonJfaDeviceLike): void {
  const pool = devicePools.get(device)
  if (!pool) return
  pool.destroy()
  devicePools.delete(device)
}

/** @internal Returns current pool statistics for a device, if a pool exists. */
export function getGpuPoolStats(device: CommonJfaDeviceLike): AtlasGpuPoolStats | undefined {
  return devicePools.get(device)?.stats()
}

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

const jfaParamsI32 = new Int32Array(8)
const jfaParamsF32 = new Float32Array(jfaParamsI32.buffer)
const VIEW_SYM = Symbol('ultraTexView')
const viewOf = (texture: CommonTextureLike, desc?: { mipLevelCount: number }): unknown => {
  const holder = texture as unknown as { [VIEW_SYM]?: unknown }
  return (holder[VIEW_SYM] ??= texture.createView(desc))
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

export interface PreparedJfaUpload {
  readonly upload: CommonTextureLike
  readonly uploadView: unknown
  readonly strip: boolean
  readonly alongX: boolean
  readonly axisLen: number
  readonly tileSpan: number
  readonly dx: number
  readonly dy: number
  readonly ex: number
  readonly ey: number
}

function writeJfaUniforms(
  device: CommonJfaDeviceLike,
  width: number,
  height: number,
  pxRange: number,
  radius: number,
  paramBytes: 16 | 32,
  buffers: { COPY_DST: number; UNIFORM: number },
  pool: AtlasGpuPool,
  dx = 0,
  dy = 0,
  ex = width,
  ey = height,
): { buffer: unknown; offset: number; size: number } {
  const slot = pool.ringAlloc(paramBytes, buffers.UNIFORM | buffers.COPY_DST)
  jfaParamsI32[0] = width
  jfaParamsI32[1] = height
  jfaParamsI32[2] = radius
  jfaParamsF32[3] = 1 / pxRange
  jfaParamsI32[4] = dx
  jfaParamsI32[5] = dy
  jfaParamsI32[6] = ex
  jfaParamsI32[7] = ey
  device.queue.writeBuffer(
    slot.buffer,
    slot.offset,
    paramBytes === 32 ? jfaParamsI32 : jfaParamsI32.subarray(0, 4),
  )
  return { buffer: slot.buffer, offset: slot.offset, size: paramBytes }
}

function uploadSliceTexture(
  device: CommonJfaDeviceLike,
  canvas: HTMLCanvasElement,
  upload: CommonTextureLike,
  width: number,
  height: number,
  strip: boolean,
  dx: number,
  dy: number,
  ex: number,
  ey: number,
): void {
  const sx = Math.max(0, dx - 8)
  const sy = Math.max(0, dy - 8)
  const w = Math.min(width, ex + 8) - sx
  const h = Math.min(height, ey + 8) - sy
  // Coverage is the canvas's alpha, whatever colour drew it (text is mid grey). The canvas is
  // premultiplied, so white kept inside the drawn alpha makes its red equal that alpha, and a
  // premultiplied copy stores it in one channel: a quarter of an RGBA upload's bytes.
  const context = canvas.getContext('2d')!
  context.save()
  context.resetTransform()
  context.globalCompositeOperation = 'source-atop'
  context.fillStyle = '#fff'
  context.fillRect(sx, sy, w, h)
  context.restore()
  device.queue.copyExternalImageToTexture(
    { source: canvas, ...(strip ? { origin: [sx, sy] } : {}), flipY: false },
    { texture: upload, premultipliedAlpha: true },
    [w, h],
  )
}

/**
 * Allocates the upload texture and issues the full or first-strip `copyExternalImageToTexture`
 * ahead of pipeline await so GPU upload and shader compilation overlap.
 */
export function prepareJfaFirstUpload(
  device: CommonJfaDeviceLike,
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  mode: AtlasModeKind,
  workgroupDim: 8 | 16,
  transient: { destroy(): void }[],
  textures: { COPY_DST: number; TEXTURE_BINDING: number; RENDER_ATTACHMENT: number },
  pool: AtlasGpuPool,
  forceStrip = false,
): PreparedJfaUpload {
  const isTiled = mode === 'tiled12' || mode === 'tiled32'
  const strip = isTiled && (forceStrip || shouldUseTiledStrips(device, mode, width, height))
  const alongX = width > height
  const axisLen = alongX ? width : height
  const stripCount = width * height <= TILED_SINGLE_UPLOAD_MAX_TEXELS ? 1 : 4
  const tileSpan = strip
    ? Math.min(axisLen, Math.ceil(axisLen / (stripCount * workgroupDim)) * workgroupDim)
    : axisLen
  const upload = pool.uploadTexture(
    strip && alongX ? Math.min(width, tileSpan + 16) : width,
    strip && !alongX ? Math.min(height, tileSpan + 16) : height,
    'r8unorm',
    textures.TEXTURE_BINDING | textures.COPY_DST | textures.RENDER_ATTACHMENT,
  )
  transient.push(upload)
  const uploadView = viewOf(upload)
  const end = Math.min(axisLen, tileSpan)
  const ex = isTiled && alongX ? end : width
  const ey = isTiled && !alongX ? end : height
  uploadSliceTexture(device, canvas, upload, width, height, strip, 0, 0, ex, ey)
  return { upload, uploadView, strip, alongX, axisLen, tileSpan, dx: 0, dy: 0, ex, ey }
}

export function encodeJfaWork(
  device: CommonJfaDeviceLike,
  encoder: CommonCommandEncoderLike,
  pipelines: CommonJfaPipelines,
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  pxRange: number,
  radius: number,
  output: CommonTextureLike,
  transient: { destroy(): void }[],
  buffers: { COPY_DST: number; UNIFORM: number; STORAGE: number },
  textures: { COPY_DST: number; TEXTURE_BINDING: number; RENDER_ATTACHMENT: number },
  pool: AtlasGpuPool,
  prepared?: PreparedJfaUpload,
  forceStrip = false,
): CommonTextureLike {
  const { mode, workgroupDim, directStore, layouts } = pipelines
  const [first, second] = pipelines.passes as readonly [CommonPipelineLike, CommonPipelineLike?]
  const isSecond = pipelines.passes.length > 1
  let seed: CommonBufferLike | undefined
  let seedBytes = 0
  let paramsBinding: { buffer: unknown; offset: number; size: number } | undefined
  const allocSep = () => {
    seedBytes = width * height * SEED_BYTES_PER_TEXEL
    seed = pool.buffer(seedBytes, buffers.STORAGE)
    paramsBinding = writeJfaUniforms(device, width, height, pxRange, radius, 16, buffers, pool)
  }
  if (!prepared && isSecond) allocSep()
  let initial: PreparedJfaUpload
  try {
    initial =
      prepared ??
      prepareJfaFirstUpload(
        device,
        canvas,
        width,
        height,
        mode,
        workgroupDim,
        transient,
        textures,
        pool,
        forceStrip,
      )
  } finally {
    if (seed) transient.push(seed)
  }
  const { upload, uploadView, strip, alongX, axisLen, tileSpan } = initial
  const bind = (kind: JfaPassKind, pipeline: CommonPipelineLike, r0: unknown, r1?: unknown) => {
    const entries =
      r1 !== undefined
        ? [
            { binding: 0, resource: paramsBinding },
            { binding: 1, resource: r0 },
            { binding: 2, resource: r1 },
          ]
        : [
            { binding: 0, resource: paramsBinding },
            { binding: 1, resource: r0 },
          ]
    return device.createBindGroup({
      layout: layouts?.[`${kind}Group`] ?? pipeline.getBindGroupLayout(0),
      entries,
    })
  }

  const finalView = viewOf(output, { mipLevelCount: 1 })
  if (!second) {
    const bindKind: JfaPassKind = strip ? 'tiledStrip' : 'tiled'
    const paramBytes: 16 | 32 = strip ? 32 : 16
    for (let start = 0; start < axisLen; start += tileSpan) {
      const end = Math.min(axisLen, start + tileSpan)
      const dx = alongX ? start : 0
      const dy = alongX ? 0 : start
      const ex = alongX ? end : width
      const ey = alongX ? height : end
      const last = !strip || end >= axisLen
      const enc = last ? encoder : device.createCommandEncoder!()
      const pass = enc.beginComputePass()
      if (start > 0 || !paramsBinding) {
        paramsBinding = writeJfaUniforms(
          device,
          width,
          height,
          pxRange,
          radius,
          paramBytes,
          buffers,
          pool,
          dx,
          dy,
          ex,
          ey,
        )
      }
      if (start > 0) {
        uploadSliceTexture(device, canvas, upload, width, height, strip, dx, dy, ex, ey)
      }
      pass.setPipeline(first)
      pass.setBindGroup(0, bind(bindKind, first, uploadView, finalView))
      pass.dispatchWorkgroups(
        Math.ceil((ex - dx) / workgroupDim),
        Math.ceil((ey - dy) / workgroupDim),
      )
      pass.end()
      if (!last) device.queue.submit!([enc.finish!()])
    }
    return upload
  }

  if (!seed) {
    allocSep()
    transient.push(seed!)
  }
  const seedBinding = { buffer: seed, offset: 0, size: seedBytes }
  const groupsX = Math.ceil(width / workgroupDim)
  const groupsY = Math.ceil(height / workgroupDim)
  const flood = encoder.beginComputePass()
  flood.setPipeline(first)
  flood.setBindGroup(0, bind('sepHoriz', first, uploadView, seedBinding))
  flood.dispatchWorkgroups(Math.ceil(width / 64), mode === 'sep12' ? Math.ceil(height / 4) : height)
  if (directStore) {
    flood.setPipeline(second)
    flood.setBindGroup(0, bind('sepVertStore', second, seedBinding, finalView))
    flood.dispatchWorkgroups(groupsX, groupsY)
    flood.end()
  } else {
    flood.end()
    const resolve = encoder.beginRenderPass({
      colorAttachments: [{ view: finalView, loadOp: 'clear', storeOp: 'store' }],
    })
    resolve.setPipeline(second)
    resolve.setBindGroup(0, bind('resolve', second, seedBinding))
    resolve.draw(3)
    resolve.end()
  }
  return upload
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
