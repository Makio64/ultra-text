import { buildTier1JfaWgsl } from './jfaWgslCore.js'

export const MIN_WORKGROUP_DIMENSION = 8
export const CORE_WORKGROUP_DIMENSION = 16
export const SEED_BYTES_PER_TEXEL = 4
export const COMPUTE_STORAGE_BUFFERS = 1
export const FRAGMENT_STORAGE_BUFFERS = 1
export const TILED_DEFAULT_PX_RANGE = 12
export const TILED_MAX_PX_RANGE = 32
export const TILED_MAX_TEXELS = 450_000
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
  readonly queue: {
    writeBuffer(
      buffer: CommonBufferLike,
      offset: number,
      data: BufferSource | ArrayBufferView,
    ): void
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY: boolean },
      destination: { texture: CommonTextureLike; premultipliedAlpha: boolean },
      size: [number, number],
    ): void
  }
}

export interface JfaPipelineLayouts {
  readonly tiledGroup: unknown
  readonly tiledPipeline: unknown
  readonly sepHorizGroup: unknown
  readonly sepHorizPipeline: unknown
  readonly sepVertStoreGroup: unknown
  readonly sepVertStorePipeline: unknown
  readonly resolveGroup: unknown
  readonly resolvePipeline: unknown
}

export interface CommonJfaPipelines<
  P extends CommonPipelineLike = CommonPipelineLike,
  R extends CommonPipelineLike = CommonPipelineLike,
> {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly layouts?: JfaPipelineLayouts | null
  readonly sepHoriz: P | null
  readonly sepVertStore: P | null
  readonly sepHorizPx12?: P | null
  readonly sepVertPx12?: P | null
  readonly tiledStore: P | null
  readonly tiledStoreWide: P | null
  readonly resolve: R | null
}

export function storageBufferFits(
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
): boolean {
  if (!limits || width <= 0 || height <= 0) return true
  const bytes = width * height * SEED_BYTES_PER_TEXEL
  const storageStage = limits.maxStorageBuffersPerShaderStage
  if (storageStage !== undefined && storageStage < COMPUTE_STORAGE_BUFFERS) return false
  if (
    limits.maxStorageBufferBindingSize !== undefined &&
    bytes > limits.maxStorageBufferBindingSize
  ) {
    return false
  }
  if (limits.maxBufferSize !== undefined && bytes > limits.maxBufferSize) return false
  return true
}

export function prefersTiledJfa(directStore: boolean, pxRange?: number): boolean {
  return (
    directStore && (pxRange === undefined || (pxRange > 0 && pxRange <= TILED_DEFAULT_PX_RANGE))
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
      width * height > TILED_MAX_TEXELS &&
      storageBufferFits(limits, width, height)
    ) {
      return 'sep12'
    }
    return 'tiled12'
  }
  if (pxRange <= TILED_MAX_PX_RANGE && !storageBufferFits(limits, width, height)) {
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
  if (tiledOnly) {
    if (limits.maxBufferSize !== undefined && 16 > limits.maxBufferSize) {
      throw new RangeError(
        `${caller}: ${width}×${height} exceeds storage-buffer limits${cpuHint ? `${cpuHint} or lower maxAtlasSize` : ''}`,
      )
    }
    return
  }
  const bytes = width * height * SEED_BYTES_PER_TEXEL
  if (
    (limits.maxStorageBufferBindingSize !== undefined &&
      bytes > limits.maxStorageBufferBindingSize) ||
    (limits.maxBufferSize !== undefined && bytes > limits.maxBufferSize)
  ) {
    throw new RangeError(
      `${caller}: ${width}×${height} exceeds storage-buffer limits${cpuHint ? `${cpuHint} or lower maxAtlasSize` : ''}`,
    )
  }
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
  for (const filter of ERROR_FILTERS) push.call(device, filter)
  return {
    close() {
      return Promise.all(ERROR_FILTERS.map(() => pop.call(device))).then(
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

export function poolSizeClass(size: number, maxBufferSize = Infinity): number {
  const need = Math.max(256, Math.ceil(size / 4) * 4)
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
    if (id && typeof (id as { unref?: () => void }).unref === 'function') {
      ;(id as { unref: () => void }).unref()
    }
    timer = id
  }

  function discardRing(): void {
    for (const b of ringBuffers) b.destroy()
    ringBuffers = []
    ringIndex = 0
    ringOffset = 0
  }

  function resetRing(): void {
    ringIndex = 0
    ringOffset = 0
  }

  function give(resource: CommonBufferLike | CommonTextureLike | null | undefined): void {
    if (!resource) return
    const m = meta.get(resource)
    if (m) lend(m, -1)
    const list = m ? (idle.get(m.key) ?? []) : undefined
    if (
      !m ||
      !list ||
      destroyed ||
      list.length >= POOL_MAX_PER_CLASS ||
      counters.idleBytes + m.bytes > POOL_MAX_IDLE_BYTES
    ) {
      meta.delete(resource)
      resource.destroy()
      return
    }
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
      if (failed || !retain) {
        for (const resource of transient) discard(resource)
        if (activeBuilds === 0 && (failed || !warm)) discardRing()
        else resetRing()
      } else {
        for (const resource of transient) give(resource)
        resetRing()
      }
      arm()
    },
    buffer(size, usage) {
      const bufUsage = (globalThis as UsageGlobals).GPUBufferUsage
      const isStorage = bufUsage ? (usage & bufUsage.STORAGE) !== 0 : (usage & 128) !== 0
      const limit = isStorage ? Math.min(maxBuf, maxStorageBuf) : maxBuf
      const bytes =
        warm || builds === 0 ? poolSizeClass(size, limit) : Math.max(256, Math.ceil(size / 4) * 4)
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
      return lendOut(`t|${format}|${usage}|${w}|${h}`, w * h * 4, 'Textures', () =>
        device.createTexture({ size: [w, h], format, usage }),
      )
    },
    ringAlloc(bytes, usage) {
      const aligned = Math.ceil(bytes / align) * align
      const size = aligned <= ringBytes || bytes > ringBytes ? aligned : Math.ceil(bytes / 4) * 4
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
  const createBgl = device.createBindGroupLayout.bind(device)
  const createPl = device.createPipelineLayout.bind(device)
  const COMPUTE = 4
  const FRAGMENT = 2
  const uniform = (visibility: number) => ({
    binding: 0,
    visibility,
    buffer: { type: 'uniform', minBindingSize: 16 },
  })
  let tiledGroup: unknown
  let tiledPipeline: unknown
  let sepHorizGroup: unknown
  let sepHorizPipeline: unknown
  let sepVertStoreGroup: unknown
  let sepVertStorePipeline: unknown
  let resolveGroup: unknown
  let resolvePipeline: unknown

  const built: JfaPipelineLayouts = {
    get tiledGroup() {
      return (tiledGroup ??= createBgl({
        entries: [
          uniform(COMPUTE),
          {
            binding: 1,
            visibility: COMPUTE,
            texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
          },
          {
            binding: 2,
            visibility: COMPUTE,
            storageTexture: { format: 'r8unorm', access: 'write-only', viewDimension: '2d' },
          },
        ],
      }))
    },
    get tiledPipeline() {
      return (tiledPipeline ??= createPl({ bindGroupLayouts: [built.tiledGroup] }))
    },
    get sepHorizGroup() {
      return (sepHorizGroup ??= createBgl({
        entries: [
          uniform(COMPUTE),
          {
            binding: 1,
            visibility: COMPUTE,
            texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
          },
          { binding: 2, visibility: COMPUTE, buffer: { type: 'storage' } },
        ],
      }))
    },
    get sepHorizPipeline() {
      return (sepHorizPipeline ??= createPl({ bindGroupLayouts: [built.sepHorizGroup] }))
    },
    get sepVertStoreGroup() {
      return (sepVertStoreGroup ??= createBgl({
        entries: [
          uniform(COMPUTE),
          { binding: 1, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
          {
            binding: 2,
            visibility: COMPUTE,
            storageTexture: { format: 'r8unorm', access: 'write-only', viewDimension: '2d' },
          },
        ],
      }))
    },
    get sepVertStorePipeline() {
      return (sepVertStorePipeline ??= createPl({ bindGroupLayouts: [built.sepVertStoreGroup] }))
    },
    get resolveGroup() {
      return (resolveGroup ??= createBgl({
        entries: [
          uniform(FRAGMENT),
          { binding: 1, visibility: FRAGMENT, buffer: { type: 'read-only-storage' } },
        ],
      }))
    },
    get resolvePipeline() {
      return (resolvePipeline ??= createPl({ bindGroupLayouts: [built.resolveGroup] }))
    },
  }
  jfaLayouts.set(device, built)
  return built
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
  pool: AtlasGpuPool = getDeviceGpuPool(device),
): CommonTextureLike {
  const upload = pool.uploadTexture(
    width,
    height,
    'rgba8unorm',
    textures.TEXTURE_BINDING | textures.COPY_DST | textures.RENDER_ATTACHMENT,
  )
  transient.push(upload)
  const useSep12 =
    pipelines.directStore &&
    radius <= 7 &&
    Boolean(pipelines.sepHorizPx12) &&
    Boolean(pipelines.sepVertPx12 ?? pipelines.sepVertStore)
  const tiledStore =
    !useSep12 && pipelines.directStore && radius <= 17
      ? ((radius <= 7 ? pipelines.tiledStore : null) ?? pipelines.tiledStoreWide)
      : null
  const seedBytes = width * height * SEED_BYTES_PER_TEXEL
  const seed = tiledStore ? null : pool.buffer(seedBytes, buffers.STORAGE)
  if (seed) transient.push(seed)
  const paramsSlot = pool.ringAlloc(16, buffers.UNIFORM | buffers.COPY_DST)
  const values = new Int32Array(4)
  values.set([width, height, radius])
  new Float32Array(values.buffer, 12, 1)[0] = 1 / pxRange
  device.queue.writeBuffer(paramsSlot.buffer, paramsSlot.offset, values)
  device.queue.copyExternalImageToTexture(
    { source: canvas, flipY: false },
    { texture: upload, premultipliedAlpha: false },
    [width, height],
  )
  const uploadView = upload.createView()
  const paramsBinding = { buffer: paramsSlot.buffer, offset: paramsSlot.offset, size: 16 }
  const layouts = pipelines.layouts ?? null

  const groupsX = Math.ceil(width / pipelines.workgroupDim)
  const groupsY = Math.ceil(height / pipelines.workgroupDim)
  const flood = encoder.beginComputePass()

  if (tiledStore) {
    const finalView = output.createView({ mipLevelCount: 1 })
    flood.setPipeline(tiledStore)
    flood.setBindGroup(
      0,
      device.createBindGroup({
        layout: layouts ? layouts.tiledGroup : tiledStore.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: paramsBinding },
          { binding: 1, resource: uploadView },
          { binding: 2, resource: finalView },
        ],
      }),
    )
    flood.dispatchWorkgroups(groupsX, groupsY)
    flood.end()
    return upload
  }

  const sepHoriz = (useSep12 ? pipelines.sepHorizPx12 : pipelines.sepHoriz)!
  flood.setPipeline(sepHoriz)
  flood.setBindGroup(
    0,
    device.createBindGroup({
      layout: layouts ? layouts.sepHorizGroup : sepHoriz.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: paramsBinding },
        { binding: 1, resource: uploadView },
        { binding: 2, resource: { buffer: seed!, offset: 0, size: seedBytes } },
      ],
    }),
  )
  flood.dispatchWorkgroups(Math.ceil(width / 64), useSep12 ? Math.ceil(height / 4) : height)
  const sepVert = useSep12
    ? (pipelines.sepVertPx12 ?? pipelines.sepVertStore)
    : pipelines.sepVertStore
  if (pipelines.directStore && sepVert) {
    const finalView = output.createView({ mipLevelCount: 1 })
    flood.setPipeline(sepVert)
    flood.setBindGroup(
      0,
      device.createBindGroup({
        layout: layouts ? layouts.sepVertStoreGroup : sepVert.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: paramsBinding },
          { binding: 1, resource: { buffer: seed!, offset: 0, size: seedBytes } },
          { binding: 2, resource: finalView },
        ],
      }),
    )
    flood.dispatchWorkgroups(groupsX, groupsY)
    flood.end()
  } else {
    flood.end()
    const resolve = encoder.beginRenderPass({
      colorAttachments: [
        { view: output.createView({ mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' },
      ],
    })
    resolve.setPipeline(pipelines.resolve!)
    resolve.setBindGroup(
      0,
      device.createBindGroup({
        layout: layouts ? layouts.resolveGroup : pipelines.resolve!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: paramsBinding },
          { binding: 1, resource: { buffer: seed!, offset: 0, size: seedBytes } },
        ],
      }),
    )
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

export function registerDeferredColorBleed(data: Uint8Array, entry: DeferredColorBleed): void {
  colorBleedState().bleeds.set(data, entry)
}

export function peekDeferredColorBleed(data: Uint8Array): DeferredColorBleed | undefined {
  return colorBleedState().bleeds.get(data)
}

export function takeDeferredColorBleed(data: Uint8Array): DeferredColorBleed | undefined {
  const { bleeds } = colorBleedState()
  const entry = bleeds.get(data)
  if (entry) bleeds.delete(data)
  return entry
}

export function flushDeferredColorBleed(data: Uint8Array): void {
  takeDeferredColorBleed(data)?.applyCpu()
}

export function putReadyGpuColorTexture(data: Uint8Array, texture: CommonTextureLike): void {
  colorBleedState().ready.set(data, texture)
}

export function takeReadyGpuColorTexture(data: Uint8Array): CommonTextureLike | undefined {
  const { ready } = colorBleedState()
  const tex = ready.get(data)
  if (tex) ready.delete(data)
  return tex
}

export interface ColorBleedDeviceLike extends CommonJfaDeviceLike {
  createShaderModule(descriptor: { label?: string; code: string }): unknown
  createComputePipeline(descriptor: {
    layout: unknown
    compute: { module: unknown; entryPoint: string }
  }): CommonPipelineLike
  createRenderPipeline(descriptor: {
    layout: unknown
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }): CommonPipelineLike
  createCommandEncoder(): CommonCommandEncoderLike & { finish(): unknown }
  readonly queue: CommonJfaDeviceLike['queue'] & {
    writeTexture(
      destination: { texture: CommonTextureLike; mipLevel?: number },
      data: BufferSource | ArrayBufferView,
      dataLayout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
      size: [number, number],
    ): void
    submit(commandBuffers: unknown[]): void
  }
}

export interface JfaDeviceFull extends CommonJfaDeviceLike {
  createShaderModule(descriptor: { label?: string; code: string }): unknown
  createComputePipeline(descriptor: {
    layout: unknown
    compute: { module: unknown; entryPoint: string }
  }): CommonPipelineLike
  createRenderPipeline(descriptor: {
    layout: unknown
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }): CommonPipelineLike
}

export interface JfaDeviceCache<
  P extends CommonPipelineLike = CommonPipelineLike,
  R extends CommonPipelineLike = CommonPipelineLike,
> {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly includeWideTiled: boolean
  readonly layouts: JfaPipelineLayouts | null
  readonly module: unknown
  sep12?: { readonly sepHorizPx12: P; readonly sepVertPx12: P }
  sep12Promise?: Promise<CommonJfaPipelines<P, R>> | undefined
  tiledStore?: P
  tiledPromise?: Promise<CommonJfaPipelines<P, R>> | undefined
  tiledWide?: P
  tiledWidePromise?: Promise<CommonJfaPipelines<P, R>> | undefined
  multi?: { readonly sepHoriz: P; readonly sepVertStore: P | null; readonly resolve: R | null }
  multiPromise?: Promise<CommonJfaPipelines<P, R>> | undefined
}

const jfaDeviceCaches = new WeakMap<object, JfaDeviceCache>()

export function asAtlasPipelines<P extends CommonPipelineLike, R extends CommonPipelineLike>(
  workgroupDim: 8 | 16,
  directStore: boolean,
  layouts: JfaPipelineLayouts | null,
  tiledStore: P | null,
  tiledStoreWide: P | null,
  multi?: { readonly sepHoriz: P; readonly sepVertStore: P | null; readonly resolve: R | null },
  sep12?: { readonly sepHorizPx12: P; readonly sepVertPx12: P },
): CommonJfaPipelines<P, R> {
  return {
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
  }
}

export function getJfaDeviceEntry<
  P extends CommonPipelineLike = CommonPipelineLike,
  R extends CommonPipelineLike = CommonPipelineLike,
>(device: object): JfaDeviceCache<P, R> | undefined {
  return jfaDeviceCaches.get(device) as JfaDeviceCache<P, R> | undefined
}

export function deleteJfaDeviceCache(device: object): void {
  jfaDeviceCaches.delete(device)
}

export function getCachedJfaPipelines<P extends CommonPipelineLike, R extends CommonPipelineLike>(
  device: object,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
): CommonJfaPipelines<P, R> | undefined {
  const cache = getJfaDeviceEntry<P, R>(device)
  if (cache?.workgroupDim !== workgroupDim || cache.directStore !== directStore) return undefined
  if (mode === 'sep12') {
    return cache.sep12
      ? asAtlasPipelines(
          workgroupDim,
          directStore,
          cache.layouts,
          null,
          null,
          undefined,
          cache.sep12,
        )
      : undefined
  }
  if (mode === 'tiled12') {
    return cache.tiledStore
      ? asAtlasPipelines<P, R>(workgroupDim, directStore, cache.layouts, cache.tiledStore, null)
      : undefined
  }
  if (mode === 'tiled32') {
    return cache.tiledWide
      ? asAtlasPipelines<P, R>(workgroupDim, directStore, cache.layouts, null, cache.tiledWide)
      : undefined
  }
  return cache.multi
    ? asAtlasPipelines(workgroupDim, directStore, cache.layouts, null, null, cache.multi)
    : undefined
}

export function getOrCreateJfaDeviceCache<
  P extends CommonPipelineLike = CommonPipelineLike,
  R extends CommonPipelineLike = CommonPipelineLike,
>(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  needWideTiled = false,
  buildFallback?: (
    workgroupSize: 8 | 16,
    directStore: boolean,
    includeTiled?: boolean,
    includeWideTiled?: boolean,
  ) => string,
): JfaDeviceCache<P, R> {
  const existing = getJfaDeviceEntry<P, R>(device)
  if (
    existing?.workgroupDim === workgroupDim &&
    existing.directStore === directStore &&
    (!needWideTiled || existing.includeWideTiled)
  ) {
    return existing
  }
  const includeWideTiled = needWideTiled || !storageBufferFits(device.limits, 4096, 4096)
  const code =
    directStore && !includeWideTiled
      ? buildTier1JfaWgsl(workgroupDim, true)
      : buildFallback!(workgroupDim, directStore, true, includeWideTiled)
  const cache: JfaDeviceCache<P, R> = {
    workgroupDim,
    directStore,
    includeWideTiled,
    layouts: getJfaLayouts(device),
    module: device.createShaderModule({ label: 'ultra-text atlas', code }),
  }
  jfaDeviceCaches.set(device, cache)
  return cache
}

export function getSyncJfaPipelines<
  P extends CommonPipelineLike = CommonPipelineLike,
  R extends CommonPipelineLike = CommonPipelineLike,
>(
  device: JfaDeviceFull,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  buildFallback?: (
    workgroupSize: 8 | 16,
    directStore: boolean,
    includeTiled?: boolean,
    includeWideTiled?: boolean,
  ) => string,
): CommonJfaPipelines<P, R> {
  const cached = getCachedJfaPipelines<P, R>(device, workgroupDim, directStore, mode)
  if (cached) return cached
  const cache = getOrCreateJfaDeviceCache<P, R>(
    device,
    workgroupDim,
    directStore,
    mode === 'tiled32',
    buildFallback,
  )
  const { layouts, module } = cache
  const compute = (entryPoint: string, layout: unknown) =>
    device.createComputePipeline({ layout, compute: { module, entryPoint } }) as P

  if (mode === 'sep12') {
    const sep12 = (cache.sep12 = {
      sepHorizPx12: compute('sepHorizPx12', layouts ? layouts.sepHorizPipeline : 'auto'),
      sepVertPx12: compute('sepVertPx12', layouts ? layouts.sepVertStorePipeline : 'auto'),
    })
    return asAtlasPipelines(workgroupDim, directStore, layouts, null, null, undefined, sep12)
  }
  if (mode === 'tiled12' || mode === 'tiled32') {
    const isWide = mode === 'tiled32'
    const entryPoint = isWide ? 'tiledStoreWideMain' : 'tiledStoreMain'
    const pipe = compute(entryPoint, layouts ? layouts.tiledPipeline : 'auto')
    if (isWide) cache.tiledWide = pipe
    else cache.tiledStore = pipe
    return asAtlasPipelines(
      workgroupDim,
      directStore,
      layouts,
      isWide ? null : pipe,
      isWide ? pipe : null,
    )
  }
  const horizLayout = layouts ? layouts.sepHorizPipeline : 'auto'
  const vertLayout = directStore && layouts ? layouts.sepVertStorePipeline : 'auto'
  const multi = (cache.multi = {
    sepHoriz: compute('sepHorizMain', horizLayout),
    sepVertStore: directStore ? compute('sepVertStoreMain', vertLayout) : null,
    resolve: directStore
      ? null
      : (device.createRenderPipeline({
          layout: layouts ? layouts.resolvePipeline : 'auto',
          vertex: { module, entryPoint: 'fullscreenVert' },
          fragment: { module, entryPoint: 'resolveFrag', targets: [{ format: 'r8unorm' }] },
        }) as R),
  })
  return asAtlasPipelines(workgroupDim, directStore, layouts, null, null, multi)
}
