// Shared upload pool and dispatch loop for Three.js and vanilla WebGPU atlases.
import {
  TILED_SINGLE_UPLOAD_MAX_TEXELS,
  seedRing,
  shouldUseTiledStrips,
  type AtlasModeKind,
  type CommonBufferLike,
  type CommonCommandEncoderLike,
  type CommonJfaDeviceLike,
  type CommonJfaPipelines,
  type CommonPipelineLike,
  type CommonTextureLike,
  type JfaPassKind,
  type UsageGlobals,
} from './gpuCommon.js'

const POOL_MAX_PER_CLASS = 2
const POOL_MAX_IDLE_BYTES = 16 * 1024 * 1024
/**
 * Larger scratch is made to size and destroyed with its build. Making it again costs little next
 * to an atlas of that size, and a phone closes pages that hold on to such amounts.
 */
export const POOL_MAX_KEPT_BYTES = 1024 * 1024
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
  let oversizedRing: CommonBufferLike[] = []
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
    for (const b of oversizedRing) b.destroy()
    ringBuffers = []
    oversizedRing = []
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
      m.bytes > POOL_MAX_KEPT_BYTES ||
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
        (warm || builds === 0) && size <= POOL_MAX_KEPT_BYTES
          ? poolSizeClass(size, limit)
          : Math.max(256, align4Bytes(size))
      return lendOut(`b|${usage}|${bytes}`, bytes, 'Buffers', () =>
        device.createBuffer({ size: bytes, usage }),
      )
    },
    uploadTexture(width, height, format, usage) {
      const bpp = format === 'r8unorm' ? 1 : 4
      const round = (warm || builds === 0) && width * height * bpp <= POOL_MAX_KEPT_BYTES
      const w = round
        ? Math.min(maxDim, Math.ceil(width / POOL_STAGING_ROUND) * POOL_STAGING_ROUND)
        : Math.min(maxDim, width)
      const h = round
        ? Math.min(maxDim, Math.ceil(height / POOL_STAGING_ROUND) * POOL_STAGING_ROUND)
        : Math.min(maxDim, height)
      return lendOut(`t|${format}|${usage}|${w}|${h}`, w * h * bpp, 'Textures', () =>
        device.createTexture({ size: [w, h], format, usage }),
      )
    },
    ringAlloc(bytes, usage) {
      const aligned = Math.ceil(bytes / align) * align
      const size = aligned <= ringBytes || bytes > ringBytes ? aligned : align4Bytes(bytes)
      if (size > ringBytes) {
        const buffer = device.createBuffer({ size, usage })
        oversizedRing.push(buffer)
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

const jfaParamsI32 = new Int32Array(8)
const jfaShortParams = jfaParamsI32.subarray(0, 4)
const jfaParamsF32 = new Float32Array(jfaParamsI32.buffer)
const VIEW_SYM = Symbol('ultraTexView')
const viewOf = (texture: CommonTextureLike, desc?: { mipLevelCount: number }): unknown => {
  const holder = texture as unknown as { [VIEW_SYM]?: unknown }
  return (holder[VIEW_SYM] ??= texture.createView(desc))
}

export interface PreparedJfaUpload {
  readonly upload: CommonTextureLike
  readonly uploadView: unknown
  readonly strip: boolean
  readonly alongX: boolean
  readonly axisLen: number
  readonly tileSpan: number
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
    paramBytes === 32 ? jfaParamsI32 : jfaShortParams,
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
  const strip =
    mode === 'tiled12' && (forceStrip || shouldUseTiledStrips(device, mode, width, height))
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
  const ex = alongX ? tileSpan : width
  const ey = alongX ? height : tileSpan
  uploadSliceTexture(device, canvas, upload, width, height, strip, 0, 0, ex, ey)
  return { upload, uploadView, strip, alongX, axisLen, tileSpan }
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
  let seed: CommonBufferLike | undefined
  const ring = second && seedRing(width, height, radius)
  let paramsBinding: { buffer: unknown; offset: number; size: number } | undefined
  let initial: PreparedJfaUpload
  try {
    if (ring) seed = pool.buffer(ring.bytes, buffers.STORAGE)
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
      layout: layouts?.group(kind) ?? pipeline.getBindGroupLayout(0),
      entries,
    })
  }

  const finalView = viewOf(output, { mipLevelCount: 1 })
  if (!second || !ring) {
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

  const seedBinding = { buffer: seed, offset: 0, size: ring.bytes }
  const rowsPerGroup = mode === 'sep12' ? 4 : 1
  const flood = directStore ? encoder.beginComputePass() : undefined
  for (let top = 0, seeded = 0; top < height; top += ring.band) {
    const bottom = Math.min(height, top + ring.band)
    // The second pass reads `radius` rows past the band; the rows before it are still in the ring.
    const seedEnd = Math.min(height, Math.ceil((bottom + radius) / rowsPerGroup) * rowsPerGroup)
    paramsBinding = writeJfaUniforms(
      device,
      width,
      height,
      pxRange,
      radius,
      32,
      buffers,
      pool,
      seeded,
      top,
      ring.mask,
    )
    // The rows of a short last band can all be in the ring already.
    if (seedEnd > seeded) {
      const horiz = flood ?? encoder.beginComputePass()
      horiz.setPipeline(first)
      horiz.setBindGroup(0, bind('sepHoriz', first, uploadView, seedBinding))
      horiz.dispatchWorkgroups(Math.ceil(width / 64), Math.ceil((seedEnd - seeded) / rowsPerGroup))
      if (!flood) horiz.end()
      seeded = seedEnd
    }
    if (flood) {
      flood.setPipeline(second)
      flood.setBindGroup(0, bind('sepVertStore', second, seedBinding, finalView))
      flood.dispatchWorkgroups(
        Math.ceil(width / workgroupDim),
        Math.ceil((bottom - top) / workgroupDim),
      )
      continue
    }
    const resolve = encoder.beginRenderPass({
      colorAttachments: [{ view: finalView, loadOp: top ? 'load' : 'clear', storeOp: 'store' }],
    })
    resolve.setPipeline(second)
    resolve.setBindGroup(0, bind('resolve', second, seedBinding))
    if (ring.band < height) resolve.setScissorRect?.(0, top, width, bottom - top)
    resolve.draw(3)
    resolve.end()
  }
  flood?.end()
  return upload
}
