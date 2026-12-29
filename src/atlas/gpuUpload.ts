// Shared upload pool and dispatch loop for Three.js and vanilla WebGPU atlases.
import type { RasterAtlas } from '../types.js'
import {
  TILED_SINGLE_UPLOAD_MAX_TEXELS,
  edtRadius,
  seedRing,
  type BuiltJfaPasses,
  type CommonBufferLike,
  type CommonCommandEncoderLike,
  type CommonJfaDeviceLike,
  type CommonPipelineLike,
  type CommonTextureLike,
  type JfaDeviceCache,
  type JfaPassKind,
  type JfaPassesKey,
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

export function poolSizeClass(size: number): number {
  const b = 2 ** Math.ceil(Math.log2(Math.max(256, align4Bytes(size))))
  if (b < 512 * 1024) return b
  return size <= (b * 11) / 16 ? (b * 11) / 16 : size <= (b * 3) / 4 ? (b * 3) / 4 : b
}

type PoolResource = CommonBufferLike | CommonTextureLike

export interface AtlasGpuPoolStats {
  /** Buffers and textures lent out. */
  readonly live: number
  /** Those kept for a later build, and their bytes. */
  readonly idle: number
  readonly idleBytes: number
}

export interface AtlasGpuPool {
  beginBuild(): boolean
  endBuild(transient: readonly { destroy(): void }[], retain: boolean, failed?: boolean): void
  buffer(size: number, usage: number): CommonBufferLike
  uploadTexture(width: number, height: number, format: string, usage: number): CommonTextureLike
  /** Room for one uniform struct, far smaller than the ring. */
  ringAlloc(bytes: number, usage: number): { buffer: CommonBufferLike; offset: number }
  resetRing(): void
  discardRing(): void
  give(resource: PoolResource | null | undefined): void
  discard(resource: PoolResource | null | undefined): void
  trim(all?: boolean): void
  stats(): AtlasGpuPoolStats
  destroy(): void
}

export function createGpuPool(device: CommonJfaDeviceLike): AtlasGpuPool {
  const now = (): number => performance.now()
  const maxDim = device.limits?.maxTextureDimension2D ?? Infinity
  const ringBytes = Math.min(POOL_RING_BYTES, device.limits?.maxBufferSize ?? Infinity)
  const align = Math.max(256, device.limits?.minUniformBufferOffsetAlignment ?? 256)

  const idle = new Map<string, { readonly resource: PoolResource; readonly time: number }[]>()
  const meta = new WeakMap<object, { readonly key: string; readonly bytes: number }>()
  let live = 0
  let idleBytes = 0
  let ring: CommonBufferLike[] = []
  let ringIndex = 0
  let ringOffset = 0
  let timer: ReturnType<typeof setTimeout> | null = null
  let destroyed = false
  let builds = 0
  let activeBuilds = 0
  let warm = false
  let lastBuildTime = now()

  const lendOut = <T extends PoolResource>(key: string, bytes: number, make: () => T): T => {
    const item = idle.get(key)?.pop()
    const resource = item ? (item.resource as T) : make()
    if (item) idleBytes -= bytes
    else meta.set(resource, { key, bytes })
    live++
    return resource
  }

  /** Scratch of a warm pool is rounded up to a common size, so that the next build finds it. */
  const rounds = (bytes: number): boolean => (warm || builds === 0) && bytes <= POOL_MAX_KEPT_BYTES

  const arm = (): void => {
    if (timer !== null || destroyed || (!idleBytes && !warm && builds === 0)) return
    timer = setTimeout(() => {
      timer = null
      trim(false)
    }, POOL_IDLE_TRIM_MS)
    ;(timer as { unref?: () => void }).unref?.()
  }

  function discardRing(): void {
    for (const buffer of ring) buffer.destroy()
    ring = []
    resetRing()
  }

  function resetRing(): void {
    ringIndex = ringOffset = 0
  }

  function give(resource: PoolResource | null | undefined): void {
    const m = resource && meta.get(resource)
    const list = m && (idle.get(m.key) ?? [])
    if (
      !list ||
      destroyed ||
      m.bytes > POOL_MAX_KEPT_BYTES ||
      list.length >= POOL_MAX_PER_CLASS ||
      idleBytes + m.bytes > POOL_MAX_IDLE_BYTES
    ) {
      discard(resource)
      return
    }
    live--
    idleBytes += m.bytes
    list.push({ resource, time: now() })
    idle.set(m.key, list)
    arm()
  }

  function discard(resource: PoolResource | null | undefined): void {
    if (!resource) return
    if (meta.delete(resource)) live--
    resource.destroy()
  }

  function trim(all = true): void {
    const t = now()
    const isOld = (time: number): boolean => all || t - time >= POOL_IDLE_TRIM_MS
    for (const [key, list] of idle) {
      const keep = list.filter(({ resource, time }) => {
        if (!isOld(time)) return true
        idleBytes -= meta.get(resource)!.bytes
        resource.destroy()
        return false
      })
      if (keep.length) idle.set(key, keep)
      else idle.delete(key)
    }
    if (!live && !idleBytes && isOld(lastBuildTime)) {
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
      warm ||= builds > 0 || idleBytes > 0
      builds++
      return warm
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
      const bytes = rounds(size) ? poolSizeClass(size) : Math.max(256, align4Bytes(size))
      return lendOut(`b|${usage}|${bytes}`, bytes, () =>
        device.createBuffer({ size: bytes, usage }),
      )
    },
    uploadTexture(width, height, format, usage) {
      const texel = format === 'r8unorm' ? 1 : 4
      const step = rounds(width * height * texel) ? POOL_STAGING_ROUND : 1
      const side = (length: number): number => Math.min(maxDim, Math.ceil(length / step) * step)
      const w = side(width)
      const h = side(height)
      return lendOut(`t|${format}|${usage}|${w}|${h}`, w * h * texel, () =>
        device.createTexture({ size: [w, h], format, usage }),
      )
    },
    ringAlloc(bytes, usage) {
      if (ringOffset && ringOffset + bytes > ringBytes) {
        ringIndex++
        ringOffset = 0
      }
      const buffer = (ring[ringIndex] ??= device.createBuffer({
        size: Math.max(ringBytes, bytes),
        usage,
      }))
      const offset = ringOffset
      ringOffset = Math.ceil((offset + bytes) / align) * align
      return { buffer, offset }
    },
    resetRing,
    discardRing,
    give,
    discard,
    trim,
    stats() {
      return { live, idle: [...idle.values()].flat().length, idleBytes }
    },
    destroy() {
      if (destroyed) return
      trim(true)
      destroyed = true
      if (timer !== null) clearTimeout(timer)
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
  /** Texels of the longer side that one upload covers. */
  readonly tileSpan: number
}

type JfaRaster = Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>

function uploadSliceTexture(
  device: CommonJfaDeviceLike,
  { canvas, width, height }: JfaRaster,
  upload: CommonTextureLike,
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
  raster: JfaRaster,
  { workgroupDim }: JfaDeviceCache,
  key: JfaPassesKey,
  transient: { destroy(): void }[],
  textures: { COPY_DST: number; TEXTURE_BINDING: number; RENDER_ATTACHMENT: number },
  pool: AtlasGpuPool,
): PreparedJfaUpload {
  const { width, height } = raster
  const strip = key === 'tiledStrip'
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
  const ex = alongX ? tileSpan : width
  const ey = alongX ? height : tileSpan
  uploadSliceTexture(device, raster, upload, strip, 0, 0, ex, ey)
  return { upload, tileSpan }
}

/** Encodes the passes of `key` over the raster into level 0 of `output`. */
export function encodeJfaWork(
  device: CommonJfaDeviceLike,
  encoder: CommonCommandEncoderLike,
  raster: JfaRaster,
  cache: JfaDeviceCache,
  key: JfaPassesKey,
  passes: BuiltJfaPasses,
  output: CommonTextureLike,
  transient: { destroy(): void }[],
  buffers: { COPY_DST: number; UNIFORM: number; STORAGE: number },
  textures: { COPY_DST: number; TEXTURE_BINDING: number; RENDER_ATTACHMENT: number },
  pool: AtlasGpuPool,
  prepared?: PreparedJfaUpload,
): void {
  const { width, height, pxRange } = raster
  const { workgroupDim, directStore } = cache
  const radius = edtRadius(pxRange)
  const strip = key === 'tiledStrip'
  const [first, second] = passes as readonly [CommonPipelineLike, CommonPipelineLike?]
  const { upload, tileSpan } =
    prepared ?? prepareJfaFirstUpload(device, raster, cache, key, transient, textures, pool)
  const uploadView = viewOf(upload)
  const ring = second && seedRing(width, height, radius)
  const seed = ring && pool.buffer(ring.bytes, buffers.STORAGE)
  if (seed) transient.push(seed)
  let paramsBinding: { buffer: unknown; offset: number; size: number } | undefined
  const writeUniforms = (bytes: 16 | 32, dx = 0, dy = 0, ex = width, ey = height): void => {
    const { buffer, offset } = pool.ringAlloc(bytes, buffers.UNIFORM | buffers.COPY_DST)
    jfaParamsI32.set([width, height, radius, 0, dx, dy, ex, ey])
    jfaParamsF32[3] = 1 / pxRange
    device.queue.writeBuffer(buffer, offset, bytes === 32 ? jfaParamsI32 : jfaShortParams)
    paramsBinding = { buffer, offset, size: bytes }
  }
  const bind = (kind: JfaPassKind, pipeline: CommonPipelineLike, ...resources: unknown[]) =>
    device.createBindGroup({
      layout: cache.group(kind) ?? pipeline.getBindGroupLayout(0),
      entries: [paramsBinding, ...resources].map((resource, binding) => ({ binding, resource })),
    })

  const finalView = viewOf(output, { mipLevelCount: 1 })
  if (!second || !ring) {
    const alongX = width > height
    const axisLen = alongX ? width : height
    for (let start = 0; start < axisLen; start += tileSpan) {
      const end = Math.min(axisLen, start + tileSpan)
      const dx = alongX ? start : 0
      const dy = alongX ? 0 : start
      const ex = alongX ? end : width
      const ey = alongX ? height : end
      const last = !strip || end >= axisLen
      const enc = last ? encoder : device.createCommandEncoder!()
      const pass = enc.beginComputePass()
      writeUniforms(strip ? 32 : 16, dx, dy, ex, ey)
      if (start > 0) {
        uploadSliceTexture(device, raster, upload, strip, dx, dy, ex, ey)
      }
      pass.setPipeline(first)
      pass.setBindGroup(0, bind(strip ? 'tiledStrip' : 'tiled', first, uploadView, finalView))
      pass.dispatchWorkgroups(
        Math.ceil((ex - dx) / workgroupDim),
        Math.ceil((ey - dy) / workgroupDim),
      )
      pass.end()
      if (!last) device.queue.submit!([enc.finish!()])
    }
    return
  }

  const seedBinding = { buffer: seed, offset: 0, size: ring.bytes }
  const rowsPerGroup = key === 'sep12' ? 4 : 1
  const flood = directStore ? encoder.beginComputePass() : undefined
  for (let top = 0, seeded = 0; top < height; top += ring.band) {
    const bottom = Math.min(height, top + ring.band)
    // The second pass reads `radius` rows past the band; the rows before it are still in the ring.
    const seedEnd = Math.min(height, Math.ceil((bottom + radius) / rowsPerGroup) * rowsPerGroup)
    writeUniforms(32, seeded, top, ring.mask)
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
}
