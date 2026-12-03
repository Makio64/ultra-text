import {
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  WebGPUBackend,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu'

import type { BuildSdfAtlasOptions, RasterAtlas, SdfAtlas } from '../types.js'
import {
  checkCommonAtlasLimits,
  deleteJfaDeviceCache,
  edtRadius,
  encodeJfaWork,
  getDeviceGpuPool,
  getJfaDeviceCache,
  getSyncJfaPipelines,
  loadJfaWgsl,
  openErrorScopes,
  peekDeferredColorBleed,
  prepareJfaDevicePasses,
  putReadyGpuColorTexture,
  selectAtlasMode,
  selectWorkgroupDimension,
  startAsyncJfaPipelines,
  supportsAsyncAtlasPipelines,
  supportsDirectStore as hasDirectStoreFeature,
  takeDeferredColorBleed,
  takeReadyGpuColorTexture,
  type AtlasDeviceLimitsLike,
  type AtlasErrorFilter,
  type AtlasModeKind,
  type CommonTextureLike,
  type DeferredColorBleed,
  type JfaDeviceCache,
  type UsageGlobals,
} from './gpuCommon.js'
import type { ShapeRows } from './rasterize.js'
import { mipCount } from './vanillaGpuHelpers.js'

type AtlasDeviceLimits = AtlasDeviceLimitsLike & {
  readonly maxStorageBufferBindingSize: number
  readonly maxBufferSize: number
}

/** @internal The WebGPU texture calls the atlas makes (no `@webgpu/types` needed). */
export interface AtlasGpuTexture {
  readonly mipLevelCount: number
  createView(descriptor?: { baseMipLevel?: number; mipLevelCount?: number }): unknown
  destroy(): void
}

interface AtlasGpuBuffer {
  destroy(): void
}

interface AtlasPipeline {
  getBindGroupLayout(index: number): unknown
}

interface AtlasPass {
  setPipeline(pipeline: AtlasPipeline): void
  setBindGroup(index: number, bindGroup: unknown): void
  end(): void
}

/** @internal One command encoder of the atlas passes, which a patch adds its copies to. */
export interface AtlasEncoder {
  copyTextureToBuffer(
    source: { texture: AtlasGpuTexture },
    destination: { buffer: AtlasGpuBuffer; bytesPerRow: number; rowsPerImage: number },
    size: [number, number],
  ): void
  copyTextureToTexture(
    source: { texture: AtlasGpuTexture; origin: [number, number] },
    destination: { texture: AtlasGpuTexture; origin: [number, number] },
    size: [number, number],
  ): void
  beginComputePass(): AtlasPass & { dispatchWorkgroups(x: number, y: number): void }
  beginRenderPass(descriptor: {
    colorAttachments: { view: unknown; loadOp: 'clear'; storeOp: 'store' }[]
  }): AtlasPass & { draw(vertexCount: number): void }
  finish(): unknown
}

/** @internal The device calls of the atlas passes, called with the device as `this`. */
export interface AtlasDevice {
  readonly features?: { has(name: string): boolean }
  readonly limits?: AtlasDeviceLimits
  createTexture(descriptor: {
    size: [number, number]
    mipLevelCount?: number
    format: string
    usage: number
  }): AtlasGpuTexture
  createBuffer(descriptor: { size: number; usage: number }): AtlasGpuBuffer
  createShaderModule(descriptor: { label: string; code: string }): unknown
  createBindGroupLayout?(descriptor: object): unknown
  createPipelineLayout?(descriptor: { bindGroupLayouts: unknown[] }): unknown
  createComputePipeline(descriptor: {
    layout: unknown
    compute: { module: unknown; entryPoint: string }
  }): AtlasPipeline
  readonly createComputePipelineAsync?: (descriptor: {
    layout: unknown
    compute: { module: unknown; entryPoint: string }
  }) => Promise<AtlasPipeline>
  createRenderPipeline(descriptor: {
    layout: unknown
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }): AtlasPipeline
  readonly createRenderPipelineAsync?: (descriptor: {
    layout: unknown
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }) => Promise<AtlasPipeline>
  createBindGroup(descriptor: {
    layout: unknown
    entries: { binding: number; resource: unknown }[]
  }): unknown
  createCommandEncoder(): AtlasEncoder
  createSampler(descriptor?: {
    minFilter?: 'nearest' | 'linear'
    magFilter?: 'nearest' | 'linear'
  }): unknown
  readonly queue: {
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY: boolean },
      destination: { texture: AtlasGpuTexture; premultipliedAlpha: boolean },
      size: [number, number],
    ): void
    writeBuffer(buffer: AtlasGpuBuffer, offset: number, data: BufferSource | ArrayBufferView): void
    writeTexture(
      destination: { texture: CommonTextureLike; mipLevel?: number },
      data: BufferSource | ArrayBufferView,
      dataLayout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
      size: [number, number],
    ): void
    submit(commandBuffers: unknown[]): void
  }
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}

function compilePreparedPasses(
  device: AtlasDevice,
  directStore: boolean,
  mode: AtlasModeKind,
): void {
  const workgroupDim = selectWorkgroupDimension(device.limits)
  if (prepareJfaDevicePasses(device, workgroupDim, directStore, mode)) {
    device.queue.submit([])
  }
}

const threeMipWarmPromises = new WeakMap<object, Promise<void>>()

interface PassUtilsLike {
  mipmapShaderModule?: unknown
  transferShaderModule?: unknown
  transferPipelines?: Record<string, unknown>
}

/**
 * Warms Three.js's `r8unorm` transfer/mipmap render pipeline via `createRenderPipelineAsync`
 * so `renderer.backend.generateMipmaps` does not trigger a synchronous pipeline stall.
 */
function warmThreeMipmapPipeline(renderer: WebGPURenderer): Promise<void> {
  const existing = threeMipWarmPromises.get(renderer)
  if (existing) return existing
  const device = atlasDevice(renderer)
  const textureUtils = (
    renderer.backend as unknown as {
      textureUtils?: { _getPassUtils?: () => PassUtilsLike | null | undefined }
    }
  ).textureUtils
  if (
    !device ||
    typeof device.createRenderPipelineAsync !== 'function' ||
    typeof textureUtils?._getPassUtils !== 'function'
  ) {
    return Promise.resolve()
  }
  const passUtils = textureUtils._getPassUtils()
  const shaderModule = passUtils?.mipmapShaderModule ?? passUtils?.transferShaderModule
  const cache = passUtils?.transferPipelines
  if (!shaderModule || !cache || typeof cache !== 'object') return Promise.resolve()

  const isCompat = device.features?.has('core-features-and-limits') === false
  const isLegacyMipmap = !!passUtils.mipmapShaderModule && !passUtils.transferShaderModule
  // Compatibility devices may bind either '2d' or '2d-array' views depending on Three.js version.
  const dims = isCompat ? (['2d', '2d-array'] as const) : (['2d-array'] as const)
  const jobs: Promise<void>[] = []
  for (const dim of dims) {
    const key = isLegacyMipmap ? `r8unorm-${dim}` : `r8unorm-${dim}-false`
    if (cache[key] !== undefined) continue
    const entryPoint = `main_${dim.replace('-', '_')}`
    const descriptor = isLegacyMipmap
      ? {
          label: `mipmap-r8unorm-${dim}`,
          vertex: { module: shaderModule },
          fragment: { module: shaderModule, entryPoint, targets: [{ format: 'r8unorm' }] },
          layout: 'auto',
        }
      : {
          label: `transfer-r8unorm-${dim}`,
          vertex: { module: shaderModule, entryPoint: 'mainVS' },
          fragment: {
            module: shaderModule,
            entryPoint,
            targets: [{ format: 'r8unorm', writeMask: 0xf }],
          },
          primitive: {},
          multisample: { alphaToCoverageEnabled: false, count: 1, mask: 0xffffffff },
          layout: 'auto',
        }
    jobs.push(
      device
        .createRenderPipelineAsync(
          descriptor as unknown as Parameters<
            NonNullable<AtlasDevice['createRenderPipelineAsync']>
          >[0],
        )
        .then(
          (pipeline) => {
            cache[key] ??= pipeline
          },
          () => undefined,
        ),
    )
  }
  const job = Promise.all(jobs).then(() => undefined)
  threeMipWarmPromises.set(renderer, job)
  return job
}

/**
 * @internal Starts the native compile of the device's atlas passes ahead of its first atlas,
 * while the caller reads the DOM.
 */
export function prepareAtlasPasses(
  renderer: WebGPURenderer,
  pxRange?: number,
  mipmaps = false,
  signal?: AbortSignal,
): void {
  if (signal?.aborted) return
  if (mipmaps) void warmThreeMipmapPipeline(renderer)
  const device = atlasDevice(renderer)
  if (!device?.createShaderModule) return
  const directStore = hasDirectStoreFeature(device.features)
  const mode = selectAtlasMode(directStore, pxRange, device.limits)
  const loading = loadJfaWgsl(device, directStore, mode)
  if (loading) {
    void loading.then(
      () => {
        if (!signal?.aborted) compilePreparedPasses(device, directStore, mode)
      },
      () => undefined,
    )
  } else {
    compilePreparedPasses(device, directStore, mode)
  }
}

const provenMipDevices = new WeakSet<object>()

/**
 * @internal Regenerates the mips of an atlas texture from its level 0 with three's own mip
 * pass, as three does for a render target, after the submissions that wrote it.
 */
export async function generateAtlasMips(renderer: WebGPURenderer, texture: Texture): Promise<void> {
  await warmThreeMipmapPipeline(renderer)
  const device = atlasDevice(renderer)
  const run = () => {
    renderer.initTexture(texture)
    ;(renderer.backend as unknown as { generateMipmaps(texture: Texture): void }).generateMipmaps(
      texture,
    )
  }
  if (device && provenMipDevices.has(device)) {
    run()
    return
  }
  const scopes = openErrorScopes(device!)
  let reported: Promise<string | null>
  try {
    run()
  } finally {
    reported = scopes.close()
  }
  const rejection = await reported
  if (rejection !== null) throw new Error(`buildGpuSdfAtlas: mip generation failed: ${rejection}`)
  if (device) provenMipDevices.add(device)
}

/** @internal The device behind a WebGPU-backend renderer, or `undefined`. */
export function atlasDevice(renderer: WebGPURenderer): AtlasDevice | undefined {
  return (renderer.backend as unknown as { device?: AtlasDevice }).device
}

const provenModes = new WeakMap<JfaDeviceCache, Set<AtlasModeKind>>()

function isModeProven(cache: JfaDeviceCache | undefined, mode: AtlasModeKind): boolean {
  return cache?.built[mode] !== undefined && (provenModes.get(cache)?.has(mode) ?? false)
}

function markModeProven(cache: JfaDeviceCache | undefined, mode: AtlasModeKind): void {
  if (!cache?.built[mode]) return
  let set = provenModes.get(cache)
  if (!set) provenModes.set(cache, (set = new Set()))
  set.add(mode)
}

async function runEncodeGpuSdf(
  device: AtlasDevice | undefined,
  raster: Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>,
  mipLevelCount: number,
  transientPatch: boolean,
  finish?: (encoder: AtlasEncoder, texture: AtlasGpuTexture) => void,
  onSubmitted?: (texture: AtlasGpuTexture) => void,
  extraTransient?: { destroy(): void }[],
): Promise<AtlasGpuTexture | undefined> {
  const { width, height, pxRange, canvas } = raster
  const { GPUBufferUsage: buffers, GPUTextureUsage: textures } = globalThis as UsageGlobals
  if (!device?.createCommandEncoder || !buffers || !textures)
    throw new Error('buildGpuSdfAtlas: device cannot run the atlas passes')
  const radius = edtRadius(pxRange)
  const directStore = hasDirectStoreFeature(device.features)
  const mode = selectAtlasMode(directStore, pxRange, device.limits, width, height)
  checkCommonAtlasLimits(
    'buildGpuSdfAtlas',
    device.limits,
    width,
    height,
    radius,
    directStore,
    '; use atlasMode "cpu"',
    mode,
  )
  const workgroupDim = selectWorkgroupDimension(device.limits)
  const loading = loadJfaWgsl(device, directStore, mode)
  if (loading) await loading
  const cache = getJfaDeviceCache(device, workgroupDim, directStore)
  let prebuilt = cache?.built[mode]
  const inFlight =
    cache?.pending[mode] ??
    (!prebuilt && supportsAsyncAtlasPipelines(device, directStore)
      ? startAsyncJfaPipelines(device, workgroupDim, directStore, mode)
      : undefined)
  if (!prebuilt && inFlight) {
    try {
      prebuilt = await inFlight
    } catch (error: unknown) {
      throw new Error(
        `buildGpuSdfAtlas: the device rejected the atlas passes: ${error instanceof Error ? error.message : String(error)}`,
        { cause: error },
      )
    }
  }
  const activeCache = getJfaDeviceCache(device, workgroupDim, directStore)
  const skipValidationAwait = transientPatch && isModeProven(activeCache, mode)
  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  let resolvedOk = false
  let buildEnded = false
  try {
    const scopes = skipValidationAwait ? null : openErrorScopes(device)
    let reported: Promise<string | null> | undefined
    try {
      const pipelines = prebuilt ?? getSyncJfaPipelines(device, workgroupDim, directStore, mode)
      const outputUsage =
        textures.RENDER_ATTACHMENT |
        textures.TEXTURE_BINDING |
        textures.COPY_SRC |
        textures.COPY_DST |
        (pipelines.directStore ? (textures.STORAGE_BINDING ?? 0) : 0)
      let targetTex: AtlasGpuTexture
      if (transientPatch) {
        targetTex = pool.uploadTexture(width, height, 'r8unorm', outputUsage) as AtlasGpuTexture
        transient.push(targetTex)
      } else {
        output = device.createTexture({
          size: [width, height],
          mipLevelCount,
          format: 'r8unorm',
          usage: outputUsage,
        })
        targetTex = output
      }
      const encoder = device.createCommandEncoder()
      encodeJfaWork(
        device,
        encoder,
        pipelines,
        canvas,
        width,
        height,
        pxRange,
        radius,
        targetTex,
        transient,
        buffers,
        textures,
        pool,
      )
      finish?.(encoder, targetTex)
      if (extraTransient?.length) transient.push(...extraTransient)
      device.queue.submit([encoder.finish()])
      pool.resetRing()
      onSubmitted?.(targetTex)
    } finally {
      reported = scopes?.close()
    }
    if (reported) {
      const rejection = await reported
      if (rejection !== null) {
        deleteJfaDeviceCache(device)
        throw new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${rejection}`)
      }
      markModeProven(getJfaDeviceCache(device, workgroupDim, directStore), mode)
    }
    resolvedOk = true
    buildEnded = true
    pool.endBuild(transient, retainPool, false)
    transient.length = 0
    const retained = output
    output = undefined
    return retained
  } finally {
    if (!resolvedOk && !buildEnded) {
      pool.endBuild(transient, false, true)
    }
    output?.destroy()
  }
}

/**
 * @internal Runs the atlas passes over `raster` into level 0 of a new r8unorm texture of
 * `mipLevelCount` levels, all in one command buffer.
 */
export async function encodeGpuSdf(
  device: AtlasDevice | undefined,
  raster: Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>,
  mipLevelCount: number,
  finish?: (encoder: AtlasEncoder, texture: AtlasGpuTexture) => void,
  onSubmitted?: (texture: AtlasGpuTexture) => void,
  extraTransient?: { destroy(): void }[],
): Promise<AtlasGpuTexture> {
  return (await runEncodeGpuSdf(
    device,
    raster,
    mipLevelCount,
    false,
    finish,
    onSubmitted,
    extraTransient,
  ))!
}

/**
 * @internal Runs the atlas passes over a transient pooled `r8unorm` patch texture, copies its
 * runs via `finish`, and overlaps `popErrorScope` validation once `mode` is proven on `device`.
 */
export async function encodeGpuSdfPatch(
  device: AtlasDevice | undefined,
  raster: Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>,
  finish: (encoder: AtlasEncoder, texture: AtlasGpuTexture) => void,
): Promise<boolean> {
  await runEncodeGpuSdf(device, raster, 1, true, finish)
  return true
}

/**
 * Generates a compact R8 runtime SDF on the renderer's WebGPU device: boundary seeding and
 * 4-byte relative fixed-point jump flooding in compute passes, writing directly into `r8unorm`
 * when `'texture-formats-tier1'` is active on the device or resolving via a fullscreen render
 * pass on Core WebGPU 1.0 devices.
 */
export async function buildGpuSdfAtlas(
  renderer: WebGPURenderer,
  raster: RasterAtlas,
  options: Pick<BuildSdfAtlasOptions, 'mipmaps' | 'anisotropy'> = {},
  /** @internal */
  onProvisional?: (atlas: SdfAtlas) => void,
): Promise<SdfAtlas> {
  await renderer.init()
  if (!(renderer.backend instanceof WebGPUBackend)) {
    throw new Error('buildGpuSdfAtlas: requires the WebGPU backend; use mode "cpu"')
  }
  const { width, height } = raster
  const mipmaps = options.mipmaps === true
  const levels = mipCount(width, height, mipmaps)
  const { shapeTop } = raster as RasterAtlas & ShapeRows
  const maxAnisotropy = mipmaps ? renderer.getMaxAnisotropy() : 1
  const wrapAtlas = (gpuTexture: AtlasGpuTexture) => {
    const texture = new ExternalTexture(gpuTexture)
    let disposed = false
    let gpuDestroyed = false
    const dispose = (): void => {
      if (disposed) return
      disposed = true
      try {
        texture.dispose()
      } finally {
        if (!gpuDestroyed) {
          gpuDestroyed = true
          gpuTexture.destroy()
        }
      }
    }
    try {
      ;(texture as { image: unknown }).image = { width, height }
      texture.name = 'ultra-text SDF atlas'
      texture.format = RedFormat
      texture.colorSpace = NoColorSpace
      texture.generateMipmaps = mipmaps
      texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
      texture.magFilter = LinearFilter
      texture.anisotropy = mipmaps
        ? Math.min(Math.max(1, options.anisotropy ?? 1), maxAnisotropy)
        : 1
      if (shapeTop !== undefined) texture.userData['ultraShapeTop'] = shapeTop
    } catch (error) {
      dispose()
      throw error
    }
    const atlas: SdfAtlas = {
      ...(shapeTop === undefined ? {} : { shapeTop }),
      texture,
      width,
      height,
      pxRange: raster.pxRange,
      bakeSize: raster.bakeSize,
      glyphs: raster.glyphs,
      mode: 'gpu',
      dispose,
    }
    return {
      atlas,
      markGpuDestroyed: () => {
        gpuDestroyed = true
      },
    }
  }

  const device = atlasDevice(renderer)
  const bleed: DeferredColorBleed | undefined =
    raster.colorBand && device ? peekDeferredColorBleed(raster.colorBand.data) : undefined

  if (onProvisional && !mipmaps && !bleed) {
    let wrapped: ReturnType<typeof wrapAtlas> | undefined
    try {
      const gpuTexture = await encodeGpuSdf(device, raster, levels, undefined, (candidate) => {
        wrapped = wrapAtlas(candidate)
        onProvisional(wrapped.atlas)
      })
      return wrapped ? wrapped.atlas : wrapAtlas(gpuTexture).atlas
    } catch (error) {
      if (wrapped) {
        wrapped.markGpuDestroyed()
        wrapped.atlas.dispose()
      }
      throw error
    }
  }

  const [bleedMod, mipMod] = bleed
    ? await Promise.all([
        import('./gpuColorBleed.js'),
        mipmaps ? import('./gpuMipmaps.js') : undefined,
      ])
    : []
  if (mipmaps) void warmThreeMipmapPipeline(renderer)
  if (device && (bleedMod || mipMod)) {
    await Promise.all([
      bleedMod?.prepareBleedPipelinesAsync(device),
      mipMod?.prepareMipPipelineAsync(device, 'rgba8unorm-srgb'),
    ])
  }
  const extraTransient: { destroy(): void }[] = []
  let colorGpuTex: CommonTextureLike | undefined
  const encodeBleed = (encoder: AtlasEncoder) => {
    if (!bleed || !device || !bleedMod) return
    const pool = getDeviceGpuPool(device)
    colorGpuTex = bleedMod.encodeGpuColorBleed(device, encoder, bleed, pool, extraTransient, mipMod)
  }
  let gpuTexture: AtlasGpuTexture
  try {
    gpuTexture = await encodeGpuSdf(
      device,
      raster,
      levels,
      bleed ? encodeBleed : undefined,
      undefined,
      extraTransient,
    )
  } catch (error) {
    colorGpuTex?.destroy()
    throw error
  }
  if (colorGpuTex && raster.colorBand) {
    takeDeferredColorBleed(raster.colorBand.data)
    putReadyGpuColorTexture(raster.colorBand.data, colorGpuTex)
  }
  const { atlas } = wrapAtlas(gpuTexture)
  try {
    if (mipmaps) await generateAtlasMips(renderer, atlas.texture)
  } catch (error) {
    if (raster.colorBand) takeReadyGpuColorTexture(raster.colorBand.data)?.destroy()
    atlas.dispose()
    throw error
  }
  return atlas
}
