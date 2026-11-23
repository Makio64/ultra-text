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
  encodeJfaWork,
  jfaSteps,
  openErrorScopes,
  prefersTiledJfa,
  selectWorkgroupDimension,
  supportsDirectStore as hasDirectStoreFeature,
  type AtlasDeviceLimitsLike,
  type AtlasErrorFilter,
  type CommonJfaPipelines,
  type UsageGlobals,
} from './gpuCommon.js'
import { buildJfaWgsl } from './jfaWgsl.js'
import type { ShapeRows } from './rasterize.js'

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
  createComputePipeline(descriptor: {
    layout: 'auto'
    compute: { module: unknown; entryPoint: string }
  }): AtlasPipeline
  readonly createComputePipelineAsync?: (descriptor: {
    layout: 'auto'
    compute: { module: unknown; entryPoint: string }
  }) => Promise<AtlasPipeline>
  createRenderPipeline(descriptor: {
    layout: 'auto'
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }): AtlasPipeline
  readonly createRenderPipelineAsync?: (descriptor: {
    layout: 'auto'
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }) => Promise<AtlasPipeline>
  createBindGroup(descriptor: {
    layout: unknown
    entries: { binding: number; resource: unknown }[]
  }): unknown
  createCommandEncoder(): AtlasEncoder
  readonly queue: {
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY: boolean },
      destination: { texture: AtlasGpuTexture; premultipliedAlpha: boolean },
      size: [number, number],
    ): void
    writeBuffer(buffer: AtlasGpuBuffer, offset: number, data: Int32Array): void
    submit(commandBuffers: unknown[]): void
  }
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}

type AtlasPipelines = CommonJfaPipelines<AtlasPipeline, AtlasPipeline>

interface MultiPassPipelines {
  readonly seed: AtlasPipeline
  readonly jump: AtlasPipeline
  readonly jumpStore: AtlasPipeline | null
  readonly resolve: AtlasPipeline | null
}

interface DevicePipelineCache {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly module: unknown
  tiledStore?: AtlasPipeline
  tiledPromise?: Promise<AtlasPipelines> | undefined
  multi?: MultiPassPipelines
  multiPromise?: Promise<AtlasPipelines> | undefined
}

const devicePipelines = new WeakMap<AtlasDevice, DevicePipelineCache>()

function asAtlasPipelines(
  workgroupDim: 8 | 16,
  directStore: boolean,
  tiledStore: AtlasPipeline | null,
  multi?: MultiPassPipelines,
): AtlasPipelines {
  return {
    workgroupDim,
    directStore,
    seed: multi?.seed ?? null,
    jump: multi?.jump ?? null,
    jumpStore: multi?.jumpStore ?? null,
    tiledStore,
    resolve: multi?.resolve ?? null,
  }
}

function getDeviceCache(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
): DevicePipelineCache {
  const existing = devicePipelines.get(device)
  if (existing?.workgroupDim === workgroupDim && existing.directStore === directStore) {
    return existing
  }
  const cache: DevicePipelineCache = {
    workgroupDim,
    directStore,
    module: device.createShaderModule({
      label: 'ultra-text atlas',
      code: buildJfaWgsl(workgroupDim, directStore),
    }),
  }
  devicePipelines.set(device, cache)
  return cache
}

function cachedAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  tiledOnly: boolean,
): AtlasPipelines | undefined {
  const cache = devicePipelines.get(device)
  if (cache?.workgroupDim !== workgroupDim || cache.directStore !== directStore) return undefined
  if (tiledOnly) {
    return cache.tiledStore
      ? asAtlasPipelines(workgroupDim, directStore, cache.tiledStore)
      : undefined
  }
  return cache.multi ? asAtlasPipelines(workgroupDim, directStore, null, cache.multi) : undefined
}

function supportsAsyncAtlasPipelines(device: AtlasDevice, directStore: boolean): boolean {
  return (
    typeof device.createComputePipelineAsync === 'function' &&
    (directStore || typeof device.createRenderPipelineAsync === 'function')
  )
}

function buildAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  tiledOnly: boolean,
  async: true,
): Promise<AtlasPipelines>
function buildAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  tiledOnly: boolean,
  async: false,
): AtlasPipelines
function buildAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  tiledOnly: boolean,
  async: boolean,
): AtlasPipelines | Promise<AtlasPipelines> {
  const cached = cachedAtlasPipelines(device, workgroupDim, directStore, tiledOnly)
  if (cached) return async ? Promise.resolve(cached) : cached

  const existing = devicePipelines.get(device)
  const sameConfig = existing?.workgroupDim === workgroupDim && existing.directStore === directStore
  if (async && sameConfig) {
    const inFlight = tiledOnly ? existing.tiledPromise : existing.multiPromise
    if (inFlight) return inFlight
  }

  const cache = getDeviceCache(device, workgroupDim, directStore)
  const module = cache.module
  const computeSync = (entryPoint: string) =>
    device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } })
  const computeAsync = (entryPoint: string) =>
    device.createComputePipelineAsync!({ layout: 'auto', compute: { module, entryPoint } })

  if (tiledOnly) {
    const store = (tiledStore: AtlasPipeline): AtlasPipelines => {
      cache.tiledStore = tiledStore
      return asAtlasPipelines(workgroupDim, directStore, tiledStore)
    }
    if (!async) return store(computeSync('tiledStoreMain'))
    const promise = computeAsync('tiledStoreMain').then(
      (tiledStore) => store(tiledStore),
      (error: unknown) => {
        if (cache.tiledPromise === promise) cache.tiledPromise = undefined
        throw error
      },
    )
    cache.tiledPromise = promise
    return promise
  }

  const resolveDesc = {
    layout: 'auto' as const,
    vertex: { module, entryPoint: 'fullscreenVert' },
    fragment: { module, entryPoint: 'resolveFrag', targets: [{ format: 'r8unorm' }] },
  }
  const store = (
    seed: AtlasPipeline,
    jump: AtlasPipeline,
    jumpStore: AtlasPipeline | null,
    resolve: AtlasPipeline | null,
  ): AtlasPipelines => {
    const multi: MultiPassPipelines = { seed, jump, jumpStore, resolve }
    cache.multi = multi
    return asAtlasPipelines(workgroupDim, directStore, null, multi)
  }

  if (!async) {
    return store(
      computeSync('seedMain'),
      computeSync('jumpMain'),
      directStore ? computeSync('jumpStoreMain') : null,
      directStore ? null : device.createRenderPipeline(resolveDesc),
    )
  }

  const promise = Promise.all([
    computeAsync('seedMain'),
    computeAsync('jumpMain'),
    directStore ? computeAsync('jumpStoreMain') : Promise.resolve(null),
    directStore ? Promise.resolve(null) : device.createRenderPipelineAsync!(resolveDesc),
  ]).then(
    ([seed, jump, jumpStore, resolve]) => store(seed, jump, jumpStore, resolve),
    (error: unknown) => {
      if (cache.multiPromise === promise) cache.multiPromise = undefined
      throw error
    },
  )
  cache.multiPromise = promise
  return promise
}

/**
 * @internal Starts the native compile of the device's atlas passes ahead of its first atlas,
 * while the caller reads the DOM.
 */
export function prepareAtlasPasses(renderer: WebGPURenderer, pxRange?: number): void {
  const device = atlasDevice(renderer)
  if (!device?.createShaderModule) return
  const directStore = hasDirectStoreFeature(device.features)
  const workgroupDim = selectWorkgroupDimension(device.limits)
  const tiledOnly = prefersTiledJfa(directStore, pxRange)
  const cached = devicePipelines.get(device)
  const matches = cached?.workgroupDim === workgroupDim && cached.directStore === directStore
  if (
    matches &&
    (tiledOnly ? cached.tiledStore || cached.tiledPromise : cached.multi || cached.multiPromise)
  ) {
    return
  }
  if (supportsAsyncAtlasPipelines(device, directStore)) {
    void buildAtlasPipelines(device, workgroupDim, directStore, tiledOnly, true).catch(
      () => undefined,
    )
  } else {
    buildAtlasPipelines(device, workgroupDim, directStore, tiledOnly, false)
  }
  device.queue.submit([])
}

/**
 * @internal Regenerates the mips of an atlas texture from its level 0 with three's own mip
 * pass, as three does for a render target, after the submissions that wrote it.
 */
export async function generateAtlasMips(renderer: WebGPURenderer, texture: Texture): Promise<void> {
  const scopes = openErrorScopes(atlasDevice(renderer)!)
  let reported: Promise<string | null>
  try {
    renderer.initTexture(texture)
    ;(renderer.backend as unknown as { generateMipmaps(texture: Texture): void }).generateMipmaps(
      texture,
    )
  } finally {
    reported = scopes.close()
  }
  const rejection = await reported
  if (rejection !== null) throw new Error(`buildGpuSdfAtlas: mip generation failed: ${rejection}`)
}

/** @internal The device behind a WebGPU-backend renderer, or `undefined`. */
export function atlasDevice(renderer: WebGPURenderer): AtlasDevice | undefined {
  return (renderer.backend as unknown as { device?: AtlasDevice }).device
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
): Promise<AtlasGpuTexture> {
  const { width, height, pxRange, canvas } = raster
  const { GPUBufferUsage: buffers, GPUTextureUsage: textures } = globalThis as UsageGlobals
  if (!device?.createCommandEncoder || !buffers || !textures)
    throw new Error('buildGpuSdfAtlas: device cannot run the atlas passes')
  const steps = jfaSteps(pxRange)
  const directStore = hasDirectStoreFeature(device.features)
  checkCommonAtlasLimits(
    'buildGpuSdfAtlas',
    device.limits,
    width,
    height,
    steps[0]!,
    directStore,
    '; use atlasMode "cpu"',
  )
  const workgroupDim = selectWorkgroupDimension(device.limits)
  const tiledOnly = directStore && steps[0] === 4
  let prebuilt = cachedAtlasPipelines(device, workgroupDim, directStore, tiledOnly)
  if (!prebuilt && supportsAsyncAtlasPipelines(device, directStore)) {
    try {
      prebuilt = await buildAtlasPipelines(device, workgroupDim, directStore, tiledOnly, true)
    } catch (error: unknown) {
      throw new Error(
        `buildGpuSdfAtlas: the device rejected the atlas passes: ${error instanceof Error ? error.message : String(error)}`,
        { cause: error },
      )
    }
  }
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  try {
    const scopes = openErrorScopes(device)
    let reported: Promise<string | null>
    try {
      const pipelines =
        prebuilt ?? buildAtlasPipelines(device, workgroupDim, directStore, tiledOnly, false)
      output = device.createTexture({
        size: [width, height],
        mipLevelCount,
        format: 'r8unorm',
        usage:
          textures.RENDER_ATTACHMENT |
          textures.TEXTURE_BINDING |
          textures.COPY_SRC |
          textures.COPY_DST |
          (pipelines.directStore ? (textures.STORAGE_BINDING ?? 0) : 0),
      })
      const encoder = device.createCommandEncoder()
      encodeJfaWork(
        device,
        encoder,
        pipelines,
        canvas,
        width,
        height,
        pxRange,
        steps,
        output,
        transient,
        buffers,
        textures,
      )
      finish?.(encoder, output)
      device.queue.submit([encoder.finish()])
    } finally {
      reported = scopes.close()
    }
    onSubmitted?.(output)
    const rejection = await reported
    if (rejection !== null) {
      devicePipelines.delete(device)
      throw new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${rejection}`)
    }
    const retained = output
    output = undefined
    return retained
  } finally {
    for (const resource of transient) resource.destroy()
    output?.destroy()
  }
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
  const levels = mipmaps ? Math.floor(Math.log2(Math.max(width, height))) + 1 : 1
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

  if (onProvisional && !mipmaps) {
    let wrapped: ReturnType<typeof wrapAtlas> | undefined
    try {
      const gpuTexture = await encodeGpuSdf(
        atlasDevice(renderer),
        raster,
        levels,
        undefined,
        (candidate) => {
          wrapped = wrapAtlas(candidate)
          onProvisional(wrapped.atlas)
        },
      )
      return wrapped ? wrapped.atlas : wrapAtlas(gpuTexture).atlas
    } catch (error) {
      if (wrapped) {
        wrapped.markGpuDestroyed()
        wrapped.atlas.dispose()
      }
      throw error
    }
  }

  const gpuTexture = await encodeGpuSdf(atlasDevice(renderer), raster, levels)
  const { atlas } = wrapAtlas(gpuTexture)
  try {
    if (mipmaps) await generateAtlasMips(renderer, atlas.texture)
  } catch (error) {
    atlas.dispose()
    throw error
  }
  return atlas
}
