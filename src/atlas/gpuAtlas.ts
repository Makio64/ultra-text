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
  edtRadius,
  encodeGpuColorBleed,
  encodeJfaWork,
  getDeviceGpuPool,
  getJfaLayouts,
  openErrorScopes,
  peekDeferredColorBleed,
  putReadyGpuColorTexture,
  selectAtlasMode,
  selectWorkgroupDimension,
  storageBufferFits,
  supportsDirectStore as hasDirectStoreFeature,
  takeDeferredColorBleed,
  takeReadyGpuColorTexture,
  type AtlasDeviceLimitsLike,
  type AtlasErrorFilter,
  type AtlasModeKind,
  type ColorBleedDeviceLike,
  type CommonJfaPipelines,
  type CommonTextureLike,
  type DeferredColorBleed,
  type JfaPipelineLayouts,
  type UsageGlobals,
} from './gpuCommon.js'
import { buildJfaWgsl } from './jfaWgsl.js'
import type { ShapeRows } from './rasterize.js'
import {
  encodeMipmapChain,
  getDeviceMipPipeline,
  mipCount,
  type VanillaGpuDevice,
} from './vanillaGpuHelpers.js'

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
  readonly queue: {
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY: boolean },
      destination: { texture: AtlasGpuTexture; premultipliedAlpha: boolean },
      size: [number, number],
    ): void
    writeBuffer(buffer: AtlasGpuBuffer, offset: number, data: BufferSource | ArrayBufferView): void
    submit(commandBuffers: unknown[]): void
  }
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}

type AtlasPipelines = CommonJfaPipelines<AtlasPipeline, AtlasPipeline>

interface MultiPassPipelines {
  readonly sepHoriz: AtlasPipeline
  readonly sepVertStore: AtlasPipeline | null
  readonly resolve: AtlasPipeline | null
}

interface Sep12Pipelines {
  readonly sepHorizPx12: AtlasPipeline
  readonly sepVertPx12: AtlasPipeline
}

interface DevicePipelineCache {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly includeWideTiled: boolean
  readonly layouts: JfaPipelineLayouts | null
  readonly module: unknown
  sep12?: Sep12Pipelines
  sep12Promise?: Promise<AtlasPipelines> | undefined
  tiledStore?: AtlasPipeline
  tiledPromise?: Promise<AtlasPipelines> | undefined
  tiledWide?: AtlasPipeline
  tiledWidePromise?: Promise<AtlasPipelines> | undefined
  multi?: MultiPassPipelines
  multiPromise?: Promise<AtlasPipelines> | undefined
}

const devicePipelines = new WeakMap<AtlasDevice, DevicePipelineCache>()

function asAtlasPipelines(
  workgroupDim: 8 | 16,
  directStore: boolean,
  layouts: JfaPipelineLayouts | null,
  tiledStore: AtlasPipeline | null,
  tiledStoreWide: AtlasPipeline | null,
  multi?: MultiPassPipelines,
  sep12?: Sep12Pipelines,
): AtlasPipelines {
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

function atlasModeFor(
  directStore: boolean,
  pxRange?: number,
  limits?: AtlasDeviceLimits,
  width = 0,
  height = 0,
): AtlasModeKind {
  return selectAtlasMode(directStore, pxRange, limits, width, height)
}

function getDeviceCache(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  needWideTiled = false,
): DevicePipelineCache {
  const existing = devicePipelines.get(device)
  if (
    existing?.workgroupDim === workgroupDim &&
    existing.directStore === directStore &&
    (!needWideTiled || existing.includeWideTiled)
  ) {
    return existing
  }
  const includeWideTiled = needWideTiled || !storageBufferFits(device.limits, 4096, 4096)
  const cache: DevicePipelineCache = {
    workgroupDim,
    directStore,
    includeWideTiled,
    layouts: getJfaLayouts(device),
    module: device.createShaderModule({
      label: 'ultra-text atlas',
      code: buildJfaWgsl(workgroupDim, directStore, true, includeWideTiled),
    }),
  }
  devicePipelines.set(device, cache)
  return cache
}

function cachedAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
): AtlasPipelines | undefined {
  const cache = devicePipelines.get(device)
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
      ? asAtlasPipelines(workgroupDim, directStore, cache.layouts, cache.tiledStore, null)
      : undefined
  }
  if (mode === 'tiled32') {
    return cache.tiledWide
      ? asAtlasPipelines(workgroupDim, directStore, cache.layouts, null, cache.tiledWide)
      : undefined
  }
  return cache.multi
    ? asAtlasPipelines(workgroupDim, directStore, cache.layouts, null, null, cache.multi)
    : undefined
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
  mode: AtlasModeKind,
  async: true,
): Promise<AtlasPipelines>
function buildAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  async: false,
): AtlasPipelines
function buildAtlasPipelines(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  async: boolean,
): AtlasPipelines | Promise<AtlasPipelines> {
  const cached = cachedAtlasPipelines(device, workgroupDim, directStore, mode)
  if (cached) return async ? Promise.resolve(cached) : cached

  const existing = devicePipelines.get(device)
  const sameConfig = existing?.workgroupDim === workgroupDim && existing.directStore === directStore
  if (async && sameConfig) {
    const inFlight =
      mode === 'sep12'
        ? existing.sep12Promise
        : mode === 'tiled12'
          ? existing.tiledPromise
          : mode === 'tiled32'
            ? existing.tiledWidePromise
            : existing.multiPromise
    if (inFlight) return inFlight
  }

  const cache = getDeviceCache(device, workgroupDim, directStore, mode === 'tiled32')
  const { module, layouts } = cache
  const computeSync = (entryPoint: string, layout: unknown) =>
    device.createComputePipeline({ layout, compute: { module, entryPoint } })
  const computeAsync = (entryPoint: string, layout: unknown) =>
    device.createComputePipelineAsync!({ layout, compute: { module, entryPoint } })

  if (mode === 'sep12') {
    const hLayout = layouts ? layouts.sepHorizPipeline : 'auto'
    const vLayout = layouts ? layouts.sepVertStorePipeline : 'auto'
    const storeSep12 = (
      sepHorizPx12: AtlasPipeline,
      sepVertPx12: AtlasPipeline,
    ): AtlasPipelines => {
      const sep12: Sep12Pipelines = { sepHorizPx12, sepVertPx12 }
      cache.sep12 = sep12
      return asAtlasPipelines(workgroupDim, directStore, layouts, null, null, undefined, sep12)
    }
    if (!async) {
      return storeSep12(computeSync('sepHorizPx12', hLayout), computeSync('sepVertPx12', vLayout))
    }
    const promise = Promise.all([
      computeAsync('sepHorizPx12', hLayout),
      computeAsync('sepVertPx12', vLayout),
    ]).then(
      ([h, v]) => storeSep12(h, v),
      (error: unknown) => {
        if (cache.sep12Promise === promise) cache.sep12Promise = undefined
        throw error
      },
    )
    cache.sep12Promise = promise
    return promise
  }

  if (mode === 'tiled12' || mode === 'tiled32') {
    const isWide = mode === 'tiled32'
    const entryPoint = isWide ? 'tiledStoreWideMain' : 'tiledStoreMain'
    const layout = layouts ? layouts.tiledPipeline : 'auto'
    const store = (pipeline: AtlasPipeline): AtlasPipelines => {
      if (isWide) cache.tiledWide = pipeline
      else cache.tiledStore = pipeline
      return asAtlasPipelines(
        workgroupDim,
        directStore,
        layouts,
        isWide ? null : pipeline,
        isWide ? pipeline : null,
      )
    }
    if (!async) return store(computeSync(entryPoint, layout))
    const promise = computeAsync(entryPoint, layout).then(
      (pipeline) => store(pipeline),
      (error: unknown) => {
        if (isWide) {
          if (cache.tiledWidePromise === promise) cache.tiledWidePromise = undefined
        } else if (cache.tiledPromise === promise) {
          cache.tiledPromise = undefined
        }
        throw error
      },
    )
    if (isWide) cache.tiledWidePromise = promise
    else cache.tiledPromise = promise
    return promise
  }

  const resolveDesc = {
    layout: layouts ? layouts.resolvePipeline : ('auto' as const),
    vertex: { module, entryPoint: 'fullscreenVert' },
    fragment: { module, entryPoint: 'resolveFrag', targets: [{ format: 'r8unorm' }] },
  }
  const store = (
    sepHoriz: AtlasPipeline,
    sepVertStore: AtlasPipeline | null,
    resolve: AtlasPipeline | null,
  ): AtlasPipelines => {
    const multi: MultiPassPipelines = { sepHoriz, sepVertStore, resolve }
    cache.multi = multi
    return asAtlasPipelines(workgroupDim, directStore, layouts, null, null, multi)
  }

  const horizLayout = layouts ? layouts.sepHorizPipeline : 'auto'
  const vertLayout = directStore && layouts ? layouts.sepVertStorePipeline : 'auto'
  if (!async) {
    return store(
      computeSync('sepHorizMain', horizLayout),
      directStore ? computeSync('sepVertStoreMain', vertLayout) : null,
      directStore ? null : device.createRenderPipeline(resolveDesc),
    )
  }

  const promise = Promise.all([
    computeAsync('sepHorizMain', horizLayout),
    directStore ? computeAsync('sepVertStoreMain', vertLayout) : Promise.resolve(null),
    directStore ? Promise.resolve(null) : device.createRenderPipelineAsync!(resolveDesc),
  ]).then(
    ([sepHoriz, sepVertStore, resolve]) => store(sepHoriz, sepVertStore, resolve),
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
  const mode = atlasModeFor(directStore, pxRange)
  const cached = devicePipelines.get(device)
  const matches = cached?.workgroupDim === workgroupDim && cached.directStore === directStore
  if (
    matches &&
    (mode === 'sep12'
      ? cached.sep12 || cached.sep12Promise
      : mode === 'tiled12'
        ? cached.tiledStore || cached.tiledPromise
        : mode === 'tiled32'
          ? cached.tiledWide || cached.tiledWidePromise
          : cached.multi || cached.multiPromise)
  ) {
    return
  }
  if (supportsAsyncAtlasPipelines(device, directStore)) {
    void buildAtlasPipelines(device, workgroupDim, directStore, mode, true).catch(() => undefined)
  } else {
    buildAtlasPipelines(device, workgroupDim, directStore, mode, false)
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
  extraTransient?: { destroy(): void }[],
): Promise<AtlasGpuTexture> {
  const { width, height, pxRange, canvas } = raster
  const { GPUBufferUsage: buffers, GPUTextureUsage: textures } = globalThis as UsageGlobals
  if (!device?.createCommandEncoder || !buffers || !textures)
    throw new Error('buildGpuSdfAtlas: device cannot run the atlas passes')
  const radius = edtRadius(pxRange)
  const directStore = hasDirectStoreFeature(device.features)
  const mode = atlasModeFor(directStore, pxRange, device.limits, width, height)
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
  let prebuilt = cachedAtlasPipelines(device, workgroupDim, directStore, mode)
  const cachedEntry = devicePipelines.get(device)
  const inFlight =
    !prebuilt &&
    cachedEntry?.workgroupDim === workgroupDim &&
    cachedEntry.directStore === directStore
      ? mode === 'sep12'
        ? cachedEntry.sep12Promise
        : mode === 'tiled12'
          ? cachedEntry.tiledPromise
          : mode === 'tiled32'
            ? cachedEntry.tiledWidePromise
            : cachedEntry.multiPromise
      : undefined
  if (inFlight) {
    try {
      prebuilt = await inFlight
    } catch (error: unknown) {
      throw new Error(
        `buildGpuSdfAtlas: the device rejected the atlas passes: ${error instanceof Error ? error.message : String(error)}`,
        { cause: error },
      )
    }
  }
  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  let resolvedOk = false
  let buildEnded = false
  try {
    const scopes = openErrorScopes(device)
    let reported: Promise<string | null>
    try {
      const pipelines =
        prebuilt ?? buildAtlasPipelines(device, workgroupDim, directStore, mode, false)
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
        radius,
        output,
        transient,
        buffers,
        textures,
        pool,
      )
      finish?.(encoder, output)
      if (extraTransient?.length) transient.push(...extraTransient)
      device.queue.submit([encoder.finish()])
      pool.resetRing()
    } finally {
      reported = scopes.close()
    }
    onSubmitted?.(output)
    const rejection = await reported
    if (rejection !== null) {
      devicePipelines.delete(device)
      throw new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${rejection}`)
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

  const extraTransient: { destroy(): void }[] = []
  let colorGpuTex: CommonTextureLike | undefined
  const encodeBleed = (encoder: AtlasEncoder) => {
    if (!bleed || !device) return
    const colorMips = mipCount(width, bleed.height, mipmaps)
    const res = encodeGpuColorBleed(
      device as unknown as ColorBleedDeviceLike,
      encoder,
      bleed,
      colorMips,
      getDeviceGpuPool(device),
    )
    colorGpuTex = res.texture
    extraTransient.push(...res.transient)
    if (colorMips > 1) {
      const mip = getDeviceMipPipeline(device as unknown as VanillaGpuDevice, 'rgba8unorm-srgb')
      encodeMipmapChain(
        device as unknown as VanillaGpuDevice,
        encoder,
        colorGpuTex,
        colorMips,
        mip.pipeline,
        mip.sampler,
        mip.layout,
      )
    }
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
