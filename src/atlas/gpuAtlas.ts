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
import { gpuAtlasDevices } from './coldAtlas.js'
import {
  canUseGpuColorBleed,
  checkCommonAtlasLimits,
  CORE_WORKGROUP_DIMENSION,
  deleteJfaDeviceCache,
  edtRadius,
  encodeJfaWork,
  getDeviceGpuPool,
  getJfaDeviceCache,
  getOrCreateJfaDeviceCache,
  getSyncJfaPipelines,
  hasPendingPrewarmedTiledProven,
  hasPrewarmedTiled,
  isJfaModeProven,
  loadJfaWgsl,
  markJfaModeProven,
  openErrorScopes,
  peekDeferredColorBleed,
  prepareJfaDevicePasses,
  prepareJfaFirstUpload,
  putReadyGpuColorTexture,
  selectAtlasMode,
  selectWorkgroupDimension,
  shouldUseTiledStrips,
  startAsyncJfaPipelines,
  supportsAsyncAtlasPipelines,
  supportsDirectStore as hasDirectStoreFeature,
  takeDeferredColorBleed,
  type AtlasDeviceLimitsLike,
  type AtlasErrorFilter,
  type AtlasModeKind,
  type CommonTextureLike,
  type DeferredColorBleed,
  type UsageGlobals,
} from './gpuCommon.js'
import type * as GpuColorBleedModule from './gpuColorBleed.js'
import type * as GpuMipmapsModule from './gpuMipmaps.js'
import type { ShapeRows } from './rasterize.js'
import { mipCount, type VanillaGpuDevice } from './vanillaGpuHelpers.js'

let cachedMipMod: typeof GpuMipmapsModule | undefined
let cachedBleedMod: typeof GpuColorBleedModule | undefined

const loadMipMod = (): Promise<typeof GpuMipmapsModule> =>
  cachedMipMod
    ? Promise.resolve(cachedMipMod)
    : import('./gpuMipmaps.js').then((m) => (cachedMipMod = m))

const loadBleedMod = (): Promise<typeof GpuColorBleedModule> =>
  cachedBleedMod
    ? Promise.resolve(cachedBleedMod)
    : import('./gpuColorBleed.js').then((m) => (cachedBleedMod = m))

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
      source: { source: HTMLCanvasElement; origin?: [number, number]; flipY: boolean },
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

const BLIT_WARMED_KEY = Symbol.for('ultraTextBlitWarmed')
const blitWarmedDevices = new WeakSet<object>()

/**
 * The first `copyExternalImageToTexture` into a format makes the browser compile the pipeline
 * its copy draws with, on the thread that runs the device's commands. A one-texel copy issues
 * that compile ahead of the atlas upload, which would otherwise wait for it.
 */
function warmBlitPipeline(device: AtlasDevice): boolean {
  const flagged = device as unknown as Record<symbol, unknown>
  if (flagged[BLIT_WARMED_KEY] || blitWarmedDevices.has(device)) return false
  blitWarmedDevices.add(device)
  try {
    flagged[BLIT_WARMED_KEY] = true
  } catch {
    // Non-extensible device object; WeakSet above still deduplicates.
  }
  const textures = (globalThis as UsageGlobals).GPUTextureUsage
  if (!textures || typeof ImageData !== 'function') return false
  // ImageData is not premultiplied, so a premultiplied destination makes the browser convert.
  // A device that rejects the copy only loses the head start: its error stays in the scope.
  const scoped = typeof device.pushErrorScope === 'function' && !!device.popErrorScope
  try {
    if (scoped) device.pushErrorScope('validation')
    try {
      const texture = device.createTexture({
        size: [1, 1],
        format: 'r8unorm',
        usage: textures.COPY_DST | textures.RENDER_ATTACHMENT,
      })
      device.queue.copyExternalImageToTexture(
        { source: new ImageData(1, 1) as unknown as HTMLCanvasElement, flipY: false },
        { texture, premultipliedAlpha: true },
        [1, 1],
      )
      texture.destroy()
    } finally {
      if (scoped) void device.popErrorScope().catch(() => undefined)
    }
    return true
  } catch {
    return false
  }
}

function startAsyncAtlasWithBlit(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
  mode: AtlasModeKind,
  strip: boolean,
) {
  const building = startAsyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
  warmBlitPipeline(device)
  device.queue.submit([])
  return building
}

const threeMipWarmPromises = new WeakMap<object, Promise<void> | true>()

interface PassUtilsLike {
  mipmapShaderModule?: unknown
  transferShaderModule?: unknown
  transferPipelines?: Record<string, unknown>
}

/**
 * Warms Three.js's `r8unorm` transfer/mipmap render pipeline via `createRenderPipelineAsync`
 * so `renderer.backend.generateMipmaps` does not trigger a synchronous pipeline stall.
 */
function warmThreeMipmapPipeline(renderer: WebGPURenderer): Promise<void> | undefined {
  const existing = threeMipWarmPromises.get(renderer)
  if (existing === true) return undefined
  if (existing) return existing
  const device = atlasDevice(renderer)
  const textureUtils = (
    renderer.backend as unknown as
      | { textureUtils?: { _getPassUtils?: () => PassUtilsLike | null | undefined } }
      | null
      | undefined
  )?.textureUtils
  if (
    !device ||
    typeof device.createRenderPipelineAsync !== 'function' ||
    typeof textureUtils?._getPassUtils !== 'function'
  ) {
    threeMipWarmPromises.set(renderer, true)
    return undefined
  }
  let passUtils: PassUtilsLike | null | undefined
  try {
    passUtils = textureUtils._getPassUtils()
  } catch {
    passUtils = undefined
  }
  const shaderModule = passUtils?.mipmapShaderModule ?? passUtils?.transferShaderModule
  const cache = passUtils?.transferPipelines
  if (!passUtils || !shaderModule || !cache || typeof cache !== 'object') {
    threeMipWarmPromises.set(renderer, true)
    return undefined
  }

  const isCompat = device.features?.has('core-features-and-limits') === false
  const isLegacyMipmap = !!passUtils.mipmapShaderModule && !passUtils.transferShaderModule
  // Compatibility devices may bind either '2d' or '2d-array' views depending on Three.js version.
  const dims = isCompat ? (['2d', '2d-array'] as const) : (['2d-array'] as const)
  const jobs: Promise<void>[] = []
  for (const dim of dims) {
    const key = isLegacyMipmap ? `r8unorm-${dim}` : `r8unorm-${dim}-false`
    if (cache[key] !== undefined) continue
    const entryPoint = `main_${dim.replace('-', '_')}`
    const descriptor = {
      label: `${isLegacyMipmap ? 'mipmap' : 'transfer'}-r8unorm-${dim}`,
      layout: 'auto',
      vertex: isLegacyMipmap
        ? { module: shaderModule }
        : { module: shaderModule, entryPoint: 'mainVS' },
      fragment: {
        module: shaderModule,
        entryPoint,
        targets: [{ format: 'r8unorm', ...(isLegacyMipmap ? {} : { writeMask: 0xf }) }],
      },
      ...(isLegacyMipmap
        ? {}
        : {
            primitive: {},
            multisample: { alphaToCoverageEnabled: false, count: 1, mask: 0xffffffff },
          }),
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
  if (!jobs.length) {
    threeMipWarmPromises.set(renderer, true)
    return undefined
  }
  const job = Promise.all(jobs).then(() => {
    threeMipWarmPromises.set(renderer, true)
  })
  threeMipWarmPromises.set(renderer, job)
  return job
}

/**
 * @internal Starts the native compile of the device's atlas passes ahead of its first atlas,
 * while the caller reads the DOM.
 */
export function prepareAtlasDevicePasses(
  device: AtlasDevice,
  pxRange?: number,
  mipmaps = false,
  signal?: AbortSignal,
  expectedTexels = 0,
  fallbackMipWarm?: () => void,
): void {
  if (signal?.aborted || !(device as Partial<AtlasDevice> | undefined)?.createShaderModule) return
  gpuAtlasDevices.add(device)
  const directStore = hasDirectStoreFeature(device.features)
  const workgroupDim = selectWorkgroupDimension(device.limits)
  if (mipmaps) {
    if (directStore && workgroupDim === CORE_WORKGROUP_DIMENSION) {
      void loadMipMod()
        .then((mipMod) => {
          if (signal?.aborted) return
          if (
            mipMod.canUseSpdMips(device as unknown as VanillaGpuDevice, directStore, workgroupDim)
          ) {
            return mipMod.prepareSpdMipPipelineAsync(device as unknown as VanillaGpuDevice)
          }
          fallbackMipWarm?.()
          return undefined
        })
        .catch(() => undefined)
    } else {
      fallbackMipWarm?.()
    }
  }
  const side = expectedTexels > 0 ? Math.ceil(Math.sqrt(expectedTexels)) : 0
  const mode = selectAtlasMode(directStore, pxRange, device.limits, side, side)
  const existing = getJfaDeviceCache(device, workgroupDim, directStore)
  const skipTiledAfterSep =
    mode === 'tiled12' && Boolean(existing?.built.sep12 ?? existing?.pending.sep12)
  const strip =
    !skipTiledAfterSep && expectedTexels > 0 && shouldUseTiledStrips(device, mode, side, side)
  const loading = skipTiledAfterSep ? null : loadJfaWgsl(device, directStore, mode)
  const run = () => {
    if (signal?.aborted) return
    const passes =
      !skipTiledAfterSep && prepareJfaDevicePasses(device, workgroupDim, directStore, mode, strip)
    if (warmBlitPipeline(device) || passes) device.queue.submit([])
  }
  if (loading) void loading.then(run, () => undefined)
  else run()
}

/**
 * @internal Starts the native compile of the renderer device's atlas passes ahead of its first
 * atlas, while the caller reads the DOM.
 */
export function prepareAtlasPasses(
  renderer: WebGPURenderer,
  pxRange?: number,
  mipmaps = false,
  signal?: AbortSignal,
  expectedTexels = 0,
): void {
  if (signal?.aborted) return
  const device = atlasDevice(renderer)
  if (!device) return
  prepareAtlasDevicePasses(device, pxRange, mipmaps, signal, expectedTexels, () => {
    void warmThreeMipmapPipeline(renderer)
  })
}

const provenMipDevices = new WeakSet<object>()

function generateBackendMipmaps(renderer: WebGPURenderer, texture: Texture): void {
  const backend = renderer.backend as unknown as
    | {
        generateMipmaps?: (texture: Texture) => void
        textureUtils?: { generateMipmaps?: (texture: Texture) => void }
      }
    | null
    | undefined
  if (typeof backend?.generateMipmaps === 'function') {
    backend.generateMipmaps(texture)
  } else if (typeof backend?.textureUtils?.generateMipmaps === 'function') {
    backend.textureUtils.generateMipmaps(texture)
  }
}

/**
 * @internal Regenerates the mips of an atlas texture from its level 0 with three's own mip
 * pass, as three does for a render target, after the submissions that wrote it.
 */
export function generateAtlasMips(
  renderer: WebGPURenderer,
  texture: Texture,
): Promise<void> | void {
  const warm = warmThreeMipmapPipeline(renderer)
  const device = atlasDevice(renderer)
  const run = () => {
    renderer.initTexture(texture)
    generateBackendMipmaps(renderer, texture)
  }
  if (!warm && device && provenMipDevices.has(device)) {
    run()
    return
  }
  return (async () => {
    if (warm) await warm
    if (!device || provenMipDevices.has(device)) {
      run()
      return
    }
    const scopes = openErrorScopes(device)
    let reported: Promise<string | null>
    try {
      run()
    } finally {
      reported = scopes.close()
    }
    const rejection = await reported
    if (rejection !== null) throw new Error(`buildGpuSdfAtlas: mip generation failed: ${rejection}`)
    provenMipDevices.add(device)
  })()
}

/** @internal The device behind a WebGPU-backend renderer, or `undefined`. */
export function atlasDevice(renderer: WebGPURenderer): AtlasDevice | undefined {
  return (renderer.backend as unknown as { device?: AtlasDevice } | null | undefined)?.device
}

function checkAtlasLimits(
  device: AtlasDevice,
  width: number,
  height: number,
  pxRange: number,
  directStore: boolean,
  mode: AtlasModeKind,
): void {
  checkCommonAtlasLimits(
    'buildGpuSdfAtlas',
    device.limits,
    width,
    height,
    edtRadius(pxRange),
    directStore,
    '; use atlasMode "cpu"',
    mode,
  )
}

async function runEncodeGpuSdf(
  device: AtlasDevice | undefined,
  raster: Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>,
  mipLevelCount: number,
  transientPatch: boolean,
  finish?: (encoder: AtlasEncoder, texture: AtlasGpuTexture) => void,
  onSubmitted?: (texture: AtlasGpuTexture) => void,
  extraTransient?: { destroy(): void }[],
  onDispatched?: (texture: AtlasGpuTexture) => void,
  getSpd?: boolean | (() => boolean),
  allowSkipValidation: boolean | (() => boolean) = true,
  prePrep?: Promise<unknown>,
  preferExistingStrip = false,
): Promise<AtlasGpuTexture | undefined> {
  const { width, height, pxRange, canvas } = raster
  const { GPUBufferUsage: buffers, GPUTextureUsage: textures } = globalThis as UsageGlobals
  if (!device?.createCommandEncoder || !buffers || !textures)
    throw new Error('buildGpuSdfAtlas: device cannot run the atlas passes')
  const radius = edtRadius(pxRange)
  const directStore = hasDirectStoreFeature(device.features)
  const mode = selectAtlasMode(directStore, pxRange, device.limits, width, height)
  checkAtlasLimits(device, width, height, pxRange, directStore, mode)
  const workgroupDim = selectWorkgroupDimension(device.limits)
  const preCache = preferExistingStrip
    ? getJfaDeviceCache(device, workgroupDim, directStore)
    : undefined
  const strip =
    shouldUseTiledStrips(device, mode, width, height) ||
    (preferExistingStrip &&
      mode === 'tiled12' &&
      !preCache?.built.tiled12 &&
      !preCache?.pending.tiled12 &&
      (Boolean(preCache?.stripBuilt ?? preCache?.stripPending) ||
        hasPrewarmedTiled(device, workgroupDim, directStore, mode, true)))
  const loading = loadJfaWgsl(device, directStore, mode)
  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  let targetTex: AtlasGpuTexture | undefined
  let resolvedOk = false
  let buildEnded = false
  let reported: Promise<string | null> | undefined
  const rejectPasses = (detail: string, cause?: unknown) =>
    new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${detail}`, { cause })
  try {
    let preparedUpload = prePrep
      ? prepareJfaFirstUpload(
          device,
          canvas,
          width,
          height,
          mode,
          workgroupDim,
          transient,
          textures,
          pool,
          strip,
        )
      : undefined
    if (loading || prePrep) await Promise.all([loading, prePrep])
    const useSpd = typeof getSpd === 'function' ? getSpd() : Boolean(getSpd)
    const cache =
      getJfaDeviceCache(device, workgroupDim, directStore) ??
      (hasPrewarmedTiled(device, workgroupDim, directStore, mode, strip)
        ? getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, false, strip)
        : undefined)
    if (
      hasPendingPrewarmedTiledProven(cache, mode) ||
      (useSpd && cachedMipMod?.hasPendingSpdProven(device as unknown as VanillaGpuDevice))
    ) {
      await Promise.resolve()
    }
    const skipValidationAwait =
      (typeof allowSkipValidation === 'function' ? allowSkipValidation() : allowSkipValidation) &&
      width * height <= 2_097_152 &&
      isJfaModeProven(cache, mode, strip) &&
      (!useSpd || Boolean(cachedMipMod?.isSpdProven(device as unknown as VanillaGpuDevice)))
    let prebuilt = strip ? cache?.stripBuilt : cache?.built[mode]
    const inFlight =
      (strip ? cache?.stripPending : cache?.pending[mode]) ??
      (!prebuilt && supportsAsyncAtlasPipelines(device, directStore)
        ? startAsyncAtlasWithBlit(device, workgroupDim, directStore, mode, strip)
        : undefined)
    const scopes = skipValidationAwait ? null : openErrorScopes(device)
    try {
      if (transientPatch) {
        const patchUsage =
          textures.COPY_SRC |
          (directStore ? (textures.STORAGE_BINDING ?? 0) : textures.RENDER_ATTACHMENT)
        targetTex = pool.uploadTexture(width, height, 'r8unorm', patchUsage) as AtlasGpuTexture
        transient.push(targetTex)
      } else {
        const outputUsage =
          textures.RENDER_ATTACHMENT |
          textures.TEXTURE_BINDING |
          textures.COPY_SRC |
          textures.COPY_DST |
          (directStore ? (textures.STORAGE_BINDING ?? 0) : 0)
        output = device.createTexture({
          size: [width, height],
          mipLevelCount,
          format: 'r8unorm',
          usage: outputUsage,
        })
        targetTex = output
      }
      if (!prebuilt && inFlight) {
        preparedUpload ??= prepareJfaFirstUpload(
          device,
          canvas,
          width,
          height,
          mode,
          workgroupDim,
          transient,
          textures,
          pool,
          strip,
        )
        try {
          prebuilt = await inFlight
        } catch (error: unknown) {
          throw rejectPasses(error instanceof Error ? error.message : String(error), error)
        }
      }
      const pipelines =
        prebuilt ?? getSyncJfaPipelines(device, workgroupDim, directStore, mode, strip)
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
        preparedUpload,
        strip,
      )
      finish?.(encoder, targetTex)
      if (extraTransient?.length) transient.push(...extraTransient)
      device.queue.submit([encoder.finish()])
      pool.resetRing()
      onSubmitted?.(targetTex)
    } finally {
      reported = scopes?.close()
    }
    onDispatched?.(targetTex)
    if (reported) {
      const rejection = await reported
      if (rejection !== null) {
        deleteJfaDeviceCache(device)
        throw rejectPasses(rejection)
      }
      if (
        typeof device.pushErrorScope === 'function' &&
        typeof device.popErrorScope === 'function'
      ) {
        markJfaModeProven(getJfaDeviceCache(device, workgroupDim, directStore), mode, strip)
        if (useSpd) cachedMipMod?.markSpdProven(device as unknown as VanillaGpuDevice)
      }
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
      reported?.catch(() => undefined)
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
  onDispatched?: (texture: AtlasGpuTexture) => void,
): Promise<AtlasGpuTexture> {
  return (await runEncodeGpuSdf(
    device,
    raster,
    mipLevelCount,
    false,
    finish,
    onSubmitted,
    extraTransient,
    onDispatched,
  ))!
}

export interface GpuColorPatchInput {
  readonly target: AtlasGpuTexture
  readonly white: Uint8ClampedArray
  readonly black: Uint8ClampedArray
  readonly width: number
  readonly height: number
  readonly pxRange: number
  readonly bandTop: number
  readonly colorPatchTop: number
  readonly runs: readonly { x: number; y: number; top: number; width: number; height: number }[]
  readonly encodeCpu: () => Uint8Array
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
 * @internal Encodes an incremental SDF (and optional colour-band) patch into live GPU textures
 * in one command submission, handling SPD/Three mipmaps and GPU colour bleed.
 */
export async function encodeGpuAtlasPatch(
  renderer: WebGPURenderer,
  target: Texture & { sourceTexture?: unknown },
  raster: Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>,
  atlasWidth: number,
  atlasHeight: number,
  runs: readonly { x: number; y: number; top: number; width: number; height: number }[],
  signal: AbortSignal,
  colorPatch?: GpuColorPatchInput,
): Promise<boolean> {
  const live = target.sourceTexture as AtlasGpuTexture | null | undefined
  if (!live) return false
  const device = atlasDevice(renderer)
  const checkSpd = Boolean(live.mipLevelCount > 1 && device)
  const directStore = checkSpd ? hasDirectStoreFeature(device!.features) : false
  const workgroupDim = checkSpd
    ? selectWorkgroupDimension(device!.limits)
    : CORE_WORKGROUP_DIMENSION
  const needsSpd = checkSpd && directStore && workgroupDim === CORE_WORKGROUP_DIMENSION
  const useBleed = Boolean(
    colorPatch &&
    device &&
    canUseGpuColorBleed(device.limits, colorPatch.width, colorPatch.height) &&
    (typeof device.createRenderPipelineAsync === 'function' ||
      typeof (device as { createRenderPipeline?: unknown }).createRenderPipeline === 'function'),
  )
  const colorMips = colorPatch?.target.mipLevelCount ?? 1
  const needColorMips = Boolean(colorPatch && colorMips > 1)
  const needMipMod = needsSpd || needColorMips
  let mipMod = needMipMod ? cachedMipMod : undefined
  let bleedMod = useBleed ? cachedBleedMod : undefined
  if ((needMipMod && !mipMod) || (useBleed && !bleedMod)) {
    ;[mipMod, bleedMod] = await Promise.all([
      needMipMod ? loadMipMod() : undefined,
      useBleed ? loadBleedMod() : undefined,
    ])
    signal.throwIfAborted()
  }
  const useSpd = Boolean(
    needsSpd &&
    mipMod?.canUseSpdMips(device as unknown as VanillaGpuDevice, directStore, workgroupDim),
  )
  if (device && (useSpd || bleedMod || needColorMips)) {
    const needSpdPrep =
      useSpd && !mipMod!.hasDeviceSpdMipPipeline(device as unknown as VanillaGpuDevice)
    const needBleedPrep = Boolean(bleedMod && !bleedMod.hasDeviceBleedPipelines(device))
    const needColorMipPrep =
      needColorMips && Boolean(mipMod && !mipMod.hasDeviceMipPipeline(device, 'rgba8unorm-srgb'))
    if (needSpdPrep || needBleedPrep || needColorMipPrep) {
      await Promise.all([
        needSpdPrep
          ? mipMod!.prepareSpdMipPipelineAsync(device as unknown as VanillaGpuDevice)
          : undefined,
        needBleedPrep ? bleedMod!.prepareBleedPipelinesAsync(device) : undefined,
        needColorMipPrep ? mipMod!.prepareMipPipelineAsync(device, 'rgba8unorm-srgb') : undefined,
      ])
      signal.throwIfAborted()
    }
  }
  const cpuColor = colorPatch && !bleedMod ? colorPatch.encodeCpu() : undefined
  const extraTransient: { destroy(): void }[] = []
  const pool = device ? getDeviceGpuPool(device) : undefined
  try {
    await runEncodeGpuSdf(
      device,
      raster,
      1,
      true,
      (encoder, patch) => {
        for (const run of runs) {
          encoder.copyTextureToTexture(
            { texture: patch, origin: [0, run.top] },
            { texture: live, origin: [run.x, run.y] },
            [run.width, run.height],
          )
        }
        if (useSpd && mipMod && device && pool) {
          let x0 = atlasWidth
          let y0 = atlasHeight
          let x1 = 0
          let y1 = 0
          for (const run of runs) {
            if (run.x < x0) x0 = run.x
            if (run.y < y0) y0 = run.y
            if (run.x + run.width > x1) x1 = run.x + run.width
            if (run.y + run.height > y1) y1 = run.y + run.height
          }
          mipMod.encodeSpdMipmapChain(
            device as unknown as VanillaGpuDevice,
            encoder,
            live,
            atlasWidth,
            atlasHeight,
            live.mipLevelCount,
            mipMod.getDeviceSpdMipPipeline(device as unknown as VanillaGpuDevice),
            pool,
            x1 > x0 && y1 > y0 ? { x0, y0, x1, y1 } : undefined,
          )
        }
        if (colorPatch && device) {
          if (bleedMod && pool) {
            bleedMod.encodeGpuColorBleedPatch(
              device,
              encoder,
              colorPatch,
              pool,
              extraTransient,
              colorPatch.target,
              colorPatch.bandTop,
              colorPatch.colorPatchTop,
              colorPatch.runs,
              mipMod,
            )
          } else if (cpuColor) {
            const queue = device.queue as unknown as {
              writeTexture?(
                dest: {
                  texture: AtlasGpuTexture
                  mipLevel?: number
                  origin?: [number, number, number]
                },
                data: Uint8Array,
                layout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
                size: [number, number, number],
              ): void
            }
            if (typeof queue.writeTexture === 'function') {
              for (const run of colorPatch.runs) {
                queue.writeTexture(
                  {
                    texture: colorPatch.target,
                    mipLevel: 0,
                    origin: [run.x, run.y - colorPatch.bandTop, 0],
                  },
                  cpuColor,
                  {
                    offset: (run.top - colorPatch.colorPatchTop) * colorPatch.width * 4,
                    bytesPerRow: colorPatch.width * 4,
                    rowsPerImage: run.height,
                  },
                  [run.width, run.height, 1],
                )
              }
            }
            if (needColorMips) {
              mipMod?.encodeMipmapChain(
                device,
                encoder,
                colorPatch.target,
                colorMips,
                'rgba8unorm-srgb',
              )
            }
          }
        }
      },
      undefined,
      extraTransient,
      undefined,
      useSpd,
      !bleedMod,
      undefined,
      true,
    )
  } catch {
    if (useSpd && mipMod && device) {
      mipMod.clearDeviceMipPipelines(device as unknown as VanillaGpuDevice)
    }
    return false
  }
  if (live.mipLevelCount > 1 && !useSpd) {
    const mips = generateAtlasMips(renderer, target)
    if (mips) await mips
  }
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
  if (!(renderer as { initialized?: boolean }).initialized) await renderer.init()
  const backend = renderer.backend as unknown
  if (
    typeof (WebGPUBackend as unknown) === 'function'
      ? !(backend instanceof WebGPUBackend)
      : (backend as { isWebGPUBackend?: boolean } | null | undefined)?.isWebGPUBackend !== true
  ) {
    throw new Error('buildGpuSdfAtlas: requires the WebGPU backend; use mode "cpu"')
  }
  const { width, height } = raster
  const mipmaps = options.mipmaps === true
  const levels = mipCount(width, height, mipmaps)
  const { shapeTop } = raster as RasterAtlas & ShapeRows
  const maxAnisotropy = mipmaps ? renderer.getMaxAnisotropy() : 1
  const wrapAtlas = (gpuTexture: AtlasGpuTexture, disableAutoMipmaps = false) => {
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
      if (disableAutoMipmaps) {
        ;(texture as Texture & { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate = false
      }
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
  if (device) gpuAtlasDevices.add(device)
  const rawBleed =
    raster.colorBand && device ? peekDeferredColorBleed(raster.colorBand.data) : undefined
  const bleed: DeferredColorBleed | undefined =
    rawBleed && device && canUseGpuColorBleed(device.limits, rawBleed.width, rawBleed.height)
      ? rawBleed
      : undefined

  const directStore = device ? hasDirectStoreFeature(device.features) : false
  const workgroupDim = selectWorkgroupDimension(device?.limits)
  const mode = device
    ? selectAtlasMode(directStore, raster.pxRange, device.limits, width, height)
    : undefined
  const strip = Boolean(device && mode && shouldUseTiledStrips(device, mode, width, height))
  const mayUseSpd = mipmaps && !!device && directStore && workgroupDim === CORE_WORKGROUP_DIMENSION
  const mipWarm = mipmaps && !mayUseSpd ? warmThreeMipmapPipeline(renderer) : undefined
  const prep: {
    bleedMod?: typeof GpuColorBleedModule
    mipMod?: typeof GpuMipmapsModule
    useSpd: boolean
  } =
    !bleed &&
    mayUseSpd &&
    cachedMipMod?.canUseSpdMips(device as unknown as VanillaGpuDevice, directStore, workgroupDim) &&
    cachedMipMod.hasDeviceSpdMipPipeline(device as unknown as VanillaGpuDevice)
      ? { mipMod: cachedMipMod, useSpd: true }
      : { useSpd: false }
  const prePrep = prep.useSpd
    ? undefined
    : bleed || mayUseSpd
      ? Promise.all([
          bleed
            ? loadBleedMod().then(async (mod) => {
                await mod.prepareBleedPipelinesAsync(device!)
                prep.bleedMod = mod
              })
            : undefined,
          mipmaps
            ? loadMipMod().then(async (mod) => {
                prep.mipMod = mod
                prep.useSpd =
                  mayUseSpd &&
                  mod.canUseSpdMips(
                    device as unknown as VanillaGpuDevice,
                    directStore,
                    workgroupDim,
                  )
                await Promise.all([
                  !prep.useSpd ? (mipWarm ?? warmThreeMipmapPipeline(renderer)) : undefined,
                  prep.useSpd
                    ? mod.prepareSpdMipPipelineAsync(device as unknown as VanillaGpuDevice)
                    : undefined,
                  bleed ? mod.prepareMipPipelineAsync(device!, 'rgba8unorm-srgb') : undefined,
                ])
              })
            : undefined,
        ])
      : mipWarm
  if (prePrep && device?.createShaderModule && supportsAsyncAtlasPipelines(device, directStore)) {
    const l = loadJfaWgsl(device, directStore, mode!)
    const run = () =>
      void startAsyncAtlasWithBlit(device, workgroupDim, directStore, mode!, strip).catch(
        () => undefined,
      )
    if (l) l.then(run, () => undefined)
    else run()
  }
  const extraTransient: { destroy(): void }[] = []
  let colorGpuTex: CommonTextureLike | undefined
  const finishAtlas = (encoder: AtlasEncoder, targetTex: AtlasGpuTexture) => {
    const pool = getDeviceGpuPool(device!)
    if (bleed && prep.bleedMod) {
      colorGpuTex = prep.bleedMod.encodeGpuColorBleed(
        device!,
        encoder,
        bleed,
        pool,
        extraTransient,
        prep.mipMod,
      )
    }
    if (prep.useSpd && levels > 1 && prep.mipMod) {
      prep.mipMod.encodeSpdMipmapChain(
        device as unknown as VanillaGpuDevice,
        encoder,
        targetTex,
        width,
        height,
        levels,
        prep.mipMod.getDeviceSpdMipPipeline(device as unknown as VanillaGpuDevice),
        pool,
      )
    }
  }
  let wrapped: ReturnType<typeof wrapAtlas> | undefined
  const runMipsOnSubmit =
    !mipmaps || prep.useSpd
      ? undefined
      : (candidate: AtlasGpuTexture) => {
          if (prep.useSpd) return
          wrapped = wrapAtlas(candidate)
          renderer.initTexture(wrapped.atlas.texture)
          generateBackendMipmaps(renderer, wrapped.atlas.texture)
        }
  const stageProvisional = onProvisional
    ? (candidate: AtlasGpuTexture) => {
        if (bleed || (mipmaps && !prep.useSpd)) return
        wrapped = wrapAtlas(candidate, prep.useSpd)
        onProvisional(wrapped.atlas)
      }
    : undefined
  let gpuTexture: AtlasGpuTexture
  try {
    gpuTexture = (await runEncodeGpuSdf(
      device,
      raster,
      levels,
      false,
      finishAtlas,
      runMipsOnSubmit,
      extraTransient,
      stageProvisional,
      () => prep.useSpd,
      () => !bleed && !(mipmaps && !prep.useSpd && !(device && provenMipDevices.has(device))),
      prePrep,
    ))!
  } catch (error) {
    prePrep?.catch(() => undefined)
    if (wrapped) {
      wrapped.markGpuDestroyed()
      wrapped.atlas.dispose()
    }
    if (prep.useSpd && device && prep.mipMod) {
      prep.mipMod.clearDeviceMipPipelines(device as unknown as VanillaGpuDevice)
    }
    colorGpuTex?.destroy()
    throw error
  }
  if (mipmaps && !prep.useSpd && device) provenMipDevices.add(device)
  if (colorGpuTex && raster.colorBand) {
    takeDeferredColorBleed(raster.colorBand.data)
    putReadyGpuColorTexture(raster.colorBand.data, colorGpuTex)
  }
  return wrapped ? wrapped.atlas : wrapAtlas(gpuTexture, prep.useSpd).atlas
}
