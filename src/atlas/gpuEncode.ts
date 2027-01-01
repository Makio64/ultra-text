import {
  ExternalTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu'
import type { BuildSdfAtlasOptions, RasterAtlas, SdfAtlas } from '../types.js'
import { offerGpuField } from './atlasField.js'
import { gpuAtlasDevices } from './coldAtlas.js'
import {
  checkCommonAtlasLimits,
  compileJfaPasses,
  CORE_WORKGROUP_DIMENSION,
  deleteJfaDeviceCache,
  getJfaDeviceCache,
  knownJfaPasses,
  mipCount,
  openErrorScopes,
  putReadyGpuColorTexture,
  selectJfaPasses,
  takeDeferredColorBleed,
  usableColorBleed,
  type CommonTextureLike,
  type UsageGlobals,
} from './gpuCommon.js'
import { encodeJfaWork, getDeviceGpuPool, prepareJfaFirstUpload } from './gpuUpload.js'
import type * as GpuColorBleedModule from './gpuColorBleed.js'
import type { ShapeRows } from './rasterize.js'
import type { VanillaGpuDevice } from './vanillaGpuHelpers.js'

import {
  atlasDevice,
  cachedMipMod,
  loadMipMod,
  startAtlasPasses,
  warmThreeMipmapPipeline,
  type AtlasDevice,
  type AtlasEncoder,
  type AtlasGpuTexture,
} from './gpuAtlas.js'

export let cachedBleedMod: typeof GpuColorBleedModule | undefined
export const loadBleedMod = (): Promise<typeof GpuColorBleedModule> =>
  cachedBleedMod
    ? Promise.resolve(cachedBleedMod)
    : import('./gpuColorBleed.js').then((m) => (cachedBleedMod = m))

const provenMipDevices = new WeakSet<object>()

interface MipmapMaker {
  generateMipmaps?(texture: Texture): void
}

function generateBackendMipmaps(renderer: WebGPURenderer, texture: Texture): void {
  const backend = renderer.backend as unknown as
    (MipmapMaker & { textureUtils?: MipmapMaker }) | null | undefined
  const maker = backend?.generateMipmaps ? backend : backend?.textureUtils
  maker?.generateMipmaps?.(texture)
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
  const isProven = () => device && provenMipDevices.has(device)
  if (!warm && isProven()) {
    run()
    return
  }
  return (async () => {
    await warm
    if (!device || isProven()) {
      run()
      return
    }
    const closeScopes = openErrorScopes(device)
    let reported: Promise<string | null>
    try {
      run()
    } finally {
      reported = closeScopes()
    }
    const rejection = await reported
    if (rejection !== null) throw new Error(`buildGpuSdfAtlas: mip generation failed: ${rejection}`)
    provenMipDevices.add(device)
  })()
}

export async function runEncodeGpuSdf(
  device: AtlasDevice | undefined,
  raster: Pick<RasterAtlas, 'canvas' | 'width' | 'height' | 'pxRange'>,
  mipLevelCount: number,
  /** Write a pooled texture that `finish` copies from, not a new one that is returned. */
  isPatch: boolean,
  /** Adds commands before the submission, and scratch that is released after it. */
  finish?: (
    encoder: AtlasEncoder,
    texture: AtlasGpuTexture,
    transient: { destroy(): void }[],
  ) => void,
  onSubmitted?: (texture: AtlasGpuTexture) => void,
  onDispatched?: (texture: AtlasGpuTexture) => void,
  /** Whether `finish` encodes the compute mip pass. Asked after `prePrep`. */
  getSpd?: () => boolean,
  /** Whether `finish` encodes passes that may still fail on this device. */
  isUnproven = false,
  prePrep?: Promise<unknown>,
): Promise<AtlasGpuTexture | undefined> {
  const { width, height, pxRange } = raster
  const { GPUBufferUsage: buffers, GPUTextureUsage: textures } = globalThis as UsageGlobals
  if (!device?.createCommandEncoder || !buffers || !textures)
    throw new Error('buildGpuSdfAtlas: device cannot run the atlas passes')
  const cache = getJfaDeviceCache(device)
  const { directStore } = cache
  let key = selectJfaPasses(device, cache, pxRange, width, height)
  checkCommonAtlasLimits(
    'buildGpuSdfAtlas',
    device.limits,
    width,
    height,
    pxRange,
    directStore,
    key,
    '; use atlasMode "cpu"',
  )
  // A small patch compiles nothing if the device has the strip pass alone.
  if (
    isPatch &&
    key === 'tiled12' &&
    !cache.passes.tiled12 &&
    knownJfaPasses(device, cache, 'tiledStrip')
  ) {
    key = 'tiledStrip'
  }
  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  const rejectPasses = (detail: string, cause?: unknown) =>
    new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${detail}`, { cause })
  try {
    const upload = () =>
      prepareJfaFirstUpload(device, raster, cache, key, transient, textures, pool)
    let preparedUpload = prePrep && upload()
    if (prePrep) await prePrep
    const useSpd = getSpd?.()
    const spdDevice = device as unknown as VanillaGpuDevice
    const passes = startAtlasPasses(device, cache, key)
    if (passes?.proving || (useSpd && cachedMipMod?.spdWaiting(spdDevice))) await Promise.resolve()
    // Error scopes cost a round trip, which work that ran before on this device can do without.
    const isProven =
      !isUnproven &&
      width * height <= 2_097_152 &&
      passes?.proven &&
      (useSpd
        ? cachedMipMod?.isSpdProven(spdDevice)
        : mipLevelCount < 2 || provenMipDevices.has(device))
    const openScopes = () => (isProven ? undefined : openErrorScopes(device))
    let built = passes?.built
    let uploadReport: Promise<string | null> | undefined
    if (passes && !built) {
      if (!preparedUpload) {
        // Device error scopes are a stack. Keep the upload concurrent with compilation,
        // but pop its scopes before yielding to another build on the same device.
        const closeScopes = openScopes()
        try {
          preparedUpload = upload()
        } finally {
          uploadReport = closeScopes?.()
        }
      }
      try {
        built = await passes.pending
      } catch (error: unknown) {
        throw rejectPasses(error instanceof Error ? error.message : String(error), error)
      }
    }
    let reported: Promise<string | null> | undefined
    let target: AtlasGpuTexture
    const closeScopes = openScopes()
    try {
      const storage = directStore ? textures.STORAGE_BINDING! : 0
      if (isPatch) {
        const usage = textures.COPY_SRC | (storage || textures.RENDER_ATTACHMENT)
        target = pool.uploadTexture(width, height, 'r8unorm', usage) as AtlasGpuTexture
        transient.push(target)
      } else {
        target = output = device.createTexture({
          size: [width, height],
          mipLevelCount,
          format: 'r8unorm',
          usage:
            textures.RENDER_ATTACHMENT |
            textures.TEXTURE_BINDING |
            textures.COPY_SRC |
            textures.COPY_DST |
            storage,
        })
      }
      const encoder = device.createCommandEncoder()
      encodeJfaWork(
        device,
        encoder,
        raster,
        cache,
        key,
        built ?? compileJfaPasses(device, cache, key).built!,
        target,
        transient,
        buffers,
        textures,
        pool,
        preparedUpload,
      )
      finish?.(encoder, target, transient)
      device.queue.submit([encoder.finish()])
      pool.resetRing()
      onSubmitted?.(target)
    } finally {
      reported = closeScopes?.()
    }
    onDispatched?.(target)
    if (reported) {
      const rejection = (await reported) ?? (await uploadReport)
      if (rejection != null) {
        deleteJfaDeviceCache(device)
        throw rejectPasses(rejection)
      }
      if (device.pushErrorScope) {
        cache.passes[key]!.proven = true
        if (useSpd) cachedMipMod?.markSpdProven(spdDevice)
      }
    }
    pool.endBuild(transient, retainPool)
    return output
  } catch (error) {
    pool.endBuild(transient, false, true)
    output?.destroy()
    throw error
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
  finish?: Parameters<typeof runEncodeGpuSdf>[4],
): Promise<AtlasGpuTexture> {
  return (await runEncodeGpuSdf(device, raster, mipLevelCount, false, finish))!
}

// The atlas can outlive its source. Keeping dispose in the encoder closure
// would retain its provisional geometry callback, including the captured DOM.
function textureRelease(texture: Texture, gpuTexture: AtlasGpuTexture | undefined) {
  let disposed = false
  return {
    dispose: (): void => {
      if (disposed) return
      disposed = true
      try {
        texture.dispose()
      } finally {
        gpuTexture?.destroy()
      }
    },
    /** A build that fails destroys the GPU texture itself. */
    markGpuDestroyed: (): void => {
      gpuTexture = undefined
    },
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
  if (!(renderer as { initialized?: boolean }).initialized) await renderer.init()
  const device = atlasDevice(renderer)
  if (!device || !(renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend)
    throw new Error('buildGpuSdfAtlas: requires the WebGPU backend; use mode "cpu"')
  const { width, height, pxRange, bakeSize, glyphs, colorBand, shapeTop } = raster as RasterAtlas &
    ShapeRows
  const mipmaps = options.mipmaps === true
  const levels = mipCount(width, height, mipmaps)
  const maxAnisotropy = mipmaps ? renderer.getMaxAnisotropy() : 1
  const wrapAtlas = (gpuTexture: AtlasGpuTexture) => {
    const texture = new ExternalTexture(gpuTexture)
    const { dispose, markGpuDestroyed } = textureRelease(texture, gpuTexture)
    ;(texture as { image: unknown }).image = { width, height }
    texture.name = 'ultra-text SDF atlas'
    texture.format = RedFormat
    texture.colorSpace = NoColorSpace
    texture.generateMipmaps = mipmaps
    if (useSpd) {
      ;(texture as Texture & { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate = false
    }
    texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
    texture.magFilter = LinearFilter
    texture.anisotropy = Math.min(Math.max(1, options.anisotropy ?? 1), maxAnisotropy)
    if (shapeTop !== undefined) texture.userData['ultraShapeTop'] = shapeTop
    if (!colorBand && !mipmaps) offerGpuField(texture, renderer, gpuTexture, markGpuDestroyed)
    const atlas: SdfAtlas = {
      ...(shapeTop === undefined ? {} : { shapeTop }),
      texture,
      width,
      height,
      pxRange,
      bakeSize,
      glyphs,
      mode: 'gpu',
      dispose,
    }
    return { atlas, markGpuDestroyed }
  }

  gpuAtlasDevices.add(device)
  const spdDevice = device as unknown as VanillaGpuDevice
  const bleed = usableColorBleed(device, colorBand)
  const cache = getJfaDeviceCache(device)
  const mayUseSpd = mipmaps && cache.directStore && cache.workgroupDim === CORE_WORKGROUP_DIMENSION
  const mipWarm = mipmaps && !mayUseSpd ? warmThreeMipmapPipeline(renderer) : undefined
  let useSpd = !bleed && mayUseSpd && Boolean(cachedMipMod?.hasSpdMips(spdDevice))
  const prePrep =
    !useSpd && (bleed || mayUseSpd)
      ? Promise.all([
          bleed && loadBleedMod().then((mod) => mod.prepareBleed(device)),
          mipmaps &&
            loadMipMod().then((mod) => {
              useSpd = mod.canUseSpdMips(spdDevice, cache)
              return Promise.all([
                useSpd
                  ? mod.prepareSpdMips(spdDevice)
                  : (mipWarm ?? warmThreeMipmapPipeline(renderer)),
                bleed && mod.prepareMipPipelineAsync(device, 'rgba8unorm-srgb'),
              ])
            }),
        ])
      : mipWarm
  if (prePrep) {
    startAtlasPasses(device, cache, selectJfaPasses(device, cache, pxRange, width, height))
  }
  let colorTexture: CommonTextureLike | undefined
  let wrapped: ReturnType<typeof wrapAtlas> | undefined
  try {
    const gpuTexture = await runEncodeGpuSdf(
      device,
      raster,
      levels,
      false,
      (encoder, target, transient) => {
        const pool = getDeviceGpuPool(device)
        colorTexture =
          bleed &&
          cachedBleedMod!.encodeGpuColorBleed(
            device,
            encoder,
            bleed,
            pool,
            transient,
            mipmaps ? cachedMipMod : undefined,
          )
        if (useSpd) {
          const mipMod = cachedMipMod!
          const spd = mipMod.getSpdMips(spdDevice)
          mipMod.encodeSpdMips(spdDevice, encoder, target, width, height, levels, spd, pool)
        }
      },
      (submitted) => {
        if (!mipmaps || useSpd) return
        wrapped = wrapAtlas(submitted)
        renderer.initTexture(wrapped.atlas.texture)
        generateBackendMipmaps(renderer, wrapped.atlas.texture)
      },
      (dispatched) => {
        if (!onProvisional || bleed || (mipmaps && !useSpd)) return
        wrapped = wrapAtlas(dispatched)
        onProvisional(wrapped.atlas)
      },
      () => useSpd,
      Boolean(bleed),
      prePrep,
    )
    wrapped ??= wrapAtlas(gpuTexture!)
  } catch (error) {
    prePrep?.catch(() => undefined)
    if (wrapped) {
      wrapped.markGpuDestroyed()
      wrapped.atlas.dispose()
    }
    if (useSpd) cachedMipMod!.clearDeviceMipPipelines(spdDevice)
    colorTexture?.destroy()
    throw error
  }
  if (mipmaps && !useSpd) provenMipDevices.add(device)
  if (colorTexture && colorBand) {
    takeDeferredColorBleed(colorBand.data)
    putReadyGpuColorTexture(colorBand.data, colorTexture)
  }
  return wrapped.atlas
}
