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
  getJfaDeviceCache,
  getOrCreateJfaDeviceCache,
  getSyncJfaPipelines,
  hasPendingPrewarmedTiledProven,
  hasPrewarmedTiled,
  isJfaModeProven,
  loadJfaWgsl,
  markJfaModeProven,
  mipCount,
  openErrorScopes,
  peekDeferredColorBleed,
  putReadyGpuColorTexture,
  selectAtlasMode,
  selectWorkgroupDimension,
  shouldUseTiledStrips,
  supportsAsyncAtlasPipelines,
  supportsDirectStore as hasDirectStoreFeature,
  takeDeferredColorBleed,
  type AtlasModeKind,
  type CommonTextureLike,
  type DeferredColorBleed,
  type UsageGlobals,
} from './gpuCommon.js'
import { encodeJfaWork, getDeviceGpuPool, prepareJfaFirstUpload } from './gpuUpload.js'
import type * as GpuColorBleedModule from './gpuColorBleed.js'
import type * as GpuMipmapsModule from './gpuMipmaps.js'
import type { ShapeRows } from './rasterize.js'
import type { VanillaGpuDevice } from './vanillaGpuHelpers.js'

import {
  atlasDevice,
  cachedMipMod,
  loadMipMod,
  startAsyncAtlasWithBlit,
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

export async function runEncodeGpuSdf(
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
      (Boolean(preCache?.built.tiledStrip ?? preCache?.pending.tiledStrip) ||
        hasPrewarmedTiled(device, workgroupDim, directStore, mode, true)))
  const loading = loadJfaWgsl(device, directStore, mode)
  const pool = getDeviceGpuPool(device)
  const retainPool = pool.beginBuild()
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  let targetTex: AtlasGpuTexture | undefined
  let buildEnded = false
  let reported: Promise<string | null> | undefined
  const rejectPasses = (detail: string, cause?: unknown) =>
    new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${detail}`, { cause })
  try {
    const upload = () =>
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
        strip,
      )
    let preparedUpload = prePrep ? upload() : undefined
    if (loading || prePrep) await Promise.all([loading, prePrep])
    const useSpd = typeof getSpd === 'function' ? getSpd() : Boolean(getSpd)
    const cache =
      getJfaDeviceCache(device, workgroupDim, directStore) ??
      (hasPrewarmedTiled(device, workgroupDim, directStore, mode, strip)
        ? getOrCreateJfaDeviceCache(device, workgroupDim, directStore, mode, strip)
        : undefined)
    if (
      hasPendingPrewarmedTiledProven(cache, mode) ||
      (useSpd && cachedMipMod?.spdWaiting(device as unknown as VanillaGpuDevice))
    ) {
      await Promise.resolve()
    }
    const skipValidationAwait =
      (typeof allowSkipValidation === 'function' ? allowSkipValidation() : allowSkipValidation) &&
      width * height <= 2_097_152 &&
      isJfaModeProven(cache, mode, strip) &&
      (!useSpd || Boolean(cachedMipMod?.isSpdProven(device as unknown as VanillaGpuDevice)))
    const key = strip ? 'tiledStrip' : mode
    let prebuilt = cache?.built[key]
    const inFlight =
      cache?.pending[key] ??
      (!prebuilt && supportsAsyncAtlasPipelines(device, directStore)
        ? startAsyncAtlasWithBlit(device, workgroupDim, directStore, mode, strip)
        : undefined)
    let uploadReport: Promise<string | null> | undefined
    if (!prebuilt && inFlight) {
      if (!preparedUpload) {
        // Device error scopes are a stack. Keep the upload concurrent with compilation,
        // but pop its scopes before yielding to another build on the same device.
        const scopes = skipValidationAwait ? null : openErrorScopes(device)
        try {
          preparedUpload = upload()
        } finally {
          uploadReport = scopes?.close()
        }
      }
      try {
        prebuilt = await inFlight
      } catch (error: unknown) {
        throw rejectPasses(error instanceof Error ? error.message : String(error), error)
      }
    }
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
      try {
        finish?.(encoder, targetTex)
      } finally {
        if (extraTransient?.length) {
          transient.push(...extraTransient)
          extraTransient.length = 0
        }
      }
      device.queue.submit([encoder.finish()])
      pool.resetRing()
      onSubmitted?.(targetTex)
    } finally {
      reported = scopes?.close()
    }
    onDispatched?.(targetTex)
    if (reported) {
      const rejection = (await reported) ?? (uploadReport && (await uploadReport))
      if (rejection != null) {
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
    buildEnded = true
    pool.endBuild(transient, retainPool, false)
    const retained = output
    output = undefined
    return retained
  } finally {
    if (!buildEnded) {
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

// The atlas can outlive its source. Keeping dispose in the encoder closure
// would retain its provisional geometry callback, including the captured DOM.
function textureRelease(texture: Texture, gpuTexture: AtlasGpuTexture) {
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
  return {
    dispose,
    markGpuDestroyed: () => {
      gpuDestroyed = true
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
    const { dispose, markGpuDestroyed } = textureRelease(texture, gpuTexture)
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
    return { atlas, markGpuDestroyed }
  }

  const device = atlasDevice(renderer)
  if (device) gpuAtlasDevices.add(device)
  const rawBleed =
    raster.colorBand && device ? peekDeferredColorBleed(raster.colorBand.data) : undefined
  const bleed: DeferredColorBleed | undefined =
    rawBleed && device && canUseGpuColorBleed(device.limits, rawBleed.width, rawBleed.height)
      ? rawBleed
      : undefined

  // Only optional passes need device selection before runEncodeGpuSdf.
  const preparePasses = mipmaps || !!bleed
  const directStore = preparePasses && !!device && hasDirectStoreFeature(device.features)
  const workgroupDim = preparePasses
    ? selectWorkgroupDimension(device?.limits)
    : CORE_WORKGROUP_DIMENSION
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
    cachedMipMod.hasSpdMips(device as unknown as VanillaGpuDevice)
      ? { mipMod: cachedMipMod, useSpd: true }
      : { useSpd: false }
  const prePrep = prep.useSpd
    ? undefined
    : bleed || mayUseSpd
      ? Promise.all([
          bleed
            ? loadBleedMod().then(async (mod) => {
                await mod.prepareBleed(device!)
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
                    ? mod.prepareSpdMips(device as unknown as VanillaGpuDevice)
                    : undefined,
                  bleed ? mod.prepareMipPipelineAsync(device!, 'rgba8unorm-srgb') : undefined,
                ])
              })
            : undefined,
        ])
      : mipWarm
  if (prePrep && device?.createShaderModule && supportsAsyncAtlasPipelines(device, directStore)) {
    const mode = selectAtlasMode(directStore, raster.pxRange, device.limits, width, height)
    const strip = shouldUseTiledStrips(device, mode, width, height)
    const l = loadJfaWgsl(device, directStore, mode)
    const run = () =>
      void startAsyncAtlasWithBlit(device, workgroupDim, directStore, mode, strip).catch(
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
      prep.mipMod.encodeSpdMips(
        device as unknown as VanillaGpuDevice,
        encoder,
        targetTex,
        width,
        height,
        levels,
        prep.mipMod.getSpdMips(device as unknown as VanillaGpuDevice),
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
