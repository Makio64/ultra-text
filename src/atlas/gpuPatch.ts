// Only the incremental atlas append path needs to copy patches into live textures.
import type { Texture, WebGPURenderer } from 'three/webgpu'
import type { RasterAtlas } from '../types.js'
import {
  atlasDevice,
  cachedMipMod,
  loadMipMod,
  type AtlasDevice,
  type AtlasEncoder,
  type AtlasGpuTexture,
} from './gpuAtlas.js'
import {
  canUseGpuColorBleed,
  CORE_WORKGROUP_DIMENSION,
  selectWorkgroupDimension,
  supportsDirectStore as hasDirectStoreFeature,
} from './gpuCommon.js'
import { cachedBleedMod, generateAtlasMips, loadBleedMod, runEncodeGpuSdf } from './gpuEncode.js'
import { getDeviceGpuPool } from './gpuUpload.js'
import type { VanillaGpuDevice } from './vanillaGpuHelpers.js'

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
            if (typeof queue.writeTexture !== 'function') {
              throw new Error('encodeGpuAtlasPatch: device queue cannot write colour patch')
            }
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
    try {
      const mips = generateAtlasMips(renderer, target)
      if (mips) await mips
    } catch {
      return false
    }
  }
  return true
}
