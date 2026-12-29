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
import { canUseGpuColorBleed, CORE_WORKGROUP_DIMENSION, getJfaDeviceCache } from './gpuCommon.js'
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
  const device = atlasDevice(renderer)
  if (!live || !device) return false
  const spdDevice = device as unknown as VanillaGpuDevice
  const cache = getJfaDeviceCache(device)
  const mayUseSpd =
    live.mipLevelCount > 1 && cache.directStore && cache.workgroupDim === CORE_WORKGROUP_DIMENSION
  const useBleed =
    colorPatch !== undefined &&
    canUseGpuColorBleed(device.limits, colorPatch.width, colorPatch.height)
  const colorMips = colorPatch?.target.mipLevelCount ?? 1
  const needMipMod = mayUseSpd || colorMips > 1
  if ((needMipMod && !cachedMipMod) || (useBleed && !cachedBleedMod)) {
    await Promise.all([needMipMod && loadMipMod(), useBleed && loadBleedMod()])
    signal.throwIfAborted()
  }
  const mipMod = needMipMod ? cachedMipMod : undefined
  const bleedMod = useBleed ? cachedBleedMod : undefined
  const useSpd = mayUseSpd && mipMod!.canUseSpdMips(spdDevice, cache)
  const compiling = [
    useSpd && !mipMod!.hasSpdMips(spdDevice) && mipMod!.prepareSpdMips(spdDevice),
    bleedMod && !bleedMod.hasDeviceBleedPipelines(device) && bleedMod.prepareBleed(device),
    colorMips > 1 &&
      !mipMod!.hasDeviceMipPipeline(device, 'rgba8unorm-srgb') &&
      mipMod!.prepareMipPipelineAsync(device, 'rgba8unorm-srgb'),
  ].filter(Boolean) as Promise<void>[]
  if (compiling.length) {
    await Promise.all(compiling)
    signal.throwIfAborted()
  }
  const cpuColor = bleedMod ? undefined : colorPatch?.encodeCpu()
  const pool = getDeviceGpuPool(device)
  try {
    await runEncodeGpuSdf(
      device,
      raster,
      1,
      true,
      (encoder, patch, transient) => {
        let x0 = atlasWidth
        let y0 = atlasHeight
        let x1 = 0
        let y1 = 0
        for (const { x, y, top, width, height } of runs) {
          encoder.copyTextureToTexture(
            { texture: patch, origin: [0, top] },
            { texture: live, origin: [x, y] },
            [width, height],
          )
          x0 = Math.min(x0, x)
          y0 = Math.min(y0, y)
          x1 = Math.max(x1, x + width)
          y1 = Math.max(y1, y + height)
        }
        if (useSpd) {
          mipMod!.encodeSpdMips(
            spdDevice,
            encoder,
            live,
            atlasWidth,
            atlasHeight,
            live.mipLevelCount,
            mipMod!.getSpdMips(spdDevice),
            pool,
            x1 > x0 && y1 > y0 ? { x0, y0, x1, y1 } : undefined,
          )
        }
        if (!colorPatch) return
        const { target: texture, bandTop, colorPatchTop, runs: colorRuns } = colorPatch
        if (bleedMod) {
          bleedMod.encodeGpuColorBleedPatch(
            device,
            encoder,
            colorPatch,
            pool,
            transient,
            texture,
            bandTop,
            colorPatchTop,
            colorRuns,
            mipMod,
          )
          return
        }
        const queue = device.queue as unknown as {
          writeTexture(
            dest: { texture: AtlasGpuTexture; origin?: [number, number] },
            data: Uint8Array,
            layout: { offset?: number; bytesPerRow: number },
            size: [number, number],
          ): void
        }
        const bytesPerRow = colorPatch.width * 4
        for (const { x, y, top, width, height } of colorRuns) {
          queue.writeTexture(
            { texture, origin: [x, y - bandTop] },
            cpuColor!,
            { offset: (top - colorPatchTop) * bytesPerRow, bytesPerRow },
            [width, height],
          )
        }
        if (colorMips > 1) {
          mipMod!.encodeMipmapChain(device, encoder, texture, colorMips, 'rgba8unorm-srgb')
        }
      },
      undefined,
      undefined,
      () => useSpd,
      useBleed,
    )
    if (live.mipLevelCount > 1 && !useSpd) await generateAtlasMips(renderer, target)
  } catch {
    if (useSpd) mipMod!.clearDeviceMipPipelines(spdDevice)
    return false
  }
  return true
}
