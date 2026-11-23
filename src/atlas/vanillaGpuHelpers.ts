import type { SdfAtlasMode } from '../types.js'
import { MIP_WGSL } from './jfaWgsl.js'
import type { GlyphSlot, RasterColorBand } from '../types.js'

/** Structural WebGPU texture handle returned by GPU atlas builds. */
export interface VanillaGpuTexture {
  readonly label?: string
  readonly width?: number
  readonly height?: number
  readonly format?: string
  readonly mipLevelCount?: number
  createView(descriptor?: { baseMipLevel?: number; mipLevelCount?: number }): unknown
  destroy(): void
}

/** Structural WebGPU device interface so callers need neither Three.js nor `@webgpu/types`. */
export interface VanillaGpuDevice {
  readonly features?: { has(name: string): boolean }
  readonly limits?: {
    readonly maxStorageBufferBindingSize: number
    readonly maxBufferSize: number
    readonly maxComputeInvocationsPerWorkgroup?: number
    readonly maxComputeWorkgroupSizeX?: number
    readonly maxComputeWorkgroupSizeY?: number
    readonly maxStorageBuffersPerShaderStage?: number
    readonly maxStorageBuffersInFragmentStage?: number
    readonly maxTextureDimension2D?: number
  }
  createTexture(descriptor: {
    label?: string
    size: readonly [number, number] | [number, number]
    mipLevelCount?: number
    format: string
    usage: number
  }): VanillaGpuTexture
  createBuffer(descriptor: {
    label?: string
    size: number
    usage: number
    mappedAtCreation?: boolean
  }): { destroy(): void }
  createSampler(descriptor?: {
    label?: string
    minFilter?: 'nearest' | 'linear'
    magFilter?: 'nearest' | 'linear'
  }): unknown
  createShaderModule(descriptor: { label?: string; code: string }): unknown
  createComputePipeline(descriptor: {
    label?: string
    layout: 'auto'
    compute: { module: unknown; entryPoint: string }
  }): { getBindGroupLayout(index: number): unknown }
  createRenderPipeline(descriptor: {
    label?: string
    layout: 'auto'
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: readonly { format: string }[] }
    primitive?: { topology?: string }
  }): { getBindGroupLayout(index: number): unknown }
  createBindGroup(descriptor: {
    layout: unknown
    entries: readonly { binding: number; resource: unknown }[]
  }): unknown
  createCommandEncoder(descriptor?: { label?: string }): {
    copyTextureToBuffer(
      source: { texture: VanillaGpuTexture },
      destination: { buffer: { destroy(): void }; bytesPerRow: number; rowsPerImage: number },
      size: readonly [number, number] | [number, number],
    ): void
    beginComputePass(descriptor?: { label?: string }): {
      setPipeline(pipeline: unknown): void
      setBindGroup(index: number, bindGroup: unknown): void
      dispatchWorkgroups(x: number, y?: number, z?: number): void
      end(): void
    }
    beginRenderPass(descriptor: {
      label?: string
      colorAttachments: readonly {
        view: unknown
        loadOp: 'clear' | 'load'
        storeOp: 'store' | 'discard'
        clearValue?: { r: number; g: number; b: number; a: number }
      }[]
    }): {
      setPipeline(pipeline: unknown): void
      setBindGroup(index: number, bindGroup: unknown): void
      draw(vertexCount: number): void
      end(): void
    }
    finish(): unknown
  }
  readonly queue: {
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY?: boolean },
      destination: { texture: VanillaGpuTexture; premultipliedAlpha?: boolean },
      size: readonly [number, number] | [number, number],
    ): void
    writeBuffer(
      buffer: { destroy(): void },
      bufferOffset: number,
      data: ArrayBufferView,
      dataOffset?: number,
      size?: number,
    ): void
    writeTexture(
      destination: { texture: VanillaGpuTexture; mipLevel?: number },
      data: ArrayBufferView,
      dataLayout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
      size: readonly [number, number] | [number, number],
    ): void
    submit(commandBuffers: readonly unknown[]): void
  }
  pushErrorScope?(filter: 'validation' | 'out-of-memory' | 'internal'): void
  popErrorScope?(): Promise<{ readonly message?: string } | null>
}

/** A WebGPU `GPUDevice`, an engine renderer holding `{ device }`, or `null`/`undefined` for CPU mode. */
export type VanillaGpuDeviceSource =
  VanillaGpuDevice | { readonly device?: VanillaGpuDevice | null | undefined } | null | undefined

/** Companion colour layer owned and disposed by its `VanillaSdfAtlas`. */
export interface VanillaSdfColorLayer {
  readonly data: Uint8Array
  readonly gpuTexture?: VanillaGpuTexture | undefined
  readonly width: number
  readonly top: number
  readonly height: number
}

/** Engine-agnostic SDF atlas with CPU bytes and/or an adopted WebGPU `GPUTexture`. */
export interface VanillaSdfAtlas {
  /** Single-channel SDF bytes (`width * height`), present when built on CPU. */
  readonly data?: Uint8Array | undefined
  /** WebGPU `r8unorm` texture (`TEXTURE_BINDING | COPY_SRC`), present when built on GPU. */
  readonly gpuTexture?: VanillaGpuTexture | undefined
  readonly colorLayer?: VanillaSdfColorLayer | undefined
  readonly shapeTop?: number | undefined
  readonly width: number
  readonly height: number
  readonly pxRange: number
  readonly bakeSize: number
  readonly glyphs: ReadonlyMap<string, GlyphSlot>
  readonly mode: Exclude<SdfAtlasMode, 'auto'>
  /** Requested mipmap flag. */
  readonly mipmaps: boolean
  /** Requested anisotropy level. */
  readonly anisotropy: number
  dispose(): void
}

export function resolveGpuDevice(source: VanillaGpuDeviceSource): VanillaGpuDevice | null {
  if (!source || typeof source !== 'object') return null
  if ('createTexture' in source && typeof source.createTexture === 'function') return source
  if ('device' in source && source.device && typeof source.device.createTexture === 'function') {
    return source.device
  }
  return null
}

export const DEFAULT_BUF_USAGE = { COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 }
export const DEFAULT_TEX_USAGE: {
  COPY_SRC: number
  COPY_DST: number
  TEXTURE_BINDING: number
  STORAGE_BINDING?: number
  RENDER_ATTACHMENT: number
} = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 }

interface UsageGlobals {
  GPUBufferUsage?: typeof DEFAULT_BUF_USAGE
  GPUTextureUsage?: typeof DEFAULT_TEX_USAGE
}

export const texUsageOf = () => (globalThis as UsageGlobals).GPUTextureUsage ?? DEFAULT_TEX_USAGE
export const bufUsageOf = () => (globalThis as UsageGlobals).GPUBufferUsage ?? DEFAULT_BUF_USAGE
export const mipCount = (w: number, h: number, mipmaps: boolean): number =>
  mipmaps ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1

interface CachedMipPipelines {
  readonly module: unknown
  readonly sampler: unknown
  r8?: ReturnType<VanillaGpuDevice['createRenderPipeline']>
  rgba?: ReturnType<VanillaGpuDevice['createRenderPipeline']>
}

export const vanillaMipPipelines = new WeakMap<VanillaGpuDevice, CachedMipPipelines>()

export function getDeviceMipPipeline(
  device: VanillaGpuDevice,
  format: 'r8unorm' | 'rgba8unorm-srgb',
): {
  readonly pipeline: ReturnType<VanillaGpuDevice['createRenderPipeline']>
  readonly sampler: unknown
} {
  let cached = vanillaMipPipelines.get(device)
  if (!cached) {
    cached = {
      module: device.createShaderModule({ code: MIP_WGSL }),
      sampler: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }),
    }
    vanillaMipPipelines.set(device, cached)
  }
  const key = format === 'r8unorm' ? 'r8' : 'rgba'
  let pipeline = cached[key]
  if (!pipeline) {
    pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: cached.module, entryPoint: 'mipVert' },
      fragment: { module: cached.module, entryPoint: 'mipFrag', targets: [{ format }] },
    })
    cached[key] = pipeline
  }
  return { pipeline, sampler: cached.sampler }
}

export function encodeMipmapChain(
  device: VanillaGpuDevice,
  encoder: ReturnType<VanillaGpuDevice['createCommandEncoder']>,
  texture: VanillaGpuTexture,
  mipLevelCount: number,
  pipeline: ReturnType<VanillaGpuDevice['createRenderPipeline']>,
  sampler: unknown,
): void {
  const view = (baseMipLevel: number) => texture.createView({ baseMipLevel, mipLevelCount: 1 })
  for (let level = 1; level < mipLevelCount; level++) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: view(level), loadOp: 'clear', storeOp: 'store' }],
    })
    pass.setPipeline(pipeline)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: view(level - 1) },
          { binding: 1, resource: sampler },
        ],
      }),
    )
    pass.draw(3)
    pass.end()
  }
}

export function createGpuColorLayer(
  device: VanillaGpuDevice,
  width: number,
  band: RasterColorBand,
  mipmaps: boolean,
): VanillaSdfColorLayer {
  const textures = texUsageOf()
  const mipLevelCount = mipCount(width, band.height, mipmaps)
  const gpuTexture = device.createTexture({
    size: [width, band.height],
    mipLevelCount,
    format: 'rgba8unorm-srgb',
    usage:
      textures.TEXTURE_BINDING |
      textures.COPY_DST |
      textures.COPY_SRC |
      (mipLevelCount > 1 ? textures.RENDER_ATTACHMENT : 0),
  })
  device.queue.writeTexture(
    { texture: gpuTexture, mipLevel: 0 },
    band.data,
    { offset: 0, bytesPerRow: width * 4, rowsPerImage: band.height },
    [width, band.height],
  )
  if (mipLevelCount > 1) {
    const mip = getDeviceMipPipeline(device, 'rgba8unorm-srgb')
    const encoder = device.createCommandEncoder()
    encodeMipmapChain(device, encoder, gpuTexture, mipLevelCount, mip.pipeline, mip.sampler)
    device.queue.submit([encoder.finish()])
  }
  return {
    data: band.data,
    gpuTexture,
    width,
    top: band.top,
    height: band.height,
  }
}
