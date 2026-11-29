import type { GlyphSlot, RasterColorBand, SdfAtlasMode } from '../types.js'
import type { GpuMipmapsModule } from './gpuMipmaps.js'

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
    readonly maxStorageTexturesPerShaderStage?: number
    readonly maxTextureDimension2D?: number
    readonly minUniformBufferOffsetAlignment?: number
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
  createBindGroupLayout?(descriptor: object): unknown
  createPipelineLayout?(descriptor: { bindGroupLayouts: unknown[] }): unknown
  createComputePipeline(descriptor: {
    label?: string
    layout: unknown
    compute: { module: unknown; entryPoint: string }
  }): { getBindGroupLayout(index: number): unknown }
  readonly createComputePipelineAsync?: (descriptor: {
    label?: string
    layout: unknown
    compute: { module: unknown; entryPoint: string }
  }) => Promise<{ getBindGroupLayout(index: number): unknown }>
  createRenderPipeline(descriptor: {
    label?: string
    layout: unknown
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: readonly { format: string }[] }
    primitive?: { topology?: string }
  }): { getBindGroupLayout(index: number): unknown }
  readonly createRenderPipelineAsync?: (descriptor: {
    label?: string
    layout: unknown
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: readonly { format: string }[] }
    primitive?: { topology?: string }
  }) => Promise<{ getBindGroupLayout(index: number): unknown }>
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
      data: BufferSource | ArrayBufferView,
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

/** Upload a complete atlas texture, transferring ownership only after its mip chain is submitted. */
export function uploadAtlasTexture(
  device: VanillaGpuDevice,
  width: number,
  height: number,
  data: Uint8Array,
  format: 'r8unorm' | 'rgba8unorm-srgb',
  mipmaps: boolean,
  mipMod?: GpuMipmapsModule,
): VanillaGpuTexture {
  const usage = texUsageOf()
  const mipLevelCount = mipCount(width, height, mipmaps)
  const texture = device.createTexture({
    size: [width, height],
    mipLevelCount,
    format,
    usage:
      usage.TEXTURE_BINDING |
      usage.COPY_DST |
      usage.COPY_SRC |
      (mipLevelCount > 1 ? usage.RENDER_ATTACHMENT : 0),
  })
  try {
    device.queue.writeTexture(
      { texture, mipLevel: 0 },
      data,
      { offset: 0, bytesPerRow: format === 'r8unorm' ? width : width * 4, rowsPerImage: height },
      [width, height],
    )
    if (mipLevelCount > 1 && mipMod) {
      const mip = mipMod.getDeviceMipPipeline(device, format)
      const encoder = device.createCommandEncoder()
      mipMod.encodeMipmapChain(
        device,
        encoder,
        texture,
        mipLevelCount,
        mip.pipeline,
        mip.sampler,
        mip.layout,
      )
      device.queue.submit([encoder.finish()])
    }
    return texture
  } catch (error) {
    texture.destroy()
    throw error
  }
}

export function createGpuColorLayer(
  device: VanillaGpuDevice,
  width: number,
  { data, height, top }: RasterColorBand,
  mipmaps: boolean,
  mipMod?: GpuMipmapsModule,
): VanillaSdfColorLayer {
  return {
    data,
    width,
    height,
    top,
    gpuTexture: uploadAtlasTexture(device, width, height, data, 'rgba8unorm-srgb', mipmaps, mipMod),
  }
}
