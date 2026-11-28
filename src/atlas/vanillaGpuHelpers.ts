import type { GlyphSlot, RasterColorBand, SdfAtlasMode } from '../types.js'
import { encodeGpuColorBleed, type AtlasGpuPool, type DeferredColorBleed } from './gpuCommon.js'
import { MIP_SPD_WGSL, MIP_WGSL } from './jfaWgsl.js'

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

interface CachedMipPipelines {
  readonly module: unknown
  readonly sampler: unknown
  readonly groupLayout: unknown
  readonly pipelineLayout: unknown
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
  readonly layout: unknown
} {
  let cached = vanillaMipPipelines.get(device)
  if (!cached) {
    let groupLayout: unknown = null
    let pipelineLayout: unknown = 'auto'
    if (
      typeof device.createBindGroupLayout === 'function' &&
      typeof device.createPipelineLayout === 'function'
    ) {
      groupLayout = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: 2, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 1, visibility: 2, sampler: { type: 'filtering' } },
        ],
      })
      pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] })
    }
    cached = {
      module: device.createShaderModule({ code: MIP_WGSL }),
      sampler: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }),
      groupLayout,
      pipelineLayout,
    }
    vanillaMipPipelines.set(device, cached)
  }
  const key = format === 'r8unorm' ? 'r8' : 'rgba'
  let pipeline = cached[key]
  if (!pipeline) {
    pipeline = device.createRenderPipeline({
      layout: cached.pipelineLayout,
      vertex: { module: cached.module, entryPoint: 'mipVert' },
      fragment: { module: cached.module, entryPoint: 'mipFrag', targets: [{ format }] },
    })
    cached[key] = pipeline
  }
  return {
    pipeline,
    sampler: cached.sampler,
    layout: cached.groupLayout ?? pipeline.getBindGroupLayout(0),
  }
}

export function encodeMipmapChain(
  device: VanillaGpuDevice,
  encoder: ReturnType<VanillaGpuDevice['createCommandEncoder']>,
  texture: VanillaGpuTexture,
  mipLevelCount: number,
  pipeline: ReturnType<VanillaGpuDevice['createRenderPipeline']>,
  sampler: unknown,
  layout: unknown = pipeline.getBindGroupLayout(0),
): void {
  if (mipLevelCount <= 1) return
  const view = (baseMipLevel: number) => texture.createView({ baseMipLevel, mipLevelCount: 1 })
  let source = view(0)
  for (let level = 1; level < mipLevelCount; level++) {
    const target = view(level)
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }],
    })
    pass.setPipeline(pipeline)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: source },
          { binding: 1, resource: sampler },
        ],
      }),
    )
    pass.draw(3)
    pass.end()
    source = target
  }
}

interface CachedSpdMipPipeline {
  readonly pipeline?: ReturnType<VanillaGpuDevice['createComputePipeline']>
  readonly promise?: Promise<CachedSpdMipPipeline>
  readonly groupLayout: unknown
  readonly dummyViews: readonly unknown[]
  readonly dummyTexture: VanillaGpuTexture
}

export const vanillaSpdPipelines = new WeakMap<VanillaGpuDevice, CachedSpdMipPipeline>()

export function canUseSpdMips(
  device: VanillaGpuDevice,
  directStore: boolean,
  workgroupDim: 8 | 16,
): boolean {
  const texUsage = texUsageOf()
  return (
    directStore &&
    workgroupDim === 16 &&
    typeof texUsage.STORAGE_BINDING === 'number' &&
    texUsage.STORAGE_BINDING > 0 &&
    (device.limits?.maxStorageTexturesPerShaderStage ?? 4) >= 4
  )
}

function buildSpdDummy(device: VanillaGpuDevice): {
  dummyTexture: VanillaGpuTexture
  dummyViews: unknown[]
} {
  const texUsage = texUsageOf()
  const dummyTexture = device.createTexture({
    label: 'ultra-text spd-scratch',
    size: [8, 8],
    mipLevelCount: 4,
    format: 'r8unorm',
    usage: texUsage.TEXTURE_BINDING | (texUsage.STORAGE_BINDING ?? 0),
  })
  const dummyViews = [0, 1, 2, 3].map((baseMipLevel) =>
    dummyTexture.createView({ baseMipLevel, mipLevelCount: 1 }),
  )
  return { dummyTexture, dummyViews }
}

export async function getDeviceSpdMipPipeline(device: VanillaGpuDevice): Promise<{
  readonly pipeline: ReturnType<VanillaGpuDevice['createComputePipeline']>
  readonly layout: unknown
  readonly dummyViews: readonly unknown[]
}> {
  const existing = vanillaSpdPipelines.get(device)
  if (existing?.pipeline) {
    return {
      pipeline: existing.pipeline,
      layout: existing.groupLayout ?? existing.pipeline.getBindGroupLayout(0),
      dummyViews: existing.dummyViews,
    }
  }
  if (existing?.promise) {
    const resolved = await existing.promise
    return {
      pipeline: resolved.pipeline!,
      layout: resolved.groupLayout ?? resolved.pipeline!.getBindGroupLayout(0),
      dummyViews: resolved.dummyViews,
    }
  }

  let groupLayout: unknown = null
  let pipelineLayout: unknown = 'auto'
  if (
    typeof device.createBindGroupLayout === 'function' &&
    typeof device.createPipelineLayout === 'function'
  ) {
    const storageEntry = (binding: number) => ({
      binding,
      visibility: 4,
      storageTexture: { format: 'r8unorm', access: 'write-only', viewDimension: '2d' },
    })
    groupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: 4, buffer: { type: 'uniform', minBindingSize: 16 } },
        {
          binding: 1,
          visibility: 4,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        storageEntry(2),
        storageEntry(3),
        storageEntry(4),
        storageEntry(5),
      ],
    })
    pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] })
  }
  const module = device.createShaderModule({ code: MIP_SPD_WGSL })
  const { dummyTexture, dummyViews } = buildSpdDummy(device)
  const desc = {
    label: 'ultra-text spd-mips',
    layout: pipelineLayout,
    compute: { module, entryPoint: 'mipSpdMain' },
  }
  const pipeline = device.createComputePipeline(desc)
  vanillaSpdPipelines.set(device, { pipeline, groupLayout, dummyViews, dummyTexture })
  return Promise.resolve({
    pipeline,
    layout: groupLayout ?? pipeline.getBindGroupLayout(0),
    dummyViews,
  })
}

export function encodeSpdMipmapChain(
  device: VanillaGpuDevice,
  encoder: ReturnType<VanillaGpuDevice['createCommandEncoder']>,
  texture: VanillaGpuTexture,
  width: number,
  height: number,
  mipLevelCount: number,
  spd: {
    readonly pipeline: ReturnType<VanillaGpuDevice['createComputePipeline']>
    readonly layout: unknown
    readonly dummyViews: readonly unknown[]
  },
  pool: AtlasGpuPool,
): void {
  if (mipLevelCount < 2) return
  const bufUsage = bufUsageOf()
  const view = (baseMipLevel: number) => texture.createView({ baseMipLevel, mipLevelCount: 1 })
  const pass = encoder.beginComputePass()
  pass.setPipeline(spd.pipeline)
  const uniform = new Uint32Array(4)

  let srcW = width
  let srcH = height
  let k = 1
  while (k < mipLevelCount) {
    let count = 0
    if (srcW >= 2 && srcH >= 2 && ((srcW | srcH) & 1) === 0) {
      count = 1
      let pw = srcW >> 1
      let ph = srcH >> 1
      while (
        count < 4 &&
        k + count < mipLevelCount &&
        pw >= 2 &&
        ph >= 2 &&
        ((pw | ph) & 1) === 0
      ) {
        count++
        pw >>= 1
        ph >>= 1
      }
    }
    const dstW = Math.max(1, srcW >> 1)
    const dstH = Math.max(1, srcH >> 1)
    uniform[0] = srcW
    uniform[1] = srcH
    uniform[2] = count
    uniform[3] = 0
    const slot = pool.ringAlloc(16, bufUsage.UNIFORM | bufUsage.COPY_DST)
    device.queue.writeBuffer(slot.buffer, slot.offset, uniform)
    const dstCount = count === 0 ? 1 : count
    const dstViews = [0, 1, 2, 3].map((i) => (i < dstCount ? view(k + i) : spd.dummyViews[i]!))
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: spd.layout,
        entries: [
          { binding: 0, resource: { buffer: slot.buffer, offset: slot.offset, size: 16 } },
          { binding: 1, resource: view(k - 1) },
          { binding: 2, resource: dstViews[0]! },
          { binding: 3, resource: dstViews[1]! },
          { binding: 4, resource: dstViews[2]! },
          { binding: 5, resource: dstViews[3]! },
        ],
      }),
    )
    pass.dispatchWorkgroups(Math.ceil(dstW / 16), Math.ceil(dstH / 16))
    const steps = count === 0 ? 1 : count
    for (let s = 0; s < steps; s++) {
      srcW = Math.max(1, srcW >> 1)
      srcH = Math.max(1, srcH >> 1)
    }
    k += steps
  }
  pass.end()
}

/** Upload a complete atlas texture, transferring ownership only after its mip chain is submitted. */
export function uploadAtlasTexture(
  device: VanillaGpuDevice,
  width: number,
  height: number,
  data: Uint8Array,
  format: 'r8unorm' | 'rgba8unorm-srgb',
  mipmaps: boolean,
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
    if (mipLevelCount > 1) {
      const mip = getDeviceMipPipeline(device, format)
      const encoder = device.createCommandEncoder()
      encodeMipmapChain(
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
): VanillaSdfColorLayer {
  return {
    data,
    width,
    height,
    top,
    gpuTexture: uploadAtlasTexture(device, width, height, data, 'rgba8unorm-srgb', mipmaps),
  }
}

export function encodeVanillaGpuColorLayer(
  device: VanillaGpuDevice,
  encoder: ReturnType<VanillaGpuDevice['createCommandEncoder']>,
  width: number,
  band: RasterColorBand,
  bleed: DeferredColorBleed,
  mipmaps: boolean,
  pool: AtlasGpuPool,
  transient: { destroy(): void }[],
): VanillaSdfColorLayer {
  const mipLevelCount = mipCount(width, band.height, mipmaps)
  const { texture, transient: bleedTransient } = encodeGpuColorBleed(
    device,
    encoder,
    bleed,
    mipLevelCount,
    pool,
  )
  transient.push(...bleedTransient)
  const gpuTexture = texture as VanillaGpuTexture
  if (mipLevelCount > 1) {
    const mip = getDeviceMipPipeline(device, 'rgba8unorm-srgb')
    encodeMipmapChain(
      device,
      encoder,
      gpuTexture,
      mipLevelCount,
      mip.pipeline,
      mip.sampler,
      mip.layout,
    )
  }
  return {
    data: band.data,
    gpuTexture,
    width,
    top: band.top,
    height: band.height,
  }
}
