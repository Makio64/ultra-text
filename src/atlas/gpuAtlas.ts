import type { WebGPURenderer } from 'three/webgpu'
import { atlasDevice, gpuAtlasDevices } from './coldAtlas.js'
import {
  compileJfaPasses,
  CORE_WORKGROUP_DIMENSION,
  getJfaDeviceCache,
  knownJfaPasses,
  prepareJfaDevicePasses,
  selectJfaPasses,
  supportsAsyncAtlasPipelines,
  type AtlasDeviceLimitsLike,
  type AtlasErrorFilter,
  type CommonTextureLike,
  type JfaDeviceCache,
  type JfaPassesKey,
  type UsageGlobals,
} from './gpuCommon.js'
import type * as GpuMipmapsModule from './gpuMipmaps.js'
import type * as ThreeMips from './threeMips.js'
import type { VanillaGpuDevice } from './vanillaGpuHelpers.js'

export let cachedMipMod: typeof GpuMipmapsModule | undefined

export const loadMipMod = (): Promise<typeof GpuMipmapsModule> =>
  cachedMipMod
    ? Promise.resolve(cachedMipMod)
    : import('./gpuMipmaps.js').then((m) => (cachedMipMod = m))

type AtlasDeviceLimits = AtlasDeviceLimitsLike & {
  readonly maxStorageBufferBindingSize: number
  readonly maxBufferSize: number
}

/** @internal The WebGPU texture calls the atlas makes (no `@webgpu/types` needed). */
export interface AtlasGpuTexture {
  readonly mipLevelCount: number
  readonly usage: number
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
    destination: { buffer: AtlasGpuBuffer; bytesPerRow: number; rowsPerImage?: number },
    size: [number, number],
  ): void
  copyBufferToTexture(
    source: { buffer: AtlasGpuBuffer; bytesPerRow: number },
    destination: { texture: AtlasGpuTexture },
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
  readonly adapterInfo?: { readonly vendor?: string }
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

/**
 * The passes of `key` that the device has or compiles. It starts them if need be, along with
 * what the upload draws with, and sends both off at once. Nothing if it cannot compile in the
 * background.
 */
export function startAtlasPasses(device: AtlasDevice, cache: JfaDeviceCache, key: JfaPassesKey) {
  const known = knownJfaPasses(device, cache, key)
  if (known || !supportsAsyncAtlasPipelines(device, cache.directStore)) return known
  const passes = compileJfaPasses(device, cache, key)
  warmBlitPipeline(device)
  device.queue.submit([])
  return passes
}

// Only the high-quality fallback needs Three.js's transfer pipeline.
// Loading it is speculative. Three can still generate mipmaps if warmup fails.
let threeMips: typeof ThreeMips | undefined

export function warmThreeMipmapPipeline(
  renderer: WebGPURenderer,
  signal?: AbortSignal,
): Promise<void> | undefined {
  const device = atlasDevice(renderer)
  if (!device?.createRenderPipelineAsync || signal?.aborted) return undefined
  if (threeMips) return threeMips.warmThreeMipmapPipeline(renderer, device)
  return import('./threeMips.js')
    .then((mod) => {
      threeMips = mod
      if (!signal?.aborted) return mod.warmThreeMipmapPipeline(renderer, device)
    })
    .catch(() => undefined)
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
  const cache = getJfaDeviceCache(device)
  if (mipmaps) {
    if (cache.directStore && cache.workgroupDim === CORE_WORKGROUP_DIMENSION) {
      void loadMipMod()
        .then((mipMod) => {
          if (signal?.aborted) return
          if (mipMod.canUseSpdMips(device as unknown as VanillaGpuDevice, cache)) {
            return mipMod.prepareSpdMips(device as unknown as VanillaGpuDevice)
          }
          fallbackMipWarm?.()
          return undefined
        })
        .catch(() => undefined)
    } else {
      fallbackMipWarm?.()
    }
  }
  const side = Math.ceil(Math.sqrt(expectedTexels))
  const key = selectJfaPasses(device, cache, pxRange, side, side)
  // After a guess at a larger atlas, a smaller one compiles nothing more ahead of time.
  const passes =
    (key === 'multi' || !cache.passes.sep12) && prepareJfaDevicePasses(device, cache, key)
  if (warmBlitPipeline(device) || passes) device.queue.submit([])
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
    void warmThreeMipmapPipeline(renderer, signal)
  })
}

export { atlasDevice }
