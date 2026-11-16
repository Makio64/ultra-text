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
import { buildJfaWgsl } from './jfaWgsl.js'
import type { ShapeRows } from './rasterize.js'

// Compatibility mode guarantees 128 invocations (8×8 = 64); core WebGPU devices provide >= 256
// (16×16 = 256). Both visit neighbours in identical order and produce identical SDF bytes.
const MIN_WORKGROUP_DIMENSION = 8
const CORE_WORKGROUP_DIMENSION = 16
const SEED_BYTES_PER_TEXEL = 4
const COMPUTE_STORAGE_BUFFERS = 2
const FRAGMENT_STORAGE_BUFFERS = 1

interface AtlasDeviceLimits {
  readonly maxStorageBufferBindingSize: number
  readonly maxBufferSize: number
  readonly maxComputeInvocationsPerWorkgroup?: number
  readonly maxComputeWorkgroupSizeX?: number
  readonly maxComputeWorkgroupSizeY?: number
  readonly maxStorageBuffersPerShaderStage?: number
  readonly maxStorageBuffersInFragmentStage?: number
  readonly maxTextureDimension2D?: number
}

type AtlasErrorFilter = 'validation' | 'out-of-memory' | 'internal'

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
  createComputePipeline(descriptor: {
    layout: 'auto'
    compute: { module: unknown; entryPoint: string }
  }): AtlasPipeline
  readonly createComputePipelineAsync?: (descriptor: {
    layout: 'auto'
    compute: { module: unknown; entryPoint: string }
  }) => Promise<AtlasPipeline>
  createRenderPipeline(descriptor: {
    layout: 'auto'
    vertex: { module: unknown; entryPoint: string }
    fragment: { module: unknown; entryPoint: string; targets: { format: string }[] }
  }): AtlasPipeline
  readonly createRenderPipelineAsync?: (descriptor: {
    layout: 'auto'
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
    writeBuffer(buffer: AtlasGpuBuffer, offset: number, data: Int32Array): void
    submit(commandBuffers: unknown[]): void
  }
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}

interface UsageFlags {
  GPUBufferUsage?: { STORAGE: number; UNIFORM: number; COPY_DST: number }
  GPUTextureUsage?: {
    COPY_SRC: number
    COPY_DST: number
    TEXTURE_BINDING: number
    STORAGE_BINDING?: number
    RENDER_ATTACHMENT: number
  }
}

const KERNEL_NEEDS = [
  ['maxComputeInvocationsPerWorkgroup', MIN_WORKGROUP_DIMENSION ** 2],
  ['maxComputeWorkgroupSizeX', MIN_WORKGROUP_DIMENSION],
  ['maxComputeWorkgroupSizeY', MIN_WORKGROUP_DIMENSION],
  ['maxStorageBuffersPerShaderStage', COMPUTE_STORAGE_BUFFERS],
] as const satisfies readonly (readonly [keyof AtlasDeviceLimits, number])[]

function selectWorkgroupDimension(limits?: AtlasDeviceLimits): 8 | 16 {
  const inv = limits?.maxComputeInvocationsPerWorkgroup ?? 256
  const wx = limits?.maxComputeWorkgroupSizeX ?? 256
  const wy = limits?.maxComputeWorkgroupSizeY ?? 256
  return inv >= CORE_WORKGROUP_DIMENSION ** 2 &&
    wx >= CORE_WORKGROUP_DIMENSION &&
    wy >= CORE_WORKGROUP_DIMENSION
    ? CORE_WORKGROUP_DIMENSION
    : MIN_WORKGROUP_DIMENSION
}

function supportsDirectStore(device: AtlasDevice): boolean {
  const textures = (globalThis as UsageFlags).GPUTextureUsage
  return (
    typeof textures?.STORAGE_BINDING === 'number' &&
    textures.STORAGE_BINDING > 0 &&
    Boolean(device.features?.has('texture-formats-tier1'))
  )
}

/** A texture-to-buffer copy aligns each row to 256 bytes; the raster keeps 4 bytes a texel. */
function rasterRowBytes(width: number): number {
  return Math.ceil(width / 64) * 256
}

/**
 * Past a device limit the passes are invalid, which WebGPU reports only asynchronously:
 * checking first lets `auto` fall back without GPU work and `gpu` fail with a reason.
 */
function checkAtlasLimits(
  limits: AtlasDeviceLimits | undefined,
  width: number,
  height: number,
  maxStep: number,
  directStore: boolean,
): void {
  if (maxStep > 64) {
    throw new RangeError(
      'buildGpuSdfAtlas: pxRange exceeds fixed-point jump range; use atlasMode "cpu"',
    )
  }
  if (!limits) return
  for (const [name, need] of KERNEL_NEEDS) {
    const value = limits[name]
    if (value !== undefined && value < need) {
      throw new RangeError(`buildGpuSdfAtlas: ${name}=${value}, needs ${need}; use atlasMode "cpu"`)
    }
  }
  if (!directStore) {
    const fragBuffers = limits.maxStorageBuffersInFragmentStage
    if (fragBuffers !== undefined && fragBuffers < FRAGMENT_STORAGE_BUFFERS) {
      throw new RangeError(
        `buildGpuSdfAtlas: maxStorageBuffersInFragmentStage=${fragBuffers}, needs ${FRAGMENT_STORAGE_BUFFERS}; use atlasMode "cpu"`,
      )
    }
  }
  const largest = limits.maxTextureDimension2D
  if (largest !== undefined && Math.max(width, height) > largest) {
    throw new RangeError(
      `buildGpuSdfAtlas: ${width}×${height} exceeds maxTextureDimension2D=${largest}; lower maxAtlasSize`,
    )
  }
  // Each ping-pong seed buffer holds one packed u32 fixed-point relative seed (4 bytes) per texel.
  const bytes = Math.max(width * height * SEED_BYTES_PER_TEXEL, rasterRowBytes(width) * height)
  if (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize) {
    throw new RangeError(
      `buildGpuSdfAtlas: ${width}×${height} exceeds storage-buffer limits; use atlasMode "cpu" or lower maxAtlasSize`,
    )
  }
}

const ERROR_FILTERS: readonly AtlasErrorFilter[] = ['validation', 'out-of-memory', 'internal']

function openErrorScopes(device: AtlasDevice): { close(): Promise<string | null> } {
  const push = device.pushErrorScope
  const pop = device.popErrorScope
  if (!push || !pop) {
    return { close: () => Promise.resolve(null) }
  }
  for (const filter of ERROR_FILTERS) push.call(device, filter)
  return {
    close() {
      return Promise.all(ERROR_FILTERS.map(() => pop.call(device))).then(
        (errors) => {
          const error = errors.find(Boolean)
          return error ? (error.message ?? 'unknown GPU error') : null
        },
        (error: unknown) => String(error),
      )
    },
  }
}

function jfaSteps(pxRange: number): number[] {
  const radius = Math.ceil(pxRange * 0.5) + 1
  let step = 1
  while (step * 2 - 1 < radius) step <<= 1
  const steps: number[] = []
  for (; step >= 1; step >>= 1) steps.push(step)
  return steps
}

interface AtlasPipelines {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly seed: AtlasPipeline
  readonly jump: AtlasPipeline
  readonly jumpStore: AtlasPipeline | null
  readonly resolve: AtlasPipeline | null
}

const devicePipelines = new WeakMap<AtlasDevice, AtlasPipelines>()
const devicePipelinePromises = new WeakMap<
  AtlasDevice,
  {
    readonly workgroupDim: 8 | 16
    readonly directStore: boolean
    readonly promise: Promise<AtlasPipelines>
  }
>()

function supportsAsyncAtlasPipelines(device: AtlasDevice, directStore: boolean): boolean {
  return (
    typeof device.createComputePipelineAsync === 'function' &&
    (directStore || typeof device.createRenderPipelineAsync === 'function')
  )
}

function atlasPipelinesSync(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
): AtlasPipelines {
  const cached = devicePipelines.get(device)
  if (cached?.directStore === directStore && cached.workgroupDim === workgroupDim) {
    return cached
  }
  const module = device.createShaderModule({
    label: 'ultra-text atlas',
    code: buildJfaWgsl(workgroupDim, directStore),
  })
  const compute = (entryPoint: string): AtlasPipeline =>
    device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } })
  const pipelines: AtlasPipelines = {
    workgroupDim,
    directStore,
    seed: compute('seedMain'),
    jump: compute('jumpMain'),
    jumpStore: directStore ? compute('jumpStoreMain') : null,
    resolve: directStore
      ? null
      : device.createRenderPipeline({
          layout: 'auto',
          vertex: { module, entryPoint: 'fullscreenVert' },
          fragment: { module, entryPoint: 'resolveFrag', targets: [{ format: 'r8unorm' }] },
        }),
  }
  devicePipelines.set(device, pipelines)
  return pipelines
}

function atlasPipelinesAsync(
  device: AtlasDevice,
  workgroupDim: 8 | 16,
  directStore: boolean,
): Promise<AtlasPipelines> {
  const cached = devicePipelines.get(device)
  if (cached?.directStore === directStore && cached.workgroupDim === workgroupDim) {
    return Promise.resolve(cached)
  }
  const inFlight = devicePipelinePromises.get(device)
  if (inFlight?.directStore === directStore && inFlight.workgroupDim === workgroupDim) {
    return inFlight.promise
  }
  const module = device.createShaderModule({
    label: 'ultra-text atlas',
    code: buildJfaWgsl(workgroupDim, directStore),
  })
  const computeAsync = (entryPoint: string): Promise<AtlasPipeline> =>
    device.createComputePipelineAsync!({ layout: 'auto', compute: { module, entryPoint } })
  const promise = Promise.all([
    computeAsync('seedMain'),
    computeAsync('jumpMain'),
    directStore ? computeAsync('jumpStoreMain') : Promise.resolve(null),
    directStore
      ? Promise.resolve(null)
      : device.createRenderPipelineAsync!({
          layout: 'auto',
          vertex: { module, entryPoint: 'fullscreenVert' },
          fragment: { module, entryPoint: 'resolveFrag', targets: [{ format: 'r8unorm' }] },
        }),
  ]).then(
    ([seed, jump, jumpStore, resolve]) => {
      const pipelines: AtlasPipelines = {
        workgroupDim,
        directStore,
        seed,
        jump,
        jumpStore,
        resolve,
      }
      devicePipelines.set(device, pipelines)
      return pipelines
    },
    (error: unknown) => {
      devicePipelinePromises.delete(device)
      throw error
    },
  )
  devicePipelinePromises.set(device, { workgroupDim, directStore, promise })
  return promise
}

/**
 * @internal Starts the native compile of the device's atlas passes ahead of its first atlas,
 * while the caller reads the DOM.
 */
export function prepareAtlasPasses(renderer: WebGPURenderer): void {
  const device = atlasDevice(renderer)
  if (
    device?.createShaderModule &&
    !devicePipelines.has(device) &&
    !devicePipelinePromises.has(device)
  ) {
    const directStore = supportsDirectStore(device)
    const workgroupDim = selectWorkgroupDimension(device.limits)
    if (supportsAsyncAtlasPipelines(device, directStore)) {
      void atlasPipelinesAsync(device, workgroupDim, directStore).catch(() => undefined)
    } else {
      atlasPipelinesSync(device, workgroupDim, directStore)
    }
    device.queue.submit([])
  }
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
): Promise<AtlasGpuTexture> {
  const { width, height, pxRange } = raster
  const { GPUBufferUsage: buffers, GPUTextureUsage: textures } = globalThis as UsageFlags
  if (!device?.createCommandEncoder || !buffers || !textures)
    throw new Error('buildGpuSdfAtlas: device cannot run the atlas passes')
  const steps = jfaSteps(pxRange)
  const directStore = supportsDirectStore(device)
  checkAtlasLimits(device.limits, width, height, steps[0]!, directStore)
  const workgroupDim = selectWorkgroupDimension(device.limits)
  let prebuilt: AtlasPipelines | undefined = devicePipelines.get(device)
  if (
    !(prebuilt?.directStore === directStore && prebuilt.workgroupDim === workgroupDim) &&
    supportsAsyncAtlasPipelines(device, directStore)
  ) {
    try {
      prebuilt = await atlasPipelinesAsync(device, workgroupDim, directStore)
    } catch (error: unknown) {
      throw new Error(
        `buildGpuSdfAtlas: the device rejected the atlas passes: ${error instanceof Error ? error.message : String(error)}`,
        { cause: error },
      )
    }
  } else if (!(prebuilt?.directStore === directStore && prebuilt.workgroupDim === workgroupDim)) {
    prebuilt = undefined
  }
  const transient: { destroy(): void }[] = []
  let output: AtlasGpuTexture | undefined
  try {
    const scopes = openErrorScopes(device)
    let reported: Promise<string | null>
    try {
      const pipelines = prebuilt ?? atlasPipelinesSync(device, workgroupDim, directStore)
      const rowBytes = rasterRowBytes(width)
      const buffer = (size: number, usage: number): AtlasGpuBuffer => {
        const created = device.createBuffer({ size, usage })
        transient.push(created)
        return created
      }
      const upload = device.createTexture({
        size: [width, height],
        format: 'rgba8unorm',
        usage: textures.COPY_SRC | textures.COPY_DST | textures.RENDER_ATTACHMENT,
      })
      transient.push(upload)
      const words = buffer(rowBytes * height, buffers.STORAGE | buffers.COPY_DST)
      const seedBytes = width * height * SEED_BYTES_PER_TEXEL
      const seeds = [buffer(seedBytes, buffers.STORAGE), buffer(seedBytes, buffers.STORAGE)]
      // Uniform slots 256 bytes apart: seed/resolve parameters at 0, then one per jump step.
      const params = buffer(steps.length * 256 + 16, buffers.UNIFORM | buffers.COPY_DST)
      const values = new Int32Array(steps.length * 64 + 4)
      const invPxRange = 1 / pxRange
      values.set([width, height, rowBytes / 4])
      new Float32Array(values.buffer, 12, 1)[0] = invPxRange
      steps.forEach((step, index) => {
        const base = (index + 1) * 64
        values.set([width, height, step], base)
        new Float32Array(values.buffer, base * 4 + 12, 1)[0] = invPxRange
      })
      device.queue.writeBuffer(params, 0, values)
      device.queue.copyExternalImageToTexture(
        { source: raster.canvas, flipY: false },
        { texture: upload, premultipliedAlpha: false },
        [width, height],
      )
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
      const bind = (
        pipeline: AtlasPipeline,
        offset: number,
        ...storageBuffers: AtlasGpuBuffer[]
      ): unknown =>
        device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: params, offset, size: 16 } },
            ...storageBuffers.map((resource, index) => ({
              binding: index + 1,
              resource: { buffer: resource },
            })),
          ],
        })
      const encoder = device.createCommandEncoder()
      encoder.copyTextureToBuffer(
        { texture: upload },
        { buffer: words, bytesPerRow: rowBytes, rowsPerImage: height },
        [width, height],
      )
      const groupsX = Math.ceil(width / pipelines.workgroupDim)
      const groupsY = Math.ceil(height / pipelines.workgroupDim)
      const flood = encoder.beginComputePass()
      flood.setPipeline(pipelines.seed)
      flood.setBindGroup(0, bind(pipelines.seed, 0, words, seeds[0]!))
      flood.dispatchWorkgroups(groupsX, groupsY)
      if (pipelines.directStore && pipelines.jumpStore) {
        const midSteps = steps.length - 1
        if (midSteps > 0) {
          flood.setPipeline(pipelines.jump)
          for (let index = 0; index < midSteps; index++) {
            const into = seeds[(index + 1) % 2]!
            flood.setBindGroup(0, bind(pipelines.jump, (index + 1) * 256, seeds[index % 2]!, into))
            flood.dispatchWorkgroups(groupsX, groupsY)
          }
        }
        const finalView = output.createView({ mipLevelCount: 1 })
        flood.setPipeline(pipelines.jumpStore)
        flood.setBindGroup(
          0,
          device.createBindGroup({
            layout: pipelines.jumpStore.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: params, offset: steps.length * 256, size: 16 } },
              { binding: 1, resource: { buffer: seeds[midSteps % 2]! } },
              { binding: 2, resource: finalView },
            ],
          }),
        )
        flood.dispatchWorkgroups(groupsX, groupsY)
        flood.end()
      } else {
        flood.setPipeline(pipelines.jump)
        steps.forEach((_, index) => {
          const into = seeds[(index + 1) % 2]!
          flood.setBindGroup(0, bind(pipelines.jump, (index + 1) * 256, seeds[index % 2]!, into))
          flood.dispatchWorkgroups(groupsX, groupsY)
        })
        flood.end()
        const resolve = encoder.beginRenderPass({
          colorAttachments: [
            { view: output.createView({ mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' },
          ],
        })
        resolve.setPipeline(pipelines.resolve!)
        resolve.setBindGroup(0, bind(pipelines.resolve!, 0, seeds[steps.length % 2]!))
        resolve.draw(3)
        resolve.end()
      }
      finish?.(encoder, output)
      device.queue.submit([encoder.finish()])
    } finally {
      reported = scopes.close()
    }
    onSubmitted?.(output)
    const rejection = await reported
    if (rejection !== null) {
      devicePipelines.delete(device)
      devicePipelinePromises.delete(device)
      throw new Error(`buildGpuSdfAtlas: the device rejected the atlas passes: ${rejection}`)
    }
    const retained = output
    output = undefined
    return retained
  } finally {
    for (const resource of transient) resource.destroy()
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

  if (onProvisional && !mipmaps) {
    let wrapped: ReturnType<typeof wrapAtlas> | undefined
    try {
      const gpuTexture = await encodeGpuSdf(
        atlasDevice(renderer),
        raster,
        levels,
        undefined,
        (candidate) => {
          wrapped = wrapAtlas(candidate)
          onProvisional(wrapped.atlas)
        },
      )
      return wrapped ? wrapped.atlas : wrapAtlas(gpuTexture).atlas
    } catch (error) {
      if (wrapped) {
        wrapped.markGpuDestroyed()
        wrapped.atlas.dispose()
      }
      throw error
    }
  }

  const gpuTexture = await encodeGpuSdf(atlasDevice(renderer), raster, levels)
  const { atlas } = wrapAtlas(gpuTexture)
  try {
    if (mipmaps) await generateAtlasMips(renderer, atlas.texture)
  } catch (error) {
    atlas.dispose()
    throw error
  }
  return atlas
}
