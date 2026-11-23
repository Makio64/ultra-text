export const MIN_WORKGROUP_DIMENSION = 8
export const CORE_WORKGROUP_DIMENSION = 16
export const SEED_BYTES_PER_TEXEL = 4
export const COMPUTE_STORAGE_BUFFERS = 2
export const FRAGMENT_STORAGE_BUFFERS = 1

export type AtlasErrorFilter = 'validation' | 'out-of-memory' | 'internal'

const ERROR_FILTERS: readonly AtlasErrorFilter[] = ['validation', 'out-of-memory', 'internal']

export interface AtlasDeviceLimitsLike {
  readonly maxStorageBufferBindingSize?: number
  readonly maxBufferSize?: number
  readonly maxComputeInvocationsPerWorkgroup?: number
  readonly maxComputeWorkgroupSizeX?: number
  readonly maxComputeWorkgroupSizeY?: number
  readonly maxStorageBuffersPerShaderStage?: number
  readonly maxStorageBuffersInFragmentStage?: number
  readonly maxTextureDimension2D?: number
}

export interface UsageGlobals {
  GPUBufferUsage?: { COPY_DST: number; UNIFORM: number; STORAGE: number }
  GPUTextureUsage?: {
    COPY_SRC: number
    COPY_DST: number
    TEXTURE_BINDING: number
    STORAGE_BINDING?: number
    RENDER_ATTACHMENT: number
  }
}

export interface CommonPipelineLike {
  getBindGroupLayout(index: number): unknown
}

export interface CommonBufferLike {
  destroy(): void
}

export interface CommonTextureLike {
  createView(descriptor?: { baseMipLevel?: number; mipLevelCount?: number }): unknown
  destroy(): void
}

export interface CommonCommandEncoderLike {
  copyTextureToBuffer(
    source: { texture: CommonTextureLike },
    destination: { buffer: CommonBufferLike; bytesPerRow: number; rowsPerImage: number },
    size: [number, number],
  ): void
  beginComputePass(): {
    setPipeline(pipeline: CommonPipelineLike): void
    setBindGroup(index: number, bindGroup: unknown): void
    dispatchWorkgroups(x: number, y: number): void
    end(): void
  }
  beginRenderPass(descriptor: {
    colorAttachments: { view: unknown; loadOp: 'clear'; storeOp: 'store' }[]
  }): {
    setPipeline(pipeline: CommonPipelineLike): void
    setBindGroup(index: number, bindGroup: unknown): void
    draw(vertexCount: number): void
    end(): void
  }
}

export interface CommonJfaDeviceLike {
  createBuffer(descriptor: { size: number; usage: number }): CommonBufferLike
  createTexture(descriptor: {
    size: [number, number]
    mipLevelCount?: number
    format: string
    usage: number
  }): CommonTextureLike
  createBindGroup(descriptor: {
    layout: unknown
    entries: { binding: number; resource: unknown }[]
  }): unknown
  readonly queue: {
    writeBuffer(buffer: CommonBufferLike, offset: number, data: Int32Array): void
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY: boolean },
      destination: { texture: CommonTextureLike; premultipliedAlpha: boolean },
      size: [number, number],
    ): void
  }
}

export interface CommonJfaPipelines<
  P extends CommonPipelineLike = CommonPipelineLike,
  R extends CommonPipelineLike = CommonPipelineLike,
> {
  readonly workgroupDim: 8 | 16
  readonly directStore: boolean
  readonly seed: P | null
  readonly jump: P | null
  readonly jumpStore: P | null
  readonly tiledStore: P | null
  readonly resolve: R | null
}

export function prefersTiledJfa(directStore: boolean, pxRange?: number): boolean {
  return directStore && (pxRange === undefined || (pxRange > 4 && pxRange <= 12))
}

const KERNEL_NEEDS = [
  ['maxComputeInvocationsPerWorkgroup', MIN_WORKGROUP_DIMENSION ** 2],
  ['maxComputeWorkgroupSizeX', MIN_WORKGROUP_DIMENSION],
  ['maxComputeWorkgroupSizeY', MIN_WORKGROUP_DIMENSION],
  ['maxStorageBuffersPerShaderStage', COMPUTE_STORAGE_BUFFERS],
] as const satisfies readonly (readonly [keyof AtlasDeviceLimitsLike, number])[]

export function selectWorkgroupDimension(limits?: AtlasDeviceLimitsLike): 8 | 16 {
  const inv = limits?.maxComputeInvocationsPerWorkgroup ?? 256
  const wx = limits?.maxComputeWorkgroupSizeX ?? 256
  const wy = limits?.maxComputeWorkgroupSizeY ?? 256
  return inv >= CORE_WORKGROUP_DIMENSION ** 2 &&
    wx >= CORE_WORKGROUP_DIMENSION &&
    wy >= CORE_WORKGROUP_DIMENSION
    ? CORE_WORKGROUP_DIMENSION
    : MIN_WORKGROUP_DIMENSION
}

export function supportsDirectStore(features?: { has(name: string): boolean }): boolean {
  const textures = (globalThis as UsageGlobals).GPUTextureUsage
  return (
    typeof textures?.STORAGE_BINDING === 'number' &&
    textures.STORAGE_BINDING > 0 &&
    Boolean(features?.has('texture-formats-tier1'))
  )
}

export function rasterRowBytes(width: number): number {
  return Math.ceil(width / 64) * 256
}

export function jfaSteps(pxRange: number): number[] {
  const radius = Math.ceil(pxRange * 0.5) + 1
  let step = 1
  while (step * 2 - 1 < radius) step <<= 1
  const steps: number[] = []
  for (; step >= 1; step >>= 1) steps.push(step)
  return steps
}

export function checkCommonAtlasLimits(
  caller: string,
  limits: AtlasDeviceLimitsLike | undefined,
  width: number,
  height: number,
  maxStep: number,
  directStore: boolean,
  cpuHint = '',
): void {
  if (maxStep > 64) {
    throw new RangeError(`${caller}: pxRange exceeds fixed-point jump range${cpuHint}`)
  }
  if (!limits) return
  for (const [name, need] of KERNEL_NEEDS) {
    const value = limits[name]
    if (value !== undefined && value < need) {
      throw new RangeError(`${caller}: ${name}=${value}, needs ${need}${cpuHint}`)
    }
  }
  if (!directStore) {
    const fragBuffers = limits.maxStorageBuffersInFragmentStage
    if (fragBuffers !== undefined && fragBuffers < FRAGMENT_STORAGE_BUFFERS) {
      throw new RangeError(
        `${caller}: maxStorageBuffersInFragmentStage=${fragBuffers}, needs ${FRAGMENT_STORAGE_BUFFERS}${cpuHint}`,
      )
    }
  }
  const largest = limits.maxTextureDimension2D
  if (largest !== undefined && Math.max(width, height) > largest) {
    throw new RangeError(
      `${caller}: ${width}×${height} exceeds maxTextureDimension2D=${largest}${cpuHint ? '; lower maxAtlasSize' : ''}`,
    )
  }
  const bytes = Math.max(width * height * SEED_BYTES_PER_TEXEL, rasterRowBytes(width) * height)
  if (
    (limits.maxStorageBufferBindingSize !== undefined &&
      bytes > limits.maxStorageBufferBindingSize) ||
    (limits.maxBufferSize !== undefined && bytes > limits.maxBufferSize)
  ) {
    throw new RangeError(
      `${caller}: ${width}×${height} exceeds storage-buffer limits${cpuHint ? `${cpuHint} or lower maxAtlasSize` : ''}`,
    )
  }
}

export function openErrorScopes(device: {
  readonly pushErrorScope?: (filter: AtlasErrorFilter) => void
  readonly popErrorScope?: () => Promise<{ readonly message?: string } | null>
}): { close(): Promise<string | null> } {
  const push = device.pushErrorScope
  const pop = device.popErrorScope
  if (typeof push !== 'function' || typeof pop !== 'function') {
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

export function encodeJfaWork(
  device: CommonJfaDeviceLike,
  encoder: CommonCommandEncoderLike,
  pipelines: CommonJfaPipelines,
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  pxRange: number,
  steps: readonly number[],
  output: CommonTextureLike,
  transient: { destroy(): void }[],
  buffers: { COPY_DST: number; UNIFORM: number; STORAGE: number },
  textures: { COPY_SRC: number; COPY_DST: number; RENDER_ATTACHMENT: number },
): CommonTextureLike {
  const rowBytes = rasterRowBytes(width)
  const buffer = (size: number, usage: number): CommonBufferLike => {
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
  const seedBytes = width * height * SEED_BYTES_PER_TEXEL
  const tiledStore = pipelines.directStore && steps[0] === 4 ? pipelines.tiledStore : null
  const useTiled = tiledStore !== null
  const words = buffer(Math.max(seedBytes, rowBytes * height), buffers.STORAGE | buffers.COPY_DST)
  const seeds = useTiled ? null : [buffer(seedBytes, buffers.STORAGE), words]
  const params = buffer(useTiled ? 16 : steps.length * 256 + 16, buffers.UNIFORM | buffers.COPY_DST)
  const values = new Int32Array(useTiled ? 4 : steps.length * 64 + 4)
  const invPxRange = 1 / pxRange
  values.set([width, height, rowBytes / 4])
  new Float32Array(values.buffer, 12, 1)[0] = invPxRange
  if (!useTiled) {
    steps.forEach((step, index) => {
      const base = (index + 1) * 64
      values.set([width, height, step], base)
      new Float32Array(values.buffer, base * 4 + 12, 1)[0] = invPxRange
    })
  }
  device.queue.writeBuffer(params, 0, values)
  device.queue.copyExternalImageToTexture(
    { source: canvas, flipY: false },
    { texture: upload, premultipliedAlpha: false },
    [width, height],
  )
  encoder.copyTextureToBuffer(
    { texture: upload },
    { buffer: words, bytesPerRow: rowBytes, rowsPerImage: height },
    [width, height],
  )

  const bind = (
    pipeline: CommonPipelineLike,
    offset: number,
    ...storage: CommonBufferLike[]
  ): unknown =>
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: params, offset, size: 16 } },
        ...storage.map((resource, index) => ({
          binding: index + 1,
          resource: { buffer: resource },
        })),
      ],
    })
  const groupsX = Math.ceil(width / pipelines.workgroupDim)
  const groupsY = Math.ceil(height / pipelines.workgroupDim)
  const flood = encoder.beginComputePass()

  if (tiledStore) {
    const finalView = output.createView({ mipLevelCount: 1 })
    flood.setPipeline(tiledStore)
    flood.setBindGroup(
      0,
      device.createBindGroup({
        layout: tiledStore.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: params, offset: 0, size: 16 } },
          { binding: 1, resource: { buffer: words } },
          { binding: 2, resource: finalView },
        ],
      }),
    )
    flood.dispatchWorkgroups(groupsX, groupsY)
    flood.end()
    return upload
  }

  const seedPipeline = pipelines.seed!
  const jumpPipeline = pipelines.jump!
  flood.setPipeline(seedPipeline)
  flood.setBindGroup(0, bind(seedPipeline, 0, words, seeds![0]!))
  flood.dispatchWorkgroups(groupsX, groupsY)
  if (pipelines.directStore && pipelines.jumpStore) {
    const midSteps = steps.length - 1
    if (midSteps > 0) {
      flood.setPipeline(jumpPipeline)
      for (let index = 0; index < midSteps; index++) {
        const into = seeds![(index + 1) % 2]!
        flood.setBindGroup(0, bind(jumpPipeline, (index + 1) * 256, seeds![index % 2]!, into))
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
          { binding: 1, resource: { buffer: seeds![midSteps % 2]! } },
          { binding: 2, resource: finalView },
        ],
      }),
    )
    flood.dispatchWorkgroups(groupsX, groupsY)
    flood.end()
  } else {
    flood.setPipeline(jumpPipeline)
    steps.forEach((_, index) => {
      const into = seeds![(index + 1) % 2]!
      flood.setBindGroup(0, bind(jumpPipeline, (index + 1) * 256, seeds![index % 2]!, into))
      flood.dispatchWorkgroups(groupsX, groupsY)
    })
    flood.end()
    const resolve = encoder.beginRenderPass({
      colorAttachments: [
        { view: output.createView({ mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' },
      ],
    })
    resolve.setPipeline(pipelines.resolve!)
    resolve.setBindGroup(0, bind(pipelines.resolve!, 0, seeds![steps.length % 2]!))
    resolve.draw(3)
    resolve.end()
  }
  return upload
}
