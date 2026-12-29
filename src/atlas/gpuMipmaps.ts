import type {
  ColorBleedDeviceLike,
  CommonCommandEncoderLike,
  CommonPipelineLike,
  CommonTextureLike,
  JfaDeviceCache,
} from './gpuCommon.js'
import {
  bufUsageOf,
  texUsageOf,
  type VanillaGpuDevice,
  type VanillaGpuTexture,
} from './vanillaGpuHelpers.js'

/** @internal The mip blit (`mipVert`, `mipFrag`). */
export const MIP_WGSL =
  `@group(0) @binding(0) var mipSrc:texture_2d<f32>;@group(0) @binding(1) var mipSampler:sampler;\n` +
  `struct MipVarying{@builtin(position) pos:vec4f,@location(0) uv:vec2f}\n` +
  `@vertex fn mipVert(@builtin(vertex_index) vid:u32)->MipVarying{let x=f32((vid<<1u)&2u);let y=f32(vid&2u);return MipVarying(vec4f(x*2.0-1.0,1.0-y*2.0,0.0,1.0),vec2f(x,y));}\n` +
  `@fragment fn mipFrag(in:MipVarying)->@location(0) vec4f{return textureSampleLevel(mipSrc,mipSampler,in.uv,0.0);}\n`

/**
 * @internal Single-pass 16×16 shared-memory SPD compute mipmap kernel for `r8unorm` SDF atlases
 * (up to 4 consecutive even 2×2 reductions per dispatch + polyphase 3-tap box odd fallback).
 */
export const MIP_SPD_WGSL =
  `struct MipSpd{srcW:u32,srcH:u32,count:u32,off:u32}\n` +
  `@group(0) @binding(0) var<uniform> S:MipSpd;@group(0) @binding(1) var srcTex:texture_2d<f32>;\n` +
  `@group(0) @binding(2) var dst0:texture_storage_2d<r8unorm,write>;@group(0) @binding(3) var dst1:texture_storage_2d<r8unorm,write>;\n` +
  `@group(0) @binding(4) var dst2:texture_storage_2d<r8unorm,write>;@group(0) @binding(5) var dst3:texture_storage_2d<r8unorm,write>;\n` +
  `var<workgroup> wg_px:array<f32,256>;var<workgroup> wg_px2:array<f32,64>;\n` +
  `fn taps(i:u32,n:u32)->vec3f{if(n==1u){return vec3f(1.0,0.0,0.0);}if((n&1u)==0u){return vec3f(0.5,0.5,0.0);}let h=f32(n>>1u);return vec3f(h-f32(i),h,f32(i)+1.0)/f32(n);}\n` +
  `@compute @workgroup_size(16,16) fn mipSpdMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid:vec3u,@builtin(local_invocation_index) lidx:u32){\n` +
  `let wgx=wid.x+(S.off&0xffffu);let wgy=wid.y+(S.off>>16u);let x1=wgx*16u+lid.x;let y1=wgy*16u+lid.y;\n` +
  `if(S.count==0u){let dst=max(vec2u(1u),vec2u(S.srcW>>1u,S.srcH>>1u));if(x1<dst.x&&y1<dst.y){let wx=taps(x1,S.srcW);let wy=taps(y1,S.srcH);var acc=0.0;` +
  `for(var ty=0u;ty<3u;ty++){let fy=wy[ty];if(fy==0.0){continue;}let sy=i32(min(2u*y1+ty,S.srcH-1u));` +
  `for(var tx=0u;tx<3u;tx++){let fx=wx[tx];if(fx==0.0){continue;}let sx=i32(min(2u*x1+tx,S.srcW-1u));acc+=fx*fy*textureLoad(srcTex,vec2i(sx,sy),0).r;}}` +
  `textureStore(dst0,vec2i(i32(x1),i32(y1)),vec4f(acc,0.0,0.0,1.0));}return;}\n` +
  `if(x1<(S.srcW>>1u)&&y1<(S.srcH>>1u)){let sx=i32(2u*x1);let sy=i32(2u*y1);` +
  `let p=0.25*(textureLoad(srcTex,vec2i(sx,sy),0).r+textureLoad(srcTex,vec2i(sx+1,sy),0).r+textureLoad(srcTex,vec2i(sx,sy+1),0).r+textureLoad(srcTex,vec2i(sx+1,sy+1),0).r);` +
  `textureStore(dst0,vec2i(i32(x1),i32(y1)),vec4f(p,0.0,0.0,1.0));if(S.count>=2u){wg_px[lidx]=p;}}\n` +
  `for(var s=1u;s<S.count;s++){workgroupBarrier();let dim=16u>>s;if(lid.x<dim&&lid.y<dim){let gx=wgx*dim+lid.x;let gy=wgy*dim+lid.y;` +
  `if(gx<(S.srcW>>(s+1u))&&gy<(S.srcH>>(s+1u))){let stride=dim<<1u;let i=(2u*lid.y)*stride+2u*lid.x;var p:f32;` +
  `if((s&1u)==1u){p=0.25*(wg_px[i]+wg_px[i+1u]+wg_px[i+stride]+wg_px[i+stride+1u]);}else{p=0.25*(wg_px2[i]+wg_px2[i+1u]+wg_px2[i+stride]+wg_px2[i+stride+1u]);}` +
  `let pos=vec2i(i32(gx),i32(gy));if(s==1u){textureStore(dst1,pos,vec4f(p,0.0,0.0,1.0));}else if(s==2u){textureStore(dst2,pos,vec4f(p,0.0,0.0,1.0));}else{textureStore(dst3,pos,vec4f(p,0.0,0.0,1.0));}` +
  `if(s+1u<S.count){let o=lid.y*dim+lid.x;if((s&1u)==1u){wg_px2[o]=p;}else{wg_px[o]=p;}}}}}}\n`

interface CachedMipPipelines {
  readonly module: unknown
  readonly sampler: unknown
  readonly groupLayout: unknown
  readonly pipelineLayout: unknown
  r8?: CommonPipelineLike
  rgba?: CommonPipelineLike
  r8Pending?: Promise<void> | undefined
  rgbaPending?: Promise<void> | undefined
}

const mipPipelines = new WeakMap<object, CachedMipPipelines>()

function ensureMipCache(device: ColorBleedDeviceLike): CachedMipPipelines {
  let cached = mipPipelines.get(device)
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
    mipPipelines.set(device, cached)
  }
  return cached
}

function mipPipelineDescriptor(cached: CachedMipPipelines, format: 'r8unorm' | 'rgba8unorm-srgb') {
  return {
    layout: cached.pipelineLayout,
    vertex: { module: cached.module, entryPoint: 'mipVert' },
    fragment: { module: cached.module, entryPoint: 'mipFrag', targets: [{ format }] },
  }
}

function getDeviceMipPipeline(
  device: ColorBleedDeviceLike,
  format: 'r8unorm' | 'rgba8unorm-srgb',
): {
  readonly pipeline: CommonPipelineLike
  readonly sampler: unknown
  readonly layout: unknown
} {
  const cached = ensureMipCache(device)
  const key = format === 'r8unorm' ? 'r8' : 'rgba'
  let pipeline = cached[key]
  if (!pipeline) {
    pipeline = device.createRenderPipeline(mipPipelineDescriptor(cached, format))
    cached[key] = pipeline
  }
  return {
    pipeline,
    sampler: cached.sampler,
    layout: cached.groupLayout ?? pipeline.getBindGroupLayout(0),
  }
}

export function hasDeviceMipPipeline(
  device: ColorBleedDeviceLike,
  format: 'r8unorm' | 'rgba8unorm-srgb',
): boolean {
  const cached = mipPipelines.get(device)
  return Boolean(cached && (format === 'r8unorm' ? cached.r8 : cached.rgba))
}

export function prepareMipPipelineAsync(
  device: ColorBleedDeviceLike,
  format: 'r8unorm' | 'rgba8unorm-srgb',
): Promise<void> {
  if (typeof device.createRenderPipelineAsync !== 'function') return Promise.resolve()
  const cached = ensureMipCache(device)
  const key = format === 'r8unorm' ? 'r8' : 'rgba'
  const pendingKey = format === 'r8unorm' ? 'r8Pending' : 'rgbaPending'
  if (cached[key]) return Promise.resolve()
  const inflight = cached[pendingKey]
  if (inflight) return inflight
  const job = device.createRenderPipelineAsync(mipPipelineDescriptor(cached, format)).then(
    (pipeline) => {
      if (cached[pendingKey] === job) cached[pendingKey] = undefined
      if (mipPipelines.get(device) === cached) cached[key] ??= pipeline
    },
    (error: unknown) => {
      if (cached[pendingKey] === job) cached[pendingKey] = undefined
      throw error
    },
  )
  cached[pendingKey] = job
  job.catch(() => undefined)
  return job
}

export function encodeMipmapChain(
  device: ColorBleedDeviceLike,
  encoder: CommonCommandEncoderLike,
  texture: CommonTextureLike,
  mipLevelCount: number,
  format: 'r8unorm' | 'rgba8unorm-srgb',
): void {
  if (mipLevelCount <= 1) return
  const { pipeline, sampler, layout } = getDeviceMipPipeline(device, format)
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

/** The compiled SPD pass, and the scratch views bound where a dispatch writes fewer levels. */
interface SpdMipPipeline {
  readonly pipeline: ReturnType<VanillaGpuDevice['createComputePipeline']>
  readonly layout: unknown
  readonly dummyViews: readonly unknown[]
  readonly dummyTexture: VanillaGpuTexture
}

const spdPipelines = new WeakMap<VanillaGpuDevice, SpdMipPipeline>()
const spdPending = new WeakMap<VanillaGpuDevice, Promise<SpdMipPipeline>>()
const spdProven = new WeakSet<VanillaGpuDevice>()
const spdProvenPending = new WeakSet<VanillaGpuDevice>()
const PREWARMED_ATLAS_KEY = Symbol.for('ultraTextPrewarmedAtlas')
const consumedPrewarmedSpd = new WeakSet<object>()

interface PrewarmedSpdEntry {
  readonly groupLayout?: unknown
  readonly pipelineLayout?: unknown
  readonly promise?: Promise<CommonPipelineLike>
  readonly proven?: boolean | Promise<boolean>
}

export function isSpdProven(device: VanillaGpuDevice): boolean {
  return spdProven.has(device)
}

export function markSpdProven(device: VanillaGpuDevice): void {
  spdProven.add(device)
}

export function spdWaiting(device: VanillaGpuDevice): boolean {
  return spdProvenPending.has(device)
}

export function clearDeviceMipPipelines(device: VanillaGpuDevice): void {
  mipPipelines.delete(device)
  spdPending.delete(device)
  spdProven.delete(device)
  spdProvenPending.delete(device)
  spdPipelines.get(device)?.dummyTexture.destroy()
  spdPipelines.delete(device)
}

export function canUseSpdMips(
  device: VanillaGpuDevice,
  { directStore, workgroupDim }: Pick<JfaDeviceCache, 'directStore' | 'workgroupDim'>,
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

function finishSpdPipeline(
  device: VanillaGpuDevice,
  pipeline: CommonPipelineLike,
  groupLayout: unknown,
): SpdMipPipeline {
  const existing = spdPipelines.get(device)
  if (existing) return existing
  const { dummyTexture, dummyViews } = buildSpdDummy(device)
  const built: SpdMipPipeline = {
    pipeline,
    layout: groupLayout ?? pipeline.getBindGroupLayout(0),
    dummyViews,
    dummyTexture,
  }
  spdPipelines.set(device, built)
  return built
}

function createSpdSetup(device: VanillaGpuDevice) {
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
  const descriptor = {
    label: 'ultra-text spd-mips',
    layout: pipelineLayout,
    compute: { module, entryPoint: 'mipSpdMain' },
  }
  return { descriptor, groupLayout }
}

function runAsyncSpdSetup(device: VanillaGpuDevice): Promise<SpdMipPipeline> {
  const setup = createSpdSetup(device)
  const job = device.createComputePipelineAsync!(setup.descriptor).then(
    (pipeline) => {
      if (spdPending.get(device) === job) spdPending.delete(device)
      return finishSpdPipeline(device, pipeline, setup.groupLayout)
    },
    (error: unknown) => {
      if (spdPending.get(device) === job) spdPending.delete(device)
      throw error
    },
  )
  spdPending.set(device, job)
  job.catch(() => undefined)
  return job
}

export function getSpdMips(device: VanillaGpuDevice): SpdMipPipeline {
  const existing = spdPipelines.get(device)
  if (existing) return existing
  const setup = createSpdSetup(device)
  return finishSpdPipeline(
    device,
    device.createComputePipeline(setup.descriptor),
    setup.groupLayout,
  )
}

export function hasSpdMips(device: VanillaGpuDevice): boolean {
  return spdPipelines.has(device)
}

function adoptPrewarmedSpd(device: VanillaGpuDevice): Promise<SpdMipPipeline> | undefined {
  const prewarmed = (device as unknown as Record<symbol, { spd?: PrewarmedSpdEntry } | undefined>)[
    PREWARMED_ATLAS_KEY
  ]?.spd
  if (
    !prewarmed ||
    consumedPrewarmedSpd.has(prewarmed) ||
    typeof prewarmed.promise?.then !== 'function'
  ) {
    return undefined
  }
  consumedPrewarmedSpd.add(prewarmed)
  let prewarmFailed = false
  if (prewarmed.proven === true) {
    spdProven.add(device)
  } else if (typeof (prewarmed.proven as PromiseLike<boolean> | undefined)?.then === 'function') {
    spdProvenPending.add(device)
    void (prewarmed.proven as Promise<unknown>).then(
      (ok) => {
        spdProvenPending.delete(device)
        if (ok === true && !prewarmFailed) spdProven.add(device)
      },
      () => {
        spdProvenPending.delete(device)
      },
    )
  }
  const job = prewarmed.promise.then(
    (pipeline) => {
      if (spdPending.get(device) === job) spdPending.delete(device)
      return finishSpdPipeline(device, pipeline, prewarmed.groupLayout ?? null)
    },
    (error: unknown) => {
      prewarmFailed = true
      spdProven.delete(device)
      if (spdPending.get(device) === job) spdPending.delete(device)
      if (typeof device.createComputePipelineAsync === 'function') {
        return runAsyncSpdSetup(device)
      }
      throw error
    },
  )
  spdPending.set(device, job)
  job.catch(() => undefined)
  return job
}

export function prepareSpdMips(device: VanillaGpuDevice): Promise<void> {
  if (spdPipelines.has(device)) return Promise.resolve()
  const job =
    spdPending.get(device) ??
    adoptPrewarmedSpd(device) ??
    (typeof device.createComputePipelineAsync === 'function' ? runAsyncSpdSetup(device) : undefined)
  return job ? job.then(() => undefined) : Promise.resolve()
}

const spdUniform = new Uint32Array(4)

export function encodeSpdMips(
  device: VanillaGpuDevice,
  encoder: ReturnType<VanillaGpuDevice['createCommandEncoder']>,
  texture: VanillaGpuTexture,
  width: number,
  height: number,
  mipLevelCount: number,
  spd: Omit<SpdMipPipeline, 'dummyTexture'>,
  pool: {
    ringAlloc(bytes: number, usage: number): { buffer: { destroy(): void }; offset: number }
  },
  dirtyRect?: {
    readonly x0: number
    readonly y0: number
    readonly x1: number
    readonly y1: number
  },
): void {
  if (mipLevelCount < 2) return
  const bufUsage = bufUsageOf()
  const view = (baseMipLevel: number) => texture.createView({ baseMipLevel, mipLevelCount: 1 })
  const pass = encoder.beginComputePass()
  pass.setPipeline(spd.pipeline)
  const uniform = spdUniform
  const tileX0 = dirtyRect ? Math.floor(dirtyRect.x0 / 64) * 64 : 0
  const tileY0 = dirtyRect ? Math.floor(dirtyRect.y0 / 64) * 64 : 0
  const tileX1 = dirtyRect ? Math.min(width, Math.ceil(dirtyRect.x1 / 64) * 64) : width
  const tileY1 = dirtyRect ? Math.min(height, Math.ceil(dirtyRect.y1 / 64) * 64) : height

  let srcW = width
  let srcH = height
  let k = 1
  while (k < mipLevelCount) {
    let count = 0
    let pw = srcW
    let ph = srcH
    while (count < 4 && k + count < mipLevelCount && pw >= 2 && ph >= 2 && ((pw | ph) & 1) === 0) {
      count++
      pw >>= 1
      ph >>= 1
    }
    const steps = count || 1
    const totalWgX = Math.ceil(Math.max(1, srcW >> 1) / 16)
    const totalWgY = Math.ceil(Math.max(1, srcH >> 1) / 16)
    let wgX0 = 0
    let wgY0 = 0
    let wgCountX = totalWgX
    let wgCountY = totalWgY
    if (dirtyRect && k <= 6) {
      const wgSpan = 16 << k
      const pad = count === 0 ? 1 << k : 0
      wgX0 = Math.max(0, Math.floor((tileX0 - pad) / wgSpan))
      wgY0 = Math.max(0, Math.floor((tileY0 - pad) / wgSpan))
      wgCountX = Math.max(1, Math.min(totalWgX, Math.ceil(tileX1 / wgSpan)) - wgX0)
      wgCountY = Math.max(1, Math.min(totalWgY, Math.ceil(tileY1 / wgSpan)) - wgY0)
    }
    uniform[0] = srcW
    uniform[1] = srcH
    uniform[2] = count
    uniform[3] = wgX0 | (wgY0 << 16)
    const slot = pool.ringAlloc(16, bufUsage.UNIFORM | bufUsage.COPY_DST)
    device.queue.writeBuffer(slot.buffer, slot.offset, uniform)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: spd.layout,
        entries: [
          { binding: 0, resource: { buffer: slot.buffer, offset: slot.offset, size: 16 } },
          { binding: 1, resource: view(k - 1) },
          { binding: 2, resource: view(k) },
          { binding: 3, resource: steps > 1 ? view(k + 1) : spd.dummyViews[1]! },
          { binding: 4, resource: steps > 2 ? view(k + 2) : spd.dummyViews[2]! },
          { binding: 5, resource: steps > 3 ? view(k + 3) : spd.dummyViews[3]! },
        ],
      }),
    )
    pass.dispatchWorkgroups(wgCountX, wgCountY)
    srcW = Math.max(1, srcW >> steps)
    srcH = Math.max(1, srcH >> steps)
    k += steps
  }
  pass.end()
}
