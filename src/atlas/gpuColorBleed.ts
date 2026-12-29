import type { AtlasGpuPool } from './gpuUpload.js'
import type {
  ColorBleedDeviceLike,
  CommonCommandEncoderLike,
  CommonPipelineLike,
  CommonTextureLike,
  DeferredColorBleed,
} from './gpuCommon.js'
import type * as MipMod from './gpuMipmaps.js'
import { bufUsageOf, mipCount, texUsageOf } from './vanillaGpuHelpers.js'

const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1

/**
 * @internal GPU colour-band classifier + full-band separable nearest-ink bleed shader writing
 * directly into an sRGB render attachment (`rgba8unorm-srgb`) for hardware linearisation and
 * mipmapping.
 */
export const COLOR_BLEED_WGSL =
  `struct BleedParams{w:u32,h:u32,r:u32,hLim:u32}\n` +
  `@group(0) @binding(0) var<uniform> B:BleedParams;\n` +
  `@group(0) @binding(1) var whiteTex:texture_2d<f32>;@group(0) @binding(2) var blackTex:texture_2d<f32>;\n` +
  `@group(0) @binding(4) var<storage,read_write> hSeedOut:array<u32>;@group(0) @binding(6) var<storage,read> hSeedIn:array<u32>;\n` +
  // 0 is empty, 1 a colour pixel, 2 a pixel of the text's own colour.
  `fn cls(x:u32,y:u32)->u32{let p=vec2u(x,y);let wv=vec4u(textureLoad(whiteTex,p,0)*255.0+0.5);if(wv.a<128u){return 0u;}\n` +
  `let bv=vec4u(textureLoad(blackTex,p,0)*255.0+0.5);return select(1u,2u,all(wv.rgb>=bv.rgb+128u));}\n` +
  `var<workgroup> hwRaw:array<u32,64>;var<workgroup> hm0:atomic<u32>;var<workgroup> hm1:atomic<u32>;\n` +
  `var<workgroup> hsm0:atomic<u32>;var<workgroup> hsm1:atomic<u32>;var<workgroup> hu0:u32;var<workgroup> hu1:u32;\n` +
  `@compute @workgroup_size(64,1) fn horizMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
  `let y=wid.y;if(y>=B.hLim){return;}\n` +
  `let bx=wid.x*64u;let x=bx+lid;let valid=x<B.w;var r0=0u;if(valid){r0=cls(x,y);}hwRaw[lid]=r0;\n` +
  `if(r0!=0u){if(lid<32u){atomicOr(&hm0,1u<<lid);}else{atomicOr(&hm1,1u<<(lid-32u));}}\n` +
  `workgroupBarrier();if(lid==0u){hu0=atomicLoad(&hm0);hu1=atomicLoad(&hm1);}\n` +
  `let bm0=workgroupUniformLoad(&hu0);let bm1=workgroupUniformLoad(&hu1);\n` +
  `let tileHasInk=(bm0|bm1)!=0u;var leftSeed=0u;\n` +
  `if(bx>0u&&(bm0&1u)==0u){\n` +
  `let firstInk=select(0u,select(32u+firstTrailingBit(bm1),firstTrailingBit(bm0),bm0!=0u),tileHasInk);\n` +
  `let minSx=select(0,max(0,i32(bx)-i32(firstInk)),tileHasInk);var sb=i32(bx)-64;\n` +
  `loop{if(lid==0u){atomicStore(&hsm0,0u);atomicStore(&hsm1,0u);}workgroupBarrier();\n` +
  `let sx=sb+i32(lid);if(sx>=minSx){let rv=cls(u32(sx),y);if(rv!=0u){if(lid<32u){atomicOr(&hsm0,1u<<lid);}else{atomicOr(&hsm1,1u<<(lid-32u));}}}\n` +
  `workgroupBarrier();if(lid==0u){hu0=atomicLoad(&hsm0);hu1=atomicLoad(&hsm1);}let c0=workgroupUniformLoad(&hu0);let c1=workgroupUniformLoad(&hu1);\n` +
  `if((c0|c1)!=0u){let bestLid=select(firstLeadingBit(c0),32u+firstLeadingBit(c1),c1!=0u);let sxu=u32(sb+i32(bestLid));leftSeed=sxu|(cls(sxu,y)<<14u);break;}\n` +
  `if(sb<=minSx){break;}sb-=64;}}\n` +
  `var rightSeed=0u;let lastInk=select(0u,select(firstLeadingBit(bm0),32u+firstLeadingBit(bm1),bm1!=0u),tileHasInk);\n` +
  `if(bx+64u<B.w&&(bm1&0x80000000u)==0u&&(!tileHasInk||lastInk<62u)){\n` +
  `let maxRx=select(B.w-1u,min(B.w-1u,bx+125u-lastInk),tileHasInk);var sb=bx+64u;\n` +
  `loop{if(lid==0u){atomicStore(&hsm0,0u);atomicStore(&hsm1,0u);}workgroupBarrier();\n` +
  `let rx=sb+lid;if(rx<=maxRx){let rv=cls(rx,y);if(rv!=0u){if(lid<32u){atomicOr(&hsm0,1u<<lid);}else{atomicOr(&hsm1,1u<<(lid-32u));}}}\n` +
  `workgroupBarrier();if(lid==0u){hu0=atomicLoad(&hsm0);hu1=atomicLoad(&hsm1);}let c0=workgroupUniformLoad(&hu0);let c1=workgroupUniformLoad(&hu1);\n` +
  `if((c0|c1)!=0u){let bestLid=select(32u+firstTrailingBit(c1),firstTrailingBit(c0),c0!=0u);let rxu=sb+bestLid;rightSeed=rxu|(cls(rxu,y)<<14u);break;}\n` +
  `if(sb+63u>=maxRx){break;}sb+=64u;}}\n` +
  // A seed is 16 bits, two to a word: its column, and its class above bit 14.
  `var sd=0u;if(r0!=0u){sd=x|(r0<<14u);}else if(valid){\n` +
  `var loL=0u;var hiL=0u;var loR=0u;var hiR=0u;\n` +
  `if(lid<32u){loL=bm0&((1u<<lid)-1u);loR=bm0&select((~1u)<<lid,0u,lid==31u);hiR=bm1;}else{let s=lid-32u;loL=bm0;hiL=bm1&((1u<<s)-1u);hiR=bm1&select((~1u)<<s,0u,s==31u);}\n` +
  `var leftV=leftSeed;if((loL|hiL)!=0u){let llid=select(firstLeadingBit(loL),32u+firstLeadingBit(hiL),hiL!=0u);leftV=(bx+llid)|(hwRaw[llid]<<14u);}\n` +
  `var rightV=rightSeed;if((loR|hiR)!=0u){let rlid=select(32u+firstTrailingBit(hiR),firstTrailingBit(loR),loR!=0u);rightV=(bx+rlid)|(hwRaw[rlid]<<14u);}\n` +
  `let dL=select(0xffffffffu,x-(leftV&0x3fffu),leftV!=0u);let dR=select(0xffffffffu,(rightV&0x3fffu)-x,rightV!=0u);\n` +
  `sd=select(rightV,leftV,dL<=dR);}\n` +
  `workgroupBarrier();hwRaw[lid]=sd;workgroupBarrier();let sw=(B.w+1u)>>1u;let o=wid.x*32u+lid;\n` +
  `if(lid<32u&&o<sw){hSeedOut[y*sw+o]=hwRaw[2u*lid]|(hwRaw[2u*lid+1u]<<16u);}}\n` +
  `fn seed(x:u32,y:u32)->u32{return extractBits(hSeedIn[y*((B.w+1u)>>1u)+(x>>1u)],(x&1u)*16u,16u);}\n` +
  `@vertex fn bleedVert(@builtin(vertex_index) vid:u32)->@builtin(position) vec4f{let x=f32((vid<<1u)&2u);let y=f32(vid&2u);return vec4f(x*2.0-1.0,1.0-y*2.0,0.0,1.0);}\n` +
  `@fragment fn bleedResolveFrag(@builtin(position) pos:vec4f)->@location(0) vec4f{\n` +
  `let x=u32(pos.x);let y=u32(pos.y);if(x>=B.w||y>=B.hLim){return vec4f(0.0);}\n` +
  `let r=min(B.r,max(y,B.hLim-1u-y));var bestD2=0x7fffffffu;var bestSeed=0u;var bestSy=0u;\n` +
  `let hs0=seed(x,y);if(hs0!=0u){let dx=i32(hs0&0x3fffu)-i32(x);bestD2=u32(dx*dx);bestSeed=hs0;bestSy=y;}\n` +
  `for(var d=1u;d<=r;d++){let d2min=d*d;if(d2min>=bestD2){break;}\n` +
  `if(y>=d){let sy=y-d;let hs=seed(x,sy);if(hs!=0u){let dx=i32(hs&0x3fffu)-i32(x);let d2=u32(dx*dx)+d2min;if(d2<bestD2){bestD2=d2;bestSeed=hs;bestSy=sy;}}}\n` +
  `if(y+d<B.hLim){let sy=y+d;let hs=seed(x,sy);if(hs!=0u){let dx=i32(hs&0x3fffu)-i32(x);let d2=u32(dx*dx)+d2min;if(d2<bestD2){bestD2=d2;bestSeed=hs;bestSy=sy;}}}}\n` +
  `if((bestSeed>>14u)!=1u){return vec4f(0.0);}\n` +
  `let c=textureLoad(blackTex,vec2u(bestSeed&0x3fffu,bestSy),0).rgb;\n` +
  `let lin=select(c*(1.0/12.92),pow((c+0.055)*(1.0/1.055),vec3f(2.4)),c>vec3f(0.04045));return vec4f(lin,1.0);}\n`

interface CachedBleedPipelines {
  readonly horiz: CommonPipelineLike
  readonly resolve: CommonPipelineLike
  readonly horizLayout: unknown
  readonly resolveLayout: unknown
}

const bleedPipelineCache = new WeakMap<object, CachedBleedPipelines>()
const bleedPipelinePending = new WeakMap<object, Promise<CachedBleedPipelines>>()

function createBleedSetup(device: ColorBleedDeviceLike) {
  const module = device.createShaderModule({
    label: 'ultra-text color bleed',
    code: COLOR_BLEED_WGSL,
  })
  let horizLayout: unknown = 'auto'
  let resolveLayout: unknown = 'auto'
  let horizPipeLayout: unknown = 'auto'
  let resolvePipeLayout: unknown = 'auto'
  if (
    typeof device.createBindGroupLayout === 'function' &&
    typeof device.createPipelineLayout === 'function'
  ) {
    const COMPUTE = 4
    const FRAGMENT = 2
    const u = (vis: number) => ({
      binding: 0,
      visibility: vis,
      buffer: { type: 'uniform', minBindingSize: 16 },
    })
    const tex = (binding: number, visibility: number) => ({
      binding,
      visibility,
      texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
    })
    horizLayout = device.createBindGroupLayout({
      entries: [
        u(COMPUTE),
        tex(1, COMPUTE),
        tex(2, COMPUTE),
        { binding: 4, visibility: COMPUTE, buffer: { type: 'storage' } },
      ],
    })
    horizPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [horizLayout] })
    resolveLayout = device.createBindGroupLayout({
      entries: [
        u(FRAGMENT),
        tex(2, FRAGMENT),
        { binding: 6, visibility: FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    })
    resolvePipeLayout = device.createPipelineLayout({ bindGroupLayouts: [resolveLayout] })
  }
  const horizDesc = {
    layout: horizPipeLayout,
    compute: { module, entryPoint: 'horizMain' },
  }
  const resolveDesc = {
    layout: resolvePipeLayout,
    vertex: { module, entryPoint: 'bleedVert' },
    fragment: { module, entryPoint: 'bleedResolveFrag', targets: [{ format: 'rgba8unorm-srgb' }] },
  }
  const finish = (horiz: CommonPipelineLike, resolve: CommonPipelineLike): CachedBleedPipelines => {
    const built: CachedBleedPipelines = {
      horiz,
      resolve,
      horizLayout: horizLayout === 'auto' ? horiz.getBindGroupLayout(0) : horizLayout,
      resolveLayout: resolveLayout === 'auto' ? resolve.getBindGroupLayout(0) : resolveLayout,
    }
    bleedPipelineCache.set(device, built)
    return built
  }
  return { horizDesc, resolveDesc, finish }
}

function getBleedPipelines(device: ColorBleedDeviceLike): CachedBleedPipelines {
  const existing = bleedPipelineCache.get(device)
  if (existing) return existing
  const setup = createBleedSetup(device)
  return setup.finish(
    device.createComputePipeline(setup.horizDesc),
    device.createRenderPipeline(setup.resolveDesc),
  )
}

export function hasDeviceBleedPipelines(device: ColorBleedDeviceLike): boolean {
  return bleedPipelineCache.has(device)
}

export function prepareBleed(device: ColorBleedDeviceLike): Promise<void> {
  if (
    bleedPipelineCache.has(device) ||
    typeof device.createComputePipelineAsync !== 'function' ||
    typeof device.createRenderPipelineAsync !== 'function'
  ) {
    return Promise.resolve()
  }
  const inflight = bleedPipelinePending.get(device)
  if (inflight) return inflight.then(() => undefined)
  const setup = createBleedSetup(device)
  const job = Promise.all([
    device.createComputePipelineAsync(setup.horizDesc),
    device.createRenderPipelineAsync(setup.resolveDesc),
  ]).then(
    ([horiz, resolve]) => {
      bleedPipelinePending.delete(device)
      return setup.finish(horiz, resolve)
    },
    (error: unknown) => {
      if (bleedPipelinePending.get(device) === job) bleedPipelinePending.delete(device)
      throw error
    },
  )
  bleedPipelinePending.set(device, job)
  job.catch(() => undefined)
  return job.then(() => undefined)
}

function activeBleedHeight(
  white: Uint8ClampedArray,
  width: number,
  height: number,
  pxRange: number,
): number {
  let lastInk = -1
  if (LITTLE_ENDIAN && (white.byteOffset & 3) === 0) {
    const light32 = new Int32Array(white.buffer, white.byteOffset, white.byteLength >>> 2)
    for (let i = light32.length - 1; i >= 0; i--) {
      if (light32[i]! < 0) {
        lastInk = i
        break
      }
    }
  } else {
    for (let i = width * height - 1; i >= 0; i--) {
      if (white[i * 4 + 3]! >= 128) {
        lastInk = i
        break
      }
    }
  }
  if (lastInk < 0) return 0
  const lastRow = Math.floor(lastInk / width)
  if (height <= 512 || height - (lastRow + 1) <= 256) return height
  return Math.min(height, lastRow + 1 + Math.max(pxRange * 4, 128))
}

function encodeColorBleedPasses(
  device: ColorBleedDeviceLike,
  encoder: CommonCommandEncoderLike,
  bleed: Pick<DeferredColorBleed, 'white' | 'black' | 'width' | 'height' | 'pxRange'>,
  pool: AtlasGpuPool,
  transient: { destroy(): void }[],
  targetTex: CommonTextureLike,
): void {
  const { width, height, pxRange, white, black } = bleed
  const hLim = activeBleedHeight(white, width, height, pxRange)
  const bufUsage = bufUsageOf()
  const texUsage = texUsageOf()
  const pipes = getBleedPipelines(device)
  const wTex = pool.uploadTexture(
    width,
    height,
    'rgba8unorm',
    texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
  )
  transient.push(wTex)
  const bTex = pool.uploadTexture(
    width,
    height,
    'rgba8unorm',
    texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
  )
  transient.push(bTex)
  const bytes = ((width + 1) >> 1) * Math.max(1, hLim) * 4
  const hSeedBuf = pool.buffer(bytes, bufUsage.STORAGE)
  transient.push(hSeedBuf)
  const slot = pool.ringAlloc(16, bufUsage.UNIFORM | bufUsage.COPY_DST)
  const radius = Math.max(width, hLim)
  device.queue.writeBuffer(slot.buffer, slot.offset, new Uint32Array([width, height, radius, hLim]))
  if (hLim > 0) {
    device.queue.writeTexture(
      { texture: wTex },
      white,
      { offset: 0, bytesPerRow: width * 4, rowsPerImage: hLim },
      [width, hLim],
    )
    device.queue.writeTexture(
      { texture: bTex },
      black,
      { offset: 0, bytesPerRow: width * 4, rowsPerImage: hLim },
      [width, hLim],
    )
  }

  const pBind = { buffer: slot.buffer, offset: slot.offset, size: 16 }
  const seedBind = { buffer: hSeedBuf, offset: 0, size: bytes }
  const comp = encoder.beginComputePass()
  const whiteView = wTex.createView()
  const blackView = bTex.createView()
  comp.setPipeline(pipes.horiz)
  comp.setBindGroup(
    0,
    device.createBindGroup({
      layout: pipes.horizLayout,
      entries: [
        { binding: 0, resource: pBind },
        { binding: 1, resource: whiteView },
        { binding: 2, resource: blackView },
        { binding: 4, resource: seedBind },
      ],
    }),
  )
  comp.dispatchWorkgroups(Math.ceil(width / 64), Math.max(1, hLim))
  comp.end()

  const ren = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: targetTex.createView({ baseMipLevel: 0, mipLevelCount: 1 }),
        loadOp: 'clear',
        storeOp: 'store',
      },
    ],
  })
  ren.setPipeline(pipes.resolve)
  ren.setBindGroup(
    0,
    device.createBindGroup({
      layout: pipes.resolveLayout,
      entries: [
        { binding: 0, resource: pBind },
        { binding: 2, resource: blackView },
        { binding: 6, resource: seedBind },
      ],
    }),
  )
  ren.draw(3)
  ren.end()
}

/** Encodes a deferred colour band into a new texture: the bleed, then its mips with `mipMod`. */
export function encodeGpuColorBleed(
  device: ColorBleedDeviceLike,
  encoder: CommonCommandEncoderLike,
  bleed: DeferredColorBleed,
  pool: AtlasGpuPool,
  transient: { destroy(): void }[],
  mipMod: typeof MipMod | undefined,
): CommonTextureLike {
  const { width, height } = bleed
  const texUsage = texUsageOf()
  const mipLevelCount = mipCount(width, height, mipMod !== undefined)
  const texture = device.createTexture({
    size: [width, height],
    mipLevelCount,
    format: 'rgba8unorm-srgb',
    usage:
      texUsage.TEXTURE_BINDING | texUsage.COPY_DST | texUsage.COPY_SRC | texUsage.RENDER_ATTACHMENT,
  })
  try {
    encodeColorBleedPasses(device, encoder, bleed, pool, transient, texture)
    mipMod?.encodeMipmapChain(device, encoder, texture, mipLevelCount, 'rgba8unorm-srgb')
    return texture
  } catch (error) {
    texture.destroy()
    throw error
  }
}

/** Encodes an incremental colour-band patch and copies its runs into `liveColorTex`. */
export function encodeGpuColorBleedPatch(
  device: ColorBleedDeviceLike,
  encoder: CommonCommandEncoderLike & {
    copyTextureToTexture(
      source: { texture: CommonTextureLike; origin?: [number, number] },
      destination: { texture: CommonTextureLike; origin?: [number, number] },
      copySize: [number, number],
    ): void
  },
  bleed: Pick<DeferredColorBleed, 'white' | 'black' | 'width' | 'height' | 'pxRange'>,
  pool: AtlasGpuPool,
  transient: { destroy(): void }[],
  liveColorTex: CommonTextureLike & { readonly mipLevelCount?: number },
  bandTop: number,
  colorPatchTop: number,
  runs: readonly { x: number; y: number; top: number; width: number; height: number }[],
  mipMod: typeof MipMod | undefined,
): void {
  const { width, height } = bleed
  const texUsage = texUsageOf()
  const patchTex = pool.uploadTexture(
    width,
    height,
    'rgba8unorm-srgb',
    texUsage.COPY_SRC | texUsage.RENDER_ATTACHMENT,
  )
  transient.push(patchTex)
  encodeColorBleedPasses(device, encoder, bleed, pool, transient, patchTex)
  for (const run of runs) {
    encoder.copyTextureToTexture(
      { texture: patchTex, origin: [0, run.top - colorPatchTop] },
      { texture: liveColorTex, origin: [run.x, run.y - bandTop] },
      [run.width, run.height],
    )
  }
  const mips = liveColorTex.mipLevelCount ?? 1
  if (mips > 1) mipMod?.encodeMipmapChain(device, encoder, liveColorTex, mips, 'rgba8unorm-srgb')
}
