import type { VanillaGlyphInstances } from './vanillaBounds.js'
import type { VanillaGpuDevice, VanillaGpuTexture, VanillaSdfAtlas } from './vanillaGpuHelpers.js'

/** Single-channel SDF overlay. Local coordinates are Y-up, as in packGlyphInstances. */
export const SDF_WGSL = /* wgsl */ `
override linearize: bool = false;
struct Params { transform: mat4x4f, unitRange: vec2f }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var field: texture_2d<f32>;
@group(0) @binding(2) var filtering: sampler;
struct Vertex { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f }
@vertex fn vert(@builtin(vertex_index) id: u32, @location(0) rect: vec4f,
                @location(1) uv: vec4f, @location(2) color: vec4f, @location(3) z: f32) -> Vertex {
  let q = vec2f(f32(id & 1u), f32(id >> 1u));
  let p = params.transform * vec4f(mix(rect.xy, rect.zw, q), z, 1.0);
  var ink = color;
  if (linearize) {
    ink = vec4f(select(pow((color.rgb+0.055)/1.055, vec3f(2.4)),
                       color.rgb/12.92, color.rgb<=vec3f(0.04045)), color.a);
  }
  return Vertex(p, mix(uv.xy, uv.zw, q), ink);
}
@fragment fn frag(v: Vertex) -> @location(0) vec4f {
  let dx = dpdx(v.uv);
  let dy = dpdy(v.uv);
  let scale = inverseSqrt(max(dx*dx + dy*dy, vec2f(1e-18)));
  let slope = max(dot(params.unitRange, scale) * 0.5, 1.0);
  let d = textureSampleLevel(field, filtering, v.uv, 0.0).r;
  let alpha = v.color.a * saturate(0.5 + (d - 0.5) * slope);
  return vec4f(v.color.rgb * alpha, alpha);
}
`

export interface VanillaSdfPipelineOptions {
  /**
   * Color attachment format. Defaults to bgra8unorm. The `-srgb` formats receive linear
   * colors, all others (rgba16float included) the sRGB values of the CSS colors.
   */
  format?: string
  /** Match an existing multisampled render pass. */
  sampleCount?: number
  /** Optional depth attachment. Depth is tested but never written. */
  depthFormat?: string
  depthCompare?: string
}

export interface VanillaSdfBatchOptions {
  /** Column-major 4×4 transform from local coordinates into WebGPU clip space. */
  transform: ArrayLike<number>
  /** Ordered per-glyph source counts, e.g. from createGlyphReveal. */
  reveal?: Uint32Array | undefined
}

/** Structural subset accepted by both native GPUDevice and the vanilla controller. */
export interface VanillaSdfDevice extends Pick<
  VanillaGpuDevice,
  'createBuffer' | 'createSampler' | 'createShaderModule'
> {
  createTexture(descriptor: object): VanillaGpuTexture
  createRenderPipeline(descriptor: object): VanillaSdfPipeline['pipeline']
  createRenderPipelineAsync?(descriptor: object): Promise<VanillaSdfPipeline['pipeline']>
  createBindGroup(descriptor: object): unknown
  readonly queue: {
    writeBuffer(buffer: unknown, offset: number, data: BufferSource & ArrayBufferView): void
    writeTexture(
      destination: object,
      data: BufferSource & ArrayBufferView,
      layout: object,
      size: [number, number],
    ): void
  }
}

export interface VanillaSdfRenderPass {
  setPipeline(pipeline: unknown): void
  setBindGroup(index: number, group: unknown): void
  setVertexBuffer(slot: number, buffer: unknown): void
  draw(vertices: number, instances: number): void
}

export interface VanillaSdfBatch {
  /** Draw the visible prefix. Without a reveal map the cutoff counts glyph instances. */
  draw(pass: VanillaSdfRenderPass, visibleCharacters?: number): void
  /** Update before submission. Use separate batches for distinct transforms in a single submit. */
  setTransform(transform: ArrayLike<number>): void
  /** Free the buffers and release this batch's share of any CPU atlas upload. */
  dispose(): void
}

type Atlas = Pick<VanillaSdfAtlas, 'data' | 'gpuTexture' | 'width' | 'height' | 'pxRange'>

export interface VanillaSdfPipeline {
  readonly pipeline: { getBindGroupLayout(index: number): unknown }
  /**
   * Snapshot static geometry once. A supplied GPU atlas is borrowed and must outlive
   * its batches. Pass the same CPU atlas object to share one R8 upload per pipeline.
   * Only monochrome SDF coverage is drawn, without a companion color layer.
   */
  prepare(
    atlas: Atlas,
    glyphs: VanillaGlyphInstances,
    options: VanillaSdfBatchOptions,
  ): VanillaSdfBatch
}

const STRIDE = 40

// Bake clips and support trims into the static quad once. Keep UVs in float
// after clipping so a subtexel trim does not shift the contours.
function vertices(glyphs: VanillaGlyphInstances): Uint8Array<ArrayBuffer> {
  const { count, rects, uvRects, clips, colors, trims, metadata, metaItemSize, uniformZ } = glyphs
  const bytes = new Uint8Array(count * STRIDE)
  const values = new Float32Array(bytes.buffer)
  for (let i = 0; i < count; i++) {
    const base = i * (STRIDE / 4)
    const off = i * 4
    for (let axis = 0; axis < 2; axis++) {
      const j = off + axis
      const start = rects[j]!
      const size = rects[j + 2]! - start
      const uv = uvRects[j]!
      const span = uvRects[j + 2]! - uv
      if (size <= 0 || !span) continue
      let lo = clips ? Math.max(0, (clips[j]! - start) / size) : 0
      let hi = clips ? Math.min(1, (clips[j + 2]! - start) / size) : 1
      if (trims) {
        lo = Math.max(lo, (trims[j]! - uv) / span)
        hi = Math.min(hi, (trims[j + 2]! - uv) / span)
      }
      if (lo >= hi) continue // Zero area. Keep its ordinal for the typewriter.
      values[base + axis] = start + size * lo
      values[base + axis + 2] = start + size * hi
      values[base + axis + 4] = (uv + span * lo) / 65535
      values[base + axis + 6] = (uv + span * hi) / 65535
    }
    for (let j = 0; j < 4; j++) bytes[i * STRIDE + 32 + j] = colors[off + j]!
    values[base + 9] = metadata ? metadata[i * metaItemSize + 1]! : (uniformZ ?? 0)
  }
  return bytes
}

function visibleCount(count: number, reveal: Uint32Array | undefined, visible: number): number {
  if (!(visible >= 0)) return 0
  if (!reveal) return Math.min(count, Math.floor(visible))
  let lo = 0
  while (lo < count) {
    const mid = Math.floor((lo + count) / 2)
    if (reveal[mid]! <= visible) lo = mid + 1
    else count = mid
  }
  return lo
}

function descriptor(device: VanillaSdfDevice, options: VanillaSdfPipelineOptions) {
  const format = options.format ?? 'bgra8unorm'
  const module = device.createShaderModule({ label: 'ultra-sdf', code: SDF_WGSL })
  const blend = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }
  return {
    label: 'ultra-sdf',
    layout: 'auto',
    vertex: {
      module,
      entryPoint: 'vert',
      // CSS colors are sRGB bytes. Decode them only when the target encodes them again.
      constants: { linearize: Number(format.endsWith('-srgb')) },
      buffers: [
        {
          arrayStride: STRIDE,
          stepMode: 'instance',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x4' },
            { shaderLocation: 2, offset: 32, format: 'unorm8x4' },
            { shaderLocation: 3, offset: 36, format: 'float32' },
          ],
        },
      ],
    },
    fragment: {
      module,
      entryPoint: 'frag',
      targets: [{ format, blend: { color: blend, alpha: blend } }],
    },
    primitive: { topology: 'triangle-strip' },
    multisample: { count: options.sampleCount ?? 1 },
    ...(options.depthFormat
      ? {
          depthStencil: {
            format: options.depthFormat,
            depthCompare: options.depthCompare ?? 'less-equal',
            depthWriteEnabled: false,
          },
        }
      : {}),
  }
}

interface Upload {
  texture: VanillaGpuTexture
  refs: number
}

function wrap(
  device: VanillaSdfDevice,
  pipeline: VanillaSdfPipeline['pipeline'],
): VanillaSdfPipeline {
  const layout = pipeline.getBindGroupLayout(0)
  const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' })
  const uploads = new WeakMap<Atlas, Upload>()
  return {
    pipeline,
    prepare(atlas, glyphs, options) {
      const { count } = glyphs
      const reveal = options.reveal?.slice()
      if (
        reveal &&
        (reveal.length !== count || reveal.some((v, i) => i > 0 && v < reveal[i - 1]!))
      ) {
        throw new RangeError('SDF reveal needs one ordered cutoff per glyph')
      }
      const { width, height, pxRange, data, gpuTexture } = atlas
      if (
        !(width > 0 && height > 0 && pxRange > 0) ||
        (!gpuTexture && data?.length !== width * height)
      ) {
        throw new RangeError('SDF atlas needs a texture or width × height R8 bytes')
      }
      const params = new Float32Array(20)
      params[16] = pxRange / width
      params[17] = pxRange / height
      let uniforms: { destroy(): void } | undefined
      let geometry: { destroy(): void } | undefined
      let shared: Upload | undefined
      let disposed = false
      function dispose() {
        if (disposed) return
        disposed = true
        geometry?.destroy()
        uniforms?.destroy()
        if (shared && --shared.refs === 0) {
          uploads.delete(atlas)
          shared.texture.destroy()
        }
      }
      function setTransform(transform: ArrayLike<number>) {
        if (disposed) return
        if (transform.length !== 16) throw new RangeError('SDF transform needs 16 elements')
        params.set(transform)
        device.queue.writeBuffer(uniforms!, 0, params)
      }
      try {
        // GPUTextureUsage.COPY_DST | TEXTURE_BINDING
        if (!gpuTexture) {
          shared = uploads.get(atlas)
          if (shared) shared.refs++
          else {
            const texture = device.createTexture({
              label: 'ultra-sdf-atlas',
              size: [width, height],
              format: 'r8unorm',
              usage: 2 | 4,
            })
            shared = { texture, refs: 1 }
            uploads.set(atlas, shared)
            const texels = data as Uint8Array<ArrayBuffer>
            device.queue.writeTexture({ texture }, texels, { bytesPerRow: width }, [width, height])
          }
        }
        // GPUBufferUsage.COPY_DST | UNIFORM / VERTEX
        uniforms = device.createBuffer({
          label: 'ultra-sdf-transform',
          size: params.byteLength,
          usage: 8 | 64,
        })
        setTransform(options.transform)
        const vertexBuffer = device.createBuffer({
          label: 'ultra-sdf-glyphs',
          size: Math.max(1, count) * STRIDE,
          usage: 8 | 32,
        })
        geometry = vertexBuffer
        if (count) device.queue.writeBuffer(vertexBuffer, 0, vertices(glyphs))
        const group = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: uniforms } },
            { binding: 1, resource: (gpuTexture ?? shared!.texture).createView() },
            { binding: 2, resource: sampler },
          ],
        })
        return {
          dispose,
          setTransform,
          draw(pass, visibleCharacters = Infinity) {
            if (disposed) return
            const n = visibleCount(count, reveal, visibleCharacters)
            if (!n) return
            pass.setPipeline(pipeline)
            pass.setBindGroup(0, group)
            pass.setVertexBuffer(0, vertexBuffer)
            pass.draw(4, n)
          },
        }
      } catch (error) {
        dispose()
        throw error
      }
    },
  }
}

/** Create one reusable premultiplied SDF pipeline for a caller-owned WebGPU pass. */
export function createVanillaSdfPipeline(
  device: VanillaSdfDevice,
  options: VanillaSdfPipelineOptions = {},
): VanillaSdfPipeline {
  return wrap(device, device.createRenderPipeline(descriptor(device, options)))
}

/** Compile asynchronously when the device supports it. */
export async function createVanillaSdfPipelineAsync(
  device: VanillaSdfDevice,
  options: VanillaSdfPipelineOptions = {},
): Promise<VanillaSdfPipeline> {
  const desc = descriptor(device, options)
  return wrap(
    device,
    device.createRenderPipelineAsync
      ? await device.createRenderPipelineAsync(desc)
      : device.createRenderPipeline(desc),
  )
}
