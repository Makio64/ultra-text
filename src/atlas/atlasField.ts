import {
  ClampToEdgeWrapping,
  LinearFilter,
  RedFormat,
  StorageBufferAttribute,
  UnsignedByteType,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu'
import { onPlatform } from './coldAtlas.js'
import type { AtlasDevice, AtlasEncoder, AtlasGpuTexture } from './gpuAtlas.js'
import type { UsageGlobals } from './gpuCommon.js'
import { TILED_MAX_TEXELS } from './gpuState.js'

interface AtlasField {
  /** The bytes of a field the CPU made, or the texture of one the GPU made. */
  readonly source: Uint8Array | GpuField
  readonly attribute: StorageBufferAttribute
  /** Texels from one row to the next. */
  readonly stride: number
  version: number
  /** Copies a field that the GPU made from the texture into `buffer`. */
  copy?(): void
  readonly buffer?: object
  destroy?(): void
}

interface GpuField {
  readonly backend: { readonly device: AtlasDevice; get(key: object): { buffer?: unknown } }
  /** Freed once the field is in a buffer, unless something asked for the texture. */
  texture: AtlasGpuTexture | undefined
  readonly retired?: (() => void) | undefined
  asked?: boolean
  /** Makes the texture again, from the buffer. */
  refill?(): AtlasGpuTexture
}

const fields = new WeakMap<Texture, AtlasField>()
const gpuFields = new WeakMap<Texture, GpuField>()

function free(field: AtlasField | undefined): void {
  // r187 has no `dispose()` on attributes: its buffer goes with the attribute.
  ;(field?.attribute as { dispose?(): void } | undefined)?.dispose?.()
  field?.destroy?.()
}

function release(event: { readonly target: Texture }): void {
  const texture = event.target
  free(fields.get(texture))
  fields.delete(texture)
  if (gpuFields.delete(texture)) {
    // A late sourceTexture read must never recreate the texture from a disposed buffer.
    Object.defineProperty(texture, 'sourceTexture', { value: null, writable: true })
  }
  texture.removeEventListener('dispose', release)
}

/**
 * @internal Lets text read a field that the GPU wrote from a buffer too, so that a browser which
 * compiled the text shader over a field from the CPU has no second one to compile.
 */
export function offerGpuField(
  texture: Texture,
  renderer: WebGPURenderer,
  gpuTexture: AtlasGpuTexture,
  retired?: () => void,
): void {
  if (!onPlatform(/^(Mac|iP)/) || gpuTexture.mipLevelCount !== 1) return
  const backend = renderer.backend as unknown as GpuField['backend']
  const field: GpuField = { backend, texture: gpuTexture, retired }
  texture.addEventListener('dispose', release)
  gpuFields.set(texture, field)
  // Another material, a live edit or the app itself may ask for the texture at any time.
  Object.defineProperty(texture, 'sourceTexture', {
    get() {
      field.asked = true
      return (field.texture ??= field.refill?.())
    },
  })
}

/**
 * @internal Where text finds a distance field that it should read from a storage buffer.
 *
 * Browsers on Apple systems draw through Metal, which takes about 85 ms (Chrome) to 240 ms
 * (Safari) longer to compile a shader that declares a texture, measured on an M3 Max on
 * 2026-12-29. A first visit shows its text that much later. The other systems keep the texture,
 * and so do large fields and those with mipmaps.
 */
export function fieldSource(texture: Texture): Uint8Array | GpuField | undefined {
  if (!onPlatform(/^(Mac|iP)/)) return undefined
  const { data, width, height } = (texture.image ?? {}) as {
    readonly data?: unknown
    readonly width: number
    readonly height: number
  }
  if (
    !(width > 0 && height > 0 && width * height <= TILED_MAX_TEXELS) ||
    texture.type !== UnsignedByteType ||
    texture.wrapS !== ClampToEdgeWrapping ||
    texture.wrapT !== ClampToEdgeWrapping ||
    texture.format !== RedFormat ||
    texture.magFilter !== LinearFilter ||
    texture.minFilter !== LinearFilter
  )
    return undefined
  return data instanceof Uint8Array &&
    data.length === width * height &&
    !((width | data.byteOffset) & 3) &&
    !texture.flipY
    ? data
    : gpuFields.get(texture)
}

function createField(texture: Texture, source: Uint8Array | GpuField): AtlasField {
  const { width, height } = texture.image as { readonly width: number; readonly height: number }
  const { version } = texture
  if (source instanceof Uint8Array) {
    const words = new Uint32Array(source.buffer, source.byteOffset, source.length >> 2)
    return {
      source,
      attribute: new StorageBufferAttribute(words, 1),
      stride: width,
      version,
    }
  }
  // A copy out of a texture needs rows of 256 bytes. The attribute only stands for the buffer.
  const stride = (width + 255) & ~255
  const { STORAGE, COPY_DST, COPY_SRC } = (globalThis as UsageGlobals).GPUBufferUsage!
  const { device } = source.backend
  const attribute = new StorageBufferAttribute(new Uint32Array(1), 1)
  const buffer = device.createBuffer({
    size: stride * height,
    usage: STORAGE | COPY_DST | COPY_SRC,
  })
  const rows = { buffer, bytesPerRow: stride }
  const size: [number, number] = [width, height]
  // Ahead of the draws that the app submits next.
  const submit = (record: (encoder: AtlasEncoder) => void) => {
    const encoder = device.createCommandEncoder()
    record(encoder)
    device.queue.submit([encoder.finish()])
  }
  const copy = () =>
    submit((encoder) => encoder.copyTextureToBuffer({ texture: source.texture! }, rows, size))
  try {
    copy()
  } catch (error) {
    buffer.destroy()
    throw error
  }
  if (!source.asked) {
    const { usage } = source.texture!
    source.texture!.destroy()
    source.retired?.()
    source.texture = undefined
    source.refill = () => {
      const texture = device.createTexture({ size, format: 'r8unorm', usage })
      try {
        submit((encoder) => encoder.copyBufferToTexture(rows, { texture }, size))
        return texture
      } catch (error) {
        texture.destroy()
        throw error
      }
    }
  }
  const destroy = () => {
    buffer.destroy()
    if (source.refill) source.texture?.destroy()
  }
  return { source, attribute, stride, version, copy, buffer, destroy }
}

/**
 * @internal The field of an atlas in a storage buffer, shared by all materials that draw with it.
 * One the CPU made lies over the texture's own bytes and follows the texture's version. The buffer
 * is freed with the texture. Pass the renderer that is about to draw with it.
 */
export function atlasField(texture: Texture, renderer?: unknown): AtlasField | undefined {
  let field = fields.get(texture)
  if (field?.version !== texture.version) {
    const source = fieldSource(texture)
    if (!source) return undefined
    if (field?.source !== source) {
      free(field)
      fields.set(texture, (field = createField(texture, source)))
      texture.addEventListener('dispose', release)
    } else {
      field.version = texture.version
      if (!field.copy) field.attribute.needsUpdate = true
    }
  }
  // Else each renderer would make an empty buffer for the attribute.
  if (renderer && field.buffer)
    (renderer as Pick<GpuField, 'backend'>).backend.get(field.attribute).buffer ??= field.buffer
  return field
}

/**
 * @internal Sends a field again after a live edit wrote into it. `uploads` counts the texture
 * uploads requested for the same change, which the buffer then does not repeat.
 */
export function patchAtlasField(texture: Texture, uploads = 0): void {
  const field = fields.get(texture)
  if (field?.copy) field.copy()
  else if (field) {
    field.attribute.needsUpdate = true
    field.version += uploads
  }
}

/** @internal Grows whenever the texture or the buffer over its bytes has new texels to show. */
export const atlasVersion = (texture: Texture): number =>
  texture.version + (fields.get(texture)?.attribute.version ?? 0)
