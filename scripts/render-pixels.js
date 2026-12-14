// Capture the current WebGPU canvas before the browser presents it. Canvas 2D drawImage
// can read an empty image from a hardware WebGPU canvas in headless Chrome on Windows.
export async function readPixels(renderer) {
  const { device } = renderer.backend
  const texture = renderer.getContext().getCurrentTexture()
  const { width, height, format } = texture
  if (!['bgra8unorm', 'rgba8unorm'].includes(format)) {
    throw Error('Unexpected WebGPU canvas format ' + format)
  }
  const stride = width * 4
  const bytesPerRow = Math.ceil(stride / 256) * 256
  const { GPUBufferUsage, GPUMapMode } = globalThis
  const buffer = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  try {
    const encoder = device.createCommandEncoder()
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height])
    device.queue.submit([encoder.finish()])
    await buffer.mapAsync(GPUMapMode.READ)
    const bytes = new Uint8Array(buffer.getMappedRange())
    const rgba = new Uint8Array(stride * height)
    for (let y = 0; y < height; y++) {
      const offset = y * bytesPerRow
      rgba.set(bytes.subarray(offset, offset + stride), y * stride)
    }
    if (format === 'bgra8unorm') {
      for (let i = 0; i < rgba.length; i += 4) {
        const blue = rgba[i]
        rgba[i] = rgba[i + 2]
        rgba[i + 2] = blue
      }
    }
    return rgba
  } finally {
    buffer.destroy()
  }
}
