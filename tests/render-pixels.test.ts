// @vitest-environment node
import { beforeEach, expect, it, vi } from 'vitest'

const helper = new URL('../scripts/render-pixels.js', import.meta.url)
const { readPixels } = (await import(helper.href)) as {
  readPixels: (renderer: unknown) => Promise<Uint8Array>
}

beforeEach(() => {
  vi.stubGlobal('GPUBufferUsage', { COPY_DST: 8, MAP_READ: 1 })
  vi.stubGlobal('GPUMapMode', { READ: 1 })
})

function canvas(format: string) {
  const texture = { width: 2, height: 2, format }
  const mapped = new Uint8Array(512).fill(255)
  mapped.set([1, 2, 3, 4, 5, 6, 7, 8])
  mapped.set([9, 10, 11, 12, 13, 14, 15, 16], 256)
  const buffer = {
    mapAsync: vi.fn(() => Promise.resolve()),
    getMappedRange: vi.fn(() => mapped.buffer),
    destroy: vi.fn(() => mapped.fill(0)),
  }
  const encoder = { copyTextureToBuffer: vi.fn(), finish: () => 'copy' }
  const device = {
    createBuffer: vi.fn(() => buffer),
    createCommandEncoder: () => encoder,
    queue: { submit: vi.fn() },
  }
  const renderer = { backend: { device }, getContext: () => ({ getCurrentTexture: () => texture }) }
  return { renderer, texture, device, encoder, buffer }
}

it.each([
  ['rgba8unorm', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]],
  ['bgra8unorm', [3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 16]],
] as const)('captures %s as tightly packed RGBA before presentation', async (format, rgba) => {
  const { renderer, device, texture, buffer, encoder } = canvas(format)
  const capture = readPixels(renderer)

  // The browser can present the canvas as soon as this task yields.
  expect(device.createBuffer).toHaveBeenCalledWith({ size: 512, usage: 9 })
  expect(encoder.copyTextureToBuffer).toHaveBeenCalledWith(
    { texture },
    { buffer, bytesPerRow: 256 },
    [2, 2],
  )
  expect(device.queue.submit).toHaveBeenCalledWith(['copy'])
  expect(encoder.copyTextureToBuffer).toHaveBeenCalledBefore(device.queue.submit)
  expect(device.queue.submit).toHaveBeenCalledBefore(buffer.mapAsync)
  expect(buffer.mapAsync).toHaveBeenCalledWith(1)
  expect(buffer.getMappedRange).not.toHaveBeenCalled()
  expect(buffer.destroy).not.toHaveBeenCalled()

  expect(await capture).toEqual(new Uint8Array(rgba))
  expect(buffer.destroy).toHaveBeenCalledOnce()
})

it('destroys the staging buffer even if mapping fails', async () => {
  const { renderer, buffer } = canvas('rgba8unorm')
  buffer.mapAsync.mockRejectedValueOnce(Error('map failed'))
  await expect(readPixels(renderer)).rejects.toThrow('map failed')
  expect(buffer.getMappedRange).not.toHaveBeenCalled()
  expect(buffer.destroy).toHaveBeenCalledOnce()
})

it('rejects unsupported formats before allocating or submitting a copy', async () => {
  const { renderer, device } = canvas('rgba16float')
  await expect(readPixels(renderer)).rejects.toThrow(/rgba16float/)
  expect(device.createBuffer).not.toHaveBeenCalled()
  expect(device.queue.submit).not.toHaveBeenCalled()
})
