import { describe, expect, it, vi } from 'vitest'

import { gpuAtlasDevices, prefersColdCpu, prefersColdCpuDevice } from '../src/atlas/coldAtlas.js'

describe('the encoder of an automatic atlas', () => {
  it('is the CPU for a small one, until other text has needed the GPU encoder', () => {
    const device = {}
    const renderer = { backend: { isWebGPUBackend: true, device } }
    expect(prefersColdCpu(renderer, undefined, false, 12)).toBe(true)
    expect(prefersColdCpu(renderer, 'auto', false, 12)).toBe(true)
    expect(prefersColdCpu(renderer, 'gpu', false, 12)).toBe(false)
    expect(prefersColdCpu(renderer, 'cpu', false, 12)).toBe(false)
    expect(prefersColdCpu(renderer, 'auto', true, 12)).toBe(false)
    expect(prefersColdCpu(renderer, 'auto', false, 13)).toBe(false)
    expect(prefersColdCpu({}, 'auto', false, 12)).toBe(false)
    expect(prefersColdCpu({ backend: { device } }, 'auto', false, 12)).toBe(false)
    expect(prefersColdCpuDevice(null, 'auto', false, 12)).toBe(false)
    gpuAtlasDevices.add(device)
    expect(prefersColdCpu(renderer, 'auto', false, 12)).toBe(false)
  })
})

it('retains the vanilla Windows device selection independently of Three.js', () => {
  const windows = vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
  const choose = (adapterInfo: { vendor: string; architecture?: string; device?: string }) =>
    prefersColdCpuDevice({ adapterInfo }, 'auto', false, 12)
  expect(choose({ vendor: 'nvidia', architecture: 'blackwell' })).toBe(true)
  expect(choose({ vendor: 'amd', architecture: 'rdna-3' })).toBe(true)
  expect(choose({ vendor: 'nvidia', architecture: 'ampere' })).toBe(false)
  expect(choose({ vendor: 'amd', architecture: 'rdna-3', device: '0x1234' })).toBe(false)
  windows.mockReturnValue('MacIntel')
  expect(choose({ vendor: 'apple' })).toBe(false)
})
