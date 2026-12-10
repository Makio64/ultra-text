import type { WebGPURenderer } from 'three/webgpu'

import type { SdfAtlasMode } from '../types.js'

/** GPU work requested by a caller may already be compiling when DOM capture begins. */
export const gpuAtlasDevices = new WeakSet<object>()

export function prefersColdCpu(
  renderer: WebGPURenderer,
  mode: SdfAtlasMode | undefined,
  mipmaps: boolean,
  padding: number,
): boolean {
  if ((mode && mode !== 'auto') || mipmaps || padding > 12) return false
  const backend = renderer.backend as { isWebGPUBackend?: boolean; device?: GPUDevice } | undefined
  const device = backend?.device
  const info = device?.adapterInfo
  if (
    !backend?.isWebGPUBackend ||
    !device ||
    !info ||
    info.isFallbackAdapter ||
    !(globalThis as { navigator?: { platform?: string } }).navigator?.platform?.startsWith('Win') ||
    gpuAtlasDevices.has(device) ||
    Symbol.for('ultraTextPrewarmedAtlas') in device
  )
    return false
  const nvidia = info.vendor === 'nvidia'
  if (!nvidia && info.vendor !== 'amd') return false
  if (info.device) return Number(info.device) === (nvidia ? 0x2d59 : 0x1900)
  if (info.description) return info.description.includes(nvidia ? 'RTX 5060 Laptop' : '780M')
  // Ordinary Chrome exposes the architecture, while masking the model and PCI ID.
  return info.architecture === (nvidia ? 'blackwell' : 'rdna-3')
}
