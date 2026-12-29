import type { SdfAtlasMode } from '../types.js'

/** GPU work requested by a caller may already be compiling when DOM capture begins. */
export const gpuAtlasDevices = new WeakSet<object>()

export interface ColdAtlasDevice {
  readonly adapterInfo?: {
    readonly vendor?: string
    readonly architecture?: string
    readonly device?: string | number
    readonly description?: string
    readonly isFallbackAdapter?: boolean
  }
}

export function prefersColdCpuDevice(
  device: ColdAtlasDevice | null | undefined,
  mode: SdfAtlasMode | undefined,
  mipmaps: boolean,
  padding: number,
): boolean {
  if ((mode && mode !== 'auto') || mipmaps || padding > 12) return false
  const info = device?.adapterInfo
  if (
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

/** Whether a renderer is initialized and draws through WebGPU, not through its WebGL fallback. */
export function isWebGpuReady(renderer: {
  readonly initialized: boolean
  readonly backend?: unknown
}): boolean {
  return (
    renderer.initialized &&
    (renderer.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend === true
  )
}

export function prefersColdCpu(
  renderer: { readonly backend?: unknown },
  mode: SdfAtlasMode | undefined,
  mipmaps: boolean,
  padding: number,
): boolean {
  const backend = renderer.backend as
    { isWebGPUBackend?: boolean; device?: ColdAtlasDevice } | undefined
  if (!backend?.isWebGPUBackend) return false
  return prefersColdCpuDevice(backend.device, mode, mipmaps, padding)
}
