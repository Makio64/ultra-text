import type { AtlasDevice } from './gpuAtlas.js'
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
  return (
    !!device &&
    !gpuAtlasDevices.has(device) &&
    !(Symbol.for('ultraTextPrewarmedAtlas') in device) &&
    usesWindowsCpuEdt(device)
  )
}

/** Keep the original ink weights wherever automatic mode previously selected CPU EDT.
 * A prewarm after the canvas was drawn should not change which CPU encoder reads it. */
export function usesWindowsCpuEdt(device: ColdAtlasDevice | undefined): boolean {
  const info = device?.adapterInfo
  if (!info || info.isFallbackAdapter || !onPlatform(/^Win/)) return false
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

export const onWebGpu = isWebGpuReady

/** Every browser names the system it runs on here, though iPads call themselves Macs. */
export const onPlatform = (name: RegExp): boolean =>
  name.test((globalThis as { navigator?: Navigator }).navigator?.platform ?? '')

/** @internal The device behind a WebGPU-backend renderer, or `undefined`. */
export const atlasDevice = (renderer: { readonly backend?: unknown }): AtlasDevice | undefined =>
  (renderer.backend as { device?: AtlasDevice } | null | undefined)?.device

/** About how large an atlas of that many letters gets, before their measures are known. */
export const estimateTexels = (letters: number, bakeSize: number, padding: number): number =>
  letters * Math.ceil(bakeSize * 0.55 + padding * 2) * Math.ceil(bakeSize * 0.8 + padding * 2)

/** Three.js can avoid compiling an encoder for a device's first small monochrome atlas.
 * The raw WebGPU entry continues to use its measured device policy above. */
export function prefersColdCpu(
  renderer: { readonly backend?: unknown },
  mode: SdfAtlasMode | undefined,
  mipmaps: boolean,
  padding: number,
): boolean {
  const backend = renderer.backend as { isWebGPUBackend?: boolean; device?: object } | undefined
  const device = backend?.device
  return (
    !!backend?.isWebGPUBackend &&
    !!device &&
    (!mode || mode === 'auto') &&
    !mipmaps &&
    padding <= 12 &&
    !gpuAtlasDevices.has(device) &&
    !(Symbol.for('ultraTextPrewarmedAtlas') in device)
  )
}
