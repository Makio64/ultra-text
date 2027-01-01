import type { WebGPURenderer } from 'three/webgpu'

import { atlasDevice, gpuAtlasDevices } from './coldAtlas.js'
import type * as GpuAtlasModule from './gpuAtlas.js'
import type * as GpuEncodeModule from './gpuEncode.js'

let atlasModule: typeof GpuAtlasModule | undefined
let encodeModule: typeof GpuEncodeModule | undefined

/** @internal The GPU encoder: a device's first small atlas usually does without it. */
export const loadGpuEncode = async (): Promise<typeof GpuEncodeModule> =>
  (encodeModule ??= await import('./gpuEncode.js'))

function prepareGpu(
  device: object | undefined,
  signal: AbortSignal | undefined,
  run: (module: typeof GpuAtlasModule) => void,
): void {
  if (signal?.aborted) return
  // An immediate create() following prewarmGpu() must see the caller's choice before import resolves.
  if (device) gpuAtlasDevices.add(device)
  const prepare = (module: typeof GpuAtlasModule): void => {
    atlasModule = module
    if (!signal?.aborted) run(module)
  }
  try {
    if (atlasModule) prepare(atlasModule)
    else void import('./gpuAtlas.js').then(prepare).catch(() => undefined)
    void loadGpuEncode().catch(() => undefined)
  } catch {
    // Speculative setup cannot bypass the normal GPU failure and CPU fallback paths.
  }
}

/** @internal Starts to load and compile the GPU encoder while the caller reads the DOM. */
export function prepareGpuAtlas(
  renderer: WebGPURenderer,
  padding?: number,
  mipmaps = false,
  signal?: AbortSignal,
  expectedTexels?: number,
): void {
  prepareGpu(atlasDevice(renderer), signal, (module) =>
    module.prepareAtlasPasses(renderer, padding, mipmaps, signal, expectedTexels),
  )
}

/** @internal Starts compilation on an app-supplied device before the renderer is ready. */
export function prepareGpuAtlasDevice(
  device: GpuAtlasModule.AtlasDevice,
  padding?: number,
  mipmaps = false,
  signal?: AbortSignal,
  expectedTexels?: number,
): void {
  prepareGpu(device, signal, (module) =>
    module.prepareAtlasDevicePasses(device, padding, mipmaps, signal, expectedTexels),
  )
}
