import type { WebGPURenderer } from 'three/webgpu'
import type { AtlasDevice } from './gpuAtlas.js'

const threeMipWarmPromises = new WeakMap<object, Promise<void> | true>()

interface PassUtilsLike {
  mipmapShaderModule?: unknown
  transferShaderModule?: unknown
  transferPipelines?: Record<string, unknown>
}

/**
 * Warms Three.js's `r8unorm` transfer/mipmap render pipeline via `createRenderPipelineAsync`
 * so `renderer.backend.generateMipmaps` does not trigger a synchronous pipeline stall.
 */
export function warmThreeMipmapPipeline(
  renderer: WebGPURenderer,
  device: AtlasDevice,
): Promise<void> | undefined {
  const existing = threeMipWarmPromises.get(renderer)
  if (existing === true) return undefined
  if (existing) return existing
  const textureUtils = (
    renderer.backend as unknown as
      | { textureUtils?: { _getPassUtils?: () => PassUtilsLike | null | undefined } }
      | null
      | undefined
  )?.textureUtils
  if (
    typeof device.createRenderPipelineAsync !== 'function' ||
    typeof textureUtils?._getPassUtils !== 'function'
  ) {
    threeMipWarmPromises.set(renderer, true)
    return undefined
  }
  let passUtils: PassUtilsLike | null | undefined
  try {
    passUtils = textureUtils._getPassUtils()
  } catch {
    passUtils = undefined
  }
  const shaderModule = passUtils?.mipmapShaderModule ?? passUtils?.transferShaderModule
  const cache = passUtils?.transferPipelines
  if (!passUtils || !shaderModule || !cache || typeof cache !== 'object') {
    threeMipWarmPromises.set(renderer, true)
    return undefined
  }

  const isCompat = device.features?.has('core-features-and-limits') === false
  const isLegacyMipmap = !!passUtils.mipmapShaderModule && !passUtils.transferShaderModule
  // Compatibility devices may bind either '2d' or '2d-array' views depending on Three.js version.
  const dims = isCompat ? (['2d', '2d-array'] as const) : (['2d-array'] as const)
  const jobs: Promise<void>[] = []
  for (const dim of dims) {
    const key = isLegacyMipmap ? `r8unorm-${dim}` : `r8unorm-${dim}-false`
    if (cache[key] !== undefined) continue
    const entryPoint = `main_${dim.replace('-', '_')}`
    const descriptor = {
      label: `${isLegacyMipmap ? 'mipmap' : 'transfer'}-r8unorm-${dim}`,
      layout: 'auto',
      vertex: isLegacyMipmap
        ? { module: shaderModule }
        : { module: shaderModule, entryPoint: 'mainVS' },
      fragment: {
        module: shaderModule,
        entryPoint,
        targets: [{ format: 'r8unorm', ...(isLegacyMipmap ? {} : { writeMask: 0xf }) }],
      },
      ...(isLegacyMipmap
        ? {}
        : {
            primitive: {},
            multisample: { alphaToCoverageEnabled: false, count: 1, mask: 0xffffffff },
          }),
    }
    jobs.push(
      device
        .createRenderPipelineAsync(
          descriptor as unknown as Parameters<
            NonNullable<AtlasDevice['createRenderPipelineAsync']>
          >[0],
        )
        .then(
          (pipeline) => {
            cache[key] ??= pipeline
          },
          () => undefined,
        ),
    )
  }
  if (!jobs.length) {
    threeMipWarmPromises.set(renderer, true)
    return undefined
  }
  const job = Promise.all(jobs).then(() => {
    threeMipWarmPromises.set(renderer, true)
  })
  threeMipWarmPromises.set(renderer, job)
  return job
}
