import type { Node, UniformNode } from 'three/webgpu'
import { renderGroup, uniform } from 'three/tsl'

// The skirt must leave no ink outside the quad, on single-sampled and 4-sample passes alike.
// A fragment integrates a box reaching half a pixel from its centre. A multisampled pass also
// stores it only in the samples its quad covers, and WebGPU's only such count, 4, puts them
// 1/8 and 3/8 px from the centre along the screen axes: 3/8 px across an axis-aligned edge,
// √10/8 px across a rotated one at most. Each skirt adds 1/16 px for the rasterizer's
// sub-pixel grid, which holds that rotated case too.
export const KERNEL_SKIRT_PX = 0.5625
export const MULTISAMPLE_SKIRT_PX = 0.9375

// The row profile loses horizontal detail. Integrate larger marks so the hole
// in a three-pixel ideographic full stop remains transparent.
export const PROFILE_MAX_PX = 2

let kernelSkirt: UniformNode<'float', number> | undefined

/**
 * The skirt of the pass being drawn, in pixels: one uniform for every Windfoil/Slug material, set
 * from the pass's sample count at each render, whenever its shader was compiled. The count is
 * that of the target the pass draws into: a render target, three's frame buffer target in its
 * place, or else an output render target; the renderer's own count only without any.
 */
export function windfoilKernelSkirt(): UniformNode<'float', number> {
  return (kernelSkirt ??= uniform(KERNEL_SKIRT_PX)
    .setName('ultraWindfoilSkirt')
    .setGroup(renderGroup)
    .onRenderUpdate(({ renderer }) => {
      const target = renderer?.getRenderTarget() ?? renderer?.getOutputRenderTarget()
      const samples = target ? target.samples : (renderer?.currentSamples ?? 0)
      return samples >= 4 ? MULTISAMPLE_SKIRT_PX : KERNEL_SKIRT_PX
    }))
}

/** What a tone model that dilates the outline adds to the quad of each glyph. */
export interface WindfoilDilation {
  /** (ems, pixels at most, pixels per em from which it stops): `TextTone.dilation`. */
  readonly law: Node<'vec3'>
  /** The glyph's font size in local units; zero where the outline must stay as it is. */
  readonly em: Node<'float'>
  /**
   * Receives the glyph's dilation in pixels of the pass being drawn, for its fragments; below
   * zero from the size where the model stops.
   */
  readonly amount: Node<'float'>
}
