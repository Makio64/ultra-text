import { RenderTarget, type Renderer } from 'three/webgpu'
import { mrt, normalView, output } from 'three/tsl'

/**
 * Points `renderer` at a target with one colour output, or two as a post stack's pass has them:
 * the picture, and a normal three writes without blending.
 */
export function drawInto(renderer: Renderer, outputs: 1 | 2): RenderTarget {
  const target = new RenderTarget(4, 4, { count: outputs })
  target.textures[0]!.name = 'output'
  if (outputs === 2) target.textures[1]!.name = 'normal'
  renderer.setRenderTarget(target)
  renderer.setMRT(mrt({ output, ...(outputs === 2 ? { normal: normalView } : {}) }))
  return target
}
