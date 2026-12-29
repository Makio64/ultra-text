import type { WebGPURenderer } from 'three/webgpu'

import type { DomSdfOptions, PrepareSdfTextOptions, PreparedSdfText } from '../types.js'
import { DomSdf, takeSdfContent } from './DomSdf.js'

/**
 * Capture static text ahead of use. New copies share the original geometry,
 * materials and atlas, with independent object transforms and visibility.
 * Prepare again if the source, its CSS, or the available fonts change: a web font that
 * failed or did not answer within 3 s is drawn in its CSS fallback, and stays so.
 */
export async function prepareSdfText(
  renderer: WebGPURenderer,
  source: HTMLElement,
  options: PrepareSdfTextOptions = {},
): Promise<PreparedSdfText> {
  const input: DomSdfOptions = { ...options }
  if (
    (input.textBackend && input.textBackend !== 'sdf') ||
    input.motion ||
    input.observe ||
    input.selectable ||
    input.reflowable ||
    input.renderBundle ||
    input.onChange ||
    input.onError
  ) {
    throw new Error('prepareSdfText: only static SDF options are supported')
  }
  input.observe = false
  const capture = await DomSdf.create(renderer, source, input)
  try {
    const { prepared } = await import('./preparedText.js')
    input.signal?.throwIfAborted()
    return prepared(capture, takeSdfContent)
  } finally {
    // Drop the DOM source, pending work, layout snapshot and edit caches.
    capture.dispose()
  }
}
