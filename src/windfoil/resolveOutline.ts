import type { GlyphRequest, WindfoilGlyphOutline, WindfoilOutlineProvider } from '../types.js'

export interface ResolvedOutline {
  readonly request: GlyphRequest
  readonly outline: WindfoilGlyphOutline | null
}

type ProviderResult = ReturnType<WindfoilOutlineProvider>

function isPending(outline: ProviderResult): outline is Promise<WindfoilGlyphOutline | null> {
  return outline !== null && 'then' in outline && typeof outline.then === 'function'
}

/** Synchronous font providers fill their slot immediately, even in a batch containing SVG or async fonts. */
export function storeOutline(
  resolved: ResolvedOutline[],
  index: number,
  request: GlyphRequest,
  outline: ProviderResult,
): Promise<void> | undefined {
  if (isPending(outline)) {
    return Promise.resolve(outline).then((value) => {
      resolved[index] = { request, outline: value }
    })
  }
  resolved[index] = { request, outline }
}
