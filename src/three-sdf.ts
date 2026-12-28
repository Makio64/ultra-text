/** Capture DOM labels into a shared Three.js SDF atlas and draw them as batched geometry. */
export { buildSdfAtlas } from './atlas/buildAtlas.js'
export { rasterizeGlyphAtlas } from './atlas/rasterize.js'
export { collectDomSnapshot } from './dom/snapshot.js'
export { createBatchedGlyphGeometry } from './text/glyphGeometry.js'
export { SdfTextMaterial } from './text/SdfTextMaterial.js'

export type { RasterizeOptions } from './atlas/rasterize.js'
export type { SdfTextMaterialOptions } from './text/SdfTextMaterial.js'
export type {
  BatchedGlyphPlacement,
  BuildSdfAtlasOptions,
  DomLayoutSnapshot,
  GlyphLayout,
  GlyphRequest,
  RasterAtlas,
  SdfAtlas,
} from './types.js'
