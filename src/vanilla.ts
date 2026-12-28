export { alphaOfRgba, encodeSdfFromAlpha } from './atlas/cpuSdf.js'
export { isColorCandidate, rasterizeGlyphAtlas, type RasterizeOptions } from './atlas/rasterize.js'
export * from './atlas/vanillaCore.js'
export { buildVanillaCpuSdfAtlas } from './atlas/vanillaCpuAtlas.js'
export {
  packDecorationInstances,
  packRectInstances,
  updateDecorationInstances,
  updateRectInstances,
} from './atlas/vanillaExtras.js'
export { layoutSignatureOf } from './dom/layoutSignature.js'
export { collectDomSnapshot } from './dom/snapshot.js'
export {
  backdropCurve,
  resolveDomTextTone,
  resolveTextTone,
  srgbEncode,
  toneCoverage,
  toneLightness,
  type ResolvedTextTone,
  type TextToneCapture,
  type TextToneContext,
} from './dom/tone.js'
export { reflowSnapshot } from './text/reflow.js'
export { snapGlyph } from './text/snap.js'
export type {
  BuildSdfAtlasOptions,
  ColorGlyphMode,
  DomLayoutSnapshot,
  DomSdfStats,
  DomSvgOptions,
  DomTextBackend,
  DomTextLayoutEngine,
  DomTextStats,
  FontStyleSnapshot,
  GlyphBreak,
  GlyphLayout,
  GlyphRequest,
  GlyphShape,
  GlyphShapePath,
  GlyphShapeStroke,
  GlyphSlot,
  RasterAtlas,
  RasterColorBand,
  RectLayout,
  SdfAnimationMode,
  SdfAtlasMode,
  SdfDropShadowOptions,
  SdfMotionOptions,
  SdfOutlineOptions,
  SdfTextQuality,
  SvgEmojiOutlineProviderOptions,
  SvgToWindfoilOptions,
  TextBlockLayout,
  TextClass,
  TextCss,
  TextDecorationLayout,
  TextToneModel,
  TextToneOptions,
  WindfoilAffine,
  WindfoilBoundingBox,
  WindfoilColorStop,
  WindfoilEmBox,
  WindfoilExtendMode,
  WindfoilForegroundPaint,
  WindfoilGlyphOutline,
  WindfoilGradientBase,
  WindfoilGradientPaint,
  WindfoilLinearGradientPaint,
  WindfoilOptions,
  WindfoilOutlineLayer,
  WindfoilOutlineProvider,
  WindfoilPaint,
  WindfoilQuadratic,
  WindfoilRadialGradientPaint,
  WindfoilShapeInstance,
  WindfoilShapePathLike,
  WindfoilShapesStats,
  WindfoilSolidPaint,
  WindfoilSvgLayer,
  WindfoilSvgPaint,
  WindfoilSvgPath,
  WindfoilSvgResult,
  WindfoilSvgSource,
  WindfoilSvgWarning,
  WindfoilSvgWarningCode,
  WindfoilSweepGradientPaint,
} from './types.js'
export { svgToWindfoilOutlines } from './windfoil/svg/convert.js'
export { windfoilOutlineFromSvgPaths } from './windfoil/svg/pathConverter.js'
export * from './atlas/vanillaSdfPipeline.js'
export { createGlyphReveal, createTextReveal } from './atlas/glyphReveal.js'
export { bakeSdfLines, type BakeSdfLinesOptions } from './atlas/bakeSdfLines.js'
