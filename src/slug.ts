export { DomSlug, DomSlug as DomText } from './dom/DomSlug.js'
export { SlugText, SlugText as Text } from './dom/SlugText.js'
export { collectDomSnapshot } from './dom/snapshot.js'
export { layoutSignatureOf } from './dom/layoutSignature.js'
export { resolveDomTextTone, resolveTextTone } from './dom/tone.js'
export { createRectGeometry } from './text/geometry.js'
export { createRectMaterial } from './text/RectMaterial.js'
export { reflowSnapshot } from './text/reflow.js'
export { preprocessSlugGlyphs } from './slug/preprocessCore.js'
export { SlugMaterial } from './slug/SlugMaterial.js'
export {
  buildStandaloneSlugBackend,
  type StandaloneSlugBackend,
  type StandaloneSlugBuildOptions,
} from './slug/standaloneRuntime.js'
export {
  createFontOutlineProvider,
  createTrueTypeOutlineProvider,
  parseFont,
  parseTrueTypeFont,
  type FontOutlineProviderOptions,
  type FontSource,
  type ParsedFont,
  type TrueTypeFont,
  type TrueTypeFontSource,
} from './slug/truetype.js'
export {
  createWindfoilGlyphGeometry as createSlugGlyphGeometry,
  updateWindfoilGlyphGeometry as updateSlugGlyphGeometry,
  windfoilContentFits as slugContentFits,
} from './windfoil/geometry.js'
export { createSlugStorage } from './windfoil/storage.js'
export {
  createTracedOutlineProvider,
  type TracedOutlineOptions,
  type TracedOutlines,
} from './windfoil/tracedOutlines.js'
export { createSvgEmojiOutlineProvider } from './windfoil/emoji.js'
export { svgToWindfoilOutlines } from './windfoil/svg/convert.js'
export { windfoilOutlineFromSvgPaths } from './windfoil/svg/pathConverter.js'

export type { SlugMaterialOptions } from './slug/SlugMaterial.js'
export type {
  WindfoilGlyphHeader as SlugGlyphHeader,
  WindfoilGlyphSource as SlugGlyphSource,
  WindfoilLayerHeader as SlugLayerHeader,
  WindfoilPreprocessOptions as PreprocessSlugOptions,
  WindfoilPreprocessResult as PreparedSlugAtlas,
  WindfoilPreprocessStats as SlugPreprocessStats,
} from './windfoil/outlineValidation.js'
export type {
  ColorGlyphMode,
  DomLayoutSnapshot,
  DomSlugOptions,
  DomSlugRebuildOptions,
  DomSlugStats,
  DomSvgOptions,
  DomTextChangeReason,
  DomTextLayoutEngine,
  DomTextStats,
  FontStyleSnapshot,
  GlyphBreak,
  GlyphLayout,
  GlyphRequest,
  GlyphShape,
  GlyphShapePath,
  GlyphShapeStroke,
  RectLayout,
  SdfAnimationMode,
  SdfMotionOptions,
  SlugOptions,
  SlugTextOptions,
  SvgEmojiOutlineProviderOptions,
  SvgToWindfoilOptions,
  TextBlockLayout,
  TextClass,
  TextCss,
  TextDecorationLayout,
  TextFill,
  TextFillContext,
  TextAnchor,
  TextToneModel,
  TextToneOptions,
  TextVertex,
  TextVertexContext,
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
  WindfoilOutlineLayer,
  WindfoilOutlineProvider,
  WindfoilPaint,
  WindfoilQuadratic,
  WindfoilRadialGradientPaint,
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
