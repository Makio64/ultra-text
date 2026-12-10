<!-- SPDX-License-Identifier: MIT -->

# Three.js & TSL Reference (`ultra-text` and `ultra-text/slug`)

Target runtime: ESM with `three` (`>=0.187.0 <0.188.0`), `WebGPURenderer` from `three/webgpu`, and nodes from `three/tsl`.

## Core options (`DomTextOptions` / `DomSdfOptions`)

| Option                 | Default            | Notes                                                                                                                                                                                                                                                                            |
| ---------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `textBackend`          | `'sdf'`            | `'sdf'` (atlas), `'slug'` (dual-ray curves), `'windfoil'` (row-band curves), or `'auto'` (hybrid Slug + SDF on WebGPU, SDF fallback on WebGL2).                                                                                                                                  |
| `atlasMode`            | `'auto'`           | SDF only: `'auto'` (GPU AA-EDT with multi-worker CPU EDT fallback; selects CPU for small cold monochrome atlases `<= 1,048,576` texels, `padding <= 12`, no mipmaps on Windows RTX 5060 Laptop / Radeon 780M / Blackwell / RDNA 3 unless GPU is prewarmed), `'gpu'`, or `'cpu'`. |
| `quality`              | `'standard'`       | SDF only: `'standard'` (1 tap, smallest) or `'high'` (4-tap sampling + mipmaps + up to 4× anisotropy).                                                                                                                                                                           |
| `bakeSize / padding`   | `96 / 12`          | SDF texel size and field range (`maxAtlasSize` defaults to `2048`; enable `adaptiveBakeSize` near overflow—automatically enabled when the capture holds shaped text).                                                                                                            |
| `layoutEngine`         | `'range'`          | Browser `Range` fidelity, or lazy `'pretext'` Canvas layout (code points only).                                                                                                                                                                                                  |
| `textShaping`          | `'auto'`           | Shaped clusters for combining marks, Indic/SE Asian syllables, conjoining jamo, and joining scripts (`'none'` for code points alone, `'browser'` for whole-run shaping such as Latin `fi` ligatures via Range + SDF).                                                            |
| `cjkLineBreaking`      | `true`             | CJK reflow breaks between ideographs, kana, and Hangul (`false` keeps only captured breaks).                                                                                                                                                                                     |
| `rtlReflow`            | `true`             | Reflow RTL blocks from their right edge (Range engine only; `false` reflows from left).                                                                                                                                                                                          |
| `renderBundle`         | `false`            | Replay generated draws in a WebGPU render bundle for a dedicated static HUD pass (`DomSdf` / `Text` only; rendered separately from ordinary transparent meshes).                                                                                                                 |
| `tone`                 | on                 | Matches browser ink weight; pass `{ backdrop: '#0b0b0d' }` when light text sits over a dark 3D scene, or `false` for exact coverage.                                                                                                                                             |
| `extraGlyphs`          | `—`                | Pre-bake dynamic digits/symbols/emoji sequences so live edits repack instances without rebuilding the atlas.                                                                                                                                                                     |
| `outline / dropShadow` | `—`                | Local-unit outline (`width`, `blur`, `color`, `opacity`) and shadow (`offsetX`, `offsetY`, `blur`, `color`, `opacity`), or `'css'` to auto-capture CSS `-webkit-text-stroke` / `text-shadow`. Supported on all backends (SDF underlay under Windfoil/Slug).                      |
| `motion`               | `'slide-up'`       | `{ enabled, mode, strength, speed, stagger }`. `mode: 'none'` omits the motion shader graph until upgraded via `setMotion()`.                                                                                                                                                    |
| `fill / vertex`        | `—`                | Build-time TSL callbacks (`TextFill`, `TextVertex`) evaluated only while constructing materials.                                                                                                                                                                                 |
| `observe / reflowable` | `true / false`     | Automatic DOM/Resize observation; `reflowable: true` retains metrics for width-only `reflow(width)` without reading the DOM.                                                                                                                                                     |
| `pixelsPerUnit`        | `1`                | Scales captured X/Y coordinates (`textDepth: 1`, `rectDepth: 0`, `panelDepth: -1` are unscaled).                                                                                                                                                                                 |
| `pixelSnap`            | `false`            | Snaps lines/glyph origins to browser pixel grids for crisp flat 1:1 overlays.                                                                                                                                                                                                    |
| `castShadow / side`    | `true / FrontSide` | Set `castShadow: false` to skip shadow-map draws; `DoubleSide` for two-sided text.                                                                                                                                                                                               |
| `signal / onError`     | `—`                | Abort builds cleanly; handle errors from observer-triggered async rebuilds.                                                                                                                                                                                                      |

## TSL custom `fill` and `vertex` hooks

```ts
import { mix, sin, time, vec3, vec4 } from 'three/tsl'
import { DomText } from 'ultra-text'

const copy = await DomText.create(renderer, source, {
  padding: 24,
  outline: { width: 1.2, color: '#cafae2', opacity: 0.8 },
  dropShadow: { offsetX: 5, offsetY: -6, color: '#030c09', opacity: 1 },
  fill: ({ position }) => {
    const wave = sin(position.x.mul(0.02).add(time)).mul(0.5).add(0.5)
    return vec4(mix(vec3(0.1, 0.8, 0.5), vec3(1, 0.25, 0.08), wave), 1)
  },
  vertex: ({ position, center, sequence }) => {
    const bob = sin(time.mul(2).add(sequence.mul(0.35))).mul(2)
    return position.add(vec3(0, bob, sin(center.x.mul(0.015).add(time)).mul(4)))
  },
})
```

- `fill` receives `{ uv, position, color, colorWeight, glyphIndex }` and returns linear RGBA `Node<'vec4'>`; coverage, `tone`, DOM opacity, and scene shadows still apply.
- `vertex` receives `{ position, center, uv, glyphIndex, sequence, rect, clip }` after built-in motion and returns displaced local `Node<'vec3'>` (runs on both beauty and shadow passes; block `clip` is computed beforehand so Z waves do not clip).

## Analytic Slug & Windfoil outlines

- **Pure Slug bundle (`ultra-text/slug`)**: exports `DomSlug` (aliased `DomText`), `SlugText` (aliased `Text`), `SlugMaterial`, `parseFont` / `createFontOutlineProvider` (alongside `parseTrueTypeFont` / `createTrueTypeOutlineProvider`), `createTracedOutlineProvider`, `createSvgEmojiOutlineProvider`, and omits all SDF rasterizer/AA-EDT/worker code.
- **No font file needed by default**: if `outlineProvider` is omitted, `DomSlug` / `textBackend: 'slug'` / `'windfoil'` traces the browser's rendered glyphs on Canvas 2D (`traceSize: 256`, `traceTolerance: 0.25`, `worker: true` background worker pool by default — `9.475 ms` vs `13.14 ms` single-thread on 64-glyph 256 px trace, `48.0 ms` main-thread / `69.4 ms` preloaded C2 TTFF and `56.1 ms` C2 traced on 1,000-glyph trace on Apple M3 Max). Colour glyphs use an SDF companion on `ultra-text` (`fallback: 'sdf-glyphs'`) or `missingGlyphs: 'skip' | 'error'` on `ultra-text/slug`.
- **Exact TTF & OTF (CFF) curves + optional WOFF2 hook**: when bundling a `.ttf` or `.otf` font (or `.woff2` with caller-supplied `decodeWoff2`), parse it once and reuse the provider:

```ts
import { DomSlug, createFontOutlineProvider } from 'ultra-text/slug'

const fontBytes = await fetch('/fonts/inter.otf').then((r) => r.arrayBuffer())
const outlineProvider = createFontOutlineProvider(fontBytes, {
  // Optional: decodeWoff2: (bytes) => myWoff2Decompressor(bytes),
})
const copy = await DomSlug.create(renderer, source, { outlineProvider })
```

- Note on Windfoil: `textBackend: 'windfoil'` adapts upstream Windfoil (Apache-2.0); upstream notes patent considerations to evaluate for commercial use.
- **Hybrid size switch (`sdfBelowPx`)**: on `windfoil` or `slug` options (with SDF companion fallback), glyphs smaller than `sdfBelowPx` device px/em draw from an SDF companion atlas while larger glyphs stay analytic (set near `bakeSize`; colour/layered glyphs stay vector).
- **Vertical & shaped text**: CSS `writing-mode` (`vertical-rl`, `vertical-lr`, `sideways-rl`, `sideways-lr`) and `text-orientation` capture in columns (`TextBlockLayout.vertical: true`, `GlyphRequest.rotation?: 90 | -90`), and `reflow()` leaves vertical blocks as captured (resize with `rebuild()`).

## SVG capture, standalone shapes, and vector emoji

- `svg: true` (or `{ render: 'bitmap', images: true, unsupported: 'error', maxPathData }`) captures inline `<svg>` elements using Range layout; shapes count in `stats.shapes`.
- For scene-authored shapes, import `svgToWindfoilOutlines`, `windfoilOutlineFromSvgPaths`, and `createWindfoilShapes` from `ultra-text`.
- For vector emoji on analytic backends, wrap your font provider with `createSvgEmojiOutlineProvider({ text, resolve, em })` and supply app-owned SVG artwork.

## Runtime updates & shared atlases

- Early GPU warmup: call `DomSdf.prewarmGpu(renderer, { padding?, quality?, expectedTexels?, signal? })` synchronously after `await renderer.init()` to overlap JFA/mipmap pipeline setup with font loading when you want GPU encoding up front (omit it when relying on the Windows `atlasMode: 'auto'` cold CPU policy).
- Motion uniforms update without rebuilding shaders or DOM: `copy.setMotion({ mode: 'offset', speed: 0.8 })`.
- Width-only re-wrap: create with `{ reflowable: true }`, then call `copy.reflow(widthPx)` (`0.032 ms` standalone CPU median on Apple M3 Max at 1,000 glyphs, `0.236 ms` at 10,000 glyphs, `1.46 ms` end-to-end with GPU completion vs `2.03 ms` full DOM `rebuild()`).
- Force rebuild: `await copy.rebuild()` (re-reads DOM, reuses retained atlas if glyph signature matches) or `await copy.rebuild({ atlas: true })`. Both SDF (`DomSdf`/`DomText`) and analytic (`DomSlug`, `DomSdf` with `textBackend: 'slug' | 'windfoil'`) allocate tight storage on `create()` and switch to headroom on the first unseen glyph so subsequent unseen glyphs append in place without recreating materials or pipelines.
- Lower-level SDF stages (`collectDomSnapshot`, `rasterizeGlyphAtlas`, `buildSdfAtlas`, `createGlyphGeometry`, `SdfTextMaterial`, `createRectGeometry`, `createRectMaterial`, `reflowSnapshot`) let multiple meshes share one `SdfAtlas`; pass `sharedAtlas` (matching `quality` and `colorGlyphs` mode) and dispose `sharedAtlas` only after every consumer has been disposed.
- Many texts sharing an atlas and material can draw in 1 call via `createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding?)` (with `BatchedGlyphPlacement`: `{ position?, quaternion?, scale? }`); update individual placements in place with `updateBatchedGlyphPlacement(geometry, index, placement)`, bulk-write unit-identity `(x, y, z)` triples in one storage buffer upload with `updateBatchedGlyphPositions(geometry, positions, startIndexOrIndices?, count?)` (pass a numeric start index for contiguous writes or an `ArrayLike<number>` of indices for scattered writes, resetting any prior scale/rotation on affected texts), and recompute bounds with `refitBatchedGlyphBounds(geometry)`.
