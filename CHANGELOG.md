# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.2] - 2026-11-23

### Changed

- GPU SDF baking: single-pass tiled jump-flood compute (`tiledStoreMain`) writes directly to the
  `r8unorm` storage texture on `texture-formats-tier1` adapters for `padding <= 12`, compiling
  1 compute pipeline lazily instead of 4 (multi-pass `seed`/`jump`/`resolve` pipelines compile
  lazily only when larger padding or non-tier1 fallback is required) and cutting peak GPU bake
  memory by ~30% (`5.3 MiB` on a 1,000-glyph paragraph).
- CPU SDF baking: persistent warm worker pool, faster EDT encoding, and direct
  `queue.writeTexture` patch uploads.
- Analytic Slug and Windfoil backends: allocate tight storage on initial `create()` (`0.17 MiB`
  paragraph) and add headroom on the first unseen glyph so subsequent unseen glyphs append in
  place without recreating storage or pipelines (`2.89 ms` TTF / `4.14 ms` traced); resolve
  missing `outlineProvider` requests concurrently via `Promise.all`; faster monotone curve
  preprocessing and zero-allocation Canvas 2D outline tracing (~21% fewer quads and ~22% smaller
  traced storage).
- Faster `SlugMaterial` (vertex clip-space reuse, horizontal early-out) and `SLUG_WGSL`
  (no-discard structured fragment shader when `depthWriteEnabled` is false).
- Faster DOM capture, glyph/rect geometry construction, layout signature hashing, and `reflow()`;
  smaller tree-shaken bundles across all four entries via lazy internal module splits.
- Updated Agent Skill references (`skills/ultra-text/references/three-tsl.md`,
  `vanilla-webgpu.md`) and condensed `README.md` with current measurements.

### Fixed

- Fixed a `SLUG_WGSL` `discard;` fallthrough bug in `ultra-text/slug-vanilla`.

## [1.0.1] - 2026-11-16

### Added

- `ultra-text/slug` (Three.js `WebGPURenderer` + TSL) and `ultra-text/slug-vanilla`
  (Three.js-free raw WebGPU with `SLUG_WGSL` and `createVanillaSlugPipeline`): Slug-only entries
  with none of the SDF rasterizer, GPU jump flood, CPU distance-transform worker or SDF
  materials. Both trace any loaded WOFF2/OTF/TTF or system font with the Canvas 2D
  `createTracedOutlineProvider`, and include a small TrueType reader (`parseTrueTypeFont`,
  `createTrueTypeOutlineProvider`) for exact quadratic font curves.
- A progressive Agent Skill in `skills/ultra-text/` (`SKILL.md` plus Three.js/TSL, framework and
  vanilla WebGPU references), shipped in the npm package; install it with
  `npx skills add Makio64/ultra-text`.

### Changed

- Faster cold first frame with the same resident GPU memory and render passes: GPU atlas error
  checks overlap geometry and material staging, the layout signature is hashed later, DOM
  capture caches more of its measurements, and redundant `document.fonts.check()` calls are
  skipped once every face is loaded. Materials keep their non-stage uniforms private, so
  Three.js hashes only live stage roots; static motion uniforms, wireframe nodes and Slug's
  shadow graph are built only when used.
- Faster GPU SDF atlases: jump-flood seeds pack into 4 bytes per texel (half the memory, twice
  the atlas area under `maxStorageBufferBindingSize`), core devices use 16 × 16 workgroups (8 × 8
  on compatibility-mode devices), and adapters with `texture-formats-tier1` write the last step
  straight into the `r8unorm` atlas without the resolve render pass. Atlas bytes are unchanged
  within one level.
- Faster Windfoil preprocessing and fragment integration (endpoint-first curve storage, band
  clipping of monotone curves, deduplicated glyph requests), browser-traced outlines
  (bit-parallel marching squares, an exact linear-time spline solver) and CPU distance-transform
  encoding (byte-identical output).
- Slug band headers are a single word, and `targetPiecesPerBand` defaults to 2 (was 4); collinear
  straight segments are clipped exactly to their bands, reducing stem drift in clipped text.

## [1.0.0] - 2026-11-14

First public release, for Three.js r187 (`>=0.187.0 <0.188.0`).

### Added

- `DomText` (alias `DomSdf`): capture marked HTML (`data-text-*`, or the equivalent
  `data-sdf-*` attributes) into a retained `THREE.Group` of instanced glyph, rectangle and
  decoration geometry, with observer-driven rebuilds that abort superseded work, swap content
  only once its replacement is ready, and dispose idempotently.
- `Text`: a styled string with CSS, owned by the library, with `setText()`, `setCss()`,
  `setClass()` and `rebuild()`.
- Runtime single-channel SDF atlases from a TSL jump-flood pass on WebGPU, with an exact CPU
  distance transform (in a worker) as the `auto` fallback, including on the WebGL2 backend and
  on WebGPU compatibility-mode devices. Rebuilds that gain glyphs patch them into the live atlas.
- Layout by the browser's own `Range` measurements, or the optional Pretext and browser
  shaping engines, with `reflow(width)` for width-only updates without DOM reads, keeping each
  block's `text-align` and `text-align-last`.
- Text weight matched to the browser's own blending (`tone`), DOM baselines, pixel snapping,
  and multisampled-target support.
- TSL motion modes (or static text with `motion: false`), clipping, shadow masks, custom fills
  and vertex hooks, outlines, drop shadows and CSS text decorations on every text backend.
  Under `material.wireframe`, text draws each character's box.
- Experimental Windfoil backend: analytic quadratic outlines from an app-supplied font resolver
  or traced from the browser's own glyphs, with SVG shapes, inline SVG capture, colour layers
  and SVG emoji.
- Experimental Slug backend (`textBackend: 'slug'`, `SlugOptions`): an extrema-split, dual-ray
  quadratic-outline evaluator sharing Windfoil's outline provider, `fallback` modes,
  `sdfBelowPx` size switch, colour layers, `tone` and reflow.
- `ultra-text/vanilla`: a Three.js-free entry for Mini3 and custom WebGPU or Canvas engines,
  with typed-array instance packs.
- Enforced size budgets for the public entry and each optional chunk.

[Unreleased]: https://github.com/Makio64/ultra-text/compare/v1.0.2...HEAD
[1.0.2]: https://github.com/Makio64/ultra-text/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/Makio64/ultra-text/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Makio64/ultra-text/releases/tag/v1.0.0
