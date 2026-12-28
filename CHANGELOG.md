# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `createTextReveal` from `ultra-text/sdf` or `ultra-text/vanilla` returns
  grapheme-safe DOM offsets for revealing one line of text.
- `bakeSdfLines` from `ultra-text/vanilla` captures a set of styled HTML captions
  into one file with a shared atlas and per-line reveal positions.
- `ultra-text/sdf` draws retained monochrome WebGPU text in an existing render pass.
  It supports fixed binary atlas and layout assets and a source-order reveal cutoff
  that includes spaces and wraps.

### Changed

- Three.js r188 is the default for development, examples and tests. The peer range
  remains `>=0.187.0`.
- Large CPU SDF bakes use overlapping strips to keep the WebAssembly SIMD encoder
  within its workspace limit, including when the full mask would exceed 64 MiB.
- Repeated DOM captures reuse cached grapheme clusters. Resizing retained SDF text
  reuses uniform depth across alignments and paragraphs.
- `TextBatch` skips redundant text node writes and coalesces adjacent placement
  uploads in place.
- Slug and Windfoil validate and copy outline bounding boxes in one pass.
- Pretext layout now loads from the installed package on demand. It no longer needs
  a separate runtime dependency or browser import map entry.

### Fixed

- Keep letters in adjacent visible spans when a browser assigns the full ligature
  width to the first span. Correct the midpoint of collapsed pairs in plain text.
- Slug registers its WGSL helper functions with Three.js r188 so its shaders compile
  on WebGPU.

## [1.7.0] - 2026-12-25

### Added

- Three.js r187 and later: the peer range is now `>=0.187.0`, and r188 is tested beside r187.
  r188 dropped the count argument of TSL `storage()`; batched group transforms and the Windfoil
  buffers now go through one helper (`src/text/storageNode.ts`) that works on both. Checked with
  the type build, the compatibility tests and the SDF shader tests against `three@0.188.0`
  (`THREE_COMPAT_DIR=… pnpm compat:three`); development and the render checks still run on r187.

### Fixed

- Locked internal off-screen DOM capture hosts (`Text`, `SlugText`, `TextBatch`, `ultra-text/vanilla` `Text` in `src/dom/textHost.ts`, `src/dom/TextBatch.ts`, and `src/atlas/vanillaCore.ts`) with `-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none` so mobile TextAutosizer never inflates string-API captures, and documented mobile `text-size-adjust`, integer pixel `line-height`, measured capture-height normalization, and `renderer.getPixelRatio()` rules across `AGENTS.md`, `README.md`, and `skills/ultra-text/`.

## [1.6.0] - 2026-12-14

### Added

- `TextBatch` can reuse measured positions for fixed-length counters with `layout: 'tabular'`.
  Incompatible edits automatically use the default DOM layout.
- `prepareSdfText` captures static SDF text ahead of time. Copies share geometry, materials
  and the atlas while keeping independent transforms and lifetimes.
- `pnpm check:render` checks browser output against fresh captures and an optional baseline.
  `pnpm check:device` compares two builds directly on a phone using WebGPU and WebGL2.
- [Browser benchmarks](benchmarks/features/README.md) compare counter edits and first
  display with 1.5.0, including separate trials for package import and font loading.
- `DomText.prewarmGpu(renderer, { atlasMode: 'auto' })` skips GPU warmup on devices
  where a cold CPU atlas may be faster.

### Changed

- Load colour probing, retained glyph edits and GPU patching on demand. The public entry
  shrank from 81.0 kB to 79.7 kB minified with Brotli. Standard GPU encoding and upload
  stay in the initial import to avoid extra requests during first draw.
- Start GPU preparation while string `Text` waits for web fonts. Load Three.js fallback
  mipmap preparation only when needed.
- `TextBatch` reuses known glyph colour classifications during full repacks with stable fonts.

### Fixed

- Recheck device preferences if the renderer initializes during the first DOM capture.
- Release temporary colour canvases when context creation or pixel readback fails.
- Handle early failures loading reflow, SVG and decoration modules during a rebuild.

## [1.5.0] - 2026-12-12

### Added

- `TextBatch.setTexts(edits)` updates several labels in one queued operation with one change notification.
  Compatible static edits reuse geometry and GPU buffers.

### Changed

- Stable edits to separate DOM blocks skip unchanged glyphs between them.
- `TextBatch` reuses validated label styles, overlaps eligible GPU setup with capture and limits
  uploads for small groups of distant labels.
- `DomText` overlaps outline and color texture imports with first-frame preparation and skips
  unused incremental layout work for pixel-snapped or reshaped text.

### Fixed

- `TextBatch` preserves label positions changed by a custom fill while replacing the material.
- Slug vanilla rechecks the metadata width when a layout changes its size-switch flag.
- Slug and Windfoil restore the correct glyph colors when a newer rebuild supersedes an edit.
- Slug vanilla cached updates match fresh glyph positions and preserve color-only edits when the
  layout shares requests and blocks.
- Fixed missing references in emitted TypeScript declarations for consumers using full library checks.
- Updated the bundled Agent Skill and README with renderer-specific examples, correct reflow units,
  and teardown instructions that keep the first frame visible.

## [1.4.0] - 2026-12-11

### Breaking / Default Changes

- **Static text by default (`src/text/GlyphTextMaterial.ts`, `src/dom/DomSdf.ts`, `src/dom/DomSlug.ts`, `src/atlas/vanillaCore.ts`, `src/slug/vanillaCore.ts`):**
  `motion.mode` now defaults to `'none'` instead of `'slide-up'` across `DomText`/`DomSdf`, `Text`, `DomSlug`/`SlugText`, `TextBatch`, `SdfTextMaterial`, `GlyphTextMaterial`, `ultra-text/vanilla`, and `ultra-text/slug-vanilla`. Static builds omit the motion graph from shaders until an animated mode (e.g. `motion: { mode: 'slide-up' }`) is passed or applied via `setMotion()`.

### Added

- **Batched multi-label controller (`src/dom/TextBatch.ts`, `src/index.ts`, `src/types.ts`):**
  Added `TextBatch extends Group` (`TextBatch.create(renderer, items, options)`) for rendering many independently positioned, live-editable labels in 1 GPU draw call with per-item/batch `anchor` (default `'center'`), `castShadow: false`, synchronous zero-DOM-read transforms (`setPosition`, `setPlacement`, `setPositions`, `setVisible`, `refitBounds`, `setMotion`), and serialized async edits (`add`, `setText` with lazy `appendAtlas` glyph patching, `remove`, idempotent `dispose()`). Exposes `mesh`, `count`, `stats`, `atlasTexture`, and types `TextAnchor`, `TextBillboardMode`, `TextBatchChangeReason`, `TextBatchItem`, `TextBatchOptions`, `TextBatchStats`.
- **GPU `billboard` and `sizeAttenuation` (`src/text/GlyphTextMaterial.ts`, `src/text/SdfTextMaterial.ts`, `src/dom/TextBatch.ts`):**
  Added `billboard?: boolean | 'y'` (camera-facing and Y-upright modes in view space with zero per-frame CPU quaternion math) and `sizeAttenuation?: boolean` (constant CSS-pixel size when `false`), supporting Perspective and Orthographic cameras plus shadow passes while emitting zero extra shader nodes when disabled.
- **Declarative `anchor` and `onChange` (`src/dom/DomSdf.ts`, `src/dom/DomSlug.ts`, `src/dom/markup.ts`, `src/types.ts`, `src/index.ts`, `src/slug.ts`):**
  Added `anchor?: TextAnchor` (`'bottom-left'` default on `DomText`/`Text`/`DomSlug`/`SlugText`, `'center'` default on `TextBatch`, named presets and `[x, y]` tuples) to offset the retained content group across init, `rebuild()`, and `reflow()` while leaving `position` free, and `onChange?: (instance, reason)` (`'init' | 'rebuild' | 'reflow'`) for demand-driven rendering.
- **Plain HTML auto-capture (`src/dom/snapshot.ts`, `src/dom/snapshotIncremental.ts`):**
  When `textSelector` is omitted and no element matches `[data-text-block], [data-sdf-block]`, `root` itself is captured as a single implicit text block (while still respecting `data-text-ignore`, `data-text-rect`, and `includeRootBackground`).
- **Three.js `r188+` compatibility boundary (`src/text/SdfTextMaterial.ts`, `src/dom/DomSdf.ts`, `src/atlas/gpuAtlas.ts`, `src/slug/runtime.ts`, `src/windfoil/runtime.ts`, `scripts/check-three-compat.js`, `.github/workflows/ci.yml`):**
  Added `#cu`/`#su` NodeBuilder/observer capability guards with public-TSL fallback in `SdfTextMaterial`, safe `BundleGroup` constructibility checks in `DomSdf`, safe `renderer.backend` guards across GPU runtimes, `pnpm run compat:three`, and an optional `three-compat` CI workflow job.
- **Language support & vertical text by default (`src/dom/clusters.ts`, `src/dom/snapshot.ts`, `src/dom/vertical.ts`,
  `src/atlas/rasterize.ts`, `src/windfoil/tracedOutlines.ts`, `src/types.ts`):**
  - `textShaping` now defaults to `'auto'`: combining marks, Indic and Southeast Asian syllables,
    conjoining Hangul jamo, and joining scripts (Arabic, Syriac, N'Ko, Mongolian…) are captured as
    shaped clusters in SDF, Windfoil, and Slug alike; `'none'` keeps one glyph per code point.
  - `cjkLineBreaking` and `rtlReflow` now default to `true`; pass `false` to opt out.
  - Vertical writing (`writing-mode`, `text-orientation`) captures in columns (CJK upright,
    other scripts turned via `GlyphRequest.rotation`, vertical forms for corner punctuation);
    vertical blocks carry `TextBlockLayout.vertical` and `reflow()` leaves them as captured.
  - `adaptiveBakeSize` defaults to `true` for atlases holding shaped text.
- **Early GPU warmup & static HUD bundling (`src/dom/DomSdf.ts`, `src/atlas/coldAtlas.ts`,
  `src/atlas/buildAtlas.ts`, `src/types.ts`):**
  - Added `DomSdf.prewarmGpu(renderer)` to overlap live GPU atlas setup with font loading, and
    `renderBundle: true` on `DomSdf`, `Text`, and `TextBatch` to replay draw commands for a static WebGPU HUD.
  - Live Three.js SDF text with `atlasMode: 'auto'` selects CPU distance-field generation for
    small cold monochrome atlases (`<= 1,048,576` texels, `padding <= 12`, no mipmaps) on profiled
    Windows WebGPU adapters (RTX 5060 Laptop / Radeon 780M, or reported Blackwell / RDNA 3
    architecture), unless GPU prewarming is already active.
- **Scattered bulk positions (`src/text/glyphGeometry.ts`):** `updateBatchedGlyphPositions`
  accepts an `ArrayLike<number>` of label indices for scattered XYZ updates, and bulk position
  updates upload the span of affected transforms.
- **Lazy direct reflow (`src/text/directReflow.ts`, `src/dom/DomSdf.ts`):** left-aligned,
  unclipped SDF paragraphs reuse their layout across widths that preserve the same line breaks, and
  `directReflow.ts` loads lazily when `reflowable` is enabled.
- **First-frame compile hints (`vite.config.ts`, `tests/first-frame-compile-hints.test.ts`):**
  cold first-frame ESM modules in `dist/` now start with V8's `//# allFunctionsCalledOnLoad`
  compile hint.
- **TypeGPU & skills sync (`skills/ultra-text/**`):** synced Agent Skill with `TextBatch`, `billboard`,
  `sizeAttenuation`, `anchor`, `onChange`, static `motion.mode: 'none'` default, `DomSdf.prewarmGpu`,
  `renderBundle`, Windows `atlasMode: 'auto'` policy, language-support defaults, `sdfBelowPx`,
  scattered `updateBatchedGlyphPositions`, and TypeGPU/R3F/Tres starters.

### Changed

- Moving one label with `updateBatchedGlyphPlacement` uploads three floats for a translation.
- Standard-quality retained SDF atlases pack plain glyphs (`trimSideBearings`) to their measured
  horizontal ink bounds, preserving rotated vertical glyphs, layout advances, and distance-field
  padding.
- **One-channel glyph upload in one copy (`src/atlas/gpuCommon.ts`, `gpuAtlas.ts`,
  `jfaWgslCore.ts`):** GPU atlases up to 1,048,576 texels upload the Canvas 2D glyph mask in one
  premultiplied `r8unorm` copy (`source-atop` white fill, `.r` kernel reads), reducing transient
  VRAM and main-thread copy overhead while keeping atlas bytes identical.
- **Copy pipeline warm-up & skyline packing (`src/atlas/gpuAtlas.ts`, `src/atlas/rasterize.ts`):**
  `prepareAtlasDevicePasses` compiles JFA compute shaders before issuing a one-texel `r8unorm`
  copy pipeline warm-up; `packSkyline` places the initial `y = 0` row directly while preserving
  pruning bounds.
- **Less first-frame compile work in Safari (`src/atlas/rasterize.ts`, `src/dom/DomSdf.ts`):**
  `rasterizeGlyphAtlas` awaits only font/module loading before handing off to a plain function,
  `DomSdf.rebuild` moves rarer paths and plain steps into separate methods, and WebKit on
  iPhone/iPad uses a `willReadFrequently` canvas for GPU-uploaded glyph masks.
- **Android Chrome fast capture & `pre-line`/DOM capture optimizations (`src/dom/snapshot.ts`,
  `src/dom/snapshotIncremental.ts`):** the fast capture path accepts a per-text-node width factor
  within `1/64 px` of font size (verified by a single `Range` read); incremental DOM capture
  replaces `computedValue` with `typedValue` to skip redundant CSSOM style reads;
  `white-space: pre-line` scans only the gap between adjacent words for forced breaks; and DOM
  capture reuses a text block's measured bounds when drawing its background panel.
- **Slug & Windfoil optimization (`src/windfoil/geometry.ts`, `src/slug/SlugMaterial.ts`, `src/slug/coverage.ts`, `src/slug/standaloneRuntime.ts`):**
  Emitted lean TBDR-coherent WGSL (`slug_pack_bands`, right-side `skipV` guard, single-exit `slug_evaluate_face`), grew standalone Slug buffers with headroom on append, skipped unused `vUltraWindfoilPaint`/`vUltraFillUv` varyings, and reused scratch buffers cleanly.

### Fixed

- **Collapsed inline boundary whitespace (`src/dom/snapshot.ts`, `src/dom/snapshotIncremental.ts`):**
  Preserved collapsed leading newline + spaces (e.g. `</span>\n  up`) as a single space gap under `white-space: normal` (`leadKind === 2 && !preLine`) in fast and incremental DOM capture.
- **Fills that hide their inputs get `position` on static SDF text (`src/text/GlyphTextMaterial.ts`):**
  `ReadVaryingWriteNode` writes `vUltraTextLocal` in the vertex stage when fragment analysis
  counts a read, fixing opaque fill nodes such as `@typegpu/three`'s `toTSL()`.
- **Overhanging glyphs stay whole when a capture is repeated (`src/dom/snapshot.ts`):** cached
  text-node slices under `overflow: visible` now share the block's widened clip rather than a
  pre-widening copy.
- Batched transforms edited before the first draw continue to update on subsequent draws. Bulk
  position updates keep culling bounds in sync when resetting a previous rotation or scale.
- Single-label placement updates reject positions and scales that overflow the Float32 transform
  buffer before changing the label or its culling bounds.

## [1.3.0] - 2026-12-07

### Added

- **WASM SIMD CPU SDF encoder (`src/atlas/cpuSdfWasm.ts`, `src/atlas/cpuWorkerPolicy.ts`):**
  Added an inline WASM SIMD (`v128`) 2D EDT kernel, worker threshold policy, and zero-copy raster
  slices (`takeRasterSlices`, `encodeSdfFromRgbaSlices`) for faster main-thread and worker CPU SDF
  encoding.
- **Incremental DOM snapshot patching (`src/dom/snapshotIncremental.ts`, `src/dom/DomSdf.ts`):**
  Added lazy incremental DOM snapshot patching for faster `DomSdf` / `DomText` rebuilds.
- **WASM outline trace curve fitting (`src/windfoil/trace/traceFitWasm.ts`,
  `src/windfoil/trace/traceWasmBuilder.ts`, `src/windfoil/trace/traceWorkerWasm.ts`):**
  Added an inline WASM quadratic contour fitter for `traceOutline.worker.ts` and background
  Canvas 2D outline tracing.
- **Bulk batched glyph position updates (`src/text/glyphGeometry.ts`, `src/text/index.ts`,
  `src/index.ts`):**
  Added `updateBatchedGlyphPositions(geometry, positions, startIndex?, count?)` for bulk-writing
  unit-identity `(x, y, z)` positions across contiguous texts in one storage buffer upload.

### Changed

- **WebGPU device-limit guards & shader fixes (`src/atlas/gpuCommon.ts`, `src/atlas/gpuAtlas.ts`,
  `src/atlas/vanillaCore.ts`, `src/slug/runtime.ts`, `src/slug/standaloneRuntime.ts`,
  `src/windfoil/runtime.ts`, `src/text/RectMaterial.ts`):**
  - Added `canUseGpuColorBleed`, `maxComputeWorkgroupStorageSize`, and
    `maxComputeWorkgroupSizeX < 64` guards so constrained WebGPU adapters fall back cleanly to CPU
    color bleed or compatible JFA modes.
  - Added fragment storage buffer limit checks (`maxStorageBuffersInFragmentStage` /
    `maxStorageBuffersPerShaderStage`) on Slug, Windfoil, and `isWebGpuSlugCapable` (`resolveAnalyticPlan`).
  - Added a `!device` guard around `provenMipDevices` in `generateAtlasMips` and unsigned `u32`
    shifts in fallback `rw32` WGSL.
  - Fixed `RectMaterial` antialiasing to use non-inverted
    `smoothstep(antialias.negate(), antialias, distance).oneMinus()`.
- **Skills & documentation (`skills/ultra-text/**`, `README.md`):**
  Documented `updateBatchedGlyphPositions` and updated `size-limit` budgets for `1.3.0`.
- **Development dependencies only (`package.json`, `pnpm-lock.yaml`):**
  Updated `vite` (`8.4.1`), `vitest` / `@vitest/coverage-v8` (`5.1.2`), `eslint` (`10.16.0`),
  `eslint-config-prettier` (`10.1.9`), `prettier` (`3.10.2`), `publint` (`0.3.25`),
  `size-limit` (`13.1.1`), `@types/node` (`26.6.11`), and `globals` (`17.15.0`); `three` stays
  `0.187.0` (`>=0.187.0 <0.188.0`). Nothing in `dependencies` changes.

## [1.2.0] - 2026-12-04

### Changed

- **CPU SDF, outline tracing & runtime preloads (`src/atlas/*`, `src/dom/*`, `src/slug/*`, `src/windfoil/*`):**
  - Optimized CPU EDT encoding with 32-bit RGBA alpha scanning, active band narrowing, cached
    raster RGBA reuse (`takeRasterRgba`) in both `cpuAtlas` and `vanillaCpuAtlas`, and 32-bit LE
    `slotHasColor` probing.
  - Replaced Float64 scratch allocations and tight loops in outline tracing (`contours`, `fit`,
    `outline`, `tracedOutlines`) with reused typed buffers.
  - Preloaded `domAnalytic`, `slug/runtime`, `windfoil/runtime`, `tracedOutlines`, `vanillaCpuAtlas`,
    and lazy `requests.js` earlier alongside font/DOM work across `DomSdf`, `DomSlug`, `VanillaDomText`,
    and `VanillaDomSlug`.
- Docs: Mini3 is not released yet, so the README, the agent skill and the package metadata no
  longer name it. The Vanilla JS guide lives at <https://ultra-text.makio.io/docs-vanilla>;
  `/docs-mini3`, which the 1.1.0 README links to, redirects there. `ultra-text/vanilla` and
  `ultra-text/slug-vanilla` are unchanged.
- Docs: the TresJS guide is checked against Vue 3.5.47 (TresJS 5.12.0, Three.js 0.187.0).

### Security

- Development dependencies only: `vitest` 5.1.2 (`@vitest/mocker`), `cross-spawn` 7.1.2 and
  `minimatch` 11.0.10 replace versions with open advisories. `typescript-eslint` stays at 8.69 with
  a `minimatch` override in `pnpm-workspace.yaml`. Nothing in the published package changes.

## [1.1.0] - 2026-12-03

### Added

- **Batched glyph geometry (`src/text/glyphGeometry.ts`, `src/text/GlyphTextMaterial.ts`):**
  `createBatchedGlyphGeometry()` merges many texts that share an atlas and a material into one
  instanced geometry with per-text `BatchedGlyphPlacement` transforms, so the batch draws in one
  call; `updateBatchedGlyphPlacement()` moves a single text via the `sdfGroupTransforms` storage
  buffer (`sdfGroupIndex` attribute), and `refitBatchedGlyphBounds()` tightens the bounds. Text
  materials apply the group transform only where a geometry carries it.

### Changed

- **DOM capture & faster rebuilds (`src/dom/*`, `src/text/*`):**
  - Added line-verified Canvas 2D fast path (`runFastTextNode` / `RangeSnapCtx`) in `snapshot.ts`
    with `0.25 px` line tolerance and single-line lone-char shortcut.
  - `displayNone` now walks ancestors so closed `<details>` insides and
    `content-visibility: hidden` / `hidden="until-found"` text are excluded from capture.
  - `DomSdf` width-only rebuilds update glyph geometry in place and fall back to content updates
    when colour, `z`, glyph keys, or decorations change.
  - `snapshot.ts` caches per-`Text`-node word layouts and glyph slices across mixed-inline rebuilds,
    shares one `getComputedStyle(root)` between model and backdrop passes, and names heading-face
    glyphs outside headings too.
  - Deduplicated glyph/decoration/rect batch writers and `SdfTextMaterial` color/average helpers,
    and improved standalone `reflow()` `10k` (`0.276 → 0.236 ms`) and `layoutSignature` (`0.044 ms`
    1k / `0.448 ms` 10k, `15.0×` faster than JSON).
- **GPU/CPU atlas, lazy WGSL & async pipeline prewarm (`src/atlas/*`):**
  - Lazy-split `gpuColorBleed.ts`, `gpuMipmaps.ts`, `jfaWgslFallback.ts`, and `vanillaRects.ts` out
    of the tier-1 SDF hot path, and deduplicated Three/Vanilla pipeline caching & instance batching.
  - Added async `createComputePipelineAsync` / `createRenderPipelineAsync` prewarming and
    compilation for WebGPU JFA, SPD mipmaps (including Three.js `r8unorm` `transferPipelines`), and
    colour-bleed passes.
  - Added `encodeGpuSdfPatch()` with pooled transient `r8unorm` patch textures and skipped
    redundant `popErrorScope` IPC roundtrips once an atlas mode or `generateAtlasMips` is proven on
    a device, plus `AbortSignal` support on `prepareAtlasPasses(..., signal)` and outward spiral
    early-exit search in `COLOR_BLEED_WGSL`.
  - Added backwards `u32` `lastNonZero` scan and `fillMargin` span pruning in `cpuSdf.ts`
    (`2048×2048` padded `35.976 → 32.480 ms`, `-9.7%`, byte-exact).
- **Shaders, Slug & Windfoil (`src/text/*`, `src/slug/*`, `src/windfoil/*`):**
  - `SdfTextMaterial` hoists high-quality effect derivatives (`dpdx` / `dpdy` / `inverseSqrt`) once
    in uniform control flow, emits `vUltraShapeGlyph` only when `shapeTop` is present, and omits
    `VarNode` wrappers on the static standard single-consumer scalar path; unclipped `SlugMaterial`
    skips `vUltraTextLocal` / `vUltraTextClip` when `clipped: false`.
  - `DomSlug` prewarms trace workers before capture, reuses them in `run()`, releases them on
    abort, and switches to clipped materials when a later rebuild clips glyphs or enables motion.
  - Moved `GLYPH_RECTS_KEY`/`glyphRectTable` into `text/geometryUtils.ts` so `ultra-text/slug` and
    lazy Slug stop pulling `decorations.js`, lazy-loaded `atlas/vanillaExtras.js` in
    `VanillaDomSlug`, compacted `windfoil/trace/fit.ts` and Slug WGSL, and lazy-loaded
    `trace/outline.js` on main-thread fallback.
- **Benchmarks & `size-limit` budgets:**
  - Updated `README.md` and `skills/ultra-text/references/three-tsl.md` with `2026-12-02` /
    `2026-12-03` ecosystem benchmarks and `createBatchedGlyphGeometry` docs.
  - Updated `package.json` `size-limit` ignores (`gpuColorBleed.js`, `gpuMipmaps.js`,
    `jfaWgslFallback.js`, `vanillaExtras.js`) and budgets (`60.5 kB` public, `45.4 kB` vanilla,
    `67.9 kB` slug, `56.9 kB` slug-vanilla, `8.9 kB` trace worker).

### Fixed

- `MIP_SPD_WGSL` missing closing brace (`src/atlas/gpuMipmaps.ts`), which previously caused
  mipmapped GPU atlases to fail compilation on `texture-formats-tier1` devices (verified by
  `tests/raw-wgsl.test.ts`).
- Keep `discard` in multi-output (`mrt()`) passes across SDF, Windfoil, Slug, and decoration
  materials while keeping single-output beauty passes discard-free.
- `r8unorm` GPU texture pool byte accounting (`bpp = 1`).
- Docs: `troika` / drei migration table outline units, vanilla TypeScript `GPUDevice` casts, and
  `skills/` updates.

## [1.0.3] - 2026-11-28

### Added

- `blur?: number` on `SdfOutlineOptions` and `SdfDropShadowOptions` (clamped inside `pxRange` with
  zero extra texture reads and identical shader output when omitted or `0`), plus opt-in
  `outline: 'css'` / `dropShadow: 'css'` capture via lazy `cssEffects` for CSS
  `-webkit-text-stroke` and `text-shadow`.
- `Text.create(message, options)` async helper on `ultra-text` matching `DomText.create`,
  `ultra-text/slug`, `ultra-text/vanilla`, and `ultra-text/slug-vanilla`.
- `textBackend: 'auto'` on `DomText` / `Text` to select hybrid Slug + SDF size-switching on WebGPU
  and fall back cleanly to `'sdf'` on WebGL2.
- Worker-backed Canvas 2D outline tracing (`worker?: boolean`, default `true`, sharded across up to
  4 module workers; `-31.8%` on 64-glyph 256 px tracing `10.875 → 7.415 ms`, `48.6 ms` main-thread
  on 1,000-glyph cold trace), OTF/CFF (`CFF `) outline parsing (`parseFont` /
  `createFontOutlineProvider`), and optional `decodeWoff2` hook (`FontOutlineProviderOptions`) in
  `ultra-text/slug` and `ultra-text/slug-vanilla`.
- Declarative string `<UltraText>` props and `UltraText.createText(...)` in the MIT framework
  starters and documentation, plus `troika-three-text` / `@react-three/drei <Text>` migration
  tables.

### Changed

- **GPU SDF baking & mipmaps:** Replaced multi-step JFA with exact separable 2D Gustavson AA-EDT
  (`sepHorizPx12` / `sepVertPx12` `> 450k` texels, `16×16` shared-memory `sepVertStoreMain` up to
  `padding = 32`, single-pass `tiledStoreMain` `<= 450k` at `padding <= 12`; `-6.8%..-22.2%`
  analytic contour RMSE at `px12`, `noto_latin` max byte delta vs CPU EDT `40 → 29`), tier-1
  direct `textureLoad` mask reads (saving **4 MiB** temporary storage at default padding and
  **8 MiB** at padding 2–4; `1024×1024 px12` `1.26 → 1.08 ms`, `0.166 ms` kernel), single-pass
  `16×16` SPD compute mipmaps (`mipSpdMain`), GPU `rgba8unorm-srgb` color-band bleed
  (`COLOR_BLEED_WGSL`, `3.27 → 2.36 ms`, temp storage `2.65 → 0.55 MB`) in both `ultra-text` and
  `ultra-text/vanilla`, demand-activated 2nd-build GPU scratch pooling (`0.42 MiB` / `428 KiB`
  resident, `1.81 MiB` / `1,849 KiB` W1 peak), and tight vertical ink-metric glyph trimming.
- **CPU SDF & atlas packing:** Striped exact EDT across up to 6 warm workers (`21.02 ms`
  `atlasBuildMs` / `49.6 ms` cold TTFF), active row-band scratch reuse, 4-pixel `u32` empty-row
  scanning, exact narrow-LUT encoding for `padding <= 2` (**2.98×** Latin / **4.78×** CJK),
  worker-side encoder loading, single final shelf placement, lazy `colorTexture` loading without
  temporary RGBA bands, and skipping GPU pipeline/worker preparation when a covering `sharedAtlas`
  is provided.
- **DOM capture, reflow & TSL materials:** Cached `runs` block boundaries and line counts in
  `reflow()` (**`0.031 ms`** 1k / **`0.276 ms`** 10k standalone CPU median, `1.49 ms` e2e), 2× UTF-16
  word-packed `layoutSignature` (`0.047 ms` 1k `13.9×` / `0.481 ms` 10k `14.5×`), deduplicated
  `snapshotsEqual`, `Intl.Segmenter` skip in long Latin/CJK `SIMPLE_RUN` spans, lazy Pretext
  kerning rows, `SdfTextMaterial` `quality: 'high'` attenuation (`-37%..-44%` GPU, `-5%..-35%` 8×8
  RMSE), beauty-pass `discard;` removal across `SdfTextMaterial`, `WindfoilMaterial`,
  `WindfoilCompositeMaterial`, and `TextDecorationMaterial`, flat `RectMaterial` varyings, and
  dirty-range uploads for rectangle (`114,688 B → 0 B` text-only / `36 B` 2-color edits) and
  decoration attributes.
- **Slug, Windfoil & SVG:** Lazy binary-search TrueType `cmap12` parsing (`parseTrueTypeFont`
  `0.0039 ms` on Arial Unicode, **399×**), font family lookup caching, `resolveOutline`
  sync/async batching, single-layer `reflowGeometry`, branchless `slug_combine_rays`, `vec4f` SoA
  with `fma` + `WindfoilClipSpaceNode` + `lazyFloat`, 32-bit word-skipping contour extraction with
  packed worker replies, refined quadratic fitting, zero-allocation SVG `streamPathData`, and
  explicit WebGPU bind-group/pipeline layout caching in `ultra-text/slug-vanilla`.
- Updated `README.md`, `skills/ultra-text/**`, and `package.json` `size-limit` budgets (**54.2/57
  kB** public, **44.6/47 kB** vanilla, **63.6/67 kB** slug, **53.8/56.5 kB** slug-vanilla,
  **686 B/1 kB** CSS effects, **9.3/9.8 kB** trace worker) with post-merge `2026-11-28` Chrome 158
  numbers.

### Fixed

- GPU-baked SDF atlases on Mali-G715 (Pixel 8, Chrome 152): unpacked seeds with mask, xor, and
  subtract instead of shift-pair sign extension, keeping atlases unchanged on other GPUs.
- `Text` from `ultra-text/vanilla` now clips its hidden source with `clip-path: inset(100%)`
  instead of `visibility: hidden` so DOM capture reads its glyphs.
- `slug_straddle_sign` WGSL emission on layout-cached `gatherBandFn`/`evaluateShadowCore` paths.
- Range captures now invalidate cached glyph positions when a block changes padding,
  `text-indent`, or horizontal alignment.
- `flushAttributeUpdate` tracks `lastRangeVersion` / `version === 0` so multiple edits before draw
  upload every changed range, including the first.
- Failed vanilla colour atlas uploads release textures before retry/error, and the first colour
  glyph in `ultra-text/vanilla` loads the colour encoder on its own.
- Repeated browser-shaped captures preserve run direction, language, tiling, and motion origins
  across interleaved plain captures.
- Disposing `DomSdf` / `DomText` or `DomSlug` clears cached reflow state (`#rf = null`).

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

[Unreleased]: https://github.com/Makio64/ultra-text/compare/v1.7.0...HEAD
[1.7.0]: https://github.com/Makio64/ultra-text/releases/tag/v1.7.0
[1.6.0]: https://github.com/Makio64/ultra-text/releases/tag/v1.6.0
[1.5.0]: https://github.com/Makio64/ultra-text/releases/tag/v1.5.0
[1.4.0]: https://github.com/Makio64/ultra-text/releases/tag/v1.4.0
[1.3.0]: https://www.npmjs.com/package/ultra-text/v/1.3.0
[1.2.0]: https://www.npmjs.com/package/ultra-text/v/1.2.0
[1.1.0]: https://www.npmjs.com/package/ultra-text/v/1.1.0
[1.0.3]: https://www.npmjs.com/package/ultra-text/v/1.0.3
[1.0.2]: https://www.npmjs.com/package/ultra-text/v/1.0.2
[1.0.1]: https://www.npmjs.com/package/ultra-text/v/1.0.1
[1.0.0]: https://www.npmjs.com/package/ultra-text/v/1.0.0
