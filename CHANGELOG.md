# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Shortened the first live SDF frame in Three.js by deferring GPU encoder loading for
  small monochrome atlases, sampling eligible Apple WebGPU atlases from a buffer and
  starting pipeline compilation during capture on Windows and supported mobile GPUs.
  Explicit encoder choices and GPU prewarming still take precedence.

## [1.8.0] - 2026-12-29

### Added

- `bakeSdfLines` from `ultra-text/vanilla` captures a set of styled HTML captions
  into one file with a shared atlas and per-line reveal positions.
- `ultra-text/sdf` draws retained monochrome WebGPU text in an existing render pass.
  It reads that file (`encodeBakedSdf`, `decodeBakedSdf`), supplies the pipeline
  (`createVanillaSdfPipeline`, `createVanillaSdfPipelineAsync`) and maps a source-order
  reveal cutoff that includes spaces and wraps (`createGlyphReveal`).
  `ultra-text/vanilla` exports the pipeline and reveal functions too.
- `createTextReveal` from `ultra-text/sdf` or `ultra-text/vanilla` returns
  grapheme-safe DOM offsets for revealing one line of text.
- `ultra-text/three-sdf` exports the five parts for Three.js labels that share an atlas:
  `collectDomSnapshot`, `rasterizeGlyphAtlas`, `buildSdfAtlas`, `createBatchedGlyphGeometry` and
  `SdfTextMaterial`. It starts without the DOM controllers and the vector backends.
- `ultra-text/mini` exports `DomText` for static HTML and `Text` for centred strings, plus
  the `TextOptions` type. Each instance draws one Three.js mesh.
- The README shows how to [start from a saved atlas](README.md#start-from-a-saved-atlas), so a first
  frame does not have to draw its letters.
- A Vite plugin in the README [keeps the compile hint](README.md#keep-the-compile-hint-in-your-bundle)
  that bundlers drop. Chrome then compiles the library while it loads.
- `maxProjectedEmPx` lets `textBackend: 'auto'` skip curve preparation for text that
  stays safely below the SDF switch. Omit it when zoom is unrestricted.
- The [performance inspector](https://ultra-text.makio.io/demo#performance) in the demo and
  gallery counts rendered frames for three seconds and shares a scene link or PNG.
- Simplified and Traditional Chinese, Japanese and Thai examples with language tags,
  font guidance and WebGPU captures from iPhone and Windows.

### Changed

- `adaptiveBakeSize` defaults to `true`: text with more than about 300 different Chinese or
  Japanese characters is baked smaller instead of throwing, also while it grows. Text that
  fits keeps its atlas unchanged, and `false` keeps the error.
- Each of the four samples of high-quality SDF text covers half a pixel, for sharper small type
  at its true weight: at 16 px it was about 15 % too light. Plain glyphs share one mip level
  across the samples. Outlines and drop shadows use explicit gradients for stable edges. Slug
  blends the two ray estimates without a division.
- Three.js r188 is the default for development, examples and tests. The peer range
  remains `>=0.187.0`.
- Pretext layout now loads from the installed package on demand. It no longer needs
  a separate runtime dependency or browser import map entry.
- Ship smaller ESM modules and avoid loading outline code on devices limited to SDF.
- The first `prepareSdfText` call loads the code that makes its copies (0.6 kB).
- Skip repeated dense position packets and limit transform uploads for sparse label motion.
- Reduce DOM measurements for wrapped browser-shaped text, including Chinese, Japanese and Thai.
- Moving a batch of labels with motion padding skips per-label bounds expansion
  when the full label already fits inside the batch bounds. Scaled or rotated labels
  still use the exact bounds calculation.
- Large CPU SDF bakes use overlapping strips to keep the WebAssembly SIMD encoder
  within its workspace limit, including when the full mask would exceed 64 MiB.
- DOM capture reuses glyph keys for repeated shaped clusters within a text node
  and cached grapheme clusters across captures. Resizing retained SDF text reuses
  uniform depth across alignments and paragraphs.
- `TextBatch` skips redundant text node writes and reuses the same GPU upload
  range for adjacent moves and for scattered moves once their ranges merge.
- Slug and Windfoil validate and copy outline bounding boxes in one pass.
  Large outline batches start the largest sheets first and reuse the prepared workers.
- Reuse WebGPU atlas layouts by pass. Repeated CJK text also needs less CPU work.
- The error for too many different glyphs in one Slug text says what to do: split the text or
  use SDF text.
- The getting-started guide shows how to choose a text API, update a readout
  only when its value changes and batch scoreboard updates.
- An edit in a large `TextBatch` lays out the changed label's group of 250 hidden labels, not the
  whole batch. With 10,000 labels, a new text with as many letters takes about 0.5 ms instead of
  6 ms, and a longer text or a new label 5 to 8 ms instead of 11 ms (Chrome, M3 Max). Creating
  them takes 5 to 10 % longer. Labels after the first 250 sit in groups of their own, so style
  them with `cssClass`, not by their place in the page.
- A `TextBatch` with the default layout frees the memory that only a rebuild needs three seconds
  after its last text change. 10,000 plain labels keep 9 MB of JS heap instead of 19 MB, centered
  or padded ones 9 MB instead of 46 MB, underlined ones about 20 MB instead of 30 MB. The labels
  stay in the page, in order, for screen readers. The first longer text after that takes 6 to
  15 ms more, once per page. A batch whose text changes more often than every three seconds keeps
  everything.
- Large text atlases are encoded in bands. 500 different Chinese characters need 10.3 MB
  of GPU memory at the peak instead of 23.2 MB. Working memory above 1 MiB is released with
  its build.
- Emoji atlases need about 25 % less GPU memory at the peak and one compute pass fewer.
- The CPU atlas encoder frees its 6 to 24 MB of working memory ten seconds after its last use.
- The first draw of text with `quality: 'high'` takes less than half the CPU time on WebGPU.
- `reflow()` ends lines where Chrome does in more texts: after hyphens and dashes, beside emoji, at
  `<wbr>`, and between the words of Thai, Lao, Khmer and Burmese. Headings, paragraphs, list items
  and kept newlines inside one block keep their breaks, distances and indents. Raised text stays
  raised, also in large headings and in right-to-left text. Padded boxes and badges keep their
  distance from the text beside them, and `word-break: keep-all` keeps Korean words whole.
  Hyphenated numbers stay together inside `white-space: nowrap`. Use `rebuild()` for spaces in
  those spans, for line breaks generated by `::before` or `::after`, for buttons and other inline
  blocks of several words, and for flex and grid rows whose boxes move with the width.
- `DomText` and `Text` use a finer mask for SDF glyphs larger than 2.5 times their `bakeSize`
  (240 device pixels per em by default). This smooths curves without increasing atlas size or GPU
  memory. Smaller text in the same element also benefits when it shares those glyphs.

### Fixed

- `TextBatch` labels now appear on devices that use WebGPU compatibility mode. Previously, the
  first attempt to draw them could also hide the rest of the render pass.
- With `renderBundle: true`, backgrounds stay behind the text and switching to a slide effect
  updates the animation.
- In the Three.js entries, translucent parts of emoji and bitmap SVGs show the background through
  glass, bubbles, steam and partially opaque groups. Custom SDF shaders can read their opacity
  through `colorLayer.opacity(uv)` when present. The Three.js-free entries keep their existing masks.
- Curve text (`'windfoil'`, `'slug'`) with an outline or a shadow keeps its colour when it also
  has emoji or bitmap icons and `setMotion()` first sets it in motion. The outline or shadow was
  then drawn over the letters.
- Fixed scrambled or missing glyphs when multiple SDF texts used different atlases
  in the same renderer, including repeated draws of the same mesh. Each shadow-casting
  text now samples its own atlas.
- Slug text draws with Three.js r188 on WebGPU. Its shaders did not compile there, because
  their WGSL helper functions were not registered.
- Text no longer disappears on Three.js r188 when its `vertex` hook contains a TSL `If` and it
  uses `textBackend: 'auto'` or `slug.sdfBelowPx`.
- Curve text (`'slug'`, `'windfoil'`, `'auto'`, `DomSlug`) appears in bundled apps whose Content
  Security Policy blocks WebAssembly, and with a very large `traceSize`. Its promise never settled.
- Text, its backgrounds and underlines, `TextBatch` and vector shapes write their real motion to
  Three.js's `velocity` output. Text that stood still flickered under TRAA and smeared in motion
  blur. Motion inside the text (`motion`, a `vertex` hook, a moved label) is not part of it, and
  labels that face the camera are off by a few pixels while it turns.
- Text shows in a pass that writes normals, as for GTAO, SSR or SSGI, whatever its options. With the
  size switch (`'auto'`, `sdfBelowPx`) plus a `motion`, `vertex`, `fill` or clip, and as a
  `TextBatch` with a `motion` or `vertex`, it needed a ninth vertex buffer. The first frame lost
  the whole pass, the next ones the text.
- The first live edit of a text no longer leaves its new letters invisible. One edit can start
  two rebuilds, for the text and for its new size. The second replaced the first before it was
  shown and did not ask for the letters the first had read.
- An edit is no longer lost when another part of the same text changes while the new letters of
  the first are still being drawn. The first could stay out of the text until the next change.
- Text no longer disappears when a web font fails or does not answer. No font holds it back for
  more than 3 seconds. It is then drawn in its CSS fallback, and again once the page's fonts have
  loaded, in `DomText`, `Text`, `TextBatch`, `ultra-text/slug` and both vanilla entries.
  `onChange` reports that second drawing. With `observe: false`, call `rebuild({ atlas: true })`
  once a slow font has loaded: text no longer waits for it without a limit. One console warning
  names each missing family.
- Respect the nearest `lang`, on `<html>` too, when caching and measuring CJK glyphs, including
  reserved characters and edits that only change the language. Where a font list falls back to
  a generic name such as `sans-serif`, it picks the font of Latin letters and digits too, as in
  HTML, also in Safari. Chrome text in another language than the page's no longer sits a few
  pixels too low. Captured fonts carry the language as `FontStyleSnapshot.language`.
- Opening brackets and quotes after other full-width punctuation, as in `。「` or `」（`, no longer
  cover the next character. Browsers trim their empty half; `reflow()` and vertical text now do
  the same.
- Brackets, guillemets and the signs `<`, `>`, `≤` and `≥` in horizontal right-to-left text face
  the right way. They were drawn as in left-to-right text.
- Safari: a Hebrew or Arabic word before a number or a sign in brackets keeps its first letter. It
  was drawn at the other end, on top of the number (`Call אבא 050-1234567`).
- Burmese vowels and visarga stay on their letter, as in `မြန်မာ`. Each was drawn alone, with a
  dotted circle over the next letter.
- Draw every letter of a ligature that two or three elements share, each in its place, as in
  `the <mark>off</mark>icer` or `<a>f</a>jord`. Some were missing, because the browser gives the
  whole width to the first element.
- Live edits no longer leave links, emoji and other styled text at their old place when an
  edit elsewhere on the line, in another table cell or in a paragraph above moves them or is
  taken back.
- In a text of several blocks, those before the edited one move along with an edit that moves them
  in the page: a positioned block (one pinned to the bottom, for example), a float, a label on the
  same line, a cell of the same table row, a paragraph in columns with a `column-width`. They
  stayed where they were. A `nowrap` label that moved and changed in one frame no longer goes back
  to its old place when it changes again.
- An edit moves all that follows it in Hebrew and Arabic text, and in lines that mix them with
  other text. What follows could stay at its old place, on top of the edited word.
- An edited `nowrap` label stays in place when a `translate` in percent centres it, when its box is
  as wide as its text (`max-content`, `min-width`), in a scaled or zoomed page and in fonts that a
  canvas measures otherwise (`system-ui` in Firefox). It was drawn beside its place.
- Letters no longer go missing from a block that moved with an edit when the whole text is captured
  again, as by `rebuild({ atlas: true })`.
- Live edits no longer cut text that hangs over its box and has motion or a `vertex` hook.
- Text is no longer drawn on top of itself when only the height of its box changes, as in an
  accordion. Each change after the first could add all letters once more.
- `reflow()` after a live edit breaks lines between the right words. Text after the edited
  element could stay glued to the next word or break inside one.
- `reflow()` keeps a word that only just fits on its line, as Chrome does. A word less than
  1/64 px too wide used to go to the next line.
- `reflow()` no longer joins lines that a kept newline or the end of a heading had parted, adds no
  space where the browser wrapped after a hyphen, and wraps boxes narrower than one unit, as with
  `pixelsPerUnit: 100`, at their own width.
- Text after an icon, an image, a checkbox or a badge starts where the page puts it. It could sit
  one space too far left, and after a float one space too far right.
- Text before a link keeps its kerning even when that is as wide as the space between them, as in
  “AVAILABLE TODAY” in the Mac system font at 16 px. Its letters stood up to 10 px beside their
  places.
- Letters after an “f” stand where the page draws them in fonts that join “fi”, “fl” or “ff”, also
  around a soft hyphen and when a link begins between them. In justified and `white-space: pre` text
  they stood too close to the “f”.
- A kerned pair with a soft hyphen between its letters, such as “To”, keeps its whole kerning.
- Words that end in a kerned pair, such as “To” in Helvetica, keep their full width. After
  `reflow()`, the words behind them stood up to 2 px too far left in justified text.
- After a live edit, underlines and `reflow()` no longer use the distance to a text that has wrapped
  or gone.
- An emoji after larger or smaller text stands where the page puts it. It was a few pixels too high
  or too low, and with a very tight line height it could sit on the line above.
- In Firefox the first letter of a link or a bold word after an emoji no longer stands 2 px lower than
  the rest.
- Text meant for screen readers only, such as `.sr-only`, and text in folded panels are no longer drawn
  over the page. Observed panels update when a size or grid track transition ends, even when the
  root stays the same size.
- Editing text while a nearby float changes height no longer leaves later lines in their old positions.
- `font-variant` (tabular, old-style and lining figures, slashed zeros, superscripts),
  `font-feature-settings` and `font-variation-settings` now change the letters in Chrome and
  Safari, and no longer carry over to the next text. Firefox's canvas has no support for them.
- In Chrome and Safari, fonts with optical sizes use the glyphs designed for small text.
  On macOS, `system-ui` text at 12 to 20 px used to appear lighter and narrower than on the page.
  Each size from 19 to 28 px can need its own set of glyphs, increasing atlas use.
- Plain text added after a right-to-left run no longer inherits its direction or spacing. This
  prevents brackets from flipping when an atlas reuses the same canvas.
- Condensed and expanded text (`font-stretch`) keeps its width in Safari and when an element
  mixes two weights of the same font in Chrome or Firefox.
- Safari no longer clips the right edge of slanted letters when a font has no italic. Angled
  `font-style: oblique` now follows the page's slant.
- Vertical text respects `letter-spacing`. In Chrome, letters and brackets also keep their
  positions with `palt` or `vpal` in vertical text and `palt` or `halt` in justified text.
- Browser-shaped text such as Arabic and Hindi follows the page's baseline in Safari. In Firefox,
  the baseline also matches for text with an empty `lang` on a page that specifies a language.
- In Safari, letters no longer stand up to 1 px beside their places in `Text`, `TextBatch` and
  `white-space: pre` or `pre-wrap`, nor in text that is justified, spaced or transformed or has font
  features. Safari gives the box of a letter in whole pixels only.
- In Safari, Helvetica, Times and Courier no longer stand up to half a pixel too high or too low.
- Safari draws `monospace` text in the page's font. In Western languages it came out in Courier.
- An edit that leaves only emoji in a text no longer makes it invisible where the CPU encodes the
  atlas, as in browsers without WebGPU.
- Inline SVG with `svg: { render: 'bitmap' }` draws. Without `atlasMode: 'cpu'` it threw "drawShape is
  not a function".
- Percentages in the shapes of an inline SVG refer to its viewport, as in the browser: in
  `<circle cx="50%" cy="50%" r="40%"/>` they were read as 50 and 40 units.
- An inline SVG `<rect>` with only `rx` or only `ry` has round corners, and an `<ellipse>` with one
  radius is drawn as a circle. The corners were square and the ellipse was missing.
- Icons from an SVG sprite sheet are as large as in the page when `<use href="#icon">` gives no
  size. Their paths are drawn from a hidden sheet too, and in Firefox from any sheet.
- In Firefox, an `<svg>` inside another `<svg>` has the place and the size that the page gives it.
- In Firefox, live text no longer reads the page without end when an SVG in it has a `transform` in
  a clip path or in a part that a `<use>` repeats.
- Text created with `castShadow: false`, and `TextBatch`, follow later changes of
  `material.opacity` on WebGPU.
- `TextBatch` takes a motion again after `setMotion({ mode: 'none' })` and an edit that brings new
  letters. It threw. So did `setText(i, '')` on an empty label as the first edit of a page.
- Shadow-casting texts share the small text shader while shadow maps are off, so
  scenes with many default texts stay fast to create. Turning shadow maps on later
  no longer scrambles the texts already drawn.
- `DomText`, `prepareSdfText` and the vanilla `DomText` no longer place the letters of a web font
  where those of its fallback would go when they are the first to use it. This lasted until the
  next rebuild, and for good with `observe: false`.
- A web font that arrives late no longer leaves the old letter shapes in the new layout when
  the text resizes at the same time.
- The vanilla `DomText` draws its own atlas again when a web font arrives.
- High-quality SDF text with colour layers now shares a shader across different
  atlas padding values. Each material retains its own mip level calculation.
- Explicit `cpuWorker: true` keeps all CPU encoding strips off the main thread when
  workers are available. A failed worker transfer now preserves the emoji mask on retry.
- Keep Thai sara am and half-width Japanese voicing marks with the preceding letter
  in automatic shaping, including คำ, ｶﾞ and ﾊﾟ.
- Correct the second letter of `fi`, `fl` or `ff` in monospaced fonts that draw the pair in one
  cell.
- Keep WebGPU validation errors with the correct atlas when two builds share
  a pending compute pipeline. Release GPU colour textures if an atlas build
  stops before the colour layer is attached.
- Retry clipped Slug and Windfoil glyphs after workers finish. Overlapping builds
  no longer share a drawing canvas.
- Windfoil preserves the open center of small punctuation such as `。`.
- The demo honours the latest HTML selection during loading, keeps direct SVG and emoji
  views moving while preparing text, and prepares solid shaders before leaving line art.
- The [live demo](https://ultra-text.makio.io/demo) keeps the outgoing scene moving
  while SDF, Slug, SVG and emoji shaders compile. The large S now rotates every frame.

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

[Unreleased]: https://github.com/Makio64/ultra-text/compare/v1.8.0...HEAD
[1.8.0]: https://github.com/Makio64/ultra-text/releases/tag/v1.8.0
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
