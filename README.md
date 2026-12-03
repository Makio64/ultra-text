# ultra-text

[![CI](https://github.com/Makio64/ultra-text/actions/workflows/ci.yml/badge.svg)](https://github.com/Makio64/ultra-text/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/ultra-text)](https://www.npmjs.com/package/ultra-text)
[![License: MIT](https://img.shields.io/badge/license-MIT-2f81f7.svg)](./LICENSE)

**Real HTML & CSS, rendered as live 3D WebGPU text in 1 draw call.**

Keep browser typography, webfonts, CSS layout, colour emoji, and accessibility—with zero font-file
fetching or offline baking. Built for Three.js `WebGPURenderer` + TSL (R3F, TresJS), Mini3, and raw
WebGPU.

[Live HTML/3D Demo](https://ultra-text.makio.io/demo) ·
[3D Gallery](https://ultra-text.makio.io/) ·
[Docs](https://ultra-text.makio.io/docs) ·
[Agent Skill](https://ultra-text.makio.io/skills) ·
[Benchmarks](#comparison-with-other-3d-web-text-libraries) ·
[Changelog](https://github.com/Makio64/ultra-text/blob/main/CHANGELOG.md)

[![The ultra-text WebGPU gallery](https://ultra-text.makio.io/og.png)](https://ultra-text.makio.io/)

`ultra-text` measures marked HTML or a CSS-styled string with the browser (`Range`, or lazy Pretext
Canvas layout) and returns a retained `THREE.Group` (or packed typed arrays via
`ultra-text/vanilla`).

- **0.064 ms E2 GPU pass / 1 draw call** (`0.084 ms` E1 for a 1,000-glyph paragraph; `0.066 ms` E2 / `0.090 ms` E1 for 200 HUD labels) — **1.91×** faster E1 (**2.63×** E2 GPU) than `troika` `BatchedText` on 200 HUD labels and **1.42×** faster E1 than `@pmndrs/glyph` MSDF on a paragraph on Apple M3 Max / Chrome 158 ([full benchmarks](#comparison-with-other-3d-web-text-libraries)).
- **Zero DOM reads per frame & `0.032 ms` width `reflow()`** (`1.83 ms` end-to-end): retained instanced GPU geometry with automatic DOM/resize/font observers and transactional async rebuilds.
- **Two GPU backends, four tree-shaken entries:** `0.42 MiB` single-channel SDF atlas (exact separable 2D Gustavson AA-EDT / tier-1 direct `textureLoad` tiled pass + SPD mipmaps + GPU colour bleed + demand pool, with multi-worker narrow-LUT CPU fallback verified on WebGL2) or `0.18 MiB` analytic **Slug** / **Windfoil** quadratic curves for infinite zoom (`textBackend: 'auto'` switches between Slug and SDF on WebGPU and falls back to SDF on WebGL2) — **51.3 kB** min+gzip (**45.8 kB** brotli; **36.2 kB** brotli / **40.4 kB** min+gzip Three-free `ultra-text/vanilla`).
- **Browser-matched ink & TSL shaders:** `tone` matches browser ink weight; compose custom TSL
  `fill`/`vertex` hooks, `motion`, soft-blurred or CSS-captured `outline`/`dropShadow` (`blur`,
  `'css'`), solid CSS decorations, inline SVG, and native colour emoji.
- **Built for the AI era:** coding agents already master HTML & CSS—ship the progressive
  [Agent Skill](https://ultra-text.makio.io/skills) (`SKILL.md` + stack references in git and npm)
  so they get WebGPU 3D text right on the first try.

## Install

```sh
# Coding agents (Claude Code, Cursor, Codex, Antigravity, Windsurf):
npx skills add Makio64/ultra-text

# Three.js WebGPU / R3F / TresJS:
npm install ultra-text three@0.187
npm install --save-dev @types/three@0.187

# Three-free engines (Mini3, custom WebGPU):
npm install ultra-text
```

**Requirements & budgets:**

- ESM only (`require()` unsupported), Canvas 2D, font-loading APIs, `Range`, and
  `ResizeObserver`/`MutationObserver` (unless `observe: false`).
- Three.js r187 (`>=0.187.0 <0.188.0`) with `WebGPURenderer` (classic `WebGLRenderer` is
  unsupported). Three-free engines use `ultra-text/vanilla` or `ultra-text/slug-vanilla` (`three`
  optional).
- `atlasMode: 'auto'` falls back to CPU EDT on WebGL2 or unsupported GPU limits (verified across
  Chromium, Firefox, and Safari/WebKit); `textBackend: 'auto'` selects hybrid Slug + SDF on WebGPU
  and falls back to `'sdf'` on WebGL2, while explicit `windfoil`/`slug` require WebGPU unless
  `fallback: 'sdf'` is set.
- `@chenglou/pretext` (`^1.0.0`) is the only runtime dependency, loaded dynamically (~38 kB
  min+brotli) only when `layoutEngine: 'pretext'` is requested.
- Enforced `size-limit` IIFE budget: **57.6 kB** min+brotli (limit 60.5 kB, excluding Three.js and
  lazy chunks), plus **4.8 kB** CPU fallback (limit 5.1 kB), **2.9 kB** CPU worker asset (limit
  3.1 kB), **0.7 kB** CSS text effects (limit 1 kB), and **8.3 kB** outline trace worker (limit
  8.9 kB).

> [!NOTE]
> The SDF atlas is single-channel (not MSDF). Analytic backends (`slug`, experimental `windfoil`)
> require WebGPU unless `fallback: 'sdf'` is set. See [Limitations](#limitations).

## Quick start

Mark only the DOM content that should cross into Three.js:

```html
<article id="profile" data-text-rect data-text-receive-shadow>
  <p data-text-block>Runtime type, laid out by the browser.</p>

  <div class="tag" data-text-rect>
    <span data-text-block data-text-depth="4">WebGPU + TSL</span>
  </div>

  <button data-text-ignore>HTML-only action</button>
</article>
```

With an initialized `WebGPURenderer` and an existing scene:

```ts
import { DomText } from 'ultra-text'
// Note: DomSdf is also exported as an alias.

const source = document.querySelector<HTMLElement>('#profile')
if (!source) throw new Error('Missing #profile')

// Capture only after webfonts can affect the measured layout.
await document.fonts.ready

const domText = await DomText.create(renderer, source, {
  quality: 'high',
})

scene.add(domText)

// Later:
scene.remove(domText)
domText.dispose()
```

The source must stay connected and have a non-zero layout box while it is captured.

## String text with CSS

Use `Text` to create a Three.js group directly from a string. Pass the initialized renderer
and ordinary CSS properties (with `await Text.create(...)` or `new Text(...)`):

```ts
import { Text } from 'ultra-text'

const text = await Text.create('Hello, WebGPU!', {
  renderer,
  css: {
    fontFamily: 'Arial, sans-serif',
    fontSize: 48,
    color: '#ffcc00',
    width: 320,
  },
  cssClass: 'headline',
})
scene.add(text)

// Later:
scene.remove(text)
text.dispose()
```

`css` accepts a camelCase/kebab-case style object or CSS string (numeric lengths default to `px`;
unitless properties like `lineHeight`/`opacity` stay numeric; custom properties like `'--accent'`
and strings like `'2rem'` work). `cssClass` takes a string, array, or conditional map for
compiled stylesheet / Sass / SCSS classes.

`Text` mounts a visually clipped hidden source on `document.body` (or `parent`) with literal text
content and shares all `DomText` options and [limitations](#limitations). Pass `tone: { backdrop }`
so light text weights correctly against your scene; see [Matching the browser](#matching-the-browser).

```ts
text.text = 'Updated text'
text.setCss({ fontSize: 36, color: 'tomato' }) // replaces inline CSS
text.setClass(['headline', 'compact']) // replaces classes
await text.rebuild() // required only with observe: false or external stylesheet edits
```

Default observers auto-rebuild on text, inline style, or class changes. Call `dispose()` to clean
up GPU resources, observers, and the owned DOM node. Types `TextOptions`, `TextCss`, and
`TextClass` are exported at the root.

## TresJS, React Three Fiber, Mini3, and Vanilla JS

Copy a starter once, then use declarative `<UltraText css={...}>Hello WebGPU</UltraText>` or live
HTML capture `<UltraText source={source} />` (React/Vue), or `UltraText.createText(...)` /
`UltraText.create(...)` (Mini3):

- [TresJS guide](https://ultra-text.makio.io/docs-tres) — TresJS 5.12.0 · Vue 3.5.46
- [React Three Fiber guide](https://ultra-text.makio.io/docs-r3f) — R3F 9.8.2 · React 19.3.1 (plus R3F 10 alpha)
- [Mini3 & Vanilla JS guide](https://ultra-text.makio.io/docs-mini3) — Mini3 0.1.0-alpha.0 · `ultra-text/vanilla`
- [Agent skills](https://ultra-text.makio.io/skills) — `npx skills add Makio64/ultra-text` (`skills/ultra-text/` in git and npm)

Starters are MIT copyable source, not framework subpaths. Keep one Three.js copy in the peer range,
or zero Three.js with `ultra-text/vanilla`; see
[agent instructions](https://ultra-text.makio.io/integrations/AGENTS.md).

```tsx
// React Three Fiber (after copying UltraText.tsx)
<UltraTextCanvas>
  <UltraText css={{ fontSize: 48, color: '#ffffff', width: 400, textAlign: 'center' }}>
    Hello WebGPU
  </UltraText>
  <UltraText source={sourceElement} />
</UltraTextCanvas>
```

```vue
<!-- TresJS / Vue 3 (after copying UltraText.vue & UltraTextCanvas.vue) -->
<UltraTextCanvas>
  <UltraText text="Hello WebGPU" :css="{ fontSize: 48, color: '#ffffff' }" />
  <UltraText :source="sourceElement" />
</UltraTextCanvas>
```

```ts
// Mini3 (after copying mini3/UltraText.ts)
const text = await UltraText.createText(renderer, 'Hello WebGPU', {
  css: { fontSize: 48, color: '#ffffff' },
})
scene.add(text)
```

### Migrating from `troika-three-text` / `@react-three/drei <Text>`

| `troika` / `drei <Text>`            | `ultra-text` equivalent                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------------------------ |
| `fontSize={0.48}`                   | `css={{ fontSize: 48 }}` (CSS px divided by `pixelsPerUnit`, `100` by default in starters) |
| `color="#ff5500"`                   | `css={{ color: '#ff5500' }}`                                                               |
| `maxWidth={4}`                      | `css={{ width: 400 }}` (add `reflowable: true` for fast width-only `reflow(width)`)        |
| `textAlign="center"`                | `css={{ textAlign: 'center' }}` (`'left' \| 'center' \| 'right' \| 'justify'`)             |
| `outlineWidth={0.02}`               | `outline: { width: 0.02 }` + `padding: 24` (local units, like `fontSize`: 2 CSS px)        |
| `outlineColor="#000"`               | `outline: { color: '#000', opacity: 1 }`                                                   |
| `outlineBlur`                       | `outline: { width: 0.02, blur: 0.01, color: '#000' }` + `padding: 24`                      |
| `anchorX="center" anchorY="middle"` | `center={true}` on framework starters, or `text.position.set(-w * ax, -h * ay, 0)`         |
| `onSync={fn}`                       | `await text.ready`, `await DomText.create(...)`, or `await text.rebuild()`                 |
| `font="/Inter.ttf"`                 | Browser CSS `@font-face` (`document.fonts.ready`), or `slug: { outlineProvider }`          |

### Engine-agnostic Vanilla JS (`ultra-text/vanilla`)

No Three.js dependency (**36.2 kB** brotli / **40.4 kB** min+gzip for `DomText + Text`):

```ts
import { DomText, type VanillaGpuDevice } from 'ultra-text/vanilla'

// TypeScript's own GPUDevice type is narrower than the library's structural one: cast once.
const domText = await DomText.create(source, gpuDevice as unknown as VanillaGpuDevice, {
  quality: 'high',
  reflowable: true,
  onChange(instance, reason) {
    // Upload instance.glyphs, instance.plainRects, instance.decorations
    // and bind instance.atlas.gpuTexture (or instance.atlas.data on CPU)
  },
})
```

Exports `DomText` (`DomSdf`, `VanillaDomText`), `Text` (`VanillaText`), `collectDomSnapshot`,
`reflowSnapshot`, `rasterizeGlyphAtlas`, `buildVanillaSdfAtlas` (`buildSdfAtlas`),
`buildVanillaGpuSdfAtlas`, `buildVanillaCpuSdfAtlas`, `packGlyphInstances`, `packRectInstances`,
`packDecorationInstances`, and `resolveDomTextTone`.

### Slug-only entries (`ultra-text/slug` and `ultra-text/slug-vanilla`)

Dedicated WebGPU curve entries with zero SDF/worker code and `0.18 MiB` paragraph VRAM:
`ultra-text/slug` (`45.1 kB` brotli / `51.1 kB` min+gzip) and Three-free `ultra-text/slug-vanilla` (`39.6 kB` brotli / `44.6 kB` min+gzip):

```ts
import { DomText, Text, createFontOutlineProvider } from 'ultra-text/slug'

// Zero-config: lazily traces loaded fonts via Canvas 2D in background workers
const traced = await DomText.create(renderer, source)

// Exact outlines from .ttf or .otf (CFF), plus optional decodeWoff2 hook for .woff2
const fontBytes = await fetch('/fonts/Inter-Regular.otf').then((r) => r.arrayBuffer())
const exact = await Text.create('Infinite zoom, zero SDF atlas', {
  renderer,
  slug: { outlineProvider: createFontOutlineProvider(fontBytes) },
  css: { fontFamily: 'Inter', fontSize: 64, color: '#ffffff' },
})
```

`ultra-text/slug-vanilla` exports `DomText`/`Text` (`VanillaDomSlug`/`VanillaSlugText`),
`buildVanillaSlugAtlas`, `packSlugGlyphInstances`, `SLUG_WGSL`, and `createVanillaSlugPipeline`.
Note: Slug-only entries omit the SDF companion used on `ultra-text` for bitmap emoji and
`outline`/`dropShadow` underlays; supply vector emoji with `createSvgEmojiOutlineProvider` when
needed.

## Markup contract

| Attribute                  | Effect                                                                                    |
| -------------------------- | ----------------------------------------------------------------------------------------- |
| `data-text-block`          | Capture text in this element and its inline descendants. Nested blocks are captured once. |
| `data-text-rect`           | Capture the solid background colour, effective opacity, box, and uniform corner radius.   |
| `data-text-ignore`         | Exclude this element and all descendants.                                                 |
| `data-text-depth="n"`      | Set Z depth for this element; descendants inherit the nearest declared value.             |
| `data-text-receive-shadow` | Put this rectangle in the lit, shadow-receiving batch.                                    |

Custom `textSelector`, `rectSelector`, and `ignoreSelector` values replace the defaults. The
root background is captured by default, even when the root has no `data-text-rect`. The original
`data-sdf-*` names (`data-sdf-block`, `data-sdf-rect`, …) are still read, so markup written for
them keeps working.

The generated canvas/group is visual, not a semantic replacement. Keep the source HTML in the
accessibility tree and mark the canvas `aria-hidden="true"`. The source must be rendered with a
non-zero box during capture; with `observe: false`, it can become visually transparent after the
build without adding `aria-hidden`. Keep a separate semantic copy for any UI that cannot do that.

## Coordinates and lifecycle

Local `(0, 0)` sits at the root's bottom-left corner. X/Y divide CSS px by `pixelsPerUnit`; Z is
unscaled. `width` and `height` expose local bounds.

```ts
domSdf.setMotion({ enabled: true, mode: 'slide-up', speed: 0.8 })

await domSdf.rebuild() // Re-read DOM; reuse retained data when possible.
await domSdf.rebuild({ atlas: true }) // Force fresh SDF/Windfoil/Slug data.

console.table(domSdf.stats)
console.log(domSdf.width, domSdf.height, domSdf.atlasTexture)
```

- **Static-first materials**: `mode: 'none'` (and `createWindfoilShapes`) omits motion graphs from
  shaders. The first `setMotion()` to another mode compiles animated materials once; subsequent
  changes (`'none'` included) update uniforms only. Text and unlit rects never compile light/AO
  graphs; shadow-receiving rects stay lit.
- **Observers & atomic rebuilds**: root `ResizeObserver`, `MutationObserver`, and `document.fonts`
  coalesce updates (pass `observe: false` for manual `rebuild()`). Rebuilds hash snapshots directly,
  skip identical content after DOM read, abort superseded work, stage replacements safely, and swap
  only when ready (`onError` catches observer errors).
- **Idempotent `dispose()`**: cancels in-flight work, disconnects observers, and frees owned
  resources without touching renderer, scene, DOM, or `sharedAtlas`.

## Dynamic text and reflow

Reserve future glyphs for dynamic readouts so rebuilds never re-bake the atlas (`rebuild()` still
reuses retained data whenever the glyph set is a subset, or you can share one `sharedAtlas` across
instances — each falls back to a private atlas only on a missing glyph):

```ts
const domSdf = await DomSdf.create(renderer, source, {
  extraGlyphs: '0123456789.msKMB',
})

readout.textContent = `${ms.toFixed(1)} ms`
await domSdf.rebuild() // stats.atlasBuildMs === 0 while glyphs match
```

For fast width-only re-wrapping without reading the DOM, baking, or reallocating buffers:

```ts
const domSdf = await DomSdf.create(renderer, source, { reflowable: true })
domSdf.reflow(560)
```

`reflow()` preserves `text-align` and `text-align-last` (`left`, `center`, `right`, `justify`,
`start`/`end`), matches Chrome within 0.04 px (`0.06 px` justify) across 200–560 px tests, and
recomputes stagger in place (`0.032 ms` standalone CPU median at 1,000 glyphs / `0.236 ms` at
10,000 glyphs on Apple M3 Max, `2026-11-28`). It is a
block-flow pass: it skips `text-indent`, mixed line sizes, hyphenation, mixed bidi (RTL needs
`rtlReflow: true`, CJK `cjkLineBreaking: true`), floats, and rect geometry; call `rebuild()` when
CSS changes.

Both SDF (`DomSdf`/`DomText`) and analytic (`slug`/`windfoil`) instances patch new unseen glyphs
in-place after their first miss:

- On the first miss, SDF atlases allocate headroom (`1.5–2.6×` on small texts) and append new text
  glyphs into free rows (`6.7 ms` vs `9.0 ms` GPU, `2.9 ms` vs `11.0 ms` CPU on 188 glyphs in
  Chrome 156); full rebuilds occur on new fonts, colour/SVG glyphs, overflow (`rebuild({ atlas: true })`),
  or `ultra-text/vanilla`.
- Analytic instances allocate tight cold buffers (`0.18 MiB` TTF paragraph) and add headroom on the
  first miss, keeping unseen-glyph Slug rebuilds at `3.40 ms` (TTF, `1.01 ms` ready) and `4.86 ms`
  (traced, `2.14 ms` ready) in `2026-12-02` `vs-ecosystem`.

## Layout engines

- `range` (default): synchronous DOM `Range` capture for exact CSS placement and wrapping.
- `pretext`: async dynamic `@chenglou/pretext` Canvas pass (faster DOM read, models
  `white-space: normal`; prefer `range` for `<br>`, bidi, floats, indent, vertical text, or exact CSS).

```ts
import { collectDomSnapshot } from 'ultra-text'

const exact = collectDomSnapshot(source)
const fast = await collectDomSnapshot(source, { layoutEngine: 'pretext' })
```

Both engines record browser baseline rounding (`baselineOffset` from rounded descent) and reuse
metrics/scratch caches within a capture.

### Optional language support

For joined scripts, ligatures, combining marks, and mixed bidi, opt into lazy `textShaping: 'browser'`:

```ts
const text = await DomText.create(renderer, source, {
  textShaping: 'browser',
})
```

Uses Range layout + SDF (Windfoil requires `fallback: 'sdf'`) with no bundled shaper or fonts; wide runs use atlas tiles. Emoji sequences stay whole on both layout engines; SDF emoji keep browser colours (`colorGlyphs: 'none'` for silhouettes). Vertical writing and arbitrary OpenType features are unsupported; resize via `rebuild()`, not `reflow()`.

Opt-in booleans (all default `false`): `cjkLineBreaking`, `rtlReflow`, and `adaptiveBakeSize` (shrinks SDF bake size on overflow instead of rejecting). Legacy `reshape(text)` cannot be combined with browser shaping.

## Matching the browser

Because browsers blend glyph coverage on sRGB values while 3D scenes blend in linear light, `tone` (on by default across all backends) adjusts coverage arithmetically in shader with zero extra texture reads or draws:

```ts
const label = await DomText.create(renderer, source, { tone: { backdrop: '#101418' } })
const exact = await DomText.create(renderer, source, { tone: false }) // exact font outline coverage
```

| `tone` field | Default  | Meaning                                                            |
| ------------ | -------- | ------------------------------------------------------------------ |
| `backdrop`   | `'auto'` | Background colour behind text (hex, name, comma `rgb()`/`hsl()`).  |
| `model`      | `'auto'` | Platform rasterizer model: `'outline'`, `'macos'`, or `'windows'`. |
| `strength`   | `1`      | Weight scaling `0..1` (does not scale `'macos'` outline dilation). |

- **`model` resolution**: macOS default smoothing → `'macos'` (CoreGraphics weight + min(0.0058 em, 0.30 px) sideways / 2× upwards below 256 device px/em); macOS `antialiased`/`none` or `geometricPrecision`, Linux, Android, iOS → `'outline'`; Windows → `'windows'` (Skia contrast table).
- **`backdrop` resolution**: uses captured rects / opaque ancestor background; falls back to black-on-white defaults on transparent canvas overlays, `Text`, or `SdfTextMaterial` unless `tone.backdrop` is set. Translucent ink weights as browser-blended; colour glyphs, SVG paints, outlines, and shadows keep exact coverage. SDF text bakes the font outline (`threshold: 0.5`, `stemDarkening: 0`) so weight comes from `tone` alone.

### Pixel snapping

`pixelSnap: true` (default `false`) aligns captured lines to whole device pixel rows and glyph origins to quarter pixels below 162 device px/em for flat 1:1 DOM overlays (`reflow()` re-snaps; recapture if moved sub-pixel).

### Multisampled targets

Windfoil automatically pads glyph quads on 4× MSAA targets to keep edge sample coverage (+30% fragments at 8 px/em, +4.5% at 64 px/em on Noto Sans).

### Measured limits

Measured 2026-10-08 in headless Chromium 153 on macOS 15 (Apple M3 Max) vs Chrome screenshots (mean 8-bit sRGB edge diff, lower is closer; ink ratio vs Chrome):

| Text, default options                | `geometricPrecision`, 1× / 2× | Default smoothing, 1× / 2× | Ink       |
| ------------------------------------ | ----------------------------- | -------------------------- | --------- |
| SDF, 9–24 CSS px                     | 15.5 / 13.7                   | 16.9 / 14.0                | 0.95–1.06 |
| Windfoil, under 162 device px per em | 12.3 / 12.6                   | 11.2 / 11.3                | 0.98–1.02 |
| Windfoil, 162–255 device px per em   | 47.6 / 49.0                   | 16.0 / 16.9                | 0.95–1.01 |
| Windfoil, from 256 device px per em  | 17.7 / 16.7                   | 17.7 / 16.7                | 1.00      |

(`tone: false` scored 44–47 vs 14–16 at 64–128 px; `pixelSnap` dropped 13–24 px sub-pixel overlays from 29–36 to 8–20.)

- Only Chrome/macOS was measured (Windows/Linux/Android follow Chromium/Skia source; Safari/Firefox unmeasured).
- 162–255 device px/em triggers macOS smoothing even under `geometricPrecision` (`tone: { model: 'macos' }` overrides).
- Chrome hints glyph heights below ~18 device px (`9–17 px`); ultra-text always uses true outline proportions.
- One backdrop serves the whole capture; split regions over distinct backgrounds. `'macos'` CPU-atlas dilation is approximate and clips below ~10 device px/em at default padding.

## Options

Every option is optional. `DomSdf.options` contains the frozen values supplied by the caller,
not a copy with defaults filled in.

<details>
<summary><strong>All <code>DomSdf</code> options and defaults</strong></summary>

| Option                  | Default              | Description                                                                                                                                                                                                                                                                                                                               |
| ----------------------- | -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `layoutEngine`          | `'range'`            | Browser Range layout or Canvas/Pretext layout.                                                                                                                                                                                                                                                                                            |
| `textShaping`           | `'none'`             | Opt-in `'browser'` shaping of retained text runs; see [language support](#optional-language-support).                                                                                                                                                                                                                                     |
| `textBackend`           | `'sdf'`              | Retained SDF coverage, WebGPU-only `'windfoil'` / `'slug'`, or `'auto'` (hybrid Slug + SDF on WebGPU, SDF fallback on WebGL2).                                                                                                                                                                                                            |
| `svg`                   | `false`              | Capture SVG paths/layers using Range; object options select policy, budget, bitmap rendering and images.                                                                                                                                                                                                                                  |
| `windfoil`              | —                    | Optional outline provider (without one, glyphs are traced from the browser's own rendering and `fallback` defaults to `'sdf-glyphs'`), `'error'`, `'sdf'` or `'sdf-glyphs'` fallback, band tuning and the `sdfBelowPx` size switch for Windfoil.                                                                                          |
| `slug`                  | —                    | Optional outline provider (traced glyphs without one), fallback, band tuning and the `sdfBelowPx` size switch for Slug (or falls back to `windfoil` options when omitted).                                                                                                                                                                |
| `textSelector`          | `[data-text-block]`  | Selector for text capture blocks; the default also matches `data-sdf-block`.                                                                                                                                                                                                                                                              |
| `rectSelector`          | `[data-text-rect]`   | Selector for captured background rectangles; the default also matches `data-sdf-rect`.                                                                                                                                                                                                                                                    |
| `ignoreSelector`        | `[data-text-ignore]` | Selector for excluded subtrees; the default also matches `data-sdf-ignore`.                                                                                                                                                                                                                                                               |
| `includeRootBackground` | `true`               | Capture the root's visible solid background.                                                                                                                                                                                                                                                                                              |
| `colorGlyphs`           | `'emoji'`            | Keep browser colours for emoji; `'all'` tests every glyph for colour-font ink; `'none'` keeps monochrome silhouettes. SDF only.                                                                                                                                                                                                           |
| `extraGlyphs`           | —                    | Characters or whole emoji sequences to reserve for every captured font style. A text glyph the atlas lacks is drawn into it in place when it fits (see [Dynamic text and reflow](#dynamic-text-and-reflow)); otherwise it forces a full atlas rebuild — a main-thread stall that can reach hundreds of milliseconds at large atlas sizes. |
| `sharedAtlas`           | —                    | Caller-owned SDF atlas. Used as-is when it already contains every captured glyph, and not disposed by `DomSdf`. A missing glyph builds a private atlas for that instance. Ignored by Windfoil.                                                                                                                                            |
| `pixelsPerUnit`         | `1`                  | Divide captured X/Y values by this positive scale.                                                                                                                                                                                                                                                                                        |
| `pixelSnap`             | `false`              | Put lines and glyph origins on the pixels the browser paints them on, for flat 1:1 overlays; see [Matching the browser](#matching-the-browser).                                                                                                                                                                                           |
| `textDepth`             | `1`                  | Default text Z.                                                                                                                                                                                                                                                                                                                           |
| `rectDepth`             | `0`                  | Default non-root rectangle Z.                                                                                                                                                                                                                                                                                                             |
| `panelDepth`            | `-1`                 | Default root rectangle Z.                                                                                                                                                                                                                                                                                                                 |
| `bakeSize`              | `96`                 | Canvas font raster size; minimum `16`.                                                                                                                                                                                                                                                                                                    |
| `adaptiveBakeSize`      | `false`              | Retry overflowing SDF atlases at a smaller bake size, down to 16px. Fitting atlases keep their requested resolution.                                                                                                                                                                                                                      |
| `padding`               | `12`                 | Glyph slot padding and SDF pixel range; minimum `2`.                                                                                                                                                                                                                                                                                      |
| `maxAtlasSize`          | `2048`               | Maximum atlas dimension; overflow rejects instead of dropping glyphs. Text, monochrome SVG shapes and colour glyphs pack in rows of their own.                                                                                                                                                                                            |
| `atlasMode`             | `'auto'`             | `'gpu'`, `'cpu'`, or GPU-first `'auto'`.                                                                                                                                                                                                                                                                                                  |
| `cpuWorker`             | `true`               | Run CPU encoding in a cancellable Worker when available; `false` uses the main thread.                                                                                                                                                                                                                                                    |
| `fill`                  | —                    | TSL callback returning a linear RGBA fill inside each letter; works with every text backend and `createWindfoilShapes`.                                                                                                                                                                                                                   |
| `vertex`                | —                    | TSL callback returning a local `vec3` corner position for glyphs and text decorations; works with every text backend and `createWindfoilShapes`.                                                                                                                                                                                          |
| `tone`                  | on                   | Text ink at the weight the browser gives it, on every backend: `{ strength, backdrop, model }`, or `false` for exact coverage; see [Matching the browser](#matching-the-browser).                                                                                                                                                         |
| `outline`               | —                    | Optional outline with local-unit `width`, `blur`, `color`, and `opacity`, or `'css'` to auto-capture CSS `-webkit-text-stroke`, drawn from an SDF on every text backend.                                                                                                                                                                  |
| `dropShadow`            | —                    | Optional drop shadow with local-unit `offsetX`/`offsetY`, `blur`, `color`, and `opacity`, or `'css'` to auto-capture CSS `text-shadow`, drawn from an SDF on every text backend.                                                                                                                                                          |
| `threshold`             | `0.5`                | Sampled SDF edge threshold: the baked outline. Left unset, colour glyphs keep `0.515`, which hides the faint shading around some emoji. Text weight comes from `tone`.                                                                                                                                                                    |
| `shadowCutoff`          | `0.5`                | Coverage needed for a glyph to contribute to the shadow silhouette.                                                                                                                                                                                                                                                                       |
| `shadowFloor`           | `0.24`               | Brightness of a fully shadowed captured rectangle, from `0` to `1`.                                                                                                                                                                                                                                                                       |
| `quality`               | `'standard'`         | `'high'` adds four-tap sampling, mipmaps, and up to 4× anisotropy, for minified or steeply angled SDF text.                                                                                                                                                                                                                               |
| `stemDarkening`         | `0`                  | Extra weight in screen pixels for SDF glyphs under 16 device pixels per em, added on top of `tone`.                                                                                                                                                                                                                                       |
| `castShadow`            | `true`               | Whether the glyph mesh casts into shadow maps; `false` skips one text draw per shadow-casting light.                                                                                                                                                                                                                                      |
| `side`                  | `FrontSide`          | Face culling for the generated glyph planes; use Three's `DoubleSide` for flipping text.                                                                                                                                                                                                                                                  |
| `motion.enabled`        | `true`               | Enable TSL motion.                                                                                                                                                                                                                                                                                                                        |
| `motion.mode`           | `'slide-up'`         | `none`, `opacity`, `scale`, `offset`, four slide directions, or `all`.                                                                                                                                                                                                                                                                    |
| `motion.strength`       | `18`                 | Non-negative motion distance.                                                                                                                                                                                                                                                                                                             |
| `motion.speed`          | `1.35`               | Non-negative speed multiplier.                                                                                                                                                                                                                                                                                                            |
| `motion.stagger`        | `0.045`              | Non-negative per-glyph sequence offset.                                                                                                                                                                                                                                                                                                   |
| `reflowable`            | `false`              | Retain the capture so `reflow(width)` can wrap without the DOM.                                                                                                                                                                                                                                                                           |
| `cjkLineBreaking`       | `false`              | Add CJK reflow breaks without artificial spaces, including across inline elements.                                                                                                                                                                                                                                                        |
| `rtlReflow`             | `false`              | Capture CSS direction and glyph widths for RTL word reflow; Range engine only.                                                                                                                                                                                                                                                            |
| `reshape`               | —                    | App-supplied text transformation; see [Optional language support](#optional-language-support) for Range constraints.                                                                                                                                                                                                                      |
| `selectable`            | `false`              | Add `.sdf-selectable` to the source; the app supplies overlay positioning and selection CSS.                                                                                                                                                                                                                                              |
| `observe`               | `true`               | Observe root resize, subtree mutation, and completed font loads.                                                                                                                                                                                                                                                                          |
| `signal`                | —                    | Abort initial and later builds.                                                                                                                                                                                                                                                                                                           |
| `onError`               | —                    | Handle observer-scheduled rebuild failures.                                                                                                                                                                                                                                                                                               |

</details>

`quality: 'standard'` matches 1:1 DOM text closest; `'high'` (4-tap sampling + mipmaps + anisotropy) steadies minified/oblique SDF text. Raise `bakeSize` and `padding` together for oversized/tilted display copy.

### Text effects, custom fills, and vertex hooks

`DomText.create()`, `Text`, `SdfTextMaterial`, and `createWindfoilShapes` accept TSL `fill` and `vertex` hooks (`outline` and `dropShadow` work on all text backends; they never execute per frame on CPU):

```ts
import { mix, sin, time, vec3, vec4 } from 'three/tsl'
import { DomText } from 'ultra-text'

const text = await DomText.create(renderer, source, {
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

- **`fill({ uv, position, color, colorWeight, glyphIndex })`** → linear RGBA `vec4`. Coverage, DOM opacity, clipping, motion, and shadow masking remain applied. Pass `tone: false` for textured/painted fills; on SDF, mix via `colorWeight` to keep emoji colours.
- **`vertex({ position, center, uv, glyphIndex, sequence, rect, clip })`** → displaced local `vec3`. Clipping runs pre-hook so Z waves do not get clipped; runs across beauty, shadow passes, decorations, and companions.
- **Outlines & drop shadows**: rendered from SDF on every backend (analytic backends add an SDF companion underlay batch in 2 draws: e.g. 45,840 B in 1 draw vs 551,824 B in 2 draws on 77 glyphs in Chrome 156 / M3 Max). Pass `blur` for soft-edged outlines/shadows (clamped inside `pxRange` with zero extra texture reads), or pass `outline: 'css'` / `dropShadow: 'css'` to auto-capture CSS `-webkit-text-stroke` and `text-shadow` lazily (`cssEffects` loads only when `'css'` is requested). Outlines cap below half `padding`; empty `outline` defaults to black `1` unit; empty `dropShadow` to black `0.5` opacity at `(2, -2)`.
- **Decorations**: solid CSS `underline`, `overline`, and `line-through` capture into an instanced batch that tracks `reflow()` and motion (wavy/dotted/double/skip-ink omitted). See the [text effects lab](https://ultra-text.makio.io/text-effects).

### Experimental Windfoil and Slug backends

Supply OpenType Y-up closed quadratic outlines (`outlineProvider`), or omit it to trace browser glyphs at 256 px/em (~0.006 em accuracy, sharded across up to 4 background module workers by default via `worker: true`; 64-glyph 256 px worker tracing runs in `9.475 ms` vs `13.14 ms` single-threaded `-27.9%`, keeping cold 1,000-glyph `U-slug-auto` main-thread time at `48.0 ms` / `69.4 ms` TTFF on Apple M3 Max):

```ts
import { DomText, type WindfoilOutlineProvider } from 'ultra-text'

// Hybrid Slug + SDF on WebGPU, automatic SDF fallback on WebGL2
const autoText = await DomText.create(renderer, source, { textBackend: 'auto' })

const outlineProvider: WindfoilOutlineProvider = (request, signal) =>
  myFontRegistry.resolveQuadraticOutline(request, signal)

const domText = await DomText.create(renderer, source, {
  textBackend: 'windfoil', // or 'slug'
  windfoil: { outlineProvider, fallback: 'sdf' },
})
```

`ultra-text/slug` and `ultra-text/slug-vanilla` export `parseFont` / `createFontOutlineProvider` (plus `parseTrueTypeFont` / `createTrueTypeOutlineProvider`) for uncompressed `.ttf` and `.otf` (CFF Type 2) buffers, an optional `decodeWoff2` hook on `FontOutlineProviderOptions` for `.woff2`, and `createTracedOutlineProvider`. Missing/colour outlines use whole-capture `fallback: 'sdf'` or per-glyph `'sdf-glyphs'` companion (companion paints above vectors). Lower `targetPiecesPerBand` trades more storage for less fragment work. Windfoil upstream advises assessing patent risk ([texel-org/windfoil](https://github.com/texel-org/windfoil), [Apache-2.0 notice](./THIRD_PARTY_NOTICES.md)).

#### Size switch: SDF while small (experimental)

```ts
const domText = await DomText.create(renderer, source, {
  textBackend: 'windfoil',
  windfoil: { outlineProvider, fallback: 'sdf-glyphs', sdfBelowPx: 96 },
})
```

Per-frame GPU size test switches glyphs below `sdfBelowPx` device px/em to the SDF companion (~1.1 MiB for printable ASCII, 1 extra draw; colour/layer glyphs always stay vector). Set near `bakeSize`; key `fill` on `position` or `glyphIndex` rather than `uv`.

### SVG shapes (experimental)

`svgToWindfoilOutlines` (and DOM-free `windfoilOutlineFromSvgPaths`) convert SVG paths/shapes/gradients into quadratic outlines for `createWindfoilShapes`:

```ts
import { svgToWindfoilOutlines, createWindfoilShapes } from 'ultra-text'

const converted = svgToWindfoilOutlines(
  '<svg viewBox="0 0 24 24"><path d="M12 2L22 22H2Z"/></svg>',
  { onWarning: (warning) => console.warn(warning.code, warning.message) },
)
const shapes = await createWindfoilShapes(renderer, { triangle: converted.outline }, [
  { shape: 'triangle', x: 20, y: 20, size: 64, color: '#fc0' },
])
scene.add(shapes)
shapes.setInstances([{ shape: 'triangle', x: 40, y: 20, size: 96 }])
// shapes.dispose()
```

Identical outline containers share GPU buffers across calls; `compositing: 'shader'` builds an adaptive quadtree layer index (up to 1024 layers/artwork in 1 quad: 1.5–2.2× less GPU time on the 304-layer tiger from 256–16384 px than the old 16×16 grid, 2.02 vs 4.24 ms at max size on M3 Max, at the cost of +80 ms CPU index build / +80–160 ms cold shader compile vs per-layer `'layers'` quads).

### Inline SVG

`svg: true` (or `{ render: 'bitmap', images: true, unsupported: 'error', maxPathData }`) captures inline SVGs alongside text (requires Range layout; SVG text/filters/masks/arbitrary clips are omitted).

### Colour layers and SVG emoji

`WindfoilGlyphOutline` supports up to 1024 solid, foreground, `linear`, `radial`, or `sweep` gradient layers with optional `clipBox`. Wrap your text provider with `createSvgEmojiOutlineProvider` (Twemoji hyphenated hex cache, app-owned SVG files) to draw vector emoji on analytic backends.

## Text backends and atlas modes

- **SDF (`textBackend: 'sdf'`, default)**: `DOM → layout snapshot → Canvas glyph mask → SDF atlas → instanced geometry + TSL materials`.
  - GPU bake (`atlasMode: 'gpu'` / `'auto'`): writes mask once, runs exact separable 2D Gustavson AA-EDT (`sepHorizPx12` / `sepVertPx12` for atlases `> 450k` texels; `16×16` shared-memory `sepVertStoreMain` up to `padding = 32`; tier-1 direct `textureLoad` single-pass `tiledStoreMain` for `<= 450k` texels at `padding <= 12`, saving `4–8 MiB` temp storage), generates single-pass `16×16` SPD compute mipmaps (`mipSpdMain`), applies GPU `rgba8unorm-srgb` color-band bleed (`COLOR_BLEED_WGSL`, `3.27 → 2.36 ms`), retains GPU pools on demand after the first reuse, and applies tight vertical ink-metric trimming. On Apple M3 Max / Chrome 158: **5.66 ms** GPU bake (`atlasBuildMs` in the `31.3 ms` cold `U-sdf` run; `0.164 ms` `1024×1024 px12` kernel), **`1.81 MiB`** (`1,849 KiB`) peak VRAM (**`0.42 MiB`** / `428 KiB` resident, `1968×192` atlas), `-6.8%..-22.2%` analytic contour RMSE at `px12` (`noto_latin` max byte delta vs CPU EDT `40 → 29`), and `quality: 'high'` cuts GPU cost `-37%..-44%` with `-5%..-35%` 8×8 RMSE vs Slug TTF. `sdfTrim` trims empty quad padding (~60% fewer fragments).
  - CPU bake (`atlasMode: 'cpu'` or automatic fallback): exact row-striped EDT across up to 6 warm background workers (`cpuWorker: true`), reusing active row-band scratch space and exact narrow-LUT encoding for `padding <= 2` (**2.98×** Latin / **4.78×** CJK), uploading the identical R8 `DataTexture` (`21.02 ms` `atlasBuildMs` / `48.0 ms` cold TTFF in `2026-11-28` `vs-ecosystem`).
  - Colour glyphs (`colorGlyphs: 'emoji'` / `'all'`) share an optional sRGB RGBA band (~80 KB/emoji at `bakeSize: 96`; Apple Color Emoji max strike is 160 px on macOS).
- **Analytic (`'slug'` / `'windfoil'`)**: monotone-split curve buffers (`0.19 MiB` TTF / `0.23 MiB` traced for 1,000 glyphs); no atlas texture unless `outline`, `dropShadow`, or `sdf-glyphs` creates an SDF companion.

Perf-sensitive HUDs should set `atlasMode: 'gpu'`, `maxAtlasSize: 1024`, `extraGlyphs`, `observe: false`, `castShadow: false`, and `motion: { enabled: false, mode: 'none' }`.

## Public API

Import from `ultra-text`, `ultra-text/slug`, `ultra-text/vanilla`, or `ultra-text/slug-vanilla` only; deep imports are unsupported.
[`src/index.ts`](https://github.com/Makio64/ultra-text/blob/main/src/index.ts)
defines the root boundary, and
[`src/types.ts`](https://github.com/Makio64/ultra-text/blob/main/src/types.ts)
defines public contracts.

| Export                        | Purpose                                                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `DomText`, `DomSdf`           | Retained capture, atlas, geometry, observers, motion, rebuilds, and disposal.                                      |
| `collectDomSnapshot`          | Capture typed DOM layout data; sync for plain Range; async for Pretext, browser shaping or SVG.                    |
| `rasterizeGlyphAtlas`         | Wait for fonts and create the packed transient Canvas 2D glyph mask.                                               |
| `buildSdfAtlas`               | Build a GPU or CPU SDF atlas from the raster mask.                                                                 |
| `SdfTextMaterial`             | Standalone TSL SDF text material; `motion: false` builds it static.                                                |
| `createGlyphGeometry`         | Build static instanced glyph geometry.                                                                             |
| `createBatchedGlyphGeometry`  | Build one instanced glyph geometry for many texts that share an atlas and a material, each with its own placement. |
| `updateBatchedGlyphPlacement` | Move one text of such a batch and upload only its glyph instances.                                                 |
| `refitBatchedGlyphBounds`     | Recompute a batch's bounds from every text's current placement.                                                    |
| `createRectGeometry`          | Build one instanced rectangle batch for a shadow-receiver state.                                                   |
| `createRectMaterial`          | Build the lit or unlit TSL rounded-rectangle material; `DoubleSide` draws in one pass.                             |
| `reflowSnapshot`              | Re-wrap a retained snapshot without reading the DOM.                                                               |

`DomText` (`DomSdf`) extends `THREE.Group` and exposes `width`, `height`, `stats`, `atlasTexture`, `setMotion()`, `reflow()`, `rebuild()`, and `dispose()`. Under pure Windfoil/Slug, `atlasTexture` and `atlasMode` are `null` (`textStorageBytes` reports curve/row storage). Callers own resources returned by lower-level helpers and types exported alongside `svgToWindfoilOutlines`, `windfoilOutlineFromSvgPaths`, `createWindfoilShapes`, and `createSvgEmojiOutlineProvider`.

`createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding?)` merges texts that share an atlas and a material into one instanced geometry, so the batch draws in a single call: pass one `BatchedGlyphPlacement` per snapshot, move texts later with `updateBatchedGlyphPlacement(geometry, index, placement)`, and tighten the bounds with `refitBatchedGlyphBounds(geometry)`. Each text's placement lives in a per-text storage buffer (`sdfGroupTransforms`) indexed by a per-instance `sdfGroupIndex` attribute that every text material applies where a geometry carries it and ignores otherwise. Text content changes need a new batch.

### Exported types

| Type                                            | Description                                                                                                                                                                         |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BatchedGlyphPlacement`                         | Where one text of a batched glyph geometry sits: position, optional quaternion, optional uniform scale.                                                                             |
| `BuildSdfAtlasOptions`                          | Options for `buildSdfAtlas`: mode, mipmaps, anisotropy, and an abort signal.                                                                                                        |
| `ColorGlyphMode`                                | Colour detection mode: `'emoji'`, `'all'`, or `'none'`.                                                                                                                             |
| `DomLayoutSnapshot`                             | One full typed capture: glyphs, rects, block metrics, atlas requests, size.                                                                                                         |
| `DomTextOptions`, `DomSdfOptions`               | Every option accepted by `DomText.create` and `collectDomSnapshot`.                                                                                                                 |
| `DomTextRebuildOptions`, `DomSdfRebuildOptions` | Options for `rebuild()`; `atlas: true` forces a fresh atlas.                                                                                                                        |
| `DomTextStats`, `DomSdfStats`                   | Timings and counts from the most recent build, exposed as `stats`.                                                                                                                  |
| `DomTextBackend`                                | Retained coverage name: `'sdf'`, `'windfoil'`, `'slug'`, or `'auto'`.                                                                                                               |
| `DomTextLayoutEngine`                           | Layout engine name: `'range'` or `'pretext'`.                                                                                                                                       |
| `FontStyleSnapshot`                             | One captured font style, keyed for atlas sharing across identical styles.                                                                                                           |
| `GlyphBreak`                                    | Where a line may break before a glyph: `'none'`, `'soft'`, or `'hard'`.                                                                                                             |
| `GlyphLayout`                                   | One placed glyph: origin, advance, clip, colour, stagger sequence, and depth.                                                                                                       |
| `GlyphRequest`                                  | One font-style/character or whole emoji-sequence pair the atlas must contain.                                                                                                       |
| `GlyphSlot`                                     | One baked slot: UV window, plane box, metrics, optional support box, and colour flag.                                                                                               |
| `RasterAtlas`                                   | Transient Canvas 2D mask and optional RGBA colour band consumed by `buildSdfAtlas`.                                                                                                 |
| `RasterColorBand`                               | Transient sRGB RGBA band bytes and atlas row bounds.                                                                                                                                |
| `RasterizeOptions`                              | Options for `rasterizeGlyphAtlas`: bake size, padding, atlas limit, signal, and `previousAtlas`, whose colour classifications a rebuild with the same bake size and padding reuses. |
| `RectLayout`                                    | One captured rectangle: box, colour, corner radius, depth, and shadow flag.                                                                                                         |
| `SdfAnimationMode`                              | The nine motion modes, from `'none'` through the slides to `'all'`.                                                                                                                 |
| `SdfAtlas`                                      | Retained SDF texture, optional colour layer, shape rows, glyph map, mode, disposal.                                                                                                 |
| `SdfAtlasMode`                                  | Atlas generator selection: `'auto'`, `'gpu'`, or `'cpu'`.                                                                                                                           |
| `SdfColorLayer`                                 | Owned sRGB companion texture and atlas row bounds.                                                                                                                                  |
| `SdfMotionOptions`                              | Motion controls: enabled, mode, strength, speed, and stagger.                                                                                                                       |
| `SdfOutlineOptions`                             | Outward outline `width`, `blur`, `color`, and `opacity`.                                                                                                                            |
| `SdfDropShadowOptions`                          | Drop-shadow `offsetX`, `offsetY`, `blur`, `color`, and `opacity`.                                                                                                                   |
| `SdfTextMaterialOptions`                        | Constructor options for the standalone `SdfTextMaterial`.                                                                                                                           |
| `SdfTextQuality`                                | Sampling quality: `'standard'` or `'high'`.                                                                                                                                         |
| `SlugOptions`                                   | Analytic Slug backend options (outline provider, fallback, SDF size switch, row-band tuning).                                                                                       |
| `TextBlockLayout`                               | Per-block wrap metrics that `reflowSnapshot` re-wraps from.                                                                                                                         |
| `TextDecorationLayout`                          | One solid decoration's line type, color, thickness, and local offset.                                                                                                               |
| `TextFill`                                      | Callback building a linear RGBA TSL graph for glyph interiors.                                                                                                                      |
| `TextFillContext`                               | Glyph UVs, local position, per-pixel colour, colour weight, and drawable index.                                                                                                     |
| `TextVertex`                                    | Callback building a local `vec3` TSL vertex position graph for glyph and decoration corners.                                                                                        |
| `TextVertexContext`                             | Corner position, centre, UV, drawable index, stagger sequence, rect, and clip box.                                                                                                  |
| `TextToneModel`                                 | Rasterizer a tone imitates: `'auto'`, `'outline'`, `'macos'`, or `'windows'`.                                                                                                       |
| `TextToneOptions`                               | Browser text weight: strength, backdrop colour, and model.                                                                                                                          |
| `WindfoilBoundingBox`                           | Font-unit `[xMin, yMin, xMax, yMax]` tuple.                                                                                                                                         |
| `WindfoilGlyphOutline`                          | Quadratic outline, font metrics, and bounding box returned by the provider.                                                                                                         |
| `WindfoilOutlineProvider`                       | App callback mapping a captured glyph request to its outline.                                                                                                                       |
| `WindfoilOptions`                               | Provider, whole-capture fallback, row-band tuning, and the SDF size switch.                                                                                                         |
| `WindfoilQuadratic`                             | One six-number quadratic Bézier tuple.                                                                                                                                              |

Additional SVG/vector contracts are exported as types:

- Capture: `DomSvgOptions`, `GlyphShape`, `GlyphShapePath`, `GlyphShapeStroke`.
- Conversion: `SvgToWindfoilOptions`, `WindfoilAffine`, `WindfoilEmBox`,
  `WindfoilShapePathLike`, `WindfoilSvgSource`, `WindfoilSvgPath`, `WindfoilSvgPaint`,
  `WindfoilSvgLayer`, `WindfoilSvgResult`, `WindfoilSvgWarning`, `WindfoilSvgWarningCode`.
- Shapes: `WindfoilShapeInstance`, `WindfoilShapes`, `WindfoilShapesOptions`,
  `WindfoilShapesStats`.
- Colour: `WindfoilOutlineLayer`, `WindfoilPaint`, `WindfoilForegroundPaint`,
  `WindfoilSolidPaint`, `WindfoilGradientBase`, `WindfoilGradientPaint`,
  `WindfoilLinearGradientPaint`, `WindfoilRadialGradientPaint`, `WindfoilSweepGradientPaint`,
  `WindfoilColorStop`, `WindfoilExtendMode`, `SvgEmojiOutlineProviderOptions`.

## Limitations

Selective visual reconstruction, not a general DOM renderer:

- Single-channel SDF (no true-MSDF corners); colour detail magnifies at `bakeSize` (interior alpha < 50% outside silhouette).
- Analytic `windfoil`/`slug` follow outline fidelity (~0.006 em when traced via Canvas 2D; background worker pool by default, ~1.2 ms/CJK glyph) with axis-aligned glyph-space AA boxes.
- Code-point glyphs by default (zero-width marks approximated; vertical writing unsupported). Full shaping/ligatures/bidi need opt-in `textShaping: 'browser'`.
- Keep interactive form controls (`<input>`, `<textarea>`, `<select>`, `contenteditable`) and selectable text (`selectable: true` CSS overlay) in native DOM.
- CSS strokes and shadows are opt-in (`outline: 'css'`, `dropShadow: 'css'`, from the element itself); CSS gradients, filters, blend modes, masks, borders, images on boxes, CSS transforms, `::first-letter`/`::first-line`, and ancestor non-block clips are omitted.
- Half-pixel line placement without `pixelSnap: true`; `tone` calibrated against Chrome on macOS only.

## Browser support

| Browser             | Status       | Notes                                                                                                                                                                                                                          |
| ------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Chrome / Edge 128+  | Tested       | Chromium WebGPU end-to-end suite (local and manual CI).                                                                                                                                                                        |
| Firefox 141+        | Tested       | Verified on Firefox 160 WebGPU (headed Playwright `firefox-webgpu`: SDF GPU atlas, Slug, Windfoil, `auto`, color emoji, reflow, disposal, plus demo/docs/gallery).                                                             |
| Safari 26+          | Tested       | Verified on Safari 27 / iOS 26.6 WebGPU (demo, gallery, docs 3D switch); WebGL2 + CPU SDF fallback verified on Safari 27.3 (`safaridriver`) and Playwright WebKit 26.6 on macOS 15.                                            |
| Non-WebGPU browsers | SDF verified | Playwright `chromium-webgl2-fallback` and `webkit-webgpu` (macOS 15) verify `WebGPURenderer` WebGL2 fallback with `atlasMode: 'auto'` CPU EDT and `textBackend: 'auto'` / `slug.fallback: 'sdf'` / `windfoil.fallback: 'sdf'`. |

Serve over HTTPS in production, await `renderer.init()`, guard SSR (`DomSdf.create()` is browser-only), and inspect the active backend.

## Comparison with other 3D web text libraries

`ultra-text` renders browser HTML/CSS and loaded fonts directly—zero offline bake or font-file fetch—in 1 draw call per subtree. Compared head-to-head on [the online benchmark summary](https://ultra-text.makio.io/docs#comparison) (`2026-12-02`, headless Chrome `158.0.8127.89`, Apple M3 Max / macOS `15.8.3`, `three` `0.188.0-dev.29c99f4`, Noto Sans Regular, `1,000`-glyph & `10,000`-glyph paragraphs, `200` HUD & `200` 3D moving labels, `3200×2400` RGBA8 sRGB, with the `three@0.187.0` package build verified on WebGPU Chrome with byte-identical VRAM): W1 cold (`C1` HTTP-cached font & `C2` preloaded, `n=10`), W2 updates (`n=30`), W3 relayout (`n=32`), W4 steady (`n=8` rounds), W5 GPU memory, and W6 zoom, plus scaling (`P-10k`, `L-3d`), steady re-run (`P-flat 0.083 / 0.064 ms`, `D-160 0.072 ms`), and payloads (`2026-12-02`). `three-mesh-ui` and drei `<Html>` were not measured.

Where it stands against the eight other libraries and three.js's own two routes, from the `2026-12-03` runs described below the table: `ultra-text` holds the least GPU memory. With SDF that is `0.42 MiB` for a 1,000-glyph paragraph, under every SDF and MSDF library (next: three-blocks `0.85 MiB`, glyph `1.44 MiB`, troika `2.04 MiB`), and `955 KiB` for 10,000 glyphs, under every library measured (next: three-blocks `1,321 KiB`); with Slug it is `0.18 MiB`, under glyph's Slug (`0.24 MiB`) and three-text (`0.46 MiB`). It downloads `46 kB` br with no font file, against `163–170 kB` for the pre-baked MSDF libraries, `258 kB` for troika and `767 kB` for glyph. On 200 flat labels it shares the lowest CPU per frame, `0.013 ms`, with three-blocks' `BatchedMSDFText` (troika's `BatchedText`: `0.133 ms`). Its first frame, `39.8 ms` `C1`, comes before those of the libraries that also read the font at run time (@foxglove/three-text `50.3 ms`, three-text `51.6 ms`, troika `70.0 ms`) and of glyph (`76.3 ms`) and three.js text shapes (`98.1 ms`). Two kinds of library get there sooner: canvas textures (`24.2–29.3 ms`), which blur when magnified, and the pre-baked MSDF libraries (`24.8–28.3 ms`), which skip the atlas build because their atlas is made before the page loads, for the characters baked into it. With 200 moving 3D labels drawn as one batched mesh (`createBatchedGlyphGeometry`; a later `--full` run that day, every steady round shared with other GPU work), `ultra-text` spends `0.029 ms` CPU per frame, just behind three-blocks' `BatchedMSDFText` (`0.027 ms`) and ahead of troika's `BatchedText` (`0.170 ms`), glyph (`0.253 ms`) and the routes that draw 200 objects (`0.397–0.457 ms`), and it holds the least GPU memory (`539 KiB`; next: three-blocks `969 KiB`). Its first frame there, `65.1 ms` `C2`, trails three-blocks (`27.5 ms`), troika (`37.2 ms`) and three-msdf-text-utils (`53.5 ms`). The same labels as 200 meshes cost `0.598 ms` per frame and `101.5 ms` to a first frame.

```text
GPU frame time · 1,000 glyphs (3200×2400, E2 GPU pass — lower is faster)
  ultra-text SDF               ███████████ 0.064 ms · 1 draw  (0.058 ms clear + 0.006 ms text; 0.084 ms E1)
  @pmndrs/glyph MSDF           ████████████ 0.076 ms · 2 draws (0.058 ms clear, 0.017 ms net; 0.120 ms E1)
  ultra-text Slug (vector)     ████████████████████ 0.123 ms · 1 draw  (0.058 ms clear + 0.065 ms net; 0.153 ms E1)
  troika Text (WebGL2)         ███████████████████████ 0.140 ms · 1 draw  (0.128 ms clear, 0.014 ms net; 0.156 ms E1)
  @pmndrs/glyph Slug (vector)  ████████████████████████ 0.146 ms · 2 draws (0.058 ms clear + 0.088 ms net; 0.212 ms E1)

200 HUD labels · CPU per frame (lower is faster)
  ultra-text SDF (1 capture)   █ 0.013 ms · 1 draw  (0.090 ms E1, 0.066 ms E2 GPU)
  troika BatchedText           ███████████████ 0.130 ms (10×) · 1 draw  (0.171 ms E1, 0.174 ms E2 GPU)
  @pmndrs/glyph MSDF ×200      ████████████████████████ 0.213 ms (16×) · 2 draws (0.216 ms E1, 0.081 ms E2 GPU)
  troika 200 Text (unbatched)  1.730 ms (132×) · 200 draws (1.733 ms E1, 0.144 ms E2 GPU)

First frame · 1,000 glyphs, cold load (C1, HTTP-cached font + init — lower is faster)
  ultra-text SDF               ██████████ 40.7 ms  (34.0 ms C2 preloaded)
  ultra-text Slug (TTF)        ███████████ 43.7 ms  (37.0 ms C2 preloaded)
  @pmndrs/glyph MSDF           ███████████████████ 75.6 ms  (52.0 ms C2 preloaded)
  @pmndrs/glyph Slug           █████████████████████ 84.2 ms  (58.6 ms C2 preloaded)
  troika                       ████████████████████████ 94.3 ms  (59.3 ms C2 preloaded)

Resize / re-wrap · 1,000 glyphs (480–720 px cycle — lower is faster)
  ultra-text reflow()          ██████████████ 1.83 ms  (0.16 ms ready; approx. greedy wrap)
  @pmndrs/glyph MSDF           ████████████████████ 2.59 ms  (0.67 ms ready)
  ultra-text CSS + rebuild()   █████████████████████ 2.69 ms  (0.96 ms ready)
  @pmndrs/glyph Slug           ███████████████████████ 2.86 ms  (0.67 ms ready)
  troika Text                  ████████████████████████ 3.04 ms  (1.31 ms ready)

Resident GPU memory · 1,000 glyphs (lower is leaner)
  ultra-text Slug (TTF)        ██ 0.18 MiB
  @pmndrs/glyph Slug (ASCII)   ███ 0.24 MiB
  ultra-text SDF (96 px R8)    █████ 0.42 MiB  (1.81 MiB transient startup GPU peak)
  @pmndrs/glyph MSDF (ASCII)   █████████████████ 1.44 MiB
  troika Text (slab + canvas)  ████████████████████████ 2.04 MiB

Bundle size · JS + Wasm, min + gzip (lower is smaller)
  ultra-text/vanilla           ██ 40.4 kB  (36.2 kB br; +0 B font on WOFF2 pages)
  troika Text                  ██ 42.2 kB  (36.6 kB br; +221.2 kB br latin.ttf)
  ultra-text/slug              ██ 51.1 kB  (45.1 kB br)
  ultra-text (DomText + Text)  ██ 51.3 kB  (45.8 kB br; +0 B font on WOFF2 pages)
  @pmndrs/glyph                ████████████████████████ 623.3 kB (122.3 kB JS + 501.0 kB Wasm; +.font.glb)
```

|                                      | `ultra-text` (SDF)                                                                                                | `ultra-text` (Slug)                                                                                       | `@pmndrs/glyph` 0.1.0                                                                                                                        | `troika-three-text` 0.53.1 (drei `<Text>`)                                                         |
| :----------------------------------- | :---------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| three.js renderer                    | `WebGPURenderer`; raw WebGPU through `ultra-text/vanilla`                                                         | `WebGPURenderer`; raw WebGPU through `ultra-text/slug-vanilla`                                            | `WebGPURenderer` (classic `WebGLRenderer` unsupported)                                                                                       | classic `WebGLRenderer` only (GLSL through `onBeforeCompile`)                                      |
| Fonts                                | whatever the page loaded (WOFF2, variable, system fonts, colour emoji); no bake step                              | runtime font outlines or zero-file Canvas 2D glyph trace; no offline bake step                            | a `.font.glb` from its CLI (Noto Sans ASCII, 132 glyphs: 3.1 s, 1.55 MB, 294.5 kB br dual / 272.8 kB br MSDF) or runtime bake; no WOFF/WOFF2 | a `.ttf`/`.otf`/`.woff` URL (`.woff2` throws); missing characters load from a CDN                  |
| Layout                               | the browser's own CSS layout (Range) or Pretext                                                                   | the browser's own CSS layout (Range) or Pretext                                                           | its own shaping and layout (HarfRust in Wasm)                                                                                                | its own layout in a worker                                                                         |
| First frame, 1k glyphs (C1 / C2) [1] | **40.7 ms** C1 / **34.0 ms** C2 GPU (`51.6 ms` C2 CPU)                                                            | 43.7 ms C1 / 37.0 ms C2 TTF (`71.5 ms` C2 traced)                                                         | 75.6 ms C1 / 52.0 ms C2 MSDF; 84.2 ms C1 / 58.6 ms C2 Slug                                                                                   | 94.3 ms C1 / 59.3 ms C2                                                                            |
| First frame, 10k glyphs (C2) [1]     | **41.5 ms** GPU (`59.3 ms` CPU)                                                                                   | 46.2 ms TTF (`80.9 ms` traced)                                                                            | 71.8 ms MSDF, 83.0 ms Slug                                                                                                                   | 77.0 ms                                                                                            |
| First frame, 200 HUD / 3D labels [1] | **44.0 ms** C1 / **39.9 ms** C2 HUD (1 capture); 94.6 ms C2 3D (200 meshes)                                       | 1 capture over all 200 (HUD)                                                                              | 103.2 ms C1 / 78.7 ms C2 HUD; 77.6 ms C2 3D                                                                                                  | 100.2 ms C1 / 66.6 ms C2 `BatchedText` (**63.6 ms** 3D); 100.8 ms C1 / 60.4 ms C2 200 `Text`       |
| Edit 10 letters already drawn [2]    | **2.63 ms** GPU (`0.88 ms` ready), 2.96 ms CPU                                                                    | 3.24 ms TTF (`0.88 ms` ready), 3.27 ms traced                                                             | 4.30 ms MSDF, 3.91 ms Slug                                                                                                                   | 3.51 ms                                                                                            |
| Edit adding a never-drawn letter [2] | 7.13 ms GPU (`1.49 ms` ready), 4.40 ms CPU, 2.93 ms with `extraGlyphs` (pre-reserved)                             | **3.40 ms** TTF (`1.01 ms` ready), 4.86 ms traced                                                         | 3.86 ms MSDF, 4.17 ms Slug (baked ahead)                                                                                                     | 5.41 ms                                                                                            |
| Edit 1 of 200 HUD labels [2]         | 3.46 ms (`1.31 ms` ready)                                                                                         | 1 capture per subtree                                                                                     | 3.88 ms                                                                                                                                      | **2.47 ms** (`BatchedText`), 4.42 ms (200 `Text`)                                                  |
| Width change, 1,000 glyphs [2]       | **1.83 ms** with `reflow()` (`0.16 ms` ready; 0.032 ms CPU only); 2.69 ms CSS + `rebuild()`                       | 2.90 ms traced, 3.34 ms TTF with CSS + `rebuild()`                                                        | 2.59 ms (MSDF), 2.86 ms (Slug)                                                                                                               | 3.04 ms                                                                                            |
| Frame, 1,000 glyphs / 160 px [3]     | **0.064 ms** / **0.075 ms** E2 GPU (`0.084` / `0.094 ms` E1; `0.013 ms` CPU)                                      | 0.123 ms / 0.122 ms E2 GPU (`0.153` / `0.140 ms` E1; `0.013 ms` CPU)                                      | 0.076 / 0.099 ms E2 GPU (`0.120` / `0.143 ms` E1 MSDF); 0.146 / 0.169 ms E2 (`0.212` / `0.227 ms` E1 Slug)                                   | 0.140 ms / 0.129 ms E2 (`0.156` / `0.147 ms` E1; `0.003 ms` CPU)                                   |
| Frame, 10,000 glyphs [3]             | **0.097 ms** E2 GPU (`0.117 ms` E1; `0.013 ms` CPU)                                                               | 0.416 ms E2 GPU (`0.518 ms` E1; `0.013 ms` CPU)                                                           | 0.162 ms E2 (`0.988 ms` E1, `0.984 ms` CPU MSDF); 0.503 ms E2 (`1.324 ms` E1, `1.320 ms` CPU Slug)                                           | 0.174 ms E2 (`0.202 ms` E1; `0.003 ms` CPU)                                                        |
| Frame, 200 HUD / 3D labels [3]       | **0.066 ms** E2 (`0.090 ms` E1, **0.013 ms** CPU HUD, 1 draw); **0.076 ms** E2 (`0.639 ms` E1, `0.499 ms` CPU 3D) | 1 draw per subtree                                                                                        | 0.081 ms E2 (`0.216 ms` E1, `0.213 ms` CPU HUD; `0.232 ms` E1, `0.229 ms` CPU 3D; 2 draws)                                                   | 0.144 ms E2 (`1.733 ms` E1, `1.730 ms` CPU, 200 `Text`); 0.174 ms E2 (`0.171 ms` E1 `BatchedText`) |
| Draw calls, paragraph / 200 HUD      | **1 / 1**                                                                                                         | **1 / 1**                                                                                                 | 2 / 2 (double-sided text in two passes)                                                                                                      | 1 / 200 (1 with `BatchedText`)                                                                     |
| GPU memory, 1k / 10k glyphs [4]      | **0.42 MiB** / 0.93 MiB (`1.81 MiB` GPU peak; `0.42 MiB` CPU peak)                                                | **0.18 MiB** / **0.73 MiB** TTF (`0.22 MiB` traced at 1k)                                                 | 1.44 / 2.87 MiB MSDF, 0.24 / 1.97 MiB Slug (ASCII bake)                                                                                      | 2.04 / 2.19 MiB (1.04 MiB 256-glyph RGBA slab & buffers + 1.00 MiB generator canvas at 1k)         |
| Zoom 10× / 100× [5]                  | sharp / soft SDF stems (`textBackend: 'windfoil'` also analytic)                                                  | **exact quadratic curves** at 100×                                                                        | MSDF keeps corners; Slug exact                                                                                                               | sharp / corners round                                                                              |
| Outline and drop shadow              | on every backend                                                                                                  | on every backend (SDF underlay)                                                                           | MSDF only                                                                                                                                    | outline with blur and offset, inner stroke                                                         |
| Colour emoji                         | **yes**, the browser's own                                                                                        | **yes**, SDF colour companion                                                                             | not yet (roadmap)                                                                                                                            | monochrome                                                                                         |
| JS + Wasm + font, min+gzip           | 51.3 kB `DomText + Text` (45.8 kB br; 68.2 kB full root; **40.4 kB** vanilla) + **0 B** font on WOFF2             | +16.8 kB lazy (+15.3 kB br; `ultra-text/slug`: 51.1 kB, 45.1 kB br; vanilla: **44.6 kB**, **39.6 kB** br) | 623.3 kB (122.3 kB JS + 501.0 kB Wasm; 494.6 kB br; 1,224.8 kB `runtime-bake`) + `.font.glb` (272.8 kB br `--msdf` / 294.5 kB br dual)       | 42.2 kB `Text` (36.6 kB br; 44.3 kB `BatchedText` + `preloadFont`) + 221.2 kB br `latin.ttf`       |

1. Cold authoring call → first frame GPU completion (`n = 10`). `C1` times the HTTP-cached font load + init + first frame (`U-sdf` `40.7 ms` vs `G-msdf` `75.6 ms` and `T-text` `94.3 ms`); `C2` preloads fonts beforehand (`U-sdf` `34.0 ms`: `6.28 ms` layout + `6.35 ms` GPU atlas + `12.9 ms` submit; `U-slug` `37.0 ms`: `6.30 / 5.16 / 16.1 ms`).
2. Mutation → GPU completion (`n = 30` edits, `n = 32` width changes). `U1` (`2.63 ms` `U-sdf`, `0.88 ms` ready) leads all engines; `U2` unseen Cyrillic (`U-sdf` `7.13 ms` e2e / `1.49 ms` ready, `U-extra` `2.93 ms`, `U-slug` `3.40 ms`). `reflow()` avoids DOM reads (`0.032 ms` standalone CPU median; `1.83 ms` end-to-end / `0.16 ms` ready vs `2.69 ms` CSS + `rebuild()`).
3. Whole `3200×2400` frame batches (`E1`, `n = 8`), `E2` GPU timestamps (`0.064 / 0.075 / 0.066 ms` on `P-flat` / `D-160` / `L-hud`), `E3` `ioreg`. Net text cost (`E2` net) over empty clear (`0.058 ms` WebGPU, `0.128 ms` WebGL2) on `P-flat`: `0.006 ms` (`ultra-text` SDF) vs `0.014 ms` (`troika`) and `0.017 ms` (`glyph` MSDF); on tilted `P-tilt` (`0.079 vs 0.139 ms` E2) and `D-160` (`0.075 vs 0.129 ms` E2), `troika`'s text-only GPU pass (`0.009 / 0.005 ms` net) is ~2× lower than `U-sdf` (`0.019 / 0.014 ms` net) while WebGPU clear keeps `ultra-text` whole frames faster. On `P-10k`, `U-sdf` (`0.117 ms` E1 / `0.013 ms` CPU) is `8.42×` faster E1 and `76.6×` lower CPU than `G-msdf` (`0.988 / 0.984 ms`). On `L-hud`, `troika` 200 `Text` is CPU-bound (`1.730 ms` CPU/frame, 200 draws) vs `0.013 ms` `U-lab-A`.
4. Post-renderer GPU allocations: `U-slug` `180 KiB` (`0.18 MiB`); `U-sdf` `428 KiB` (`0.42 MiB` resident, `1,849 KiB` / `1.81 MiB` W1 GPU peak, `428 KiB` CPU peak); `glyph` ASCII bake `1,473 KiB` (`1.44 MiB` MSDF) / `247 KiB` (`0.24 MiB` Slug); `troika` `2,084 KiB` (`2.04 MiB`: `2048×128` 256-glyph RGBA slab + buffers `1.04 MiB` + generator canvas `1.00 MiB`).
5. Verified on `shots/zoom-grid.png` (`"Rag Kerning quartz 0.5% Ж"` at 1×/10×/100× vs Chrome DOM).

Three.js's own routes, without a text library, measured on the same machine in a second run that day (where `U-sdf` reproduced at `40.1 ms` `C1`, `G-msdf` at `76.3 ms` and `T-text` at `83.8 ms`): **text shapes** (`FontLoader` + `ShapeGeometry`, 12 segments per curve, a Latin-only typeface JSON) take `99.8 ms` to a first frame, `3.66 MiB` of GPU memory, `0.189 ms` CPU per frame for 200 labels (200 draws) and `11.0 kB` br to download; a **canvas texture** (2D canvas text at the device pixel ratio on a plane) takes `25.3 ms` for one block but `146.5 ms` for 200 labels, `6.26 MiB` (plus `4.7 MiB` in the canvas itself), `0.235 ms` CPU per frame for 200 labels and `0.1 kB` br, and blurs once magnified. Arms `X-shape` and `C-canvas` in `benchmarks/vs-ecosystem`.

Six more three.js text libraries, measured on the same machine on `2026-12-03` (`U-sdf` reproduced at `39.8 ms` `C1`): **three-blocks** 1.0.0, **three-msdf-text-utils** 1.5.0 and **lettra** 0.3.0 draw MSDF text from an atlas baked ahead of time (one shared `msdf-bmfont-xml` bake of the same font, `159 kB` br of JSON and PNG). They hold `0.85`, `1.12` and `0.88 MiB` of GPU memory against `0.42 MiB` and download `166`, `170` and `163 kB` br against `46 kB`; with the atlas made before the page loads, their first frames skip the DOM read and the atlas build: `26.6`, `28.3` and `24.8 ms` `C1` against `39.8 ms`. three-blocks' `BatchedMSDFText` matches `ultra-text` on CPU per frame for 200 HUD labels (`0.013 ms`) and leads with 200 moving 3D labels (`23.9 ms` `C2` and `0.026 ms` CPU per frame in this run, against `91.0 ms` and `0.526 ms` for `U-lab-3d`'s 200 meshes; `ultra-text`'s batched geometry, measured later, comes to `65.1 ms` and `0.029 ms`, as above); lettra and three-msdf-text-utils spend `0.283` and `0.300 ms` per frame on 200 labels. **@foxglove/three-text** 0.6.1 (a run-time tiny-sdf atlas of the page font, and a shim on r187+) takes `50.3 ms`, `4.18 MiB`, `4.0 kB` br and `0.770 ms`; **three-text** 0.6.5 (vector Slug, HarfBuzz) `51.6 ms`, `0.46 MiB`, `371 kB` br and `0.697 ms`; **three-spritetext** 1.10.0 (a canvas texture per text, which blurs up close) `29.3 ms`, `25.80 MiB`, `2.6 kB` br and `0.193 ms`. Arms `TB-msdf`, `TB-batch`, `MU-msdf`, `LE-msdf`, `FG-sdf`, `TX-slug` and `SP-sprite` in `benchmarks/vs-ecosystem`, with each one's parity and fairness notes.

Payloads (`node benchmarks/vs-ecosystem/payload.js`, Vite 8, `es2022`, `NODE_ENV=production`, `three/*` external, `1 kB = 1,000 B`, run `2026-12-02`): `DomText + Text` `51.3 kB` gzip / `45.8 kB` brotli (`68.2 kB` gz / `60.1 kB` br full root), `ultra-text/vanilla` `40.4 kB` gzip / `36.2 kB` brotli, `ultra-text/slug` `51.1 kB` gzip / `45.1 kB` brotli, `ultra-text/slug-vanilla` `44.6 kB` gzip / `39.6 kB` brotli. Qualitative notes checked in [glyph](https://github.com/pmndrs/glyph) and [troika](https://github.com/protectwise/troika/tree/main/packages/troika-three-text). Reproduce: `pnpm build`, `cd benchmarks/vs-ecosystem && npm ci && node payload.js && node run.js --full`.

## Demo and documentation

- [Documentation](https://ultra-text.makio.io/docs), with the TresJS, React Three Fiber, and Mini3 guides linked [above](#tresjs-react-three-fiber-mini3-and-vanilla-js).
- [HTML/3D demo](https://ultra-text.makio.io/demo): live HTML beside its retained WebGPU copy, with colour emoji and SVG exhibits.
- [Gallery](https://ultra-text.makio.io/): a WebGPU exhibition built with the library.

This repository holds the library only; the demo and gallery sources are not part of it.

## Development

Node 22.23.2 (`.node-version`), pnpm 12.3.4, TypeScript 7 (`typescript` aliases TS 6 for eslint).

```sh
pnpm install --frozen-lockfile && pnpm test
```

| Command          | Purpose                                                           |
| ---------------- | ----------------------------------------------------------------- |
| `pnpm test`      | Run the Vitest unit suite in jsdom.                               |
| `pnpm typecheck` | Type-check browser and Node configs.                              |
| `pnpm lint`      | Run ESLint (`--max-warnings 0`).                                  |
| `pnpm build`     | Build ESM modules + `.d.ts` into `dist/`.                         |
| `pnpm check`     | Run formatting, lint, types, coverage, builds, size & package QA. |

The unit suite does not render; prefer local WebGPU hardware for rendering checks. See
[`CONTRIBUTING.md`](./CONTRIBUTING.md) and [`AGENTS.md`](./AGENTS.md).

## Built by Makio64 · Commercial support

Created and maintained by [David Ronai (Makio64)](https://makio.io)
([X](https://x.com/makio64) · [LinkedIn](https://www.linkedin.com/in/davidronai/)).

`ultra-text` is MIT-licensed and free for personal and commercial projects. Need a custom WebGPU
or Three.js interactive experience, graphics R&D, performance audit, or priority integration
support for your studio? Reach out via [makio.io](https://makio.io) or
[ultra-text.makio.io/connect](https://ultra-text.makio.io/connect).

## License

[MIT](./LICENSE) © David Ronai. Windfoil-derived preprocessing and shader portions are Apache-2.0,
and the Glyph-derived SDF effect composition and Slug-derived coverage evaluator keep their
upstream MIT notices; see [third-party notices](./THIRD_PARTY_NOTICES.md), which also lists the
licensed test fixtures.
