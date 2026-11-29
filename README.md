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

- **0.065 ms E2 GPU pass / 1 draw call** (`0.144 ms` E1 under shared desktop GPU for a 1,000-glyph
  paragraph; `0.083 ms` E2 [`0.067 ms` clean] / `0.220 ms` E1 for 200 HUD labels) — **1.36×** faster
  E1 (**3.39×** E2 GPU) than `troika` `BatchedText` and **1.44×** faster E1 than `@pmndrs/glyph` MSDF
  on Apple M3 Max / Chrome 158 ([full benchmarks](#comparison-with-other-3d-web-text-libraries)).
- **Zero DOM reads per frame & `0.032 ms` width `reflow()`** (`1.48 ms` end-to-end): retained
  instanced GPU geometry with automatic DOM/resize/font observers and transactional async rebuilds.
- **Two GPU backends, four tree-shaken entries:** `0.42 MiB` single-channel SDF atlas (exact separable
  2D Gustavson AA-EDT / tier-1 direct `textureLoad` tiled pass + SPD mipmaps + GPU colour bleed +
  demand pool, with multi-worker narrow-LUT CPU fallback verified on WebGL2) or `0.19 MiB` analytic
  **Slug** / **Windfoil** quadratic curves for infinite zoom (`textBackend: 'auto'` switches between
  Slug and SDF on WebGPU and falls back to SDF on WebGL2) — **49.6 kB** min+gzip (**44.3 kB**
  brotli; **38.8 kB** gzip / **34.7 kB** brotli Three-free `ultra-text/vanilla`).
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
- `atlasMode: 'auto'` falls back to CPU EDT on WebGL2 or unsupported GPU limits; `textBackend: 'auto'`
  selects hybrid Slug + SDF on WebGPU and falls back to `'sdf'` on WebGL2, while explicit
  `windfoil`/`slug` require WebGPU unless `fallback: 'sdf'` is set.
- `@chenglou/pretext` (`^1.0.0`) is the only runtime dependency, loaded dynamically (~38 kB
  min+brotli) only when `layoutEngine: 'pretext'` is requested.
- Enforced `size-limit` IIFE budget: **53.2 kB** min+brotli (limit 55.9 kB, excluding Three.js and
  lazy chunks), plus **4.8 kB** CPU fallback (limit 5.1 kB), **2.9 kB** CPU worker asset (limit
  3.1 kB), **0.7 kB** CSS text effects (limit 1 kB), and **8.5 kB** outline trace worker (limit
  8.9 kB).

> [!NOTE]
> The SDF atlas is single-channel (not MSDF). Analytic backends (`slug`, `windfoil`) are WebGPU-only
> and experimental. See [Limitations](#limitations).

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

No Three.js dependency (**34.7 kB** brotli / **38.8 kB** min+gzip for `DomText + Text`):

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

Dedicated WebGPU curve entries with zero SDF/worker code and `0.19 MiB` paragraph VRAM:
`ultra-text/slug` (**48.9 kB** gz / **43.1 kB** brotli) and Three-free `ultra-text/slug-vanilla`
(**42.9 kB** gz / **37.7 kB** brotli):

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
- Analytic instances allocate tight cold buffers (`0.19 MiB` TTF paragraph) and add headroom on the
  first miss, keeping unseen-glyph Slug rebuilds at `2.80 ms` (TTF, `1.20 ms` ready) and `3.66 ms`
  (traced, `2.06 ms` ready) in `2026-11-28` `vs-ecosystem`.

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

| Export                | Purpose                                                                                         |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| `DomText`, `DomSdf`   | Retained capture, atlas, geometry, observers, motion, rebuilds, and disposal.                   |
| `collectDomSnapshot`  | Capture typed DOM layout data; sync for plain Range; async for Pretext, browser shaping or SVG. |
| `rasterizeGlyphAtlas` | Wait for fonts and create the packed transient Canvas 2D glyph mask.                            |
| `buildSdfAtlas`       | Build a GPU or CPU SDF atlas from the raster mask.                                              |
| `SdfTextMaterial`     | Standalone TSL SDF text material; `motion: false` builds it static.                             |
| `createGlyphGeometry` | Build static instanced glyph geometry.                                                          |
| `createRectGeometry`  | Build one instanced rectangle batch for a shadow-receiver state.                                |
| `createRectMaterial`  | Build the lit or unlit TSL rounded-rectangle material; `DoubleSide` draws in one pass.          |
| `reflowSnapshot`      | Re-wrap a retained snapshot without reading the DOM.                                            |

`DomText` (`DomSdf`) extends `THREE.Group` and exposes `width`, `height`, `stats`, `atlasTexture`, `setMotion()`, `reflow()`, `rebuild()`, and `dispose()`. Under pure Windfoil/Slug, `atlasTexture` and `atlasMode` are `null` (`textStorageBytes` reports curve/row storage). Callers own resources returned by lower-level helpers and types exported alongside `svgToWindfoilOutlines`, `windfoilOutlineFromSvgPaths`, `createWindfoilShapes`, and `createSvgEmojiOutlineProvider`.

### Exported types

| Type                                            | Description                                                                                                                                                                         |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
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
- Analytic `windfoil`/`slug` follow outline fidelity (~0.006 em if traced on main thread; ~1.2 ms/CJK glyph) with axis-aligned glyph-space AA boxes.
- Code-point glyphs by default (zero-width marks approximated; vertical writing unsupported). Full shaping/ligatures/bidi need opt-in `textShaping: 'browser'`.
- Keep interactive form controls (`<input>`, `<textarea>`, `<select>`, `contenteditable`) and selectable text (`selectable: true` CSS overlay) in native DOM.
- CSS strokes, gradients, filters, blend modes, masks, borders, images on boxes, CSS transforms, `::first-letter`/`::first-line`, and ancestor non-block clips are omitted.
- Half-pixel line placement without `pixelSnap: true`; `tone` calibrated against Chrome on macOS only.

## Browser support

| Browser             | Status             | Notes                                                                                                                                                                |
| ------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chrome / Edge 128+  | Tested             | Chromium WebGPU end-to-end suite (local and manual CI).                                                                                                              |
| Safari 26+          | Expected, untested | Ships WebGPU by default; Playwright `webkit-webgpu` project configured (not run in default Chromium CI).                                                             |
| Firefox 141+        | Expected, untested | Ships WebGPU; Playwright `firefox-webgpu` project configured (not run in default Chromium CI).                                                                       |
| Non-WebGPU browsers | SDF verified       | Playwright `chromium-webgl2-fallback` verifies `WebGPURenderer` WebGL2 fallback with `atlasMode: 'auto'` CPU EDT and `textBackend: 'auto'` / `slug.fallback: 'sdf'`. |

Serve over HTTPS in production, await `renderer.init()`, guard SSR (`DomSdf.create()` is browser-only), and inspect the active backend.

## Comparison with other 3D web text libraries

`ultra-text` renders browser HTML/CSS and loaded fonts directly—zero offline bake or font-file fetch—in 1 draw call per subtree. Compared head-to-head on [the online benchmark summary](https://ultra-text.makio.io/docs#comparison) (`2026-11-28`, `1.0.4` final pass, headless Chrome `158.0.8127.88`, Apple M3 Max / macOS `15.8.3`, `three` `0.188.0-dev.29c99f4`, Noto Sans Regular, 1,000-glyph paragraph & 200 HUD labels, `3200×2400` RGBA8 sRGB, with the `three@0.187.0` package build verified on WebGPU Chrome with byte-identical VRAM): W1 cold (`n=10`), W2 updates (`n=30`), W3 relayout (`n=32`), W5 GPU memory, and W6 zoom come from the `2026-11-28` `--full` run; W4 steady (`n=8` rounds, hardware `E2` GPU pass timestamps matching uncontended baseline `0.065 / 0.071 / 0.067 ms` clean) comes from the `2026-11-28` `--phases steady` run, and payloads/`reflow()` CPU were run `2026-11-28`. `three-mesh-ui` and drei `<Html>` were not measured.

```text
Steady frame · 200 HUD labels (3200×2400, E1 ms/frame under shared desktop GPU — lower is faster)
  ultra-text SDF (1 capture)   ███ 0.220 ms · 1 draw  (0.083 ms E2 GPU / 0.067 ms clean)
  troika BatchedText           ████ 0.299 ms · 1 draw  (0.282 ms E2 GPU)
  @pmndrs/glyph MSDF ×200      ████ 0.318 ms · 2 draws (0.085 ms E2 GPU)
  troika 200 Text              ████████████████████████ 1.888 ms · 200 draws (0.152 ms E2 GPU)

Steady frame · 1,000-glyph paragraph (3200×2400, E1 ms/frame under shared desktop GPU — lower is faster)
  ultra-text SDF               ███████████████ 0.144 ms · 1 draw  (0.065 ms E2 GPU)
  troika Text (WebGL2)         ████████████████ 0.152 ms · 1 draw  (0.138 ms E2 GPU)
  @pmndrs/glyph MSDF           ███████████████████ 0.184 ms · 2 draws (0.076 ms E2 GPU)
  ultra-text Slug (vector)     ████████████████████ 0.193 ms · 1 draw  (0.124 ms E2 GPU)
  @pmndrs/glyph Slug (vector)  ████████████████████████ 0.231 ms · 2 draws (0.146 ms E2 GPU)

Width relayout · 1,000 glyphs (480–720 px cycle — lower is faster)
  ultra-text reflow()          ██████████████ 1.48 ms
  @pmndrs/glyph MSDF           ████████████████████ 2.07 ms
  troika Text                  ██████████████████████ 2.30 ms
  ultra-text CSS + rebuild()   ███████████████████████ 2.32 ms
  @pmndrs/glyph Slug           ████████████████████████ 2.46 ms

Resident GPU memory · 1,000-glyph paragraph (lower is leaner)
  ultra-text Slug (TTF)        ██ 0.19 MiB
  @pmndrs/glyph Slug (ASCII)   ███ 0.24 MiB
  ultra-text SDF (96 px R8)    █████ 0.42 MiB
  @pmndrs/glyph MSDF (ASCII)   █████████████████ 1.44 MiB
  troika Text (slab + canvas)  ████████████████████████ 2.04 MiB
```

|                                        | `ultra-text` 1.0.4 (SDF)                                                                                         | `ultra-text` 1.0.4 (Slug)                                                                                             | `@pmndrs/glyph` 0.1.0                                                                                                                                 | `troika-three-text` 0.53.1 (drei `<Text>`)                                         |
| :------------------------------------- | :--------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------- |
| three.js renderer                      | `WebGPURenderer`; raw WebGPU through `ultra-text/vanilla`                                                        | `WebGPURenderer`; raw WebGPU through `ultra-text/slug-vanilla`                                                        | `WebGPURenderer` (classic `WebGLRenderer` unsupported)                                                                                                | classic `WebGLRenderer` only (GLSL through `onBeforeCompile`)                      |
| Fonts                                  | whatever the page loaded (WOFF2, variable, system fonts, colour emoji); no bake step                             | runtime font outlines or zero-file Canvas 2D glyph trace; no offline bake step                                        | a `.font.glb` from its CLI (Noto Sans ASCII, 132 glyphs: 3.1 s, 1.55 MB, 295 kB brotli) or a runtime bake of TTF/OTF; no WOFF/WOFF2 or variable fonts | a `.ttf`/`.otf`/`.woff` URL (`.woff2` throws); missing characters load from a CDN  |
| Layout                                 | the browser's own CSS layout (Range) or Pretext                                                                  | the browser's own CSS layout (Range) or Pretext                                                                       | its own shaping and layout (HarfRust in Wasm)                                                                                                         | its own layout in a worker                                                         |
| First frame, 1,000-glyph paragraph [1] | 31.3 ms (GPU), 48.0 ms (CPU)                                                                                     | 34.5 ms (TTF), 69.4 ms (traced)                                                                                       | 48.3 ms (MSDF), 56.7 ms (Slug)                                                                                                                        | **23.2 ms**                                                                        |
| First frame, 200 labels [1]            | 37.0 ms (one capture)                                                                                            | one capture over all 200                                                                                              | 77.6 ms                                                                                                                                               | 39.2 ms (200 `Text`), **25.8 ms** (`BatchedText`)                                  |
| Edit 10 letters already drawn [2]      | 3.01 ms (GPU), **2.30 ms** (CPU)                                                                                 | 2.48 ms (TTF), 2.72 ms (traced)                                                                                       | 3.07 ms MSDF, 2.95 ms Slug                                                                                                                            | 2.94 ms                                                                            |
| Edit adding a never-drawn letter [2]   | 3.92 ms (GPU atlas), 3.13 ms (CPU atlas), **2.29 ms** with `extraGlyphs`                                         | 2.80 ms (TTF, `#ga` in-place), 3.66 ms (traced)                                                                       | 2.95 ms MSDF, 2.71 ms Slug (baked ahead)                                                                                                              | 3.57 ms                                                                            |
| Width change, 1,000 glyphs [2]         | **1.48 ms** with `reflow()` (0.032 ms CPU only); 2.32 ms with CSS + `rebuild()`                                  | 2.52 ms (TTF), 2.19 ms (traced) with CSS + `rebuild()`                                                                | 2.07 ms (MSDF), 2.46 ms (Slug)                                                                                                                        | 2.30 ms                                                                            |
| Frame, 1,000 glyphs / 160 px [3]       | **0.065 ms** / **0.071 ms** E2 GPU (`0.144 ms` / `0.184 ms` E1)                                                  | 0.124 ms / 0.109 ms E2 GPU (`0.193 ms` / `0.204 ms` E1)                                                               | 0.076 / 0.085 ms E2 GPU (`0.184 / 0.207 ms` E1 MSDF); 0.146 / 0.148 ms E2 (`0.231 / 0.245 ms` E1 Slug)                                                | 0.138 ms / 0.140 ms E2 (`0.152 ms` / `0.185 ms` E1)                                |
| Frame, 200 labels [3]                  | **0.083 ms** E2 GPU (`0.067 ms` clean / `0.220 ms` E1)                                                           | 1 draw per subtree                                                                                                    | 0.085 ms E2 (`0.318 ms` E1)                                                                                                                           | 0.152 ms E2 (`1.888 ms` E1, 200 `Text`), 0.282 ms E2 (`0.299 ms` E1 `BatchedText`) |
| Draw calls, paragraph / 200 labels     | **1 / 1**                                                                                                        | **1 / 1**                                                                                                             | 2 / 2 (double-sided text in two passes)                                                                                                               | 1 / 200 (1 with `BatchedText`)                                                     |
| GPU memory, paragraph [4]              | **0.42 MiB** (1.81 MiB GPU peak; 0.42 MiB CPU peak)                                                              | **0.19 MiB** TTF (0.23 MiB traced)                                                                                    | 1.44 MiB MSDF, 0.24 MiB Slug for ASCII bake                                                                                                           | 2.04 MiB (1.04 MiB 256-glyph RGBA slab & buffers + 1.00 MiB SDF generator canvas)  |
| Zoom 10× / 100× [5]                    | sharp / soft SDF stems (`textBackend: 'windfoil'` also analytic)                                                 | **exact quadratic curves** at 100×                                                                                    | MSDF keeps corners; Slug exact                                                                                                                        | sharp / corners round                                                              |
| Outline and drop shadow                | on every backend                                                                                                 | on every backend (SDF underlay)                                                                                       | MSDF only                                                                                                                                             | outline with blur and offset, inner stroke                                         |
| Colour emoji                           | **yes**, the browser's own                                                                                       | **yes**, SDF colour companion                                                                                         | not yet (roadmap)                                                                                                                                     | monochrome                                                                         |
| JS + Wasm, min+gzip                    | 49.6 kB `DomText + Text` (44.3 kB brotli; 66.3 kB gzip full root; **38.8 kB** gzip / **34.7 kB** brotli vanilla) | +17.1 kB lazy (+15.5 kB brotli; `ultra-text/slug`: 48.9 kB, 43.1 kB brotli; vanilla: **42.9 kB**, **37.7 kB** brotli) | 122.3 kB JS + 501.0 kB shaper Wasm (623.3 kB; 494.6 kB brotli)                                                                                        | 42.2 kB `Text` (36.6 kB brotli; 44.3 kB with `BatchedText` + `preloadFont`)        |

1. Cold authoring call → first frame GPU completion, fonts preloaded, warm shader cache (`n = 10`). `ultra-text` SDF builds in `5.66 ms` GPU (`1968×192` atlas) + `5.55 ms` layout + `11.8 ms` first submit (`4.88 / 5.62 / 15.2 ms` on Slug TTF).
2. Mutation → GPU completion (`n = 30` edits, `n = 32` width changes). `reflow()` avoids DOM reads (**`0.032 ms`** standalone CPU median in `benchmarks/reflow.js`, `2026-11-28`; **`1.48 ms`** end-to-end / `0.13 ms` ready). Headroom-on-first-miss keeps unseen-glyph Slug rebuilds at `2.80 ms` (TTF, `1.20 ms` ready) and `3.66 ms` (traced, `2.06 ms` ready).
3. Whole `3200×2400` frame batches (`E1`, `n = 8`), `E2` GPU timestamps (`0.065 / 0.071 / 0.083 ms` on `P-flat` / `D-160` / `L-hud`, `0.067 ms` on clean `L-hud` rounds `r0,r1,r2,r7`), `E3` `ioreg`. Net text cost (`E2` net) over empty frame on `P-flat`: `0.007 ms` (`ultra-text` SDF) vs `0.017 ms` (`troika` and `glyph` MSDF). 200 `troika Text` calls are CPU-bound (`1.857 ms` CPU/frame vs `0.016 ms` `U-lab-A`). Note: shared desktop `WindowServer` GPU (`foreign GPU 16–83%`, `load1 3.9–10.9`) lifted wall-clock `E1` across all arms (including `emptyE1`) during `vs-eco-steady` while `E2` GPU pass times matched uncontended runs.
4. Post-renderer GPU allocations: `glyph` ASCII bake `1.44 / 0.24 MiB`; `troika` allocates `2048×128` 256-glyph RGBA slab + buffers (`1.04 MiB`) + auxiliary generator canvas (`1.00 MiB`).
5. Verified on the zoom contact sheet (`"Rag Kerning quartz 0.5% Ж"` at 1×/10×/100× vs Chrome DOM).

Payloads (Vite 8, `es2022`, `NODE_ENV=production`, `three/*` external, `1 kB = 1,000 B`, run `2026-11-28`). Qualitative notes checked `2026-11-15` in [glyph](https://github.com/pmndrs/glyph) and [troika](https://github.com/protectwise/troika/tree/main/packages/troika-three-text).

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
