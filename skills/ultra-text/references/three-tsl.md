<!-- SPDX-License-Identifier: MIT -->

# Three.js & TSL Reference (`ultra-text` and `ultra-text/slug`)

Use one Three.js instance (r187 or later) and import nodes from `three/tsl`. For an existing
scene, reuse its camera and renderer. For a new browser app, this setup frames the
origin with 1 local unit per CSS pixel. Combine it with **one** example below.
The DOM examples expect a connected, measurable `source` element.

```ts
import { OrthographicCamera, Scene, WebGPURenderer } from 'three/webgpu'

const scene = new Scene()
const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 2000)
camera.position.z = 500
const renderer = new WebGPURenderer({ antialias: true })
await renderer.init()
renderer.setPixelRatio(devicePixelRatio)
renderer.domElement.setAttribute('aria-hidden', 'true')
document.body.append(renderer.domElement)

function resize() {
  renderer.setSize(innerWidth, innerHeight)
  camera.left = -innerWidth / 2
  camera.right = innerWidth / 2
  camera.top = innerHeight / 2
  camera.bottom = -innerHeight / 2
  camera.updateProjectionMatrix()
}
resize()
window.addEventListener('resize', resize)
await document.fonts.ready
await renderer.setAnimationLoop(() => renderer.render(scene, camera))

export async function stop() {
  await renderer.setAnimationLoop(null)
  window.removeEventListener('resize', resize)
  renderer.dispose()
  renderer.domElement.remove()
}
```

Use `pixelsPerUnit: 1` (the default) with this camera. For the world-unit examples in
`SKILL.md`, change their `pixelsPerUnit` to 1 or use the app's own world-space camera.
On teardown, remove and dispose the text and call `await stop()` for this owned renderer.
For static scenes you can render once after adding the text and again on changes and resize.

## Root entry options (`ultra-text`, `DomTextOptions` / `DomSdfOptions`)

| Option                 | Default             | Notes                                                                                                                                                                                                                                                                            |
| ---------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `textBackend`          | `'sdf'`             | `'sdf'` (atlas), `'slug'` (dual-ray curves), `'windfoil'` (row-band curves), or `'auto'` (hybrid Slug + SDF on WebGPU, SDF fallback on WebGL2).                                                                                                                                  |
| `maxProjectedEmPx`     | unset               | Positive, finite upper bound on the largest projected em in framebuffer pixels for `textBackend: 'auto'`. Omit it when zoom or scale is unknown.                                                                                                                                 |
| `atlasMode`            | `'auto'`            | SDF only: `'auto'` (GPU AA-EDT with multi-worker CPU EDT fallback; selects CPU for small cold monochrome atlases `<= 1,048,576` texels, `padding <= 12`, no mipmaps on Windows RTX 5060 Laptop / Radeon 780M / Blackwell / RDNA 3 unless GPU is prewarmed), `'gpu'`, or `'cpu'`. |
| `quality`              | `'standard'`        | SDF only: `'standard'` (1 tap, smallest) or `'high'` (four samples + mipmaps, for small or angled text).                                                                                                                                                                         |
| `bakeSize / padding`   | `96 / 12`           | SDF texel size and field range (`maxAtlasSize` defaults to `2048`; text that overflows it is baked smaller unless `adaptiveBakeSize: false`).                                                                                                                                    |
| `layoutEngine`         | `'range'`           | Browser `Range` fidelity, or lazy `'pretext'` Canvas layout (code points only).                                                                                                                                                                                                  |
| `textShaping`          | `'auto'`            | Shaped clusters for combining marks, Indic/SE Asian syllables, conjoining jamo, and joining scripts (`'none'` for code points alone, `'browser'` for whole-run shaping such as Latin `fi` ligatures via Range + SDF).                                                            |
| `cjkLineBreaking`      | `true`              | CJK reflow breaks between ideographs, kana, and Hangul (`false` keeps only captured breaks, as CSS `word-break: keep-all` does for its text).                                                                                                                                    |
| `rtlReflow`            | `true`              | Reflow RTL blocks from their right edge (Range engine only; `false` reflows from left).                                                                                                                                                                                          |
| `renderBundle`         | `false`             | Replay generated draws in a WebGPU render bundle for a dedicated static HUD pass (also supported by `TextBatch`). Bundles render separately from ordinary transparent meshes.                                                                                                    |
| `tone`                 | on                  | Matches browser ink weight; pass `{ backdrop: '#0b0b0d' }` when light text sits over a dark 3D scene, or `false` for exact coverage.                                                                                                                                             |
| `extraGlyphs`          | `—`                 | Pre-bake dynamic digits/symbols/emoji sequences so live edits repack instances without rebuilding the atlas.                                                                                                                                                                     |
| `outline / dropShadow` | `—`                 | Local-unit outline (`width`, `blur`, `color`, `opacity`) and shadow (`offsetX`, `offsetY`, `blur`, `color`, `opacity`), or `'css'` to auto-capture CSS `-webkit-text-stroke` / `text-shadow`. Supported on all backends (SDF underlay under Windfoil/Slug).                      |
| `textSelector`         | `[data-text-block]` | Selector for captured text blocks (plus `data-sdf-block`). When omitted and no element matches, `root` itself is captured as a single implicit block (respecting `data-text-ignore` and `data-text-rect`).                                                                       |
| `anchor`               | `'bottom-left'`     | Local origin `[0..1, 0..1]` inside the captured box (`'bottom-left'`, `'center'`, `'top-right'`, `[ax, ay]`), applied across init, `rebuild()`, and `reflow()` while leaving `instance.position` free. Defaults to `'center'` on `TextBatch`.                                    |
| `onChange`             | `—`                 | Callback `(instance, reason) => void` fired after initial commit (`'init'`), content-changing `rebuild()` (`'rebuild'`), or `reflow()` (`'reflow'`). (`TextBatch` passes `'init' \| 'setText' \| 'add' \| 'remove'`).                                                            |
| `motion`               | `'none'`            | `{ enabled, mode, strength, speed, stagger }`. `mode` defaults to `'none'` (static text without the motion shader graph) until an animated mode (e.g. `'slide-up'`) is passed or applied via `setMotion()`.                                                                      |
| `fill / vertex`        | `—`                 | Build-time TSL callbacks (`TextFill`, `TextVertex`) evaluated only while constructing materials.                                                                                                                                                                                 |
| `observe / reflowable` | `true / false`      | Automatic DOM/Resize observation; `reflowable: true` retains metrics for width-only `reflow(width)` without reading the DOM.                                                                                                                                                     |
| `pixelsPerUnit`        | `1`                 | Scales captured X/Y coordinates (`textDepth: 1`, `rectDepth: 0`, `panelDepth: -1` are unscaled).                                                                                                                                                                                 |
| `pixelSnap`            | `false`             | Snaps lines/glyph origins to browser pixel grids for crisp flat 1:1 overlays.                                                                                                                                                                                                    |
| `castShadow / side`    | `true / FrontSide`  | Set `castShadow: false` to skip shadow-map draws; `DoubleSide` for two-sided text.                                                                                                                                                                                               |
| `signal / onError`     | `—`                 | Abort builds cleanly; handle errors from observer-triggered async rebuilds.                                                                                                                                                                                                      |

## Multilingual HTML

Give each block its own language. This lets the browser select regional Chinese and
Japanese glyphs. Use a font that covers the text and keep the line height large enough
for stacked Thai marks. Check the installed fonts or supply webfonts before capture.

```html
<section id="garden" style="font: 24px/40px sans-serif; color: white">
  <div data-text-block lang="zh-Hans">清晨，花园里的花开了。</div>
  <div data-text-block lang="zh-Hant">清晨，花園裡的花開了。</div>
  <div data-text-block lang="ja">朝の庭に花が咲きました。</div>
  <div data-text-block lang="th">เช้านี้ดอกไม้บานในสวน</div>
</section>
```

```ts
import { DomText } from 'ultra-text'

const garden = document.getElementById('garden')
if (!garden) throw new Error('Missing #garden')
await document.fonts.ready
const text = await DomText.create(renderer, garden, {
  anchor: 'center',
  textBackend: 'sdf',
  layoutEngine: 'range',
  textShaping: 'browser',
})
scene.add(text)
```

The default `'auto'` keeps Thai marks with their bases and supports per-glyph motion.
The example uses `'browser'` for whole runs. For Thai word boundaries, resize the source
and let the observer rebuild it. With `observe: false`, call `await text.rebuild()` yourself.
Use `text-size-adjust: none` with the WebKit prefix as well on mobile capture hosts.
See the [language demo](https://ultra-text.makio.io/demo?sample=languages&textBackend=sdf).

## TSL custom `fill` and `vertex` hooks

```ts
import { mix, sin, time, vec3, vec4 } from 'three/tsl'
import { DomText } from 'ultra-text'

const copy = await DomText.create(renderer, source, {
  anchor: 'center',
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
scene.add(copy)
```

- `fill` receives `{ uv, position, color, colorWeight, glyphIndex }` and returns linear RGBA `Node<'vec4'>`; coverage, `tone`, DOM opacity, and scene shadows still apply.
- `vertex` receives `{ position, center, uv, glyphIndex, sequence, rect, clip }` after built-in motion and returns displaced local `Node<'vec3'>` (runs on both beauty and shadow passes; block `clip` is computed beforehand so Z waves do not clip).

## Automatic selection

For a fixed HUD sharing the same code as a zoomable panel, supply the maximum em in
framebuffer pixels. A 20 CSS px font at 1:1 with renderer pixel ratio capped at 2 fits
this example. A bound safely below the SDF switch skips all curve work, including
custom outline providers. Omit it if any view can exceed it.

```ts
import { DomText } from 'ultra-text'

const hud = await DomText.create(renderer, source, {
  textBackend: 'auto',
  maxProjectedEmPx: 40,
})
scene.add(hud)
```

## Analytic Slug & Windfoil outlines

- Use `ultra-text` with `textBackend: 'auto'` for hybrid Slug + SDF on WebGPU and SDF on WebGL2.
  To request Slug explicitly with fallback, use `{ textBackend: 'slug', slug: { fallback: 'sdf' } }`.
  SDF handles bitmap glyphs with `fallback: 'sdf-glyphs'`, the default for traced fonts.
- Use `ultra-text/slug` for pure WebGPU curves. `DomSlug` and `SlugText` (also exported as
  `DomText` and `Text`) use `DomSlugOptions`. Omit `textBackend`, SDF atlas/quality settings,
  `outline`, `dropShadow`, `renderBundle` and `textShaping: 'browser'`. Pick
  `missingGlyphs: 'skip' | 'error'` or provide vector emoji.
- Both entries trace loaded fonts via Canvas 2D by default. For exact outlines, load the
  matching CSS face for layout and reuse one provider per TTF or CFF OTF font.
  WOFF2 needs a caller-supplied `decodeWoff2`.

```ts
import { DomSlug, createFontOutlineProvider } from 'ultra-text/slug'

const fontBytes = await fetch('/fonts/inter.otf').then((r) => r.arrayBuffer())
const outlineProvider = createFontOutlineProvider(fontBytes)
const copy = await DomSlug.create(renderer, source, { outlineProvider, anchor: 'center' })
scene.add(copy)
```

- Note on Windfoil: `textBackend: 'windfoil'` adapts upstream Windfoil (Apache-2.0); upstream notes patent considerations to evaluate for commercial use.
- **Hybrid size switch (`sdfBelowPx`)**: on `windfoil` or `slug` options (with SDF companion fallback), glyphs smaller than `sdfBelowPx` device px/em draw from an SDF companion atlas while larger glyphs stay analytic (set near `bakeSize`; colour/layered glyphs stay vector).
- **Vertical & shaped text**: CSS `writing-mode` (`vertical-rl`, `vertical-lr`, `sideways-rl`, `sideways-lr`) and `text-orientation` capture in columns (`TextBlockLayout.vertical: true`, `GlyphRequest.rotation?: 90 | -90`), and `reflow()` leaves vertical blocks as captured (resize with `rebuild()`).

## Static text with `ultra-text/mini`

Import `DomText` for an HTML element or `Text` for a centred string. Each creates one Three.js
`Mesh` without a renderer argument. Both run on `WebGPURenderer` with WebGPU or its WebGL2 fallback.

```ts
import { DomText, Text, type TextOptions } from 'ultra-text/mini'

const card = new DomText(source, { opacity: 0.9 }) // 1 CSS px = 1 unit, origin at the bottom left
const options: TextOptions = { font: '600 64px Inter', color: '#ffcc00' }
const label = new Text('Hello', options) // centred
for (const text of [card, label]) text.scale.setScalar(0.01) // 100 px to a unit
label.position.set(1, -0.5, 0) // below the card, whose bottom left is at the origin
await Promise.all([card.ready, label.ready])
scene.add(card, label)
```

- Both accept `MeshBasicNodeMaterial` options such as `opacity` and `side`. They reserve `colorNode`
  and `transparent` for drawing the letters. `DomText` reads its colours from the page and has no
  `color` option.
- `TextOptions` from `ultra-text/mini` requires a CSS `font` shorthand. Choose its size in device
  pixels to match the text on screen. Use `\n` to start a new line. Keep the texture under 8,192 px
  per side to avoid a black frame.
- Keep the source of `DomText` laid out. Hide it with `clip-path: inset(100%)` so it stays readable
  by screen readers.
- After changing the element or `label.text`, await the corresponding mesh's `rebuild()`. Call
  `dispose()` on cleanup. To draw twice, create a second instance. Cloning is unsupported.
  Avoid calling `rebuild()` from a `MutationObserver` on `document.body` because drawing briefly
  adds a canvas there and would trigger a loop.
- Use the root `ultra-text` entry for observers, motion, shadows, outlines, underlines, strikethrough,
  lighting, batching, vertical text or emoji colours. In the static meshes, emoji take the colour of
  the text, and blue, green and black ones nearly vanish. U+FE0E after a sign such as ✔ draws it as
  plain text.
- `DomText` ignores CSS `opacity`, `visibility: hidden`, clipping (`overflow`, `line-clamp`, ellipsis,
  closed `<details>`), `font-stretch`, `font-variant-numeric`, `font-feature-settings`,
  `font-variation-settings`, `all-small-caps`, `::first-letter` and `::first-line`. Set the weight of
  a variable font with `font-weight`.
- `DomText` draws text nodes only. It skips `::before` text, list markers, form values and automatic
  hyphens. Use the icon's own character in the HTML for icon fonts, since only the ligatures
  ff, fi, fj, fl, ffi and ffl stay whole. Text in web components, inline SVG and MathML is missing
  or wrong.
- Gradient text (`background-clip: text`) with `color: transparent` does not show. Write Turkish and
  Greek capitals in the HTML instead of using `text-transform`, and `SS` for ß in Safari. With
  `capitalize`, and in Arabic, keep inline elements around whole words. In Chrome and Firefox, `<ruby>`
  text sits too far left. Keep the source out of a CSS `transform` or `zoom` that scales or rotates it.

## SVG capture, standalone shapes, and vector emoji

- `svg: true` (or `{ render: 'bitmap', images: true, unsupported: 'error', maxPathData }`) captures inline `<svg>` elements using Range layout; shapes count in `stats.shapes`.
- For scene-authored shapes, import `svgToWindfoilOutlines`, `windfoilOutlineFromSvgPaths`, and `createWindfoilShapes` from `ultra-text`.
- For vector emoji on analytic backends, wrap your font provider with `createSvgEmojiOutlineProvider({ text, resolve, em })` and supply app-owned SVG artwork.

## Runtime updates & shared atlases

- Keep `atlasMode: 'auto'` for ordinary live text. To overlap setup with a font request,
  call `DomText.prewarmGpu(renderer, { atlasMode: 'auto' })` after renderer initialization.
  This skips devices that may prefer a cold CPU atlas. Omitting the options explicitly
  prepares GPU encoding. String `Text` already prepares SDF while waiting for web fonts.
- For a string, `label.text = message`, `label.setCss(css)` and `label.setClass(classes)`
  replace the respective content, inline style and classes. `Text` owns its clipped HTML source.
  When using `new Text(message, options)`, await `label.ready`. `Text.create` already waits.
- `copy.options` holds frozen caller input. Recreate to change the backend, quality or shader hooks.
  `copy.setMotion({ mode: 'offset', speed: 0.8 })` switches static text to animated materials
  once, then updates uniforms. Render a new frame after manual changes.
- `copy.reflow(cssWidth / pixelsPerUnit)` requires `reflowable: true`. It moves text only, and ends
  lines where Chrome does: at spaces, after hyphens, between CJK characters and between Thai, Lao,
  Khmer and Burmese words. For rectangles, vertical blocks, `textShaping: 'browser'`,
  `white-space: nowrap`, soft hyphens or `overflow-wrap`, resize the source and rebuild.
  If you reapply a slider width in `onChange`, guard with `reason === 'rebuild'` because
  `reflow()` also fires a change event.
- `await copy.rebuild()` rereads the DOM and can reuse the atlas. To force regeneration use
  `{ atlas: true }` on the root entry or `{ outlines: true }` on `DomSlug`.
- Lower-level SDF stages (`collectDomSnapshot`, `rasterizeGlyphAtlas`, `buildSdfAtlas`, `createGlyphGeometry`, `SdfTextMaterial`, `createRectGeometry`, `createRectMaterial`, `reflowSnapshot`) let multiple meshes share one `SdfAtlas`; pass `sharedAtlas` (matching `quality` and `colorGlyphs` mode) and dispose `sharedAtlas` only after every consumer has been disposed.
- For such labels alone, import `collectDomSnapshot`, `rasterizeGlyphAtlas`, `buildSdfAtlas`,
  `createBatchedGlyphGeometry` and `SdfTextMaterial` from `ultra-text/three-sdf`. That entry
  starts without the DOM controllers and the vector backends.
- To start from letters made ahead of time, save an atlas to a file as the README's "Start from a
  saved atlas" shows. In a bundled app, add the Vite plugin of its "Keep the compile hint in your
  bundle", so Chrome compiles the library while it loads.
- Many texts sharing an atlas and material can draw in 1 call via `createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding?)` (with `BatchedGlyphPlacement`: `{ position?, quaternion?, scale? }`); update individual placements in place with `updateBatchedGlyphPlacement(geometry, index, placement)`, bulk-write unit-identity `(x, y, z)` triples in one storage buffer upload with `updateBatchedGlyphPositions(geometry, positions, startIndexOrIndices?, count?)` (pass a numeric start index for contiguous writes or an `ArrayLike<number>` of indices for scattered writes, resetting any prior scale/rotation on affected texts), and recompute bounds with `refitBatchedGlyphBounds(geometry)`.
- Text writes its motion to Three.js's `velocity` output for TRAA and motion blur: the object's
  and the camera's, not `motion`, a `vertex` hook or a moved label.

## Preparing static SDF text

Use `prepareSdfText` when the source layout and fonts are ready before a transition. Each
group shares read-only geometry, materials and an atlas with its siblings. Prepare again for
new styles or content. If the camera, scene lighting and environment are ready, you can
call `await renderer.compileAsync(title, camera, scene)` before adding the group to the
scene to move shader compilation earlier. Use `DomText.create` for live updates and reflow.

```ts
import { prepareSdfText } from 'ultra-text'

const prepared = await prepareSdfText(renderer, source)
const title = prepared.create()
scene.add(title)
prepared.dispose() // Existing groups stay usable.

// On teardown
title.removeFromParent()
title.dispose()
```

## Large preformatted DOM capture

Since `1.6.0`, the `range` engine accelerates uniform monospace `<pre>` blocks with self-verifying
`1/64 px` grid chunking (up to `2,048` lines per probe set) and CSS `StyleGuard` per-class style
caching. It calibrates the block's `1/64 px` line-start coordinate once, probes only boundary
characters (first visible char, last visible char, widest visible fragment, and one probe per newly
encountered non-ASCII code point per block), and emits intermediate glyphs on the exact `1/64 px`
grid. If any probe disagrees, it falls back transparently to exact per-glyph `Range` measurement
for bit-identical output; mixed headings or non-uniform spans inside the same `<pre>` fall back
only for that span and resume chunking at the next newline.

To keep large code walls, logs, or tables on this fast path:

- **Single-pass Blink layout**: measure the character advance on an **empty** `<pre>` with a small
  probe span (`'0'.repeat(100)`), set final `pre.style.width` and off-screen position (`left` /
  `clip-path`) **before** assigning `pre.innerHTML` so the browser runs one layout instead of two
  before `DomText.create()`.
- **Qualifying block CSS**: use `white-space: pre` (not `pre-wrap`), `-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none` on the off-screen source and `<pre>`, a fixed-width monospace font
  (equal printable ASCII advances, no kerning), horizontal LTR (`direction: ltr`),
  `text-align: left` (not `justify`), zero `text-indent`, an **integer** pixel
  `line-height` (such as `20px`; prefer integers over `19.5px` on mobile), no CSS multi-column (`column-count: auto`,
  `column-width: auto`), no floats, no `letter-spacing`, `word-spacing`, `text-transform`,
  `text-decoration`, `font-variant`, `font-feature-settings`, CSS transforms, or `::before` /
  `::after` content, and neither `pixelSnap: true` nor `svg: true` on that block. To fold text
  into columns, rings, or curved 3D surfaces without breaking the fast path, capture one tall
  `white-space: pre` column and fold coordinates in a TSL `vertex` hook.
- **Mobile, iOS & zoom capture safety**:
  1. Off-screen `DomText` / `DomSlug` containers wider than a phone viewport trigger iOS WebKit and
     mobile TextAutosizer _after_ `innerHTML` is populated (even when an empty-`<pre>` probe did
     not), inflating lines (e.g. `19.5px` → `32px/line`); lock capture roots with
     `-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none` (`:root`
     at `100%`). (`Text`, `SlugText`, and `TextBatch` set this automatically on their internal hosts.)
  2. Prefer integer pixel `line-height` (e.g. `20px`) over fractional values like `19.5px`: iOS
     WebKit lays out `19.5px` `<pre>` lines at `19.0px` even while `getComputedStyle().lineHeight`
     reports `'19.5px'`, breaking fixed row-height assumptions and forcing `preMono` back to
     per-glyph `Range`.
  3. Never throw or assert `pre.getBoundingClientRect().height === rows * cssLineHeight`: browser
     zoom (`80%`–`150%`), fractional DPR, forced accessibility text scaling, or fallback-font
     metrics can alter measured height. In TSL `vertex` hooks that fold rows/cells, derive
     `captureH`, `captureLine`, and post-`innerHTML` `captureCH` from the actual measured `<pre>`
     (syncing fixed-height header blocks via CSS custom properties when needed) and set
     `line-height: 0` on inline token/gutter spans that can trigger fallback fonts.
  4. When capping `renderer.setPixelRatio(Math.min(devicePixelRatio, 2))`, pass
     `renderer.getPixelRatio()` (not raw `devicePixelRatio`, which is `3` on iPhones) to
     `stemDarkening` and post-processing.
- **Flat single-`class` token spans (`spanCache` + `StyleGuard`)**: for syntax highlighting, emit
  direct-child `<span class="tok-...">text</span>` elements whose only attribute is `class` and
  whose only child is a single text node, changing only `color` or `opacity` (keeping the block's
  font, `line-height`, `display: inline`, `position: static`, `vertical-align: baseline`, and zero
  horizontal padding, margin, border, or transforms). Avoid per-token `style="..."`, extra
  `data-*` attributes, or nested spans, and avoid positional/sibling CSS selectors
  (`:nth-child`, `+`, `~`, `[style]`) or `@import` / cross-origin stylesheets targeting those
  spans so `StyleGuard` keeps the per-class style cache active.
- **Skip unused capture & observer work**: pass `rectSelector: ':not(*)'` and
  `includeRootBackground: false` for pure-text blocks with no CSS background boxes, and
  `observe: false` when content is static or animated in TSL `vertex` / `fill` hooks (calling
  `await copy.rebuild()` explicitly if content changes).

```ts
import { DomText } from 'ultra-text'

// Measure advance on an empty <pre> and size it before setting innerHTML (one layout pass).
const pre = document.createElement('pre')
pre.setAttribute('data-text-block', '')
pre.style.cssText =
  'white-space:pre;font:13px/20px Menlo,monospace;margin:0;-webkit-text-size-adjust:none;-moz-text-size-adjust:none;text-size-adjust:none'
source.append(pre)
await document.fonts.ready

const probe = document.createElement('span')
probe.textContent = '0'.repeat(100)
probe.style.cssText = 'display:inline-block;white-space:pre'
pre.append(probe)
const ch = probe.getBoundingClientRect().width / 100
probe.remove()

pre.style.width = `${Math.ceil(ch * 96)}px`
pre.innerHTML = '<span class="kw">const</span> x = 42;\n' // flat single-class <span> tokens

const codeWall = await DomText.create(renderer, source, {
  rectSelector: ':not(*)',
  includeRootBackground: false,
  observe: false,
})
scene.add(codeWall)
```

Measured on Apple M3 Max in Chrome `158.0.8127.108` WebGPU on the Cathedral of Code replay
(`1,001,975` glyphs across `39,780` rows in one `<pre>`), `ultra-text 1.5.0` vs `1.6.0`:
`layoutReadMs` dropped `1,935.1 → 177.6 ms` (`10.9×`), `Range` box reads `996,023 → 10,520`
(`94.7×` fewer), `getComputedStyle` calls `64,742 → 115` (`563×` fewer), and total
`DomText.create` `2,077.8 → 330.8 ms` (`6.3×`) with `8/8` GPU attributes SHA-256 bit-identical.

## `TextBatch`, GPU `billboard`, and `sizeAttenuation`

`TextBatch` from `ultra-text` draws independently positioned labels in one call. It requires WebGPU, in compatibility mode too. Use individual `Text` objects on WebGL2.

```ts
import { TextBatch } from 'ultra-text'

const batch = await TextBatch.create(
  renderer,
  [
    { text: 'Node 1', position: [-70, 0, 0] },
    { text: 'Node 2', position: [70, 0, 0], css: { color: '#7dd3fc' } },
  ],
  {
    css: { fontFamily: 'sans-serif', fontSize: 20, color: '#ffffff' },
    anchor: 'center', // default on TextBatch
    billboard: true, // false | true | 'y'
    sizeAttenuation: false, // keep constant CSS-pixel size across perspective depth
  },
)
scene.add(batch)
batch.setPosition(0, -80, 10, 0)
await batch.setText(0, 'Node 1A')
```

In demand-rendered scenes, invalidate after synchronous changes. Batch `onChange` runs
only for initialization and async edits. On teardown call `batch.removeFromParent()`
and `batch.dispose()`.

- **Synchronous hot-path updates (zero DOM reads, GPU storage buffer upload)**:
  - `batch.setPosition(index, x, y, z)` / `batch.setPlacement(index, { position?, quaternion?, scale? })`
  - `batch.setPositions(positions, startOrIndices?, count?)` (preserves each item's `visible`, `scale`, and `quaternion`)
    Reuse a `Float32Array` of xyz triples. For sparse changes, pack one triple per entry of
    a `Uint32Array` of stable label indices and call `batch.setPositions(xyz, indices)`.
  - `batch.setVisible(index, visible)` (O(1) visibility toggle via `sdfGroupTransforms` scale)
  - `batch.refitBounds()` / `batch.setMotion(options)`
- **Serialized async content operations**:
  - Use `await batch.setTexts([[0, '00042'], [1, '01920']])` for one queued group and one notification. For fixed-length ASCII counters with equal digit advances, set `layout: 'tabular'` and `extraGlyphs: '0123456789'` at creation. Changes that need fresh measurements automatically use DOM layout.
  - `await batch.setText(index, text)` captures only that item's DOM node, lazily appends unseen glyphs into the live `SdfAtlas` when space fits (or rebuilds on overflow/new fonts), and updates the batched geometry without losing other items or transforms.
  - `await batch.add(item)` appends a new `TextBatchItem` and returns its stable item index.
  - `await batch.remove(index)` removes an item and rebuilds the compact batch geometry.
  - `batch.dispose()` idempotently frees geometry, material, atlas, and owned DOM elements.
- **Labels in the page**: each text has a hidden label in the page, in index order, which
  screen readers read. After the first 250 they sit in groups of 250, so style them with
  `cssClass`, not by their place (`>`, `:nth-child`, `+`, `~`). Three seconds after the last text
  change, a batch with the default layout frees the memory that only a rebuild needs.
- **Inspecting state & options**: exposes `batch.count`, `batch.mesh`, `batch.stats` (`TextBatchStats`), and `batch.atlasTexture`. Defaults on `TextBatchOptions` match `DomTextOptions` except `anchor: 'center'`, `motion: { mode: 'none' }`, and `castShadow: false`.
- **GPU `billboard` & `sizeAttenuation` on materials**: `billboard?: boolean | 'y'` (`TextBillboardMode`, default `false`) and `sizeAttenuation?: boolean` (default `true`) are also available directly on `SdfTextMaterial` (`SdfTextMaterialOptions`) for standalone or custom `createBatchedGlyphGeometry` meshes. `billboard: true` orients quads to the camera in view space (including Perspective and Orthographic cameras and optional Z-roll); `billboard: 'y'` keeps local `+Y` upright while rotating around Y toward the camera; `sizeAttenuation: false` maintains constant CSS-pixel screen size regardless of distance.
