# ultra-text: HTML & CSS text rendering for Three.js WebGPU

[![CI](https://github.com/Makio64/ultra-text/actions/workflows/ci.yml/badge.svg)](https://github.com/Makio64/ultra-text/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/ultra-text)](https://www.npmjs.com/package/ultra-text)
[![License: MIT](https://img.shields.io/badge/license-MIT-2f81f7.svg)](./LICENSE)

**Real HTML & CSS, rendered as live 3D WebGPU text in 1 draw call.**

`ultra-text` turns marked HTML or a CSS-styled string into 3D text for Three.js
`WebGPURenderer` and TSL, React Three Fiber (R3F), TresJS (Vue), and Three.js-free WebGPU engines.
The browser lays the text out, so webfonts, CSS layout, colour emoji, right-to-left and CJK
scripts, and accessibility keep working, with no font files to fetch and no offline baking.

[Live HTML/3D Demo](https://ultra-text.makio.io/demo) ·
[3D Gallery](https://ultra-text.makio.io/) ·
[Docs](https://ultra-text.makio.io/docs) ·
[Agent Skill](#using-a-coding-agent) ·
[Benchmarks](#comparison-with-other-3d-web-text-libraries) ·
[Changelog](https://github.com/Makio64/ultra-text/blob/main/CHANGELOG.md)

[![The ultra-text WebGPU gallery](https://ultra-text.makio.io/og.png)](https://ultra-text.makio.io/)

The browser measures the text (`Range`, or lazy Pretext Canvas layout) and `ultra-text` returns a
retained `THREE.Group` (or packed typed arrays from `ultra-text/vanilla`).

- **1 draw call, no DOM reads per frame:** text becomes retained instanced GPU geometry.
  Observers rebuild it when the DOM, size or fonts change, and `reflow()` re-wraps a 1,000-glyph
  paragraph to a new width in `0.032 ms` of CPU time.
- **Fast, light GPU text:** the whole `3200×2400` GPU pass for a 1,000-glyph paragraph takes
  `0.062 ms`, and the text holds `0.35 MiB` of GPU memory, the least of the libraries compared.
  Whole frames run **1.40×** faster than `troika` `BatchedText` on 200 HUD labels and **1.17×**
  faster than `@pmndrs/glyph` MSDF on a paragraph (Apple M3 Max, Chrome 158;
  [benchmarks](#comparison-with-other-3d-web-text-libraries)).
- **Two text backends:** a single-channel SDF atlas generated at runtime on the GPU or CPU, or
  analytic **Slug** curves that stay sharp at any zoom. `textBackend: 'auto'` picks between them
  and falls back to SDF on WebGL2.
- **Small download:** `69.4 kB` brotli (`78.4 kB` min+gzip) for `DomText` + `Text` from
  `ultra-text`, or `47.1 kB` brotli from Three.js-free `ultra-text/vanilla` (tree-shaken, Three.js
  excluded).
- **Browser-matched ink, TSL shaders on top:** `tone` matches the browser's font weight. Add
  custom TSL `fill`/`vertex` hooks, `motion`, blurred or CSS-captured `outline`/`dropShadow`, CSS
  decorations, inline SVG, and colour emoji.
- **Coding agents** can start with the [bundled Agent Skill](./skills/ultra-text/SKILL.md)
  for the installed version. It includes working examples and guides by renderer.

## Install

For Three.js, React Three Fiber or TresJS, keep a single copy of Three.js r187.

```sh
npm install ultra-text three@0.187
npm install --save-dev @types/three@0.187  # TypeScript
```

For raw WebGPU, install just `npm install ultra-text`. The vanilla entries have no Three.js
runtime dependency. Their shared declarations reference Three.js types, so for full
TypeScript declaration checks install `@types/three@0.187` as a dev dependency.

### Using a coding agent

Point your agent at `node_modules/ultra-text/skills/ultra-text/SKILL.md` after installation.
The guide and references ship with the package. To register that exact version with a
compatible agent, run the following from your app.

```sh
npx skills add ./node_modules/ultra-text
```

You can also install the skill from GitHub with `npx skills add Makio64/ultra-text`.
Both commands install only the skill. The React and Vue guides link to hosted starter files.

| I want to…                            | Start with                                                                          | Guide                                                           |
| ------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Mirror live HTML or style a string    | `DomText` or `Text` from `ultra-text`                                               | [Quick start](#quick-start) · [Strings](#string-text-with-css)  |
| Render many billboard labels          | `TextBatch` from `ultra-text`                                                       | [Batching](#batched-labels--gpu-billboarding-textbatch)         |
| Use Slug alone in Three.js            | `DomSlug` or `SlugText` from `ultra-text/slug`                                      | [Three.js and TSL](./skills/ultra-text/references/three-tsl.md) |
| Use React Three Fiber or TresJS       | Copy the component for your framework                                               | [React and Vue](./skills/ultra-text/references/frameworks.md)   |
| Use a custom WebGPU engine or TypeGPU | `ultra-text/vanilla` for SDF data or `ultra-text/slug-vanilla` for a glyph pipeline | [Raw WebGPU](./skills/ultra-text/references/vanilla-webgpu.md)  |

See also [llms.txt](https://ultra-text.makio.io/llms.txt) and the
[integration instructions](https://ultra-text.makio.io/integrations/AGENTS.md).

### Requirements and budgets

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
- Enforced `size-limit` budget for the whole entry (every export in one IIFE, unlike the
  tree-shaken figures above): **80.96 kB** min+brotli (limit 82 kB, excluding Three.js and
  lazy chunks), plus **7.38 kB** optional `TextBatch` (limit 15 kB), **74.74 kB** Slug entry
  (limit 75 kB), **8.8 kB** CPU fallback and **5.76 kB** CPU worker asset (limits 10 kB each),
  **730 B** CSS text effects (limit 5 kB), **3.6 kB** direct reflow (limit 8 kB), **14.89 kB**
  incremental DOM snapshot (limit 15 kB), and **22.07 kB** trace worker asset (limit 25 kB).

> [!NOTE]
> The SDF atlas is single-channel (not MSDF). Analytic backends (`slug`, experimental `windfoil`)
> require WebGPU unless `fallback: 'sdf'` is set. See [Limitations](#limitations).

## Quick start

This example renders a live heading in a full-window canvas. The HTML stays accessible.
Clipping hides the duplicate while preserving layout. A single heading needs no special
attributes. For several blocks or backgrounds, see the [markup contract](#markup-contract).

```html
<h1 id="title">Hello, WebGPU!</h1>
<style>
  body {
    margin: 0;
    background: #101820;
  }
  #title {
    position: absolute;
    clip-path: inset(100%);
    color: white;
    font: bold clamp(24px, 6vw, 64px) sans-serif;
  }
</style>
```

Run this TypeScript module in the browser after the heading mounts. In an existing app,
reuse the initialized renderer, camera and scene. Call `dispose()` when leaving the page
or unmounting the example.

```ts
import { OrthographicCamera, Scene, WebGPURenderer } from 'three/webgpu'
import { DomText } from 'ultra-text'

const source = document.querySelector<HTMLElement>('#title')
if (!source) throw new Error('Missing #title')

const renderer = new WebGPURenderer({ antialias: true })
await renderer.init()
renderer.setPixelRatio(devicePixelRatio)
renderer.setClearColor(0x101820)
renderer.domElement.setAttribute('aria-hidden', 'true')
renderer.domElement.style.display = 'block'
document.body.append(renderer.domElement)

const scene = new Scene()
const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 2000)
camera.position.z = 500
function resize() {
  renderer.setSize(innerWidth, innerHeight)
  camera.left = -innerWidth / 2
  camera.right = innerWidth / 2
  camera.top = innerHeight / 2
  camera.bottom = -innerHeight / 2
  camera.updateProjectionMatrix()
}

await document.fonts.ready
const domText = await DomText.create(renderer, source, { anchor: 'center', onError: console.error })
scene.add(domText)
resize()
window.addEventListener('resize', resize)
await renderer.setAnimationLoop(() => renderer.render(scene, camera))

export async function dispose() {
  await renderer.setAnimationLoop(null)
  window.removeEventListener('resize', resize)
  domText.removeFromParent()
  domText.dispose()
  renderer.dispose()
  renderer.domElement.remove()
}
```

Edit the heading's text to verify live updates. If the canvas is blank, check
`domText.stats.glyphs`. Zero glyphs can indicate an empty source, a selector that did
not match or transparent text. With glyphs present, check camera framing and contrast.

`DomSdf` is the same class under its original name. As of `1.4.0`, `motion.mode` defaults to `'none'`
(static text—pass `motion: { mode: 'slide-up' }` or call `setMotion()` when animation is wanted), and
`anchor: 'center'` centers the box around `(0, 0, 0)` across `rebuild()` and `reflow()` while
leaving `domText.position` free. The source must stay connected and have a non-zero layout box
while it is captured.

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
  anchor: 'center',
})
scene.add(text)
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

Default observers auto-rebuild on text, inline style, or class changes. On unmount, call
`text.removeFromParent()` and `text.dispose()` to release GPU resources, observers and the owned DOM node. Types `TextOptions`, `TextCss`, and
`TextClass` are exported at the root.

## Batched labels & GPU billboarding (`TextBatch`)

Batched geometry requires WebGPU storage buffers. On WebGL2 use individual `Text` objects.
Use `TextBatch.create(renderer, items, options)` to render 200+ independently placed, live-editable
labels in **1 draw call** with GPU `billboard: true | 'y'`, optional `sizeAttenuation: false`
(constant CSS-pixel size across perspective depth), and zero per-frame CPU quaternion math:

```ts
import { TextBatch } from 'ultra-text'

const batch = await TextBatch.create(
  renderer,
  [
    { text: 'Sensor A', position: [-200, 40, 0] },
    { text: 'Sensor B', position: [200, 40, 0], css: { color: '#7dd3fc' } },
  ],
  {
    css: { fontFamily: 'Arial, sans-serif', fontSize: 20, color: '#ffffff' },
    anchor: 'center', // default on TextBatch
    billboard: true, // false | true | 'y'
    sizeAttenuation: false, // constant screen size across depth
  },
)
scene.add(batch)

batch.setPosition(0, -180, 50, 0) // synchronous GPU storage buffer update, 0 DOM reads
batch.setVisible(1, false)
await batch.setText(0, 'Sensor A · 42°C') // captures only item 0 and appends missing glyphs
await batch.setTexts([
  [0, 'Sensor A · 43°C'],
  [1, 'Sensor B · 28°C'],
])
```

- **Synchronous hot path (zero DOM reads)**: `setPosition(index, x, y, z)`,
  `setPlacement(index, placement)`, `setPositions(positions, startOrIndices?, count?)`,
  `setVisible(index, visible)`, `refitBounds()`, and `setMotion(options)`.
  Position changes to existing labels survive a material replacement, including changes made
  inside a custom `fill` callback.
- **Serialized async edits**: `await add(item)` (returns item index), `await setText(index, text)`,
  and `await remove(index)` update only the affected item, lazily append unseen glyphs to the shared
  `SdfAtlas` when space allows, and trigger `onChange(batch, reason)`
  (`'init' | 'setText' | 'add' | 'remove'`).
- **Grouped text changes** use `await batch.setTexts([[index, text], ...])`. Each call copies its
  input and runs in the same queue as `setText`. Indices keep their first position in the group.
  The last string for a repeated index wins.
  Invalid or removed indices reject the group before any writes. Empty groups do nothing.
  A successful group publishes once and calls `onChange(batch, 'setText')` once. If the callback
  throws, the promise rejects and the published text remains visible.
- For frequently changing counters, pass `extraGlyphs: '0123456789'` at creation. Compatible
  static edits reuse the existing GPU buffers. Changes to layout or atlas coverage can require
  new geometry. New glyphs enter the atlas in label input order to preserve sampling quality.
- **Properties & defaults**: exposes `count`, `mesh`, `stats` (`TextBatchStats`), and `atlasTexture`.
  Defaults match `DomText` except `anchor: 'center'`, `motion: { mode: 'none' }`, and
  `castShadow: false`. `billboard?: boolean | 'y'` and `sizeAttenuation?: boolean` are also
  supported directly on `SdfTextMaterial`.

## TresJS, React Three Fiber, and Vanilla JS

Copy a starter once, then use declarative `<UltraText css={...}>Hello WebGPU</UltraText>` or live HTML capture `<UltraText source={source} />` (React/Vue), or [import `ultra-text/vanilla` directly](#engine-agnostic-vanilla-js-ultra-textvanilla) without Three.js:

- [TresJS guide](https://ultra-text.makio.io/docs-tres) — TresJS 5.12.0 · Vue 3.5.47
- [React Three Fiber guide](https://ultra-text.makio.io/docs-r3f) — R3F 9.8.2 · React 19.3.1 (plus R3F 10 alpha)
- [Vanilla JS guide](https://ultra-text.makio.io/docs-vanilla) — `ultra-text/vanilla` · `ultra-text/slug-vanilla`
- [TypeGPU](https://ultra-text.makio.io/docs-vanilla#typegpu) — text in a TypeGPU render pass, or `fill`/`vertex` hooks as `'use gpu'` functions (TypeGPU 0.12.12)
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
</UltraTextCanvas>
```

```vue
<!-- TresJS / Vue 3 (after copying UltraText.vue & UltraTextCanvas.vue) -->
<UltraTextCanvas>
  <UltraText text="Hello WebGPU" :css="{ fontSize: 48, color: '#ffffff' }" />
</UltraTextCanvas>
```

To mirror an existing element instead, replace the string component with a source binding.
See [complete React and Vue examples](./skills/ultra-text/references/frameworks.md).

### Migrating from `troika-three-text` / `@react-three/drei <Text>`

| `troika` / `drei <Text>`            | `ultra-text` equivalent                                                                                       |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `fontSize={0.48}`                   | `css={{ fontSize: 48 }}` (CSS px divided by `pixelsPerUnit`, `100` by default in starters)                    |
| `color="#ff5500"`                   | `css={{ color: '#ff5500' }}`                                                                                  |
| `maxWidth={4}`                      | `css={{ width: 400 }}` (add `reflowable: true` for fast width-only `reflow(width)`)                           |
| `textAlign="center"`                | `css={{ textAlign: 'center' }}` (`'left' \| 'center' \| 'right' \| 'justify'`)                                |
| `outlineWidth={0.02}`               | `outline: { width: 0.02 }` + `padding: 24` (local units, like `fontSize`: 2 CSS px)                           |
| `outlineColor="#000"`               | `outline: { width: 0.02, color: '#000', opacity: 1 }`                                                         |
| `outlineBlur`                       | `outline: { width: 0.02, blur: 0.01, color: '#000' }` + `padding: 24`                                         |
| `anchorX="center" anchorY="middle"` | `anchor: 'center'` (`center={true}` on starters), or `anchor: [ax, ay]`                                       |
| `onSync={fn}`                       | `onChange: (inst, reason) => ...`, `await text.ready`, `await DomText.create(...)`, or `await text.rebuild()` |
| `font="/Inter.ttf"`                 | Browser CSS `@font-face` (`document.fonts.ready`), or `slug: { outlineProvider }`                             |

### Engine-agnostic Vanilla JS (`ultra-text/vanilla`)

No Three.js dependency (**47.1 kB** brotli / **53.0 kB** min+gzip for `DomText + Text`):

```ts
import { DomText, type VanillaGpuDevice } from 'ultra-text/vanilla'

// TypeScript's own GPUDevice type is narrower than the library's structural one: cast once.
const domText = await DomText.create(source, gpuDevice as unknown as VanillaGpuDevice, {
  quality: 'high',
  reflowable: true,
  onChange(instance, reason) {
    if (reason === 'dispose') return
    // Upload instance.glyphs and any rectangles or decorations.
    // Bind instance.atlas.gpuTexture when present, otherwise upload instance.atlas.data.
  },
})
```

Exports `DomText` (`DomSdf`, `VanillaDomText`), `Text` (`VanillaText`), `collectDomSnapshot`,
`reflowSnapshot`, `rasterizeGlyphAtlas`, `buildVanillaSdfAtlas` (`buildSdfAtlas`),
`buildVanillaGpuSdfAtlas`, `buildVanillaCpuSdfAtlas`, `packGlyphInstances`, `updateGlyphInstances`,
`packRectInstances`, `updateRectInstances`, `packDecorationInstances`,
`updateDecorationInstances`, `layoutSignatureOf`, `snapGlyph`, and `resolveDomTextTone`.

### Slug-only entries (`ultra-text/slug` and `ultra-text/slug-vanilla`)

Dedicated WebGPU curve entries with zero SDF code and `0.12 MiB` paragraph VRAM (`125 KiB` TTF / `0.16 MiB` traced):
`ultra-text/slug` (`52.8 kB` brotli / `59.7 kB` min+gzip) and Three-free `ultra-text/slug-vanilla` (`43.6 kB` brotli / `48.9 kB` min+gzip):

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
`buildVanillaSlugAtlas`, `packSlugGlyphInstances`, `uploadSlugGlyphBuffers`, `SLUG_WGSL`,
`createVanillaSlugPipeline`, and `UNIT_QUAD_*` (`ultra-text/slug` also exports `SlugMaterial` and
`buildStandaloneSlugBackend`).
Note: Slug-only entries omit the SDF companion used on `ultra-text` for bitmap emoji and
`outline`/`dropShadow` underlays; supply vector emoji with `createSvgEmojiOutlineProvider` when
needed.

**TypeGPU:** a TypeGPU root's device runs `ultra-text/slug-vanilla` as is. The MIT
[`UltraText.ts`](https://ultra-text.makio.io/integrations/typegpu/UltraText.ts) starter captures
HTML once and records the glyphs in your TypeGPU pass with `text.draw(pass, { mvp, ... })`, and
[`hooks.ts`](https://ultra-text.makio.io/integrations/typegpu/hooks.ts) writes Three.js `fill`
and `vertex` hooks as `'use gpu'` functions through `@typegpu/three`. See the
[TypeGPU guide](https://ultra-text.makio.io/docs-vanilla#typegpu).

## Markup contract

| Attribute                  | Effect                                                                                    |
| -------------------------- | ----------------------------------------------------------------------------------------- |
| `data-text-block`          | Capture text in this element and its inline descendants. Nested blocks are captured once. |
| `data-text-rect`           | Capture the solid background colour, effective opacity, box, and uniform corner radius.   |
| `data-text-ignore`         | Exclude this element and all descendants.                                                 |
| `data-text-depth="n"`      | Set Z depth for this element; descendants inherit the nearest declared value.             |
| `data-text-receive-shadow` | Put this rectangle in the lit, shadow-receiving batch.                                    |

Custom `textSelector`, `rectSelector`, and `ignoreSelector` values replace the defaults. When
`textSelector` is omitted and no element matches `[data-text-block], [data-sdf-block]`, the root
element itself is captured as a single implicit text block (while still respecting `data-text-ignore`
and `data-text-rect`). The root background is captured by default, even when the root has no
`data-text-rect`. The original `data-sdf-*` names (`data-sdf-block`, `data-sdf-rect`, …) are still
read, so markup written for them keeps working.

The generated canvas/group is visual, not a semantic replacement. Keep the source HTML in the
accessibility tree and mark the canvas `aria-hidden="true"`. The source must be rendered with a
non-zero box during capture; with `observe: false`, it can become visually transparent after the
build without adding `aria-hidden`. Keep a separate semantic copy for any UI that cannot do that.

## Coordinates and lifecycle

Local `(0, 0)` sits at `'bottom-left'` by default on `DomText` / `DomSlug` / `Text` / `SlugText`
(and `'center'` by default on `TextBatch`); pass `anchor: 'center'` (or `'top-right'`, `[ax, ay]`,
etc.) to shift the captured box around `(0, 0, 0)` across `rebuild()` and `reflow()` while leaving
`position` free. X/Y divide CSS px by `pixelsPerUnit`; Z is unscaled. `width` and `height` expose
local bounds, and `onChange(instance, reason)` (`'init' | 'rebuild' | 'reflow'`) fires after updates
(supporting on-demand `invalidate()` loops).

```ts
domText.setMotion({ mode: 'slide-up', speed: 0.8 })

await domText.rebuild() // Re-read DOM; reuse retained data when possible.
await domText.rebuild({ atlas: true }) // Force fresh SDF/Windfoil/Slug data.

console.table(domText.stats)
console.log(domText.width, domText.height, domText.atlasTexture)
```

- **Static-first materials (`1.4.0`)**: `motion.mode` defaults to `'none'` across all entries
  (`DomText`, `Text`, `DomSlug`, `SlugText`, `TextBatch`, `SdfTextMaterial`, `ultra-text/vanilla`,
  `ultra-text/slug-vanilla`), omitting motion graphs from shaders. Pass `motion: { mode: 'slide-up' }`
  or call `setMotion()` to compile animated materials once; subsequent changes (`'none'` included)
  update uniforms only. Text and unlit rects never compile light/AO graphs; shadow-receiving rects
  stay lit.
- **Observers & atomic rebuilds**: root `ResizeObserver`, `MutationObserver`, and `document.fonts`
  coalesce updates (pass `observe: false` for manual `rebuild()`). Rebuilds hash snapshots directly,
  skip identical content after DOM read, abort superseded work, stage replacements safely, and swap
  only when ready (`onError` catches observer errors).
- **Idempotent `dispose()`**: cancels in-flight work, disconnects observers, and frees owned
  resources without touching renderer, scene, DOM, or `sharedAtlas`.

### Early GPU warmup and static HUDs

Leave `atlasMode` at its default, `'auto'`, for live text. On the Windows RTX 5060 Laptop
and Radeon 780M, a small cold atlas is faster to generate on the CPU. Both the Three.js
and `ultra-text/vanilla` entries select the CPU distance transform for monochrome glyph masks
up to 1,048,576 texels with padding up to 12 and no mipmaps. Ordinary Chrome can hide the
model, in which case the Windows policy uses the reported NVIDIA Blackwell or AMD RDNA 3
architecture. Text still renders on the GPU. See `text.stats.atlasMode` for the encoder used.

```ts
await renderer.init()
await document.fonts.load('16px "HudFont"')
const hud = await DomText.create(renderer, hudElement, {
  textBackend: 'sdf',
  renderBundle: true,
  castShadow: false,
})
hudScene.add(hud)
```

For a workload that benefits from GPU encoding, call `DomText.prewarmGpu(renderer)` after
`await renderer.init()` to overlap compute pipeline setup with font loading. The call returns
synchronously and `auto` reuses GPU preparation on that device. Pass the same `padding` and
`quality` as the text and, if known, the approximate atlas area as `expectedTexels`.
Use `atlasMode: 'cpu'` or `'gpu'` to force either encoder.

`renderBundle` is independent of warmup. It lets WebGPU replay the draw commands of a
mostly static HUD and keeps text edits available through the usual APIs. Use it for a dedicated
HUD scene or pass. Three.js renders bundles separately from the scene's ordinary transparent
objects, so objects that need to interleave with text should share the ordinary render path.

## Dynamic text and reflow

Reserve future glyphs for dynamic readouts so rebuilds never re-bake the atlas (`rebuild()` still
reuses retained data whenever the glyph set is a subset, or you can share one `sharedAtlas` across
instances — each falls back to a private atlas only on a missing glyph):

```ts
const domText = await DomText.create(renderer, source, {
  extraGlyphs: '0123456789.msKMB',
})

readout.textContent = `${ms.toFixed(1)} ms`
await domText.rebuild() // stats.atlasBuildMs === 0 while glyphs match
```

For fast width-only re-wrapping, pass the width in local units (`cssWidth / pixelsPerUnit`).
At the default scale of 1, 560 CSS pixels is 560 units. At the framework starters' scale
of 100, call `domText.reflow(5.6)`. Update the CSS width as well to keep it on the next rebuild.

```ts
const domText = await DomText.create(renderer, source, { reflowable: true })
domText.reflow(560)
```

`reflow()` preserves `text-align` and `text-align-last` (`left`, `center`, `right`, `justify`,
`start`/`end`), matches Chrome within 0.04 px (`0.06 px` justify) across 200–560 px tests, and
recomputes stagger in place (`0.032 ms` standalone CPU median at 1,000 glyphs / `0.236 ms` at
10,000 glyphs in `node benchmarks/reflow.js`, run `2026-11-28` on Apple M3 Max). Left-aligned,
unclipped SDF paragraphs reuse their layout across widths that preserve the same line breaks, and
the direct reflow module loads lazily only when `reflowable: true` is set. It is a
block-flow pass: RTL blocks reflow from their right edge and CJK lines break between ideographs,
kana and Hangul; it skips `text-indent`, mixed line sizes, hyphenation, mixed bidi, floats,
vertical text, and rect geometry; call `rebuild()` when CSS changes.

Both SDF (`DomText`) and analytic (`slug`/`windfoil`) instances patch new unseen glyphs
in-place after their first miss:

- On the first miss, SDF atlases allocate headroom (`1.5–2.6×` on small texts) and append new text
  glyphs into free rows (`6.7 ms` vs `9.0 ms` GPU, `2.9 ms` vs `11.0 ms` CPU on 188 glyphs in
  Chrome 156); full rebuilds occur on new fonts, colour/SVG glyphs, overflow (`rebuild({ atlas: true })`),
  or `ultra-text/vanilla`.
- Analytic instances allocate tight cold buffers (`0.12 MiB` TTF paragraph) and add headroom on the
  first miss, keeping unseen-glyph Slug rebuilds at `2.46 ms` (TTF, `0.82 ms` ready) and `3.69 ms`
  (traced, `1.94 ms` ready) in `2026-12-10` `vs-ecosystem`.

## Layout engines

- `range` (default): synchronous DOM `Range` capture for exact CSS placement and wrapping.
- `pretext`: async dynamic `@chenglou/pretext` Canvas pass (faster DOM read, models
  `white-space: normal`, draws code points one by one; prefer `range` for `<br>`, bidi, complex
  scripts, floats, indent, vertical text, or exact CSS).

```ts
import { collectDomSnapshot } from 'ultra-text'

const exact = collectDomSnapshot(source)
const fast = await collectDomSnapshot(source, { layoutEngine: 'pretext' })
```

Both engines record browser baseline rounding (`baselineOffset` from rounded descent) and reuse
metrics/scratch caches within a capture. Run `node benchmarks/dom-capture.js <baseline-git-ref>`
(`ENGINES=range,pretext`, `REVERSE=1`) to A/B capture speed locally.

### Language support

Text is drawn as the browser shapes it, by default and with no bundled shaper or fonts:

- Combining marks, Indic and Southeast Asian syllables, conjoining Hangul jamo and the joining
  scripts (Arabic, Syriac, N'Ko, Mongolian…) are captured as shaped clusters: a syllable, a
  grapheme with its marks, or a connected piece of a word is one glyph, drawn by the browser in
  its direction, language and spacing. Other text stays one glyph per code point, so reflow,
  per-glyph motion and incremental rebuilds keep working. SDF, Windfoil and Slug draw them alike.
- RTL blocks reflow from their right edge, and CJK lines break between ideographs, kana and
  Hangul with basic kinsoku rules (`rtlReflow`, `cjkLineBreaking`; Range engine).
- Vertical writing (`writing-mode: vertical-rl`, `vertical-lr`, `sideways-rl`, `sideways-lr`, with
  `text-orientation`) is captured in columns: CJK upright, other scripts turned, corner commas
  and full stops in their vertical forms. Reflow leaves vertical blocks as captured: resize them
  through `rebuild()`.
- SDF atlases holding shaped text shrink their bake size instead of overflowing
  (`adaptiveBakeSize`).

`textShaping: 'none'` draws every code point alone, as earlier releases did, and
`cjkLineBreaking: false` and `rtlReflow: false` opt out of the line rules. For whole shaped lines
(ligatures between clusters, such as Latin fi), opt into lazy `textShaping: 'browser'`:

```ts
const text = await DomText.create(renderer, source, {
  textShaping: 'browser',
})
```

It uses Range layout + SDF (Windfoil requires `fallback: 'sdf'`); wide runs use atlas tiles, and
lines keep their captured breaks: resize via `rebuild()`, not `reflow()`. Emoji sequences stay
whole on both layout engines; SDF emoji keep browser colours (`colorGlyphs: 'none'` for
silhouettes). Arbitrary OpenType features are unsupported. Legacy `reshape(text)` turns shaped
clusters off and cannot be combined with browser shaping. A custom `outlineProvider` with no SDF
fallback, and `DomSlug`'s, gets code points, which it can draw, unless `textShaping: 'auto'` is
set.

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

Every option is optional. `DomText.options` contains the frozen values supplied by the caller,
not a copy with defaults filled in.

<details>
<summary><strong>All <code>DomText</code> options and defaults</strong></summary>

| Option                  | Default              | Description                                                                                                                                                                                                                                                                                                                               |
| ----------------------- | -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `layoutEngine`          | `'range'`            | Browser Range layout or Canvas/Pretext layout.                                                                                                                                                                                                                                                                                            |
| `textShaping`           | `'auto'`             | Shaped clusters where code points drawn alone would be wrong, `'none'` for code points alone, or lazy `'browser'` shaping of retained text runs; see [language support](#language-support).                                                                                                                                               |
| `textBackend`           | `'sdf'`              | Retained SDF coverage, WebGPU-only `'windfoil'` / `'slug'`, or `'auto'` (hybrid Slug + SDF on WebGPU, SDF fallback on WebGL2).                                                                                                                                                                                                            |
| `svg`                   | `false`              | Capture SVG paths/layers using Range; object options select policy, budget, bitmap rendering and images.                                                                                                                                                                                                                                  |
| `windfoil`              | —                    | Optional outline provider (without one, glyphs are traced from the browser's own rendering and `fallback` defaults to `'sdf-glyphs'`), `'error'`, `'sdf'` or `'sdf-glyphs'` fallback, band tuning and the `sdfBelowPx` size switch for Windfoil.                                                                                          |
| `slug`                  | —                    | Optional outline provider (traced glyphs without one), fallback, band tuning and the `sdfBelowPx` size switch for Slug (or falls back to `windfoil` options when omitted).                                                                                                                                                                |
| `textSelector`          | `[data-text-block]`  | Selector for text capture blocks (the default also matches `data-sdf-block`); when omitted and no matching block exists, `root` itself is captured as a single implicit block.                                                                                                                                                            |
| `rectSelector`          | `[data-text-rect]`   | Selector for captured background rectangles; the default also matches `data-sdf-rect`.                                                                                                                                                                                                                                                    |
| `ignoreSelector`        | `[data-text-ignore]` | Selector for excluded subtrees; the default also matches `data-sdf-ignore`.                                                                                                                                                                                                                                                               |
| `includeRootBackground` | `true`               | Capture the root's visible solid background.                                                                                                                                                                                                                                                                                              |
| `colorGlyphs`           | `'emoji'`            | Keep browser colours for emoji; `'all'` tests every glyph for colour-font ink; `'none'` keeps monochrome silhouettes. SDF only.                                                                                                                                                                                                           |
| `extraGlyphs`           | —                    | Characters or whole emoji sequences to reserve for every captured font style. A text glyph the atlas lacks is drawn into it in place when it fits (see [Dynamic text and reflow](#dynamic-text-and-reflow)); otherwise it forces a full atlas rebuild — a main-thread stall that can reach hundreds of milliseconds at large atlas sizes. |
| `sharedAtlas`           | —                    | Caller-owned SDF atlas. Used as-is when it already contains every captured glyph, and not disposed by `DomText`. A missing glyph builds a private atlas for that instance. Ignored by Windfoil.                                                                                                                                           |
| `pixelsPerUnit`         | `1`                  | Divide captured X/Y values by this positive scale.                                                                                                                                                                                                                                                                                        |
| `pixelSnap`             | `false`              | Put lines and glyph origins on the pixels the browser paints them on, for flat 1:1 overlays; see [Matching the browser](#matching-the-browser).                                                                                                                                                                                           |
| `textDepth`             | `1`                  | Default text Z.                                                                                                                                                                                                                                                                                                                           |
| `rectDepth`             | `0`                  | Default non-root rectangle Z.                                                                                                                                                                                                                                                                                                             |
| `panelDepth`            | `-1`                 | Default root rectangle Z.                                                                                                                                                                                                                                                                                                                 |
| `bakeSize`              | `96`                 | Canvas font raster size; minimum `16`.                                                                                                                                                                                                                                                                                                    |
| `adaptiveBakeSize`      | `false`              | Retry overflowing SDF atlases at a smaller bake size, down to 16px; on by default for shaped text. Fitting atlases keep their requested resolution.                                                                                                                                                                                       |
| `padding`               | `12`                 | Glyph slot padding and SDF pixel range; minimum `2`.                                                                                                                                                                                                                                                                                      |
| `maxAtlasSize`          | `2048`               | Maximum atlas dimension; overflow rejects instead of dropping glyphs. Text, monochrome SVG shapes and colour glyphs pack in rows of their own.                                                                                                                                                                                            |
| `renderBundle`          | `false`              | Replay the generated draws in a WebGPU render bundle for a dedicated static HUD pass.                                                                                                                                                                                                                                                     |
| `atlasMode`             | `'auto'`             | `'gpu'`, `'cpu'`, or `'auto'` to select the encoder.                                                                                                                                                                                                                                                                                      |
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
| `motion.mode`           | `'none'` (`1.4.0`)   | `none` (default static shader), `opacity`, `scale`, `offset`, four slide directions, or `all`.                                                                                                                                                                                                                                            |
| `motion.strength`       | `18`                 | Non-negative motion distance.                                                                                                                                                                                                                                                                                                             |
| `motion.speed`          | `1.35`               | Non-negative speed multiplier.                                                                                                                                                                                                                                                                                                            |
| `motion.stagger`        | `0.045`              | Non-negative per-glyph sequence offset.                                                                                                                                                                                                                                                                                                   |
| `anchor`                | `'bottom-left'`      | Local origin inside `[0..width, 0..height]`: `'bottom-left'`, `'center'`, `'top-right'`, or `[ax, ay]`; leaves `position` free across rebuild/reflow (`TextBatch` defaults to `'center'`).                                                                                                                                                |
| `onChange`              | —                    | Callback `(instance, reason) => void` fired after `'init'`, content-changing `'rebuild'`, or `'reflow'`.                                                                                                                                                                                                                                  |
| `reflowable`            | `false`              | Retain the capture so `reflow(width)` can wrap without the DOM.                                                                                                                                                                                                                                                                           |
| `cjkLineBreaking`       | `true`               | CJK reflow breaks without artificial spaces, including across inline elements; `false` keeps only the captured breaks.                                                                                                                                                                                                                    |
| `rtlReflow`             | `true`               | Capture CSS direction and glyph widths so RTL blocks reflow from their right edge; Range engine only.                                                                                                                                                                                                                                     |
| `reshape`               | —                    | App-supplied text transformation; see [language support](#language-support) for Range constraints.                                                                                                                                                                                                                                        |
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
- **Outlines & drop shadows**: rendered from SDF on every backend (analytic backends add an SDF companion underlay batch in 2 draws: e.g. 45,840 B in 1 draw vs 551,824 B in 2 draws on 77 glyphs in Chrome 156 / M3 Max). Pass `blur` for soft-edged outlines/shadows (clamped inside `pxRange` with zero extra texture reads), or pass `outline: 'css'` / `dropShadow: 'css'` to auto-capture CSS `-webkit-text-stroke` and `text-shadow` lazily (`src/dom/cssEffects.ts` loads only when `'css'` is requested). Outlines cap below half `padding`; empty `outline` defaults to black `1` unit; empty `dropShadow` to black `0.5` opacity at `(2, -2)`.
- **Decorations**: solid CSS `underline`, `overline`, and `line-through` capture into an instanced batch that tracks `reflow()` and motion (wavy/dotted/double/skip-ink omitted). See the [text effects demo](https://ultra-text.makio.io/text-effects).

### Analytic Slug and Windfoil backends

Supply OpenType Y-up closed quadratic outlines (`outlineProvider`), or omit it to trace browser glyphs at 256 px/em (~0.006 em accuracy, sharded across up to 4 background module workers by default via `worker: true`; 64-glyph 256 px worker tracing runs in `9.475 ms` vs `13.14 ms` single-threaded `-27.9%`, keeping cold 1,000-glyph `U-slug-auto` main-thread time at `37.7 ms` / `45.6 ms` preloaded C2 TTFF on Apple M3 Max):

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

Identical outline containers share GPU buffers across calls; `compositing: 'shader'` builds an adaptive quadtree layer index (up to 1024 layers/artwork in 1 quad: 1.5–2.2× less GPU time on the 304-layer tiger from 256–16384 px than the old 16×16 grid, 2.02 vs 4.24 ms at max size on M3 Max, at the cost of +80 ms CPU index build / +80–160 ms cold shader compile vs per-layer `'layers'` quads). See [geometry results](benchmarks/WINDFOIL-GEOMETRY-RESULTS.md).

### Inline SVG

`svg: true` (or `{ render: 'bitmap', images: true, unsupported: 'error', maxPathData }`) captures inline SVGs alongside text (requires Range layout; SVG text/filters/masks/arbitrary clips are omitted; see [SVG/emoji timings](benchmarks/SVG-EMOJI-OPTIMIZATION.md)).

### Colour layers and SVG emoji

`WindfoilGlyphOutline` supports up to 1024 solid, foreground, `linear`, `radial`, or `sweep` gradient layers with optional `clipBox`. Wrap your text provider with `createSvgEmojiOutlineProvider` (Twemoji hyphenated hex cache, app-owned SVG files) to draw vector emoji on analytic backends.

## Text backends and atlas modes

- **SDF (`textBackend: 'sdf'`, default)**: `DOM → layout snapshot → Canvas glyph mask → SDF atlas → instanced geometry + TSL materials`.
  - GPU bake (`atlasMode: 'gpu'` / `'auto'`): uploads the mask once as a single-channel (`r8unorm`) copy, runs exact separable 2D Gustavson AA-EDT (`sepHorizPx12` / `sepVertPx12` for atlases `> 450k` texels; `16×16` shared-memory `sepVertStoreMain` up to `padding = 32`; tier-1 direct `textureLoad` single-pass `tiledStoreMain` for `<= 450k` texels at `padding <= 12`, saving `4–8 MiB` temp storage), generates single-pass `16×16` SPD compute mipmaps (`mipSpdMain`), applies GPU `rgba8unorm-srgb` color-band bleed (`COLOR_BLEED_WGSL`, `3.27 → 2.36 ms`), retains GPU pools on demand after the first reuse, and applies tight vertical ink-metric trimming. On Apple M3 Max / Chrome 158: **4.54 ms** GPU bake (`atlasBuildMs` in the `20.8 ms` preloaded `C2` / `24.1 ms` cold `C1` `U-sdf` run; `0.164 ms` `1024×1024 px12` kernel in `final-abba.json`), **`0.63 MiB`** (`646 KiB`) peak VRAM (**`0.35 MiB`** / `356 KiB` resident, `1712×192` atlas), `-6.8%..-22.2%` analytic contour RMSE at `px12` (`noto_latin` max byte delta vs CPU EDT `40 → 29`), and `quality: 'high'` cuts GPU cost `-37%..-44%` with `-5%..-35%` 8×8 RMSE vs Slug TTF. `sdfTrim` trims empty quad padding (~60% fewer fragments).
  - CPU bake (`atlasMode: 'cpu'` or selected by `'auto'`): exact row-striped EDT across up to 6 warm background workers (`cpuWorker: true`), reusing active row-band scratch space and exact narrow-LUT encoding for `padding <= 2` (**2.97×** Latin / **4.80×** CJK), uploading the identical R8 `DataTexture` (`17.48 ms` `atlasBuildMs` / `34.7 ms` preloaded `C2` TTFF in `2026-12-10` `vs-ecosystem`).
  - Colour glyphs (`colorGlyphs: 'emoji'` / `'all'`) share an optional sRGB RGBA band (~80 KB/emoji at `bakeSize: 96`; Apple Color Emoji max strike is 160 px on macOS).
- **Analytic (`'slug'` / `'windfoil'`)**: monotone-split curve buffers (`0.12 MiB` TTF / `0.16 MiB` traced for 1,000 glyphs); no atlas texture unless `outline`, `dropShadow`, or `sdf-glyphs` creates an SDF companion.

For a performance-sensitive HUD, start with `atlasMode: 'auto'`, reserve recurring characters through `extraGlyphs`, and disable shadows or motion if unused. Set `observe: false` when the application manages rebuilds.

## Public API

Import from `ultra-text`, `ultra-text/slug`, `ultra-text/vanilla`, or `ultra-text/slug-vanilla` only; deep imports are unsupported.
[`src/index.ts`](https://github.com/Makio64/ultra-text/blob/main/src/index.ts)
defines the root boundary, and
[`src/types.ts`](https://github.com/Makio64/ultra-text/blob/main/src/types.ts)
defines public contracts.

| Export                        | Purpose                                                                                                                     |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `DomText`, `DomSdf`           | Retained capture, atlas, geometry, observers, motion, rebuilds, and disposal.                                               |
| `Text`                        | String text with CSS: owns a clipped source element, creates retained 3D text via `Text.create()` or `new Text(...).ready`. |
| `TextBatch`                   | High-level retained controller for many live-editable labels in 1 draw call with GPU `billboard` and `sizeAttenuation`.     |
| `collectDomSnapshot`          | Capture typed DOM layout data; sync for plain Range; async for Pretext, browser shaping or SVG.                             |
| `rasterizeGlyphAtlas`         | Wait for fonts and create the packed transient Canvas 2D glyph mask.                                                        |
| `buildSdfAtlas`               | Build a GPU or CPU SDF atlas from the raster mask.                                                                          |
| `SdfTextMaterial`             | Standalone TSL SDF text material; defaults to static (`motion.mode: 'none'`), supports `billboard` and `sizeAttenuation`.   |
| `createGlyphGeometry`         | Build static instanced glyph geometry.                                                                                      |
| `createBatchedGlyphGeometry`  | Build one instanced glyph geometry for many texts that share an atlas and a material, each with its own placement.          |
| `updateBatchedGlyphPlacement` | Move one text of such a batch and upload only its glyph instances. A translation alone writes three floats.                 |
| `updateBatchedGlyphPositions` | Bulk-write packed XYZ positions. Pass a starting label index or an array of label indices for scattered updates.            |
| `refitBatchedGlyphBounds`     | Recompute a batch's bounds from every text's current placement.                                                             |
| `createRectGeometry`          | Build one instanced rectangle batch for a shadow-receiver state.                                                            |
| `createRectMaterial`          | Build the lit or unlit TSL rounded-rectangle material; `DoubleSide` draws in one pass.                                      |
| `reflowSnapshot`              | Re-wrap a retained snapshot without reading the DOM.                                                                        |

`DomText` (`DomSdf`) extends `THREE.Group` and exposes `width`, `height`, `stats`, `atlasTexture`, `setMotion()`, `reflow()`, `rebuild()`, `dispose()`, and static `DomText.prewarmGpu()`. Under pure Windfoil/Slug, `atlasTexture` and `atlasMode` are `null` (`textStorageBytes` reports curve/row storage). Callers own resources returned by lower-level helpers and types exported alongside `svgToWindfoilOutlines`, `windfoilOutlineFromSvgPaths`, `createWindfoilShapes`, and `createSvgEmojiOutlineProvider`.

`createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding?)` merges texts that share an atlas and a material into one instanced geometry, so the batch draws in a single call: pass one `BatchedGlyphPlacement` per snapshot, move texts later with `updateBatchedGlyphPlacement(geometry, index, placement)`, or bulk-update XYZ triples with `updateBatchedGlyphPositions(geometry, positions, startIndexOrIndices?, count?)` (the bulk update resets each affected label to unit scale and identity rotation; e.g. `updateBatchedGlyphPositions(geometry, [1, 2, 3, 4, 5, 6], [9, 2])` moves label 9 to (1, 2, 3) and label 2 to (4, 5, 6), with repeated indices taking the last position), and tighten the bounds with `refitBatchedGlyphBounds(geometry)`. Each text's placement lives in a per-text storage buffer (`sdfGroupTransforms`) indexed by a per-instance `sdfGroupIndex` attribute that every text material applies where a geometry carries it and ignores otherwise. Lower-level `createBatchedGlyphGeometry` batches need a new geometry for text content changes; use high-level `TextBatch` for live `setText`, `setTexts`, `add`, and `remove`.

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
| `DomTextChangeReason`                           | Reason passed to `onChange`: `'init' \| 'rebuild' \| 'reflow'`.                                                                                                                     |
| `DomTextLayoutEngine`                           | Layout engine name: `'range'` or `'pretext'`.                                                                                                                                       |
| `FontStyleSnapshot`                             | One captured font style, keyed for atlas sharing across identical styles.                                                                                                           |
| `GlyphBreak`                                    | Where a line may break before a glyph: `'none'`, `'soft'`, or `'hard'`.                                                                                                             |
| `GlyphLayout`                                   | One placed glyph: origin, advance, clip, colour, stagger sequence, and depth.                                                                                                       |
| `GlyphRequest`                                  | One font-style/character or whole emoji-sequence pair the atlas must contain, with optional `rotation` (`90 \| -90`) and `shaping` metadata.                                        |
| `GlyphSlot`                                     | One baked slot: UV window, plane box, metrics, optional support box, and colour flag.                                                                                               |
| `RasterAtlas`                                   | Transient Canvas 2D mask and optional RGBA colour band consumed by `buildSdfAtlas`. Coverage is the mask's alpha, not its colour.                                                   |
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
| `TextAnchor`                                    | Anchor origin inside the captured box (`'bottom-left'`, `'center'`, `'top-right'`, …, or `[x, y]`).                                                                                 |
| `TextBatchChangeReason`                         | Reason passed to `TextBatch` `onChange`: `'init' \| 'setText' \| 'add' \| 'remove'`.                                                                                                |
| `TextBatchItem`                                 | Item descriptor for `TextBatch` (`text`, placement, `anchor`, `css`, `cssClass`, `visible`).                                                                                        |
| `TextBatchOptions`                              | Configuration object for `TextBatch.create()` (`billboard`, `sizeAttenuation`, `anchor`, `onChange`, etc.).                                                                         |
| `TextBatchStats`                                | Retained statistics exposed as `TextBatch.stats`.                                                                                                                                   |
| `TextBillboardMode`                             | GPU billboarding mode (`boolean \| 'y'`).                                                                                                                                           |
| `TextBlockLayout`                               | Per-block wrap metrics that `reflowSnapshot` re-wraps from, including `direction` and `vertical` flags.                                                                             |
| `TextClass`                                     | Class names accepted by `Text` / `DomText` string helpers (`string \| readonly string[]`).                                                                                          |
| `TextCss`                                       | Inline CSS properties accepted by `Text` / `DomText` string helpers.                                                                                                                |
| `TextDecorationLayout`                          | One solid decoration's line type, color, thickness, and local offset.                                                                                                               |
| `TextFill`                                      | Callback building a linear RGBA TSL graph for glyph interiors.                                                                                                                      |
| `TextFillContext`                               | Glyph UVs, local position, per-pixel colour, colour weight, and drawable index.                                                                                                     |
| `TextOptions`                                   | Constructor options for `Text` (`DomTextOptions` plus `renderer`, `css`, `cssClass`, `parent`).                                                                                     |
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
- Ligatures between shaped clusters (such as Latin fi) need `textShaping: 'browser'`, arbitrary OpenType features are unsupported, and the Pretext engine draws code points one by one. Vertical text does not reflow, and upright glyphs centre their em box rather than read the font's vertical metrics.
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

Serve over HTTPS in production, await `renderer.init()`, guard SSR (`DomText.create()` is browser-only), and inspect the active backend.

## Comparison with other 3D web text libraries

The RTX 5060 Laptop and Radeon 780M ran the same four workloads from the raw Noto Sans font on one Windows laptop (`2026-12-09`, AMD Ryzen 7 250, Chrome `158.0.8127.108`). Ultra-text automatically generated each atlas on the CPU and rendered through WebGPU. For 200 static HUD labels, the first completed frame took 113.8 ms on the RTX and 107.7 ms on the Radeon. Steady frame completion took 62.4 µs on the RTX and 612.5 µs on the Radeon. The HUD used 491.8 KiB of tracked resident GPU memory on either device. The [side-by-side benchmark](./benchmarks/vs-ecosystem/README.md#live-atlas-selection-on-the-rtx-5060-laptop-and-radeon-780m) includes three-blocks, Troika, glyph, and forced CPU and GPU atlas controls.

`ultra-text` renders browser HTML/CSS and loaded fonts directly—zero offline bake or font-file fetch—in 1 draw call per subtree. Compared head-to-head on [`benchmarks/vs-ecosystem`](./benchmarks/vs-ecosystem/README.md) (`2026-12-10`, headless Chrome `158.0.8127.108`, Apple M3 Max / macOS `27.2.1`, `three` `0.188.0-dev.29c99f4`, Noto Sans Regular, `1,000`-glyph & `10,000`-glyph paragraphs, `200` HUD & `200` 3D moving labels, `3200×2400` RGBA8 sRGB, frozen `dist/` `.js` sha256 `d145626f6ba4dbab`): W1 cold (`C1` HTTP-cached font & `C2` preloaded, `n=10`), W2 updates (`n=30`), W3 relayout (`n=32`), W4 steady (`n=8` rounds; shared machine flagged on `E1`/`E3` for the host IDE's desktop compositor baseline while `E2` measures isolated GPU pass timestamps), W5 GPU memory, and W6 zoom come from `reports/bench-final-1210/vs-eco-full/`, scaling (`P-10k`, `L-3d`) from `reports/bench-final-1210/vs-eco-scale/`, and bundles from `payload.js` (`2026-12-10`). `three-mesh-ui` and drei `<Html>` were not measured.

Against the wider ecosystem (`2026-12-10` `vs-eco-full` / `vs-eco-scale`, `docs-7lib-hud` / `docs-7lib-l3d`, `break`, plus the `2026-12-03` 26-arm run for `MU-msdf`, `FG-sdf`, `TX-slug`): `ultra-text` holds the least GPU memory across every scene. With SDF that is `0.35 MiB` (`356 KiB`) for a 1,000-glyph paragraph (`0.63 MiB` / `646 KiB` W1 peak), under every SDF and MSDF library (next: three-blocks `0.85 MiB`, lettra `0.88 MiB`, glyph `1.44 MiB`, troika `2.04 MiB`), and `673 KiB` (`0.66 MiB`) for 10,000 glyphs (next: three-blocks `1,321 KiB`); with Slug it is `0.12 MiB` (`125 KiB`) at 1k and `582 KiB` (`0.57 MiB`) at 10k, under glyph's Slug (`0.24` / `1.97 MiB`) and three-text (`0.46 MiB` at 1k). It downloads `69.4 kB` br (`DomText + Text`, `47.1 kB` br `ultra-text/vanilla`) with no font file, against `163–170 kB` for the pre-baked MSDF libraries, `258 kB` for troika and `767 kB` for glyph. On 200 flat labels it ties three-blocks' `BatchedMSDFText` for lowest CPU per frame (`0.013 ms` vs `0.013 ms` in 7-library M3 Max, `0.012` vs `0.013 ms` in `--full`; troika `BatchedText`: `0.134`–`0.143 ms`). Its first frame, `24.1 ms` `C1` / `20.8 ms` `C2`, comes ahead of every library tested on `P-flat`, beating @foxglove/three-text (`50.3 ms`), three-text (`51.6 ms`), troika (`53.4 ms` `C1` / `24.8 ms` `C2`), glyph (`73.6 ms` `C1` / `49.6 ms` `C2`), three.js text shapes (`99.8 ms`), and even pre-baked `three-blocks` (`22.6 ms` `C2` / `24.5 ms` `C1`; same-session `n=9` `19.9` vs `22.6 ms` `C2`, note 1 under the table), while `-baked` / `-resume` drop further to `16.3` / `12.8 ms` `C2` (`20.9` / `16.9 ms` `C1`). On `P-10k` `C2`, live `U-sdf` leads the entire field (`26.0 ms` vs `three-blocks` `29.0 ms`, `troika` `37.6 ms`, `glyph` `67.5 ms`). With 200 moving 3D labels (`L-3d`) drawn as one batched mesh (`createBatchedGlyphGeometry`), `ultra-text` leads steady CPU (`0.025 ms` vs three-blocks `0.028 ms` in 7-lib M3 Max and `0.025` vs `0.027 ms` in `--full`, troika `BatchedText` `0.145–0.150 ms`, glyph `0.244–0.245 ms` and 200-object routes `0.382–0.415 ms`), steady `E2` GPU (`0.062 ms` vs `0.065 ms`), and VRAM (`503 KiB` vs `969 KiB`); its `C2` first frame (`27.9 ms` live, `19.9 ms` `-baked`, `13.5 ms` `-resume`) trails `three-blocks` (`22.2 ms`) live and leads with `-baked` and `-resume`. Head-to-head stress & fidelity scenarios vs `three-blocks` (`B1–B10` in [`benchmarks/vs-ecosystem/README.md`](./benchmarks/vs-ecosystem/README.md#break-suite-b1b10)) cover unseen Unicode (`42/42` vs `9/42`), 500-label overflow (`4,606/4,606` vs `615/4,606`), multi-span CSS & overflow clipping (`U-sdf` 5/5 features in 2 draws vs 1/5 in 14 draws), 50k-glyph scale (`U-sdf` `38.75` vs `48.68 ms` TTFF, `0.152` vs `0.199 ms` E2, `2,079` vs `2,857 KiB`), 10k edits/relayouts (`1.92×`–`3.56×` faster), GPU motion (`4.7×` less CPU), and 80× zoom accuracy.

```text
GPU frame time · 1,000 glyphs (3200×2400, E2 GPU pass — lower is faster)
  ultra-text SDF               ██████████ 0.062 ms · 1 draw  (0.057 ms clear + 0.005 ms text; 0.086 ms E1)
  @pmndrs/glyph MSDF           ████████████ 0.074 ms · 2 draws (0.057 ms clear, 0.017 ms net; 0.101 ms E1)
  ultra-text Slug (vector)     ████████████████████ 0.127 ms · 1 draw  (0.057 ms clear + 0.070 ms net; 0.157 ms E1)
  troika Text (WebGL2)         ██████████████████████ 0.135 ms · 1 draw  (0.126 ms clear, 0.010 ms net; 0.123 ms E1)
  @pmndrs/glyph Slug (vector)  ███████████████████████ 0.143 ms · 2 draws (0.057 ms clear + 0.086 ms net; 0.176 ms E1)

200 HUD labels · CPU per frame (lower is faster)
  ultra-text SDF (1 capture)   █ 0.012 ms · 1 draw  (0.100 ms E1, 0.064 ms E2 GPU)
  troika BatchedText           ███████████ 0.134 ms (11.1×) · 1 draw  (0.139 ms E1, 0.173 ms E2 GPU)
  @pmndrs/glyph MSDF ×200      ████████████████ 0.218 ms (17.9×) · 2 draws (0.221 ms E1, 0.079 ms E2 GPU)
  troika 200 Text (unbatched)  1.689 ms (139×) · 200 draws (1.692 ms E1, 0.143 ms E2 GPU)

First frame · 1,000 glyphs, cold load (C1, HTTP-cached font + init — lower is faster)
  ultra-text SDF               ███████ 24.1 ms  (20.8 ms C2 preloaded; 16.3 / 12.8 ms -baked / -resume)
  ultra-text Slug (TTF)        █████████ 32.1 ms  (26.4 ms C2 preloaded)
  troika Text                  ████████████████ 53.4 ms  (24.8 ms C2 preloaded)
  @pmndrs/glyph MSDF           ██████████████████████ 73.6 ms  (49.6 ms C2 preloaded)
  @pmndrs/glyph Slug           ████████████████████████ 81.6 ms  (56.4 ms C2 preloaded)

Resize / re-wrap · 1,000 glyphs (480–720 px cycle — lower is faster)
  ultra-text reflow()          █████████████ 1.37 ms  (0.06 ms ready; approx. greedy wrap)
  ultra-text CSS + rebuild()   ███████████████ 1.64 ms  (0.44 ms ready)
  @pmndrs/glyph MSDF           ████████████████████ 2.11 ms  (0.62 ms ready)
  @pmndrs/glyph Slug           ███████████████████████ 2.39 ms  (0.59 ms ready)
  troika Text                  ████████████████████████ 2.54 ms  (1.26 ms ready)

Resident GPU memory · 1,000 glyphs (lower is leaner)
  ultra-text Slug (TTF)        ██ 0.12 MiB  (125 KiB)
  @pmndrs/glyph Slug (ASCII)   ███ 0.24 MiB  (247 KiB)
  ultra-text SDF (96 px R8)    ████ 0.35 MiB  (356 KiB; 646 KiB / 0.63 MiB W1 GPU peak)
  @pmndrs/glyph MSDF (ASCII)   █████████████████ 1.44 MiB  (1,473 KiB)
  troika Text (slab + canvas)  ████████████████████████ 2.04 MiB  (2,084 KiB)

Bundle size · JS + Wasm, min + gzip (lower is smaller)
  troika Text                  ██ 42.1 kB  (36.7 kB br; +221.2 kB br latin.ttf)
  ultra-text/vanilla           ██ 53.0 kB  (47.1 kB br; +0 B font on WOFF2 pages)
  ultra-text/slug              ██ 59.7 kB  (52.8 kB br)
  ultra-text (DomText + Text)  ███ 78.4 kB  (69.4 kB br; +0 B font on WOFF2 pages)
  @pmndrs/glyph                ████████████████████████ 623.1 kB (102.6 kB br JS + 391.8 kB br Wasm; +.font.glb)
```

|                                      | `ultra-text` (SDF)                                                                                                   | `ultra-text` (Slug)                                                                                       | `@pmndrs/glyph` 0.1.0                                                                                                                        | `troika-three-text` 0.53.1 (drei `<Text>`)                                                         |
| :----------------------------------- | :------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| three.js renderer                    | `WebGPURenderer`; raw WebGPU through `ultra-text/vanilla`                                                            | `WebGPURenderer`; raw WebGPU through `ultra-text/slug-vanilla`                                            | `WebGPURenderer` (classic `WebGLRenderer` unsupported)                                                                                       | classic `WebGLRenderer` only (GLSL through `onBeforeCompile`)                                      |
| Fonts                                | whatever the page loaded (WOFF2, variable, system fonts, colour emoji); no bake step                                 | runtime font outlines or zero-file Canvas 2D glyph trace; no offline bake step                            | a `.font.glb` from its CLI (Noto Sans ASCII, 132 glyphs: 3.1 s, 1.55 MB, 294.5 kB br dual / 272.8 kB br MSDF) or runtime bake; no WOFF/WOFF2 | a `.ttf`/`.otf`/`.woff` URL (`.woff2` throws); missing characters load from a CDN                  |
| Layout                               | the browser's own CSS layout (Range) or Pretext                                                                      | the browser's own CSS layout (Range) or Pretext                                                           | its own shaping and layout (HarfRust in Wasm)                                                                                                | its own layout in a worker                                                                         |
| First frame, 1k glyphs (C1 / C2) [1] | **24.1 ms** C1 / **20.8 ms** C2 GPU (`34.7 ms` C2 CPU; `16.3 / 12.8 ms` C2 `-baked` / `-resume`)                     | 32.1 ms C1 / 26.4 ms C2 TTF (`45.6 ms` C2 traced)                                                         | 73.6 ms C1 / 49.6 ms C2 MSDF; 81.6 ms C1 / 56.4 ms C2 Slug                                                                                   | 53.4 ms C1 / 24.8 ms C2                                                                            |
| First frame, 10k glyphs (C2) [1]     | **26.0 ms** GPU                                                                                                      | 33.7 ms TTF                                                                                               | 67.5 ms MSDF, 76.2 ms Slug                                                                                                                   | 37.6 ms                                                                                            |
| First frame, 200 HUD / 3D labels [1] | **30.5 ms** C1 / **25.9 ms** C2 HUD (`20.4 / 13.1 ms` `-baked` / `-resume`); **27.9 ms** C2 3D batched (`67.7` ×200) | 1 capture over all 200 (HUD)                                                                              | 100.4 ms C1 / 74.1 ms C2 HUD; 73.8 ms C2 3D                                                                                                  | 57.3 ms C1 / 26.3 ms C2 `BatchedText` (**25.5 ms** 3D); 70.0 ms C1 / 40.2 ms C2 200 `Text`         |
| Edit 10 letters already drawn [2]    | **1.80 ms** GPU (`0.50 ms` ready), **1.68 ms** CPU                                                                   | 2.36 ms TTF (`0.77 ms` ready), 2.38 ms traced                                                             | 2.69 ms MSDF, 2.96 ms Slug                                                                                                                   | 2.58 ms                                                                                            |
| Edit adding a never-drawn letter [2] | 1.88 ms GPU (`0.87 ms` ready), 1.87 ms CPU, **1.79 ms** with `extraGlyphs` (**1.78 ms** `-baked`)                    | 2.46 ms TTF (`0.82 ms` ready), 3.69 ms traced                                                             | 2.49 ms MSDF, 2.92 ms Slug (baked ahead)                                                                                                     | 3.15 ms                                                                                            |
| Edit 1 of 200 HUD labels [2]         | **1.71 ms** (`0.31 ms` ready)                                                                                        | 1 capture per subtree                                                                                     | 3.03 ms                                                                                                                                      | 2.27 ms (`BatchedText`), 4.01 ms (200 `Text`)                                                      |
| Width change, 1,000 glyphs [2]       | **1.37 ms** with `reflow()` (`0.06 ms` ready; 0.032 ms CPU only); **1.64 ms** CSS + `rebuild()`                      | 2.13 ms TTF, 2.14 ms traced with CSS + `rebuild()`                                                        | 2.11 ms (MSDF), 2.39 ms (Slug)                                                                                                               | 2.54 ms                                                                                            |
| Frame, 1,000 glyphs / 160 px [3]     | **0.062 ms** / **0.062 ms** E2 GPU (`0.086` / `0.092 ms` E1; `0.013 ms` CPU)                                         | 0.127 ms / 0.104 ms E2 GPU (`0.157` / `0.143 ms` E1; `0.014 ms` CPU)                                      | 0.074 / 0.084 ms E2 GPU (`0.101` / `0.111 ms` E1 MSDF); 0.143 / 0.147 ms E2 (`0.176` / `0.190 ms` E1 Slug)                                   | 0.135 ms / 0.130 ms E2 (`0.123` / `0.118 ms` E1; `0.003 ms` CPU)                                   |
| Frame, 10,000 glyphs [3]             | **0.090 ms** E2 GPU (`0.117 ms` E1; `0.012 ms` CPU)                                                                  | 0.446 ms E2 GPU (`0.475 ms` E1; `0.014 ms` CPU)                                                           | 0.157 ms E2 (`0.999 ms` E1, `0.996 ms` CPU MSDF); 0.493 ms E2 (`1.360 ms` E1, `1.357 ms` CPU Slug)                                           | 0.170 ms E2 (`0.160 ms` E1; `0.003 ms` CPU)                                                        |
| Frame, 200 HUD / 3D labels [3]       | **0.064 ms** E2 (`0.100 ms` E1, **0.012 ms** CPU HUD); **0.062 ms** E2 (`0.102 ms` E1, **0.025 ms** CPU 3D batched)  | 1 draw per subtree                                                                                        | 0.079 ms E2 (`0.221 ms` E1, `0.218 ms` CPU HUD; `0.249 ms` E1, `0.244 ms` CPU 3D; 2 draws)                                                   | 0.143 ms E2 (`1.692 ms` E1, `1.689 ms` CPU, 200 `Text`); 0.173 ms E2 (`0.139 ms` E1 `BatchedText`) |
| Draw calls, paragraph / 200 HUD      | **1 / 1**                                                                                                            | **1 / 1**                                                                                                 | 2 / 2 (double-sided text in two passes)                                                                                                      | 1 / 200 (1 with `BatchedText`)                                                                     |
| GPU memory, 1k / 10k glyphs [4]      | **0.35 MiB** / 0.66 MiB (`0.63 MiB` GPU peak; `0.35 MiB` CPU peak)                                                   | **0.12 MiB** / **0.57 MiB** TTF (`0.16 MiB` traced at 1k)                                                 | 1.44 / 2.87 MiB MSDF, 0.24 / 1.97 MiB Slug (ASCII bake)                                                                                      | 2.04 / 2.19 MiB (1.04 MiB 256-glyph RGBA slab & buffers + 1.00 MiB generator canvas at 1k)         |
| Zoom 10× / 100× [5]                  | sharp / soft SDF stems (`textBackend: 'windfoil'` also analytic)                                                     | **exact quadratic curves** at 100×                                                                        | MSDF keeps corners; Slug exact                                                                                                               | sharp / corners round                                                                              |
| Outline and drop shadow              | on every backend                                                                                                     | on every backend (SDF underlay)                                                                           | MSDF only                                                                                                                                    | outline with blur and offset, inner stroke                                                         |
| Colour emoji                         | **yes**, the browser's own                                                                                           | **yes**, SDF colour companion                                                                             | not yet (roadmap)                                                                                                                            | monochrome                                                                                         |
| JS + Wasm + font, min+gzip           | 78.4 kB `DomText + Text` (69.4 kB br; 102.3 kB full root; **53.0 kB** vanilla) + **0 B** font on WOFF2               | +19.1 kB lazy (+17.5 kB br; `ultra-text/slug`: 59.7 kB, 52.8 kB br; vanilla: **48.9 kB**, **43.6 kB** br) | 623.1 kB (102.6 kB br JS + 391.8 kB br Wasm; 1,224.6 kB `runtime-bake`) + `.font.glb` (272.8 kB br `--msdf` / 294.5 kB br dual)              | 42.1 kB `Text` (36.7 kB br; 44.3 kB `BatchedText` + `preloadFont`) + 221.2 kB br `latin.ttf`       |

1. Cold authoring call → first frame GPU completion (`n = 10`). `C1` times the HTTP-cached font load + init + first frame (`U-sdf` `24.1 ms` vs `TB-msdf` `24.5 ms`, `T-text` `53.4 ms`, `G-msdf` `73.6 ms`; prepared `U-sdf-baked` `20.9 ms`, `U-sdf-resume` `16.9 ms`); `C2` preloads fonts beforehand (`U-sdf` `20.8 ms`: `4.05 ms` layout + `4.54 ms` GPU atlas + `6.5 ms` submit; `U-slug` `26.4 ms`: `3.92 / 3.58 / 11.6 ms`). Paired alternating `C2` runs (`n=9` M3 Max, `n=6–8` Samsung, `n=4–6` iPhone with `--spin 150` and fresh Safari web processes) gave `U-sdf` `19.85 ms` vs `TB-msdf` `22.59 ms` on `P-flat`, `25.32` vs `28.74 ms` on `P-10k`, and `25.41` vs `TB-batch` `22.20 ms` on `L-hud` (Apple M3 Max); `26.56` vs `28.80 ms` (`P-flat`), `28.15` vs `38.59 ms` (`P-10k`), `32.01` vs `29.06 ms` (`L-hud`), and `33.81` vs `29.62 ms` (`L-3d`) on Samsung SM-S942Z (Chrome 158); and `38.72` vs `28.69 ms` (`P-flat`), `47.59` vs `28.15 ms` (`L-hud`), and `49.15` vs `38.66 ms` (`P-10k`) on iPhone 12 Pro Max (Mobile Safari 26.6.2).
2. Mutation → GPU completion (`n = 30` edits, `n = 32` width changes). `U1` (`1.80 ms` `U-sdf`, `0.50 ms` ready; `1.68 ms` `U-sdf-cpu`) leads all engines; `U2` unseen Cyrillic (`U-sdf` `1.88 ms` e2e / `0.87 ms` ready, `U-extra` `1.79 ms`, `U-slug` `2.46 ms`, `U-sdf-baked` `1.78 ms`). `reflow()` avoids DOM reads (`0.032 ms` standalone CPU median; `1.37 ms` end-to-end / `0.06 ms` ready vs `1.64 ms` CSS + `rebuild()`).
3. Whole `3200×2400` frame batches (`E1`, `n = 8`), `E2` GPU timestamps (`0.062 / 0.062 / 0.064 ms` on `P-flat` / `D-160` / `L-hud`), `E3` `ioreg`. Net text cost (`E2` net) over empty clear (`0.057 ms` WebGPU, `0.126 ms` WebGL2) on `P-flat`: `0.005 ms` (`ultra-text` SDF) vs `0.010 ms` (`troika`) and `0.017 ms` (`glyph` MSDF); on tilted `P-tilt` (`0.070 vs 0.139 ms` E2), `U-sdf` (`0.013 ms` net) and `troika` (`0.012 ms` net) both sit below the `0.020 ms` clear-noise floor while WebGPU clear keeps `ultra-text` whole frames faster. On `P-10k`, `U-sdf` (`0.117 ms` E1 / `0.012 ms` CPU / `0.090 ms` E2) is `8.51×` faster E1 and `80.65×` lower CPU than `G-msdf` (`0.999 / 0.996 ms`), and ahead of `TB-msdf` (`0.100 ms` E2). On `L-hud`, `troika` 200 `Text` is CPU-bound (`1.689 ms` CPU/frame, 200 draws) vs `0.012 ms` `U-lab-A`.
4. Post-renderer GPU allocations: `U-slug` `125 KiB` (`0.12 MiB`); `U-sdf` `356 KiB` (`0.35 MiB` resident, `646 KiB` / `0.63 MiB` W1 GPU peak, `356 KiB` CPU peak); `glyph` ASCII bake `1,473 KiB` (`1.44 MiB` MSDF) / `247 KiB` (`0.24 MiB` Slug); `troika` `2,084 KiB` (`2.04 MiB`: `2048×128` 256-glyph RGBA slab + buffers `1.04 MiB` + generator canvas `1.00 MiB`).
5. Verified on `shots/zoom-grid.png` (`"Rag Kerning quartz 0.5% Ж"` at 1×/10×/100× vs Chrome DOM).

Three.js's own routes, without a text library, measured in `2026-12-02` (`U-sdf` reproduced at `40.1 ms` `C1`, `G-msdf` at `76.3 ms` and `T-text` at `83.8 ms`) and refreshed for 7-library M3 Max steady on `2026-12-10`: **text shapes** (`FontLoader` + `ShapeGeometry`, 12 segments per curve, a Latin-only typeface JSON) take `99.8 ms` to a first frame, `3.66 MiB` of GPU memory, `0.175 ms` CPU per frame for 200 flat labels (`0.382 ms` 3D; 200 draws) and `11.0 kB` br to download; a **canvas texture** (2D canvas text at the device pixel ratio on a plane, `2026-12-02`) takes `25.3 ms` for one block but `146.5 ms` for 200 labels, `6.26 MiB` (plus `4.7 MiB` in the canvas itself), `0.235 ms` CPU per frame for 200 labels and `0.1 kB` br, and blurs once magnified. Arms `X-shape` and `C-canvas` in [`benchmarks/vs-ecosystem`](./benchmarks/vs-ecosystem/README.md).

Six more three.js text libraries: **three-blocks** 1.0.0 (`2026-12-10` same-session runs alongside `ultra-text` for `three-blocks/msdf-text`, while `three-blocks` 1.0.0 also ships `three-blocks/text` DOM line sync and `three-blocks/experimental/runtime-sdf-text`, measured in the Windows live-GPU comparison at its default `256 px` SDF glyphs = `32.28 MiB`), **lettra** 0.3.0 (`2026-12-10` 7-library M3 Max steady + `2026-12-03` C1; ships `lettra bake` CLI and composable TSL `wipe`/`scramble` effects, unbatched 200 meshes), **three-msdf-text-utils** 1.5.0, **@foxglove/three-text** 0.6.1, **three-text** 0.6.5 (`2026-12-03`), and **three-spritetext** 1.10.0 (`2026-12-10` 7-library M3 Max steady + `2026-12-03` C1). `three-blocks/msdf-text`, `three-msdf-text-utils`, and `lettra` draw MSDF text from an atlas baked ahead of time (`159 kB` br JSON+PNG). They hold `0.85`, `1.12` and `0.88 MiB` of GPU memory against `0.35 MiB` (`356 KiB`) and download `164`, `170` and `163 kB` br against `69.4 kB`; live `U-sdf` (`20.8 ms` `C2` / `24.1 ms` `C1`; `16.3` / `20.9 ms` `-baked`; `12.8` / `16.9 ms` `-resume`) now leads even pre-baked `three-blocks` (`22.6` / `24.5 ms`), `lettra` (`24.8 ms` `C1`), and `three-msdf-text-utils` (`28.3 ms` `C1`) on cold 1k and 10k (`26.0` vs `29.0 ms` `C2`) first frames. `three-blocks`' `BatchedMSDFText` ties `U-lab-A` on 200 flat HUD labels (`0.013` vs `0.013 ms` CPU in 7-lib M3 Max; `0.013` vs `0.012 ms` in `--full`), leads 3D cold first frame (`22.2 ms` `C2` vs live `U-lab-batch 27.9 ms`, `19.9 ms` `-baked`, `13.5 ms` `-resume`), and trails `U-lab-batch` on 3D steady CPU (`0.025` vs `0.027–0.028 ms`), steady E2 (`0.062` vs `0.065 ms`), and VRAM (`503` vs `969 KiB`); lettra and three-msdf-text-utils spend `0.286` and `0.300 ms` per frame on 200 flat labels (`0.415` / `0.445 ms` 3D). In `2026-12-03`, **@foxglove/three-text** 0.6.1 took `50.3 ms`, `4.18 MiB`, `4.0 kB` br and `0.770 ms`; **three-text** 0.6.5 took `51.6 ms`, `0.46 MiB`, `371 kB` br and `0.697 ms`; and **three-spritetext** 1.10.0 holds `25.80 MiB` VRAM, `2.6 kB` br, `0.208 ms` CPU on 200 flat labels (`0.409 ms` 3D, `29.3 ms` `C1`), and blurs on zoom (see [fairness notes](./benchmarks/vs-ecosystem/README.md#fairness-notes) for `three-msdf-text-utils` mipmaps/default stroke, `@foxglove/three-text` r187 shims/double-sRGB, and `three-text` Knuth-Plass-only wrapping and `25 MiB` per-`Text` textures on 200 labels). In `B1–B10` stress tests ([break suite](./benchmarks/vs-ecosystem/README.md#break-suite-b1b10)), `ultra-text` renders unbaked Unicode (`42/42` vs `9/42`), 500-label batches (`4,606/4,606` vs `615/4,606`), multi-span CSS cards (5/5 in 2 draws vs 1/5 in 14 draws), 50k paragraphs (`38.75 ms` TTFF, `0.152 ms` E2), and GPU per-glyph motion (`0.014 ms` vs `0.066 ms` CPU).

Payloads (`node benchmarks/vs-ecosystem/payload.js`, Vite 8, `es2022`, `NODE_ENV=production`, `three/*` external, `1 kB = 1,000 B`, run `2026-12-10`): `DomText + Text` `78.4 kB` gzip / `69.4 kB` brotli (`102.3 kB` gz / `89.2 kB` br full root), `ultra-text/vanilla` `53.0 kB` gzip / `47.1 kB` brotli, `ultra-text/slug` `59.7 kB` gzip / `52.8 kB` brotli, `ultra-text/slug-vanilla` `48.9 kB` gzip / `43.6 kB` brotli (`+19.1 kB` gz / `+17.5 kB` br Slug lazy increment). Qualitative feature notes verified directly against each pinned package's source and type declarations (10 Dec 2026); see [glyph](https://github.com/pmndrs/glyph) and [troika](https://github.com/protectwise/troika/tree/main/packages/troika-three-text) upstream. Reproduce: `pnpm build`, `cd benchmarks/vs-ecosystem && npm ci && node payload.js && node run.js --full`.

## Demo and documentation

- [`/`](https://ultra-text.makio.io/) — WebGPU typography gallery showcase built on lower-level stages.
- [`/demo`](https://ultra-text.makio.io/demo) — side-by-side HTML vs SDF / Slug / Windfoil / 3D emoji demo (`DomText`).
- [`/text-effects`](https://ultra-text.makio.io/text-effects) — CPU/GPU atlas selection, custom animated TSL fills, outlines, and drop shadows.
- [`/docs`](https://ultra-text.makio.io/docs) — MIT written docs (with interactive 3D toggle), [`/docs-r3f`](https://ultra-text.makio.io/docs-r3f), [`/docs-tres`](https://ultra-text.makio.io/docs-tres), [`/docs-vanilla`](https://ultra-text.makio.io/docs-vanilla), [`/skills`](https://ultra-text.makio.io/skills).

## Development

Node 22.23.2 (`.node-version`), pnpm 12.3.4, TypeScript 7 (`typescript` aliases TS 6 for eslint).

| Command               | Purpose                                                                                  |
| --------------------- | ---------------------------------------------------------------------------------------- |
| `pnpm test`           | Run Vitest unit suite.                                                                   |
| `pnpm typecheck`      | Type-check browser and Node configs.                                                     |
| `pnpm lint`           | Run ESLint (`--max-warnings 0`).                                                         |
| `pnpm build`          | Build ESM modules + `.d.ts` into `dist/`.                                                |
| `pnpm check:examples` | After building, type-check the quick start and Agent Skill examples against the package. |
| `pnpm check`          | Run formatting, lint, types, coverage, builds, size & package QA.                        |

See [`AGENTS.md`](https://github.com/Makio64/ultra-text/blob/main/AGENTS.md) for invariants and scoped verification.

## Built by Makio64 · Commercial support

Created and maintained by [David Ronai (Makio64)](https://makio.io)
([X](https://x.com/makio64) · [LinkedIn](https://www.linkedin.com/in/davidronai/)).

`ultra-text` is MIT-licensed and free for personal and commercial projects. Need a custom WebGPU
or Three.js interactive experience, graphics R&D, performance audit, or priority integration
support for your studio? Reach out via [makio.io](https://makio.io) or
[ultra-text.makio.io/connect](https://ultra-text.makio.io/connect).

## License

The library (`src/` and the published package) and its documentation are [MIT](./LICENSE)
© David Ronai: use them freely, including to build your own scenes. Windfoil-derived
preprocessing and shader portions are Apache-2.0; see
[third-party notices](./THIRD_PARTY_NOTICES.md). The Glyph-derived SDF effect composition and
the Slug-derived coverage evaluator are MIT licensed with their upstream notices included.

The showcase site has a separate license. Its gallery, HTML/SDF and text-effects scenes, with
their code, shaders, models, artwork and copy, are © 2026 David Ronai, all rights reserved;
see [`/licenses/site.txt`](https://ultra-text.makio.io/licenses/site.txt).
