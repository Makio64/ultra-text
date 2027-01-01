# ultra-text: HTML & CSS text rendering for Three.js WebGPU

[![CI](https://github.com/Makio64/ultra-text/actions/workflows/ci.yml/badge.svg)](https://github.com/Makio64/ultra-text/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/ultra-text)](https://www.npmjs.com/package/ultra-text)
[![License: MIT](https://img.shields.io/badge/license-MIT-2f81f7.svg)](./LICENSE)

**Real HTML & CSS, rendered as live 3D WebGPU text in 1 draw call.**

`ultra-text` turns marked HTML or a CSS-styled string into 3D text for Three.js
`WebGPURenderer` and TSL, React Three Fiber (R3F), TresJS (Vue), and Three.js-free WebGPU engines.
The browser handles layout, webfonts, colour emoji and right-to-left text. Keep the original
HTML accessible and render [Simplified and Traditional Chinese, Japanese and Thai](#language-support)
with the fonts you already use on the page.

[Live HTML/3D Demo](https://ultra-text.makio.io/demo) ·
[3D Gallery](https://ultra-text.makio.io/) ·
[Measure your device](https://ultra-text.makio.io/demo#performance) ·
[Docs](https://ultra-text.makio.io/docs) ·
[中文 · 日本語 · ภาษาไทย](#language-support) ·
[Agent Skill](#using-a-coding-agent) ·
[Benchmarks](#comparison-with-other-3d-web-text-libraries) ·
[Changelog](https://github.com/Makio64/ultra-text/blob/main/CHANGELOG.md)

[![The ultra-text WebGPU gallery](https://ultra-text.makio.io/og.png)](https://ultra-text.makio.io/)

The browser measures the text (`Range`, or lazy Pretext Canvas layout) and `ultra-text` returns a
retained `THREE.Group` (or packed typed arrays from `ultra-text/vanilla`).

- **One draw call for a plain SDF paragraph.** The renderer reuses the geometry without
  reading the DOM every frame. Observers rebuild it when content, size or fonts change.
  Use `reflow()` to wrap it to a new width without a DOM read.
- **Fast counters and scene changes.** [Tabular layout](#fast-counters) reuses measured
  digit positions. [Prepare static text](#prepare-static-text-before-a-scene-opens) to
  move work ahead of a transition. See the [device measurements](#when-preparation-and-tabular-layout-help)
  and [library comparisons](#comparison-with-other-3d-web-text-libraries).
- **Two text backends:** a single-channel SDF atlas generated at runtime on the GPU or CPU, or
  analytic **Slug** curves that stay sharp at any zoom. `textBackend: 'auto'` picks between them
  and falls back to SDF on WebGL2.
- **Small download** for live text. A production Vite build importing `DomText` and `Text`
  loads **74.6 kB** Brotli of static JavaScript, excluding Three.js. The standard GPU
  encoder ships with the entry. Colour probing and retained edits load on demand. See [budgets](#requirements-and-budgets).
- **Browser-matched ink, TSL shaders on top:** `tone` matches the browser's font weight. Add
  custom TSL `fill`/`vertex` hooks, `motion`, blurred or CSS-captured `outline`/`dropShadow`, CSS
  decorations, inline SVG, and colour emoji.
- **Coding agents** can start with the [bundled Agent Skill](./skills/ultra-text/SKILL.md)
  for the installed version. It includes working examples and guides by renderer.

## Install

For Three.js, React Three Fiber or TresJS, keep a single copy of Three.js. The default
for development and testing is r188. Existing apps on r187 are supported.

```sh
npm install ultra-text three@0.188
npm install --save-dev @types/three@0.188  # TypeScript, same minor as three
```

For raw WebGPU, install just `npm install ultra-text`. The vanilla entries have no Three.js
runtime dependency. Their shared declarations reference Three.js types, so for full
TypeScript declaration checks install `@types/three@0.188` as a dev dependency.

### Choose an example

| I want to…                            | Start with                                                                          | Guide                                                           |
| ------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Mirror live HTML or style a string    | `DomText` or `Text` from `ultra-text`                                               | [Quick start](#quick-start) · [Strings](#string-text-with-css)  |
| Update a timer or measurement         | `Text` with `extraGlyphs`                                                           | [Live readout](#dynamic-text-and-reflow)                        |
| Render many billboard labels          | `TextBatch` from `ultra-text`                                                       | [Batching](#batched-labels--gpu-billboarding-textbatch)         |
| Update many numeric counters          | `TextBatch` with `layout: 'tabular'` and `setTexts()`                               | [Fast counters](#fast-counters)                                 |
| Render Chinese, Japanese or Thai      | `DomText` with the language and fonts set in HTML                                   | [Language examples](#language-support)                          |
| Use Slug alone in Three.js            | `DomSlug` or `SlugText` from `ultra-text/slug`                                      | [Three.js and TSL](./skills/ultra-text/references/three-tsl.md) |
| Use React Three Fiber or TresJS       | Copy the component for your framework                                               | [React and Vue](./skills/ultra-text/references/frameworks.md)   |
| Use a custom WebGPU engine or TypeGPU | `ultra-text/vanilla` for SDF data or `ultra-text/slug-vanilla` for a glyph pipeline | [Raw WebGPU](./skills/ultra-text/references/vanilla-webgpu.md)  |
| Play fixed captions in WebGPU         | `ultra-text/vanilla` to bake and `ultra-text/sdf` to play                           | [Prebaked captions](#prebaked-webgpu-captions)                  |
| Draw static text with the least code  | `DomText` or `Text` from `ultra-text/mini`                                          | [Static text](#static-text-with-ultra-textmini)                 |

### Using a coding agent

Point your agent at `node_modules/ultra-text/skills/ultra-text/SKILL.md` after installation.
The guide and references ship with the package. To register that exact version with a
compatible agent, run the following from your app.

```sh
npx skills add ./node_modules/ultra-text
```

You can also install the skill from GitHub with `npx skills add Makio64/ultra-text`.
Both commands install only the skill. The React and Vue guides link to hosted starter files.

See also [llms.txt](https://ultra-text.makio.io/llms.txt) and the
[integration instructions](https://ultra-text.makio.io/integrations/AGENTS.md).

### Requirements and budgets

- ESM only (`require()` unsupported), Canvas 2D, font-loading APIs, `Range`, and
  `ResizeObserver`/`MutationObserver` (unless `observe: false`).
- Three.js r187 or later (`>=0.187.0`; r187 and r188 are tested) with `WebGPURenderer` (classic `WebGLRenderer` is
  unsupported). Three-free engines use `ultra-text/vanilla`, `ultra-text/slug-vanilla` or, for prebaked captions,
  `ultra-text/sdf` (`three` optional).
- `atlasMode: 'auto'` falls back to CPU EDT on WebGL2 or unsupported GPU limits (verified across
  Chromium, Firefox, and Safari/WebKit); `textBackend: 'auto'` selects hybrid Slug + SDF on WebGPU
  and falls back to `'sdf'` on WebGL2, while explicit `windfoil`/`slug` require WebGPU unless
  `fallback: 'sdf'` is set.
- There are no required runtime packages. The optional Canvas layout engine bundles the
  Pretext functions it uses and loads them only when you request `layoutEngine: 'pretext'`.
- `pnpm size` budgets the public entry at 85 kB minified with Brotli, excluding Three.js
  and separately budgeted features. In the CI directory layout the entry measures **84.4 kB**. This
  includes GPU encoding and upload. Retained SDF updates cost 4.0 kB,
  colour rasterization 2.8 kB and `TextBatch` 14.7 kB. See `package.json` for every limit.
  The Vite figure above counts static imports for two exports in an ES2022 production
  build. Importing only `DomText` takes 73.5 kB in one response
  ([how it is measured](benchmarks/first-visit/README.md)). Total transfer depends on the
  backend, features and bundler.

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

Run this TypeScript module in the browser after the heading mounts. It sets up the camera
so one scene unit equals one CSS pixel. If you already have a scene, reuse its renderer
and render loop. Set `pixelsPerUnit: 100` for a scene where 100 CSS pixels span one unit.
Call `dispose()` when leaving the page or unmounting the example.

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
```

The default observers handle text, inline style and class changes. Call `await text.rebuild()`
after edits if you set `observe: false`, or when an external stylesheet changes without
triggering an observer. On unmount, call `text.removeFromParent()` and `text.dispose()` to
release GPU resources, observers and the owned DOM node. The root exports the types
`TextOptions`, `TextCss` and `TextClass`.

## Batched labels & GPU billboarding (`TextBatch`)

`TextBatch` requires WebGPU. Its compatibility mode, which older Android phones get, is enough.
On WebGL2 use individual `Text` objects.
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
- **Large batches**: each text has a hidden label in the page, which screen readers read, in index
  order. With `layout: 'tabular'` these labels do not follow changed digits. After the first 250,
  labels sit in groups of 250, so that an edit lays out the group of the changed label and not the
  whole batch. Style labels with `cssClass`, not by their place (`>`, `:nth-child`, `+`, `~`). A
  CSS counter that starts after the first 250 labels, or restarts there with `counter-reset`
  instead of `counter-set`, gives screen readers wrong numbers. Three seconds after the last text
  change, a batch with the default layout frees memory that only a rebuild needs.
- **Properties & defaults**: exposes `count`, `mesh`, `stats` (`TextBatchStats`), and `atlasTexture`.
  Defaults match `DomText` except `anchor: 'center'`, `motion: { mode: 'none' }`, and
  `castShadow: false`. `billboard?: boolean | 'y'` and `sizeAttenuation?: boolean` are also
  supported directly on `SdfTextMaterial`.

### Moving large batches

Reuse a flat `Float32Array` of xyz triples. Call `batch.setPositions(xyz)` when everything
moves. When only a few labels move, pack just their triples in index order. For example,
to move labels 7 and 940 in an existing batch of 1,000 labels, allocate these arrays once.

```ts
const ids = new Uint32Array([7, 940])
const xyz = new Float32Array([0, 2, 0, 5, 3, 0])

function onPositionChange(x7: number, x940: number) {
  xyz[0] = x7
  xyz[3] = x940
  batch.setPositions(xyz, ids)
}
```

Large, unchanged dense packets of ordinary positions can skip the transform upload.
Nearby updates can share a write, while
sparse edits can use separate ranges. Use `setTexts()` only when the strings change.

### Fast counters

Create the batch once on WebGPU. Reserve all ten digits and use a font with equal digit
widths. Format a score as `String(score).padStart(5, '0')` to keep five digits as it grows
from 0 to 99,999. When new data arrives, send only the changed labels in one `setTexts()` call.

```ts
import { TextBatch } from 'ultra-text'

const counters = await TextBatch.create(
  renderer,
  [
    { text: '00042', position: [-50, 0, 0] },
    { text: '00190', position: [50, 0, 0] },
  ],
  {
    layout: 'tabular',
    extraGlyphs: '0123456789',
    css: 'font: 20px/24px monospace; color: white',
  },
)
scene.add(counters)

// One update from the data source
await counters.setTexts([
  [0, '00043'],
  [1, '00191'],
])

// Allocate once and reuse for both labels.
const positions = new Float32Array([-50, 0, 0, 50, 0, 0])

// Call from your render loop before drawing the scene.
function moveScores(seconds: number) {
  const offset = 8 * Math.sin(seconds)
  positions[1] = offset
  positions[4] = -offset
  counters.setPositions(positions)
}
moveScores(performance.now() / 1000)
```

`layout: 'tabular'` reuses measured positions for eligible single-line ASCII digits.
The batch checks the font, digit widths, digit pairs, styles, bounds and atlas coverage.
If one edit needs measuring, the whole group uses the default DOM layout. A decimal
point or a sixth digit can trigger that fallback. If you often update free-form labels
alongside the counters, a separate batch keeps those edits independent at the cost of
an extra draw call.

To move one label, call `counters.setPosition(0, x, y, z)`. To move several together,
reuse a flat buffer with one XYZ triple per label. The example moves the two scores
in opposite directions without reading the DOM or measuring text again.

For a subset, pass a starting label index as the second argument or supply one index
per triple. When the scoreboard leaves the scene, call `counters.removeFromParent()`
and `counters.dispose()`.

## Prebaked WebGPU captions

At build time, pass styled caption elements to `bakeSdfLines` from `ultra-text/vanilla`. It creates a single binary file with one shared monochrome atlas, fixed layouts and source indices for revealing each line. Import `decodeBakedSdf` and `createVanillaSdfPipelineAsync` from `ultra-text/sdf` in the player. A prepared batch draws into your render pass and accepts a source character cutoff, including spaces across line wraps. The player needs neither Three.js nor a live DOM capture. Keep interactive controls and accessible text in HTML.

For Three.js scene labels with a shared atlas, import `collectDomSnapshot`, `rasterizeGlyphAtlas`,
`buildSdfAtlas`, `createBatchedGlyphGeometry` and `SdfTextMaterial` from `ultra-text/three-sdf`.
This entry keeps the high-level DOM controllers and vector rendering modules out of the initial
module graph, including when a browser loads ES modules directly.

For a typewriter effect in HTML, import `createTextReveal` from `ultra-text/sdf`. Call `const offsets = createTextReveal(text)` once per line. At step `n`, use `offsets[n]` as the UTF-16 end offset for a DOM range or `text.slice(0, offsets[n])`. A step counts one Unicode code point, including whitespace. Combining marks and joined emoji appear together.

See the [baking and playback guide](https://github.com/Makio64/ultra-text/blob/main/docs/baked-sdf.md) for a complete example.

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

No Three.js dependency (**54.6 kB** brotli / **61.6 kB** min+gzip for `DomText + Text`):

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
`updateDecorationInstances`, `layoutSignatureOf`, `snapGlyph`, `resolveDomTextTone`,
`bakeSdfLines`, `createVanillaSdfPipeline` and `createVanillaSdfPipelineAsync` (a ready pipeline for
monochrome text, live or [prebaked](#prebaked-webgpu-captions)), `createGlyphReveal`, and
`createTextReveal`.

### Slug-only entries (`ultra-text/slug` and `ultra-text/slug-vanilla`)

Both WebGPU curve entries exclude SDF code. In a production Vite build with `DomText` and `Text`,
`ultra-text/slug` takes **59.3 kB** Brotli (67.0 kB gzip) and the Three.js-free
`ultra-text/slug-vanilla` **46.2 kB** Brotli (52.0 kB gzip). The
[payload table](benchmarks/results/payload.csv) compares a 1.6 candidate with other libraries.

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

One Slug text has room for about 130 to 380 different Chinese characters, fewest in serif fonts, and
throws beyond that: split longer text, or use SDF text.

**TypeGPU:** a TypeGPU root's device runs `ultra-text/slug-vanilla` as is. The MIT
[`UltraText.ts`](https://ultra-text.makio.io/integrations/typegpu/UltraText.ts) starter captures
HTML once and records the glyphs in your TypeGPU pass with `text.draw(pass, { mvp, ... })`, and
[`hooks.ts`](https://ultra-text.makio.io/integrations/typegpu/hooks.ts) writes Three.js `fill`
and `vertex` hooks as `'use gpu'` functions through `@typegpu/three`. See the
[TypeGPU guide](https://ultra-text.makio.io/docs-vanilla#typegpu).

### Static text with `ultra-text/mini`

Use `ultra-text/mini` for a static card or label. Each instance draws one Three.js mesh on
`WebGPURenderer` with WebGPU or its WebGL2 fallback. Both classes use the browser's fonts and
need no separate font file, bake step or renderer argument.

With Vite targeting ES2022, the Brotli-compressed bundle adds about 0.6 kB for `Text`, 1.4 kB
for `DomText` or 1.6 kB for both, excluding Three.js.

| Named export | Draws                                                                                                                        |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `DomText`    | Text from an HTML element with the page's wrapping, fonts, sizes, colours, kerning, right-to-left layout and joined scripts. |
| `Text`       | A centred string in one CSS font and one colour. `\n` starts a new line.                                                     |

```ts
import { DomText, Text, type TextOptions } from 'ultra-text/mini'

// One CSS pixel is one world unit. The origin is the element's bottom-left corner.
const card = new DomText(document.querySelector<HTMLElement>('#card')!)
card.scale.setScalar(0.01)

// Choose the font size in device pixels, then scale the mesh to fit the scene.
const options: TextOptions = { font: '600 64px Inter', color: '#ffcc00' }
const label = new Text('Hello', options)
label.scale.setScalar(0.01)
label.position.set(1, -0.5, 0) // below the card

await Promise.all([card.ready, label.ready])
scene.add(card, label)
```

Both constructors accept `MeshBasicNodeMaterial` options such as `opacity` or `side`. They reserve
`colorNode` and `transparent` for drawing the letters. `DomText` reads colours from the page and
has no `color` option. Keep the element laid out and use `clip-path: inset(100%)` to hide it
visually. `Text` requires the CSS `font` shorthand in its `TextOptions`.

After changing the element or `label.text`, await the corresponding mesh's `rebuild()`. Call
`dispose()` on each mesh when done. To draw the same text twice, create two instances. Cloning
is unsupported. If a web font fails to load, both use the fallback font and `Text` logs a warning.

Use the root `ultra-text` entry for live updates, motion, shadows, outlines, underlines,
strikethrough, lighting, batching or vertical text. The static meshes have these limits.

- **Emoji** take the colour of the text, and blue, green and black ones nearly vanish. With U+FE0E
  after it, a sign such as ✔ or ❤ draws as plain text.
- **Gradient text** does not show when its `color` is `transparent`. With
  `-webkit-text-fill-color: transparent` it shows in its plain `color`.
- **Hidden text** can still appear. `DomText` ignores CSS `opacity`, `visibility: hidden` and clipping.
  Text cut by `overflow` or an ellipsis shows in full, and so does text in a closed `<details>`.
- **HTML text nodes** are the only source for `DomText`. It skips `::before` text, list markers,
  form values and automatic hyphens. Text in web components, inline SVG and MathML is missing or wrong.
- **Ligatures** stay together in `DomText` for ff, fi, fj, fl, ffi and ffl. Other ligatures split.
  Use the icon's own character in the HTML for icon fonts. `font-stretch`, `font-variant-numeric`
  (such as `tabular-nums`), `font-feature-settings`, `font-variation-settings`, `all-small-caps`,
  `::first-letter` and `::first-line` have no effect. Set the weight of a variable font with
  `font-weight`. An Arabic word split by an inline element loses its joins.
- **Capitalisation** follows English rules for `text-transform`. Write Turkish and Greek capitals in
  the HTML, and `SS` for ß in Safari. With `capitalize`, keep inline elements around whole words.
- **Positioning** depends on the element's layout. Avoid CSS `transform` or `zoom` that scales or
  rotates it. In Chrome and Firefox, `<ruby>` text sits too far left.
- **Resolution** for `DomText` reaches 4 times the CSS size or 256 px per letter. Very long texts
  are a little coarser from about 450 different Arabic words, 250 Hindi words or 1,000 Chinese
  characters. `Text` stays sharp up to the font size you pass. Keep its texture under 8,192 px
  per side, about 290 letters in a line at 64 px.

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
- **Observers & atomic rebuilds**: root resizes, subtree mutations, font loads and the end of
  size or grid track transitions trigger coalesced updates (pass `observe: false` for manual `rebuild()`). Rebuilds hash snapshots directly,
  skip identical content after DOM read, abort superseded work, stage replacements safely, and swap
  only when ready (`onError` catches observer errors).
- **Idempotent `dispose()`**: cancels in-flight work, disconnects observers, and frees owned
  resources without touching renderer, scene, DOM, or `sharedAtlas`.

### Early GPU warmup and static HUDs

Leave `atlasMode` at its default, `'auto'`, for live text. Three.js can build the first
monochrome SDF atlas on the CPU while the GPU draws the scene. This avoids compiling the
GPU encoder for masks up to 1,048,576 texels with padding up to 12 and no mipmaps. Larger
masks, colour layers, shapes and high-quality text still use the GPU when available.
On Apple WebGPU devices that support fragment storage, standard text can sample the small
atlas from a buffer to shorten shader compilation. The public atlas texture remains available.
See `text.stats.atlasMode` for the encoder used.

The Three.js and `ultra-text/vanilla` entries retain the existing CPU distance transform
on Windows RTX 5060 Laptop and Radeon 780M devices. When Chrome hides the model, the
selection uses NVIDIA Blackwell or AMD RDNA 3. The broader cold CPU selection applies
only to the Three.js entry. Explicit `'cpu'` and `'gpu'` requests keep their own encoders.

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

If your app has time before it needs the text, start GPU preparation as soon as the renderer
is ready. For example, the HUD above can overlap setup with the font request.

```ts
await renderer.init()
const font = document.fonts.load('16px "HudFont"')
DomText.prewarmGpu(renderer, { atlasMode: 'auto' })
await font
const hud = await DomText.create(renderer, hudElement)
hudScene.add(hud)
```

With `atlasMode: 'auto'`, warmup skips small cold atlases that may use the CPU.
Pass the text's `quality` and `padding` if customized. The optional `expectedTexels` hint
selects which GPU pipeline to prepare. Calling `prewarmGpu(renderer)` without options
still explicitly prepares the GPU and influences subsequent automatic atlas selection.
On repeat visits, cached GPU pipelines can beat a fresh CPU build. If your app has time
during font loading, compare that explicit warmup against the default on your target devices.
Passing `atlasMode: 'cpu'` to warmup does nothing. To force an encoder for the actual
build, set `atlasMode` on the text itself.

String `Text` starts preparing its own SDF atlas pipelines automatically when its initial
layout waits on web fonts. It skips this work for a shared atlas, CPU mode and analytic
backends. The call to `prewarmGpu` is optional for `DomText` and returns synchronously.

`renderBundle` is independent of warmup. It lets WebGPU replay the draw commands of a
mostly static HUD and keeps text edits available through the usual APIs. Use it for a dedicated
HUD scene or pass. Three.js renders bundles separately from the scene's ordinary transparent
objects, so objects that need to interleave with text should share the ordinary render path.

### Prepare static text before a scene opens

Use `prepareSdfText` when the final HTML, fonts and CSS are available ahead of time.
Prepare once on the renderer that will display the text, then create independent Three.js
groups synchronously. For editable or observed content, use `DomText.create`.

```ts
import { prepareSdfText } from 'ultra-text'

const source = document.querySelector<HTMLElement>('#title')!
await document.fonts.ready
const title = await prepareSdfText(renderer, source, { quality: 'high' })

// When the scene opens
const copy = title.create()
scene.add(copy)
title.dispose() // Retire the capture when no more copies are needed.

// When the scene closes
copy.removeFromParent()
copy.dispose()
```

Preparation moves capture, atlas generation and geometry construction earlier. It still
costs time and GPU memory. The first draw may compile shaders. When the camera, lights
and environment are ready, create the copy early and call
`await renderer.compileAsync(copy, camera, scene)` before `scene.add(copy)`. This lets you
compile the copy while the current scene stays visible.

Each group has its own transform and visibility. Treat its geometry, materials and atlas
as read-only. Dispose each copy and the owner. Resources stay alive until the last reference
is released. A supplied `sharedAtlas` stays yours to dispose. Capture again after a change
to the source, layout or fonts. Static copies have no observer, motion, selection overlay,
reflow or render bundle.

### Start from a saved atlas

Drawing the letters is part of a first frame. When you know them in advance, for example for
labels, make their atlas once and save it next to your fonts.

On a page with your fonts and CSS, put every letter you need in `#letters`. Include each font,
weight, style and set of font features. For fonts with optical sizes, include each size too.

```ts
import { buildSdfAtlas, collectDomSnapshot, rasterizeGlyphAtlas } from 'ultra-text'

const element = document.querySelector<HTMLElement>('#letters')!
await document.fonts.ready
const raster = await rasterizeGlyphAtlas(document, collectDomSnapshot(element).requests)
const atlas = await buildSdfAtlas(renderer, raster, { mode: 'cpu' })
const { width, height, pxRange, bakeSize, texture } = atlas
const glyphs = [...atlas.glyphs.values()]

download('letters.json', JSON.stringify({ width, height, pxRange, bakeSize, glyphs }))
download('letters.bin', (texture.image as ImageData).data)
atlas.dispose()

function download(name: string, data: BlobPart) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([data]))
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
```

In the app, load both files and pass the atlas to the text for `#label` as `sharedAtlas`.

```ts
import { DomText, type GlyphSlot, type SdfAtlas } from 'ultra-text'
import { DataTexture, LinearFilter, RedFormat } from 'three/webgpu'

const [letters, texels] = await Promise.all([
  fetch('/letters.json').then((response) => response.json()),
  fetch('/letters.bin').then((response) => response.arrayBuffer()),
])
const texture = new DataTexture(new Uint8Array(texels), letters.width, letters.height, RedFormat)
texture.minFilter = texture.magFilter = LinearFilter
texture.needsUpdate = true

const sharedAtlas: SdfAtlas = {
  ...letters,
  texture,
  glyphs: new Map(letters.glyphs.map((slot: GlyphSlot) => [slot.key, slot])),
  mode: 'cpu',
  dispose: () => texture.dispose(),
}
const label = document.querySelector<HTMLElement>('#label')!
const text = await DomText.create(renderer, label, { sharedAtlas })
scene.add(text)
```

A text that needs a letter the atlas lacks makes its own atlas, as it would without one. Save the
atlas again when a font changes. Use it with web fonts, since system fonts differ between
computers, and without emoji, whose colours are in a second texture. `quality: 'high'` needs an
atlas with mipmaps, which this recipe does not make. Dispose the text when you remove it, and
call `sharedAtlas.dispose()` after the last text that uses it.

### Keep the compile hint in your bundle

ultra-text marks modules used on the first frame with `//# allFunctionsCalledOnLoad`. Chrome 136
and later compile them on a background thread while they load. Other browsers read a comment.
Bundlers drop the line. This Vite plugin puts it back.

```ts
// vite.config.ts
import { defineConfig, type Plugin } from 'vite'

const compileHint: Plugin = {
  name: 'compile-hint',
  apply: 'build',
  generateBundle: {
    // Last, because Chrome reads the hint on the first line only.
    order: 'post',
    handler(_options, bundle) {
      for (const chunk of Object.values(bundle)) {
        if (chunk.type !== 'chunk') continue
        if (!chunk.moduleIds.some((id) => /\/node_modules\/(ultra-text|three)\//.test(id))) continue
        chunk.code = `//# allFunctionsCalledOnLoad\n${chunk.code}`
        if (chunk.map) chunk.map.mappings = `;${chunk.map.mappings}`
      }
    },
  },
}

export default defineConfig({ plugins: [compileHint] })
```

## Dynamic text and reflow

For one live readout, create a `Text` object once and update it when the displayed value
changes. For example, two samples of 16.61 and 16.62 ms both display as 16.6 ms. The
second sample can skip the edit entirely.

```ts
import { Text } from 'ultra-text'

const readout = await Text.create('0.0 ms', {
  renderer,
  css: 'font: 20px/24px monospace; color: white',
  extraGlyphs: '0123456789',
  anchor: 'center',
})
scene.add(readout)

function showLatency(ms: number) {
  const next = `${ms.toFixed(1)} ms`
  if (next !== readout.text) readout.text = next
}

showLatency(16.61)
```

The default observer picks up the edit. `extraGlyphs` reserves the digits in the initial
atlas so the first appearance of a new digit can reuse it. Keep the default
`atlasMode: 'auto'` for live SDF text. Check `readout.stats.atlasMode` to see which
encoder ran. The GPU draws the text in either case.

If the value already lives in HTML, use [`DomText`](#quick-start) with the same
`extraGlyphs` and update the source element. For several numeric labels, use
[batched counters](#fast-counters). For independent objects with a known set of glyphs,
you can supply one `sharedAtlas`. An object that needs a missing glyph builds its own atlas.

For fast width-only re-wrapping, pass the width in local units (`cssWidth / pixelsPerUnit`).
At the default scale of 1, 560 CSS pixels is 560 units. At the framework starters' scale
of 100, call `domText.reflow(5.6)`. Update the CSS width as well to keep it on the next rebuild.

```ts
const domText = await DomText.create(renderer, source, { reflowable: true })
domText.reflow(560)
```

`reflow()` preserves `text-align` and `text-align-last` (`left`, `center`, `right`, `justify`,
`start`/`end`), matches Chrome within 0.04 px (`0.06 px` justify) across 200–560 px tests, and
recomputes stagger in place. Left-aligned,
unclipped SDF paragraphs reuse their layout across widths that preserve the same line breaks, and
the direct reflow module loads lazily only when `reflowable: true` is set.

Lines end where Chrome ends them: at spaces, after hyphens and dashes, between CJK characters and
between the words of Thai, Lao, Khmer and Burmese (found with `Intl.Segmenter`). Headings,
paragraphs, list items, `<br>` and kept newlines inside one block keep their breaks, distances and
indents, and RTL blocks reflow from their right edge. Raised text stays on its line, and text in a
padded box keeps its distance from the text around it. It is a block-flow pass, so call `rebuild()`
after CSS changes, for flex and grid rows whose boxes move with the width, buttons and other inline
blocks of several words, spaces inside `white-space: nowrap`, breaks from `::before` or `::after`,
soft hyphens, `overflow-wrap`, `word-break: break-all`, Japanese punctuation that Chrome narrows at
a line's edge, mixed bidi, ruby, floats, positioned text and vertical text. A paragraph keeps one
line pitch, and backgrounds keep their captured boxes.

Both SDF (`DomText`) and analytic (`slug`/`windfoil`) instances patch new unseen glyphs
in-place after their first miss:

- On the first miss, SDF atlases allocate headroom (`1.5–2.6×` on small texts) and append new text
  glyphs into free rows. New fonts, colour or SVG glyphs, atlas overflow and explicit
  `rebuild({ atlas: true })` trigger full rebuilds. The vanilla entry also rebuilds the atlas.
- Analytic instances allocate compact buffers on creation and add headroom on the first
  miss. See the [U2 measurements](benchmarks/README.md#reading-the-results) for edits
  that introduce new glyphs.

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
metrics/scratch caches within a capture. Compare `stats.layoutReadMs` with the same source
and fonts to choose an engine for your workload.

For large `white-space: pre` monospace blocks (`1.6.0+`), `range` also uses self-verifying
`1/64 px` grid chunking and CSS `StyleGuard` per-class span caching, falling back transparently to
exact per-glyph `Range` measurement whenever a probe or style rule disagrees (so output stays
bit-identical). To stay on this fast path on large code or log trees, measure character width and
set container `width` / position before assigning `innerHTML`, keep exact pixel `line-height` (no
CSS multi-column — fold in a vertex shader instead), emit flat direct-child
`<span class="...">text</span>` tokens (no per-token `style`/`data-*` or positional/sibling CSS
selectors), and pass `rectSelector: ':not(*)'`, `includeRootBackground: false`, and
`observe: false` when static or shader-driven. For mobile/iOS and zoomed browsers, also set
`-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none` on off-screen
`DomText` containers, prefer an integer pixel `line-height` (e.g. `20px`) to avoid iOS WebKit
fractional line-height quantization (`19.5px → 19.0px`), and normalize shader-folded row/cell pitch
from measured `<pre>` height and character advance instead of asserting
`height === rows * cssLineHeight`. On an Apple M3 Max in Chrome `158.0.8127.108`
WebGPU (Cathedral of Code replay, `1,001,975` glyphs across `39,780` rows in one `<pre>`),
`layoutReadMs` dropped from `1,935.1 ms` (`1.5.0`) to `177.6 ms` (`1.6.0`, `10.9×`), with
`94.7×` fewer `Range` box reads (`996,023 → 10,520`), `563×` fewer `getComputedStyle` calls
(`64,742 → 115`), total `DomText.create` `2,077.8 → 330.8 ms` (`6.3×`), and `8/8` GPU
attributes SHA-256 bit-identical.

### Language support

#### Chinese 中文, Japanese 日本語 and Thai ภาษาไทย

[Try the HTML and 3D demo](https://ultra-text.makio.io/demo?sample=languages&textBackend=sdf) ·
[See the interactive guide](https://ultra-text.makio.io/docs#languages) ·
[Compare iPhone and Windows renders](./benchmarks/languages/README.md)

![Simplified Chinese, Traditional Chinese, Japanese and Thai rendered with ultra-text on iPhone Safari](./benchmarks/languages/iphone.png)

These four lines describe flowers blooming in a garden. Set `lang` on each line so the
browser can choose regional glyphs and line breaks. Use a font that covers the script
on your target devices or load a webfont. The library bundles no fonts.

With the default Range capture, the same character (for example, **骨**) can have
separate atlas entries for Chinese and Japanese. The active font and browser determine
whether the forms actually differ. As in HTML, `lang` also picks the font behind a generic
name such as `sans-serif`. A new language on `<html>` itself shows with the next edit or
`rebuild()`. For small or angled text, compare
[`quality: 'high'` at four sizes on iPhone](./benchmarks/languages/README.md#small-type).

```html
<section id="garden">
  <div data-text-block lang="zh-Hans">清晨，花园里的花开了。</div>
  <div data-text-block lang="zh-Hant">清晨，花園裡的花開了。</div>
  <div data-text-block lang="ja">朝の庭に花が咲きました。</div>
  <div data-text-block lang="th">เช้านี้ดอกไม้บานในสวน</div>
</section>
```

```css
#garden {
  position: absolute;
  clip-path: inset(100%);
  width: min(400px, 100%);
  box-sizing: border-box;
  padding: 12px 24px;
  font: 26px/48px sans-serif;
  color: #13285a;
  -webkit-text-size-adjust: none;
  -moz-text-size-adjust: none;
  text-size-adjust: none;
}
#garden :lang(zh-Hans) {
  font-family: 'PingFang SC', 'Microsoft YaHei', sans-serif;
}
#garden :lang(zh-Hant) {
  font-family: 'PingFang TC', 'Microsoft JhengHei', sans-serif;
}
#garden :lang(ja) {
  font-family: 'Hiragino Sans', 'Yu Gothic', Meiryo, sans-serif;
}
#garden :lang(th) {
  font-family: Thonburi, 'Leelawadee UI', Tahoma, sans-serif;
}
```

Use an empty scene and the centered camera from the [quick start](#quick-start).
The clipped HTML remains measurable and accessible. The iPhone capture uses the
default Range layout and SDF renderer.

```ts
import { DomText } from 'ultra-text'

renderer.setClearColor(0xffffff)
const garden = document.getElementById('garden')
if (!garden) throw new Error('Missing #garden')
await document.fonts.ready
const text = await DomText.create(renderer, garden, { textShaping: 'auto', anchor: 'center' })
scene.add(text)
```

Thai vowel and tone marks stay with their base letter, as in **นี้**. The default observer
rebuilds the text on resize. With `observe: false`, call `await text.rebuild()` after changing
the CSS width. The faster `reflow()` finds Thai word boundaries with `Intl.Segmenter`. For
limits on Japanese punctuation at line breaks, see [Dynamic text and reflow](#dynamic-text-and-reflow).

#### Shaping and line breaks

The default `textShaping: 'auto'` uses the browser to draw shaped clusters.

- Combining marks, Indic and Southeast Asian syllables, conjoining Hangul jamo and the joining
  scripts (Arabic, Syriac, N'Ko, Mongolian…) are captured as shaped clusters: a syllable, a
  grapheme with its marks, or a connected piece of a word is one glyph, drawn by the browser in
  its direction, language and spacing. Other text stays one glyph per code point, so reflow,
  per-glyph motion and incremental rebuilds keep working. SDF, Windfoil and Slug draw them alike.
- Brackets in horizontal RTL text are mirrored, RTL blocks reflow from their right edge, and CJK
  lines break between ideographs, kana and Hangul with basic kinsoku rules (`rtlReflow`,
  `cjkLineBreaking`; Range engine). `word-break: keep-all` keeps Korean words whole. Thai, Lao,
  Khmer and Burmese lines break between words, as in the browser.
- Letters follow the font settings of the page: `font-variant`, `font-feature-settings`,
  `font-variation-settings`, and the letters that a font with optical sizes, such as `system-ui` on
  a Mac, has for small text. Firefox draws the font's default letters. On macOS, each size from
  19 to 28 px can need a separate set of `system-ui` glyphs. Fallback characters such as Chinese
  ideographs and emoji share glyphs across those sizes.
- Icon fonts that turn words into pictures, `diagonal-fractions` and other letters that change with
  their neighbours need `textShaping: 'browser'`.
- Vertical writing (`writing-mode: vertical-rl`, `vertical-lr`, `sideways-rl`, `sideways-lr`, with
  `text-orientation`) is captured in columns: CJK upright, other scripts turned, corner commas
  and full stops in their vertical forms. Reflow leaves vertical blocks as captured: resize them
  through `rebuild()`.
- Text with more different characters than an atlas holds, about 300 in Chinese or Japanese at the
  default sizes, is baked smaller instead of failing (`adaptiveBakeSize`). Large type gets slightly
  rounder corners from it; a larger `maxAtlasSize` (`4096`) keeps it sharper.

`textShaping: 'none'` draws every code point alone, as earlier releases did, and
`cjkLineBreaking: false` and `rtlReflow: false` opt out of the line rules. For whole shaped lines
(including ligatures between clusters, such as Latin fi), change the example to
`textShaping: 'browser'`. This loads the whole-run shaper on demand and requires Range layout
and SDF (Windfoil needs `fallback: 'sdf'`). Wide runs use atlas tiles. Resize via `rebuild()`
to refresh the captured line breaks. Emoji sequences stay
whole on both layout engines; SDF emoji keep browser colours (`colorGlyphs: 'none'` for
silhouettes). Legacy `reshape(text)` turns shaped
clusters off and cannot be combined with browser shaping. A custom `outlineProvider` with no SDF
fallback, and `DomSlug`'s, gets code points, which it can draw, unless `textShaping: 'auto'` is
set.

## Web fonts

Text waits for its web fonts much as a page does. A font that fails, or does not answer within 3
seconds, is replaced by its CSS fallback, and a console warning names the family. `DomText`,
`Text`, `TextBatch` and the Slug and vanilla classes draw their text again once the page's fonts
have finished loading (with `observe: false`, call `rebuild({ atlas: true })`). One-shot functions
such as `prepareSdfText`, `rasterizeGlyphAtlas` and `buildVanillaSlugAtlas` keep the fallback: call
them again. `bakeSdfLines` writes a file to keep, so it rejects if a font fails.

You do not have to await `document.fonts.ready` first, as the examples here do: a new text waits
for its fonts and is laid out in them. The Three.js `DomText` classes wait for the fonts they use,
the other classes, and a text whose own font failed, for every font the page is loading. No font
holds a text back for more than 3 seconds. `document.fonts.ready` has no time limit, so a server
that never answers holds it for ever.

## Matching the browser

Because browsers blend glyph coverage on sRGB values while 3D scenes blend in linear light, `tone` (on by default for live text in all backends, not for [prebaked captions](#prebaked-webgpu-captions)) adjusts coverage arithmetically in shader with zero extra texture reads or draws:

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
- **`backdrop` resolution**: uses captured rects / opaque ancestor background; falls back to black-on-white defaults on transparent canvas overlays, `Text`, or `SdfTextMaterial` unless `tone.backdrop` is set. Translucent ink weights as browser-blended, and so do the see-through parts of emoji and bitmap SVGs, which keep their own hue where the backdrop is unknown; other colour glyphs, SVG paints, outlines, and shadows keep exact coverage. SDF text bakes the font outline (`threshold: 0.5`, `stemDarkening: 0`) so weight comes from `tone` alone.

### Pixel snapping

`pixelSnap: true` (default `false`) aligns captured lines to whole device pixel rows and glyph origins to quarter pixels below 162 device px/em for flat 1:1 DOM overlays (`reflow()` re-snaps; recapture if moved sub-pixel).

### Multisampled targets

Windfoil automatically pads glyph quads on 4× MSAA targets to keep edge sample coverage (+30% fragments at 8 px/em, +4.5% at 64 px/em on Noto Sans).

### TRAA and motion blur

Text, its backgrounds and underlines, `TextBatch` and vector shapes write their motion to
Three.js's `velocity` output, so text that stands still stays sharp under TRAA and motion blur.
The vectors follow the object and the camera. Motion inside the text (`motion`, a `vertex` hook,
a moved label) is not part of them, and labels that face the camera can be a few pixels off while
the camera turns.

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
- One backdrop serves the whole capture, for the weight of text and the see-through parts of emoji; split regions over distinct backgrounds. `'macos'` CPU-atlas dilation is approximate and clips below ~10 device px/em at default padding.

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
| `maxProjectedEmPx`      | unset                | Positive, finite upper bound on the largest projected em in framebuffer pixels for `textBackend: 'auto'`. Omit it when zoom or scale is unknown.                                                                                                                                                                                          |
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
| `adaptiveBakeSize`      | `true`               | Reduce the bake size down to 16 px if the atlas overflows. This can happen with many optical sizes or more than about 300 different Chinese or Japanese characters. Set `false` to reject the build instead.                                                                                                                              |
| `padding`               | `12`                 | Glyph slot padding and SDF pixel range; minimum `2`.                                                                                                                                                                                                                                                                                      |
| `maxAtlasSize`          | `2048`               | Maximum atlas dimension. Raise it to keep text sharp when many glyphs or optical sizes share an atlas. If the glyphs do not fit even at 16 px, the build rejects. Text, monochrome SVG shapes and colour glyphs pack in rows of their own.                                                                                                |
| `renderBundle`          | `false`              | Replay the generated draws in a WebGPU render bundle for a dedicated static HUD pass.                                                                                                                                                                                                                                                     |
| `atlasMode`             | `'auto'`             | `'gpu'`, `'cpu'`, or `'auto'` to select the encoder.                                                                                                                                                                                                                                                                                      |
| `cpuWorker`             | automatic            | Set `true` to send every CPU distance field strip to workers when available. Omit it to let the library share work with the main thread. Set `false` for main-thread encoding.                                                                                                                                                            |
| `fill`                  | —                    | TSL callback returning a linear RGBA fill inside each letter; works with every text backend and `createWindfoilShapes`.                                                                                                                                                                                                                   |
| `vertex`                | —                    | TSL callback returning a local `vec3` corner position for glyphs and text decorations; works with every text backend and `createWindfoilShapes`.                                                                                                                                                                                          |
| `tone`                  | on                   | Text ink at the weight the browser gives it, on every backend: `{ strength, backdrop, model }`, or `false` for exact coverage; see [Matching the browser](#matching-the-browser).                                                                                                                                                         |
| `outline`               | —                    | Optional outline with local-unit `width`, `blur`, `color`, and `opacity`, or `'css'` to auto-capture CSS `-webkit-text-stroke`, drawn from an SDF on every text backend.                                                                                                                                                                  |
| `dropShadow`            | —                    | Optional drop shadow with local-unit `offsetX`/`offsetY`, `blur`, `color`, and `opacity`, or `'css'` to auto-capture CSS `text-shadow`, drawn from an SDF on every text backend.                                                                                                                                                          |
| `threshold`             | `0.5`                | Sampled SDF edge threshold: the baked outline. Left unset, colour glyphs keep `0.515`, which hides the faint shading around some emoji. Text weight comes from `tone`.                                                                                                                                                                    |
| `shadowCutoff`          | `0.5`                | Coverage needed for a glyph to contribute to the shadow silhouette.                                                                                                                                                                                                                                                                       |
| `shadowFloor`           | `0.24`               | Brightness of a fully shadowed captured rectangle, from `0` to `1`.                                                                                                                                                                                                                                                                       |
| `quality`               | `'standard'`         | `'high'` uses four samples for small or angled SDF text. Plain glyphs share a mip level across the taps. Outlines and drop shadows use explicit gradients to keep edges stable.                                                                                                                                                           |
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
| `cjkLineBreaking`       | `true`               | CJK reflow breaks without artificial spaces, including across inline elements; `false` keeps only the captured breaks, as `word-break: keep-all` does for the text it applies to.                                                                                                                                                         |
| `rtlReflow`             | `true`               | Capture CSS direction and glyph widths so RTL blocks reflow from their right edge; Range engine only.                                                                                                                                                                                                                                     |
| `reshape`               | —                    | App-supplied text transformation; see [language support](#language-support) for Range constraints.                                                                                                                                                                                                                                        |
| `selectable`            | `false`              | Add `.sdf-selectable` to the source; the app supplies overlay positioning and selection CSS.                                                                                                                                                                                                                                              |
| `observe`               | `true`               | Rebuild on root resize, subtree mutation, font load and completion of size or grid track transitions.                                                                                                                                                                                                                                     |
| `signal`                | —                    | Abort initial and later builds.                                                                                                                                                                                                                                                                                                           |
| `onError`               | —                    | Handle observer-scheduled rebuild failures.                                                                                                                                                                                                                                                                                               |

</details>

`quality: 'standard'` best matches DOM text at 1:1. The four samples and mipmaps of `'high'` steady
minified or oblique SDF text. When baking an SDF atlas, `DomText` and `Text` use a finer mask for
glyphs whose CSS size in device pixels exceeds 2.5 times `bakeSize`. The size at the first bake
or an atlas rebuild determines which glyphs get this treatment. If live text grows past the
threshold, use `rebuild({ atlas: true })` to refresh it. A larger `bakeSize` still sharpens corners.
Raise `bakeSize` and `padding` together for tilted display copy and for text that a scale or a
camera enlarges later.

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

### Choosing a backend for a HUD or a zoomable scene

Keep the default SDF for small labels. For text that can fill the screen, use
`textBackend: 'auto'`. On capable WebGPU devices, the shader switches between SDF and
Slug as glyphs grow. Check `text.stats.textBackend` for the selected backend.

If one component serves both uses, give its fixed HUD a reliable upper bound.
A 20 CSS pixel font at 1:1 scale with a renderer pixel ratio capped at 2 reaches 40
framebuffer pixels per em.

```ts
const hud = await DomText.create(renderer, source, {
  textBackend: 'auto',
  maxProjectedEmPx: 40,
})
```

Include all views, headings, motion, scaling and maximum zoom. Safely below the switch
(`slug.sdfBelowPx`, then `windfoil.sdfBelowPx`, then `bakeSize`, normally 96), the
library builds only SDF and skips outline providers. The bound is a promise from your
app. Underestimating it can soften enlarged text. Omit it for unrestricted zoom or
when you need custom vector outlines at every size.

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

Identical outline containers share GPU buffers across calls; `compositing: 'shader'` builds an adaptive quadtree layer index (up to 1024 layers/artwork in 1 quad: 1.5–2.2× less GPU time on the 304-layer tiger from 256–16384 px than the old 16×16 grid, 2.02 vs 4.24 ms at max size on M3 Max, at the cost of +80 ms CPU index build / +80–160 ms cold shader compile vs per-layer `'layers'` quads).

### Inline SVG

`svg: true` (or `{ render: 'bitmap', images: true, unsupported: 'error', maxPathData }`) captures inline SVGs alongside text (requires Range layout; SVG text/filters/masks/arbitrary clips are omitted).

### Colour layers and SVG emoji

`WindfoilGlyphOutline` supports up to 1024 solid, foreground, `linear`, `radial`, or `sweep` gradient layers with optional `clipBox`. Wrap your text provider with `createSvgEmojiOutlineProvider` (Twemoji hyphenated hex cache, app-owned SVG files) to draw vector emoji on analytic backends.

## Text backends and atlas modes

- **SDF (`textBackend: 'sdf'`, default)**: `DOM → layout snapshot → Canvas glyph mask → SDF atlas → instanced geometry + TSL materials`.
  - GPU bake (`atlasMode: 'gpu'` / `'auto'`): uploads the mask once as a single-channel (`r8unorm`) copy, runs exact separable 2D Gustavson AA-EDT (`sepHorizPx12` / `sepVertPx12` for atlases `> 450k` texels; `16×16` shared-memory `sepVertStoreMain` up to `padding = 32`; tier-1 direct `textureLoad` single-pass `tiledStoreMain` for `<= 450k` texels at `padding <= 12`, saving `4–8 MiB` temp storage), generates single-pass `16×16` SPD compute mipmaps (`mipSpdMain`), applies GPU `rgba8unorm-srgb` color-band bleed (`COLOR_BLEED_WGSL`, `3.27 → 2.36 ms`), retains GPU pools on demand after the first reuse, and applies tight vertical ink-metric trimming. On Apple M3 Max / Chrome 158: **4.54 ms** GPU bake (`atlasBuildMs` in the `20.8 ms` preloaded `C2` / `24.1 ms` cold `C1` `U-sdf` run; `0.164 ms` `1024×1024 px12` kernel in `final-abba.json`), **`0.63 MiB`** (`646 KiB`) peak VRAM (**`0.35 MiB`** / `356 KiB` resident, `1712×192` atlas), `-6.8%..-22.2%` analytic contour RMSE at `px12` (`noto_latin` max byte delta vs CPU EDT `40 → 29`), and `quality: 'high'` cuts GPU cost `-37%..-44%` with `-5%..-35%` 8×8 RMSE vs Slug TTF. `sdfTrim` trims empty quad padding (~60% fewer fragments).
  - CPU bake (`atlasMode: 'cpu'` or selected by `'auto'`): exact row-striped EDT across up to 6 warm background workers (`cpuWorker: true`), reusing active row-band scratch space and exact narrow-LUT encoding for `padding <= 2` (**2.97×** Latin / **4.80×** CJK), uploading the identical R8 `DataTexture` (`17.48 ms` `atlasBuildMs` / `34.7 ms` preloaded `C2` TTFF in `2026-12-10` `vs-ecosystem`).
  - Colour glyphs (`colorGlyphs: 'emoji'` / `'all'`) share an optional sRGB RGBA band (~80 KB/emoji at `bakeSize: 96`; Apple Color Emoji max strike is 160 px on macOS). See-through ones (glass, bubbles, group opacity) keep their outline in the field and their opacity in a one-channel texture beside the band (~20 KB/emoji), made only for an atlas that has some.
- **Analytic (`'slug'` / `'windfoil'`)**: monotone-split curve buffers (`0.12 MiB` TTF / `0.16 MiB` traced for 1,000 glyphs); no atlas texture unless `outline`, `dropShadow`, or `sdf-glyphs` creates an SDF companion.

For a performance-sensitive HUD, start with `atlasMode: 'auto'`, reserve recurring characters through `extraGlyphs`, and disable shadows or motion if unused. Set `observe: false` when the application manages rebuilds.

## Public API

Import from `ultra-text`, `ultra-text/slug`, `ultra-text/vanilla`, `ultra-text/slug-vanilla`,
`ultra-text/sdf`, `ultra-text/three-sdf`, or `ultra-text/mini` only. Deep imports are unsupported.
The tables below cover the root entry. For the static `DomText`, `Text` and `TextOptions`, see
[Static text with `ultra-text/mini`](#static-text-with-ultra-textmini).

[`src/index.ts`](https://github.com/Makio64/ultra-text/blob/main/src/index.ts)
defines the root boundary, and
[`src/types.ts`](https://github.com/Makio64/ultra-text/blob/main/src/types.ts)
defines public contracts.

| Export                        | Purpose                                                                                                                     |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `DomText`, `DomSdf`           | Retained capture, atlas, geometry, observers, motion, rebuilds, and disposal.                                               |
| `prepareSdfText`              | Capture static SDF text for synchronous placement and reuse on one renderer.                                                |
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

`createBatchedGlyphGeometry(snapshots, atlas, placements, motionPadding?)` merges texts that share an atlas and a material into one instanced geometry, so the batch draws in a single call: pass one `BatchedGlyphPlacement` per snapshot, move texts later with `updateBatchedGlyphPlacement(geometry, index, placement)`, or bulk-update XYZ triples with `updateBatchedGlyphPositions(geometry, positions, startIndexOrIndices?, count?)` (the bulk update resets each affected label to unit scale and identity rotation; e.g. `updateBatchedGlyphPositions(geometry, [1, 2, 3, 4, 5, 6], [9, 2])` moves label 9 to (1, 2, 3) and label 2 to (4, 5, 6), with repeated indices taking the last position), and tighten the bounds with `refitBatchedGlyphBounds(geometry)`. Each text's placement lives in a per-text storage buffer (`sdfGroupTransforms`) indexed by a per-instance `sdfGroupIndex` attribute that every text material applies where a geometry carries it and ignores otherwise. Vertex shaders cannot read that buffer in WebGPU's compatibility mode; use `TextBatch` there, which reads a texture instead. Lower-level `createBatchedGlyphGeometry` batches need a new geometry for text content changes; use high-level `TextBatch` for live `setText`, `setTexts`, `add`, and `remove`.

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
| `PrepareSdfTextOptions`, `PreparedSdfText`      | Static capture options and an owner with dimensions, statistics, `create()` and `dispose()`.                                                                                        |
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
- Ligatures between shaped clusters (such as Latin fi) need `textShaping: 'browser'`, and the Pretext engine draws code points one by one. Vertical text does not reflow, and upright glyphs centre their em box rather than read the font's vertical metrics.
- Keep interactive form controls (`<input>`, `<textarea>`, `<select>`, `contenteditable`) and selectable text (`selectable: true` CSS overlay) in native DOM.
- CSS strokes and shadows are opt-in (`outline: 'css'`, `dropShadow: 'css'`, from the element itself); CSS gradients, filters, blend modes, masks, borders, images on boxes, CSS transforms, `::first-letter`/`::first-line`, and ancestor non-block clips are omitted. Text in a box that is folded to nothing, such as `.sr-only` or a closed accordion, is left out.
- Half-pixel line placement without `pixelSnap: true`; `tone` calibrated against Chrome on macOS only.

## Browser support

| Browser             | Status       | Notes                                                                                                                                                                                                                          |
| ------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Chrome / Edge 128+  | Tested       | Chromium WebGPU rendering checks on local hardware and SwiftShader in CI.                                                                                                                                                      |
| Firefox 141+        | Tested       | Verified on Firefox 160 WebGPU (headed Playwright `firefox-webgpu`: SDF GPU atlas, Slug, Windfoil, `auto`, color emoji, reflow, disposal, plus demo/docs/gallery).                                                             |
| Safari 26+          | Tested       | Verified on Safari 27 / iOS 26.6 WebGPU (demo, gallery, docs 3D switch); WebGL2 + CPU SDF fallback verified on Safari 27.3 (`safaridriver`) and Playwright WebKit 26.6 on macOS 15.                                            |
| Non-WebGPU browsers | SDF verified | Playwright `chromium-webgl2-fallback` and `webkit-webgpu` (macOS 15) verify `WebGPURenderer` WebGL2 fallback with `atlasMode: 'auto'` CPU EDT and `textBackend: 'auto'` / `slug.fallback: 'sdf'` / `windfoil.fallback: 'sdf'`. |

Serve over HTTPS in production, await `renderer.init()`, guard SSR (`DomText.create()` is browser-only), and inspect the active backend.

A Content Security Policy that blocks WebAssembly (a `script-src` without `'wasm-unsafe-eval'`)
does not stop the text: atlas encoding and outline tracing then run in JavaScript.

## When preparation and tabular layout help

On 13 December 2026 we compared the 1.6 candidate with npm 1.5.0 on an Apple M3 Max
and a Windows laptop with a Radeon 780M. Both ran Chrome 158, Three.js r187 and
WebGPU at 1280 × 720, DPR 1. The tests used Noto Sans and automatic atlas selection.
Times are medians in milliseconds through GPU queue completion, excluding presentation.
Each comparison interleaved 12 rounds and checked the rendered pixels.

### Updating counters

Each update edits five-digit readings in one batch of 2,000 labels. The speedup compares
[tabular layout](#fast-counters) with 1.5.0. For changing fonts, proportional text or
varying lengths, use the default layout.

In [three 480-round Radeon trials](benchmarks/README.md#sensitivity-to-execution-order),
the 20-edit default p95 changed by +3.01 ms in the original order, −3.69 ms when
we swapped versions and −0.09 ms when we shuffled the order within each block.
The shuffled 95% interval ran from −0.60 to +0.85 ms.

| GPU         | Edits | Quality  | 1.5.0 | New default | Tabular | Speedup |
| ----------- | ----: | -------- | ----: | ----------: | ------: | ------: |
| M3 Max      |    20 | Standard |  5.33 |        5.27 |    1.23 |   4.35× |
| M3 Max      |    20 | High     |  5.73 |        5.73 |    1.43 |   4.00× |
| M3 Max      |   100 | Standard |  7.83 |        7.82 |    2.01 |   3.90× |
| M3 Max      | 2,000 | Standard | 53.30 |       53.38 |   18.30 |   2.91× |
| Radeon 780M |    20 | Standard | 11.16 |       11.65 |    3.97 |   2.81× |
| Radeon 780M |    20 | High     | 11.68 |       11.29 |    4.04 |   2.89× |
| Radeon 780M |   100 | Standard | 14.48 |       14.54 |    5.30 |   2.73× |
| Radeon 780M | 2,000 | Standard | 87.45 |       84.98 |   29.35 |   2.98× |

### First display

Each trial starts with a fresh page, initialized renderer, loaded font and entry module.
[Preparation](#prepare-static-text-before-a-scene-opens) captures text before the display
timer starts. The compiled case also creates a detached copy and runs `compileAsync`
beforehand. The total columns include the work done in advance.

| GPU         | Scene        | 1.5.0 | New default | Prepared | Prepared total | Compiled | Compiled total |
| ----------- | ------------ | ----: | ----------: | -------: | -------------: | -------: | -------------: |
| M3 Max      | 200 labels   | 28.10 |       27.45 |    18.30 |          28.20 |     6.35 |          32.90 |
| M3 Max      | 1,085 glyphs | 25.65 |       25.75 |    19.70 |          26.60 |     6.40 |          30.30 |
| Radeon 780M | 200 labels   | 88.15 |       87.00 |    65.75 |          88.55 |    26.25 |          94.75 |
| Radeon 780M | 1,085 glyphs | 84.75 |       83.85 |    65.35 |          84.70 |    24.75 |          88.20 |

Compiling ahead reduced the wait at display time in all four cases. The total
columns account for preparing and compiling the text before the scene opens.

In the [24-round Mac repeat](benchmarks/results/repeat.csv), the paired median
difference from 1.5.0 was −0.60 (−1.20 to +0.10) ms for the HUD and +0.05 (−0.40 to +0.60) ms for the paragraph.
The ranges are 95% bootstrap intervals. Starting the timer
[before library import](benchmarks/README.md#mac-startup-including-import) gave
paired differences of +0.35 ms and +0.75 ms over 48 rounds with unbundled ES
modules. In a separate 48-round trial with production Vite bundles, the paired
differences were +0.10 ms and −0.40 ms.

[Preparing the GPU during font loading](benchmarks/README.md#mac-warmup-during-font-loading)
changed creation time by −0.80 ms for the HUD and −0.60 ms for the paragraph
compared with the same candidate without warmup.

On the Radeon, the 24-round repeat gave paired changes of −1.45 ms for the HUD
and +1.40 ms for the paragraph. [Including the Vite import](benchmarks/README.md#radeon-780m-startup),
the changes were −0.40 ms and −0.10 ms. All four 95% intervals included zero.
The initial HUD and 100-label edit slowdowns from an earlier build did not recur
consistently.

[Run the comparison](benchmarks/features/README.md) or inspect the [full timings](benchmarks/results/features.csv)
for the encoder used, p95 and number of rounds faster than 1.5.0.

### Physical phones

On 13 December 2026 the [iPhone first-draw comparison](benchmarks/README.md#iphone-first-draw-with-vite)
tested production Vite builds in Safari on an iPhone 12 Pro Max. With the entry and
font ready, the paired median difference from 1.5.0 was 0 ms for 200 labels and
−0.5 ms for the paragraph. Including import over local Wi-Fi, it was 0 ms and
+1.5 ms respectively across 96 pairs per scene. Both intervals included zero.

On 12 December 2026, both phones ran an earlier candidate with 20 edits per update in a batch of 2,000 five-digit
labels at native resolution. Times are milliseconds through WebGPU queue completion,
reported as the median of 16 interleaved rounds of five updates. All implementations
received the same edits and matched pixel for pixel at the end of each round.

| Device and browser                           | Quality  | 1.5.0 | New default | Tabular |
| -------------------------------------------- | -------- | ----: | ----------: | ------: |
| iPhone 12 Pro Max, Safari 26.6.2, 2496 × 954 | Standard | 10.80 |       10.70 |    3.80 |
| Same iPhone                                  | High     | 11.60 |       11.60 |    4.80 |
| Samsung SM-S942Z, Chrome 158, 1080 × 1932    | Standard | 16.86 |       17.55 |    6.05 |
| Same Samsung                                 | High     | 23.84 |       23.77 |    8.39 |

The Samsung's standard default took 4.1% longer in this run. A 32-round repeat comparing
only the defaults measured 11.90 ms for 1.5.0 and 12.27 ms for the candidate. The 95%
interval for the paired mean difference included zero (−0.51 to +1.01 ms). A small
slowdown remains possible. Both phones also matched 1.5.0 in 49 WebGPU and five WebGL2
reference captures per device, including multilingual text, colour emoji, CSS and edits.

## Comparison with other 3D web text libraries

These separate tests used an earlier 1.6 candidate on the same two desktops.
Each library rendered a 1,000-glyph paragraph at 3200 × 2400.
First draws include authoring and GPU completion in a fresh context with a primed
shader cache. **Cached** includes loading the font or atlas from a warm HTTP cache.
**Ready** starts after that load. **Edit** changes ten letters already in the atlas.
All three columns report medians in milliseconds. Troika runs on WebGL2. The other
rows use WebGPU. Engines differ in shaping, line breaks, effects and required assets.

| Implementation        | M3 cached | M3 ready | M3 edit | Radeon cached | Radeon ready | Radeon edit |
| --------------------- | --------: | -------: | ------: | ------------: | -----------: | ----------: |
| ultra-text SDF        |     25.96 |    21.81 |    3.02 |         73.14 |        66.29 |        3.93 |
| ultra-text Slug (TTF) |     32.27 |    26.90 |    4.08 |         88.00 |        77.49 |        4.34 |
| Three Blocks MSDF     |     24.61 |    22.82 |    3.65 |         72.35 |        68.73 |        4.37 |
| Troika Text           |     57.86 |    23.09 |    4.23 |         58.48 |        21.34 |        2.81 |
| Glyph MSDF            |     75.56 |    48.68 |    4.14 |        130.49 |        94.86 |        4.99 |
| Lettra MSDF           |     23.11 |    22.81 |    4.30 |         73.07 |        66.10 |        4.59 |
| three-msdf-text-utils |     26.68 |    23.31 |    6.45 |         81.74 |        81.07 |        8.90 |
| Foxglove SDF          |     49.03 |    45.49 |    3.77 |         85.44 |        78.00 |        4.08 |
| three-text Slug       |     51.02 |    43.11 |   14.58 |         92.54 |        82.84 |       17.15 |

**Starting from a raw font changes the comparison.** The [live-font results](benchmarks/results/live.csv)
measure the same TTF on each engine, including font loading and live glyph generation.
The table shows the median time in milliseconds from an initialized renderer through
GPU completion of the 1,000-glyph paragraph, over six rounds per engine.

| GPU         | ultra-text auto | Forced CPU | Prewarmed GPU | Troika | Three Blocks | Glyph |
| ----------- | --------------: | ---------: | ------------: | -----: | -----------: | ----: |
| M3 Max      |            34.2 |       50.7 |          37.8 |   80.7 |         95.0 | 456.6 |
| Radeon 780M |           141.3 |      138.5 |         185.6 |  187.4 |        274.4 | 815.2 |

Automatic selection used the GPU encoder on the Mac and the CPU encoder on the Radeon.
Both rendered with WebGPU. The first-draw advantage did not carry over to every
steady-frame metric. On the Radeon, Troika completed the frame batch at 0.336 ms per
frame compared with 0.738 ms for ultra-text. In the separate [10,000-glyph edit test](benchmarks/results/stress.csv),
ultra-text took 2.75 ms on the Mac and 6.88 ms on the Radeon to change ten known letters.
Three Blocks took 7.05 ms and 14.74 ms respectively.

The Mac had other CPU and GPU work running. Duplicate tests on both machines showed
timing variation above 5% in some rounds. Treat small gaps cautiously.
[Methods and full results](benchmarks/README.md) cover frame times, memory, reflow,
large scenes, image quality, and exclusions. The [first-visit tests](benchmarks/first-visit/README.md)
include the cost of fonts and GPU modules.

## Demo and documentation

- [`/`](https://ultra-text.makio.io/) — WebGPU typography gallery showcase built on lower-level stages.
- [`/demo`](https://ultra-text.makio.io/demo) — side-by-side HTML vs SDF / Slug / Windfoil / 3D emoji demo (`DomText`).
- [`/text-effects`](https://ultra-text.makio.io/text-effects) — CPU/GPU atlas selection, custom animated TSL fills, outlines, and drop shadows.
- [`/docs`](https://ultra-text.makio.io/docs) — MIT written docs (with interactive 3D toggle), [`/docs-r3f`](https://ultra-text.makio.io/docs-r3f), [`/docs-tres`](https://ultra-text.makio.io/docs-tres), [`/docs-vanilla`](https://ultra-text.makio.io/docs-vanilla), [`/skills`](https://ultra-text.makio.io/skills).

## Development

Node 22.23.2 (`.node-version`), pnpm 12.31.0, TypeScript 7 (`typescript` aliases TS 6 for eslint).

| Command               | Purpose                                                                                  |
| --------------------- | ---------------------------------------------------------------------------------------- |
| `pnpm test`           | Run Vitest unit suite.                                                                   |
| `pnpm typecheck`      | Type-check browser and Node configs.                                                     |
| `pnpm lint`           | Run ESLint (`--max-warnings 0`).                                                         |
| `pnpm build`          | Build ESM modules + `.d.ts` into `dist/`.                                                |
| `pnpm check:render`   | After building, compare live edits and prepared copies with fresh captures in Chrome.    |
| `pnpm check:device`   | Compare two builds in the browser on a connected phone. Requires `--baseline`.           |
| `pnpm check:examples` | After building, type-check the quick start and Agent Skill examples against the package. |
| `pnpm check`          | Run formatting, lint, types, coverage, builds, size & package QA.                        |

See [`AGENTS.md`](https://github.com/Makio64/ultra-text/blob/main/AGENTS.md) for invariants and scoped verification.

Run `pnpm build` before the rendering checks. They use installed Chrome and WebGPU, plus
the WebGL2 fallback. Pass `--software` for SwiftShader on a machine without a hardware GPU.
To compare the exact RGBA output with another build, run
`pnpm check:render --baseline /path/to/previous/dist`. Both builds use the same browser,
fonts and device. For a baseline that requires a different Three.js version, add
`--baseline-three /path/to/previous/node_modules/three`. The render workflow uses
Three.js r187 for the pinned 1.5.0 npm package and r188 for the current build.

For a physical device, run the following with a certificate trusted by the phone and
valid for the host on your local network. Open the printed URL in the phone's browser
and keep its orientation fixed. The server exits after one comparison or three minutes.

```sh
pnpm check:device --baseline /path/to/previous/dist --host "$LAN_IP" --cert "$CERT" --key "$KEY"
```

For Android over USB, use `adb reverse tcp:8080 tcp:8080` and
`pnpm check:device --baseline /path/to/previous/dist --port 8080` instead. Remove the
forwarding rule with `adb reverse --remove tcp:8080` afterward. HTTP is limited to
loopback. Both runs require hardware WebGPU and WebGL2.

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
