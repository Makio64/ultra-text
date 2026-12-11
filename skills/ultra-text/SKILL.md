---
name: ultra-text
description: >-
  Guides coding agents integrating ultra-text for runtime DOM-to-WebGPU 3D text in Three.js
  WebGPURenderer, TSL shaders, React Three Fiber (R3F), TresJS (Vue), and vanilla WebGPU
  engines. Use when installing, configuring, styling, reflowing, animating, or debugging
  ultra-text, ultra-text/slug, ultra-text/vanilla, or ultra-text/slug-vanilla.
---

<!-- SPDX-License-Identifier: MIT -->

# ultra-text

`ultra-text` captures real HTML/CSS laid out by the browser and renders it as retained WebGPU instanced geometry—either from a compact single-channel SDF atlas or analytic Slug/Windfoil quadratic outlines—with zero DOM reads in the render loop.

## Install

```sh
# Three.js, React Three Fiber and TresJS apps
npm install ultra-text three@0.187
npm install --save-dev @types/three@0.187

# Raw WebGPU apps: no Three.js
npm install ultra-text
```

The package is ESM only and ships its types: when something is not covered here, read `node_modules/ultra-text/dist/types.d.ts` rather than guess.

## Choose the right entry point

Never import internal module paths or use `THREE.WebGLRenderer`: the library needs `WebGPURenderer`, whose own WebGL2 fallback is supported and draws SDF text. Do not invent framework subpaths like `ultra-text/r3f` or `ultra-text/tres`.

| Entry point               | Stack                   | Renderer / device                 | Coverage backend                                                                    |
| ------------------------- | ----------------------- | --------------------------------- | ----------------------------------------------------------------------------------- |
| `ultra-text`              | Three.js / R3F / TresJS | `WebGPURenderer` (`three/webgpu`) | SDF (GPU AA-EDT / multi-worker CPU EDT), `TextBatch`, optional `windfoil` or `slug` |
| `ultra-text/slug`         | Three.js Slug-only apps | `WebGPURenderer` (`three/webgpu`) | Pure analytic Slug (zero SDF code, `DomSlug` / `SlugText`)                          |
| `ultra-text/vanilla`      | Custom engines          | `GPUDevice` (Three.js-free)       | SDF atlas + packed typed-array instance buffers                                     |
| `ultra-text/slug-vanilla` | Custom Slug engines     | `GPUDevice` (Three.js-free)       | Pure analytic Slug + `SLUG_WGSL` / `createVanillaSlugPipeline`                      |

- Install Three.js within `ultra-text`'s peer range (`three` `>=0.187.0 <0.188.0`) and keep a single Three.js instance across the app.
- For Three-free engines, `three` is an optional peer dependency and does not need to be installed.

## Non-negotiable DOM & lifecycle invariants

1. **Await renderer init and fonts before capture**: run `await renderer.init()` and `await document.fonts.ready` so CSS faces and line metrics settle before reading the DOM.
2. **Keep the source connected, measurable and painted**: pass a real element with a non-zero layout box, keep its semantic HTML in the accessibility tree, and mark the WebGPU `<canvas aria-hidden="true">`. How it is hidden decides what is captured:
   - `clip-path: inset(100%)`, `left: -9999px`, or `z-index: -1` behind an opaque canvas: captured exactly. **Use `clip-path: inset(100%)`** to show only the 3D copy.
   - `opacity: 0` or `visibility: hidden`, on the source or an ancestor: **nothing is drawn, without an error** (`copy.stats.glyphs === 0`); opacity is captured as the ink's alpha.
   - `display: none` or the `hidden` attribute: `create()` throws. A 1px "screen-reader only" box clips the copy to 1px.
3. **Mark only what crosses into 3D**:
   - `data-text-block` — capture text and inline descendants (legacy `data-sdf-block` also works). When `textSelector` is omitted and no element matches `[data-text-block], [data-sdf-block]`, `root` itself is captured as a single implicit text block (while still respecting `data-text-ignore` and `data-text-rect`). Add `data-text-block` whenever you want multiple independent blocks or need to exclude unmarked sibling controls.
   - `data-text-rect` — capture solid background, opacity, box, and uniform border radius (`data-sdf-rect`)
   - `data-text-ignore` — exclude a subtree (`data-sdf-ignore`)
   - `data-text-depth="n"` — inherited Z depth (`data-sdf-depth`)
   - `data-text-receive-shadow` — put the rectangle in the shadow-receiving batch (`data-sdf-receive-shadow`)
4. **Never capture or rebuild inside the frame loop**: `DomText` observes DOM text, style, and resize changes by default (`observe: true`). Call `await copy.rebuild()` only after external stylesheet changes, pass `{ reflowable: true }` and call `copy.reflow(widthPx)` for fast width-only re-wrapping without DOM reads, and use `onChange: (instance, reason) => ...` (`'init' | 'rebuild' | 'reflow'`) to react to updates (such as calling `invalidate()` in demand-rendered scenes). `reflow()` moves the text only: captured rectangles keep their size, vertical blocks (`writing-mode`) stay as captured (resize via `rebuild()`), and the next observed edit re-captures at the element's own CSS width, so set that too if the width should last.
   - For many independent labels (200+ markers, tags, or tooltips), use `TextBatch.create(renderer, items, options)` to draw all items in **1 draw call** with GPU `billboard: true | 'y'`, `sizeAttenuation: false`, and zero-DOM-read `setPosition()` / `setPositions()` / `setPlacement()` / `setVisible()` updates.
   - Leave `atlasMode: 'auto'` (default) for live SDF text in Three.js: on profiled Windows adapters (RTX 5060 Laptop / Radeon 780M, or reported Blackwell / RDNA 3 architecture), small cold monochrome atlases without mipmaps (`<= 1,048,576` texels, `padding <= 12`) select CPU EDT for faster cold first frames—leave GPU prewarming off for that path. When you do want GPU encoding up front, call `DomSdf.prewarmGpu(renderer, options)` after `await renderer.init()`.
   - For mostly static HUD scenes, pass `renderBundle: true` on `DomSdf`/`DomText`, `Text`, or `TextBatch` (keeps edits working via `rebuild()`/`reflow()`; drawn as a separate WebGPU render bundle outside ordinary transparent sorting).
5. **Respect `DomText.create` argument order**:
   - Three.js entries (`ultra-text`, `ultra-text/slug`): `DomText.create(renderer, source, options)`
   - Vanilla entries (`ultra-text/vanilla`, `ultra-text/slug-vanilla`): `DomText.create(source, gpuDevice, options)`
6. **Handle anchor, scale, cancellation, and disposal**:
   - Local `(0, 0)` is `'bottom-left'` by default on `DomText` / `Text` / `DomSlug` / `SlugText` (and `'center'` by default on `TextBatch`). Pass `anchor: 'center'` (or `'top-right'`, `[ax, ay]`, etc.) so the captured box stays centered around `(0, 0, 0)` across `rebuild()` and `reflow()` while leaving `copy.position` free—no per-frame centering needed.
   - `pixelsPerUnit` divides X/Y positions, **not** Z depths or motion strength (`18 / pixelsPerUnit`, `panelDepth: -1 / pixelsPerUnit`).
   - Pass an `AbortSignal` in async components; dispose late results if aborted after `await`, and call idempotent `copy.dispose()` on unmount (never dispose shared caller renderers, scenes, or `sharedAtlas`).
   - In SSR frameworks (Next.js, Nuxt, Astro), guard browser capture and mount the WebGPU canvas on the client only.
7. **Static text by default (`1.4.0`)**: `motion.mode` defaults to `'none'` across all entries (the shader omits the motion graph). Pass `motion: { mode: 'slide-up' }` (or another mode) at creation or call `copy.setMotion({ mode: 'slide-up' })` when animation is wanted.
8. **Other options are fixed at creation**: `options` is frozen. To change `textBackend`, `quality`, `fill`, `outline` or any other, create a new instance and dispose the old one.

## Minimal Three.js WebGPU quickstart

### Capture existing DOM (`DomText.create`)

```ts
import { PerspectiveCamera, Scene, WebGPURenderer } from 'three/webgpu'
import { DomText } from 'ultra-text'

const renderer = new WebGPURenderer({ antialias: true })
renderer.setPixelRatio(devicePixelRatio)
renderer.setSize(innerWidth, innerHeight)
renderer.domElement.setAttribute('aria-hidden', 'true')
document.body.append(renderer.domElement)
await renderer.init()

const scene = new Scene()
const camera = new PerspectiveCamera(40, innerWidth / innerHeight, 0.1, 5000)
camera.position.z = 900

await document.fonts.ready
const source = document.querySelector<HTMLElement>('#profile')
if (!source) throw new Error('Missing #profile')

const copy = await DomText.create(renderer, source, {
  quality: 'high',
  anchor: 'center',
})
scene.add(copy)

renderer.setAnimationLoop(() => {
  renderer.render(scene, camera)
})

// Cleanup, in this order:
function dispose(): void {
  renderer.setAnimationLoop(null)
  scene.remove(copy)
  copy.dispose()
  renderer.dispose()
  renderer.domElement.remove()
}
```

```html
<article id="profile" data-text-rect>
  <h1 data-text-block>Browser layout, GPU ink.</h1>
  <p data-text-block>Marked blocks keep their <strong>inline</strong> styles.</p>
</article>
<style>
  /* Optional: only the 3D copy shows. The HTML stays laid out, captured and accessible. */
  #profile {
    position: absolute;
    width: 480px;
    clip-path: inset(100%);
  }
</style>
```

### Direct string text (`Text`)

Use `Text` (in `ultra-text`, `ultra-text/slug`, `ultra-text/vanilla`, or `ultra-text/slug-vanilla`) when there is no existing HTML block to mirror:

```ts
import { Text } from 'ultra-text'

const label = await Text.create('Hello, WebGPU!', {
  renderer,
  css: { fontFamily: 'sans-serif', fontSize: 48, color: '#ffcc00', width: 320 },
  cssClass: 'headline',
  anchor: 'center',
  tone: { backdrop: '#0b0b0d' }, // the scene's background behind the text
})
scene.add(label)

label.text = 'Updated text' // observed; `await label.rebuild()` only with observe: false
```

Note: every entry supports both `await Text.create(...)` and `new Text(...)` (`await label.ready`). `Text` owns its clipped source element and removes it in `dispose()`. Pass `textBackend: 'auto'` to use hybrid Slug + SDF on WebGPU and fall back automatically to `'sdf'` on WebGL2.

### Many independent labels in 1 draw call (`TextBatch`)

Use `TextBatch.create(renderer, items, options)` when rendering many independently positioned labels (markers, tooltips, tags) in **1 draw call** with GPU `billboard: true | 'y'`, optional `sizeAttenuation: false` (constant CSS-pixel size), and zero per-frame CPU quaternion math:

```ts
import { TextBatch } from 'ultra-text'

const batch = await TextBatch.create(
  renderer,
  [
    { text: 'Gate A', position: [-180, 40, 0] },
    { text: 'Gate B', position: [180, 40, 0] },
  ],
  {
    css: { fontFamily: 'sans-serif', fontSize: 24, color: '#ffffff' },
    anchor: 'center', // default on TextBatch
    billboard: true, // or 'y' for upright Y-axis billboard
    sizeAttenuation: false, // keep constant screen size across perspective depth
  },
)
scene.add(batch)

batch.setPosition(0, -160, 60, 0) // synchronous GPU storage update, 0 DOM reads
batch.setVisible(1, false)
await batch.setText(0, 'Gate A1') // appends missing glyphs & rebuilds batch geometry
```

## Read deeper references by task

Load only the reference matching the user's stack:

- Three.js options, `TextBatch`, GPU `billboard` / `sizeAttenuation`, `anchor`, `onChange`, SDF vs Slug vs Windfoil, TSL `fill`/`vertex` hooks, `motion`, `outline`, `dropShadow`, SVG/emoji, and shared-atlas stages: [Three.js & TSL reference](./references/three-tsl.md)
- React Three Fiber (v9 & v10 alpha) and TresJS (Vue) copy-once starter components and lifecycle rules: [Framework integration reference](./references/frameworks.md)
- Zero-Three.js typed-array packers, GPU/CPU SDF builders, raw WebGPU `SLUG_WGSL` pipelines, and TypeGPU starters (`/docs-vanilla#typegpu`, `/integrations/typegpu/UltraText.ts`, `hooks.ts`): [Vanilla WebGPU reference](./references/vanilla-webgpu.md)

## Verification checklist & licensing

- Confirm `tsc --noEmit` (or `vue-tsc`) passes with matching Three.js types.
- In a WebGPU-capable browser, verify initial render, normal DOM text edit, source swap, mobile viewport layout, and unmount cleanup (including React Strict Mode double-mount).
- Look at the pixels as well as the console. A blank canvas without an error: the source or an ancestor is transparent or `visibility: hidden` (`copy.stats.glyphs` is 0), the root is empty/ignored or a custom `textSelector` matched nothing, or the camera does not frame `copy.width` × `copy.height` units.
- A 1×1 hidden `<canvas>` on `<html>` is the library's shared scratch canvas, kept on purpose: it is not a leak.
- `ultra-text`, its docs, and the starter components under `/integrations/` are **MIT licensed**. The showcase scenes on `ultra-text.makio.io` (`/`, `/demo`, `/konami`, `/text-effects`) are **all rights reserved**—never clone or port them; build original scenes with the library.
