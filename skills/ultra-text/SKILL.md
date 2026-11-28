---
name: ultra-text
description: >-
  Guides coding agents integrating ultra-text for runtime DOM-to-WebGPU 3D text in Three.js
  WebGPURenderer, TSL shaders, React Three Fiber (R3F), TresJS (Vue), Mini3, and vanilla WebGPU
  engines. Use when installing, configuring, styling, reflowing, animating, or debugging
  ultra-text, ultra-text/slug, ultra-text/vanilla, or ultra-text/slug-vanilla.
---

<!-- SPDX-License-Identifier: MIT -->

# ultra-text

`ultra-text` captures real HTML/CSS laid out by the browser and renders it as retained WebGPU instanced geometry—either from a compact single-channel SDF atlas or analytic Slug/Windfoil quadratic outlines—with zero DOM reads in the render loop.

## Choose the right entry point

Never import internal module paths or `THREE.WebGLRenderer` (unsupported). Do not invent framework subpaths like `ultra-text/r3f`, `ultra-text/tres`, or `ultra-text/mini3`.

| Entry point               | Stack                       | Renderer / device                 | Coverage backend                                                            |
| ------------------------- | --------------------------- | --------------------------------- | --------------------------------------------------------------------------- |
| `ultra-text`              | Three.js / R3F / TresJS     | `WebGPURenderer` (`three/webgpu`) | SDF (GPU AA-EDT / multi-worker CPU EDT), plus optional `windfoil` or `slug` |
| `ultra-text/slug`         | Three.js Slug-only apps     | `WebGPURenderer` (`three/webgpu`) | Pure analytic Slug (zero SDF code, `DomSlug` / `SlugText`)                  |
| `ultra-text/vanilla`      | Mini3 & custom engines      | `GPUDevice` (Three.js-free)       | SDF atlas + packed typed-array instance buffers                             |
| `ultra-text/slug-vanilla` | Mini3 & custom Slug engines | `GPUDevice` (Three.js-free)       | Pure analytic Slug + `SLUG_WGSL` / `createVanillaSlugPipeline`              |

- Install Three.js within `ultra-text`'s peer range (`three` `>=0.187.0 <0.188.0`) and keep a single Three.js instance across the app.
- For Three-free engines, `three` is an optional peer dependency and does not need to be installed.

## Non-negotiable DOM & lifecycle invariants

1. **Await renderer init and fonts before capture**: run `await renderer.init()` and `await document.fonts.ready` so CSS faces and line metrics settle before reading the DOM.
2. **Keep the source connected, accessible, and measurable**: pass a real element with a non-zero layout box. Never use `display: none` or the `hidden` attribute on the captured source; keep semantic HTML in the accessibility tree and mark the WebGPU `<canvas aria-hidden="true">`.
3. **Mark only what crosses into 3D**:
   - `data-text-block` — capture text and inline descendants (legacy `data-sdf-block` also works)
   - `data-text-rect` — capture solid background, opacity, box, and uniform border radius (`data-sdf-rect`)
   - `data-text-ignore` — exclude a subtree (`data-sdf-ignore`)
   - `data-text-depth="n"` — inherited Z depth (`data-sdf-depth`)
   - `data-text-receive-shadow` — put the rectangle in the shadow-receiving batch (`data-sdf-receive-shadow`)
4. **Never capture or rebuild inside the frame loop**: `DomText` observes DOM text, style, and resize changes by default (`observe: true`). Call `await copy.rebuild()` only after external stylesheet changes, or pass `{ reflowable: true }` and call `copy.reflow(widthPx)` for fast width-only re-wrapping without DOM reads.
5. **Respect `DomText.create` argument order**:
   - Three.js entries (`ultra-text`, `ultra-text/slug`): `DomText.create(renderer, source, options)`
   - Vanilla entries (`ultra-text/vanilla`, `ultra-text/slug-vanilla`): `DomText.create(source, gpuDevice, options)`
6. **Handle origin, scale, cancellation, and disposal**:
   - Local `(0, 0)` is the bottom-left corner; center with `copy.position.set(-copy.width / 2, -copy.height / 2, 0)`.
   - `pixelsPerUnit` divides X/Y positions, **not** Z depths or motion strength (`18 / pixelsPerUnit`, `panelDepth: -1 / pixelsPerUnit`).
   - Pass an `AbortSignal` in async components; dispose late results if aborted after `await`, and call idempotent `copy.dispose()` on unmount (never dispose shared caller renderers, scenes, or `sharedAtlas`).
   - In SSR frameworks (Next.js, Nuxt, Astro), guard browser capture and mount the WebGPU canvas on the client only.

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

const copy = await DomText.create(renderer, source, { quality: 'high' })
copy.position.set(-copy.width / 2, -copy.height / 2, 0)
scene.add(copy)

renderer.setAnimationLoop(() => renderer.render(scene, camera))
// Cleanup: scene.remove(copy); copy.dispose()
```

### Direct string text (`Text`)

Use `Text` (in `ultra-text`, `ultra-text/slug`, `ultra-text/vanilla`, or `ultra-text/slug-vanilla`) when there is no existing HTML block to mirror:

```ts
import { Text } from 'ultra-text'

const label = await Text.create('Hello, WebGPU!', {
  renderer,
  css: { fontFamily: 'sans-serif', fontSize: 48, color: '#ffcc00', width: 320 },
  cssClass: 'headline',
})
scene.add(label)

label.text = 'Updated text'
await label.rebuild()
```

Note: every entry supports both `await Text.create(...)` and `new Text(...)` (`await label.ready`). Pass `textBackend: 'auto'` to use hybrid Slug + SDF on WebGPU and fall back automatically to `'sdf'` on WebGL2.

## Read deeper references by task

Load only the reference matching the user's stack:

- Three.js options, SDF vs Slug vs Windfoil, TSL `fill`/`vertex` hooks, `motion`, `outline`, `dropShadow`, SVG/emoji, and shared-atlas stages: [Three.js & TSL reference](./references/three-tsl.md)
- React Three Fiber (v9 & v10 alpha), TresJS (Vue), and Mini3 copy-once starter components and lifecycle rules: [Framework integration reference](./references/frameworks.md)
- Zero-Three.js typed-array packers, GPU/CPU SDF builders, and raw WebGPU `SLUG_WGSL` pipelines: [Vanilla WebGPU & Mini3 reference](./references/vanilla-webgpu.md)

## Verification checklist & licensing

- Confirm `tsc --noEmit` (or `vue-tsc`) passes with matching Three.js types.
- In a WebGPU-capable browser, verify initial render, normal DOM text edit, source swap, mobile viewport layout, and unmount cleanup (including React Strict Mode double-mount).
- `ultra-text`, its docs, and the starter components under `/integrations/` are **MIT licensed**. The showcase scenes on `ultra-text.makio.io` (`/`, `/demo`, `/konami`, `/text-effects`) are **all rights reserved**—never clone or port them; build original scenes with the library.
