---
name: ultra-text
description: >-
  Integrate or debug ultra-text for live HTML, CSS-styled 3D text and batched labels in
  Three.js WebGPU / TSL, React Three Fiber (R3F), TresJS (Vue), TypeGPU or raw WebGPU.
  Use for DomText, TextBatch, DomSlug, SDF and Slug setup, styling, updates,
  Chinese, Japanese and Thai text, and rendering issues.
---

<!-- SPDX-License-Identifier: MIT -->

# ultra-text

Start with the app's renderer and the source of the text. Reuse an existing scene and render loop.
Read only the reference for the chosen stack.

| Task                                     | Public import and starting call                                        | Details                                                  |
| ---------------------------------------- | ---------------------------------------------------------------------- | -------------------------------------------------------- |
| Mirror an HTML element in Three.js       | `ultra-text` → `DomText.create(renderer, element, options)`            | [Three.js and TSL](./references/three-tsl.md)            |
| Render a CSS-styled string               | `ultra-text` → `Text.create(message, { renderer, css })`               | [Three.js and TSL](./references/three-tsl.md)            |
| Move many independent labels in one draw | `ultra-text` → `TextBatch.create(renderer, items, options)`            | [Batching and billboards](./references/three-tsl.md)     |
| Use only analytic curves in Three.js     | `ultra-text/slug` → `DomSlug.create(renderer, element, options)`       | [Slug options](./references/three-tsl.md)                |
| React Three Fiber or TresJS              | Copy the matching local components that import `ultra-text`            | [React and Vue starters](./references/frameworks.md)     |
| Supply SDF data to a custom engine       | `ultra-text/vanilla` → `DomText.create(element, device, options)`      | [Typed arrays and atlas](./references/vanilla-webgpu.md) |
| Draw Slug in a WebGPU or TypeGPU pass    | `ultra-text/slug-vanilla` → `DomSlug.create(element, device, options)` | [WGSL pipeline](./references/vanilla-webgpu.md)          |
| Build shared-atlas labels from the parts | `ultra-text/three-sdf` → `buildSdfAtlas(renderer, raster, options)`    | [Shared atlases](./references/three-tsl.md)              |
| Play captions baked ahead of time        | `ultra-text/sdf` → `decodeBakedSdf(bytes)`                             | [Prebaked captions](./references/vanilla-webgpu.md)      |
| Draw static HTML                         | `ultra-text/mini` → `new DomText(element)`                             | [Static text](./references/three-tsl.md)                 |
| Draw a static string                     | `ultra-text/mini` → `new Text(message, { font, color })`               | [Static text](./references/three-tsl.md)                 |

## Setup

- New Three.js apps use `npm install ultra-text three@0.188` and, for TypeScript,
  `npm install -D @types/three@0.188`. Existing apps can keep r187 or later with
  matching types. Keep one Three.js instance. Use
  `WebGPURenderer` from `three/webgpu` and nodes from `three/tsl`. Classic `WebGLRenderer`
  is unsupported. The renderer's WebGL2 fallback handles ordinary SDF text.
  Batching and pure Slug require WebGPU.
- Raw WebGPU apps need only `npm install ultra-text` at runtime. For full declaration checks
  add `@types/three@0.188` as a dev dependency. The element comes **first** on both vanilla entries.
- Use the project's package manager and ESM. For version-specific options follow the public
  import to its installed declaration via `ultra-text/package.json` → `exports` → `types`.

## First text in an existing Three.js scene

In a browser, run `await renderer.init()` before creating text. Choose **one** example
for a scene with a dark background and a perspective camera looking at the origin from
`z = 6`. For an empty app, see the [renderer setup](./references/three-tsl.md).

```ts
import { Text } from 'ultra-text'

const label = await Text.create('Hello, WebGPU!', {
  renderer,
  css: { fontFamily: 'sans-serif', fontSize: 36, color: '#ffcc00' },
  pixelsPerUnit: 100,
  textDepth: 0,
  anchor: 'center',
})
scene.add(label)
```

For a heading such as `<h1 id="title">Hello, WebGPU!</h1>`, let the browser
lay it out before capture. Keep it connected and accessible. To show just the 3D copy,
use `position: absolute; clip-path: inset(100%); color: white` on the heading and `aria-hidden="true"`
on the duplicate canvas.

```ts
import { DomText } from 'ultra-text'

const source = document.querySelector<HTMLElement>('#title')
if (!source) throw new Error('Missing #title')
await document.fonts.ready
const copy = await DomText.create(renderer, source, {
  anchor: 'center',
  pixelsPerUnit: 100,
  textDepth: 0,
  reflowable: true,
  onError: console.error,
})
scene.add(copy)
```

## Chinese, Japanese and Thai

Use `lang="zh-Hans"` for Simplified Chinese, `zh-Hant` for Traditional Chinese, `ja` for
Japanese and `th` for Thai on the relevant source elements. Check the fonts on each target
device. Range capture can cache different forms of the same Han character for each
language. If the browser uses the same fallback font for all three, specify a suitable
font family on each block. See [multilingual HTML](./references/three-tsl.md#multilingual-html) and the
[interactive example](https://ultra-text.makio.io/docs#languages).

## Choose a fast path

- Use default SDF for small text. For zoomable text use `textBackend: 'auto'`. Only pass
  `maxProjectedEmPx` if the installed types include it and the app guarantees a maximum
  framebuffer px/em across all cameras, motion, scale and renderer pixel ratios. Never infer
  that bound from CSS alone. A low bound skips outline generation.
- For thousands of moving labels, use one WebGPU `TextBatch` per compatible style. Reuse
  xyz and index arrays with `setPositions(xyz, ids)`. Send changed strings in one `setTexts()`.
- Keep `lang` on each source. For whole browser-shaped runs use `textShaping: 'browser'` with
  SDF and rebuild when wrapping changes. Check Thai คำ and Japanese ｶﾞ against the source.
- Icon fonts that turn words into pictures and `diagonal-fractions` need `textShaping: 'browser'`.
- To measure the showcase on this device, open the [performance inspector](https://ultra-text.makio.io/demo#performance).
  Compare the same view, motion and resolution. The result counts rendered frames.

## Updates and troubleshooting

- A plain root is one implicit text block. For multiple blocks, mark each with
  `data-text-block`. Use `data-text-ignore` to skip a subtree and `data-text-rect` for a
  background. Explicit `textSelector` disables implicit capture.
- Edit the source or assign `label.text`. Changes are observed by default. Use
  `await copy.rebuild()` after external stylesheet edits or with `observe: false`.
  Keep capture and rebuild out of the render loop.
- A new text waits for its web fonts. A font that fails, or takes more than 3 seconds, is
  replaced by its CSS fallback and named in a console warning. The text is drawn again when the
  page's fonts have loaded. With `observe: false`, call `await copy.rebuild({ atlas: true })`
  then.
- For large preformatted or syntax-highlighted DOMs (thousands of lines/spans), put
  `-webkit-text-size-adjust: 100%; text-size-adjust: 100%` on `:root` and
  `-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none` on
  off-screen `DomText` / `DomSlug` capture roots (`Text`, `SlugText`, and `TextBatch` set this on
  their internal hosts automatically), measure and size the container before setting
  `innerHTML`, use `white-space: pre`, an **integer** pixel `line-height` (e.g. `20px`, avoiding
  iOS WebKit fractional quantization such as `19.5px → 19.0px`), normalize shader-folded
  coordinates from measured capture height rather than asserting `height === rows * cssLineHeight`,
  emit flat single-`class` `<span>` tokens (no per-token `style` or extra attributes), and pass
  `rectSelector: ':not(*)'`, `includeRootBackground: false`, `observe: false` when static or
  shader-driven. See [Three.js and TSL](./references/three-tsl.md) and
  [vanilla](./references/vanilla-webgpu.md).
- `copy.reflow(4)` rewraps at 400 CSS px with the example's scale. Width is in **local units**
  (`cssWidth / pixelsPerUnit`). Z and motion strength are unscaled. Set the CSS width too if
  it must persist across rebuilds. Use a DOM rebuild for vertical or browser-shaped runs.
- Text starts static. Use `copy.setMotion({ mode: 'slide-up', strength: 0.18 })` and render
  continuously to animate. For demand rendering, invalidate after `scene.add(copy)` and
  on subsequent `onChange` events. The initial callback runs before the object is attached.
- Blank output? Check `copy.stats.glyphs`. For zero, check selectors, text, layout size,
  `visibility: hidden` and zero opacity inside the capture. `display: none` removes the box.
  For nonzero counts check contrast, camera bounds, depth and whether a frame ran after adding the object.
- On unmount, abort pending creation via `signal`, dispose late results, then detach and
  dispose owned text (`copy.removeFromParent()`, `copy.dispose()`). Leave shared renderers
  and atlases to their owner. Verify the first frame, an edit and cleanup in a browser.

The library and integration starters are MIT licensed. The showcase scenes on
ultra-text.makio.io are reserved. Build original scenes with the library.
