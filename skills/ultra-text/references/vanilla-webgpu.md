<!-- SPDX-License-Identifier: MIT -->

# Raw WebGPU and TypeGPU

Both entries capture browser layout without a Three.js runtime. Choose `ultra-text/vanilla`
for an SDF atlas and typed arrays, or `ultra-text/slug-vanilla` for curves and a glyph
render pipeline. Both take the **element first**, then a device or `{ device }`, then options.
They return data controllers. There is no scene graph, `anchor` or `textBackend` option.

TypeScript 7 includes WebGPU in the DOM library. The examples cast native WebGPU objects
at the boundary to the package's structural interfaces. The shared declarations reference
Three.js types. In projects without those types, use `skipLibCheck: true` or install
`@types/three@0.188` as a development dependency for full declaration checks.

## SDF atlas and instance data

For Chinese, Japanese or Thai, pass the [multilingual HTML](./three-tsl.md#multilingual-html)
as `source` to the function below. Keep the language tags and select fonts with the
required glyphs. Use the vanilla import shown here.

Pass your engine's upload callback. It runs on initial capture and on subsequent changes.
Draw with your own shader and release engine-owned buffers on teardown. For plain one-colour
glyphs, `createVanillaSdfPipelineAsync` from the same entry supplies the pipeline: see
[Prebaked captions](#prebaked-captions).

```ts
import { DomText, type VanillaGpuDevice } from 'ultra-text/vanilla'

export async function captureCard(
  source: HTMLElement,
  gpuDevice: GPUDevice,
  upload: (text: DomText) => void,
) {
  await document.fonts.ready
  return DomText.create(source, gpuDevice as unknown as VanillaGpuDevice, {
    reflowable: true,
    onChange(text, reason) {
      if (reason === 'dispose') return
      upload(text)
    },
    onError: console.error,
  })
}
```

- Use `text.glyphs.count` instances. `rects` are local XY bounds, `uvRects` normalized
  uint16 and `colors` normalized uint8. `clips`, `trims`, `metadata` and `runMotion` may be
  null. Use `uniformZ` when metadata is absent, otherwise read using `metaItemSize`.
  Follow `VanillaGlyphInstances` in the public import for layouts and units.
- Bind `text.atlas.gpuTexture` when present. A CPU build can also supply a GPU texture.
  For CPU-only data use `await DomText.create(source, undefined, { atlasMode: 'cpu' })`
  and check `text.atlas.data` before reading the bytes. Check the optional color layer,
  `plainRects`, `litRects` and `decorations`.
- For lower-level control use `collectDomSnapshot`, `rasterizeGlyphAtlas`,
  `buildVanillaSdfAtlas`, `packGlyphInstances` and `updateGlyphContentInstances`.
- Large `<pre>` code walls take the same fast capture path in `DomText.create` on both vanilla
  entries and in `collectDomSnapshot`. Guard off-screen capture roots with
  `-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none`, prefer
  integer pixel `line-height` (such as `20px` rather than `19.5px`) for mobile/iOS safety, and
  keep them on the fast path as described in
  [Large preformatted DOM capture](./three-tsl.md#large-preformatted-dom-capture).

## Prebaked captions

For fixed text, `bakeSdfLines(elements)` from `ultra-text/vanilla` writes one binary file at build
time. `ultra-text/sdf` draws it without DOM capture, fonts or Three.js:

```ts
import { createVanillaSdfPipelineAsync, decodeBakedSdf } from 'ultra-text/sdf'

export async function loadCaption(
  device: GPUDevice,
  format: GPUTextureFormat,
  bytes: Uint8Array,
  transform: ArrayLike<number>,
) {
  const pipeline = await createVanillaSdfPipelineAsync(device, { format })
  const { atlas, layouts } = decodeBakedSdf(bytes)
  const { glyphs, reveal } = layouts[0]!
  // batch.draw(pass) shows the line, batch.draw(pass, 12) its first 12 characters.
  return pipeline.prepare(atlas, glyphs, { transform, reveal })
}
```

`transform` is a column-major 4×4 matrix from local units (Y up) to clip space. Match `format`,
`sampleCount` and `depthFormat` to the pass, and call `batch.dispose()` after the last submit. The
[guide](https://github.com/Makio64/ultra-text/blob/main/docs/baked-sdf.md) has the whole bake and
playback code.

For a typewriter effect on the same line in HTML, `createTextReveal(text)` from `ultra-text/sdf`
returns the UTF-16 end offset of each step, with combining marks and joined emoji kept together.

## Slug glyphs in a render pass

This example assumes a single-sample color pass without depth. Match `format` to the
attachment and set `depthFormat` and `sampleCount` if your pass uses them. Pass a column-major
4×4 model-view-projection matrix and the viewport size in device pixels to `draw`.
The built-in `SLUG_WGSL` draws glyphs. Draw any rectangles or decorations separately.

```ts
import {
  createVanillaSlugPipeline,
  DomSlug,
  uploadSlugGlyphBuffers,
  type VanillaSlugAtlas,
  type VanillaSlugDrawUniforms,
  type VanillaSlugGpuDevice,
  type VanillaSlugGpuInstances,
  type VanillaSlugGpuRenderPass,
} from 'ultra-text/slug-vanilla'

export async function createSlugLayer(
  source: HTMLElement,
  gpuDevice: GPUDevice,
  format: GPUTextureFormat,
) {
  await document.fonts.ready
  const device = gpuDevice as unknown as VanillaSlugGpuDevice
  const pipeline = createVanillaSlugPipeline(device, { format })
  let atlas: VanillaSlugAtlas | undefined
  let bindGroup: unknown
  let buffers: VanillaSlugGpuInstances | undefined

  const text = await DomSlug.create(source, device, {
    onChange(instance, reason) {
      if (reason === 'dispose') {
        buffers?.dispose()
        buffers = undefined
        return
      }
      if (atlas !== instance.atlas) {
        bindGroup = pipeline.createBindGroup(instance.atlas)
        atlas = instance.atlas
      }
      if (buffers) buffers.update(instance.glyphs)
      else buffers = uploadSlugGlyphBuffers(device, instance.glyphs)
    },
    onError: console.error,
  }).catch((error: unknown) => {
    pipeline.dispose()
    throw error
  })

  return {
    draw(pass: GPURenderPassEncoder, uniforms: VanillaSlugDrawUniforms) {
      if (!buffers || !bindGroup) return
      pipeline.writeUniforms(uniforms)
      pipeline.draw(pass as unknown as VanillaSlugGpuRenderPass, bindGroup, buffers)
    },
    dispose() {
      text.dispose()
      pipeline.dispose()
    },
  }
}
```

Call `layer.draw(pass, { mvp, viewportWidth: canvas.width, viewportHeight: canvas.height })`
inside the render pass. Keep the upload handle across edits. `buffers.update()` grows individual vertex buffers
as needed. Rebind if the atlas changes. Pass `outlineProvider` directly to `DomSlug.create`
for font-file outlines, or omit it to trace loaded fonts. Reuse the layer across frames
and call `layer.dispose()` at teardown.

## Updates on both entries

- For strings, use `await Text.create(message, { device, css })` from the chosen entry.
  Await `setText(message)`, `setCss(css)` and `setClass(classes)` for explicit updates.
- `onChange` receives `'create' | 'rebuild' | 'reflow' | 'motion' | 'dispose'`. Use the
  callback's instance during creation. Avoid atlas reads on disposal. The engine supplies
  animation and schedules frames. Calling `setMotion()` alone won't animate the built-in shader.
- With `reflowable: true`, use `text.reflow(cssWidth / pixelsPerUnit)` for horizontal
  rewrapping. The default scale is 1. Dispose controllers and any resources you created.
- `collectDomSnapshot`, `DomText.create`, and `DomSlug.create` share the `1.6.0` preformatted
  monospace fast path: size the `<pre>` before setting `innerHTML`, use `white-space: pre` +
  exact `1/64 px`-aligned pixel `line-height` (no CSS multi-column) + flat single-`class`
  `<span>` tokens (no per-token `style`/`data-*` or positional/sibling selectors), and pass
  `rectSelector: ':not(*)'`, `includeRootBackground: false`, and `observe: false` on large static
  or shader-driven trees (details in [three-tsl.md](./three-tsl.md#large-preformatted-dom-capture)).

## TypeGPU

Use the root's device and `root.unwrap(pass)` or `root.unwrap(bundleEncoder)`.
The [UltraText.ts starter](https://ultra-text.makio.io/integrations/typegpu/UltraText.ts)
wraps capture and draw as `createUltraText(root, source)` and `text.draw(pass, uniforms)`.
For Three.js TSL hooks written as `'use gpu'` functions use
[hooks.ts](https://ultra-text.makio.io/integrations/typegpu/hooks.ts) and
[the TypeGPU guide](https://ultra-text.makio.io/docs-vanilla#typegpu).
