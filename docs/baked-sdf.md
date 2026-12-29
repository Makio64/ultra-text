# Draw a fixed caption in an existing WebGPU pass

Bake the text once in a browser with the final fonts, styles and line widths. The game or app can then load one binary file and draw it without DOM capture, Three.js or font loading. Use a separate bake for each layout that needs different wrapping. Keep live capture for editable text.

## Bake a set of lines

Pass `bakeSdfLines` one connected element per caption, in playback order. It waits for document fonts and rejects if one of the captions' fonts cannot load. Give the `@font-face` rules `font-display: swap` or `block`: a slow font with `optional` or `fallback`, or a family name the browser does not know, leaves the next font of the list in the file without an error. It captures each element's actual layout, merges glyph requests across fonts and builds one CPU atlas. Existing elements can include styled spans. The helper reads them without changing the originals.

For plain strings, mount a temporary container with the final CSS. Clipping the container keeps the text measurable while hiding it from view. Use the same integer line height and wrapping width as the target UI.

```ts
import { bakeSdfLines } from 'ultra-text/vanilla'

export async function bake(lines: readonly string[]) {
  const host = document.createElement('div')
  host.setAttribute('aria-hidden', 'true')
  host.style.cssText = [
    'position: fixed',
    'clip-path: inset(100%)',
    'pointer-events: none',
    'width: 360px',
    'font: 24px/28px monospace',
    'font-variant-ligatures: none',
    'white-space: pre-line',
    'min-height: 28px',
    '-webkit-text-size-adjust: none',
    '-moz-text-size-adjust: none',
    'text-size-adjust: none',
  ].join(';')
  const elements = lines.map((text) => {
    const el = host.appendChild(document.createElement('div'))
    el.style.minHeight = '28px'
    el.textContent = text
    return el
  })
  document.body.append(host)
  try {
    return await bakeSdfLines(elements, { bakeSize: 48 })
  } finally {
    host.remove()
  }
}
```

Each input keeps its own dimensions, wrapping and reveal map. An empty pause needs a layout box, and the set needs some visible text. For a typewriter, capture the complete line with every letter visible. Hidden suffixes, missing layout boxes and CSS case changes can prevent `textContent` from matching the displayed text. The error identifies the zero-based layout index. For custom source mappings, capture with `DomText`, reserve the union of characters with `extraGlyphs`, then pass your shared CPU atlas and layouts to `encodeBakedSdf` from `ultra-text/sdf`.

The default `bakeSize` is 96 texels. Try 48 for small text, then check it at the largest display size. If the glyphs exceed one atlas, the bake rejects: lower `bakeSize`, increase `maxAtlasSize` or split the captions into sets. To cancel a long bake, pass an `AbortSignal` as `signal`.

Save the returned `Uint8Array` as `captions.uts` in your asset build. Serve it with Brotli or gzip. Only the monochrome R8 field, fixed layout data and optional reveal maps are serialized. Each glyph is one shape in its text color, so a color emoji becomes a solid silhouette. Underlines, highlights, text shadows, strokes, inline SVG, borders, panels and interactive elements stay with your UI. Captions draw the exact font outline without the `tone` of live text, so they look slightly lighter than the same HTML on a Mac.

## Load and draw

The runtime imports only `ultra-text/sdf`. Start asynchronous compilation while the bytes download. Match the render pass color format (`-srgb` formats receive linear colors, all others the sRGB values) and, if present, its `sampleCount` and `depthFormat`. The example assumes one single-sample color attachment with no depth and positions the caption 16 layout units from the lower left.

```ts
import { createVanillaSdfPipelineAsync, decodeBakedSdf, type VanillaSdfBatch } from 'ultra-text/sdf'

export async function loadCaptions(
  device: GPUDevice,
  format: GPUTextureFormat,
  viewWidth: number,
  viewHeight: number,
) {
  const [renderer, file] = await Promise.all([
    createVanillaSdfPipelineAsync(device, { format }),
    fetch('/captions.uts').then(async (response) => {
      if (!response.ok) throw new Error(response.statusText)
      return decodeBakedSdf(new Uint8Array(await response.arrayBuffer()))
    }),
  ])
  const x = 2 / viewWidth
  const y = 2 / viewHeight
  const transform = [x, 0, 0, 0, 0, y, 0, 0, 0, 0, 0, 0, 16 * x - 1, 16 * y - 1, 0, 1]
  const batches: VanillaSdfBatch[] = []
  try {
    for (const { glyphs, reveal } of file.layouts) {
      batches.push(renderer.prepare(file.atlas, glyphs, { transform, reveal }))
    }
  } catch (error) {
    for (const batch of batches) batch.dispose()
    throw error
  }
  return {
    draw(pass: GPURenderPassEncoder, index: number, visible?: number) {
      batches[index]?.draw(pass, visible)
    },
    dispose() {
      for (const batch of batches) batch.dispose()
    },
  }
}
```

Call `captions.draw(pass, lineIndex, visible)` before you end your pass. The renderer binds a pipeline, group 0 and vertex slot 0. Rebind your own state before subsequent scene draws. Output is premultiplied. Your code owns pass completion and queue submission.

- **Reveal** uses Unicode code points. Spaces and newlines consume a step. A split grapheme appears together at its final code point. Omit `visible` to show the whole line. Without a reveal map it counts glyphs. For transformed or reordered text, supply a matching nondecreasing `Uint32Array` in draw order.
- **Reuse** one pipeline and one atlas object. Preparing the first batch uploads the R8 texture. Drawing changes only the instance count. Call `batch.setTransform(matrix)` before submission to update the column-major local-to-clip transform. Glyphs lie at local `z = 1`: a camera matrix must keep that plane between its near and far planes, or the whole caption is clipped. Use separate batches for different transforms in one submission.
- **Lifetime** ends with `captions.dispose()` after the last submit. The last batch releases the shared CPU texture upload. For a live GPU atlas, keep its owner alive through submission and dispose it separately.
- **Interaction** stays in the app. Keep accessible text and focusable controls in the DOM. Use `pointer-events: none` on a display-only canvas overlay so underlying controls receive input. Announce whole lines instead of every reveal step.
