import { withImmutableCapture } from '../dom/markup.js'
import { collectDomSnapshot } from '../dom/snapshot.js'
import type { GlyphRequest } from '../types.js'
import { abortable } from '../windfoil/abortable.js'
import { encodeBakedSdf } from './bakedSdf.js'
import { createGlyphReveal } from './glyphReveal.js'
import { rasterizeGlyphAtlas, releaseCanvas, type RasterizeOptions } from './rasterize.js'
import { packGlyphInstances } from './vanillaCore.js'
import { buildVanillaCpuSdfAtlas } from './vanillaCpuAtlas.js'

export interface BakeSdfLinesOptions extends Pick<
  RasterizeOptions,
  'bakeSize' | 'padding' | 'maxAtlasSize' | 'signal'
> {
  /** Use a worker for CPU encoding when available. */
  cpuWorker?: boolean
}

/**
 * Bake a set of connected, styled text elements into one monochrome SDF file.
 * Each input produces one fixed layout in order. All lines share one CPU atlas.
 * Reveals count code points in each element's textContent, including whitespace.
 * Use off-screen layout boxes for capture. Hidden or transformed text that no
 * longer matches the source cannot be revealed this way.
 */
export async function bakeSdfLines(
  elements: readonly HTMLElement[],
  options: BakeSdfLinesOptions = {},
): Promise<Uint8Array<ArrayBuffer>> {
  const { signal, bakeSize = 96 } = options
  signal?.throwIfAborted()
  const first = elements[0]
  if (!first) throw new RangeError('bakeSdfLines: provide at least one text element')
  const doc = first.ownerDocument
  // Flush style once so web fonts used by newly mounted captions start loading.
  first.getBoundingClientRect()
  const fonts = doc.fonts as FontFaceSet | undefined
  await abortable(Promise.resolve(fonts?.ready), signal)

  const requests = new Map<string, GlyphRequest>()
  const lines = elements.map((element, index) => {
    if (element.ownerDocument !== doc)
      throw new Error(`bakeSdfLines: layout ${index} belongs to another document`)
    try {
      const snapshot = withImmutableCapture(() =>
        collectDomSnapshot(element, {
          bakeSize,
          colorGlyphs: 'none',
          includeRootBackground: false,
        }),
      )
      for (const request of snapshot.requests) requests.set(request.key, request)
      const reveal = createGlyphReveal(element.textContent, snapshot, { glyphs: requests })
      return { snapshot, reveal }
    } catch (cause) {
      const reason = cause instanceof Error ? cause.message : String(cause)
      throw new Error(
        `bakeSdfLines: layout ${index}: ${reason}. Use visible text in source order with a layout box.`,
        { cause },
      )
    }
  })
  if (!lines.some(({ reveal }) => reveal.length))
    throw new Error('bakeSdfLines: at least one layout must contain visible text')

  // Live text settles for the fallback of a web font that fails. A file is kept, so it must not.
  const texts = new Map<string, string>()
  for (const { font, character } of requests.values())
    texts.set(font.canvasFont, (texts.get(font.canvasFont) ?? '') + character)
  if (fonts) await abortable(Promise.all(Array.from(texts, (args) => fonts.load(...args))), signal)

  const raster = await rasterizeGlyphAtlas(doc, [...requests.values()], {
    ...options,
    // A file keeps the size that was asked for: glyphs that do not fit are an error.
    adaptiveBakeSize: false,
    colorGlyphs: 'none',
    trimSideBearings: true,
    gpuUpload: false,
  })
  const atlas = await buildVanillaCpuSdfAtlas(raster, options).finally(() =>
    releaseCanvas(raster.canvas),
  )
  try {
    signal?.throwIfAborted()
    return encodeBakedSdf(
      atlas,
      lines.map(({ snapshot, reveal }, index) => {
        const glyphs = packGlyphInstances(snapshot, atlas, 0, undefined, {
          omitUnclipped: true,
          omitZeroMeta: true,
        })
        if (glyphs.count !== reveal.length)
          throw new Error(`bakeSdfLines: layout ${index} has glyphs missing from the atlas`)
        return { width: snapshot.width, height: snapshot.height, glyphs, reveal }
      }),
    )
  } finally {
    atlas.dispose()
  }
}
