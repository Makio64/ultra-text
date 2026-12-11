import type { svgToWindfoilOutlines } from './svg/convert.js'
import type {
  GlyphRequest,
  SvgEmojiOutlineProviderOptions,
  WindfoilGlyphOutline,
  WindfoilOutlineLayer,
} from '../types.js'
import { abortable, throwIfAborted } from './abortable.js'

const UNSUPPORTED_WARNINGS = new Set([
  'stroke-ignored',
  'unsupported-element',
  'clip-path-ignored',
  'mask-ignored',
  'filter-ignored',
  'evenodd-ambiguous',
])

interface EmMetrics {
  readonly unitsPerEm: number
  readonly ascent: number
  readonly descent: number
}

let convertSvg: typeof svgToWindfoilOutlines | undefined

/** Lazily loaded only after an app resolves an emoji SVG. */
export function createEmojiConverter() {
  const advances = new Map<string, number>()
  const emValues = new Map<string, EmMetrics | null>()
  const emPending = new Map<
    string,
    { controller: AbortController; promise: Promise<EmMetrics | null>; users: number }
  >()
  let context: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null = null

  const resolveEm = async (
    request: GlyphRequest,
    options: SvgEmojiOutlineProviderOptions,
    signal: AbortSignal,
  ): Promise<EmMetrics | null> => {
    if (options.em) return options.em
    throwIfAborted(signal)
    const fontKey = request.font.key
    if (emValues.has(fontKey)) return emValues.get(fontKey)!
    let entry = emPending.get(fontKey)
    if (!entry) {
      const controller = new AbortController()
      const created = {
        controller,
        users: 0,
        promise: Promise.resolve().then(async () => {
          throwIfAborted(controller.signal)
          const text = await abortable(
            Promise.resolve(
              options.text({ ...request, key: `${fontKey}\0M`, character: 'M' }, controller.signal),
            ),
            controller.signal,
          )
          throwIfAborted(controller.signal)
          if (!text) {
            emValues.set(fontKey, null)
            return null
          }
          const upm = 2048
          const descent = (text.descent / text.unitsPerEm) * upm
          const em: EmMetrics = { unitsPerEm: upm, ascent: upm + descent, descent }
          emValues.set(fontKey, em)
          return em
        }),
      }
      created.promise = created.promise.finally(() => {
        if (emPending.get(fontKey) === created) emPending.delete(fontKey)
      })
      emPending.set(fontKey, created)
      entry = created
    }
    entry.users++
    try {
      return await abortable(entry.promise, signal)
    } finally {
      entry.users--
      if (!entry.users && emPending.get(fontKey) === entry) {
        emPending.delete(fontKey)
        entry.controller.abort()
      }
    }
  }

  return async (
    svg: string,
    request: GlyphRequest,
    options: SvgEmojiOutlineProviderOptions,
    signal: AbortSignal,
  ): Promise<WindfoilGlyphOutline | null> => {
    throwIfAborted(signal)
    const em = await resolveEm(request, options, signal)
    if (!em) return null
    const upm = em.unitsPerEm
    const descent = em.descent
    if (!convertSvg) {
      const mod = await abortable(import('./svg/convert.js'), signal)
      convertSvg ??= mod.svgToWindfoilOutlines
    }
    throwIfAborted(signal)
    const result = convertSvg(svg, { em })
    if (
      result.layers.some((layer) => layer.paint.type === 'unsupported') ||
      result.warnings.some((warning) => UNSUPPORTED_WARNINGS.has(warning.code))
    ) {
      return null
    }
    let advance = advances.get(`${request.font.canvasFont}\0${request.character}`)
    if (advance === undefined) {
      context ??=
        typeof OffscreenCanvas !== 'undefined'
          ? new OffscreenCanvas(1, 1).getContext('2d')
          : document.createElement('canvas').getContext('2d')
      if (!context) throw new Error('SVG emoji advance measurement requires a 2D canvas')
      context.font = request.font.canvasFont
      advance = (context.measureText(request.character).width / request.font.size) * upm
      advances.set(`${request.font.canvasFont}\0${request.character}`, advance)
    }
    const dx = (advance - result.outline.bbox[2] - result.outline.bbox[0]) / 2
    const shiftBox = (bbox: WindfoilGlyphOutline['bbox']): WindfoilGlyphOutline['bbox'] => [
      bbox[0] + dx,
      bbox[1],
      bbox[2] + dx,
      bbox[3],
    ]
    const layers: WindfoilOutlineLayer[] = result.layers.map((layer) => {
      const src = layer.outline.quadratics
      const quadratics = new Float64Array(src.length)
      for (let i = 0; i < src.length; i += 2) {
        quadratics[i] = src[i]! + dx
        quadratics[i + 1] = src[i + 1]!
      }
      return {
        quadratics,
        bbox: shiftBox(layer.outline.bbox),
        paint:
          layer.paint.type === 'linear' ||
          layer.paint.type === 'radial' ||
          layer.paint.type === 'sweep'
            ? {
                ...layer.paint,
                transform: (([a, b, c, d, e, f]) => [a, b, c, d, e + dx, f] as const)(
                  layer.paint.transform ?? [1, 0, 0, 1, 0, 0],
                ),
              }
            : (layer.paint as WindfoilOutlineLayer['paint']),
      }
    })
    const outline: WindfoilGlyphOutline = {
      unitsPerEm: upm,
      ascent: em.ascent,
      descent,
      bbox: shiftBox(result.outline.bbox),
      quadratics: [],
      layers,
    }
    throwIfAborted(signal)
    return outline
  }
}
