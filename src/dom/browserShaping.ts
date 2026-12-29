import type {
  DomSdfOptions,
  GlyphLayout,
  FontStyleSnapshot,
  GlyphRequest,
  TextDecorationLayout,
} from '../types.js'
import {
  createSharedMeasureContext,
  isNativeMeasureBrowser,
  setCanvasLanguage,
} from './fontCanvas.js'
import { precedingCharacter, transformText, type TextTransform } from './textTransform.js'

interface InlineStyle {
  readonly font: FontStyleSnapshot
  readonly fontSize: number
  readonly layoutFont?: string
  readonly letterSpacing: number
  readonly wordSpacing: number
  readonly color: readonly [number, number, number, number]
  readonly decorations: readonly TextDecorationLayout[]
  readonly z: number
  readonly transform: TextTransform | null
}

let cachedSegmenter: Intl.Segmenter | undefined
const getSegmenter = (): Intl.Segmenter =>
  (cachedSegmenter ??= new Intl.Segmenter(undefined, { granularity: 'grapheme' }))

const nativeFnCache = new WeakMap<object, boolean>()
function isNativeFn(fn: unknown): boolean {
  if (typeof fn !== 'function' || 'mock' in fn) return false
  let cached = nativeFnCache.get(fn)
  if (cached === undefined) {
    cached = Function.prototype.toString.call(fn).includes('[native')
    nativeFnCache.set(fn, cached)
  }
  return cached
}
const sharedRanges = new WeakMap<Document, Range>()
const fallbackLangContexts = new WeakMap<Document, CanvasRenderingContext2D | null>()
const HAS_RTL = /[\u0590-\u08ff\u200f\u202b\u202e\u2067\ufb1d-\ufeff]/
const HAS_LTR = /[A-Za-z0-9\u00c0-\u02b8\u0370-\u052f\u200e\u202a\u202d\u2066]/

interface CaptureContext {
  readonly style: (element: Element) => CSSStyleDeclaration
  readonly inline: (parent: HTMLElement) => InlineStyle | null
  readonly signal: AbortSignal | undefined
  readonly options: DomSdfOptions
  readonly svg?: (element: Element, sequence: number) => void
  /** Told each measured grapheme box, so the capture can find the browser's baseline. */
  readonly box?: (
    font: FontStyleSnapshot,
    box: {
      readonly left: number
      readonly top: number
      readonly right: number
      readonly bottom: number
      readonly width: number
      readonly height: number
    },
  ) => void
}

// A single text node can reuse the ordered line boxes returned by the initial
// Range. Fragmented lines, columns and very small boxes can make that order
// ambiguous. Rotation or skew can change a box's height when the Range shrinks.
function canReuseLineBoxes(node: Text, rects: DOMRectList, context: CaptureContext): boolean {
  if (rects.length < 4 || node.assignedSlot || node.getRootNode() !== node.ownerDocument)
    return false
  for (let i = 0; i < rects.length; i++) {
    const r = rects[i]!
    if (r.width <= 0 || r.height <= 0.5 || (i > 0 && r.top < rects[i - 1]!.bottom)) return false
  }
  for (let el = node.parentElement; el; el = el.parentElement) {
    const css = context.style(el)
    if (
      (css.transform && css.transform !== 'none') ||
      (css.rotate && css.rotate !== 'none') ||
      (css.offsetPath && css.offsetPath !== 'none') ||
      el.assignedSlot
    )
      return false
  }
  return true
}

/** Applied only by the opt-in atlas path; ordinary glyphs also reset shared Canvas state. */
export function setShapingContext(context: CanvasRenderingContext2D, request: GlyphRequest): void {
  const slice = request.shaping?.slice
  if (slice && !(slice[0] >= 0 && slice[0] < slice[1] && slice[1] <= 1)) {
    throw new RangeError('Browser shaping slices must satisfy 0 <= start < end <= 1')
  }
  context.direction = request.shaping?.direction ?? 'inherit'
  setCanvasLanguage(context, request.shaping?.language ?? request.font.language)
  const size = request.shaping
    ? Number.parseFloat(/[\d.]+px/.exec(request.font.canvasFont)?.[0] ?? '0')
    : 0
  context.letterSpacing = `${(request.shaping?.letterSpacing ?? 0) * size}px`
  context.wordSpacing = `${(request.shaping?.wordSpacing ?? 0) * size}px`
}

/** Native helpers and measured descents are shared only within one capture. */
export function createBrowserCapture(document: Document) {
  let localRange: Range | undefined
  let localMc: CanvasRenderingContext2D | null | undefined
  let initMc = false
  const descents = new Map<FontStyleSnapshot, Map<string, number>>()
  return (
    block: HTMLElement,
    ctx: CaptureContext & {
      readonly blockIndex: number
      readonly rootRect: DOMRect
      readonly invScale: number
      readonly clip: [number, number, number, number]
      readonly glyphs: GlyphLayout[]
      readonly requests: Map<string, GlyphRequest>
      readonly measuresBaselines: boolean
      readonly textRuns: (readonly [FontStyleSnapshot, number, number])[]
      readonly includeTextBox: (box: {
        readonly left: number
        readonly top: number
        readonly bottom: number
        readonly width: number
        readonly height: number
      }) => void
      readonly trackLayoutGrid: (left: number, width: number) => void
      readonly boxHeights: Map<FontStyleSnapshot, number>
    },
  ): number => {
    const nativeBrowser = isNativeMeasureBrowser(document)
    const nativeRange =
      nativeBrowser && isNativeFn((document as { createRange?: unknown }).createRange)
    let range = nativeRange ? sharedRanges.get(document) : localRange
    if (!range) {
      range = document.createRange()
      if (nativeRange) sharedRanges.set(document, range)
      else localRange = range
    }
    if (!initMc) {
      initMc = true
      localMc = createSharedMeasureContext(document)
    }
    const mc = localMc ?? null
    const { blockIndex, rootRect, invScale, clip, glyphs, requests } = ctx
    const lineSeqs = new Map<number, number>()
    const textRunsStart = ctx.textRuns.length
    let prevRun = -1
    let seq = 0
    let bo: number | undefined
    let motionOrigin!: readonly [number, number, number]
    let motionIdx = (glyphs.at(-1)?.motionOrigin?.[2] ?? -1) + 1
    const fullContext: CaptureContext = {
      ...ctx,
      box(
        font: FontStyleSnapshot,
        box: { left: number; top: number; bottom: number; width: number; height: number },
      ): void {
        ctx.includeTextBox(box)
        if (ctx.measuresBaselines) {
          ctx.trackLayoutGrid(box.left, box.width)
          if (!ctx.boxHeights.has(font)) ctx.boxHeights.set(font, box.height)
        }
      },
    }
    try {
      for (const entry of captureBrowserRuns(block, fullContext, range)) {
        if ('svg' in entry) {
          ctx.svg?.(entry.svg, seq)
          motionIdx = (glyphs.at(-1)?.motionOrigin?.[2] ?? motionIdx) + 1
          continue
        }
        const { inline, bounds, request, run } = entry
        requests.set(request.key, request)
        const top4 = Math.round(bounds.top * 4)
        if (run !== prevRun) {
          seq = lineSeqs.get(top4) ?? 0
          lineSeqs.set(top4, seq + 1)
          prevRun = run
          const sl = request.shaping?.slice ?? [0, 1]
          const w = bounds.width / (sl[1] - sl[0])
          motionOrigin = [
            (bounds.left - w * sl[0] + w / 2 - rootRect.left) * invScale,
            (rootRect.bottom - (bounds.top + bounds.bottom) / 2) * invScale,
            motionIdx++,
          ]
          if (mc) {
            let byText = descents.get(request.font)
            if (!byText) descents.set(request.font, (byText = new Map<string, number>()))
            const lang = request.shaping?.language ?? ''
            const mk = lang ? `${lang}\u0000${request.character}` : request.character
            let d = byText.get(mk)
            if (d === undefined) {
              let measureCtx: CanvasRenderingContext2D | null = mc
              const canvasEl = (measureCtx as { canvas?: HTMLCanvasElement }).canvas
              if (lang && !('lang' in measureCtx) && !(canvasEl && 'lang' in canvasEl)) {
                let fb = fallbackLangContexts.get(document)
                if (fb === undefined) {
                  fb = document.createElement('canvas').getContext('2d')
                  fallbackLangContexts.set(document, fb)
                }
                measureCtx = fb ?? mc
              }
              const targetCanvas = (measureCtx as { canvas?: HTMLCanvasElement }).canvas
              if (targetCanvas && 'lang' in targetCanvas) {
                targetCanvas.lang = lang
              }
              if ('lang' in measureCtx) measureCtx.lang = lang || 'inherit'
              measureCtx.font =
                inline.layoutFont?.split('\u0000')[0] ??
                request.font.canvasFont.replace(/[\d.]+px/, `${inline.font.size}px`)
              d = measureCtx.measureText(request.character).fontBoundingBoxDescent
              byText.set(mk, d)
            }
            bo = d * invScale
          }
        }
        const idx = glyphs.length
        glyphs.push({
          glyphKey: request.key,
          fontSize: inline.fontSize,
          originX: (bounds.left - rootRect.left) * invScale,
          lineBottom: (rootRect.bottom - bounds.bottom) * invScale,
          ...(bo !== undefined && Number.isFinite(bo) ? { baselineOffset: bo } : {}),
          motionOrigin,
          advance: bounds.width * invScale,
          decorations: inline.decorations,
          decorationWidth: bounds.width * invScale,
          block: blockIndex,
          breakBefore: 'hard',
          clip,
          color: inline.color,
          sequence: seq,
          z: inline.z,
        })
        if (ctx.measuresBaselines) {
          const runs = ctx.textRuns as [FontStyleSnapshot, number, number][]
          if (runs.length > textRunsStart) {
            const last = runs[runs.length - 1]!
            if (last[0] === request.font && last[2] === idx) {
              last[2] = idx + 1
            } else {
              runs.push([request.font, idx, idx + 1])
            }
          } else {
            runs.push([request.font, idx, idx + 1])
          }
        }
      }
      return lineSeqs.size
    } finally {
      if (nativeRange) {
        const docEl = document.documentElement as HTMLElement | null
        if (docEl) range.setStart(docEl, 0)
        range.collapse(true)
      }
      if (mc && 'lang' in mc && mc.lang !== 'inherit') mc.lang = 'inherit'
    }
  }
}

interface BrowserTextRun {
  readonly run: number
  readonly inline: InlineStyle
  readonly request: GlyphRequest
  readonly bounds: { left: number; top: number; right: number; bottom: number; width: number }
}

export function validateBrowserShaping(options: DomSdfOptions): void {
  if (options.layoutEngine === 'pretext' || options.reshape) {
    throw new Error('textShaping "browser" requires Range without a reshape callback')
  }
  if (
    options.textBackend === 'windfoil' &&
    !['sdf', 'sdf-glyphs'].includes(options.windfoil?.fallback ?? '')
  ) {
    throw new Error('textShaping "browser" requires SDF or windfoil.fallback: "sdf"')
  }
  if (typeof Intl.Segmenter !== 'function') {
    throw new Error('textShaping "browser" requires Intl.Segmenter')
  }
}

/** Keep native shaping context intact, including across equivalent inline markup. */
function captureBrowserRuns(
  block: HTMLElement,
  context: CaptureContext,
  range: Range,
): (BrowserTextRun | { svg: Element })[] {
  const result: (BrowserTextRun | { svg: Element })[] = []
  let nodes: Text[] = []
  let inline: InlineStyle | null = null
  let shaping: NonNullable<GlyphRequest['shaping']> | null = null
  let styleKey = ''
  let preserveNewlines = false
  let shapingKey = ''

  const scratchBox = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }
  const emitBox = (
    font: FontStyleSnapshot,
    left: number,
    top: number,
    right: number,
    bottom: number,
    width: number,
    height: number,
  ): void => {
    if (!context.box) return
    scratchBox.left = left
    scratchBox.top = top
    scratchBox.right = right
    scratchBox.bottom = bottom
    scratchBox.width = width
    scratchBox.height = height
    context.box(font, scratchBox)
  }

  const pushTiles = (
    activeInline: InlineStyle,
    activeShaping: NonNullable<GlyphRequest['shaping']>,
    activeShapingKey: string,
    bounds: BrowserTextRun['bounds'],
    character: string,
  ): void => {
    if (!/[^\s\p{Cf}]/u.test(character)) return
    const tileW = Math.max(
      1,
      ((context.options.maxAtlasSize ?? 2048) - 2 * (context.options.padding ?? 12) - 4) * 0.9,
    )
    const tiles = Math.max(
      1,
      Math.ceil(
        ((bounds.width / activeInline.font.size) * (context.options.bakeSize ?? 96)) / tileW,
      ),
    )
    for (let t = 0; t < tiles; t++) {
      const sl = [t / tiles, (t + 1) / tiles] as const
      const st = tiles > 1 ? { ...activeShaping, slice: sl } : activeShaping
      result.push({
        run: result.length - t,
        inline: activeInline,
        bounds:
          tiles === 1
            ? bounds
            : {
                ...bounds,
                left: bounds.left + bounds.width * sl[0],
                right: bounds.left + bounds.width * sl[1],
                width: bounds.width / tiles,
              },
        request: {
          key: `${activeInline.font.key}\u0000browser:${tiles === 1 ? activeShapingKey : JSON.stringify(st)}:${character}`,
          character,
          font: activeInline.font,
          shaping: st,
        },
      })
    }
  }

  const isAsciiWs = (c: number): boolean => c === 32 || c === 9 || c === 10 || c === 13

  const flush = (): void => {
    if (!inline || !shaping || nodes.length === 0) return
    const activeInline = inline
    const activeShaping = shaping
    const activeShapingKey = shapingKey
    const nodeCount = nodes.length
    let source = ''
    let nodeEnds: number[] | null = null
    if (nodeCount === 1) {
      source = nodes[0]!.data
    } else {
      nodeEnds = new Array<number>(nodeCount)
      for (let i = 0; i < nodeCount; i++) {
        source += nodes[i]!.data
        nodeEnds[i] = source.length
      }
    }

    let startIdx = 0
    let endIdx = source.length
    while (startIdx < endIdx && isAsciiWs(source.charCodeAt(startIdx))) startIdx++
    while (endIdx > startIdx && isAsciiWs(source.charCodeAt(endIdx - 1))) endIdx--
    if (startIdx >= endIdx) {
      nodes = []
      return
    }

    const setRange = (from: number, to: number): void => {
      if (nodeCount === 1) {
        range.setStart(nodes[0]!, from)
        range.setEnd(nodes[0]!, to)
        return
      }
      let ni = 0
      let prevEnd = 0
      while (ni < nodeCount - 1 && from >= nodeEnds![ni]!) {
        prevEnd = nodeEnds![ni++]!
      }
      range.setStart(nodes[ni]!, from - prevEnd)
      while (ni < nodeCount - 1 && to > nodeEnds![ni]!) {
        prevEnd = nodeEnds![ni++]!
      }
      range.setEnd(nodes[ni]!, to - prevEnd)
    }

    let hasControl = false
    for (let i = startIdx; i < endIdx; i++) {
      const c = source.charCodeAt(i)
      if (c === 9 || c === 10 || c === 13) {
        hasControl = true
        break
      }
    }

    const transform = activeInline.transform
    const sliceCharacter = (sliceStart: number, sliceEnd: number): string => {
      if (!transform) {
        const raw = source.slice(sliceStart, sliceEnd)
        return hasControl && !preserveNewlines ? raw.replace(/\r\n|[\t\n\r]/g, ' ') : raw
      }
      if (nodeCount === 1) {
        const raw = source.slice(sliceStart, sliceEnd)
        const text = hasControl && !preserveNewlines ? raw.replace(/\r\n|[\t\n\r]/g, ' ') : raw
        const data = nodes[0]!.data
        return transformText(
          text,
          transform,
          transform.caseMap !== 'capitalize'
            ? undefined
            : sliceStart > 0
              ? Array.from(data.slice(Math.max(0, sliceStart - 2), sliceStart)).pop()
              : precedingCharacter(nodes[0]!, context.style),
        )
      }
      let out = ''
      let nodeStart = 0
      for (let ni = 0; ni < nodeCount; ni++) {
        const nodeEnd = nodeEnds![ni]!
        if (nodeEnd > sliceStart && nodeStart < sliceEnd) {
          const pStart = sliceStart > nodeStart ? sliceStart : nodeStart
          const pEnd = sliceEnd < nodeEnd ? sliceEnd : nodeEnd
          const raw = source.slice(pStart, pEnd)
          const text = hasControl && !preserveNewlines ? raw.replace(/\r\n|[\t\n\r]/g, ' ') : raw
          const offset = pStart - nodeStart
          const data = nodes[ni]!.data
          out += transformText(
            text,
            transform,
            transform.caseMap !== 'capitalize'
              ? undefined
              : offset > 0
                ? Array.from(data.slice(Math.max(0, offset - 2), offset)).pop()
                : precedingCharacter(nodes[ni]!, context.style),
          )
        }
        nodeStart = nodeEnd
        if (nodeStart >= sliceEnd) break
      }
      return out
    }

    const runPerGrapheme = (fromOffset: number, toOffset: number): void => {
      const sub =
        fromOffset === 0 && toOffset === source.length ? source : source.slice(fromOffset, toOffset)
      let nodeIndex = 0
      let nodeOffset = 0
      let text = ''
      // Blink maps each text node on its own, so a transformed run notes where its text enters
      // one: case context stops there, and `capitalize` reads the character before each piece.
      let pieces: { readonly at: number; readonly node: number; readonly offset: number }[] = []
      let bounds: BrowserTextRun['bounds'] | null = null
      const append = (segment: string, index: number, node: number, nodeStart: number): void => {
        for (let from = index; transform;) {
          if (pieces.at(-1)?.node !== node)
            pieces.push({ at: text.length + from - index, node, offset: from - nodeStart })
          // A cluster can continue into the next text node across inline markup.
          from = nodeStart + nodes[node]!.length
          if (index + segment.length <= from || node === nodes.length - 1) break
          nodeStart = from
          node++
        }
        text += segment
      }
      const emit = (): void => {
        const run = text.replace(/ +$/u, '')
        let character = run
        if (transform) {
          character = ''
          for (const [index, piece] of pieces.entries()) {
            const end = Math.min(pieces[index + 1]?.at ?? run.length, run.length)
            if (end <= piece.at) continue
            const data = nodes[piece.node]!.data
            character += transformText(
              run.slice(piece.at, end),
              transform,
              transform.caseMap !== 'capitalize'
                ? undefined
                : piece.offset > 0
                  ? Array.from(data.slice(Math.max(0, piece.offset - 2), piece.offset)).pop()
                  : precedingCharacter(nodes[piece.node]!, context.style),
            )
          }
        }
        if (bounds) pushTiles(activeInline, activeShaping, activeShapingKey, bounds, character)
        bounds = null
        text = ''
        pieces = []
      }
      const locate = (offset: number): void => {
        while (nodeIndex < nodes.length - 1 && offset >= nodeOffset + nodes[nodeIndex]!.length) {
          nodeOffset += nodes[nodeIndex++]!.length
        }
      }
      for (const part of getSegmenter().segment(sub)) {
        context.signal?.throwIfAborted()
        const seg = part.segment
        const srcIndex = fromOffset + part.index
        const c0 = seg.charCodeAt(0)
        if (c0 <= 32) {
          if (seg.length === 1 ? isAsciiWs(c0) : /^[\t\n\r ]+$/u.test(seg)) {
            if (preserveNewlines && c0 !== 32 && (seg.length === 1 || /[\n\r\t]/u.test(seg))) emit()
            else if (bounds) text += ' '
            continue
          }
        }
        locate(srcIndex)
        const firstNode = nodeIndex
        const firstStart = nodeOffset
        range.setStart(nodes[nodeIndex]!, srcIndex - nodeOffset)
        const end = srcIndex + seg.length
        locate(end)
        range.setEnd(nodes[nodeIndex]!, end - nodeOffset)
        const box = range.getBoundingClientRect()
        const width = box.width
        const height = box.height
        if (height <= 0 || width <= 0) {
          // Joiners, isolates, combining marks, and other bidi controls still participate in shaping.
          if (bounds ? /^[\p{Cf}\p{M}]+$/u.test(seg) : /^\p{Cf}+$/u.test(seg))
            append(seg, srcIndex, firstNode, firstStart)
          continue
        }
        const left = box.left
        const right = box.right
        const top = box.top
        const bottom = box.bottom
        emitBox(activeInline.font, left, top, right, bottom, width, height)
        if (bounds && (Math.abs(top - bounds.top) > 0.5 || Math.abs(bottom - bounds.bottom) > 0.5))
          emit()
        append(seg, srcIndex, firstNode, firstStart)
        if (bounds) {
          if (left < bounds.left) bounds.left = left
          if (right > bounds.right) bounds.right = right
          if (top < bounds.top) bounds.top = top
          if (bottom > bounds.bottom) bounds.bottom = bottom
          bounds.width = bounds.right - bounds.left
        } else {
          bounds = { left, right, top, bottom, width }
        }
      }
      emit()
    }

    const emitSingleRects = (sliceStart: number, sliceEnd: number, rects: DOMRectList): number => {
      let nonZero = 0
      let left = Infinity
      let right = -Infinity
      let top = Infinity
      let bottom = -Infinity
      let minTop = Infinity
      let maxTop = -Infinity
      let minBottom = Infinity
      let maxBottom = -Infinity
      for (let i = 0, len = rects.length; i < len; i++) {
        const r = rects[i]!
        if (r.width <= 0 || r.height <= 0) continue
        nonZero++
        if (r.left < left) left = r.left
        if (r.right > right) right = r.right
        if (r.top < top) top = r.top
        if (r.bottom > bottom) bottom = r.bottom
        if (r.top < minTop) minTop = r.top
        if (r.top > maxTop) maxTop = r.top
        if (r.bottom < minBottom) minBottom = r.bottom
        if (r.bottom > maxBottom) maxBottom = r.bottom
      }
      if (nonZero === 0) return 0
      if (maxTop - minTop > 0.5 || maxBottom - minBottom > 0.5) return -1
      let hasSpace = false
      for (let i = sliceStart; i < sliceEnd; i++) {
        if (isAsciiWs(source.charCodeAt(i))) {
          hasSpace = true
          break
        }
      }
      if (
        hasSpace &&
        (activeShaping.direction === 'rtl'
          ? nodeCount > 1 || HAS_LTR.test(source.slice(sliceStart, sliceEnd))
          : HAS_RTL.test(source.slice(sliceStart, sliceEnd)))
      ) {
        let wNonZero = 0
        let wLeft = Infinity
        let wRight = -Infinity
        let wTop = Infinity
        let wBottom = -Infinity
        let p = sliceStart
        while (p < sliceEnd) {
          while (p < sliceEnd && isAsciiWs(source.charCodeAt(p))) p++
          if (p >= sliceEnd) break
          let wEnd = p + 1
          while (wEnd < sliceEnd && !isAsciiWs(source.charCodeAt(wEnd))) wEnd++
          setRange(p, wEnd)
          const wRects = range.getClientRects()
          for (let i = 0, len = wRects.length; i < len; i++) {
            const r = wRects[i]!
            if (r.width <= 0 || r.height <= 0) continue
            wNonZero++
            if (r.left < wLeft) wLeft = r.left
            if (r.right > wRight) wRight = r.right
            if (r.top < wTop) wTop = r.top
            if (r.bottom > wBottom) wBottom = r.bottom
            emitBox(activeInline.font, r.left, r.top, r.right, r.bottom, r.width, r.height)
          }
          p = wEnd
        }
        if (wNonZero === 0) return 0
        pushTiles(
          activeInline,
          activeShaping,
          activeShapingKey,
          { left: wLeft, right: wRight, top: wTop, bottom: wBottom, width: wRight - wLeft },
          sliceCharacter(sliceStart, sliceEnd),
        )
        return 1
      }
      for (let i = 0, len = rects.length; i < len; i++) {
        const r = rects[i]!
        if (r.width <= 0 || r.height <= 0) continue
        emitBox(activeInline.font, r.left, r.top, r.right, r.bottom, r.width, r.height)
      }
      pushTiles(
        activeInline,
        activeShaping,
        activeShapingKey,
        { left, right, top, bottom, width: right - left },
        sliceCharacter(sliceStart, sliceEnd),
      )
      return 1
    }

    const emitPiece = (sliceStart: number, sliceEnd: number): boolean => {
      context.signal?.throwIfAborted()
      setRange(sliceStart, sliceEnd)
      const rects = range.getClientRects()
      if (rects.length === 0) return false
      const status = emitSingleRects(sliceStart, sliceEnd, rects)
      if (status === 1) return true
      if (status === 0) return false

      const segStarts: number[] = []
      for (const part of getSegmenter().segment(source.slice(sliceStart, sliceEnd))) {
        segStarts.push(sliceStart + part.index)
      }
      const segCount = segStarts.length
      if (segCount <= 1) {
        runPerGrapheme(sliceStart, sliceEnd)
        return true
      }

      segStarts.push(sliceEnd)
      let ordered = nodeCount === 1 && canReuseLineBoxes(nodes[0]!, rects, context)
      let line = 0
      let hint = Math.ceil(segCount / rects.length)
      let gStart = 0
      let tailRects: DOMRectList | null = rects
      while (gStart < segCount) {
        context.signal?.throwIfAborted()
        while (gStart < segCount) {
          const s = segStarts[gStart]!
          const e = segStarts[gStart + 1]!
          const c0 = source.charCodeAt(s)
          if (
            c0 <= 32 &&
            (e - s === 1 ? isAsciiWs(c0) : /^[\t\n\r ]+$/u.test(source.slice(s, e)))
          ) {
            gStart++
            tailRects = null
            continue
          }
          break
        }
        if (gStart >= segCount) break
        const known = ordered && line < rects.length - 1 ? rects[line] : undefined
        if (!known && !tailRects) {
          setRange(segStarts[gStart]!, sliceEnd)
          tailRects = range.getClientRects()
          if (tailRects.length === 0) {
            runPerGrapheme(segStarts[gStart]!, sliceEnd)
            return true
          }
          const done = emitSingleRects(segStarts[gStart]!, sliceEnd, tailRects)
          if (done === 1) break
          if (done === 0) {
            runPerGrapheme(segStarts[gStart]!, sliceEnd)
            return true
          }
        }

        let line1Top = known?.top ?? Infinity
        let line1Bottom = known?.bottom ?? 0
        if (tailRects && !known) {
          for (let i = 0, len = tailRects.length; i < len; i++) {
            const r = tailRects[i]!
            if (r.width > 0 && r.height > 0 && r.top < line1Top) {
              line1Top = r.top
              line1Bottom = r.bottom
            }
          }
        }
        if (line1Top === Infinity) {
          runPerGrapheme(segStarts[gStart]!, sliceEnd)
          return true
        }

        let lo = gStart + 1
        let hi = segCount - 1
        let best = gStart
        // Wrapped lines often fit a similar number of graphemes. Probe near the last
        // break, expanding until the browser brackets this one, then bisect the gap.
        let probe = Math.min(hi, gStart + hint)
        let step = 1
        let bestRects: DOMRectList | undefined
        while (lo <= hi) {
          const mid = known && lo <= probe && probe <= hi ? probe : (lo + hi) >>> 1
          setRange(segStarts[gStart]!, segStarts[mid]!)
          const midRects = range.getClientRects()
          let ok = true
          for (let i = 0, len = midRects.length; i < len; i++) {
            const r = midRects[i]!
            if (r.width <= 0 || r.height <= 0) continue
            if (Math.abs(r.top - line1Top) > 0.5 || Math.abs(r.bottom - line1Bottom) > 0.5) {
              ok = false
              break
            }
          }
          if (ok) {
            best = mid
            bestRects = midRects
            lo = mid + 1
            probe = mid + step
          } else {
            hi = mid - 1
            probe = mid - step
          }
          step *= 2
        }

        if (!bestRects) {
          if (known) {
            // Skipping whitespace can skip a box. Retry from the actual suffix.
            ordered = false
            tailRects = null
            continue
          }
          runPerGrapheme(segStarts[gStart]!, sliceEnd)
          return true
        }
        hint = best - gStart
        let trimEnd = best
        while (trimEnd > gStart) {
          const s = segStarts[trimEnd - 1]!
          const e = segStarts[trimEnd]!
          const c0 = source.charCodeAt(s)
          if (
            c0 <= 32 &&
            (e - s === 1 ? isAsciiWs(c0) : /^[\t\n\r ]+$/u.test(source.slice(s, e)))
          ) {
            trimEnd--
            continue
          }
          break
        }
        if (trimEnd > gStart) {
          let lineRects = bestRects
          if (trimEnd !== best) {
            setRange(segStarts[gStart]!, segStarts[trimEnd]!)
            lineRects = range.getClientRects()
          }
          if (
            lineRects.length === 0 ||
            emitSingleRects(segStarts[gStart]!, segStarts[trimEnd]!, lineRects) !== 1
          ) {
            runPerGrapheme(segStarts[gStart]!, sliceEnd)
            return true
          }
        }
        line++
        gStart = best
        tailRects = null
      }
      return true
    }

    if (typeof range.getClientRects === 'function') {
      if (!preserveNewlines || !hasControl) {
        if (emitPiece(startIdx, endIdx)) {
          nodes = []
          return
        }
      } else {
        let p = startIdx
        let allHandled = true
        let emittedAny = false
        while (p < endIdx) {
          let sep = p
          while (sep < endIdx) {
            const c = source.charCodeAt(sep)
            if (c === 9 || c === 10 || c === 13) break
            sep++
          }
          let pStart = p
          let pEnd = sep
          while (pStart < pEnd && source.charCodeAt(pStart) === 32) pStart++
          while (pEnd > pStart && source.charCodeAt(pEnd - 1) === 32) pEnd--
          if (pStart < pEnd) {
            if (!emitPiece(pStart, pEnd)) {
              if (!emittedAny) {
                allHandled = false
                break
              }
              runPerGrapheme(pStart, pEnd)
            }
            emittedAny = true
          }
          p = sep + 1
        }
        if (allHandled) {
          nodes = []
          return
        }
      }
    }

    runPerGrapheme(0, source.length)
    nodes = []
  }

  let blockLang: string | undefined
  const langOf = (element: Element): string =>
    element.getAttribute('lang') ??
    (element === block
      ? (blockLang ??= block.closest('[lang]')?.getAttribute('lang') ?? '')
      : element.parentElement
        ? langOf(element.parentElement)
        : '')

  const defaultIgnore = !context.options.ignoreSelector
  const defaultText = !context.options.textSelector
  const isIgnoredEl = (el: Element): boolean =>
    defaultIgnore
      ? el.hasAttribute('data-text-ignore') || el.hasAttribute('data-sdf-ignore')
      : el.matches(context.options.ignoreSelector!)
  const isNestedBlockEl = (el: Element): boolean =>
    defaultText
      ? el.hasAttribute('data-text-block') || el.hasAttribute('data-sdf-block')
      : el.matches(context.options.textSelector!)

  let svgDepth = 0
  let foDepth = 0
  if (context.svg) {
    for (let anc: Element | null = block; anc; anc = anc.parentElement) {
      if (anc.localName === 'svg') svgDepth++
      else if (anc.localName === 'foreignObject') foDepth++
    }
  }

  let prevStyle: CSSStyleDeclaration | null = null
  let cachedInline: InlineStyle | null = null
  let cachedInlinePart = ''
  let node: Node | null = block.firstChild
  while (node) {
    context.signal?.throwIfAborted()
    let enterChild: Node | null = null
    if (node.nodeType === 1) {
      const element = node as Element
      const elStyle = context.style(element)
      const display = elStyle.display
      if (
        display === 'none' ||
        element.localName === 'script' ||
        element.localName === 'style' ||
        element.localName === 'noscript'
      ) {
        if (display === 'none' && nodes.length > 0 && elStyle !== prevStyle) flush()
      } else if (
        (!defaultIgnore || !defaultText || element.hasAttributes()) &&
        (isIgnoredEl(element) || isNestedBlockEl(element))
      ) {
        if (nodes.length > 0 && display && !display.startsWith('inline') && display !== 'contents')
          flush()
      } else {
        if (
          context.svg &&
          (element.localName === 'svg' || element.localName === 'img') &&
          svgDepth === 0
        ) {
          flush()
          result.push({ svg: element })
        }
        if (element.localName === 'br') {
          flush()
        } else {
          if (
            nodes.length > 0 &&
            elStyle !== prevStyle &&
            display &&
            !display.startsWith('inline') &&
            display !== 'contents'
          ) {
            flush()
          }
          enterChild = element.firstChild
        }
      }
    } else if (node.nodeType === 3) {
      const textNode = node as Text
      const parent = textNode.parentElement!
      const nextInline =
        context.svg && svgDepth > 0 && foDepth === 0 ? null : context.inline(parent)
      if (!nextInline) flush()
      else {
        const style = context.style(parent)
        if (nextInline === inline && style === prevStyle && !parent.hasAttribute('lang')) {
          nodes.push(textNode)
        } else {
          const size = nextInline.font.size
          const whiteSpace = style.whiteSpace
          const dir = style.direction === 'rtl' ? 'rtl' : 'ltr'
          const lang = langOf(parent)
          const ls = nextInline.letterSpacing / size
          const ws = nextInline.wordSpacing / size
          const nextShaping: NonNullable<GlyphRequest['shaping']> = {
            direction: dir,
            language: lang,
            letterSpacing: ls,
            wordSpacing: ws,
          }
          const nextShapingKey = `{"direction":"${dir}","language":${lang ? JSON.stringify(lang) : '""'},"letterSpacing":${ls},"wordSpacing":${ws}}`
          if (nextInline !== cachedInline) {
            cachedInline = nextInline
            const c = nextInline.color
            cachedInlinePart = `${nextInline.font.key}|${size}|${c[0]},${c[1]},${c[2]},${c[3]}|${nextInline.decorations.length ? JSON.stringify(nextInline.decorations) : ''}|${nextInline.z}|${nextInline.transform ? JSON.stringify(nextInline.transform) : ''}`
          }
          const nextKey = `${cachedInlinePart}|${nextShapingKey}|${whiteSpace}`
          if (nextKey !== styleKey) flush()
          inline = nextInline
          prevStyle = style
          shaping = nextShaping
          shapingKey = nextShapingKey
          styleKey = nextKey
          preserveNewlines =
            whiteSpace === 'pre' ||
            whiteSpace === 'pre-wrap' ||
            whiteSpace === 'pre-line' ||
            whiteSpace === 'break-spaces'
          nodes.push(textNode)
        }
      }
    }
    if (enterChild) {
      if (context.svg) {
        const ln = (node as Element).localName
        if (ln === 'svg') svgDepth++
        else if (ln === 'foreignObject') foDepth++
      }
      node = enterChild
    } else {
      let back: Node | null = node
      while (back && back !== block) {
        const sib: Node | null = back.nextSibling
        if (sib) {
          node = sib
          break
        }
        back = back.parentNode
        if (context.svg && back && back !== block && back.nodeType === 1) {
          const ln = (back as Element).localName
          if (ln === 'svg') svgDepth--
          else if (ln === 'foreignObject') foDepth--
        }
      }
      if (!back || back === block) node = null
    }
  }
  flush()
  return result
}
