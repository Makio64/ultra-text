import {
  materializeRichInlineLineRange,
  prepareRichInline,
  walkRichInlineLineRanges,
} from '@chenglou/pretext/rich-inline'

import type { DomSdfOptions, FontStyleSnapshot, GlyphLayout, TextBlockLayout } from '../types.js'
import { glyphClusters, isEmojiGrapheme } from './clusters.js'
import { createSharedMeasureContext, isNativeMeasureBrowser } from './fontCanvas.js'
import type { InlineStyle } from './snapshot.js'
import { transformText, type TextTransform } from './textTransform.js'

const MAX_FONT_METRICS_CACHE = 64
const ASCII_CHARS = Array.from({ length: 128 }, (_, i) => String.fromCharCode(i))
interface FontMetricsEntry {
  advances: Map<string, number>
  asciiWidths: Float64Array
  pairWidths: Map<number, number>
  emojiCorrection: number
}
const sharedFontMetricsCache = new Map<string, FontMetricsEntry>()
let lastPretextFontSetSize = -1

function acquireFontEntry(
  cache: Map<string, FontMetricsEntry>,
  layoutFont: string,
): FontMetricsEntry {
  let entry = cache.get(layoutFont)
  if (entry) {
    if (cache.size > 1) {
      cache.delete(layoutFont)
      cache.set(layoutFont, entry)
    }
    return entry
  }
  if (cache.size >= MAX_FONT_METRICS_CACHE) {
    const oldestKey = cache.keys().next().value!
    entry = cache.get(oldestKey)!
    cache.delete(oldestKey)
    entry.advances.clear()
    entry.asciiWidths.fill(-1)
    entry.pairWidths.clear()
    entry.emojiCorrection = NaN
  } else {
    entry = {
      advances: new Map(),
      asciiWidths: new Float64Array(128).fill(-1),
      pairWidths: new Map(),
      emojiCorrection: NaN,
    }
  }
  cache.set(layoutFont, entry)
  return entry
}

type MutableGlyph = { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] }

export type PretextInlineStyle = InlineStyle

export interface PretextParentRecord {
  readonly owner: Element | null
  readonly inline: PretextInlineStyle | null
}

export function createPretextCapture(
  root: HTMLElement,
  document: Document,
  options: DomSdfOptions,
  bakeSize: number,
  invScale: number,
  rootRect: DOMRect,
  measuresBaselines: boolean,
  deviceScale: number,
  boxHeights: Map<FontStyleSnapshot, number>,
  glyphs: MutableGlyph[],
  displayNone: (element: Element) => boolean,
  inlineBox: (element: Element) => boolean,
  ignored: (element: Element) => boolean,
  resolveParent: (parent: HTMLElement) => PretextParentRecord,
  transformSeed: (node: Text, transform: TextTransform) => string | undefined,
  requestKey: (font: FontStyleSnapshot, keys: Map<string, string>, character: string) => string,
  parsePx: (value: string, fallback?: number, ref?: number) => number,
  canvasFont: (style: CSSStyleDeclaration, bakeSize: number) => string,
  fontMetrics: (
    context: CanvasRenderingContext2D,
    font: string,
    fontSize: number,
  ) => readonly [number, number],
  trackLayoutGrid: (box: { readonly left: number; readonly width: number }) => void,
  resolveLayoutScale: (context: CanvasRenderingContext2D) => number | undefined,
  canBreakCjk: (p: string, c: string) => boolean,
) {
  const context = createSharedMeasureContext(document)
  if (!context) {
    throw new Error('collectDomSnapshot: Canvas 2D is unavailable')
  }
  const nativeMeasure = isNativeMeasureBrowser(document)
  if (nativeMeasure) {
    const fontCount = (document.fonts as FontFaceSet | undefined)?.size ?? 0
    if (fontCount !== lastPretextFontSetSize) {
      lastPretextFontSetSize = fontCount
      sharedFontMetricsCache.clear()
    }
  }

  const measureAdvance = (
    advances: Map<string, number>,
    previous: string,
    character: string,
  ): number => {
    const cacheKey = previous ? previous + '\u0001' + character : character
    let advance = advances.get(cacheKey)
    if (advance === undefined) {
      advance = previous
        ? context.measureText(previous + character).width - measureAdvance(advances, '', previous)
        : context.measureText(character).width
      advances.set(cacheKey, advance)
    }
    return advance
  }

  let layoutScale: number | undefined
  if (measuresBaselines && deviceScale !== 1) {
    const range = document.createRange()
    const walker = document.createTreeWalker(root, 4)
    const nonWs = /\S/gu
    let samples = 4
    for (let node = walker.nextNode(); node && samples > 0; node = walker.nextNode()) {
      const text = node as Text
      const record = text.parentElement ? resolveParent(text.parentElement) : null
      if (!record?.inline || !record.owner) continue
      nonWs.lastIndex = 0
      let match: RegExpExecArray | null
      while (samples > 0 && (match = nonWs.exec(text.data)) !== null) {
        range.setStart(text, match.index)
        range.setEnd(text, match.index + match[0].length)
        const box = range.getBoundingClientRect()
        const height = box.height
        if (box.width <= 0 || height <= 0) continue
        trackLayoutGrid(box)
        if (!boxHeights.has(record.inline[1])) boxHeights.set(record.inline[1], height)
        samples--
      }
    }
    layoutScale = resolveLayoutScale(context)
  }
  const pretextScale = layoutScale ?? 1

  const runMetrics = new Map<FontStyleSnapshot, readonly [number, number]>()
  const fontMetricsCache = nativeMeasure
    ? sharedFontMetricsCache
    : new Map<string, FontMetricsEntry>()
  const lineCache = new Map<string, ReturnType<typeof materializeRichInlineLineRange>[]>()
  const blockStyleCache = new Map<
    CSSStyleDeclaration,
    readonly [number, number, number, number, number, 'pre-wrap' | 'normal', 'keep-all' | 'normal']
  >()

  return [
    context,
    layoutScale,
    (
      block: HTMLElement,
      blockIndex: number,
      blockStyle: CSSStyleDeclaration,
      blockRect: DOMRect,
      clip: readonly [number, number, number, number],
      includeTextBox: (box: {
        readonly left: number
        readonly top: number
        readonly bottom: number
        readonly width: number
        readonly height: number
      }) => void,
      align: NonNullable<TextBlockLayout['textAlign']>,
      lastAlign: NonNullable<TextBlockLayout['textAlign']>,
    ): readonly [number, number, number] => {
      interface PretextItem {
        readonly text: string
        readonly font: string
        readonly letterSpacing: number
        readonly inline: PretextInlineStyle
      }
      let current: PretextItem[] = []
      const segments: PretextItem[][] = [current]
      if (block.firstElementChild === null) {
        const record = resolveParent(block)
        const inline = record.inline
        if (inline && record.owner === block) {
          const transform = inline[17]
          for (let node = block.firstChild; node; node = node.nextSibling) {
            if (node.nodeType !== 3) continue
            const textNode = node as Text
            if (textNode.data.length === 0) continue
            const shown = transform
              ? transformText(textNode.data, transform, transformSeed(textNode, transform))
              : textNode.data
            const text = options.reshape ? options.reshape(shown) : shown
            current.push({
              text,
              font: inline[6],
              letterSpacing: inline[10],
              inline,
            })
          }
        }
      } else {
        let currentParagraph: Element | null = null
        const paragraphs = new WeakMap<Element, Element>()
        const paragraphOf = (el: Element): Element => {
          let p = paragraphs.get(el)
          if (!p) {
            const parent = el.parentElement
            p =
              el === block || !inlineBox(el)
                ? el
                : parent && resolveParent(parent).owner === block
                  ? paragraphOf(parent)
                  : block
            paragraphs.set(el, p)
          }
          return p
        }
        const walker = document.createTreeWalker(block, 5)
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
          if (node.nodeType !== 3) {
            const element = node as HTMLElement
            if (element.tagName === 'BR') {
              if (
                !ignored(element) &&
                !displayNone(element) &&
                resolveParent(element).owner === block
              ) {
                segments.push((current = []))
              }
            } else if (
              (current.length > 0 || currentParagraph !== null) &&
              !displayNone(element) &&
              !inlineBox(element)
            ) {
              if (current.length > 0) segments.push((current = []))
              currentParagraph = null
            }
            continue
          }
          const textNode = node as Text
          const parent = textNode.parentElement
          const record = parent ? resolveParent(parent) : null
          if (!record?.inline || record.owner !== block) continue
          const para = paragraphOf(parent!)
          if (para !== currentParagraph) {
            if (currentParagraph !== null && current.length > 0) segments.push((current = []))
            currentParagraph = para
          }
          if (textNode.data.length > 0) {
            const { inline } = record
            const transform = inline[17]
            const shown = transform
              ? transformText(textNode.data, transform, transformSeed(textNode, transform))
              : textNode.data
            const text = options.reshape ? options.reshape(shown) : shown
            current.push({
              text,
              font: inline[6],
              letterSpacing: inline[10],
              inline,
            })
          }
        }
      }

      let bm = blockStyleCache.get(blockStyle)
      if (!bm) {
        const inset = (side: 'Left' | 'Right' | 'Top'): number =>
          (/none|hidden/.test(blockStyle[`border${side}Style`])
            ? 0
            : parsePx(blockStyle[`border${side}Width`])) + parsePx(blockStyle[`padding${side}`])
        const cssSize = parsePx(blockStyle.fontSize, 16)
        const blockSize = cssSize * pretextScale
        const [bAscent, bDescent] = fontMetrics(
          context,
          canvasFont(blockStyle, blockSize),
          blockSize,
        )
        const ascent = bAscent / pretextScale
        const fontHeight = ascent + bDescent / pretextScale
        const lineHeight = parsePx(blockStyle.lineHeight, fontHeight, cssSize)
        const lineUnits = Math.round(lineHeight * pretextScale * 64)
        const lineLayout =
          Math.abs(lineUnits / 64 - lineHeight * pretextScale) < 1e-3
            ? lineUnits / 64
            : lineHeight * pretextScale
        const leading = lineLayout - bAscent - bDescent
        bm = [
          inset('Left'),
          inset('Right'),
          inset('Top'),
          lineHeight,
          Math.floor(leading / 2) / pretextScale + ascent,
          /pre(?!-l)|bre/.test(blockStyle.whiteSpace) ? 'pre-wrap' : 'normal',
          blockStyle.wordBreak === 'keep-all' ? 'keep-all' : 'normal',
        ]
        blockStyleCache.set(blockStyle, bm)
      }
      const [insetLeft, insetRight, insetTop, lineHeight, baselineOffset, whiteSpace, wordBreak] =
        bm
      const contentWidth = Math.max(1, blockRect.width - insetLeft - insetRight)
      const contentLeft = blockRect.left - rootRect.left + insetLeft
      const contentTop = blockRect.top - rootRect.top + insetTop
      for (const segment of segments)
        for (const { inline } of segment) {
          const font = inline[1]
          if (runMetrics.has(font)) continue
          const size = font.size * pretextScale
          const [mAscent, mDescent] = fontMetrics(
            context,
            font.canvasFont.replace(`${bakeSize}px`, `${size}px`),
            size,
          )
          runMetrics.set(font, [mAscent / pretextScale, mDescent / pretextScale])
        }
      let lines = 0
      let lineIndex = 0
      let measuredFont = ''
      let afterSpace = true
      let joined = false
      let lastEntryFont = ''
      let lastEntry: FontMetricsEntry | undefined
      const justified = align === 'justify' || lastAlign === 'justify'
      for (let segmentIndex = 0; segmentIndex < segments.length; segmentIndex++) {
        const segment = segments[segmentIndex]!
        if (segment.length === 0) {
          if (segments.length > 1) lineIndex++
          continue
        }
        let hardPending = segmentIndex > 0
        let previousBreakCharacter = ''
        let prepKey = `${contentWidth}|${whiteSpace}|${wordBreak}`
        for (const s of segment) prepKey += `\u0001${s.font}\u0002${s.letterSpacing}\u0002${s.text}`
        let materializedLines = lineCache.get(prepKey)
        if (!materializedLines) {
          const prepared = prepareRichInline(segment, { whiteSpace, wordBreak })
          materializedLines = []
          walkRichInlineLineRanges(prepared, contentWidth, (lineRange) =>
            materializedLines!.push(materializeRichInlineLineRange(prepared, lineRange)),
          )
          lineCache.set(prepKey, materializedLines)
        }
        for (let rangeIndex = 0; rangeIndex < materializedLines.length; rangeIndex++) {
          const line = materializedLines[rangeIndex]!
          const lineAlign = rangeIndex < materializedLines.length - 1 ? align : lastAlign
          const slack = contentWidth - line.width
          const baselineCss = contentTop + baselineOffset + lineIndex * lineHeight
          lines++
          let penX =
            contentLeft + (lineAlign === 'center' ? slack * 0.5 : lineAlign === 'right' ? slack : 0)
          let sequence = 0
          let linePrevious: MutableGlyph | undefined
          const lineStart = glyphs.length

          for (const fragment of line.fragments) {
            const item = segment[fragment.itemIndex]
            if (!item) continue
            const { inline } = item
            if (fragment.gapBefore > 0) {
              previousBreakCharacter = ''
              afterSpace = true
            }
            penX += fragment.gapBefore
            const layoutFont = inline[6]
            const inlineFont = inline[1]
            if (measuredFont !== layoutFont) context.font = measuredFont = layoutFont
            const [runAscent, runDescent] = runMetrics.get(inlineFont)!
            const descent = runDescent * invScale
            const lineBottom = (rootRect.height - baselineCss) * invScale - descent
            const top = rootRect.top + baselineCss - runAscent
            const bottom = rootRect.top + baselineCss + descent / invScale
            includeTextBox({
              left: rootRect.left + penX,
              top,
              bottom,
              width: fragment.occupiedWidth,
              height: bottom - top,
            })
            let previousCharacter = ''
            let previousCode = -1
            let runWidth = 0
            let renderedCharacters = 0

            const entry =
              lastEntryFont === layoutFont
                ? lastEntry!
                : ((lastEntryFont = layoutFont),
                  (lastEntry = acquireFontEntry(fontMetricsCache, layoutFont)))
            const advances = inline[7]
            const asciiWidths = inline[8]
            const pairWidths = inline[9]
            const asciiKeys = inline[4] ? undefined : inline[3]
            let emojiFragment = false
            const emit = (ch: string, code: number, isAscii: boolean): void => {
              let lone = isAscii ? asciiWidths[code]! : -1
              if (lone < 0) {
                lone = measureAdvance(advances, '', ch)
                if (isAscii) asciiWidths[code] = lone
              }
              let advance = lone
              if (previousCharacter) {
                if (isAscii && previousCode >= 0 && previousCode < 128) {
                  const pk = (previousCode << 7) | code
                  let pairW = pairWidths.get(pk)
                  if (pairW === undefined) {
                    pairW = context.measureText(previousCharacter + ch).width
                    pairWidths.set(pk, pairW)
                  }
                  advance = pairW - asciiWidths[previousCode]!
                } else {
                  advance = measureAdvance(advances, previousCharacter, ch)
                }
              }
              const kerning = advance - lone
              if (emojiFragment && isEmojiGrapheme(ch)) {
                if (Number.isNaN(entry.emojiCorrection)) {
                  const probe = prepareRichInline([{ text: '\u{1F600}', font: layoutFont }])
                  let corrected = 0
                  walkRichInlineLineRanges(probe, 1e6, (probeLine) => {
                    corrected = probeLine.width
                  })
                  context.font = measuredFont = layoutFont
                  entry.emojiCorrection = Math.max(
                    0,
                    context.measureText('\u{1F600}').width - corrected,
                  )
                }
                advance -= entry.emojiCorrection
              }
              const spacing = renderedCharacters > 0 ? inline[10] : 0
              const nextWidth = runWidth + spacing + advance
              if (
                code <= 32
                  ? code === 32 || (code >= 9 && code <= 13)
                  : code >= 0x85 && /^\s$/u.test(ch)
              ) {
                if (code === 0xa0) joined = true
                else if (!/[\u2007\u202f\ufeff]/.test(ch)) afterSpace = true
                previousBreakCharacter = ''
              } else {
                const key =
                  (isAscii && asciiKeys ? asciiKeys[code] : undefined) ??
                  requestKey(inlineFont, inline[2], ch)
                if (isAscii && asciiKeys && asciiKeys[code] === undefined) asciiKeys[code] = key
                const isCjkSoft =
                  options.cjkLineBreaking !== false && canBreakCjk(previousBreakCharacter, ch)
                const originX = (penX + runWidth + spacing + kerning) * invScale
                if (linePrevious) {
                  if (afterSpace || isCjkSoft || joined)
                    linePrevious.decorationWidth ??= linePrevious.advance
                  linePrevious.advance = originX - linePrevious.originX
                }
                const glyph: MutableGlyph = {
                  glyphKey: key,
                  fontSize: inline[5],
                  originX,
                  lineBottom,
                  baselineOffset: descent,
                  advance: (nextWidth - runWidth - kerning) * invScale,
                  block: blockIndex,
                  breakBefore: hardPending
                    ? 'hard'
                    : afterSpace || sequence === 0 || isCjkSoft
                      ? 'soft'
                      : 'none',
                  clip,
                  color: inline[15],
                  sequence,
                  z: inline[16],
                }
                if (isCjkSoft) glyph.gapBefore = 0
                else if (linePrevious ? (afterSpace || joined) && justified : rangeIndex > 0)
                  glyph.gapBefore = linePrevious
                    ? linePrevious.advance - linePrevious.decorationWidth!
                    : (measureAdvance(advances, '', ' ') + inline[10]) * invScale
                if (inline[0].length) {
                  glyph.decorations = inline[0]
                  glyph.decorationWidth = glyph.advance
                }
                glyphs.push(glyph)
                linePrevious = glyph
                hardPending = false
                if (options.cjkLineBreaking !== false) previousBreakCharacter = ch
                afterSpace = joined = false
                sequence++
              }
              runWidth = nextWidth
              previousCharacter = ch
              previousCode = code
              renderedCharacters++
            }
            const text = fragment.text
            let index = 0
            while (index < text.length) {
              const code = text.charCodeAt(index)
              if (
                code >= 128 ||
                (index + 1 < text.length && (text.charCodeAt(index + 1) >= 128 || code === 13))
              )
                break
              emit(ASCII_CHARS[code]!, code, true)
              index++
            }
            if (index < text.length) {
              const tail = index === 0 ? text : text.slice(index)
              emojiFragment = isEmojiGrapheme(tail)
              for (const ch of glyphClusters(tail)) {
                const code = ch.length === 1 ? ch.charCodeAt(0) : -1
                emit(ch, code, code >= 0 && code < 128)
              }
            }
            penX += fragment.occupiedWidth
          }
          if (lineAlign === 'justify' && slack > 0) {
            let spaces = 0
            for (let i = lineStart + 1; i < glyphs.length; i++)
              if (glyphs[i]!.gapBefore !== undefined) spaces++
            const share = (slack * invScale) / spaces
            for (let i = lineStart + 1, k = 0; spaces && i < glyphs.length; i++) {
              if (glyphs[i]!.gapBefore !== undefined) {
                k++
                glyphs[i - 1]!.advance += share
              }
              glyphs[i]!.originX += k * share
            }
          }
          afterSpace = true
          lineIndex++
        }
      }
      return [lines, contentLeft * invScale, contentWidth * invScale]
    },
  ] as const
}
