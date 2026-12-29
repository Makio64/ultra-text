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

const MAX_EMOJI_CACHE = 64
const MAX_LINE_CACHE = 512
const ASCII_CHARS = Array.from({ length: 128 }, (_, i) => String.fromCharCode(i))
type MaterializedLine = ReturnType<typeof materializeRichInlineLineRange>
const sharedEmojiCorrection = new Map<string, number>()
const sharedLineCache = new Map<string, MaterializedLine[]>()
let lastPretextFontState = -1
let lastPretextFaces: FontFace[] = []

function pretextFontsReadyState(fonts: FontFaceSet | undefined): number {
  if (!fonts) return -1
  const status: string = fonts.status
  if (status === 'loading') return -1
  if (typeof (fonts as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== 'function') {
    return status === 'loaded' ? fonts.size : -1
  }
  let loaded = 0
  for (const face of fonts as unknown as Iterable<FontFace>) {
    if (face.status === 'loading') return -1
    if (face.status === 'loaded') loaded++
  }
  return fonts.size * 65536 + loaded
}

function facesChanged(fonts: FontFaceSet | undefined): boolean {
  if (!fonts || typeof (fonts as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== 'function') {
    const changed = lastPretextFaces.length > 0
    if (changed) lastPretextFaces = []
    return changed
  }
  let i = 0
  let changed = false
  for (const face of fonts as unknown as Iterable<FontFace>) {
    if (lastPretextFaces[i] !== face) {
      changed = true
      break
    }
    i++
  }
  if (!changed && i === lastPretextFaces.length) return false
  lastPretextFaces = Array.from(fonts as unknown as Iterable<FontFace>)
  return true
}

function getLru<V>(cache: Map<string, V>, key: string): V | undefined {
  const value = cache.get(key)
  if (value !== undefined && cache.size > 1) {
    cache.delete(key)
    cache.set(key, value)
  }
  return value
}

function setLru<V>(cache: Map<string, V>, key: string, value: V, max: number): void {
  if (cache.size >= max) cache.delete(cache.keys().next().value!)
  cache.set(key, value)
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
  snapEpoch?: number,
) {
  const context = createSharedMeasureContext(document)
  if (!context) {
    throw new Error('collectDomSnapshot: Canvas 2D is unavailable')
  }
  const nativeMeasure = isNativeMeasureBrowser(document)
  let shareCaches = false
  if (nativeMeasure) {
    const fonts = document.fonts as FontFaceSet | undefined
    const fontState = pretextFontsReadyState(fonts)
    const swapped = facesChanged(fonts)
    if (fontState < 0 || fontState !== lastPretextFontState || swapped) {
      lastPretextFontState = fontState
      sharedEmojiCorrection.clear()
      sharedLineCache.clear()
    }
    shareCaches = fontState >= 0
  }

  let layoutScale: number | undefined
  if (measuresBaselines && deviceScale !== 1) {
    const range = document.createRange()
    const nonWs = /\S/gu
    let samples = 4
    let node: Node | null = root.firstChild
    while (node && samples > 0) {
      let enterChild: Node | null = null
      if (node.nodeType === 3) {
        const text = node as Text
        const record = text.parentElement ? resolveParent(text.parentElement) : null
        if (record?.inline && record.owner) {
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
      } else if (node.nodeType === 1) {
        const el = node as Element
        if (!displayNone(el) && !ignored(el)) enterChild = el.firstChild
      }
      if (enterChild) {
        node = enterChild
      } else {
        let back: Node | null = node
        while (back && back !== root) {
          const sib: Node | null = back.nextSibling
          if (sib) {
            node = sib
            break
          }
          back = back.parentNode
        }
        if (!back || back === root) node = null
      }
    }
    layoutScale = resolveLayoutScale(context)
    // That measured glyphs in their own language, and all else here is in the page's.
    if ('lang' in context) context.lang = 'inherit'
  }
  const pretextScale = layoutScale ?? 1

  const runMetrics = new Map<FontStyleSnapshot, readonly [number, number]>()
  const emojiCorrectionCache = shareCaches ? sharedEmojiCorrection : new Map<string, number>()
  const lineCache = shareCaches ? sharedLineCache : new Map<string, MaterializedLine[]>()
  const blockStyleCache = new Map<
    CSSStyleDeclaration,
    readonly [number, number, number, number, number, 'pre-wrap' | 'normal', 'keep-all' | 'normal']
  >()
  let cjkEnabled = true
  const scratchBox = { left: 0, top: 0, bottom: 0, width: 0, height: 0 }

  let curInline!: PretextInlineStyle
  let curInlineFont!: FontStyleSnapshot
  let curLayoutFont = ''
  let curAdvances!: Map<string, number>
  let curAsciiWidths!: Float64Array
  let curPairWidths!: Map<number, number>
  let curAsciiKeys!: (string | undefined)[]
  let curAsciiEpoch: Int32Array | undefined
  let curBlockIndex = 0
  let curClip!: readonly [number, number, number, number]
  let curJustified = false
  let curRangeIndex = 0
  let curLineBottom = 0
  let curDescent = 0
  let curPenX = 0
  let curRunWidth = 0
  let curRendered = 0
  let curPrevChar = ''
  let curPrevCode = -1
  let curEmojiFragment = false
  let curSequence = 0
  let curLinePrevious: MutableGlyph | undefined
  let curHardPending = false
  /** The line before ends without a space, as after the hyphen of `well-|known`. */
  let curSpaceless = false
  let curPrevBreakChar = ''
  let curAfterSpace = true
  let curJoined = false
  let measuredFont = ''

  const measureAdvance = (
    advances: Map<string, number>,
    asciiWidths: Float64Array,
    previous: string,
    character: string,
  ): number => {
    const cacheKey = previous ? previous + '\u0001' + character : character
    let advance = advances.get(cacheKey)
    if (advance === undefined) {
      if (previous) {
        const pCode = previous.length === 1 ? previous.charCodeAt(0) : -1
        const prevW =
          pCode >= 0 && pCode < 128 && asciiWidths[pCode]! >= 0
            ? asciiWidths[pCode]!
            : measureAdvance(advances, asciiWidths, '', previous)
        advance = context.measureText(previous + character).width - prevW
      } else {
        advance = context.measureText(character).width
      }
      advances.set(cacheKey, advance)
    }
    return advance
  }

  const pushVisibleGlyph = (
    key: string,
    ch: string,
    advance: number,
    spacing: number,
    kerning: number,
    isCjkSoft: boolean,
  ): void => {
    const originX = (curPenX + curRunWidth + spacing + kerning) * invScale
    if (curLinePrevious) {
      if (curAfterSpace || isCjkSoft || curJoined)
        curLinePrevious.decorationWidth ??= curLinePrevious.advance
      curLinePrevious.advance = originX - curLinePrevious.originX
    }
    const glyph: MutableGlyph = {
      glyphKey: key,
      fontSize: curInline[5],
      originX,
      lineBottom: curLineBottom,
      baselineOffset: curDescent,
      advance: advance * invScale,
      block: curBlockIndex,
      breakBefore: curHardPending
        ? 'hard'
        : curAfterSpace || curSequence === 0 || isCjkSoft
          ? 'soft'
          : 'none',
      clip: curClip,
      color: curInline[15],
      sequence: curSequence,
      z: curInline[16],
    }
    if (isCjkSoft || (curSpaceless && !curLinePrevious)) glyph.gapBefore = 0
    else if (curLinePrevious ? (curAfterSpace || curJoined) && curJustified : curRangeIndex > 0)
      glyph.gapBefore = curLinePrevious
        ? curLinePrevious.advance - curLinePrevious.decorationWidth!
        : (measureAdvance(curAdvances, curAsciiWidths, '', ' ') + curInline[10]) * invScale
    if (curInline[0].length) {
      glyph.decorations = curInline[0]
      glyph.decorationWidth = glyph.advance
    }
    glyphs.push(glyph)
    curLinePrevious = glyph
    curHardPending = false
    if (cjkEnabled) curPrevBreakChar = ch
    curAfterSpace = curJoined = false
    curSequence++
  }

  const emitChar = (ch: string, code: number, isAscii: boolean): void => {
    let lone = isAscii ? curAsciiWidths[code]! : -1
    if (lone < 0) {
      lone = isAscii
        ? context.measureText(ch).width
        : measureAdvance(curAdvances, curAsciiWidths, '', ch)
      if (isAscii) curAsciiWidths[code] = lone
    }
    let advance = lone
    if (curPrevChar) {
      if (isAscii && curPrevCode >= 0 && curPrevCode < 128) {
        const pk = (curPrevCode << 7) | code
        let pairW = curPairWidths.get(pk)
        if (pairW === undefined) {
          pairW = context.measureText(curPrevChar + ch).width
          curPairWidths.set(pk, pairW)
        }
        advance = pairW - curAsciiWidths[curPrevCode]!
      } else {
        advance = measureAdvance(curAdvances, curAsciiWidths, curPrevChar, ch)
      }
    }
    const kerning = advance - lone
    if (!isAscii && curEmojiFragment && isEmojiGrapheme(ch)) {
      let correction = getLru(emojiCorrectionCache, curLayoutFont)
      if (correction === undefined) {
        const probe = prepareRichInline([{ text: '\u{1F600}', font: curLayoutFont }])
        let corrected = 0
        walkRichInlineLineRanges(probe, 1e6, (probeLine) => {
          corrected = probeLine.width
        })
        context.font = measuredFont = curLayoutFont
        correction = Math.max(0, context.measureText('\u{1F600}').width - corrected)
        setLru(emojiCorrectionCache, curLayoutFont, correction, MAX_EMOJI_CACHE)
      }
      advance -= correction
    }
    const spacing = curRendered > 0 ? curInline[10] : 0
    const nextWidth = curRunWidth + spacing + advance
    if (code <= 32 ? code === 32 || (code >= 9 && code <= 13) : code >= 0x85 && /^\s$/u.test(ch)) {
      if (code === 0xa0) curJoined = true
      else if (!/[\u2007\u202f\ufeff]/.test(ch)) curAfterSpace = true
      curPrevBreakChar = ''
    } else {
      const key =
        (isAscii && snapEpoch !== undefined && curAsciiEpoch?.[code] === snapEpoch
          ? curAsciiKeys[code]
          : undefined) ?? requestKey(curInlineFont, curInline[2], ch)
      const isCjkSoft = cjkEnabled && canBreakCjk(curPrevBreakChar, ch)
      pushVisibleGlyph(key, ch, nextWidth - curRunWidth - kerning, spacing, kerning, isCjkSoft)
    }
    curRunWidth = nextWidth
    curPrevChar = ch
    curPrevCode = code
    curRendered++
  }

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
        let node: Node | null = block.firstChild
        while (node) {
          let enterChild: Node | null = null
          if (node.nodeType !== 3) {
            if (node.nodeType === 1) {
              const element = node as HTMLElement
              if (!displayNone(element)) {
                if (element.tagName === 'BR') {
                  if (!ignored(element) && resolveParent(element).owner === block) {
                    segments.push((current = []))
                  }
                } else {
                  const skipSubtree = ignored(element) || resolveParent(element).owner !== block
                  if ((current.length > 0 || currentParagraph !== null) && !inlineBox(element)) {
                    if (current.length > 0) segments.push((current = []))
                    currentParagraph = null
                  }
                  if (!skipSubtree) enterChild = element.firstChild
                }
              }
            }
          } else {
            const textNode = node as Text
            const parent = textNode.parentElement
            const record = parent ? resolveParent(parent) : null
            if (record?.inline && record.owner === block) {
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
          if (enterChild) {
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
            }
            if (!back || back === block) node = null
          }
        }
      }

      let bm = blockStyleCache.get(blockStyle)
      if (!bm) {
        const bwLeft = blockStyle.borderLeftWidth
        const insetLeft =
          (bwLeft !== '0px' &&
          blockStyle.borderLeftStyle !== 'none' &&
          blockStyle.borderLeftStyle !== 'hidden'
            ? parsePx(bwLeft)
            : 0) + (blockStyle.paddingLeft === '0px' ? 0 : parsePx(blockStyle.paddingLeft))
        const bwRight = blockStyle.borderRightWidth
        const insetRight =
          (bwRight !== '0px' &&
          blockStyle.borderRightStyle !== 'none' &&
          blockStyle.borderRightStyle !== 'hidden'
            ? parsePx(bwRight)
            : 0) + (blockStyle.paddingRight === '0px' ? 0 : parsePx(blockStyle.paddingRight))
        const bwTop = blockStyle.borderTopWidth
        const insetTop =
          (bwTop !== '0px' &&
          blockStyle.borderTopStyle !== 'none' &&
          blockStyle.borderTopStyle !== 'hidden'
            ? parsePx(bwTop)
            : 0) + (blockStyle.paddingTop === '0px' ? 0 : parsePx(blockStyle.paddingTop))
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
        const ws = blockStyle.whiteSpace
        bm = [
          insetLeft,
          insetRight,
          insetTop,
          lineHeight,
          Math.floor(leading / 2) / pretextScale + ascent,
          ws === 'pre' || ws === 'pre-wrap' || ws === 'break-spaces' ? 'pre-wrap' : 'normal',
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
      curBlockIndex = blockIndex
      curClip = clip
      curAfterSpace = true
      curJoined = false
      curJustified = align === 'justify' || lastAlign === 'justify'
      cjkEnabled = options.cjkLineBreaking !== false && wordBreak !== 'keep-all'
      for (let segmentIndex = 0; segmentIndex < segments.length; segmentIndex++) {
        const segment = segments[segmentIndex]!
        if (segment.length === 0) {
          if (segments.length > 1) lineIndex++
          continue
        }
        curHardPending = segmentIndex > 0
        curPrevBreakChar = ''
        let source = ''
        const itemStarts = segment.map(({ text }) => (source += text).length - text.length)
        let sourceEnd = 0
        let prepKey = `${contentWidth}|${whiteSpace}|${wordBreak}`
        for (const s of segment) prepKey += `\u0001${s.font}\u0002${s.letterSpacing}\u0002${s.text}`
        let materializedLines = getLru(lineCache, prepKey)
        if (!materializedLines) {
          const prepared = prepareRichInline(segment, { whiteSpace, wordBreak })
          materializedLines = []
          walkRichInlineLineRanges(prepared, contentWidth, (lineRange) =>
            materializedLines!.push(materializeRichInlineLineRange(prepared, lineRange)),
          )
          setLru(lineCache, prepKey, materializedLines, MAX_LINE_CACHE)
        }
        for (let rangeIndex = 0; rangeIndex < materializedLines.length; rangeIndex++) {
          const line = materializedLines[rangeIndex]!
          const lineAlign = rangeIndex < materializedLines.length - 1 ? align : lastAlign
          const slack = contentWidth - line.width
          const baselineCss = contentTop + baselineOffset + lineIndex * lineHeight
          lines++
          curRangeIndex = rangeIndex
          curPenX =
            contentLeft + (lineAlign === 'center' ? slack * 0.5 : lineAlign === 'right' ? slack : 0)
          curSequence = 0
          curLinePrevious = undefined
          const lineStart = glyphs.length
          curSpaceless = false
          const first = rangeIndex > 0 ? line.fragments[0] : undefined
          if (first) {
            // From the last character of the line before to the first of this one.
            const gap = source.slice(
              Math.max(0, sourceEnd - 1),
              itemStarts[first.itemIndex]! + first.sourceStart + 1,
            )
            curHardPending ||= whiteSpace === 'pre-wrap' && gap.includes('\n')
            curSpaceless = !/\s/.test(gap)
          }

          for (const fragment of line.fragments) {
            const item = segment[fragment.itemIndex]
            if (!item) continue
            const inline = item.inline
            if (fragment.gapBefore > 0) {
              curPrevBreakChar = ''
              curAfterSpace = true
            }
            curPenX += fragment.gapBefore
            const layoutFont = inline[6]
            const inlineFont = inline[1]
            if (measuredFont !== layoutFont) context.font = measuredFont = layoutFont
            const [runAscent, runDescent] = runMetrics.get(inlineFont)!
            const descent = runDescent * invScale
            curLineBottom = (rootRect.height - baselineCss) * invScale - descent
            curDescent = descent
            const top = rootRect.top + baselineCss - runAscent
            const bottom = rootRect.top + baselineCss + descent / invScale
            scratchBox.left = rootRect.left + curPenX
            scratchBox.top = top
            scratchBox.bottom = bottom
            scratchBox.width = fragment.occupiedWidth
            scratchBox.height = bottom - top
            includeTextBox(scratchBox)

            curInline = inline
            curInlineFont = inlineFont
            curLayoutFont = layoutFont
            curAdvances = inline[7]
            curAsciiWidths = inline[8]
            curPairWidths = inline[9]
            curAsciiKeys = inline[3]
            curAsciiEpoch = inline[4]
            const letterSpacing = inline[10]
            const inlineKeys = inline[2]
            curPrevChar = ''
            curPrevCode = -1
            curRunWidth = 0
            curRendered = 0
            curEmojiFragment = false

            const text = fragment.text
            let index = 0
            while (index < text.length) {
              const code = text.charCodeAt(index)
              if (
                code >= 128 ||
                (index + 1 < text.length && (text.charCodeAt(index + 1) >= 128 || code === 13))
              )
                break
              const ch = ASCII_CHARS[code]!
              let lone = curAsciiWidths[code]!
              if (lone < 0) {
                lone = context.measureText(ch).width
                curAsciiWidths[code] = lone
              }
              let advance = lone
              if (curPrevChar) {
                if (curPrevCode >= 0 && curPrevCode < 128) {
                  const pk = (curPrevCode << 7) | code
                  let pairW = curPairWidths.get(pk)
                  if (pairW === undefined) {
                    pairW = context.measureText(curPrevChar + ch).width
                    curPairWidths.set(pk, pairW)
                  }
                  advance = pairW - curAsciiWidths[curPrevCode]!
                } else {
                  advance = measureAdvance(curAdvances, curAsciiWidths, curPrevChar, ch)
                }
              }
              const spacing = curRendered > 0 ? letterSpacing : 0
              const nextWidth = curRunWidth + spacing + advance
              if (code === 32 || (code >= 9 && code <= 13)) {
                curAfterSpace = true
                curPrevBreakChar = ''
              } else {
                const key =
                  (snapEpoch !== undefined && curAsciiEpoch?.[code] === snapEpoch
                    ? curAsciiKeys[code]
                    : undefined) ?? requestKey(inlineFont, inlineKeys, ch)
                const isCjkSoft =
                  cjkEnabled &&
                  curPrevBreakChar.length > 0 &&
                  curPrevBreakChar.charCodeAt(0) >= 0x2e80 &&
                  canBreakCjk(curPrevBreakChar, ch)
                pushVisibleGlyph(
                  key,
                  ch,
                  nextWidth - curRunWidth - (advance - lone),
                  spacing,
                  advance - lone,
                  isCjkSoft,
                )
              }
              curRunWidth = nextWidth
              curPrevChar = ch
              curPrevCode = code
              curRendered++
              index++
            }
            if (index < text.length) {
              const tail = index === 0 ? text : text.slice(index)
              curEmojiFragment = isEmojiGrapheme(tail)
              for (const ch of glyphClusters(tail)) {
                const code = ch.length === 1 ? ch.charCodeAt(0) : -1
                emitChar(ch, code, code >= 0 && code < 128)
              }
            }
            curPenX += fragment.occupiedWidth
            sourceEnd = itemStarts[fragment.itemIndex]! + fragment.sourceEnd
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
          curAfterSpace = true
          lineIndex++
        }
      }
      return [lines, contentLeft * invScale, contentWidth * invScale]
    },
  ] as const
}
