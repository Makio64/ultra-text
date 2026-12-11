import type { SdfDropShadowOptions, SdfOutlineOptions } from '../types.js'

export type CssColorParser = (
  document: Document,
  value: string,
) => [number, number, number, number] | null

const LENGTH_TOKEN_RE = /^-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?(?:px|em|rem|%)?$/i

function parsePx(value: string | null | undefined, ref = 0): number {
  if (!value || value === '0px' || value === '0') return 0
  const parsed = Number.parseFloat(value)
  if (!Number.isFinite(parsed)) return 0
  if (value.endsWith('px')) return parsed
  return ref && value.endsWith('%')
    ? (parsed * ref) / 100
    : ref && (value.endsWith('em') || !/[a-z]/i.test(value))
      ? parsed * ref
      : parsed
}

function parseEffectColor(
  document: Document,
  parseColor: CssColorParser,
  value: string,
  opacity: number,
): readonly [number | string, number] | null {
  const trimmed = value.trim()
  if (!trimmed || /^transparent$/i.test(trimmed)) return null
  const rgba = parseColor(document, trimmed)
  if (rgba) {
    const alpha = Math.min(1, Math.max(0, rgba[3] * opacity))
    return alpha <= 0
      ? null
      : [
          ((Math.round(Math.min(1, Math.max(0, rgba[0])) * 255) << 16) |
            (Math.round(Math.min(1, Math.max(0, rgba[1])) * 255) << 8) |
            Math.round(Math.min(1, Math.max(0, rgba[2])) * 255)) >>>
            0,
          alpha,
        ]
  }
  return opacity <= 0 ? null : [trimmed, Math.min(1, Math.max(0, opacity))]
}

function parseLengthsAndColor(
  raw: string,
  fontSize: number,
  invScale: number,
  stopAtComma: boolean,
): readonly [number[], string] {
  const lengths: number[] = []
  const colors: string[] = []
  let depth = 0
  let start = 0
  for (let i = 0; i <= raw.length; i++) {
    const ch = raw[i]
    if (ch === '(') depth++
    else if (ch === ')') depth = Math.max(0, depth - 1)
    else if (depth === 0 && (i === raw.length || ch === ',' || /\s/.test(ch!))) {
      if (i > start) {
        const tok = raw.slice(start, i)
        if (LENGTH_TOKEN_RE.test(tok)) lengths.push(parsePx(tok, fontSize) * invScale)
        else colors.push(tok)
      }
      start = i + 1
      if (stopAtComma && ch === ',') break
    }
  }
  return [lengths, colors.join(' ')]
}

export function parseCssTextShadow(
  document: Document,
  parseColor: CssColorParser,
  style: CSSStyleDeclaration,
  fontSize: number,
  invScale: number,
  opacity: number,
): SdfDropShadowOptions | undefined {
  const rawProp = style.textShadow
  if (!rawProp || rawProp === 'none') return undefined
  const raw = rawProp.trim()
  if (!raw || raw === 'none') return undefined
  const [lengths, colorStr] = parseLengthsAndColor(raw, fontSize, invScale, true)
  if (lengths.length < 2) return undefined
  const parsedColor = parseEffectColor(
    document,
    parseColor,
    colorStr || style.color || '#000',
    opacity,
  )
  if (!parsedColor) return undefined
  const blur = Math.max(0, lengths[2] ?? 0)
  return {
    offsetX: lengths[0]!,
    offsetY: -lengths[1]!,
    ...(blur > 0 ? { blur } : {}),
    color: parsedColor[0],
    opacity: parsedColor[1],
  }
}

export function parseCssTextStroke(
  document: Document,
  parseColor: CssColorParser,
  style: CSSStyleDeclaration,
  fontSize: number,
  invScale: number,
  opacity: number,
): SdfOutlineOptions | undefined {
  const rawWidth =
    style.webkitTextStrokeWidth || style.getPropertyValue('-webkit-text-stroke-width')
  let width = rawWidth ? parsePx(rawWidth, fontSize) * invScale : 0
  let rawColor = ''
  if (!(width > 0)) {
    const shorthand = style.webkitTextStroke
    if (!shorthand) return undefined
    const [lengths, colorStr] = parseLengthsAndColor(shorthand.trim(), fontSize, invScale, false)
    width = lengths[0] ?? 0
    if (!(width > 0)) return undefined
    rawColor = colorStr
  }
  rawColor ||=
    style.webkitTextStrokeColor ||
    style.getPropertyValue('-webkit-text-stroke-color') ||
    style.color ||
    '#000'
  const parsedColor = parseEffectColor(document, parseColor, rawColor, opacity)
  return parsedColor ? { width, color: parsedColor[0], opacity: parsedColor[1] } : undefined
}
