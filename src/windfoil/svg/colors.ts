import type { WindfoilSvgPaint } from '../../types.js'
let context: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null | undefined
const parsedColorCache = new Map<string, readonly [number, number, number, number]>()
const COLOR_BLACK: readonly [number, number, number, number] = [0, 0, 0, 1]
const COLOR_WHITE: readonly [number, number, number, number] = [1, 1, 1, 1]
const COLOR_TRANSPARENT: readonly [number, number, number, number] = [0, 0, 0, 0]

function hexNibble(code: number): number {
  if (code >= 48 && code <= 57) return code - 48
  const lower = code | 32
  if (lower >= 97 && lower <= 102) return lower - 87
  return -1
}

function parseHexFast(raw: string): readonly [number, number, number, number] | null {
  const len = raw.length
  if (len === 7) {
    const r1 = hexNibble(raw.charCodeAt(1)),
      r2 = hexNibble(raw.charCodeAt(2)),
      g1 = hexNibble(raw.charCodeAt(3)),
      g2 = hexNibble(raw.charCodeAt(4)),
      b1 = hexNibble(raw.charCodeAt(5)),
      b2 = hexNibble(raw.charCodeAt(6))
    if ((r1 | r2 | g1 | g2 | b1 | b2) >= 0) {
      return [((r1 << 4) | r2) / 255, ((g1 << 4) | g2) / 255, ((b1 << 4) | b2) / 255, 1]
    }
  } else if (len === 4) {
    const r = hexNibble(raw.charCodeAt(1)),
      g = hexNibble(raw.charCodeAt(2)),
      b = hexNibble(raw.charCodeAt(3))
    if ((r | g | b) >= 0) {
      return [((r << 4) | r) / 255, ((g << 4) | g) / 255, ((b << 4) | b) / 255, 1]
    }
  } else if (len === 9) {
    const r1 = hexNibble(raw.charCodeAt(1)),
      r2 = hexNibble(raw.charCodeAt(2)),
      g1 = hexNibble(raw.charCodeAt(3)),
      g2 = hexNibble(raw.charCodeAt(4)),
      b1 = hexNibble(raw.charCodeAt(5)),
      b2 = hexNibble(raw.charCodeAt(6)),
      a1 = hexNibble(raw.charCodeAt(7)),
      a2 = hexNibble(raw.charCodeAt(8))
    if ((r1 | r2 | g1 | g2 | b1 | b2 | a1 | a2) >= 0) {
      return [
        ((r1 << 4) | r2) / 255,
        ((g1 << 4) | g2) / 255,
        ((b1 << 4) | b2) / 255,
        ((a1 << 4) | a2) / 255,
      ]
    }
  } else if (len === 5) {
    const r = hexNibble(raw.charCodeAt(1)),
      g = hexNibble(raw.charCodeAt(2)),
      b = hexNibble(raw.charCodeAt(3)),
      a = hexNibble(raw.charCodeAt(4))
    if ((r | g | b | a) >= 0) {
      return [
        ((r << 4) | r) / 255,
        ((g << 4) | g) / 255,
        ((b << 4) | b) / 255,
        ((a << 4) | a) / 255,
      ]
    }
  }
  return null
}

function parseColor(raw: string): readonly [number, number, number, number] | null {
  const cached = parsedColorCache.get(raw)
  if (cached) return cached
  let out: readonly [number, number, number, number] | null = null
  if (raw === 'black') out = COLOR_BLACK
  else if (raw === 'white') out = COLOR_WHITE
  else if (raw === 'transparent') out = COLOR_TRANSPARENT
  else if (raw.charCodeAt(0) === 35) out = parseHexFast(raw)
  if (!out) {
    const value = raw.trim().toLowerCase()
    if (value === 'black') out = COLOR_BLACK
    else if (value === 'white') out = COLOR_WHITE
    else if (value === 'transparent') out = COLOR_TRANSPARENT
    else if (value.charCodeAt(0) === 35) out = parseHexFast(value)
    else {
      const match = /^rgba?\((.*)\)$/.exec(value)
      if (match) {
        const parts = match[1]!.trim().split(/[\s,/]+/)
        if (parts.length === 3 || parts.length === 4) {
          const p0 = parts[0]!,
            p1 = parts[1]!,
            p2 = parts[2]!,
            p3 = parts[3]
          const n0 = parseFloat(p0) / (p0.endsWith('%') ? 100 : 255),
            n1 = parseFloat(p1) / (p1.endsWith('%') ? 100 : 255),
            n2 = parseFloat(p2) / (p2.endsWith('%') ? 100 : 255),
            n3 = p3 !== undefined ? parseFloat(p3) / (p3.endsWith('%') ? 100 : 1) : 1
          if (
            Number.isFinite(n0) &&
            Number.isFinite(n1) &&
            Number.isFinite(n2) &&
            Number.isFinite(n3)
          )
            out = [
              Math.max(0, Math.min(1, n0)),
              Math.max(0, Math.min(1, n1)),
              Math.max(0, Math.min(1, n2)),
              Math.max(0, Math.min(1, n3)),
            ]
        }
      }
    }
  }
  if (out) {
    if (parsedColorCache.size >= 1024) parsedColorCache.clear()
    parsedColorCache.set(raw, out)
  }
  return out
}

export function colorPaint(value: string, alpha = 1): WindfoilSvgPaint {
  if (value.length === 12 && value.toLowerCase() === 'currentcolor')
    return { type: 'foreground', alpha }
  let rgba = parseColor(value)
  if (!rgba) {
    if (context === undefined) {
      context = null
      if (typeof OffscreenCanvas !== 'undefined')
        context = new OffscreenCanvas(1, 1).getContext('2d')
      else if (
        typeof document !== 'undefined' &&
        typeof globalThis.CanvasRenderingContext2D !== 'undefined'
      )
        context = document.createElement('canvas').getContext('2d')
    }
    if (context) {
      context.fillStyle = '#010203'
      context.fillStyle = value
      const first = context.fillStyle
      context.fillStyle = '#030201'
      context.fillStyle = value
      if (first === context.fillStyle) rgba = parseColor(first)
    }
  }
  return rgba
    ? { type: 'solid', color: [rgba[0], rgba[1], rgba[2], rgba[3] * alpha] }
    : { type: 'unsupported', value }
}
