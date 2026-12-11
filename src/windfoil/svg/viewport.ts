import type { WindfoilAffine } from '../../types.js'

const parsedAspectCache = new Map<
  string,
  {
    readonly none: boolean
    readonly slice: boolean
    readonly xAlign: number
    readonly yAlign: number
  }
>()

export function viewportTransform(
  box: readonly [number, number, number, number],
  width: number,
  height: number,
  aspect = 'xMidYMid meet',
): WindfoilAffine {
  if (!(box[2] > 0 && box[3] > 0 && width > 0 && height > 0))
    throw new RangeError('SVG viewport width and height must be positive')
  if (aspect === 'xMidYMid meet') {
    const s = Math.min(width / box[2], height / box[3])
    return [
      s,
      0,
      0,
      s,
      (width - s * box[2]) * 0.5 - s * box[0],
      (height - s * box[3]) * 0.5 - s * box[1],
    ]
  }
  let parsed = parsedAspectCache.get(aspect)
  if (!parsed) {
    const tokens = aspect
      .trim()
      .replace(/^defer\s+/, '')
      .split(/\s+/)
    const align = tokens[0]!
    if (align === 'none') {
      parsed = { none: true, slice: false, xAlign: 0, yAlign: 0 }
    } else {
      if (
        !/^x(Min|Mid|Max)Y(Min|Mid|Max)$/.test(align) ||
        (tokens[1] && tokens[1] !== 'meet' && tokens[1] !== 'slice')
      )
        throw new TypeError('Invalid preserveAspectRatio')
      parsed = {
        none: false,
        slice: tokens[1] === 'slice',
        xAlign: align.includes('xMax') ? 1 : align.includes('xMid') ? 0.5 : 0,
        yAlign: align.includes('YMax') ? 1 : align.includes('YMid') ? 0.5 : 0,
      }
    }
    if (parsedAspectCache.size < 64) parsedAspectCache.set(aspect, parsed)
  }
  let sx = width / box[2],
    sy = height / box[3],
    ax = 0,
    ay = 0
  if (!parsed.none) {
    sx = sy = parsed.slice ? Math.max(sx, sy) : Math.min(sx, sy)
    ax = (width - sx * box[2]) * parsed.xAlign
    ay = (height - sy * box[3]) * parsed.yAlign
  }
  return [sx, 0, 0, sy, ax - sx * box[0], ay - sy * box[1]]
}
