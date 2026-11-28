/** Absolute SVG path segments. All coordinates stay in double precision. */
export type Segment =
  | { type: 'move'; x: number; y: number }
  | { type: 'line'; x: number; y: number }
  | { type: 'quad'; x1: number; y1: number; x: number; y: number }
  | { type: 'cubic'; x1: number; y1: number; x2: number; y2: number; x: number; y: number }
  | {
      type: 'arc'
      rx: number
      ry: number
      rotation: number
      large: boolean
      sweep: boolean
      x: number
      y: number
    }
  | { type: 'close' }

export interface PathSegmentVisitor {
  move(x: number, y: number): void
  line(x: number, y: number): void
  quad(x1: number, y1: number, x: number, y: number): void
  cubic(x1: number, y1: number, x2: number, y2: number, x: number, y: number): void
  arc(
    rx: number,
    ry: number,
    rotation: number,
    large: boolean,
    sweep: boolean,
    x: number,
    y: number,
  ): void
  close(): void
}

const POW10_INV = [
  1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15,
] as const

// Bitmask over uppercase A..Z (0..25): A,C,H,L,M,Q,S,T,V,Z
const PATH_CMD_MASK =
  (1 << 0) |
  (1 << 2) |
  (1 << 7) |
  (1 << 11) |
  (1 << 12) |
  (1 << 16) |
  (1 << 18) |
  (1 << 19) |
  (1 << 21) |
  (1 << 25)

class PathDataError extends Error {
  constructor(readonly index: number) {
    super(`Invalid SVG path at ${index}`)
  }
}

export function streamPathData(d: string, visitor: PathSegmentVisitor): number | undefined {
  const len = d.length
  let i = 0
  let x = 0
  let y = 0
  let sx = 0
  let sy = 0
  let px = 0
  let py = 0
  let previous = 0
  let command = 0
  let hasSegments = false
  let allowComma = false

  const skip = (): void => {
    while (i < len) {
      const c = d.charCodeAt(i)
      if (c === 32 || (c >= 9 && c <= 13)) i++
      else break
    }
  }

  const number = (flag = false): number => {
    skip()
    if (d.charCodeAt(i) === 44) {
      if (!allowComma) throw new PathDataError(i)
      i++
      skip()
    }
    const start = i
    allowComma = true
    if (flag) {
      const c = d.charCodeAt(i++)
      if (c !== 48 && c !== 49) throw new PathDataError(start)
      return c - 48
    }
    let ch = d.charCodeAt(i)
    let neg = false
    if (ch === 43 || ch === 45) {
      neg = ch === 45
      i++
      ch = d.charCodeAt(i)
    }
    let digits = 0
    let intVal = 0
    while (ch >= 48 && ch <= 57) {
      intVal = intVal * 10 + (ch - 48)
      i++
      digits++
      ch = d.charCodeAt(i)
    }
    let fracDigits = 0
    let fracVal = 0
    let hasFrac = false
    if (ch === 46) {
      hasFrac = true
      i++
      ch = d.charCodeAt(i)
      while (ch >= 48 && ch <= 57) {
        fracVal = fracVal * 10 + (ch - 48)
        i++
        digits++
        fracDigits++
        ch = d.charCodeAt(i)
      }
    }
    if (!digits) throw new PathDataError(start)
    let hasExp = false
    if (ch === 101 || ch === 69) {
      hasExp = true
      const exponent = i++
      ch = d.charCodeAt(i)
      if (ch === 43 || ch === 45) i++
      const first = i
      while (d.charCodeAt(i) >= 48 && d.charCodeAt(i) <= 57) i++
      if (i === first) throw new PathDataError(exponent)
    }
    if (!hasExp && digits <= 15) {
      const magnitude = hasFrac ? intVal + fracVal * POW10_INV[fracDigits]! : intVal
      return neg ? (magnitude === 0 ? 0 : -magnitude) : magnitude
    }
    const value = Number(d.slice(start, i))
    if (!Number.isFinite(value)) throw new PathDataError(start)
    return value
  }

  try {
    for (;;) {
      skip()
      if (i === len) break
      const code = d.charCodeAt(i)
      const upper = code & ~32
      if (upper >= 65 && upper <= 90) {
        if ((PATH_CMD_MASK & (1 << (upper - 65))) === 0) throw new PathDataError(i)
        command = code
        allowComma = false
        i++
      } else if (command === 0) {
        throw new PathDataError(i)
      }

      const cmdUpper = command & ~32
      const relative = command !== cmdUpper
      if (!hasSegments && cmdUpper !== 77) throw new PathDataError(i)

      if (cmdUpper === 90) {
        visitor.close()
        hasSegments = true
        x = sx
        y = sy
        previous = 90
        command = 0
        continue
      }

      const ox = relative ? x : 0
      const oy = relative ? y : 0
      let nextX: number
      let nextY: number
      switch (cmdUpper) {
        case 77: // M
          nextX = number() + ox
          nextY = number() + oy
          visitor.move(nextX, nextY)
          sx = nextX
          sy = nextY
          command = relative ? 108 : 76 // l : L
          break
        case 76: // L
          nextX = number() + ox
          nextY = number() + oy
          visitor.line(nextX, nextY)
          break
        case 72: // H
          nextX = number() + ox
          nextY = y
          visitor.line(nextX, nextY)
          break
        case 86: // V
          nextX = x
          nextY = number() + oy
          visitor.line(nextX, nextY)
          break
        case 81: {
          // Q
          const qx1 = number() + ox
          const qy1 = number() + oy
          nextX = number() + ox
          nextY = number() + oy
          visitor.quad(qx1, qy1, nextX, nextY)
          px = qx1
          py = qy1
          break
        }
        case 84: {
          // T
          const qx1 = previous === 81 || previous === 84 ? 2 * x - px : x
          const qy1 = previous === 81 || previous === 84 ? 2 * y - py : y
          nextX = number() + ox
          nextY = number() + oy
          visitor.quad(qx1, qy1, nextX, nextY)
          px = qx1
          py = qy1
          break
        }
        case 67: {
          // C
          const cx1 = number() + ox
          const cy1 = number() + oy
          const cx2 = number() + ox
          const cy2 = number() + oy
          nextX = number() + ox
          nextY = number() + oy
          visitor.cubic(cx1, cy1, cx2, cy2, nextX, nextY)
          px = cx2
          py = cy2
          break
        }
        case 83: {
          // S
          const cx1 = previous === 67 || previous === 83 ? 2 * x - px : x
          const cy1 = previous === 67 || previous === 83 ? 2 * y - py : y
          const cx2 = number() + ox
          const cy2 = number() + oy
          nextX = number() + ox
          nextY = number() + oy
          visitor.cubic(cx1, cy1, cx2, cy2, nextX, nextY)
          px = cx2
          py = cy2
          break
        }
        case 65: {
          // A
          const rx = number()
          const ry = number()
          const rotation = number()
          const large = number(true) === 1
          const sweep = number(true) === 1
          nextX = number() + ox
          nextY = number() + oy
          visitor.arc(rx, ry, rotation, large, sweep, nextX, nextY)
          break
        }
        default:
          throw new PathDataError(i)
      }
      hasSegments = true
      x = nextX
      y = nextY
      previous = cmdUpper
    }
    return undefined
  } catch (error) {
    return error instanceof PathDataError ? error.index : i
  }
}

export function parsePathData(d: string): { segments: Segment[]; error?: number } {
  const segments: Segment[] = []
  const error = streamPathData(d, {
    move(x, y) {
      segments.push({ type: 'move', x, y })
    },
    line(x, y) {
      segments.push({ type: 'line', x, y })
    },
    quad(x1, y1, x, y) {
      segments.push({ type: 'quad', x1, y1, x, y })
    },
    cubic(x1, y1, x2, y2, x, y) {
      segments.push({ type: 'cubic', x1, y1, x2, y2, x, y })
    },
    arc(rx, ry, rotation, large, sweep, x, y) {
      segments.push({ type: 'arc', rx, ry, rotation, large, sweep, x, y })
    },
    close() {
      segments.push({ type: 'close' })
    },
  })
  return error === undefined ? { segments } : { segments, error }
}
