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

let pIdx = 0
let pAllowComma = false
const pCoords = new Float64Array(6)

function readFlag(d: string): number {
  let i = pIdx
  let ch = d.charCodeAt(i)
  if (ch === 32 || (ch >= 9 && ch <= 13)) {
    do {
      ch = d.charCodeAt(++i)
    } while (ch === 32 || (ch >= 9 && ch <= 13))
  }
  if (ch === 44) {
    if (!pAllowComma) throw new PathDataError(i)
    ch = d.charCodeAt(++i)
    if (ch === 32 || (ch >= 9 && ch <= 13)) {
      do {
        ch = d.charCodeAt(++i)
      } while (ch === 32 || (ch >= 9 && ch <= 13))
    }
  }
  const start = i
  pAllowComma = true
  if (ch !== 48 && ch !== 49) throw new PathDataError(start)
  pIdx = i + 1
  return ch - 48
}

function readCoords(d: string, count: number): void {
  let i = pIdx
  let allowComma = pAllowComma
  for (let n = 0; n < count; n++) {
    let ch = d.charCodeAt(i)
    if (ch === 32 || (ch >= 9 && ch <= 13)) {
      do {
        ch = d.charCodeAt(++i)
      } while (ch === 32 || (ch >= 9 && ch <= 13))
    }
    if (ch === 44) {
      if (!allowComma) throw new PathDataError(i)
      ch = d.charCodeAt(++i)
      if (ch === 32 || (ch >= 9 && ch <= 13)) {
        do {
          ch = d.charCodeAt(++i)
        } while (ch === 32 || (ch >= 9 && ch <= 13))
      }
    }
    const start = i
    allowComma = true
    let neg = false
    if (ch === 43 || ch === 45) {
      neg = ch === 45
      ch = d.charCodeAt(++i)
    }
    let digits = 0
    let intVal = 0
    while (ch >= 48 && ch <= 57) {
      intVal = intVal * 10 + (ch - 48)
      digits++
      ch = d.charCodeAt(++i)
    }
    let fracDigits = 0
    let fracVal = 0
    let hasFrac = false
    if (ch === 46) {
      hasFrac = true
      ch = d.charCodeAt(++i)
      while (ch >= 48 && ch <= 57) {
        fracVal = fracVal * 10 + (ch - 48)
        digits++
        fracDigits++
        ch = d.charCodeAt(++i)
      }
    }
    if (!digits) {
      pIdx = i
      throw new PathDataError(start)
    }
    if (ch !== 101 && ch !== 69 && digits <= 15) {
      const magnitude = hasFrac ? intVal + fracVal * POW10_INV[fracDigits]! : intVal
      pCoords[n] = neg ? (magnitude === 0 ? 0 : -magnitude) : magnitude
      continue
    }
    if (ch === 101 || ch === 69) {
      const exponent = i++
      ch = d.charCodeAt(i)
      if (ch === 43 || ch === 45) ch = d.charCodeAt(++i)
      const first = i
      while (ch >= 48 && ch <= 57) ch = d.charCodeAt(++i)
      if (i === first) {
        pIdx = i
        throw new PathDataError(exponent)
      }
    }
    const value = Number(d.slice(start, i))
    if (!Number.isFinite(value)) {
      pIdx = i
      throw new PathDataError(start)
    }
    pCoords[n] = value
  }
  pIdx = i
  pAllowComma = allowComma
}

export function streamPathData(d: string, visitor: PathSegmentVisitor): number | undefined {
  const len = d.length
  const savedIdx = pIdx
  const savedAllowComma = pAllowComma
  pIdx = 0
  pAllowComma = false
  let x = 0
  let y = 0
  let sx = 0
  let sy = 0
  let px = 0
  let py = 0
  let previous = 0
  let command = 0
  let hasSegments = false

  try {
    for (;;) {
      let i = pIdx
      if (i < len) {
        let ch = d.charCodeAt(i)
        if (ch === 32 || (ch >= 9 && ch <= 13)) {
          do {
            ch = d.charCodeAt(++i)
          } while (ch === 32 || (ch >= 9 && ch <= 13))
          pIdx = i
        }
        if (i >= len) break
        const upper = ch & ~32
        if (upper >= 65 && upper <= 90) {
          if ((PATH_CMD_MASK & (1 << (upper - 65))) === 0) throw new PathDataError(i)
          command = ch
          pAllowComma = false
          pIdx = ++i
        } else if (command === 0) {
          throw new PathDataError(i)
        }
      } else {
        break
      }

      const cmdUpper = command & ~32
      const relative = command !== cmdUpper
      if (!hasSegments && cmdUpper !== 77) throw new PathDataError(pIdx)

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
          readCoords(d, 2)
          nextX = pCoords[0]! + ox
          nextY = pCoords[1]! + oy
          visitor.move(nextX, nextY)
          sx = nextX
          sy = nextY
          command = relative ? 108 : 76 // l : L
          break
        case 76: // L
          readCoords(d, 2)
          nextX = pCoords[0]! + ox
          nextY = pCoords[1]! + oy
          visitor.line(nextX, nextY)
          break
        case 72: // H
          readCoords(d, 1)
          nextX = pCoords[0]! + ox
          nextY = y
          visitor.line(nextX, nextY)
          break
        case 86: // V
          readCoords(d, 1)
          nextX = x
          nextY = pCoords[0]! + oy
          visitor.line(nextX, nextY)
          break
        case 81: {
          // Q
          readCoords(d, 4)
          const qx1 = pCoords[0]! + ox
          const qy1 = pCoords[1]! + oy
          nextX = pCoords[2]! + ox
          nextY = pCoords[3]! + oy
          visitor.quad(qx1, qy1, nextX, nextY)
          px = qx1
          py = qy1
          break
        }
        case 84: {
          // T
          readCoords(d, 2)
          const qx1 = previous === 81 || previous === 84 ? 2 * x - px : x
          const qy1 = previous === 81 || previous === 84 ? 2 * y - py : y
          nextX = pCoords[0]! + ox
          nextY = pCoords[1]! + oy
          visitor.quad(qx1, qy1, nextX, nextY)
          px = qx1
          py = qy1
          break
        }
        case 67: {
          // C
          readCoords(d, 6)
          const cx1 = pCoords[0]! + ox
          const cy1 = pCoords[1]! + oy
          const cx2 = pCoords[2]! + ox
          const cy2 = pCoords[3]! + oy
          nextX = pCoords[4]! + ox
          nextY = pCoords[5]! + oy
          visitor.cubic(cx1, cy1, cx2, cy2, nextX, nextY)
          px = cx2
          py = cy2
          break
        }
        case 83: {
          // S
          readCoords(d, 4)
          const cx1 = previous === 67 || previous === 83 ? 2 * x - px : x
          const cy1 = previous === 67 || previous === 83 ? 2 * y - py : y
          const cx2 = pCoords[0]! + ox
          const cy2 = pCoords[1]! + oy
          nextX = pCoords[2]! + ox
          nextY = pCoords[3]! + oy
          visitor.cubic(cx1, cy1, cx2, cy2, nextX, nextY)
          px = cx2
          py = cy2
          break
        }
        case 65: {
          // A
          readCoords(d, 3)
          const rx = pCoords[0]!
          const ry = pCoords[1]!
          const rotation = pCoords[2]!
          const large = readFlag(d) === 1
          const sweep = readFlag(d) === 1
          readCoords(d, 2)
          nextX = pCoords[0]! + ox
          nextY = pCoords[1]! + oy
          visitor.arc(rx, ry, rotation, large, sweep, nextX, nextY)
          break
        }
        default:
          throw new PathDataError(pIdx)
      }
      hasSegments = true
      x = nextX
      y = nextY
      previous = cmdUpper
    }
    return undefined
  } catch (error) {
    return error instanceof PathDataError ? error.index : pIdx
  } finally {
    pIdx = savedIdx
    pAllowComma = savedAllowComma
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
