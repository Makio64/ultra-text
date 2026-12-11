import type { WindfoilAffine, WindfoilBoundingBox, WindfoilQuadratic } from '../../types.js'
import type { Segment } from './pathData.js'

export const identity: WindfoilAffine = [1, 0, 0, 1, 0, 0]
export type Point = readonly [number, number]
export type Cubic = readonly [number, number, number, number, number, number, number, number]
export function applyAffine(m: WindfoilAffine, x: number, y: number): Point {
  return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
}
export function multiply(a: WindfoilAffine, b: WindfoilAffine): WindfoilAffine {
  return [
    a[0] * b[0] + a[2] * b[1],
    a[1] * b[0] + a[3] * b[1],
    a[0] * b[2] + a[2] * b[3],
    a[1] * b[2] + a[3] * b[3],
    a[0] * b[4] + a[2] * b[5] + a[4],
    a[1] * b[4] + a[3] * b[5] + a[5],
  ]
}
export function invert(m: WindfoilAffine): WindfoilAffine | null {
  const d = m[0] * m[3] - m[1] * m[2]
  return !Number.isFinite(d) || d === 0
    ? null
    : [
        m[3] / d,
        -m[1] / d,
        -m[2] / d,
        m[0] / d,
        (m[2] * m[5] - m[3] * m[4]) / d,
        (m[1] * m[4] - m[0] * m[5]) / d,
      ]
}
export function affineNorm(m: WindfoilAffine): number {
  const m0 = m[0],
    m1 = m[1],
    m2 = m[2],
    m3 = m[3]
  const s = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3,
    d = m0 * m3 - m1 * m2
  return Math.sqrt((s + Math.sqrt(Math.max(0, s * s - 4 * d * d))) * 0.5)
}
const CUBIC_BOUND_SCALE = Math.sqrt(3) / 36

export interface QuadraticTarget {
  quad(cx: number, cy: number, x: number, y: number): void
}

export function subdivideCubicTo(
  r0: number,
  r1: number,
  r2: number,
  r3: number,
  r4: number,
  r5: number,
  r6: number,
  r7: number,
  tolerance: number,
  target: QuadraticTarget,
): boolean {
  const jx = r6 - 3 * r4 + 3 * r2 - r0
  const jy = r7 - 3 * r5 + 3 * r3 - r1
  const bound = CUBIC_BOUND_SCALE * Math.sqrt(jx * jx + jy * jy)
  const needed = Math.max(1, Math.ceil(Math.cbrt(bound / tolerance)))
  const n = Math.min(64, needed)
  if (n === 1) {
    target.quad((3 * (r2 + r4) - r0 - r6) * 0.25, (3 * (r3 + r5) - r1 - r7) * 0.25, r6, r7)
    return false
  }
  for (let i = 0; i < n; i++) {
    const t = 1 / (n - i)
    const ax = r0 + (r2 - r0) * t,
      ay = r1 + (r3 - r1) * t,
      bx = r2 + (r4 - r2) * t,
      by = r3 + (r5 - r3) * t,
      cx = r4 + (r6 - r4) * t,
      cy = r5 + (r7 - r5) * t,
      dx = ax + (bx - ax) * t,
      dy = ay + (by - ay) * t,
      ex = bx + (cx - bx) * t,
      ey = by + (cy - by) * t,
      fx = dx + (ex - dx) * t,
      fy = dy + (ey - dy) * t
    target.quad((3 * (ax + dx) - r0 - fx) * 0.25, (3 * (ay + dy) - r1 - fy) * 0.25, fx, fy)
    r0 = fx
    r1 = fy
    r2 = ex
    r3 = ey
    r4 = cx
    r5 = cy
  }
  return needed > 64
}

export function cubicToQuadratics(
  p: Cubic,
  tolerance: number,
): { quads: WindfoilQuadratic[]; capped: boolean } {
  let prevX = p[0],
    prevY = p[1]
  const quads: WindfoilQuadratic[] = []
  const capped = subdivideCubicTo(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], tolerance, {
    quad(cx, cy, x, y) {
      quads.push([prevX, prevY, cx, cy, x, y])
      prevX = x
      prevY = y
    },
  })
  return { quads, capped }
}
export function emitArcCubics(
  sx: number,
  sy: number,
  rawRx: number,
  rawRy: number,
  rotation: number,
  large: boolean,
  sweep: boolean,
  ex: number,
  ey: number,
  sigmaMax: number,
  tolerance: number,
  emit: (
    p0: number,
    p1: number,
    p2: number,
    p3: number,
    p4: number,
    p5: number,
    p6: number,
    p7: number,
  ) => void,
): void {
  let rx = Math.abs(rawRx),
    ry = Math.abs(rawRy)
  if (!rx || !ry || (sx === ex && sy === ey)) return
  const phi = (rotation * Math.PI) / 180,
    cos = Math.cos(phi),
    sin = Math.sin(phi),
    dx = (sx - ex) * 0.5,
    dy = (sy - ey) * 0.5
  const xp = cos * dx + sin * dy,
    yp = -sin * dx + cos * dy,
    lambda = (xp * xp) / (rx * rx) + (yp * yp) / (ry * ry)
  if (lambda > 1) {
    const s = Math.sqrt(lambda)
    rx *= s
    ry *= s
  }
  const denominator = rx * rx * yp * yp + ry * ry * xp * xp
  const factor =
    (large === sweep ? -1 : 1) *
    Math.sqrt(Math.max(0, (rx * rx * ry * ry - denominator) / denominator))
  const cxp = (factor * rx * yp) / ry,
    cyp = (-factor * ry * xp) / rx,
    cx = cos * cxp - sin * cyp + (sx + ex) * 0.5,
    cy = sin * cxp + cos * cyp + (sy + ey) * 0.5
  const theta = Math.atan2((yp - cyp) / ry, (xp - cxp) / rx)
  let delta = Math.atan2((-yp - cyp) / ry, (-xp - cxp) / rx) - theta
  if (sweep && delta < 0) delta += 2 * Math.PI
  if (!sweep && delta > 0) delta -= 2 * Math.PI
  const quarter = Math.PI * 0.5,
    maxAngle =
      quarter * Math.min(1, Math.pow(tolerance / (2.7e-4 * Math.max(rx, ry) * sigmaMax), 1 / 6))
  const n = Math.min(4096, Math.max(1, Math.ceil(Math.abs(delta) / maxAngle))),
    rxCos = rx * cos,
    rySin = ry * sin,
    rxSin = rx * sin,
    ryCos = ry * cos,
    cos0 = Math.cos(theta),
    sin0 = Math.sin(theta)
  let a = theta,
    px = sx,
    py = sy,
    ux = -rxCos * sin0 - rySin * cos0,
    uy = -rxSin * sin0 + ryCos * cos0
  for (let i = 0; i < n; i++) {
    const b = theta + (delta * (i + 1)) / n,
      k = (4 / 3) * Math.tan((b - a) * 0.25),
      cosB = Math.cos(b),
      sinB = Math.sin(b),
      qx = i === n - 1 ? ex : cx + rxCos * cosB - rySin * sinB,
      qy = i === n - 1 ? ey : cy + rxSin * cosB + ryCos * sinB,
      vx = -rxCos * sinB - rySin * cosB,
      vy = -rxSin * sinB + ryCos * cosB
    emit(px, py, px + k * ux, py + k * uy, qx - k * vx, qy - k * vy, qx, qy)
    a = b
    px = qx
    py = qy
    ux = vx
    uy = vy
  }
}

export function arcToCubics(
  start: Point,
  arc: Extract<Segment, { type: 'arc' }>,
  sigmaMax: number,
  tolerance: number,
): Cubic[] {
  const result: Cubic[] = []
  emitArcCubics(
    start[0],
    start[1],
    arc.rx,
    arc.ry,
    arc.rotation,
    arc.large,
    arc.sweep,
    arc.x,
    arc.y,
    sigmaMax,
    tolerance,
    (p0, p1, p2, p3, p4, p5, p6, p7) => {
      result.push([p0, p1, p2, p3, p4, p5, p6, p7])
    },
  )
  return result
}
export class ContourBuilder implements QuadraticTarget {
  readonly contours: WindfoilQuadratic[][] = []
  private current: WindfoilQuadratic[] = []
  private startX = 0
  private startY = 0
  private pointX = 0
  private pointY = 0
  move(x: number, y: number): void {
    this.close()
    const fx = Math.fround(x),
      fy = Math.fround(y)
    this.startX = this.pointX = fx
    this.startY = this.pointY = fy
  }
  line(x: number, y: number): void {
    x = Math.fround(x)
    y = Math.fround(y)
    if (x === this.pointX && y === this.pointY) return
    this.quad((this.pointX + x) * 0.5, (this.pointY + y) * 0.5, x, y)
  }
  quad(cx: number, cy: number, x: number, y: number): void {
    const x0 = this.pointX,
      y0 = this.pointY,
      fcx = Math.fround(cx),
      fcy = Math.fround(cy),
      fx = Math.fround(x),
      fy = Math.fround(y)
    if (!Number.isFinite(x0 + y0 + fcx + fcy + fx + fy))
      throw new RangeError('SVG coordinates must be finite float32 values')
    if (x0 !== fcx || y0 !== fcy || x0 !== fx || y0 !== fy)
      this.current.push([x0, y0, fcx, fcy, fx, fy])
    this.pointX = fx
    this.pointY = fy
  }
  cubic(
    r0: number,
    r1: number,
    r2: number,
    r3: number,
    r4: number,
    r5: number,
    r6: number,
    r7: number,
    tolerance: number,
  ): boolean {
    return subdivideCubicTo(r0, r1, r2, r3, r4, r5, r6, r7, tolerance, this)
  }
  close(): void {
    if (this.current.length) {
      this.line(this.startX, this.startY)
      this.contours.push(this.current)
      this.current = []
    }
    this.pointX = this.startX
    this.pointY = this.startY
  }
}

export class FlatContourBuilder implements QuadraticTarget {
  data = new Float32Array(256 * 6)
  starts = new Int32Array(16)
  ends = new Int32Array(16)
  contourCount = 0
  quadCount = 0
  private currentStart = 0
  private startX = 0
  private startY = 0
  private pointX = 0
  private pointY = 0
  reset(): void {
    this.contourCount = 0
    this.quadCount = 0
    this.currentStart = 0
    this.startX = 0
    this.startY = 0
    this.pointX = 0
    this.pointY = 0
  }
  move(x: number, y: number): void {
    this.close()
    const fx = Math.fround(x),
      fy = Math.fround(y)
    this.startX = this.pointX = fx
    this.startY = this.pointY = fy
  }
  line(x: number, y: number): void {
    x = Math.fround(x)
    y = Math.fround(y)
    if (x === this.pointX && y === this.pointY) return
    this.quad((this.pointX + x) * 0.5, (this.pointY + y) * 0.5, x, y)
  }
  quad(cx: number, cy: number, x: number, y: number): void {
    const x0 = this.pointX,
      y0 = this.pointY,
      fcx = Math.fround(cx),
      fcy = Math.fround(cy),
      fx = Math.fround(x),
      fy = Math.fround(y)
    if (!Number.isFinite(x0 + y0 + fcx + fcy + fx + fy))
      throw new RangeError('SVG coordinates must be finite float32 values')
    if (x0 !== fcx || y0 !== fcy || x0 !== fx || y0 !== fy) {
      const idx = this.quadCount
      let data = this.data
      const offset = idx * 6
      if (offset + 6 > data.length) {
        const next = new Float32Array(data.length * 2)
        next.set(data)
        data = this.data = next
      }
      data[offset] = x0
      data[offset + 1] = y0
      data[offset + 2] = fcx
      data[offset + 3] = fcy
      data[offset + 4] = fx
      data[offset + 5] = fy
      this.quadCount = idx + 1
    }
    this.pointX = fx
    this.pointY = fy
  }
  cubic(
    r0: number,
    r1: number,
    r2: number,
    r3: number,
    r4: number,
    r5: number,
    r6: number,
    r7: number,
    tolerance: number,
  ): boolean {
    return subdivideCubicTo(r0, r1, r2, r3, r4, r5, r6, r7, tolerance, this)
  }
  close(): void {
    if (this.quadCount > this.currentStart) {
      this.line(this.startX, this.startY)
      const cIdx = this.contourCount
      if (cIdx >= this.starts.length) {
        const cap = this.starts.length * 2
        const nextStarts = new Int32Array(cap)
        const nextEnds = new Int32Array(cap)
        nextStarts.set(this.starts)
        nextEnds.set(this.ends)
        this.starts = nextStarts
        this.ends = nextEnds
      }
      this.starts[cIdx] = this.currentStart
      this.ends[cIdx] = this.quadCount
      this.contourCount = cIdx + 1
      this.currentStart = this.quadCount
    }
    this.pointX = this.startX
    this.pointY = this.startY
  }
}

export class ContourBoundsBuilder implements QuadraticTarget {
  minX = Infinity
  minY = Infinity
  maxX = -Infinity
  maxY = -Infinity
  hasCurve = false
  private startX = 0
  private startY = 0
  private pointX = 0
  private pointY = 0
  private open = false
  reset(): void {
    this.minX = Infinity
    this.minY = Infinity
    this.maxX = -Infinity
    this.maxY = -Infinity
    this.hasCurve = false
    this.startX = 0
    this.startY = 0
    this.pointX = 0
    this.pointY = 0
    this.open = false
  }
  move(x: number, y: number): void {
    this.close()
    const fx = Math.fround(x),
      fy = Math.fround(y)
    this.startX = this.pointX = fx
    this.startY = this.pointY = fy
    this.open = false
  }
  line(x: number, y: number): void {
    x = Math.fround(x)
    y = Math.fround(y)
    if (x === this.pointX && y === this.pointY) return
    this.quad((this.pointX + x) * 0.5, (this.pointY + y) * 0.5, x, y)
  }
  quad(cx: number, cy: number, x: number, y: number): void {
    const ax = this.pointX,
      ay = this.pointY,
      bx = Math.fround(cx),
      by = Math.fround(cy),
      dx = Math.fround(x),
      dy = Math.fround(y)
    if (!Number.isFinite(ax + ay + bx + by + dx + dy))
      throw new RangeError('SVG coordinates must be finite float32 values')
    if (ax !== bx || ay !== by || ax !== dx || ay !== dy) {
      this.hasCurve = true
      this.open = true
      if (ax < this.minX) this.minX = ax
      if (dx < this.minX) this.minX = dx
      if (ax > this.maxX) this.maxX = ax
      if (dx > this.maxX) this.maxX = dx
      if (ay < this.minY) this.minY = ay
      if (dy < this.minY) this.minY = dy
      if (ay > this.maxY) this.maxY = ay
      if (dy > this.maxY) this.maxY = dy
      if (bx < this.minX || bx > this.maxX) {
        const t = (ax - bx) / (ax - 2 * bx + dx)
        if (t > 0 && t < 1) {
          const u = 1 - t
          const ex = u * u * ax + 2 * u * t * bx + t * t * dx
          if (ex < this.minX) this.minX = ex
          if (ex > this.maxX) this.maxX = ex
        }
      }
      if (by < this.minY || by > this.maxY) {
        const t = (ay - by) / (ay - 2 * by + dy)
        if (t > 0 && t < 1) {
          const u = 1 - t
          const ey = u * u * ay + 2 * u * t * by + t * t * dy
          if (ey < this.minY) this.minY = ey
          if (ey > this.maxY) this.maxY = ey
        }
      }
    }
    this.pointX = dx
    this.pointY = dy
  }
  cubic(
    r0: number,
    r1: number,
    r2: number,
    r3: number,
    r4: number,
    r5: number,
    r6: number,
    r7: number,
    tolerance: number,
  ): boolean {
    return subdivideCubicTo(r0, r1, r2, r3, r4, r5, r6, r7, tolerance, this)
  }
  close(): void {
    if (this.open) {
      this.line(this.startX, this.startY)
      this.open = false
    }
    this.pointX = this.startX
    this.pointY = this.startY
  }
  bounds(): WindfoilBoundingBox {
    return this.hasCurve
      ? [
          outward(this.minX, false),
          outward(this.minY, false),
          outward(this.maxX, true),
          outward(this.maxY, true),
        ]
      : [0, 0, 0, 0]
  }
}
const OUTWARD_FLOAT = new Float32Array(1)
const OUTWARD_UINT = new Uint32Array(OUTWARD_FLOAT.buffer)
function outward(value: number, up: boolean): number {
  const rounded = Math.fround(value)
  if ((up && rounded >= value) || (!up && rounded <= value)) return rounded
  if (rounded === 0) return up ? 2 ** -149 : -(2 ** -149)
  OUTWARD_FLOAT[0] = rounded
  OUTWARD_UINT[0] = (OUTWARD_UINT[0] ?? 0) + (rounded >= 0 === up ? 1 : -1)
  return OUTWARD_FLOAT[0]
}
export function transformedFlatBounds(
  data: Float32Array,
  quadCount: number,
  m: WindfoilAffine,
): WindfoilBoundingBox {
  if (quadCount === 0) return [0, 0, 0, 0]
  const m0 = m[0],
    m1 = m[1],
    m2 = m[2],
    m3 = m[3],
    m4 = m[4],
    m5 = m[5]
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity
  const len = quadCount * 6
  for (let offset = 0; offset < len; offset += 6) {
    const q0 = data[offset]!,
      q1 = data[offset + 1]!,
      q2 = data[offset + 2]!,
      q3 = data[offset + 3]!,
      q4 = data[offset + 4]!,
      q5 = data[offset + 5]!
    const ax = m0 * q0 + m2 * q1 + m4,
      ay = m1 * q0 + m3 * q1 + m5,
      bx = m0 * q2 + m2 * q3 + m4,
      by = m1 * q2 + m3 * q3 + m5,
      cx = m0 * q4 + m2 * q5 + m4,
      cy = m1 * q4 + m3 * q5 + m5
    if (ax < minX) minX = ax
    if (cx < minX) minX = cx
    if (ax > maxX) maxX = ax
    if (cx > maxX) maxX = cx
    if (ay < minY) minY = ay
    if (cy < minY) minY = cy
    if (ay > maxY) maxY = ay
    if (cy > maxY) maxY = cy
    if (bx < minX || bx > maxX) {
      const t = (ax - bx) / (ax - 2 * bx + cx)
      if (t > 0 && t < 1) {
        const u = 1 - t
        const x = u * u * ax + 2 * u * t * bx + t * t * cx
        if (x < minX) minX = x
        if (x > maxX) maxX = x
      }
    }
    if (by < minY || by > maxY) {
      const t = (ay - by) / (ay - 2 * by + cy)
      if (t > 0 && t < 1) {
        const u = 1 - t
        const y = u * u * ay + 2 * u * t * by + t * t * cy
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }
  return [outward(minX, false), outward(minY, false), outward(maxX, true), outward(maxY, true)]
}
export function flatBoundsAndMonotone(
  data: Float32Array,
  quadCount: number,
): { bbox: WindfoilBoundingBox; monotone: number } {
  if (quadCount === 0) return { bbox: [0, 0, 0, 0], monotone: 0 }
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity,
    monotone = 0
  const len = quadCount * 6
  for (let offset = 0; offset < len; offset += 6) {
    const ax = data[offset]!,
      ay = data[offset + 1]!,
      bx = data[offset + 2]!,
      by = data[offset + 3]!,
      cx = data[offset + 4]!,
      cy = data[offset + 5]!
    if (ax < minX) minX = ax
    if (cx < minX) minX = cx
    if (ax > maxX) maxX = ax
    if (cx > maxX) maxX = cx
    if (ay < minY) minY = ay
    if (cy < minY) minY = cy
    if (ay > maxY) maxY = ay
    if (cy > maxY) maxY = cy
    let hasTx = false,
      tx = 0
    if ((ax < bx && cx < bx) || (ax > bx && cx > bx)) {
      tx = (ax - bx) / (ax - 2 * bx + cx)
      if (tx > 0 && tx < 1) {
        hasTx = true
        if (bx < minX || bx > maxX) {
          const u = 1 - tx
          const x = u * u * ax + 2 * u * tx * bx + tx * tx * cx
          if (x < minX) minX = x
          if (x > maxX) maxX = x
        }
      }
    }
    let hasTy = false
    if ((ay < by && cy < by) || (ay > by && cy > by)) {
      const ty = (ay - by) / (ay - 2 * by + cy)
      if (ty > 0 && ty < 1) {
        hasTy = !hasTx || ty !== tx
        if (by < minY || by > maxY) {
          const u = 1 - ty
          const y = u * u * ay + 2 * u * ty * by + ty * ty * cy
          if (y < minY) minY = y
          if (y > maxY) maxY = y
        }
      }
    }
    monotone += 1 + (hasTx ? 1 : 0) + (hasTy ? 1 : 0)
  }
  return {
    bbox: [outward(minX, false), outward(minY, false), outward(maxX, true), outward(maxY, true)],
    monotone,
  }
}
export function transformedQuadraticBounds(
  quadratics: readonly WindfoilQuadratic[],
  m: WindfoilAffine,
): WindfoilBoundingBox {
  if (!quadratics.length) return [0, 0, 0, 0]
  const m0 = m[0],
    m1 = m[1],
    m2 = m[2],
    m3 = m[3],
    m4 = m[4],
    m5 = m[5]
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity
  for (const q of quadratics) {
    const q0 = q[0],
      q1 = q[1],
      q2 = q[2],
      q3 = q[3],
      q4 = q[4],
      q5 = q[5]
    const ax = m0 * q0 + m2 * q1 + m4,
      ay = m1 * q0 + m3 * q1 + m5,
      bx = m0 * q2 + m2 * q3 + m4,
      by = m1 * q2 + m3 * q3 + m5,
      cx = m0 * q4 + m2 * q5 + m4,
      cy = m1 * q4 + m3 * q5 + m5
    if (ax < minX) minX = ax
    if (cx < minX) minX = cx
    if (ax > maxX) maxX = ax
    if (cx > maxX) maxX = cx
    if (ay < minY) minY = ay
    if (cy < minY) minY = cy
    if (ay > maxY) maxY = ay
    if (cy > maxY) maxY = cy
    if (bx < minX || bx > maxX) {
      const t = (ax - bx) / (ax - 2 * bx + cx)
      if (t > 0 && t < 1) {
        const u = 1 - t
        const x = u * u * ax + 2 * u * t * bx + t * t * cx
        if (x < minX) minX = x
        if (x > maxX) maxX = x
      }
    }
    if (by < minY || by > maxY) {
      const t = (ay - by) / (ay - 2 * by + cy)
      if (t > 0 && t < 1) {
        const u = 1 - t
        const y = u * u * ay + 2 * u * t * by + t * t * cy
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }
  return [outward(minX, false), outward(minY, false), outward(maxX, true), outward(maxY, true)]
}

export function quadraticBounds(quadratics: readonly WindfoilQuadratic[]): WindfoilBoundingBox {
  if (!quadratics.length) return [0, 0, 0, 0]
  return transformedQuadraticBounds(quadratics, identity)
}
