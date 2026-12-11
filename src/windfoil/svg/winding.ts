import type { WindfoilQuadratic } from '../../types.js'
import type { Point } from './curves.js'

export function flattenContour(contour: readonly WindfoilQuadratic[], tolerance: number): Point[] {
  const result: Point[] = []
  const tolSq16 = 16 * tolerance * tolerance
  const add = (
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    depth: number,
  ): void => {
    const dx = x0 - 2 * x1 + x2,
      dy = y0 - 2 * y1 + y2
    if (depth >= 16 || dx * dx + dy * dy <= tolSq16) {
      result.push([x2, y2])
      return
    }
    const ax = (x0 + x1) * 0.5,
      ay = (y0 + y1) * 0.5,
      bx = (x1 + x2) * 0.5,
      by = (y1 + y2) * 0.5,
      x = (ax + bx) * 0.5,
      y = (ay + by) * 0.5
    add(x0, y0, ax, ay, x, y, depth + 1)
    add(x, y, bx, by, x2, y2, depth + 1)
  }
  const len = contour.length
  if (len > 0) {
    const q0 = contour[0]!
    result.push([q0[0], q0[1]])
    for (let i = 0; i < len; i++) {
      const q = contour[i]!,
        x0 = q[0],
        y0 = q[1],
        x1 = q[2],
        y1 = q[3],
        x2 = q[4],
        y2 = q[5],
        dx = x0 - 2 * x1 + x2,
        dy = y0 - 2 * y1 + y2
      if (dx * dx + dy * dy <= tolSq16) {
        result.push([x2, y2])
      } else {
        const ax = (x0 + x1) * 0.5,
          ay = (y0 + y1) * 0.5,
          bx = (x1 + x2) * 0.5,
          by = (y1 + y2) * 0.5,
          x = (ax + bx) * 0.5,
          y = (ay + by) * 0.5
        add(x0, y0, ax, ay, x, y, 1)
        add(x, y, bx, by, x2, y2, 1)
      }
    }
  }
  return result
}
export function signedArea(points: readonly Point[]): number {
  let area = 0
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1]!,
      b = points[i]!
    area += a[0] * b[1] - b[0] * a[1]
  }
  return area / 2
}
export function windingAt(points: readonly Point[], point: Point): number {
  let winding = 0
  const px = point[0],
    py = point[1]
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1]!,
      b = points[i]!,
      ay = a[1],
      by = b[1]
    if (ay <= py) {
      if (by > py && (b[0] - a[0]) * (py - ay) - (px - a[0]) * (by - ay) > 0) winding++
    } else if (by <= py && (b[0] - a[0]) * (py - ay) - (px - a[0]) * (by - ay) < 0) {
      winding--
    }
  }
  return winding
}
let poolSegAx = new Float64Array(64),
  poolSegAy = new Float64Array(64),
  poolSegBx = new Float64Array(64),
  poolSegBy = new Float64Array(64),
  poolSegMinX = new Float64Array(64),
  poolSegMaxX = new Float64Array(64),
  poolSegMinY = new Float64Array(64),
  poolSegMaxY = new Float64Array(64),
  poolSegContour = new Int32Array(64),
  poolSegIndex = new Int32Array(64),
  poolSegLast = new Int32Array(64),
  poolSegSubIdx = new Int32Array(64),
  poolSegSubLast = new Int32Array(64),
  poolSegOrder = new Int32Array(64),
  poolSegActive = new Int32Array(64)

function sortSegOrder(order: Int32Array, keys: Float64Array, lo: number, hi: number): void {
  if (hi - lo <= 24) {
    for (let i = lo + 1; i <= hi; i++) {
      const keyIdx = order[i]!
      const keyVal = keys[keyIdx]!
      let j = i - 1
      while (j >= lo && keys[order[j]!]! > keyVal) {
        order[j + 1] = order[j]!
        j--
      }
      order[j + 1] = keyIdx
    }
    return
  }
  const mid = (lo + hi) >> 1
  const a = order[lo]!,
    b = order[mid]!,
    c = order[hi]!
  const ka = keys[a]!,
    kb = keys[b]!,
    kc = keys[c]!
  const pivotVal = ka < kb ? (kb < kc ? kb : ka < kc ? kc : ka) : ka < kc ? ka : kb < kc ? kc : kb
  let i = lo,
    j = hi
  while (i <= j) {
    while (keys[order[i]!]! < pivotVal) i++
    while (keys[order[j]!]! > pivotVal) j--
    if (i <= j) {
      const tmp = order[i]!
      order[i] = order[j]!
      order[j] = tmp
      i++
      j--
    }
  }
  if (lo < j) sortSegOrder(order, keys, lo, j)
  if (i < hi) sortSegOrder(order, keys, i, hi)
}

function ensureSegPools(totalSegs: number): void {
  if (poolSegAx.length >= totalSegs) return
  const cap = Math.max(poolSegAx.length * 2, totalSegs)
  poolSegAx = new Float64Array(cap)
  poolSegAy = new Float64Array(cap)
  poolSegBx = new Float64Array(cap)
  poolSegBy = new Float64Array(cap)
  poolSegMinX = new Float64Array(cap)
  poolSegMaxX = new Float64Array(cap)
  poolSegMinY = new Float64Array(cap)
  poolSegMaxY = new Float64Array(cap)
  poolSegContour = new Int32Array(cap)
  poolSegIndex = new Int32Array(cap)
  poolSegLast = new Int32Array(cap)
  poolSegSubIdx = new Int32Array(cap)
  poolSegSubLast = new Int32Array(cap)
  poolSegOrder = new Int32Array(cap)
  poolSegActive = new Int32Array(cap)
}

function growSegPools(needed: number): void {
  const cap = Math.max(poolSegAx.length * 2, needed)
  const copyF64 = (src: Float64Array): Float64Array<ArrayBuffer> => {
    const dst = new Float64Array(cap)
    dst.set(src)
    return dst
  }
  const copyI32 = (src: Int32Array): Int32Array<ArrayBuffer> => {
    const dst = new Int32Array(cap)
    dst.set(src)
    return dst
  }
  poolSegAx = copyF64(poolSegAx)
  poolSegAy = copyF64(poolSegAy)
  poolSegBx = copyF64(poolSegBx)
  poolSegBy = copyF64(poolSegBy)
  poolSegMinX = copyF64(poolSegMinX)
  poolSegMaxX = copyF64(poolSegMaxX)
  poolSegMinY = copyF64(poolSegMinY)
  poolSegMaxY = copyF64(poolSegMaxY)
  poolSegContour = copyI32(poolSegContour)
  poolSegIndex = copyI32(poolSegIndex)
  poolSegLast = copyI32(poolSegLast)
  poolSegSubIdx = copyI32(poolSegSubIdx)
  poolSegSubLast = copyI32(poolSegSubLast)
  poolSegOrder = copyI32(poolSegOrder)
  poolSegActive = copyI32(poolSegActive)
}

export function contoursIntersect(contours: readonly (readonly Point[])[]): boolean {
  let totalSegs = 0
  for (const contour of contours) {
    const len = contour.length
    if (len > 1) totalSegs += len - 1
  }
  if (totalSegs < 2) return false
  ensureSegPools(totalSegs)
  let segAx = poolSegAx,
    segAy = poolSegAy,
    segBx = poolSegBx,
    segBy = poolSegBy,
    segMinX = poolSegMinX,
    segMaxX = poolSegMaxX,
    segMinY = poolSegMinY,
    segMaxY = poolSegMaxY
  const segContour = poolSegContour,
    segIndex = poolSegIndex,
    segLast = poolSegLast,
    order = poolSegOrder,
    active = poolSegActive
  let segIdx = 0
  for (let contour = 0; contour < contours.length; contour++) {
    const points = contours[contour]!
    const last = points.length - 1
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1]!,
        b = points[i]!,
        ax = a[0],
        ay = a[1],
        bx = b[0],
        by = b[1]
      segAx[segIdx] = ax
      segAy[segIdx] = ay
      segBx[segIdx] = bx
      segBy[segIdx] = by
      segMinX[segIdx] = ax < bx ? ax : bx
      segMaxX[segIdx] = ax > bx ? ax : bx
      segMinY[segIdx] = ay < by ? ay : by
      segMaxY[segIdx] = ay > by ? ay : by
      segContour[segIdx] = contour
      segIndex[segIdx] = i
      segLast[segIdx] = last
      order[segIdx] = segIdx
      segIdx++
    }
  }
  // Ordinary icons keep the original sweep and segment layout. Only consider
  // an X sweep when many contour starts form a horizontal strip.
  if (contours.length > 4) {
    let left = Infinity,
      right = -Infinity,
      bottom = Infinity,
      top = -Infinity
    for (const contour of contours) {
      const point = contour[0]
      if (!point) continue
      const px = point[0],
        py = point[1]
      if (px < left) left = px
      if (px > right) right = px
      if (py < bottom) bottom = py
      if (py > top) top = py
    }
    if (right - left > 2 * (top - bottom)) {
      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity,
        spanX = 0,
        spanY = 0
      for (let k = 0; k < totalSegs; k++) {
        const lowX = segMinX[k]!,
          highX = segMaxX[k]!,
          lowY = segMinY[k]!,
          highY = segMaxY[k]!
        if (lowX < minX) minX = lowX
        if (highX > maxX) maxX = highX
        if (lowY < minY) minY = lowY
        if (highY > maxY) maxY = highY
        spanX += highX - lowX
        spanY += highY - lowY
      }
      // Span / extent estimates the active set. Swap only when X predicts
      // at least half the overlap; long horizontal edges still favor Y.
      if (2 * spanX * (maxY - minY) < spanY * (maxX - minX)) {
        const tmpA = segAx,
          tmpB = segBx,
          tmpMin = segMinX,
          tmpMax = segMaxX
        segAx = segAy
        segAy = tmpA
        segBx = segBy
        segBy = tmpB
        segMinX = segMinY
        segMinY = tmpMin
        segMaxX = segMaxY
        segMaxY = tmpMax
      }
    }
  }
  sortSegOrder(order, segMinY, 0, totalSegs - 1)
  let activeLen = 0
  for (let k = 0; k < totalSegs; k++) {
    const s = order[k]!,
      sMinY = segMinY[s]!,
      sMinX = segMinX[s]!,
      sMaxX = segMaxX[s]!,
      sContour = segContour[s]!,
      sIdx = segIndex[s]!,
      sLastMinus1 = segLast[s]! - 1,
      sax = segAx[s]!,
      say = segAy[s]!,
      sbx = segBx[s]!,
      sby = segBy[s]!,
      sdx = sbx - sax,
      sdy = sby - say
    let write = 0
    for (let m = 0; m < activeLen; m++) {
      const t = active[m]!
      if (segMaxY[t]! < sMinY) continue
      active[write++] = t
      if (sMaxX < segMinX[t]! || segMaxX[t]! < sMinX) continue
      if (sContour === segContour[t]!) {
        const diff = Math.abs(sIdx - segIndex[t]!)
        if (diff === 1 || diff === sLastMinus1) continue
      }
      const tax = segAx[t]!,
        tay = segAy[t]!,
        tbx = segBx[t]!,
        tby = segBy[t]!,
        tdx = tbx - tax,
        tdy = tby - tay,
        a = sdx * (tay - say) - sdy * (tax - sax),
        b = sdx * (tby - say) - sdy * (tbx - sax),
        c = tdx * (say - tay) - tdy * (sax - tax),
        d = tdx * (sby - tay) - tdy * (sbx - tax)
      if (a * b <= 0 && c * d <= 0) return true
    }
    activeLen = write
    active[activeLen++] = s
  }
  return false
}

let poolAreas = new Float64Array(16),
  poolAbsAreas = new Float64Array(16),
  poolMinX = new Float64Array(16),
  poolMinY = new Float64Array(16),
  poolMaxX = new Float64Array(16),
  poolMaxY = new Float64Array(16),
  poolKeep = new Int8Array(16)

let poolQuadMinX = new Float64Array(64),
  poolQuadMaxX = new Float64Array(64),
  poolQuadMinY = new Float64Array(64),
  poolQuadMaxY = new Float64Array(64),
  poolQuadOffset = new Int32Array(64),
  poolQuadContour = new Int32Array(64),
  poolQuadLocal = new Int32Array(64),
  poolQuadLast = new Int32Array(64),
  poolQuadMono = new Uint8Array(64),
  poolQuadNeed = new Uint8Array(64),
  poolQuadOrder = new Int32Array(64),
  poolQuadActive = new Int32Array(64)

let poolIn64 = new Float64Array(256 * 6),
  poolInStarts = new Int32Array(16),
  poolInEnds = new Int32Array(16)

function ensureContourPools(count: number): void {
  if (poolAreas.length >= count) return
  const cap = Math.max(poolAreas.length * 2, count)
  poolAreas = new Float64Array(cap)
  poolAbsAreas = new Float64Array(cap)
  poolMinX = new Float64Array(cap)
  poolMinY = new Float64Array(cap)
  poolMaxX = new Float64Array(cap)
  poolMaxY = new Float64Array(cap)
  poolKeep = new Int8Array(cap)
}

function ensureQuadPools(totalQuads: number): void {
  if (poolQuadMinX.length >= totalQuads) return
  const cap = Math.max(poolQuadMinX.length * 2, totalQuads)
  poolQuadMinX = new Float64Array(cap)
  poolQuadMaxX = new Float64Array(cap)
  poolQuadMinY = new Float64Array(cap)
  poolQuadMaxY = new Float64Array(cap)
  poolQuadOffset = new Int32Array(cap)
  poolQuadContour = new Int32Array(cap)
  poolQuadLocal = new Int32Array(cap)
  poolQuadLast = new Int32Array(cap)
  poolQuadMono = new Uint8Array(cap)
  poolQuadNeed = new Uint8Array(cap)
  poolQuadOrder = new Int32Array(cap)
  poolQuadActive = new Int32Array(cap)
}

let emitSegWrite = 0,
  emitPrevX = 0,
  emitPrevY = 0,
  emitTolSq16 = 0,
  emitContour = 0,
  emitQuadLocal = 0,
  emitQuadLast = 0,
  emitSubIdx = 0

function pushFlatSeg(bx: number, by: number): void {
  const s = emitSegWrite
  if (s >= poolSegAx.length) growSegPools(s + 1)
  const ax = emitPrevX,
    ay = emitPrevY
  poolSegAx[s] = ax
  poolSegAy[s] = ay
  poolSegBx[s] = bx
  poolSegBy[s] = by
  poolSegMinX[s] = ax < bx ? ax : bx
  poolSegMaxX[s] = ax > bx ? ax : bx
  poolSegMinY[s] = ay < by ? ay : by
  poolSegMaxY[s] = ay > by ? ay : by
  poolSegContour[s] = emitContour
  poolSegIndex[s] = emitQuadLocal
  poolSegLast[s] = emitQuadLast
  poolSegSubIdx[s] = emitSubIdx++
  poolSegOrder[s] = s
  emitSegWrite = s + 1
  emitPrevX = bx
  emitPrevY = by
}

function subdivFlatSeg(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  depth: number,
): void {
  const dx = x0 - 2 * x1 + x2,
    dy = y0 - 2 * y1 + y2
  if (depth >= 16 || dx * dx + dy * dy <= emitTolSq16) {
    pushFlatSeg(x2, y2)
    return
  }
  const ax = (x0 + x1) * 0.5,
    ay = (y0 + y1) * 0.5,
    bx = (x1 + x2) * 0.5,
    by = (y1 + y2) * 0.5,
    x = (ax + bx) * 0.5,
    y = (ay + by) * 0.5
  subdivFlatSeg(x0, y0, ax, ay, x, y, depth + 1)
  subdivFlatSeg(x, y, bx, by, x2, y2, depth + 1)
}

function emitQuadSegments(data: Float32Array | Float64Array, qIdx: number): void {
  const offset = poolQuadOffset[qIdx]!
  const x0 = data[offset]!,
    y0 = data[offset + 1]!,
    x1 = data[offset + 2]!,
    y1 = data[offset + 3]!,
    x2 = data[offset + 4]!,
    y2 = data[offset + 5]!
  emitContour = poolQuadContour[qIdx]!
  emitQuadLocal = poolQuadLocal[qIdx]!
  emitQuadLast = poolQuadLast[qIdx]!
  emitPrevX = x0
  emitPrevY = y0
  emitSubIdx = 0
  const startSeg = emitSegWrite
  if (poolQuadMono[qIdx]! & 4) {
    pushFlatSeg(x2, y2)
  } else {
    subdivFlatSeg(x0, y0, x1, y1, x2, y2, 0)
  }
  const subLast = emitSubIdx - 1
  const segSubLast = poolSegSubLast
  for (let s = startSeg; s < emitSegWrite; s++) segSubLast[s] = subLast
}

function markOverlapPair(q: number, r: number): boolean {
  const cq = poolQuadContour[q]!,
    cr = poolQuadContour[r]!
  if (cq === cr) {
    const qLast = poolQuadLast[q]!
    const diff = Math.abs(poolQuadLocal[q]! - poolQuadLocal[r]!)
    if (diff === 1 || diff === qLast) {
      if (qLast >= 2) {
        const mq = poolQuadMono[q]!,
          mr = poolQuadMono[r]!
        if ((mq & 4) !== 0 && (mr & 4) !== 0) return false
        const qMinXq = poolQuadMinX[q]!,
          qMaxXq = poolQuadMaxX[q]!,
          qMinXr = poolQuadMinX[r]!,
          qMaxXr = poolQuadMaxX[r]!,
          qMinYq = poolQuadMinY[q]!,
          qMaxYq = poolQuadMaxY[q]!,
          qMinYr = poolQuadMinY[r]!,
          qMaxYr = poolQuadMaxY[r]!
        if (
          ((qMaxXq === qMinXr || qMaxXr === qMinXq) && (mq & 1) !== 0 && (mr & 1) !== 0) ||
          ((qMaxYq === qMinYr || qMaxYr === qMinYq) && (mq & 2) !== 0 && (mr & 2) !== 0)
        ) {
          return false
        }
      }
    }
  }
  poolQuadNeed[q] = 1
  poolQuadNeed[r] = 1
  return true
}

function quadContoursIntersectFlat(
  data: Float32Array | Float64Array,
  starts: Int32Array,
  ends: Int32Array,
  count: number,
  totalQuads: number,
  tolSq16: number,
  initialNeed: boolean,
): boolean {
  if (totalQuads === 0) return false
  let anyNeed = initialNeed
  const qMinX = poolQuadMinX,
    qMaxX = poolQuadMaxX,
    qMinY = poolQuadMinY,
    qMaxY = poolQuadMaxY,
    qNeed = poolQuadNeed
  if (totalQuads <= 12) {
    for (let q = 0; q < totalQuads; q++) {
      const qx0 = qMinX[q]!,
        qx1 = qMaxX[q]!,
        qy0 = qMinY[q]!,
        qy1 = qMaxY[q]!
      for (let r = q + 1; r < totalQuads; r++) {
        if (qx1 < qMinX[r]! || qMaxX[r]! < qx0 || qy1 < qMinY[r]! || qMaxY[r]! < qy0) continue
        if (markOverlapPair(q, r)) anyNeed = true
      }
    }
  } else {
    let sweepMinX = qMinX,
      sweepMaxX = qMaxX,
      sweepMinY = qMinY,
      sweepMaxY = qMaxY
    if (count > 4) {
      let left = Infinity,
        right = -Infinity,
        bottom = Infinity,
        top = -Infinity
      for (let c = 0; c < count; c++) {
        if (ends[c]! <= starts[c]!) continue
        const off = starts[c]! * 6,
          px = data[off]!,
          py = data[off + 1]!
        if (px < left) left = px
        if (px > right) right = px
        if (py < bottom) bottom = py
        if (py > top) top = py
      }
      if (right - left > 2 * (top - bottom)) {
        let minX = Infinity,
          maxX = -Infinity,
          minY = Infinity,
          maxY = -Infinity,
          spanX = 0,
          spanY = 0
        for (let k = 0; k < totalQuads; k++) {
          const lowX = qMinX[k]!,
            highX = qMaxX[k]!,
            lowY = qMinY[k]!,
            highY = qMaxY[k]!
          if (lowX < minX) minX = lowX
          if (highX > maxX) maxX = highX
          if (lowY < minY) minY = lowY
          if (highY > maxY) maxY = highY
          spanX += highX - lowX
          spanY += highY - lowY
        }
        if (2 * spanX * (maxY - minY) < spanY * (maxX - minX)) {
          sweepMinX = qMinY
          sweepMaxX = qMaxY
          sweepMinY = qMinX
          sweepMaxY = qMaxX
        }
      }
    }
    const order = poolQuadOrder,
      active = poolQuadActive
    sortSegOrder(order, sweepMinY, 0, totalQuads - 1)
    let activeLen = 0
    for (let k = 0; k < totalQuads; k++) {
      const q = order[k]!,
        sMinY = sweepMinY[q]!,
        sMinX = sweepMinX[q]!,
        sMaxX = sweepMaxX[q]!
      let write = 0
      for (let m = 0; m < activeLen; m++) {
        const r = active[m]!
        if (sweepMaxY[r]! < sMinY) continue
        active[write++] = r
        if (sMaxX < sweepMinX[r]! || sweepMaxX[r]! < sMinX) continue
        if (markOverlapPair(q, r)) anyNeed = true
      }
      activeLen = write
      active[activeLen++] = q
    }
  }
  if (!anyNeed) return false

  emitSegWrite = 0
  emitTolSq16 = tolSq16
  for (let q = 0; q < totalQuads; q++) {
    if (qNeed[q]) emitQuadSegments(data, q)
  }
  const totalSegs = emitSegWrite
  if (totalSegs < 2) return false
  let segAx = poolSegAx,
    segAy = poolSegAy,
    segBx = poolSegBx,
    segBy = poolSegBy,
    segMinX = poolSegMinX,
    segMaxX = poolSegMaxX,
    segMinY = poolSegMinY,
    segMaxY = poolSegMaxY
  const segContour = poolSegContour,
    segQuad = poolSegIndex,
    segQuadLast = poolSegLast,
    segSubIdx = poolSegSubIdx,
    segSubLast = poolSegSubLast,
    order = poolSegOrder,
    active = poolSegActive
  if (count > 4) {
    let left = Infinity,
      right = -Infinity,
      bottom = Infinity,
      top = -Infinity
    for (let c = 0; c < count; c++) {
      if (ends[c]! <= starts[c]!) continue
      const off = starts[c]! * 6,
        px = data[off]!,
        py = data[off + 1]!
      if (px < left) left = px
      if (px > right) right = px
      if (py < bottom) bottom = py
      if (py > top) top = py
    }
    if (right - left > 2 * (top - bottom)) {
      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity,
        spanX = 0,
        spanY = 0
      for (let k = 0; k < totalSegs; k++) {
        const lowX = segMinX[k]!,
          highX = segMaxX[k]!,
          lowY = segMinY[k]!,
          highY = segMaxY[k]!
        if (lowX < minX) minX = lowX
        if (highX > maxX) maxX = highX
        if (lowY < minY) minY = lowY
        if (highY > maxY) maxY = highY
        spanX += highX - lowX
        spanY += highY - lowY
      }
      if (2 * spanX * (maxY - minY) < spanY * (maxX - minX)) {
        const tmpA = segAx,
          tmpB = segBx,
          tmpMin = segMinX,
          tmpMax = segMaxX
        segAx = segAy
        segAy = tmpA
        segBx = segBy
        segBy = tmpB
        segMinX = segMinY
        segMinY = tmpMin
        segMaxX = segMaxY
        segMaxY = tmpMax
      }
    }
  }
  sortSegOrder(order, segMinY, 0, totalSegs - 1)
  let activeLen = 0
  for (let k = 0; k < totalSegs; k++) {
    const s = order[k]!,
      sMinY = segMinY[s]!,
      sMinX = segMinX[s]!,
      sMaxX = segMaxX[s]!,
      sContour = segContour[s]!,
      sQuad = segQuad[s]!,
      sQuadLast = segQuadLast[s]!,
      sSub = segSubIdx[s]!,
      sSubLast = segSubLast[s]!,
      sax = segAx[s]!,
      say = segAy[s]!,
      sbx = segBx[s]!,
      sby = segBy[s]!,
      sdx = sbx - sax,
      sdy = sby - say
    let write = 0
    for (let m = 0; m < activeLen; m++) {
      const t = active[m]!
      if (segMaxY[t]! < sMinY) continue
      active[write++] = t
      if (sMaxX < segMinX[t]! || segMaxX[t]! < sMinX) continue
      if (sContour === segContour[t]!) {
        const tQuad = segQuad[t]!,
          tSub = segSubIdx[t]!
        if (sQuad === tQuad) {
          const diff = Math.abs(sSub - tSub)
          if (diff === 1 || (sQuadLast === 0 && diff === sSubLast)) continue
        } else if (
          (sSub === sSubLast &&
            tSub === 0 &&
            (tQuad === sQuad + 1 || (sQuad === sQuadLast && tQuad === 0))) ||
          (sSub === 0 &&
            tSub === segSubLast[t]! &&
            (sQuad === tQuad + 1 || (tQuad === sQuadLast && sQuad === 0)))
        ) {
          continue
        }
      }
      const tax = segAx[t]!,
        tay = segAy[t]!,
        tbx = segBx[t]!,
        tby = segBy[t]!,
        tdx = tbx - tax,
        tdy = tby - tay,
        a = sdx * (tay - say) - sdy * (tax - sax),
        b = sdx * (tby - say) - sdy * (tbx - sax),
        c = tdx * (say - tay) - tdy * (sax - tax),
        d = tdx * (sby - tay) - tdy * (sbx - tax)
      if (a * b <= 0 && c * d <= 0) return true
    }
    activeLen = write
    active[activeLen++] = s
  }
  return false
}

let firstSegX = 0,
  firstSegY = 0

function firstSubSegEnd(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  tolSq16: number,
): void {
  for (let depth = 0; depth < 16; depth++) {
    const dx = x0 - 2 * x1 + x2,
      dy = y0 - 2 * y1 + y2
    if (dx * dx + dy * dy <= tolSq16) break
    const ax = (x0 + x1) * 0.5,
      ay = (y0 + y1) * 0.5,
      bx = (x1 + x2) * 0.5,
      by = (y1 + y2) * 0.5
    x2 = (ax + bx) * 0.5
    y2 = (ay + by) * 0.5
    x1 = ax
    y1 = ay
  }
  firstSegX = x2
  firstSegY = y2
}

let windPrevX = 0,
  windPrevY = 0,
  windPx = 0,
  windPy = 0,
  windTolSq16 = 0,
  windCount = 0

function windStep(bx: number, by: number): void {
  const ax = windPrevX,
    ay = windPrevY,
    px = windPx,
    py = windPy
  if (ay <= py) {
    if (by > py && (bx - ax) * (py - ay) - (px - ax) * (by - ay) > 0) windCount++
  } else if (by <= py && (bx - ax) * (py - ay) - (px - ax) * (by - ay) < 0) {
    windCount--
  }
  windPrevX = bx
  windPrevY = by
}

function windSubdiv(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  depth: number,
): void {
  const dx = x0 - 2 * x1 + x2,
    dy = y0 - 2 * y1 + y2
  if (depth >= 16 || dx * dx + dy * dy <= windTolSq16) {
    windStep(x2, y2)
    return
  }
  const ax = (x0 + x1) * 0.5,
    ay = (y0 + y1) * 0.5,
    bx = (x1 + x2) * 0.5,
    by = (y1 + y2) * 0.5,
    x = (ax + bx) * 0.5,
    y = (ay + by) * 0.5
  windSubdiv(x0, y0, ax, ay, x, y, depth + 1)
  windSubdiv(x, y, bx, by, x2, y2, depth + 1)
}

function windingAtFlatQuads(
  data: Float32Array | Float64Array,
  startQuad: number,
  endQuad: number,
  px: number,
  py: number,
  tolSq16: number,
): number {
  windCount = 0
  windPx = px
  windPy = py
  windTolSq16 = tolSq16
  for (let q = startQuad; q < endQuad; q++) {
    const off = q * 6
    const x0 = data[off]!,
      y0 = data[off + 1]!,
      x1 = data[off + 2]!,
      y1 = data[off + 3]!,
      x2 = data[off + 4]!,
      y2 = data[off + 5]!
    const minY = y0 < y1 ? (y0 < y2 ? y0 : y2) : y1 < y2 ? y1 : y2
    if (minY > py) continue
    const maxY = y0 > y1 ? (y0 > y2 ? y0 : y2) : y1 > y2 ? y1 : y2
    if (maxY <= py) continue
    const maxX = x0 > x1 ? (x0 > x2 ? x0 : x2) : x1 > x2 ? x1 : x2
    if (maxX <= px) continue
    const minX = x0 < x1 ? (x0 < x2 ? x0 : x2) : x1 < x2 ? x1 : x2
    if (minX > px) {
      if (y0 <= py) {
        if (y2 > py) windCount++
      } else if (y2 <= py) {
        windCount--
      }
      continue
    }
    windPrevX = x0
    windPrevY = y0
    windSubdiv(x0, y0, x1, y1, x2, y2, 0)
  }
  return windCount
}

function contourAreaFlat(
  data: Float32Array | Float64Array,
  startQuad: number,
  endQuad: number,
): number {
  if (endQuad <= startQuad) return 0
  let area6 = 0
  const startOff = startQuad * 6,
    endOff = endQuad * 6
  for (let off = startOff; off < endOff; off += 6) {
    const x0 = data[off]!,
      y0 = data[off + 1]!,
      x1 = data[off + 2]!,
      y1 = data[off + 3]!,
      x2 = data[off + 4]!,
      y2 = data[off + 5]!
    area6 += x0 * (2 * y1 + y2) + 2 * x1 * (y2 - y0) - x2 * (y0 + 2 * y1)
  }
  return area6 / 6
}

export interface FlatCanonicalResult {
  readonly keep: Int8Array
  readonly outContourCount: number
  readonly outQuadCount: number
  readonly dropped: number
  readonly intersects: boolean
}

export function canonicalizeFlatContours(
  data: Float32Array | Float64Array,
  starts: Int32Array,
  ends: Int32Array,
  count: number,
  rule: 'evenodd' | 'nonzero',
  tolerance: number,
  check = true,
): FlatCanonicalResult {
  if (count === 0)
    return { keep: poolKeep, outContourCount: 0, outQuadCount: 0, dropped: 0, intersects: false }
  ensureContourPools(count)
  const keep = poolKeep
  if (count === 1 && !check) {
    const start = starts[0]!,
      end = ends[0]!,
      area = contourAreaFlat(data, start, end)
    if (Math.abs(area) < 1e-12) {
      keep[0] = 0
      return { keep, outContourCount: 0, outQuadCount: 0, dropped: 1, intersects: false }
    }
    keep[0] = area > 0 ? 1 : -1
    return {
      keep,
      outContourCount: 1,
      outQuadCount: end - start,
      dropped: 0,
      intersects: false,
    }
  }
  const tolSq16 = 16 * tolerance * tolerance
  const areas = poolAreas,
    absAreas = poolAbsAreas,
    cMinX = poolMinX,
    cMinY = poolMinY,
    cMaxX = poolMaxX,
    cMaxY = poolMaxY
  let totalQuads = 0
  for (let i = 0; i < count; i++) totalQuads += Math.max(0, ends[i]! - starts[i]!)
  if (check && totalQuads > 0) ensureQuadPools(totalQuads)
  const qMinX = poolQuadMinX,
    qMaxX = poolQuadMaxX,
    qMinY = poolQuadMinY,
    qMaxY = poolQuadMaxY,
    qOffset = poolQuadOffset,
    qContour = poolQuadContour,
    qLocal = poolQuadLocal,
    qLast = poolQuadLast,
    qMono = poolQuadMono,
    qNeed = poolQuadNeed,
    qOrder = poolQuadOrder
  let qIdx = 0
  let initialNeed = false
  for (let i = 0; i < count; i++) {
    const start = starts[i]!,
      end = ends[i]!,
      cLen = end - start
    if (cLen <= 0) {
      areas[i] = 0
      absAreas[i] = 0
      cMinX[i] = cMinY[i] = Infinity
      cMaxX[i] = cMaxY[i] = -Infinity
      continue
    }
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity,
      area6 = 0
    const localLast = cLen - 1
    for (let k = 0; k < cLen; k++) {
      const off = (start + k) * 6
      const x0 = data[off]!,
        y0 = data[off + 1]!,
        x1 = data[off + 2]!,
        y1 = data[off + 3]!,
        x2 = data[off + 4]!,
        y2 = data[off + 5]!
      area6 += x0 * (2 * y1 + y2) + 2 * x1 * (y2 - y0) - x2 * (y0 + 2 * y1)
      if (x0 < minX) minX = x0
      if (x1 < minX) minX = x1
      if (x2 < minX) minX = x2
      if (x0 > maxX) maxX = x0
      if (x1 > maxX) maxX = x1
      if (x2 > maxX) maxX = x2
      if (y0 < minY) minY = y0
      if (y1 < minY) minY = y1
      if (y2 < minY) minY = y2
      if (y0 > maxY) maxY = y0
      if (y1 > maxY) maxY = y1
      if (y2 > maxY) maxY = y2
      if (check) {
        const dx = x0 - 2 * x1 + x2,
          dy = y0 - 2 * y1 + y2
        if (dx * dx + dy * dy <= tolSq16) {
          qMinX[qIdx] = x0 < x2 ? x0 : x2
          qMaxX[qIdx] = x0 > x2 ? x0 : x2
          qMinY[qIdx] = y0 < y2 ? y0 : y2
          qMaxY[qIdx] = y0 > y2 ? y0 : y2
          qMono[qIdx] = 4 | (x0 !== x2 ? 1 : 0) | (y0 !== y2 ? 2 : 0)
          qNeed[qIdx] = 0
        } else {
          qMinX[qIdx] = x0 < x1 ? (x0 < x2 ? x0 : x2) : x1 < x2 ? x1 : x2
          qMaxX[qIdx] = x0 > x1 ? (x0 > x2 ? x0 : x2) : x1 > x2 ? x1 : x2
          qMinY[qIdx] = y0 < y1 ? (y0 < y2 ? y0 : y2) : y1 < y2 ? y1 : y2
          qMaxY[qIdx] = y0 > y1 ? (y0 > y2 ? y0 : y2) : y1 > y2 ? y1 : y2
          const monoX = (x0 < x1 && x1 < x2) || (x0 > x1 && x1 > x2) ? 1 : 0
          const monoY = (y0 < y1 && y1 < y2) || (y0 > y1 && y1 > y2) ? 2 : 0
          const mono = monoX | monoY
          qMono[qIdx] = mono
          if (mono === 0) {
            qNeed[qIdx] = 1
            initialNeed = true
          } else {
            qNeed[qIdx] = 0
          }
        }
        qOffset[qIdx] = off
        qContour[qIdx] = i
        qLocal[qIdx] = k
        qLast[qIdx] = localLast
        qOrder[qIdx] = qIdx
        qIdx++
      }
    }
    const area = area6 / 6
    areas[i] = area
    absAreas[i] = Math.abs(area)
    cMinX[i] = minX
    cMinY[i] = minY
    cMaxX[i] = maxX
    cMaxY[i] = maxY
  }
  const intersects =
    check && quadContoursIntersectFlat(data, starts, ends, count, totalQuads, tolSq16, initialNeed)
  if (intersects) {
    let outContours = 0,
      outQuads = 0
    for (let i = 0; i < count; i++) {
      const len = ends[i]! - starts[i]!
      keep[i] = 1
      outContours++
      outQuads += len
    }
    return {
      keep,
      outContourCount: outContours,
      outQuadCount: outQuads,
      dropped: 0,
      intersects: true,
    }
  }
  const evenodd = rule === 'evenodd'
  let outContourCount = 0,
    outQuadCount = 0
  for (let i = 0; i < count; i++) {
    const area = areas[i]!,
      absArea = absAreas[i]!
    if (absArea < 1e-12) {
      keep[i] = 0
      continue
    }
    let outside = 0
    if (count > 1) {
      const iMinX = cMinX[i]!,
        iMaxX = cMaxX[i]!,
        iMinY = cMinY[i]!,
        iMaxY = cMaxY[i]!
      let seedReady = false,
        sx = 0,
        sy = 0
      for (let j = 0; j < count; j++) {
        if (
          j === i ||
          absAreas[j]! <= absArea ||
          cMaxX[j]! < iMinX ||
          cMinX[j]! > iMaxX ||
          cMaxY[j]! < iMinY ||
          cMinY[j]! > iMaxY
        )
          continue
        if (!seedReady) {
          const off = starts[i]! * 6
          const x0 = data[off]!,
            y0 = data[off + 1]!
          firstSubSegEnd(
            x0,
            y0,
            data[off + 2]!,
            data[off + 3]!,
            data[off + 4]!,
            data[off + 5]!,
            tolSq16,
          )
          sx = (x0 + firstSegX) * 0.5
          sy = (y0 + firstSegY) * 0.5
          seedReady = true
        }
        if (
          sx >= cMinX[j]! &&
          sx <= cMaxX[j]! &&
          sy >= cMinY[j]! &&
          sy <= cMaxY[j]! &&
          windingAtFlatQuads(data, starts[j]!, ends[j]!, sx, sy, tolSq16) !== 0
        ) {
          outside += Math.sign(areas[j]!)
        }
      }
    }
    const signArea = Math.sign(area)
    const after = outside + signArea
    const filledAfter = evenodd ? (Math.abs(after) % 2 === 1 ? 1 : 0) : after !== 0 ? 1 : 0
    const filledBefore = evenodd ? (Math.abs(outside) % 2 === 1 ? 1 : 0) : outside !== 0 ? 1 : 0
    const orientation = filledAfter - filledBefore
    if (!orientation) {
      keep[i] = 0
      continue
    }
    keep[i] = signArea === orientation ? 1 : -1
    outContourCount++
    outQuadCount += ends[i]! - starts[i]!
  }
  return {
    keep,
    outContourCount,
    outQuadCount,
    dropped: count - outContourCount,
    intersects: false,
  }
}

function reverseContour(contour: readonly WindfoilQuadratic[]): WindfoilQuadratic[] {
  const len = contour.length,
    rev = new Array<WindfoilQuadratic>(len)
  for (let k = 0; k < len; k++) {
    const q = contour[len - 1 - k]!
    rev[k] = [q[4], q[5], q[2], q[3], q[0], q[1]]
  }
  return rev
}

export function canonicalizeWinding(
  contours: readonly (readonly WindfoilQuadratic[])[],
  rule: 'evenodd' | 'nonzero',
  tolerance: number,
  check = true,
): { contours: WindfoilQuadratic[][]; dropped: number; intersects: boolean } {
  const count = contours.length
  if (count === 0) return { contours: [], dropped: 0, intersects: false }
  let totalQuads = 0
  for (let i = 0; i < count; i++) totalQuads += contours[i]!.length
  if (poolInStarts.length < count) {
    const cap = Math.max(poolInStarts.length * 2, count)
    poolInStarts = new Int32Array(cap)
    poolInEnds = new Int32Array(cap)
  }
  if (poolIn64.length < totalQuads * 6) {
    poolIn64 = new Float64Array(Math.max(poolIn64.length * 2, totalQuads * 6))
  }
  const starts = poolInStarts,
    ends = poolInEnds,
    in64 = poolIn64
  let qWrite = 0
  for (let i = 0; i < count; i++) {
    const contour = contours[i]!,
      cLen = contour.length
    starts[i] = qWrite
    for (let k = 0; k < cLen; k++) {
      const q = contour[k]!,
        off = qWrite * 6
      in64[off] = q[0]
      in64[off + 1] = q[1]
      in64[off + 2] = q[2]
      in64[off + 3] = q[3]
      in64[off + 4] = q[4]
      in64[off + 5] = q[5]
      qWrite++
    }
    ends[i] = qWrite
  }
  const res = canonicalizeFlatContours(in64, starts, ends, count, rule, tolerance, check)
  if (res.intersects) return { contours: contours.map((c) => [...c]), dropped: 0, intersects: true }
  const output: WindfoilQuadratic[][] = []
  for (let i = 0; i < count; i++) {
    const k = res.keep[i]!
    if (!k) continue
    const contour = contours[i]!
    output.push(k > 0 ? [...contour] : reverseContour(contour))
  }
  return { contours: output, dropped: res.dropped, intersects: false }
}
