import { Node, type StorageBufferNode } from 'three/webgpu'
import {
  Break,
  Continue,
  Fn,
  If,
  Loop,
  abs,
  bitcast,
  cameraProjectionMatrix,
  clamp,
  dFdx,
  dFdy,
  float,
  floor,
  length,
  max,
  min,
  modelViewMatrix,
  uint,
  vec2,
  vec4,
  viewportSize,
  wgslFn,
} from 'three/tsl'

import type { GlyphVertexExtension } from '../text/GlyphTextMaterial.js'
import { windfoilKernelSkirt, type WindfoilDilation } from './skirt.js'
import type { WindfoilStorage } from './WindfoilMaterial.js'

export { windfoilKernelSkirt, type WindfoilDilation }

export interface WindfoilVertexClip {
  readonly clip0: Node<'vec4'>
  readonly colX: Node<'vec4'>
  readonly colY: Node<'vec4'>
  readonly offset: Node<'vec2'>
}

const vertexSkirt = wgslFn<{
  colX: Node<'vec4'>
  colY: Node<'vec4'>
  clip: Node<'vec4'>
  viewport: Node<'vec2'>
  quad: Node<'vec2'>
  skirt: Node<'float'>
}>(
  'fn windfoil_vertex_skirt(colX: vec4f, colY: vec4f, clip: vec4f, viewport: vec2f, quad: vec2f, skirt: f32) -> vec2f {' +
    'let safeW = max(clip.w, 1e-6);' +
    'let sx = (colX.xy * safeW - clip.xy * colX.w) * viewport;' +
    'let sy = (colY.xy * safeW - clip.xy * colY.w) * viewport;' +
    'let absDet = max(abs(fma(sx.x, sy.y, -sx.y * sy.x)), 1e-20);' +
    'let u = fma(quad, vec2f(2.0), vec2f(-1.0)) * vec2f(length(sy), length(sx)) * (skirt * 2.0 * safeW * safeW);' +
    'let mult = max(clip.w, 0.0) / max(fma(-u.x, colX.w, fma(-u.y, colY.w, absDet * clip.w)), absDet * safeW * 0.0625);' +
    'return u * mult;}',
)

const vertexDilated = wgslFn<{
  colX: Node<'vec4'>
  colY: Node<'vec4'>
  clip: Node<'vec4'>
  viewport: Node<'vec2'>
  quad: Node<'vec2'>
  skirt: Node<'float'>
  em: Node<'float'>
  law: Node<'vec3'>
}>(
  'fn windfoil_vertex_dilated(colX: vec4f, colY: vec4f, clip: vec4f, viewport: vec2f, quad: vec2f, skirt: f32, em: f32, law: vec3f) -> vec3f {' +
    'let safeW = max(clip.w, 1e-6);' +
    'let sx = (colX.xy * safeW - clip.xy * colX.w) * viewport;' +
    'let sy = (colY.xy * safeW - clip.xy * colY.w) * viewport;' +
    'let det = fma(sx.x, sy.y, -sx.y * sy.x);' +
    'let absDet = max(abs(det), 1e-20);' +
    'let twoW2 = 2.0 * safeW * safeW;' +
    'let len = vec2f(length(sy), length(sx));' +
    'let emPixels = (em * absDet) / max(twoW2 * max(len.x, len.y), 1e-20);' +
    'let signed = select(-1.0, min(emPixels * law.x, law.y), emPixels <= law.z - 0.5);' +
    'let amount = max(signed, 0.0);' +
    'let signedAmount = select(-amount, amount, det >= 0.0);' +
    'let u = (fma(quad, vec2f(2.0), vec2f(-1.0)) * len * (skirt + amount) + vec2f(-sy.x, sx.x) * signedAmount) * twoW2;' +
    'let mult = max(clip.w, 0.0) / max(fma(-u.x, colX.w, fma(-u.y, colY.w, absDet * clip.w)), absDet * safeW * 0.0625);' +
    'return vec3f(u * mult, signed);}',
)

const selectQ2 = wgslFn<{
  q2Pair: Node<'vec4'>
  idx: Node<'uint'>
}>(
  'fn windfoil_select_q2(q2Pair: vec4f, idx: u32) -> vec2f {return select(q2Pair.xy, q2Pair.zw, (idx & 1u) != 0u);}',
)

const integrateLinear = wgslFn<{
  q1: Node<'vec2'>
  q3: Node<'vec2'>
  lo: Node<'float'>
  hi: Node<'float'>
  hx: Node<'float'>
}>(`
fn windfoil_integrate_linear(q1: vec2f, q3: vec2f, lo: f32, hi: f32, hx: f32) -> f32 {
  let d = q3 - q1;
  let y_rising = d.y >= 0.0;
  let x_rising = d.x >= 0.0;
  let V = vec4f(
    select(vec2f(hi, lo), vec2f(lo, hi), y_rising),
    select(vec2f(hx, -hx), vec2f(-hx, hx), x_rising)
  );
  let T = saturate((V - q1.yyxx) / d.yyxx);
  if (T.y <= T.x) { return 0.0; }
  let tc = clamp(T.zw, T.xx, T.yy);
  let t1 = tc.x;
  let t2 = max(tc.y, t1);
  let dt = t2 - t1;
  let x_mid = fma(d.x, 0.5 * (t1 + t2), q1.x + hx);
  var acc = dt * x_mid * d.y;
  let tq = select(t1, t2, x_rising);
  let yq = select(select(fma(d.y, tq, q1.y), V.y, tq >= T.y), V.x, tq <= T.x);
  return fma(select(yq - V.x, V.y - yq, x_rising), hx * 2.0, acc);
}
`)

/*
 * Adapted from texel-org/windfoil's Apache-2.0 reference implementation,
 * src/windfoil.wgsl (Matt DesLauriers, 2026). The CPU prepass guarantees that
 * each quadratic passed here is monotone in x and y, and the caller mirrors x so
 * that the walk always runs toward -x. This closed form computes the piece's
 * contribution to the pixel's winding integral: one vec4 root solve gives the
 * parameters where the piece meets the row window and the pixel's two sides.
 * `lo` and `hi` are the window already cut to the piece's own extent, so the
 * piece is at `lo` and `hi` exactly at the first two of those parameters.
 */
const integratePiece = wgslFn<{
  q1: Node<'vec2'>
  q2: Node<'vec2'>
  q3: Node<'vec2'>
  lo: Node<'float'>
  hi: Node<'float'>
  hx: Node<'float'>
}>(`
fn windfoil_integrate_piece(q1: vec2f, q2: vec2f, q3: vec2f, lo: f32, hi: f32, hx: f32) -> f32 {
  let b1 = q2 - q1;
  let a2 = (q3 - q2) - b1;
  let y_rising = q3.y >= q1.y;
  let x_rising = q3.x >= q1.x;
  let A2 = a2.yyxx;
  let B1 = b1.yyxx;
  let V = vec4f(
    select(vec2f(hi, lo), vec2f(lo, hi), y_rising),
    select(vec2f(hx, -hx), vec2f(-hx, hx), x_rising)
  );
  let R = vec2<bool>(y_rising, x_rising).xxyy;
  let C = q1.yyxx - V;
  let sat0 = select(C <= vec4f(0.0), C >= vec4f(0.0), R);
  let sat1 = select(q3.yyxx >= V, q3.yyxx <= V, R);
  let sq = sqrt(max(fma(-A2, C, B1 * B1), vec4f(0.0)));
  let den = B1 + select(-sq, sq, R);
  let raw = saturate(select(vec4f(0.0), -C / den, den != vec4f(0.0)));
  let T = select(select(raw, vec4f(1.0), sat1), vec4f(0.0), sat0);
  if (T.y <= T.x) { return 0.0; }
  let tc = clamp(T.zw, T.xx, T.yy);
  let t1 = tc.x;
  let t2 = max(tc.y, t1);
  var acc = 0.0;
  let dt = t2 - t1;
  if (dt > 0.0) {
    let tm = 0.5 * (t1 + t2);
    let hmid = fma(a2, vec2f(tm), b1);
    let x_mid = fma(hmid.x + b1.x, tm, q1.x + hx);
    acc = dt * fma(x_mid, hmid.y, (dt * dt * (1.0 / 12.0)) * fma(a2.x, hmid.y, 2.0 * a2.y * hmid.x));
  }
  // The stretch right of the pixel spans its full width, times its rise: from the window's
  // start to the crossing of the pixel's right side on a piece moving right, from that crossing
  // to the window's end on one moving left. A crossing outside the window is the window's own
  // bound there, taken as given: a piece that only passes beside the pixel then adds exactly
  // what the full-width shortcut would, and one on the far side exactly nothing. The difference
  // of two roots loses that under magnification, where it is a few units in their last place.
  let tq = select(t1, t2, x_rising);
  let yq = select(select(fma(fma(a2.y, tq, 2.0 * b1.y), tq, q1.y), V.y, tq >= T.y), V.x, tq <= T.x);
  acc = fma(select(yq - V.x, V.y - yq, x_rising), hx, acc);
  return acc + acc;
}
`)

// Reciprocal and direct heights round independently. Include a neighbour only
// if the selected windows miss part of the pixel, matching their shared edges.
const bandRange = wgslFn<{
  origin: Node<'float'>
  halfY: Node<'float'>
  height: Node<'float'>
  inverseHeight: Node<'float'>
  count: Node<'uint'>
}>(`
fn windfoil_band_range(origin: f32, halfY: f32, height: f32, inverseHeight: f32, count: u32) -> vec2u {
  let limit = f32(count) - 1.0;
  var first = u32(clamp(floor((-origin - halfY) * inverseHeight), 0.0, limit));
  var last = u32(clamp(floor((-origin + halfY) * inverseHeight), 0.0, limit));
  first -= select(0u, 1u, first > 0u && origin + f32(first) * height > -halfY);
  last += select(0u, 1u, last + 1u < count && origin + f32(last + 1u) * height < halfY);
  return vec2u(first, last);
}
`)

const bandWindow = wgslFn<{
  origin: Node<'float'>
  halfY: Node<'float'>
  height: Node<'float'>
  count: Node<'uint'>
  band: Node<'uint'>
}>(`
fn windfoil_band_window(origin: f32, halfY: f32, height: f32, count: u32, band: u32) -> vec2f {
  if (count <= 1u) { return vec2f(-halfY, halfY); }
  return vec2f(
    max(-halfY, origin + f32(band) * height),
    min(halfY, origin + f32(band + 1u) * height)
  );
}
`)

const ROW_STRIDE = 6

export function windfoilVertexExtension(
  bounds: Node<'vec4'>,
  glyphPosition: Node<'vec2'>,
  dilation?: WindfoilDilation,
  onClip?: (clip: WindfoilVertexClip) => void,
): GlyphVertexExtension {
  const mv = modelViewMatrix as unknown as Node<'mat4'> & { element(i: number): Node<'vec4'> }
  return (quad, rect, position, depth, motionScale) => {
    const colX = cameraProjectionMatrix.mul(mv.element(0)).toConst()
    const colY = cameraProjectionMatrix.mul(mv.element(1)).toConst()
    const clip0 = colX
      .mul(position.x)
      .add(colY.mul(position.y))
      .add(cameraProjectionMatrix.mul(mv.element(2).mul(depth).add(mv.element(3))))
      .toConst()
    const boundsSize = bounds.zw.sub(bounds.xy)
    const rectSize = rect.zw.sub(rect.xy).max(vec2(1e-6))
    const localSize =
      (motionScale as { value?: unknown }).value === 1
        ? rectSize
        : rectSize.mul(max(motionScale, 1e-4))
    let local: Node<'vec2'>
    if (dilation) {
      const out = (
        vertexDilated({
          colX,
          colY,
          clip: clip0,
          viewport: viewportSize,
          quad,
          skirt: windfoilKernelSkirt(),
          em: dilation.em,
          law: dilation.law,
        }) as unknown as Node<'vec3'>
      ).toConst()
      dilation.amount.assign(out.z)
      local = out.xy.toConst()
    } else {
      local = (
        vertexSkirt({
          colX,
          colY,
          clip: clip0,
          viewport: viewportSize,
          quad,
          skirt: windfoilKernelSkirt(),
        }) as unknown as Node<'vec2'>
      ).toConst()
    }
    onClip?.({ clip0, colX, colY, offset: local })
    glyphPosition.assign(bounds.xy.add(boundsSize.mul(quad.add(local.div(localSize)))))
    return position.add(local)
  }
}

type AssignableNode<T extends string> = Node<T> & {
  toVar(name?: string): Node<T> & { setAssignable(value: boolean): Node<T> }
}

export function createWindfoilCoverage(storage: WindfoilStorage) {
  const { curves, rows } = storage
  const isVec2 =
    (curves as { readonly bufferType?: string; readonly nodeType?: string }).bufferType ===
      'vec2' || (curves as { readonly nodeType?: string }).nodeType === 'vec2'
  const vec2Curves = isVec2 ? (curves as StorageBufferNode<'vec2'>) : null
  const vec4Curves = isVec2 ? null : (curves as StorageBufferNode<'vec4'>)
  const localVar = <T extends string>(node: Node<T>, name?: string): Node<T> =>
    (node as AssignableNode<T>).toVar(name).setAssignable(true)
  const overlap = Fn<[Node<'float'>, Node<'float'>, Node<'float'>, Node<'float'>], Node<'float'>>(
    ([a0, a1, b0, b1]) => max(min(a1, b1).sub(max(a0, b0)), 0),
  )

  // Left of a row's split, fewer pieces start before the pixel than end after it: the row's
  // second copy, by ascending x-minimum, is walked toward the right edge instead. Mirroring x
  // by `direction` turns that walk into the first one, by descending x-maximum toward the left
  // edge. Every closed contour rises and falls by the same amount inside a row window, so both
  // sums are equal and each walk can stop at the first piece wholly on its far side. Pieces on
  // the near side cost one full-width span.
  const integrateFace = Fn<
    [Node<'vec4'>, Node<'float'>, Node<'vec2'>, Node<'vec2'>],
    Node<'float'>
  >(([header, y0, center, size]) => {
    const rowBase = uint(header.x).toConst()
    const count = uint(header.y).toConst()
    const halfX = size.x.mul(0.5).toConst()
    const halfY = size.y.mul(0.5).toConst()
    const relativeOrigin = y0.sub(center.y).toConst()
    const ulp16 = max(abs(center.x), abs(center.y)).mul(1.92e-6).toConst()
    const range = (
      bandRange({
        origin: relativeOrigin,
        halfY,
        height: header.z,
        inverseHeight: header.w,
        count,
      }) as Node<'uvec2'>
    ).toConst()
    const accumulated = localVar(float(0), 'windfoilFaceIntegral')
    Loop({ start: range.x, end: range.y, type: 'uint', condition: '<=' }, ({ i }) => {
      const win = (
        bandWindow({
          origin: relativeOrigin,
          halfY,
          height: header.z,
          count,
          band: i,
        }) as Node<'vec2'>
      ).toConst()
      const windowLow = win.x
      const windowHigh = win.y
      If(windowHigh.lessThanEqual(windowLow), () => {
        Continue()
      })
      const row = rowBase.add(i).mul(ROW_STRIDE).toConst()
      const rawCount = uint(rows.element(row.add(1))).toConst()
      const pieceCount = (vec2Curves ? rawCount : rawCount.bitAnd(uint(0x7fffffff))).toConst()
      const allLinear = vec2Curves
        ? null
        : rawCount.bitAnd(uint(0x80000000)).notEqual(uint(0)).toConst()
      const split = (
        bitcast(rows.element(row.add(5)), 'float') as unknown as Node<'float'>
      ).toConst()
      const leftward = center.x.lessThan(split).toConst()
      const leftF = float(leftward).toConst()
      const listStart = (
        vec2Curves
          ? uint(rows.element(row)).add(uint(leftward).mul(pieceCount)).mul(uint(3))
          : uint(rows.element(row)).add(
              uint(leftward).mul(
                pieceCount.add(
                  allLinear!.select(uint(0), pieceCount.add(uint(1)).shiftRight(uint(1))),
                ),
              ),
            )
      ).toConst()
      const q2Base = (
        vec2Curves ? listStart.add(pieceCount.shiftLeft(uint(1))) : listStart.add(pieceCount)
      ).toConst()
      const direction = float(1).sub(leftF.mul(2)).toConst()
      const bandAcc = localVar(float(0))
      Loop({ start: uint(0), end: pieceCount, type: 'uint' }, ({ i: k }) => {
        let q1: Node<'vec2'>
        let q3: Node<'vec2'>
        if (vec2Curves) {
          const base = listStart.add(k.shiftLeft(uint(1))).toConst()
          q1 = vec2(vec2Curves.element(base)).sub(center).toConst()
          q3 = vec2(vec2Curves.element(base.add(uint(1))))
            .sub(center)
            .toConst()
        } else {
          const curve = vec4(vec4Curves!.element(listStart.add(k))).toConst()
          q1 = curve.xy.sub(center).toConst()
          q3 = curve.zw.sub(center).toConst()
        }
        const sx1 = q1.x.mul(direction).toConst()
        const sx3 = q3.x.mul(direction).toConst()
        If(max(sx1, sx3).lessThanEqual(halfX.negate()), () => {
          Break()
        })
        const yMinimum = min(q1.y, q3.y).toConst()
        const yMaximum = max(q1.y, q3.y).toConst()
        const low = max(windowLow, yMinimum).toConst()
        const high = min(windowHigh, yMaximum).toConst()
        const spanY = high.sub(low).toConst()
        If(spanY.lessThanEqual(0), () => {
          Continue()
        })
        If(min(sx1, sx3).greaterThanEqual(halfX), () => {
          const rise = spanY.mul(float(q3.y.greaterThanEqual(q1.y)).mul(2).sub(1))
          bandAcc.addAssign(size.x.mul(rise))
          Continue()
        })
        If(abs(sx3.sub(sx1)).add(yMaximum.sub(yMinimum)).lessThanEqual(ulp16), () => {
          const rise = spanY.mul(float(q3.y.greaterThanEqual(q1.y)).mul(2).sub(1))
          bandAcc.addAssign(
            clamp(sx1.add(sx3).mul(0.5), halfX.negate(), halfX).add(halfX).mul(rise),
          )
          Continue()
        })
        if (allLinear) {
          If(allLinear, () => {
            bandAcc.addAssign(
              integrateLinear({
                q1: vec2(sx1, q1.y),
                q3: vec2(sx3, q3.y),
                lo: low,
                hi: high,
                hx: halfX,
              }) as Node<'float'>,
            )
          }).Else(() => {
            const q2Pair = vec4(vec4Curves!.element(q2Base.add(k.shiftRight(uint(1))))).toConst()
            const q2 = (selectQ2({ q2Pair, idx: k }) as unknown as Node<'vec2'>)
              .sub(center)
              .toConst()
            bandAcc.addAssign(
              integratePiece({
                q1: vec2(sx1, q1.y),
                q2: vec2(q2.x.mul(direction), q2.y),
                q3: vec2(sx3, q3.y),
                lo: low,
                hi: high,
                hx: halfX,
              }) as Node<'float'>,
            )
          })
        } else {
          const q2 = vec2(vec2Curves!.element(q2Base.add(k)))
            .sub(center)
            .toConst()
          bandAcc.addAssign(
            integratePiece({
              q1: vec2(sx1, q1.y),
              q2: vec2(q2.x.mul(direction), q2.y),
              q3: vec2(sx3, q3.y),
              lo: low,
              hi: high,
              hx: halfX,
            }) as Node<'float'>,
          )
        }
      })
      accumulated.addAssign(direction.mul(bandAcc))
    })
    return accumulated
  })

  const profileFace = Fn<[Node<'vec4'>, Node<'vec4'>, Node<'vec2'>, Node<'vec2'>], Node<'float'>>(
    ([header, box, center, size]) => {
      const half = size.mul(0.5).toConst()
      const pixelLow = center.sub(half).toConst()
      const pixelHigh = center.add(half).toConst()
      const ink = localVar(float(0), 'windfoilProfileIntegral')
      If(min(pixelHigh.x, box.z).greaterThan(max(pixelLow.x, box.x)), () => {
        const rowBase = uint(header.x).toConst()
        const limit = header.y.sub(1).toConst()
        const first = uint(clamp(floor(pixelLow.y.sub(box.y).mul(header.w)), 0, limit)).toConst()
        const last = uint(clamp(floor(pixelHigh.y.sub(box.y).mul(header.w)), 0, limit)).toConst()
        Loop({ start: first, end: last, type: 'uint', condition: '<=' }, ({ i }) => {
          const row = rowBase.add(i).mul(ROW_STRIDE).toConst()
          const edgeLow = box.y.add(float(i).mul(header.z)).toConst()
          const edgeHigh = edgeLow.add(header.z)
          const overlapY = overlap(pixelLow.y, pixelHigh.y, edgeLow, edgeHigh)
          const rowXMin = bitcast(rows.element(row.add(3)), 'float') as unknown as Node<'float'>
          const rowXMax = bitcast(rows.element(row.add(4)), 'float') as unknown as Node<'float'>
          const density = bitcast(rows.element(row.add(2)), 'float') as unknown as Node<'float'>
          const overlapX = overlap(pixelLow.x, pixelHigh.x, rowXMin, rowXMax)
          ink.addAssign(density.mul(overlapY).mul(overlapX))
        })
      })
      return ink
    },
  )

  return { integrateFace, profileFace }
}

export function windfoilPixelBox(
  glyphPosition: Node<'vec2'>,
  dy: Node<'vec2'> = dFdy(glyphPosition),
): Node<'vec2'> {
  const dx = dFdx(glyphPosition)
  return vec2(length(vec2(dx.x, dy.x)), length(vec2(dx.y, dy.y))).max(vec2(1e-9))
}

class LazyFloatNode extends Node {
  static readonly type = 'UltraTextLazyFloatNode'
  readonly #m: () => Node<'float'>
  #b: Node<'float'> | null = null

  constructor(make: () => Node<'float'>) {
    super()
    this.#m = make
  }

  override generateNodeType(): string {
    return 'float'
  }

  override setup(): Node<'float'> {
    return (this.#b ??= this.#m())
  }

  override getChildren(): Node[] {
    return this.#b ? [this.#b] : []
  }
}

/** Defers constructing a float subgraph (e.g. shadow coverage) until a builder actually evaluates it. */
export function lazyFloat(make: () => Node<'float'>): Node<'float'> {
  return new LazyFloatNode(make) as unknown as Node<'float'>
}
