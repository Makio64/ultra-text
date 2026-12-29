import { Node, type NodeBuilder, type StorageBufferNode } from 'three/webgpu'
import { cameraProjectionMatrix, max, modelViewMatrix, vec2, viewportSize, wgslFn } from 'three/tsl'

import { isBatchedGlyphGeometry, type GlyphVertexExtension } from '../text/GlyphTextMaterial.js'
import { PROFILE_MAX_PX, windfoilKernelSkirt, type WindfoilDilation } from './skirt.js'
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

const integrateLinearNode = (
  integrateLinear({} as never) as unknown as { readonly functionNode: Node }
).functionNode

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

const integratePieceNode = (
  integratePiece({} as never) as unknown as { readonly functionNode: Node }
).functionNode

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

/** One value per NodeBuilder build, made on first use and never shared across passes or builders. */
export function perBuilder<T extends object>(
  make: (builder: NodeBuilder) => T,
): (builder: NodeBuilder) => T {
  const values = new WeakMap<NodeBuilder, T>()
  return (builder) => {
    let value = values.get(builder)
    if (!value) values.set(builder, (value = make(builder)))
    return value
  }
}

export class BoundStorageNode extends Node {
  static readonly type = 'UltraWindfoilBoundStorageNode'
  readonly #r: (builder: NodeBuilder) => Node
  readonly #b: readonly StorageBufferNode<'vec4' | 'vec2' | 'uint'>[]
  #c: Node | null = null

  constructor(
    makeTarget: (builder: NodeBuilder) => Node,
    buffers: readonly StorageBufferNode<'vec4' | 'vec2' | 'uint'>[],
    nodeType: string | null = 'float',
  ) {
    super(nodeType)
    this.#r = perBuilder(makeTarget)
    this.#b = buffers
  }

  override setup(builder: NodeBuilder): Node {
    return (this.#c = this.#r(builder))
  }

  override analyze(builder: NodeBuilder, output?: Node | null): void {
    for (const buf of this.#b) buf.build(builder)
    super.analyze(builder, output)
  }

  override generate(builder: NodeBuilder, output?: string | null): string {
    for (const buf of this.#b) buf.build(builder)
    return (this.#r(builder).build(builder, output ?? undefined) as string | undefined) ?? ''
  }

  override getChildren(): Node[] {
    return this.#c ? [...this.#b, this.#c] : [...this.#b]
  }
}

export class WindfoilClipSpaceNode extends Node {
  static readonly type = 'UltraWindfoilClipSpaceNode'

  constructor(
    readonly clipBox: { current?: WindfoilVertexClip },
    readonly fallback: Node,
  ) {
    super('vec4')
  }

  override setup(builder: NodeBuilder): Node {
    const clip = this.clipBox.current
    const mat = builder.material as { isShadowPassMaterial?: boolean; fog?: boolean }
    const geometry = (builder as { geometry?: { hasAttribute(name: string): boolean } | null })
      .geometry
    if (
      clip &&
      !mat.isShadowPassMaterial &&
      !((builder as { fogNode?: Node | null }).fogNode && mat.fog) &&
      !isBatchedGlyphGeometry(geometry)
    ) {
      return clip.clip0.add(clip.colX.mul(clip.offset.x)).add(clip.colY.mul(clip.offset.y))
    }
    return this.fallback
  }
}

const PIXEL_METRICS_TAIL =
  'let lenSq = max(vec2f(fma(dx.x, dx.x, dy.x * dy.x), fma(dx.y, dx.y, dy.y * dy.y)), vec2f(1e-18));' +
  'let inv = inverseSqrt(lenSq);' +
  'return vec4f(lenSq * inv, inv);}'

const pixelMetricsAuto = wgslFn<{ p: Node<'vec2'> }>(
  'fn windfoil_pixel_metrics_auto(p: vec2f) -> vec4f {' +
    'let dx = dpdx(p);let dy = dpdy(p);' +
    PIXEL_METRICS_TAIL,
)

const pixelMetricsFromDy = wgslFn<{ p: Node<'vec2'>; dy: Node<'vec2'> }>(
  'fn windfoil_pixel_metrics(p: vec2f, dy: vec2f) -> vec4f {let dx = dpdx(p);' + PIXEL_METRICS_TAIL,
)

export function windfoilPixelMetrics(glyphPosition: Node<'vec2'>, dy?: Node<'vec2'>): Node<'vec4'> {
  if (!dy) return pixelMetricsAuto({ p: glyphPosition }) as unknown as Node<'vec4'>
  return pixelMetricsFromDy({ p: glyphPosition, dy }) as unknown as Node<'vec4'>
}

export function windfoilPixelBox(glyphPosition: Node<'vec2'>, dy?: Node<'vec2'>): Node<'vec2'> {
  return windfoilPixelMetrics(glyphPosition, dy).xy
}

function buildCoverageKernels(curvesName: string, rowsName: string, isVec2: boolean) {
  const curves = `${curvesName}.value`
  const rows = `${rowsName}.value`

  const loadEndpoints = isVec2
    ? `let base = listStart + (k << 1u);let q1 = ${curves}[base] - center;let q3 = ${curves}[base + 1u] - center;`
    : `let curve = ${curves}[listStart + k];let q1 = curve.xy - center;let q3 = curve.zw - center;`

  const pieceLoop = (solve: string): string =>
    `for (var k = 0u; k < pieceCount; k++) {` +
    loadEndpoints +
    `let sx1 = q1.x * direction;let sx3 = q3.x * direction;` +
    `if (max(sx1, sx3) <= -halfX) { break; }` +
    `let yMinimum = min(q1.y, q3.y);let yMaximum = max(q1.y, q3.y);` +
    `let low = max(windowLow, yMinimum);let high = min(windowHigh, yMaximum);` +
    `let spanY = high - low;` +
    `if (spanY <= 0.0) { continue; }` +
    `if (min(sx1, sx3) >= halfX) {` +
    `let rise = spanY * select(-1.0, 1.0, q3.y >= q1.y);` +
    `bandAcc = fma(size.x, rise, bandAcc);continue;` +
    `}` +
    `if (abs(sx3 - sx1) + (yMaximum - yMinimum) <= ulp16) {` +
    `let rise = spanY * select(-1.0, 1.0, q3.y >= q1.y);` +
    `bandAcc = fma(clamp((sx1 + sx3) * 0.5, -halfX, halfX) + halfX, rise, bandAcc);continue;` +
    `}` +
    `${solve}}`

  const bandBody = isVec2
    ? `let pieceCount = rawCount;` +
      `if (pieceCount == 0u) { continue; }` +
      `let split = bitcast<f32>(${rows}[row + 5u]);` +
      `let leftward = center.x < split;` +
      `let listStart = (${rows}[row] + select(0u, pieceCount, leftward)) * 3u;` +
      `let q2Base = listStart + (pieceCount << 1u);` +
      `let direction = select(1.0, -1.0, leftward);` +
      `var bandAcc = 0.0;` +
      pieceLoop(
        `let q2 = ${curves}[q2Base + k] - center;` +
          `bandAcc += windfoil_integrate_piece(vec2f(sx1, q1.y), vec2f(q2.x * direction, q2.y), vec2f(sx3, q3.y), low, high, halfX);`,
      )
    : `let pieceCount = rawCount & 0x7fffffffu;` +
      `if (pieceCount == 0u) { continue; }` +
      `let rowXMin = bitcast<f32>(${rows}[row + 3u]);` +
      `let rowXMax = bitcast<f32>(${rows}[row + 4u]);` +
      `if (center.x + halfX <= rowXMin || center.x - halfX >= rowXMax) { continue; }` +
      `let allLinear = (rawCount & 0x80000000u) != 0u;` +
      `let split = bitcast<f32>(${rows}[row + 5u]);` +
      `let leftward = center.x < split;` +
      `let listStart = ${rows}[row] + select(0u, pieceCount + select((pieceCount + 1u) >> 1u, 0u, allLinear), leftward);` +
      `let direction = select(1.0, -1.0, leftward);` +
      `var bandAcc = 0.0;` +
      `if (allLinear) {` +
      pieceLoop(
        `bandAcc += windfoil_integrate_linear(vec2f(sx1, q1.y), vec2f(sx3, q3.y), low, high, halfX);`,
      ) +
      `} else {` +
      `let q2Base = listStart + pieceCount;` +
      pieceLoop(
        `let q2Pair = ${curves}[q2Base + (k >> 1u)];` +
          `let q2 = select(q2Pair.xy, q2Pair.zw, (k & 1u) != 0u) - center;` +
          `bandAcc += windfoil_integrate_piece(vec2f(sx1, q1.y), vec2f(q2.x * direction, q2.y), vec2f(sx3, q3.y), low, high, halfX);`,
      ) +
      `}`

  // Left of a row's split, fewer pieces start before the pixel than end after it: the row's
  // second copy, by ascending x-minimum, is walked toward the right edge instead. Mirroring x
  // by `direction` turns that walk into the first one, by descending x-maximum toward the left
  // edge. Every closed contour rises and falls by the same amount inside a row window, so both
  // sums are equal and each walk can stop at the first piece wholly on its far side. Pieces on
  // the near side cost one full-width span.
  // Reciprocal and direct heights round independently. Include a neighbour only
  // if the selected windows miss part of the pixel, matching their shared edges.
  const integrateFace = wgslFn<{
    header: Node<'vec4'>
    y0: Node<'float'>
    center: Node<'vec2'>
    size: Node<'vec2'>
  }>(
    `fn windfoil_integrate_face(header: vec4f, y0: f32, center: vec2f, size: vec2f) -> f32 {` +
      `let rowBase = u32(header.x);let count = u32(header.y);` +
      `if (count == 0u) { return 0.0; }` +
      `let halfX = size.x * 0.5;let halfY = size.y * 0.5;` +
      `let relativeOrigin = y0 - center.y;` +
      `let ulp16 = max(abs(center.x), abs(center.y)) * 1.92e-6;` +
      `let limit = f32(count) - 1.0;` +
      `var first = u32(clamp(floor((-relativeOrigin - halfY) * header.w), 0.0, limit));` +
      `var last = u32(clamp(floor((-relativeOrigin + halfY) * header.w), 0.0, limit));` +
      `first -= select(0u, 1u, first > 0u && fma(f32(first), header.z, relativeOrigin) > -halfY);` +
      `last += select(0u, 1u, last + 1u < count && fma(f32(last + 1u), header.z, relativeOrigin) < halfY);` +
      `var accumulated = 0.0;` +
      `for (var i = first; i <= last; i++) {` +
      `var windowLow = -halfY;var windowHigh = halfY;` +
      `if (count > 1u) {` +
      `windowLow = max(windowLow, fma(f32(i), header.z, relativeOrigin));` +
      `windowHigh = min(windowHigh, fma(f32(i + 1u), header.z, relativeOrigin));` +
      `}` +
      `if (windowHigh <= windowLow) { continue; }` +
      `let row = (rowBase + i) * 6u;` +
      `let rawCount = ${rows}[row + 1u];` +
      bandBody +
      `accumulated = fma(direction, bandAcc, accumulated);}` +
      `return accumulated;}`,
    isVec2 ? [integratePieceNode] : [integrateLinearNode, integratePieceNode],
  )
  const integrateFaceNode = (
    integrateFace({} as never) as unknown as { readonly functionNode: Node }
  ).functionNode

  const profileFace = wgslFn<{
    header: Node<'vec4'>
    box: Node<'vec4'>
    center: Node<'vec2'>
    size: Node<'vec2'>
  }>(
    `fn windfoil_profile_face(header: vec4f, box: vec4f, center: vec2f, size: vec2f) -> f32 {` +
      `let half = size * 0.5;` +
      `let pixelLow = center - half;let pixelHigh = center + half;` +
      `if (min(pixelHigh.x, box.z) <= max(pixelLow.x, box.x)) { return 0.0; }` +
      `let rowBase = u32(header.x);let count = u32(header.y);` +
      `if (count == 0u) { return 0.0; }` +
      `let limit = header.y - 1.0;` +
      `let first = u32(clamp(floor((pixelLow.y - box.y) * header.w), 0.0, limit));` +
      `let last = u32(clamp(floor((pixelHigh.y - box.y) * header.w), 0.0, limit));` +
      `var ink = 0.0;` +
      `for (var i = first; i <= last; i++) {` +
      `let row = (rowBase + i) * 6u;` +
      `let edgeLow = fma(f32(i), header.z, box.y);` +
      `let edgeHigh = edgeLow + header.z;` +
      `let overlapY = max(min(pixelHigh.y, edgeHigh) - max(pixelLow.y, edgeLow), 0.0);` +
      `let rowXMin = bitcast<f32>(${rows}[row + 3u]);` +
      `let rowXMax = bitcast<f32>(${rows}[row + 4u]);` +
      `let density = bitcast<f32>(${rows}[row + 2u]);` +
      `let overlapX = max(min(pixelHigh.x, rowXMax) - max(pixelLow.x, rowXMin), 0.0);` +
      `ink = fma(density * overlapY, overlapX, ink);}` +
      `return ink;}`,
  )
  const profileFaceNode = (profileFace({} as never) as unknown as { readonly functionNode: Node })
    .functionNode

  const evaluateFace = wgslFn<{
    header: Node<'vec4'>
    box: Node<'vec4'>
    center: Node<'vec2'>
    size: Node<'vec2'>
    invArea: Node<'float'>
  }>(
    `fn windfoil_evaluate_face(header: vec4f, box: vec4f, center: vec2f, size: vec2f, invArea: f32) -> f32 {` +
      `if (all(size * ${PROFILE_MAX_PX} >= box.zw - box.xy)) {` +
      `return saturate(abs(windfoil_profile_face(header, box, center, size) * invArea));` +
      `}` +
      `return saturate(abs(windfoil_integrate_face(header, box.y, center, size) * invArea));}`,
    [profileFaceNode, integrateFaceNode],
  )
  const evaluateFaceNode = (evaluateFace({} as never) as unknown as { readonly functionNode: Node })
    .functionNode

  return {
    integrateFace,
    profileFace,
    evaluateFace,
    integrateFaceNode,
    profileFaceNode,
    evaluateFaceNode,
  }
}

type CoverageKernels = ReturnType<typeof buildCoverageKernels>
const defaultKernels: [CoverageKernels | null, CoverageKernels | null] = [null, null]

export function createWindfoilCoverage(storage: WindfoilStorage) {
  const { curves, rows } = storage
  const isVec2 =
    (curves as { readonly bufferType?: string; readonly nodeType?: string }).bufferType ===
      'vec2' || (curves as { readonly nodeType?: string }).nodeType === 'vec2'
  const curvesName = curves.name || (curves.setName('ultraWindfoilCurves'), 'ultraWindfoilCurves')
  const rowsName = rows.name || (rows.setName('ultraWindfoilRows'), 'ultraWindfoilRows')
  const kernels =
    curvesName === 'ultraWindfoilCurves' && rowsName === 'ultraWindfoilRows'
      ? (defaultKernels[isVec2 ? 1 : 0] ??= buildCoverageKernels(curvesName, rowsName, isVec2))
      : buildCoverageKernels(curvesName, rowsName, isVec2)
  const buffers = [rows, curves] as const

  const integrateFace = (
    header: Node<'vec4'>,
    y0: Node<'float'>,
    center: Node<'vec2'>,
    size: Node<'vec2'>,
  ): Node<'float'> =>
    new BoundStorageNode(
      () => kernels.integrateFace({ header, y0, center, size }),
      buffers,
    ) as unknown as Node<'float'>

  const profileFace = (
    header: Node<'vec4'>,
    box: Node<'vec4'>,
    center: Node<'vec2'>,
    size: Node<'vec2'>,
  ): Node<'float'> =>
    new BoundStorageNode(
      () => kernels.profileFace({ header, box, center, size }),
      buffers,
    ) as unknown as Node<'float'>

  const evaluateFace = (
    header: Node<'vec4'>,
    box: Node<'vec4'>,
    center: Node<'vec2'>,
    size: Node<'vec2'>,
    invArea: Node<'float'>,
  ): Node<'float'> =>
    new BoundStorageNode(
      () => kernels.evaluateFace({ header, box, center, size, invArea }),
      buffers,
    ) as unknown as Node<'float'>

  return {
    integrateFace,
    profileFace,
    evaluateFace,
    wgsl: {
      integrateFaceNode: kernels.integrateFaceNode,
      profileFaceNode: kernels.profileFaceNode,
      evaluateFaceNode: kernels.evaluateFaceNode,
      buffers,
    },
  }
}

class LazyFloatNode extends Node {
  static readonly type = 'UltraTextLazyFloatNode'
  readonly #m: (builder: NodeBuilder) => Node<'float'>
  #b: Node<'float'> | null = null

  constructor(make: (builder: NodeBuilder) => Node<'float'>) {
    super('float')
    this.#m = perBuilder(make)
  }

  override setup(builder: NodeBuilder): Node<'float'> {
    return (this.#b = this.#m(builder))
  }

  override getChildren(): Node[] {
    return this.#b ? [this.#b] : []
  }
}

/** Defers constructing a float subgraph (e.g. shadow coverage) until a builder actually evaluates it. */
export function lazyFloat(make: (builder: NodeBuilder) => Node<'float'>): Node<'float'> {
  return new LazyFloatNode(make) as unknown as Node<'float'>
}
