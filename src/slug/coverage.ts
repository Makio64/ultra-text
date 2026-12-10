import { Node, type NodeBuilder, type StorageBufferNode } from 'three/webgpu'
import {
  cameraProjectionMatrix,
  float,
  max,
  modelViewMatrix,
  vec2,
  vec3,
  viewportSize,
  wgslFn,
} from 'three/tsl'

import type { GlyphVertexExtension } from '../text/GlyphTextMaterial.js'
import { windfoilKernelSkirt, type WindfoilDilation } from '../windfoil/skirt.js'
import type { SlugStorage } from '../windfoil/storage.js'
import type { WindfoilStorage } from '../windfoil/WindfoilMaterial.js'

export interface SlugVertexClip {
  readonly clip0: Node<'vec4'>
  readonly colX: Node<'vec4'>
  readonly colY: Node<'vec4'>
  readonly offset: Node<'vec2'>
}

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
  'fn slug_vertex_dilated(colX: vec4f, colY: vec4f, clip: vec4f, viewport: vec2f, quad: vec2f, skirt: f32, em: f32, law: vec3f) -> vec3f {' +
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

export function slugVertexExtension(
  bounds: Node<'vec4'>,
  glyphPosition: Node<'vec2'> | { assign(pos: Node<'vec2'>, dilation: Node<'float'>): void },
  dilation?: WindfoilDilation,
  onClip?: (clip: SlugVertexClip) => void,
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
    const out = (
      vertexDilated({
        colX,
        colY,
        clip: clip0,
        viewport: viewportSize,
        quad,
        skirt: windfoilKernelSkirt(),
        em: dilation ? dilation.em : float(0),
        law: dilation ? dilation.law : vec3(-1, 0, 0),
      }) as unknown as Node<'vec3'>
    ).toConst()
    const local = out.xy.toConst()
    onClip?.({ clip0, colX, colY, offset: local })
    const gPos = bounds.xy.add(boundsSize.mul(quad.add(local.div(localSize))))
    if (typeof glyphPosition === 'object' && !('isNode' in glyphPosition)) {
      glyphPosition.assign(gPos, out.z)
    } else {
      if (dilation) dilation.amount.assign(out.z)
      glyphPosition.assign(gPos)
    }
    return position.add(local)
  }
}

const PIXEL_METRICS_TAIL =
  'let lenSq = max(vec2f(fma(dx.x, dx.x, dy.x * dy.x), fma(dx.y, dx.y, dy.y * dy.y)), vec2f(1e-18));' +
  'let inv = inverseSqrt(lenSq);' +
  'return vec4f(lenSq * (inv * 0.5), inv);}'

const pixelMetricsAuto = wgslFn<{ p: Node<'vec2'> }>(
  'fn slug_pixel_metrics_auto(p: vec2f) -> vec4f {' +
    'let dx = dpdx(p);let dy = dpdy(p);' +
    PIXEL_METRICS_TAIL,
)

const pixelMetricsFromDy = wgslFn<{ p: Node<'vec2'>; dy: Node<'vec2'> }>(
  'fn slug_pixel_metrics(p: vec2f, dy: vec2f) -> vec4f {let dx = dpdx(p);' + PIXEL_METRICS_TAIL,
)

export function slugPixelMetrics(glyphPosition: Node<'vec2'>, dy?: Node<'vec2'>): Node<'vec4'> {
  if (!dy) return pixelMetricsAuto({ p: glyphPosition }) as unknown as Node<'vec4'>
  return pixelMetricsFromDy({ p: glyphPosition, dy }) as unknown as Node<'vec4'>
}

const QUAD_SOLVE_TAIL =
  'let b = c1 - c2;' +
  'let a = (c3 - c2) + b;' +
  'let d = sqrt(max(fma(-a.y, dy1, b.y * b.y), 1e-24));' +
  'let t = dy1 / fma(s, d, b.y);'

function buildCoverageKernels(curvesName: string, rowsName: string, isVec2: boolean) {
  const curves = `${curvesName}.value`
  const rows = `${rowsName}.value`
  const gatherBody = isVec2
    ? `let start = packedRow >> 14u;let c2Base = start + (count << 1u);`
    : `let start = packedRow >> 15u;let c2Base = start + count;let allLinear = (packedRow & 0x4000u) != 0u;`
  const loadEndpoints = isVec2
    ? `let base = start + (i << 1u);let c1 = ${curves}[base];let c3 = ${curves}[base + 1u];`
    : `let curve = ${curves}[start + i];let c1 = curve.xy;let c3 = curve.zw;`
  const loadC2 = isVec2
    ? `let c2 = ${curves}[c2Base + i];`
    : `let c2Pair = ${curves}[c2Base + (i >> 1u)];let c2 = select(c2Pair.xy, c2Pair.zw, (i & 1u) != 0u);`
  const gatherSolve = isVec2
    ? `${loadC2}${QUAD_SOLVE_TAIL}let u = saturate(fma(fma(a.x, t, -2.0 * b.x), t, c1.x - xLo) * invDiam);cw.x += s * u;cw.y = max(cw.y, fma(-u, u, u));`
    : `var rx: f32;if (allLinear) {let t = dy1 / (dy1 - dy3);rx = fma(c3.x - c1.x, t, c1.x - xLo);} else {${loadC2}${QUAD_SOLVE_TAIL}rx = fma(fma(a.x, t, -2.0 * b.x), t, c1.x - xLo);}let u = saturate(rx * invDiam);cw.x += s * u;cw.y = max(cw.y, fma(-u, u, u));`

  const gatherLoop = (withTouched: boolean): string =>
    `var cw = vec2f(0.0);${withTouched ? 'var touched = 0.0;' : ''}` +
    `let count = packedRow & 63u;${gatherBody}` +
    `let xLo = rc.x - halfPx;let xHi = rc.x + halfPx;` +
    `for (var i = 0u; i < count; i++) {` +
    loadEndpoints +
    `if (max(c1.x, c3.x) <= xLo) { break; }` +
    `let dy1 = c1.y - rc.y;let dy3 = c3.y - rc.y;` +
    `let u1 = bitcast<u32>(dy1);` +
    `let hit = (u1 ^ bitcast<u32>(dy3)) >= 0x80000000u;` +
    `if (min(c1.x, c3.x) >= xHi) { if (hit) { cw.x += bitcast<f32>((u1 & 0x80000000u) | 0x3f800000u); } continue; }` +
    `if (!hit) { ${withTouched ? `touched = select(touched, 1.0, min(abs(dy1), abs(dy3)) <= halfPy);` : ''}continue; }` +
    `let s = bitcast<f32>((u1 & 0x80000000u) | 0x3f800000u);` +
    (withTouched ? 'touched = 1.0;' : '') +
    `${gatherSolve}}` +
    (withTouched ? 'return vec3f(cw, touched);' : 'return cw;')

  const gatherBand = wgslFn<{
    packedRow: Node<'uint'>
    rc: Node<'vec2'>
    halfPx: Node<'float'>
    invDiam: Node<'float'>
    halfPy: Node<'float'>
  }>(
    `fn slug_gather_band(packedRow: u32, rc: vec2f, halfPx: f32, invDiam: f32, halfPy: f32) -> vec3f {${gatherLoop(true)}}`,
  )
  const gatherBandNode = (gatherBand({} as never) as unknown as { readonly functionNode: Node })
    .functionNode

  const gatherBandV = wgslFn<{
    packedRow: Node<'uint'>
    rc: Node<'vec2'>
    halfPx: Node<'float'>
    invDiam: Node<'float'>
  }>(
    `fn slug_gather_band_v(packedRow: u32, rc: vec2f, halfPx: f32, invDiam: f32) -> vec2f {${gatherLoop(false)}}`,
  )
  const gatherBandVNode = (gatherBandV({} as never) as unknown as { readonly functionNode: Node })
    .functionNode

  const evaluateFace = wgslFn<{
    bandTransform: Node<'vec4'>
    bandData: Node<'uvec4'>
    center: Node<'vec2'>
    metrics: Node<'vec4'>
  }>(
    `fn slug_evaluate_face(bandTransform: vec4f, bandData: vec4<u32>, center: vec2f, metrics: vec4f) -> f32 {` +
      `let bfH = fma(center.y, bandTransform.y, bandTransform.z);` +
      `let bfV = fma(-center.x, bandTransform.x, bandTransform.w);` +
      `let halfBand = fma(metrics.yx, bandTransform.yx, vec2f(1e-4));` +
      `var cov = 0.0;var xc = vec2f(0.0);var skipV = false;` +
      `let maxH = f32(bandData.x >> 24u);let maxV = f32(bandData.y >> 24u);` +
      `if (bfH < -halfBand.x || bfH > maxH + 1.0 + halfBand.x || bfV < -halfBand.y || bfV > maxV + 1.0 + halfBand.y) { return 0.0; }` +
      `if (bfH >= -1e-4 && bfH <= maxH + 1.0001) {` +
      `let bi = u32(clamp(bfH, 0.0, maxH));` +
      `let packedRow = ${rows}[(bandData.x & 0xffffffu) + bi];` +
      `let early = abs((bfH - f32(bi)) - 0.5) <= 0.5 - halfBand.x;` +
      `let s16V = bitcast<f32>(bandData.w);` +
      `let sA = (bfV + halfBand.y) * s16V;let sB = fma(halfBand.y - bfV, s16V, 16.0);` +
      `if ((packedRow & 63u) != 0u && sB > f32((packedRow >> 6u) & 15u) && sA > f32((packedRow >> 10u) & 15u)) {` +
      `let res = slug_gather_band(packedRow, center, metrics.x, metrics.z, metrics.y);` +
      `xc = res.xy;skipV = early && res.z == 0.0 && (packedRow & 63u) < 63u;` +
      `} else if (early) { skipV = true; }}` +
      `if (skipV) { cov = min(abs(xc.x), 1.0); } else {` +
      `var yc = vec2f(0.0);` +
      `if (bfV >= -1e-4 && bfV <= maxV + 1.0001) {` +
      `let bi = u32(clamp(bfV, 0.0, maxV));` +
      `let packedRow = ${rows}[(bandData.y & 0xffffffu) + bi];` +
      `let s16H = bitcast<f32>(bandData.z);` +
      `let sA = (bfH + halfBand.x) * s16H;let sB = fma(halfBand.x - bfH, s16H, 16.0);` +
      `if ((packedRow & 63u) != 0u && sA > f32((packedRow >> 6u) & 15u) && sB > f32((packedRow >> 10u) & 15u)) {` +
      `yc = slug_gather_band_v(packedRow, vec2f(center.y, -center.x), metrics.y, metrics.w);}}` +
      `if (xc.x != 0.0 || yc.x != 0.0) {` +
      `let ax = abs(xc.x);let ay = abs(yc.x);` +
      `let wx2 = xc.y * xc.y;let wy2 = yc.y * yc.y;let wx = wx2 * wx2;let wy = wy2 * wy2;` +
      `cov = saturate(max(fma(ax, wx, ay * wy) / max(wx + wy, 1e-24), min(ax, ay)));}}` +
      `return cov;}`,
    [gatherBandNode, gatherBandVNode],
  )

  const shadowSolve = isVec2
    ? `${loadC2}${QUAD_SOLVE_TAIL}cov += select(0.0, s, fma(fma(a.x, t, -2.0 * b.x), t, c1.x) > center.x);`
    : `if (allLinear) {let t = dy1 / (dy1 - dy3);cov += select(0.0, s, fma(c3.x - c1.x, t, c1.x) > center.x);} else {${loadC2}${QUAD_SOLVE_TAIL}cov += select(0.0, s, fma(fma(a.x, t, -2.0 * b.x), t, c1.x) > center.x);}`

  const evaluateShadow = wgslFn<{
    bandTransform: Node<'vec4'>
    bandData: Node<'uvec4'>
    center: Node<'vec2'>
  }>(
    `fn slug_evaluate_shadow(bandTransform: vec4f, bandData: vec4<u32>, center: vec2f) -> f32 {` +
      `var cov = 0.0;let bf = fma(center.y, bandTransform.y, bandTransform.z);let maxH = f32(bandData.x >> 24u);` +
      `if (bf >= -1e-4 && bf <= maxH + 1.0001) {` +
      `let bi = u32(clamp(bf, 0.0, maxH));` +
      `let packedRow = ${rows}[(bandData.x & 0xffffffu) + bi];` +
      `let vx = fma(-center.x, bandTransform.x, bandTransform.w);let s16V = bitcast<f32>(bandData.w);` +
      `let sA = (vx + 1e-4) * s16V;let sB = fma(1e-4 - vx, s16V, 16.0);` +
      `if ((packedRow & 63u) != 0u && sB > f32((packedRow >> 6u) & 15u) && sA > f32((packedRow >> 10u) & 15u)) {` +
      `let count = packedRow & 63u;${gatherBody}` +
      `for (var i = 0u; i < count; i++) {` +
      loadEndpoints +
      `if (max(c1.x, c3.x) <= center.x) { break; }` +
      `let dy1 = c1.y - center.y;let dy3 = c3.y - center.y;let u1 = bitcast<u32>(dy1);` +
      `if ((u1 ^ bitcast<u32>(dy3)) < 0x80000000u) { continue; }` +
      `let s = bitcast<f32>((u1 & 0x80000000u) | 0x3f800000u);` +
      `if (min(c1.x, c3.x) > center.x) { cov += s; continue; }` +
      `${shadowSolve}}}}return min(abs(cov), 1.0);}`,
  )

  return { evaluateFace, evaluateShadow }
}

type CoverageKernels = ReturnType<typeof buildCoverageKernels>
const defaultKernels: [CoverageKernels | null, CoverageKernels | null] = [null, null]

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

class BoundStorageNode extends Node {
  static readonly type = 'UltraSlugBoundStorageNode'
  readonly #r: (builder: NodeBuilder) => Node
  readonly #b: readonly StorageBufferNode<'vec4' | 'vec2' | 'uint'>[]

  constructor(
    makeTarget: (builder: NodeBuilder) => Node,
    buffers: readonly StorageBufferNode<'vec4' | 'vec2' | 'uint'>[],
  ) {
    super('float')
    this.#r = perBuilder(makeTarget)
    this.#b = buffers
  }

  override setup(builder: NodeBuilder): Node {
    return this.#r(builder)
  }

  override analyze(builder: NodeBuilder, output?: Node | null): void {
    for (const buf of this.#b) buf.build(builder)
    super.analyze(builder, output)
  }

  override generate(builder: NodeBuilder, output?: string | null): string {
    for (const buf of this.#b) buf.build(builder)
    return (this.#r(builder).build(builder, output ?? undefined) as string | undefined) ?? ''
  }
}

/**
 * Dual-ray Slug coverage evaluator over per-band clipped monotone quadratic pieces,
 * compiled as consolidated WGSL kernels (`slug_gather_band`, `slug_evaluate_face`,
 * `slug_evaluate_shadow`) so `WGSLNodeParser` parses minimal ASTs on first draw.
 */
export function createSlugCoverage(
  storage: Pick<SlugStorage | WindfoilStorage, 'curves' | 'rows'>,
) {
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

  const evaluateFace = (
    bandTransform: Node<'vec4'>,
    bandData: Node<'uvec4'>,
    center: Node<'vec2'>,
    metrics: Node<'vec4'>,
  ): Node<'float'> =>
    new BoundStorageNode(
      () =>
        kernels.evaluateFace({
          bandTransform,
          bandData,
          center,
          metrics,
        }),
      [rows, curves],
    ) as unknown as Node<'float'>

  const evaluateShadow = (
    bandTransform: Node<'vec4'>,
    bandData: Node<'uvec4'>,
    center: Node<'vec2'>,
  ): Node<'float'> =>
    new BoundStorageNode(
      () => kernels.evaluateShadow({ bandTransform, bandData, center }),
      [rows, curves],
    ) as unknown as Node<'float'>

  return { evaluateFace, evaluateShadow }
}
