import { Node, type NodeBuilder, type StorageBufferNode } from 'three/webgpu'
import {
  Break,
  Continue,
  Fn,
  If,
  Loop,
  abs,
  bool,
  cameraProjectionMatrix,
  clamp,
  float,
  max,
  min,
  modelViewMatrix,
  uint,
  vec2,
  vec3,
  vec4,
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

const vertexSkirt = wgslFn<{
  colX: Node<'vec4'>
  colY: Node<'vec4'>
  clip: Node<'vec4'>
  viewport: Node<'vec2'>
  quad: Node<'vec2'>
  skirt: Node<'float'>
}>(
  'fn slug_vertex_skirt(colX: vec4f, colY: vec4f, clip: vec4f, viewport: vec2f, quad: vec2f, skirt: f32) -> vec2f {' +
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
  glyphPosition: Node<'vec2'>,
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

const pixelMetricsAuto = wgslFn<{
  p: Node<'vec2'>
}>(
  'fn slug_pixel_metrics_auto(p: vec2f) -> vec4f {' +
    'let dx = dpdx(p);' +
    'let dy = dpdy(p);' +
    'let lenSq = max(vec2f(fma(dx.x, dx.x, dy.x * dy.x), fma(dx.y, dx.y, dy.y * dy.y)), vec2f(1e-18));' +
    'let inv = inverseSqrt(lenSq);' +
    'return vec4f(lenSq * (inv * 0.5), inv);}',
)

const pixelMetricsFromDy = wgslFn<{
  p: Node<'vec2'>
  dy: Node<'vec2'>
}>(
  'fn slug_pixel_metrics(p: vec2f, dy: vec2f) -> vec4f {' +
    'let dx = dpdx(p);' +
    'let lenSq = max(vec2f(fma(dx.x, dx.x, dy.x * dy.x), fma(dx.y, dx.y, dy.y * dy.y)), vec2f(1e-18));' +
    'let inv = inverseSqrt(lenSq);' +
    'return vec4f(lenSq * (inv * 0.5), inv);}',
)

export function slugPixelMetrics(glyphPosition: Node<'vec2'>, dy?: Node<'vec2'>): Node<'vec4'> {
  if (!dy) return pixelMetricsAuto({ p: glyphPosition }) as unknown as Node<'vec4'>
  return pixelMetricsFromDy({ p: glyphPosition, dy }) as unknown as Node<'vec4'>
}

const selectC2 = wgslFn<{
  c2Pair: Node<'vec4'>
  idx: Node<'uint'>
}>(
  'fn slug_select_c2(c2Pair: vec4f, idx: u32) -> vec2f {return select(c2Pair.xy, c2Pair.zw, (idx & 1u) != 0u);}',
)

const straddleSign = wgslFn<{
  dy1: Node<'float'>
  dy3: Node<'float'>
}>(
  'fn slug_straddle_sign(dy1: f32, dy3: f32) -> f32 {\n' +
    'let u1 = bitcast<u32>(dy1);\n' +
    'if ((u1 ^ bitcast<u32>(dy3)) < 0x80000000u) { return 0.0; }\n' +
    'return bitcast<f32>((u1 & 0x80000000u) | 0x3f800000u);\n}',
)

const solveStraddle = wgslFn<{
  c1: Node<'vec2'>
  c2: Node<'vec2'>
  c3: Node<'vec2'>
  xLo: Node<'float'>
  dy1: Node<'float'>
  s: Node<'float'>
  invDiam: Node<'float'>
}>(
  'fn slug_solve_straddle(c1: vec2f, c2: vec2f, c3: vec2f, xLo: f32, dy1: f32, s: f32, invDiam: f32) -> vec2f {\n' +
    'let b = c1 - c2;\n' +
    'let a = (c3 - c2) + b;\n' +
    'let d = sqrt(max(fma(-a.y, dy1, b.y * b.y), 1e-24));\n' +
    'let t = dy1 / fma(s, d, b.y);\n' +
    'let u = saturate(fma(fma(a.x, t, -2.0 * b.x), t, c1.x - xLo) * invDiam);\n' +
    'return vec2f(s * u, fma(-u, u, u));\n}',
)

const solveLinearStraddle = wgslFn<{
  c1: Node<'vec2'>
  c3: Node<'vec2'>
  xLo: Node<'float'>
  dy1: Node<'float'>
  dy3: Node<'float'>
  s: Node<'float'>
  invDiam: Node<'float'>
}>(
  'fn slug_solve_linear_straddle(c1: vec2f, c3: vec2f, xLo: f32, dy1: f32, dy3: f32, s: f32, invDiam: f32) -> vec2f {\n' +
    'let t = dy1 / (dy1 - dy3);\n' +
    'let u = saturate(fma(c3.x - c1.x, t, c1.x - xLo) * invDiam);\n' +
    'return vec2f(s * u, fma(-u, u, u));\n}',
)

const facePrep = wgslFn<{
  bandScale: Node<'vec4'>
  bandOrigin: Node<'vec4'>
  center: Node<'vec2'>
  metrics: Node<'vec4'>
}>(
  'fn slug_face_prep(bandScale: vec4f, bandOrigin: vec4f, center: vec2f, metrics: vec4f) -> vec4f {' +
    'let bf = vec2f(fma(center.y, bandScale.y, bandOrigin.x), fma(-center.x, bandScale.x, bandOrigin.y));' +
    'let halfBand = fma(metrics.yx, bandScale.yx, vec2f(1e-4));' +
    'return vec4f(bf, halfBand);}',
)

const bandActive = wgslFn<{
  packedRow: Node<'uint'>
  bf: Node<'float'>
  halfB: Node<'float'>
  scale16: Node<'float'>
  flip: Node<'bool'>
}>(
  'fn slug_band_active(packedRow: u32, bf: f32, halfB: f32, scale16: f32, flip: bool) -> bool {' +
    'if ((packedRow & 63u) == 0u) { return false; }' +
    'let sA = (bf + halfB) * scale16;' +
    'let sB = fma(halfB - bf, scale16, 16.0);' +
    'let lo = select(sA, sB, flip);' +
    'let hi = select(sB, sA, flip);' +
    'return lo > f32((packedRow >> 6u) & 15u) && hi > f32((packedRow >> 10u) & 15u);}',
)

const hEarlyOut = wgslFn<{
  bfX: Node<'float'>
  bi: Node<'uint'>
  halfBandX: Node<'float'>
}>(
  'fn slug_h_early_out(bfX: f32, bi: u32, halfBandX: f32) -> bool {' +
    'return abs((bfX - f32(bi)) - 0.5) <= 0.5 - halfBandX;}',
)

const solveShadowStraddle = wgslFn<{
  c1: Node<'vec2'>
  c2: Node<'vec2'>
  c3: Node<'vec2'>
  rcX: Node<'float'>
  dy1: Node<'float'>
  s: Node<'float'>
}>(
  'fn slug_solve_shadow_straddle(c1: vec2f, c2: vec2f, c3: vec2f, rcX: f32, dy1: f32, s: f32) -> f32 {\n' +
    'let b = c1 - c2;\n' +
    'let a = (c3 - c2) + b;\n' +
    'let d = sqrt(max(fma(-a.y, dy1, b.y * b.y), 1e-24));\n' +
    'let t = dy1 / fma(s, d, b.y);\n' +
    'return select(0.0, s, fma(fma(a.x, t, -2.0 * b.x), t, c1.x) > rcX);\n}',
)

const solveLinearShadowStraddle = wgslFn<{
  c1: Node<'vec2'>
  c3: Node<'vec2'>
  rcX: Node<'float'>
  dy1: Node<'float'>
  dy3: Node<'float'>
  s: Node<'float'>
}>(
  'fn slug_solve_linear_shadow_straddle(c1: vec2f, c3: vec2f, rcX: f32, dy1: f32, dy3: f32, s: f32) -> f32 {' +
    'let t = dy1 / (dy1 - dy3);' +
    'return select(0.0, s, fma(c3.x - c1.x, t, c1.x) > rcX);}',
)

const combineRays = wgslFn<{
  xc: Node<'vec2'>
  yc: Node<'vec2'>
}>(
  'fn slug_combine_rays(xc: vec2f, yc: vec2f) -> f32 {\n' +
    'let ax = abs(xc.x);\n' +
    'let ay = abs(yc.x);\n' +
    'let wx2 = xc.y * xc.y;\n' +
    'let wy2 = yc.y * yc.y;\n' +
    'let wx = wx2 * wx2;\n' +
    'let wy = wy2 * wy2;\n' +
    'let weighted = fma(ax, wx, ay * wy) / max(wx + wy, 1e-24);\n' +
    'return saturate(max(weighted, min(ax, ay)));\n}',
)

function wgslInclude(fn: (params: never) => unknown): Node {
  return (fn({} as never) as { readonly functionNode: Node }).functionNode
}

const selectC2Node = wgslInclude(selectC2)
const straddleSignNode = wgslInclude(straddleSign)
const solveStraddleNode = wgslInclude(solveStraddle)
const solveLinearStraddleNode = wgslInclude(solveLinearStraddle)
const bandActiveNode = wgslInclude(bandActive)
const solveShadowStraddleNode = wgslInclude(solveShadowStraddle)
const solveLinearShadowStraddleNode = wgslInclude(solveLinearShadowStraddle)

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
  readonly #resolve: (builder: NodeBuilder) => Node

  constructor(
    nodeType: 'vec3' | 'float',
    makeTarget: (builder: NodeBuilder) => Node,
    readonly buffers: readonly StorageBufferNode<'vec4' | 'vec2' | 'uint'>[],
    readonly includes: readonly Node[],
  ) {
    super(nodeType)
    this.#resolve = perBuilder(makeTarget)
  }

  override setup(builder: NodeBuilder): Node {
    return this.#resolve(builder)
  }

  override analyze(builder: NodeBuilder, output?: Node | null): void {
    for (const buf of this.buffers) buf.build(builder)
    super.analyze(builder, output)
  }

  override generate(builder: NodeBuilder, output?: string | null): string {
    for (const buf of this.buffers) buf.build(builder)
    // Layout-cached Fn() bodies do not automatically propagate inner wgslFn() calls into
    // `includes`, so register them per builder before emitting the cached function.
    for (const inc of this.includes) {
      inc.build(builder, 'void')
      ;(builder as unknown as { addInclude?(node: Node): void }).addInclude?.(inc)
    }
    return (this.#resolve(builder).build(builder, output ?? undefined) as string | undefined) ?? ''
  }
}

/**
 * Dual-ray Slug coverage evaluator over per-band clipped monotone quadratic pieces:
 * - Unrolled H-then-V straight-line evaluation (H ray followed by `If(earlyZero.not())` V ray)
 *   avoids runtime axis selects and outer-loop divergence on Apple TBDR GPUs.
 * - Vectorized 128-bit `vec4f` SoA split `[c1, c3] | [c2_0, c2_1]` layout loads endpoints
 *   `[c1, c3]` in a single 128-bit `devLoad`, packs `c2` pairs, and skips `c2` + `sqrt()`
 *   completely for pure-linear bands (`allLinear` bit 14).
 * - Horizontal-empty vertical-ray early-out skips the vertical ray when the pixel's entire
 *   vertical filter lies strictly inside an inactive horizontal band.
 */
export function createSlugCoverage(
  storage: Pick<SlugStorage | WindfoilStorage, 'curves' | 'rows'>,
) {
  const { curves, rows } = storage
  const isVec2 =
    (curves as { readonly bufferType?: string; readonly nodeType?: string }).bufferType ===
      'vec2' || (curves as { readonly nodeType?: string }).nodeType === 'vec2'
  const vec2Curves = isVec2 ? (curves as StorageBufferNode<'vec2'>) : null
  const vec4Curves = isVec2 ? null : (curves as StorageBufferNode<'vec4'>)

  const readEndpoints = (start: Node<'uint'>, i: Node<'uint'>): [Node<'vec2'>, Node<'vec2'>] => {
    if (vec2Curves) {
      const base = start.add(i.shiftLeft(uint(1))).toConst()
      return [
        vec2(vec2Curves.element(base)).toConst(),
        vec2(vec2Curves.element(base.add(1))).toConst(),
      ]
    }
    const curve = vec4(vec4Curves!.element(start.add(i))).toConst()
    return [curve.xy, curve.zw]
  }

  const readControl = (c2Base: Node<'uint'>, i: Node<'uint'>): Node<'vec2'> => {
    if (vec2Curves) return vec2(vec2Curves.element(c2Base.add(i))).toConst()
    const c2Pair = vec4(vec4Curves!.element(c2Base.add(i.shiftRight(uint(1))))).toConst()
    return selectC2({ c2Pair, idx: i }) as unknown as Node<'vec2'>
  }

  const loopBandCurves = (
    packedRow: Node<'uint'>,
    yRef: Node<'float'>,
    xBreak: Node<'float'>,
    xRight: Node<'float'>,
    strictRight: boolean,
    onFullRight: (s: Node<'float'>) => void,
    onLinear: (
      c1: Node<'vec2'>,
      c3: Node<'vec2'>,
      dy1: Node<'float'>,
      dy3: Node<'float'>,
      s: Node<'float'>,
    ) => void,
    onQuad: (
      c1: Node<'vec2'>,
      c2: Node<'vec2'>,
      c3: Node<'vec2'>,
      dy1: Node<'float'>,
      s: Node<'float'>,
    ) => void,
    halfPy?: Node<'float'>,
    touched?: Node<'bool'>,
  ): void => {
    const count = packedRow.bitAnd(uint(0x3f)).toConst()
    const start = packedRow.shiftRight(uint(isVec2 ? 14 : 15)).toConst()
    const c2Base = (isVec2 ? start.add(count.shiftLeft(uint(1))) : start.add(count)).toConst()
    const allLinear = isVec2 ? null : packedRow.bitAnd(uint(0x4000)).notEqual(uint(0)).toConst()

    Loop({ start: uint(0), end: count, type: 'uint' }, ({ i }) => {
      const [c1, c3] = readEndpoints(start, i)
      If(max(c1.x, c3.x).lessThanEqual(xBreak), () => {
        Break()
      })
      const dy1 = c1.y.sub(yRef).toConst()
      const dy3 = c3.y.sub(yRef).toConst()
      const s = (straddleSign({ dy1, dy3 }) as unknown as Node<'float'>).toConst()
      if (halfPy && touched) {
        // When !boxTouched (s == 0 or cMinX >= xHi), also check endpoint proximity to [-halfPy, +halfPy]
        // so horizontal segments culled from H-bands still trigger V-ray fallback when inside the pixel box.
        const nearY = min(abs(dy1), abs(dy3)).lessThanEqual(halfPy).toConst()
        If(s.equal(0), () => {
          touched.assign(touched.or(nearY))
          Continue()
        })
        const cMinX = min(c1.x, c3.x)
        If(strictRight ? cMinX.greaterThan(xRight) : cMinX.greaterThanEqual(xRight), () => {
          touched.assign(touched.or(nearY))
          onFullRight(s)
          Continue()
        })
        touched.assign(true)
      } else {
        If(s.equal(0), () => {
          Continue()
        })
        const cMinX = min(c1.x, c3.x)
        If(strictRight ? cMinX.greaterThan(xRight) : cMinX.greaterThanEqual(xRight), () => {
          onFullRight(s)
          Continue()
        })
      }
      if (allLinear) {
        If(allLinear, () => {
          onLinear(c1, c3, dy1, dy3, s)
        }).Else(() => {
          onQuad(c1, readControl(c2Base, i), c3, dy1, s)
        })
      } else {
        onQuad(c1, readControl(c2Base, i), c3, dy1, s)
      }
    })
  }

  const gatherIncludes: readonly Node[] = isVec2
    ? [straddleSignNode, solveStraddleNode, selectC2Node]
    : [straddleSignNode, solveLinearStraddleNode, solveStraddleNode, selectC2Node]
  const shadowIncludes: readonly Node[] = isVec2
    ? [bandActiveNode, straddleSignNode, solveShadowStraddleNode, selectC2Node]
    : [
        bandActiveNode,
        straddleSignNode,
        solveLinearShadowStraddleNode,
        solveShadowStraddleNode,
        selectC2Node,
      ]

  const makeGatherBandFn = () =>
    Fn(
      ([packedRow, rc, halfPx, invDiam, halfPy]: [
        Node<'uint'>,
        Node<'vec2'>,
        Node<'float'>,
        Node<'float'>,
        Node<'float'>,
      ]) => {
        const cw = vec2(0).toVar()
        const touched = bool(false).toVar()
        const xLo = rc.x.sub(halfPx).toConst()
        const xHi = rc.x.add(halfPx).toConst()
        const accum = (hit: Node<'vec2'>): void => {
          cw.x.addAssign(hit.x)
          cw.y.assign(max(cw.y, hit.y))
        }
        loopBandCurves(
          packedRow,
          rc.y,
          xLo,
          xHi,
          false,
          (s) => {
            cw.x.addAssign(s)
          },
          (c1, c3, dy1, dy3, s) => {
            accum(
              (
                solveLinearStraddle({
                  c1,
                  c3,
                  xLo,
                  dy1,
                  dy3,
                  s,
                  invDiam,
                }) as unknown as Node<'vec2'>
              ).toConst(),
            )
          },
          (c1, c2, c3, dy1, s) => {
            accum(
              (
                solveStraddle({ c1, c2, c3, xLo, dy1, s, invDiam }) as unknown as Node<'vec2'>
              ).toConst(),
            )
          },
          halfPy,
          touched,
        )
        return vec3(cw, touched.select(float(1), float(0)).context({ uniformFlow: true }))
      },
    ).setLayout({
      name: 'slug_gather_band',
      type: 'vec3',
      inputs: [
        { name: 'packedRow', type: 'uint' },
        { name: 'rc', type: 'vec2' },
        { name: 'halfPx', type: 'float' },
        { name: 'invDiam', type: 'float' },
        { name: 'halfPy', type: 'float' },
      ],
    })

  // Keep layout-cached Fn() instances per NodeBuilder so Three's backend function cache never
  // alters uniform/include order between the first and second render contexts on one device.
  const gatherFn = perBuilder(makeGatherBandFn)

  const gatherBand = (
    packedRow: Node<'uint'>,
    rc: Node<'vec2'>,
    halfPx: Node<'float'>,
    invDiam: Node<'float'>,
    halfPy: Node<'float'>,
  ): Node<'vec3'> =>
    new BoundStorageNode(
      'vec3',
      (builder) => gatherFn(builder)(packedRow, rc, halfPx, invDiam, halfPy),
      [curves],
      gatherIncludes,
    ) as unknown as Node<'vec3'>

  // Keep inline so SlugMaterial's metrics (dpdx/dpdy) stay in uniform control flow outside If(insideClip)
  // and `rows` binds per builder.
  const evaluateFace = Fn<
    [Node<'vec4'>, Node<'vec4'>, Node<'vec2'>, Node<'vec4'>, Node<'uvec2'>],
    Node<'float'>
  >(([bandScale, bandOrigin, center, metrics, bandRows]) => {
    const prep = (
      facePrep({ bandScale, bandOrigin, center, metrics }) as unknown as Node<'vec4'>
    ).toConst()
    const cov = float(0).toVar()
    const xc = vec2(0).toVar()
    const skipV = bool(false).toVar()

    const bfH = prep.x
    const maxH = bandScale.z
    If(bfH.greaterThanEqual(-1e-4).and(bfH.lessThanEqual(maxH.add(1.0001))), () => {
      const bi = uint(clamp(bfH, 0, maxH)).toConst()
      const packedRow = uint(rows.element(bandRows.x.add(bi))).toConst()
      If(
        bandActive({
          packedRow,
          bf: prep.y,
          halfB: prep.w,
          scale16: bandOrigin.w,
          flip: bool(true),
        }),
        () => {
          const res = gatherBand(packedRow, center, metrics.x, metrics.z, metrics.y).toConst()
          xc.assign(res.xy)
          If(
            res.z
              .equal(0)
              .and(packedRow.bitAnd(uint(63)).lessThan(uint(63)))
              .and(hEarlyOut({ bfX: bfH, bi, halfBandX: prep.z }) as unknown as Node<'bool'>),
            () => {
              skipV.assign(true)
            },
          )
        },
      ).Else(() => {
        If(hEarlyOut({ bfX: bfH, bi, halfBandX: prep.z }), () => {
          skipV.assign(true)
        })
      })
    })

    If(skipV, () => {
      cov.assign(min(xc.x.abs(), 1))
    }).Else(() => {
      const yc = vec2(0).toVar()
      const bfV = prep.y
      const maxV = bandScale.w
      If(bfV.greaterThanEqual(-1e-4).and(bfV.lessThanEqual(maxV.add(1.0001))), () => {
        const bi = uint(clamp(bfV, 0, maxV)).toConst()
        const packedRow = uint(rows.element(bandRows.y.add(bi))).toConst()
        If(
          bandActive({
            packedRow,
            bf: prep.x,
            halfB: prep.z,
            scale16: bandOrigin.z,
            flip: bool(false),
          }),
          () => {
            yc.assign(
              gatherBand(
                packedRow,
                vec2(center.y, center.x.negate()),
                metrics.y,
                metrics.w,
                float(-1),
              ).xy,
            )
          },
        )
      })
      cov.assign(combineRays({ xc, yc }))
    })

    return cov
  })

  const makeShadowCoreFn = () =>
    Fn(
      ([bandScale, bandOrigin, center, bandRows]: [
        Node<'vec4'>,
        Node<'vec4'>,
        Node<'vec2'>,
        Node<'uvec2'>,
      ]) => {
        const cov = float(0).toVar()
        const bf = center.y.mul(bandScale.y).add(bandOrigin.x).toConst()
        const maxH = bandScale.z
        If(bf.greaterThanEqual(-1e-4).and(bf.lessThanEqual(maxH.add(1.0001))), () => {
          const bi = uint(clamp(bf, 0, maxH)).toConst()
          const packedRow = uint(rows.element(bandRows.x.add(bi))).toConst()
          const vx = bandOrigin.y.sub(center.x.mul(bandScale.x)).toConst()
          If(
            bandActive({
              packedRow,
              bf: vx,
              halfB: float(1e-4),
              scale16: bandOrigin.w,
              flip: bool(true),
            }),
            () => {
              loopBandCurves(
                packedRow,
                center.y,
                center.x,
                center.x,
                true,
                (s) => {
                  cov.addAssign(s)
                },
                (c1, c3, dy1, dy3, s) => {
                  cov.addAssign(
                    solveLinearShadowStraddle({
                      c1,
                      c3,
                      rcX: center.x,
                      dy1,
                      dy3,
                      s,
                    }) as unknown as Node<'float'>,
                  )
                },
                (c1, c2, c3, dy1, s) => {
                  cov.addAssign(
                    solveShadowStraddle({
                      c1,
                      c2,
                      c3,
                      rcX: center.x,
                      dy1,
                      s,
                    }) as unknown as Node<'float'>,
                  )
                },
              )
            },
          )
        })
        return min(cov.abs(), 1)
      },
    ).setLayout({
      name: 'slug_evaluate_shadow',
      type: 'float',
      inputs: [
        { name: 'bandScale', type: 'vec4' },
        { name: 'bandOrigin', type: 'vec4' },
        { name: 'center', type: 'vec2' },
        { name: 'bandRows', type: 'uvec2' },
      ],
    })

  const shadowFn = perBuilder(makeShadowCoreFn)

  const evaluateShadow = (
    bandScale: Node<'vec4'>,
    bandOrigin: Node<'vec4'>,
    center: Node<'vec2'>,
    bandRows: Node<'uvec2'>,
  ): Node<'float'> =>
    new BoundStorageNode(
      'float',
      (builder) => shadowFn(builder)(bandScale, bandOrigin, center, bandRows),
      [rows, curves],
      shadowIncludes,
    ) as unknown as Node<'float'>

  return { evaluateFace, evaluateShadow }
}
