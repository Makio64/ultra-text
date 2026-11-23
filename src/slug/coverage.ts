import type { Node, StorageBufferNode } from 'three/webgpu'
import {
  Break,
  Continue,
  Fn,
  If,
  Loop,
  bitcast,
  bool,
  cameraProjectionMatrix,
  clamp,
  float,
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
    const clip0 = cameraProjectionMatrix
      .mul(modelViewMatrix.mul(vec4(position, depth, 1)))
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
  band: Node<'vec4'>
  bandOrigin: Node<'vec4'>
  center: Node<'vec2'>
  metrics: Node<'vec4'>
}>(
  'fn slug_face_prep(band: vec4f, bandOrigin: vec4f, center: vec2f, metrics: vec4f) -> vec4f {' +
    'let bf = vec2f(fma(center.y, band.w, bandOrigin.x), fma(-center.x, band.z, bandOrigin.y));' +
    'let halfBand = fma(metrics.yx, band.wz, vec2f(1e-4));' +
    'return vec4f(bf, halfBand);}',
)

const bandInfo = wgslFn<{
  band: Node<'vec4'>
}>(
  'fn slug_band_info(band: vec4f) -> vec4u {' +
    'let packedCounts = u32(band.y);' +
    'let hCount = max(packedCounts & 255u, 1u);' +
    'let vCount = max(packedCounts >> 8u, 1u);' +
    'let hRowBase = u32(band.x);' +
    'return vec4u(hRowBase, hRowBase + hCount, hCount, vCount);}',
)

const bandActive = wgslFn<{
  packedRow: Node<'uint'>
  bf: Node<'float'>
  halfB: Node<'float'>
  count: Node<'uint'>
  scale16: Node<'float'>
  flip: Node<'bool'>
}>(
  'fn slug_band_active(packedRow: u32, bf: f32, halfB: f32, count: u32, scale16: f32, flip: bool) -> bool {' +
    'if ((packedRow & 63u) == 0u) { return false; }' +
    'let sA = (bf + halfB) * scale16;' +
    'let sB = (f32(count) - bf + halfB) * scale16;' +
    'let span = select(vec2f(sA, sB), vec2f(sB, sA), flip);' +
    'return span.x > f32((packedRow >> 6u) & 15u) && span.y > f32((packedRow >> 10u) & 15u);}',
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
    'let wx = xc.y * xc.y;\n' +
    'let wy = yc.y * yc.y;\n' +
    'let weighted = fma(ax, wx, ay * wy) / max(wx + wy, 1e-12);\n' +
    'return saturate(max(weighted, min(ax, ay)));\n}',
)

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
  const signMask = uint(0x80000000)
  const oneBits = uint(0x3f800000)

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
      const u1 = (bitcast(dy1, 'uint') as unknown as Node<'uint'>).toConst()
      const u3 = (bitcast(dy3, 'uint') as unknown as Node<'uint'>).toConst()
      If(u1.bitXor(u3).lessThan(signMask), () => {
        Continue()
      })
      const s = (
        bitcast(u1.bitAnd(signMask).bitOr(oneBits), 'float') as unknown as Node<'float'>
      ).toConst()
      const cMinX = min(c1.x, c3.x)
      If(strictRight ? cMinX.greaterThan(xRight) : cMinX.greaterThanEqual(xRight), () => {
        onFullRight(s)
        Continue()
      })
      if (allLinear) {
        If(allLinear, () => onLinear(c1, c3, dy1, dy3, s)).Else(() =>
          onQuad(c1, readControl(c2Base, i), c3, dy1, s),
        )
      } else {
        onQuad(c1, readControl(c2Base, i), c3, dy1, s)
      }
    })
  }

  // Keep inline: captures storage buffers that later render passes must register per builder.
  const gatherBand = (
    packedRow: Node<'uint'>,
    rc: Node<'vec2'>,
    halfPx: Node<'float'>,
    invDiam: Node<'float'>,
  ): Node<'vec2'> => {
    const cw = vec2(0).toVar()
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
      (s) => cw.x.addAssign(s),
      (c1, c3, dy1, dy3, s) =>
        accum(
          (
            solveLinearStraddle({ c1, c3, xLo, dy1, dy3, s, invDiam }) as unknown as Node<'vec2'>
          ).toConst(),
        ),
      (c1, c2, c3, dy1, s) =>
        accum(
          (
            solveStraddle({ c1, c2, c3, xLo, dy1, s, invDiam }) as unknown as Node<'vec2'>
          ).toConst(),
        ),
    )
    return cw
  }

  const evaluateFace = Fn<[Node<'vec4'>, Node<'vec4'>, Node<'vec2'>, Node<'vec4'>], Node<'float'>>(
    ([band, bandOrigin, center, metrics]) => {
      const prep = (
        facePrep({ band, bandOrigin, center, metrics }) as unknown as Node<'vec4'>
      ).toConst()
      const info = (bandInfo({ band }) as unknown as Node<'uvec4'>).toConst()
      const cov = float(0).toVar()
      const xc = vec2(0).toVar()
      const yc = vec2(0).toVar()
      const earlyZero = bool(false).toVar()

      const evalAxis = (
        target: Node<'vec2'>,
        flip: boolean,
        bfAxis: Node<'float'>,
        orthoBf: Node<'float'>,
        rowBase: Node<'uint'>,
        axisCount: Node<'uint'>,
        orthoCount: Node<'uint'>,
        orthoHalf: Node<'float'>,
        scale16: Node<'float'>,
        rc: Node<'vec2'>,
        halfPx: Node<'float'>,
        invDiam: Node<'float'>,
        onInactive?: (bi: Node<'uint'>) => void,
      ): void => {
        const maxAxis = float(axisCount).sub(1).toConst()
        If(bfAxis.greaterThanEqual(-1e-4).and(bfAxis.lessThanEqual(maxAxis.add(1.0001))), () => {
          const bi = uint(clamp(bfAxis, 0, maxAxis)).toConst()
          const packedRow = uint(rows.element(rowBase.add(bi))).toConst()
          const cond = If(
            bandActive({
              packedRow,
              bf: orthoBf,
              halfB: orthoHalf,
              count: orthoCount,
              scale16,
              flip: bool(flip),
            }),
            () => {
              target.assign(gatherBand(packedRow, rc, halfPx, invDiam))
            },
          )
          if (onInactive) {
            cond.Else(() => {
              onInactive(bi)
            })
          }
        })
      }

      evalAxis(
        xc,
        true,
        prep.x,
        prep.y,
        info.x,
        info.z,
        info.w,
        prep.w,
        bandOrigin.w,
        center,
        metrics.x,
        metrics.z,
        (bi) => {
          If(hEarlyOut({ bfX: prep.x, bi, halfBandX: prep.z }), () => {
            earlyZero.assign(true)
          })
        },
      )

      If(earlyZero.not(), () => {
        evalAxis(
          yc,
          false,
          prep.y,
          prep.x,
          info.y,
          info.w,
          info.z,
          prep.z,
          bandOrigin.z,
          vec2(center.y, center.x.negate()),
          metrics.y,
          metrics.w,
        )
        cov.assign(combineRays({ xc, yc }))
      })

      return cov
    },
  )

  const evaluateShadow = Fn<[Node<'vec4'>, Node<'vec4'>, Node<'vec2'>], Node<'float'>>(
    ([band, bandOrigin, center]) => {
      const cov = float(0).toVar()
      const info = (bandInfo({ band }) as unknown as Node<'uvec4'>).toConst()
      const bf = center.y.mul(band.w).add(bandOrigin.x).toConst()
      const maxH = float(info.z).sub(1).toConst()
      If(bf.greaterThanEqual(-1e-4).and(bf.lessThanEqual(maxH.add(1.0001))), () => {
        const bi = uint(clamp(bf, 0, maxH)).toConst()
        const packedRow = uint(rows.element(info.x.add(bi))).toConst()
        const vx = bandOrigin.y.sub(center.x.mul(band.z)).toConst()
        If(
          bandActive({
            packedRow,
            bf: vx,
            halfB: float(1e-4),
            count: info.w,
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
              (s) => cov.addAssign(s),
              (c1, c3, dy1, dy3, s) =>
                cov.addAssign(
                  solveLinearShadowStraddle({
                    c1,
                    c3,
                    rcX: center.x,
                    dy1,
                    dy3,
                    s,
                  }) as unknown as Node<'float'>,
                ),
              (c1, c2, c3, dy1, s) =>
                cov.addAssign(
                  solveShadowStraddle({
                    c1,
                    c2,
                    c3,
                    rcX: center.x,
                    dy1,
                    s,
                  }) as unknown as Node<'float'>,
                ),
            )
          },
        )
      })
      return cov.abs().saturate()
    },
  )

  return { evaluateFace, evaluateShadow }
}
