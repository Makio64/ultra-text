import { Node, type NodeBuilder, type UniformNode } from 'three/webgpu'
import {
  Fn,
  If,
  abs,
  attribute,
  bitcast,
  dFdy,
  float,
  max,
  mix,
  step,
  uint,
  uniform,
  uvec4,
  varying,
  varyingProperty,
  vec3,
  vec4,
} from 'three/tsl'

import {
  GlyphTextMaterial,
  isBatchedGlyphGeometry,
  runBeautyClipDiffuseColor,
  srgbAttributeToWorking,
  type GlyphVertexExtension,
} from '../text/GlyphTextMaterial.js'
import { resolveTextTone } from '../text/tone.js'
import type { SlugStorage } from '../windfoil/storage.js'
import { UNIFORM_EM } from '../windfoil/geometry.js'
import type { WindfoilMaterialOptions, WindfoilStorage } from '../windfoil/WindfoilMaterial.js'
import {
  createSlugCoverage,
  perBuilder,
  slugPixelMetrics,
  slugVertexExtension,
  type SlugVertexClip,
} from './coverage.js'

export interface SlugMaterialOptions
  extends
    Omit<WindfoilMaterialOptions, 'curves'>,
    Pick<SlugStorage | WindfoilStorage, 'curves' | 'rows'> {
  /** @internal Set `false` when every glyph rect lies inside its clip box and no custom fill/vertex can cross it. */
  readonly clipped?: boolean
}

class LazyFloatNode extends Node {
  static readonly type = 'UltraTextLazyFloatNode'
  readonly #m: (builder: NodeBuilder) => Node<'float'>

  constructor(make: (builder: NodeBuilder) => Node<'float'>) {
    super('float')
    this.#m = perBuilder(make)
  }

  override setup(builder: NodeBuilder): Node<'float'> {
    return this.#m(builder)
  }
}

class SlugClipSpaceNode extends Node {
  static readonly type = 'UltraSlugClipSpaceNode'
  readonly #c: { current?: SlugVertexClip }
  readonly #f: Node

  constructor(clipBox: { current?: SlugVertexClip }, fallback: Node) {
    super('vec4')
    this.#c = clipBox
    this.#f = fallback
  }

  override setup(builder: NodeBuilder): Node {
    const clip = this.#c.current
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
    return this.#f
  }
}

/** Analytic, atlas-free quadratic-outline text using the dual-ray Slug coverage evaluator. */
export class SlugMaterial extends GlyphTextMaterial {
  readonly #s: UniformNode<'float', number> = uniform(0.5)
  readonly #k: boolean
  readonly #u: boolean
  readonly #c: { current?: SlugVertexClip }

  /** @internal Skips `vUltraTextLocal` when every glyph is unclipped and no custom hook reads it. */
  protected override needsLocalVarying(_builder: NodeBuilder): boolean {
    return !this.#u
  }

  get shadowCutoff(): UniformNode<'float', number> {
    return this.#s
  }

  /** @internal */
  protected override copySubclassUniforms(target: this): void {
    target.shadowCutoff.value = this.#s.value
  }

  /**
   * Keeps alpha-blended beauty draws discard-free on TBDR GPUs (`insideClip` gates coverage to 0),
   * while opaque cutout (`transparent: false`), depth-writing, wireframe, shadow, and
   * multiple-output draws still keep `maskNode` early discard.
   */
  override setupDiffuseColor(builder: NodeBuilder): void {
    runBeautyClipDiffuseColor(this, builder, null, () => {
      super.setupDiffuseColor(builder)
    })
  }

  /**
   * Reuses `clip0 + colX * offset.x + colY * offset.y` from the skirt pass so
   * Three skips the extra `modelViewMatrix * positionLocal` and projection matrix
   * multiply when no custom `vertex`, `keepGlyph`, fog, or shadow pass overrides it.
   */
  override setupVertex(builder: NodeBuilder): Node {
    const mvp = super.setupVertex(builder)
    return this.#k ? new SlugClipSpaceNode(this.#c, mvp) : mvp
  }

  constructor(options: SlugMaterialOptions) {
    const bounds = attribute<'vec4'>('windfoilBounds', 'vec4')
    const rawBand = attribute<'vec4'>('windfoilBand', 'vec4')
    const packedCounts = uint(rawBand.y).toConst()
    const uintMax = max as unknown as (a: Node<'uint'>, b: Node<'uint'>) => Node<'uint'>
    const hBandCount = uintMax(packedCounts.bitAnd(uint(255)), uint(1)).toConst()
    const vBandCount = uintMax(packedCounts.shiftRight(uint(8)), uint(1)).toConst()
    const hBandCountF = float(hBandCount).toConst()
    const vBandCountF = float(vBandCount).toConst()
    const hRowBase = uint(rawBand.x).toConst()
    const bandTransform = varying(
      vec4(rawBand.z, rawBand.w, bounds.y.negate().mul(rawBand.w), bounds.z.mul(rawBand.z)),
      'vUltraSlugTransform',
    ).setInterpolation('flat', 'either')
    const bandData = varying(
      uvec4(
        hRowBase.bitOr(hBandCount.sub(1).shiftLeft(24)),
        hRowBase.add(hBandCount).bitOr(vBandCount.sub(1).shiftLeft(24)),
        bitcast(float(16).div(hBandCountF), 'uint') as unknown as Node<'uint'>,
        bitcast(float(16).div(vBandCountF), 'uint') as unknown as Node<'uint'>,
      ),
      'vUltraSlugBands',
    ).setInterpolation('flat', 'either')
    const dilationEnabled = Boolean(resolveTextTone(options.tone)?.dilationPx)
    const posVarying = varyingProperty(dilationEnabled ? 'vec3' : 'vec2', 'vUltraWindfoilPosition')
    const glyphPosition = (dilationEnabled ? posVarying.xy : posVarying) as Node<'vec2'>
    const dilation = dilationEnabled ? (posVarying as unknown as Node<'vec3'>).z : null
    const layer = options.layered ? attribute<'vec4'>('windfoilLayer', 'vec4') : null
    const paintVarying = layer
      ? varying(layer.w, 'vUltraWindfoilPaint').setInterpolation('flat', 'either')
      : null
    const clipBox: { current?: SlugVertexClip } = {}
    const setClip = (clip: SlugVertexClip): void => {
      clipBox.current = clip
    }
    const positionTarget = dilationEnabled
      ? {
          assign(pos: Node<'vec2'>, amount: Node<'float'>): void {
            ;(posVarying as Node<'vec3'>).assign(vec3(pos, amount))
          },
        }
      : (posVarying as Node<'vec2'>)
    let meta: Node<'vec3'> | null = null
    let emUniform: UniformNode<'float', number> | null = null
    const extension: GlyphVertexExtension = dilationEnabled
      ? (...vertex) => {
          const em = new LazyFloatNode((builder) => {
            const geom = (builder as { geometry?: { hasAttribute(name: string): boolean } | null })
              .geometry
            const base =
              !geom || geom.hasAttribute('sdfMeta')
                ? abs(
                    (meta ??= (() => {
                      const attr = attribute<'vec3'>('sdfMeta', 'vec3')
                      attr.getHash = () => String(attr.id)
                      return attr
                    })()).z,
                  )
                : (emUniform ??= uniform(0).onObjectUpdate(function (
                    this: UniformNode<'float', number>,
                    frame,
                  ) {
                    const g = (frame as { object?: { geometry?: Record<symbol, unknown> } | null })
                      .object?.geometry
                    this.value = Math.abs((g?.[UNIFORM_EM] as number | undefined) ?? 0)
                  }))
            return layer ? base.mul(step(layer.w, 0.25)) : base
          }) as unknown as Node<'float'>
          return slugVertexExtension(
            bounds,
            positionTarget,
            {
              law: this.tone!.dilation,
              em,
              amount: dilation!,
            },
            setClip,
          )(...vertex)
        }
      : slugVertexExtension(bounds, positionTarget, undefined, setClip)
    super(options, extension, layer ? { index: layer.z, center: layer.xy } : undefined)
    this.#k = !options.vertex && !options.keepGlyph
    const unclipped = (this.#u = options.clipped === false && !options.fill && !options.vertex)
    this.#c = clipBox
    this.name = 'ultra-text TSL Slug text'
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))

    const { evaluateFace, evaluateShadow } = createSlugCoverage({
      curves: options.curves,
      rows: options.rows,
    })
    // Share derivative variables within one NodeBuilder build, never across passes/builders.
    const multiCoverage = Boolean(paintVarying && options.paintFunctions)
    const getDy = perBuilder<Node<'vec2'>>(() =>
      multiCoverage ? dFdy(glyphPosition).toVar() : dFdy(glyphPosition).toConst(),
    )
    const getMetrics = perBuilder<Node<'vec4'>>((builder) => {
      const m = slugPixelMetrics(glyphPosition, dilation ? getDy(builder) : undefined)
      return multiCoverage ? m.toVar() : m.toConst()
    })
    const evalFaceCov = (builder: NodeBuilder, grown: Node<'float'> | null): Node<'float'> => {
      // Screen-space derivatives must run in uniform control flow outside `If(this.insideClip)`.
      const metrics = getMetrics(builder)
      if (!grown) {
        return evaluateFace(bandTransform, bandData, glyphPosition, metrics)
      }
      const dy = getDy(builder)
      const amount = max(grown, 0).toConst()
      const growth = amount.mul(2).add(1).toConst()
      const invGrowth = float(1).div(growth).toConst()
      const halfAndInv = vec4(metrics.xy.mul(growth), metrics.zw.mul(invGrowth)).toConst()
      const center = glyphPosition.sub(dy.mul(amount)).toConst()
      return evaluateFace(bandTransform, bandData, center, halfAndInv).mul(growth).saturate()
    }
    const coverageOf = (grown: Node<'float'> | null): Node<'float'> =>
      Fn<Node<'float'>>((builder) => {
        if (unclipped) return evalFaceCov(builder, grown)
        // Evaluate metrics in uniform control flow before entering `If(this.insideClip)`.
        getMetrics(builder)
        if (grown) getDy(builder)
        const cov = float(0).toVar()
        If(this.insideClip, () => {
          cov.assign(evalFaceCov(builder, grown))
        })
        return cov
      })().toConst()
    let plainCoverage: Node<'float'> | undefined
    const getPlainCoverage = (): Node<'float'> => (plainCoverage ??= coverageOf(null))
    const shadowCoverage = new LazyFloatNode(() =>
      evaluateShadow(bandTransform, bandData, glyphPosition).toConst(),
    ) as unknown as Node<'float'>
    const tone = this.tone
    const exact = tone ? (dilation ? coverageOf(dilation) : getPlainCoverage()) : getPlainCoverage()
    const gate = dilation ? step(0, dilation) : undefined
    const inked = (ink?: Node<'vec3'>): Node<'float'> => this.toned(exact, ink, gate)
    const foreground = (ink?: Node<'vec3'>): Node<'float'> =>
      tone && paintVarying ? mix(exact, inked(ink), step(paintVarying, 0.25)) : inked(ink)

    if (paintVarying && options.paintFunctions) {
      const painted = (toning: boolean): Node<'vec4'> =>
        Fn<Node<'vec4'>>(() => {
          const own = toning ? exact : getPlainCoverage()
          const result = (
            vec4(this.colorVarying.rgb, own).toVar() as unknown as {
              setAssignable(value: boolean): Node<'vec4'>
            }
          ).setAssignable(true)
          If(own.greaterThan(0), () => {
            If(paintVarying.greaterThanEqual(2), () => {
              const encoded = options.paintFunctions!.evaluatePaint(
                uint(paintVarying.sub(2)),
                glyphPosition,
                vec4(0),
              )
              result.assign(
                vec4(
                  srgbAttributeToWorking(vec3(encoded.rgb.div(max(encoded.a, 1e-6)))),
                  encoded.a.mul(own),
                ),
              )
            }).ElseIf(paintVarying.lessThan(0.5), () => {
              if (this.fillNode)
                result.assign(
                  vec4(
                    this.fillNode.rgb,
                    (toning ? inked(this.fillNode.rgb) : own).mul(this.fillNode.a.saturate()),
                  ),
                )
              else if (toning) result.assign(vec4(this.colorVarying.rgb, inked()))
            })
          })
          return result
        })()
      const exactPaint = painted(false)
      this.applyCoverage(
        exact,
        exactPaint.a,
        this.shadowCutoff,
        tone ? painted(true) : exactPaint,
        !!tone,
      )
    } else if (paintVarying && this.fillNode) {
      const solid = paintVarying.greaterThan(0.5).toConst()
      const opacity = solid
        .select(float(1), this.fillNode.a.saturate())
        .context({ uniformFlow: true })
        .toConst()
      const beautyAlpha = (tone ? foreground(this.fillNode.rgb) : getPlainCoverage())
        .mul(opacity)
        .toConst()
      this.applyCoverage(
        beautyAlpha,
        shadowCoverage.mul(opacity).toConst(),
        this.shadowCutoff,
        vec4(
          solid.select(this.colorVarying.rgb, this.fillNode.rgb).context({ uniformFlow: true }),
          beautyAlpha,
        ),
        !!tone,
      )
    } else {
      this.applyCoverage(
        foreground(this.fillNode?.rgb),
        shadowCoverage,
        this.shadowCutoff,
        undefined,
        !!tone,
      )
    }
    const clipTest = this.insideClip
    const stripClip = (node: Node): Node<'bool'> => {
      const op = node as unknown as {
        isOperatorNode?: boolean
        op?: string
        aNode?: Node
        bNode?: Node
      }
      if (!op.isOperatorNode || op.op !== '&&') return node as Node<'bool'>
      if (op.aNode === clipTest) return op.bNode as Node<'bool'>
      const left = stripClip(op.aNode!)
      return left === op.aNode ? (node as Node<'bool'>) : left.and(op.bNode as Node<'bool'>)
    }
    const clip = unclipped
      ? null
      : Fn(() => {
          clipTest.not().discard()
        })()
    const patchMask = (n: Node | null): Node<'bool'> | null =>
      n && ((clip ? stripClip(n).bypass(clip) : stripClip(n)) as unknown as Node<'bool'>)
    this.maskNode = patchMask(this.maskNode)!
    this.maskShadowNode = patchMask(this.maskShadowNode)
  }
}
