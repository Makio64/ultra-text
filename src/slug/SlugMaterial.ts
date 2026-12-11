import { Node, type NodeBuilder, type UniformNode } from 'three/webgpu'
import {
  Fn,
  If,
  abs,
  attribute,
  dFdy,
  float,
  max,
  mix,
  step,
  uint,
  uniform,
  varying,
  varyingProperty,
  vec3,
  vec4,
} from 'three/tsl'

import {
  flatVaryingProperty,
  GlyphTextMaterial,
  runBeautyClipDiffuseColor,
  srgbAttributeToWorking,
  writeReadVarying,
  type GlyphVertexExtension,
} from '../text/GlyphTextMaterial.js'
import { resolveTextTone } from '../text/tone.js'
import { UNIFORM_EM } from '../windfoil/geometry.js'
import type { SlugStorage } from '../windfoil/storage.js'
import type { WindfoilMaterialOptions, WindfoilStorage } from '../windfoil/WindfoilMaterial.js'
import {
  createSlugCoverage,
  perBuilder,
  slugPackBands,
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
  /**
   * @internal Whether `windfoilLayer.w` carries per-layer paint kinds (`true`, default when
   * `layered: true`). Set `false` when `windfoilLayer` only supplies shared motion/size-switch
   * anchors and ordinals, omitting `vUltraWindfoilPaint` and fragment paint-kind branching.
   */
  readonly paintLayers?: boolean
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

/** Analytic, atlas-free quadratic-outline text using the dual-ray Slug coverage evaluator. */
export class SlugMaterial extends GlyphTextMaterial {
  readonly #s: UniformNode<'float', number> = uniform(0.5)
  readonly #k: boolean
  readonly #u: boolean
  readonly #c: { current?: SlugVertexClip | undefined }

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

  /** @internal */
  protected override hasFastClip(): boolean {
    return this.#k
  }

  /** @internal */
  protected override supportsBatchedKeepGlyph(): boolean {
    return false
  }

  /** @internal */
  protected override extensionClipSpace(_builder: NodeBuilder): Node<'vec4'> | null {
    const clip = this.#k ? this.#c.current : undefined
    this.#c.current = undefined
    return clip
      ? clip.clip0.add(clip.colX.mul(clip.offset.x)).add(clip.colY.mul(clip.offset.y))
      : null
  }

  constructor(options: SlugMaterialOptions) {
    const { curves, rows } = options
    const bounds = attribute<'vec4'>('windfoilBounds', 'vec4')
    const rawBand = attribute<'vec4'>('windfoilBand', 'vec4')
    const makeBandTransform = (): Node<'vec4'> =>
      vec4(rawBand.z, rawBand.w, bounds.y.negate().mul(rawBand.w), bounds.z.mul(rawBand.z))
    const hasKeep = Boolean(options.keepGlyph)
    const bandTransform = hasKeep
      ? flatVaryingProperty('vec4', 'vUltraSlugTransform')
      : varying(makeBandTransform(), 'vUltraSlugTransform').setInterpolation('flat', 'either')
    const bandData = hasKeep
      ? flatVaryingProperty('uvec4', 'vUltraSlugBands')
      : varying(slugPackBands(rawBand.xy), 'vUltraSlugBands').setInterpolation('flat', 'either')
    // Dilation rides in vUltraWindfoilPosition.z to save an inter-stage slot on Apple TBDR.
    const dilates = Boolean(resolveTextTone(options.tone)?.dilationPx)
    const posVarying = varyingProperty(dilates ? 'vec3' : 'vec2', 'vUltraWindfoilPosition')
    const glyphPosition = (dilates ? posVarying.xy : posVarying) as Node<'vec2'>
    const dilation = dilates ? (posVarying as unknown as Node<'vec3'>).z : null
    const layer = options.layered ? attribute<'vec4'>('windfoilLayer', 'vec4') : null
    const hasPaintLayers = Boolean(layer && (options.paintLayers ?? true))
    const paintVarying = hasPaintLayers
      ? hasKeep
        ? flatVaryingProperty('float', 'vUltraWindfoilPaint')
        : varying(layer!.w, 'vUltraWindfoilPaint').setInterpolation('flat', 'either')
      : null
    const clipBox: { current?: SlugVertexClip | undefined } = {}
    const setClip = (clip: SlugVertexClip): void => {
      clipBox.current = clip
    }
    const positionTarget = dilates
      ? {
          assign(pos: Node<'vec2'>, amount: Node<'float'>): void {
            ;(posVarying as Node<'vec3'>).assign(vec3(pos, amount))
          },
        }
      : (posVarying as Node<'vec2'>)
    let metaAttr: Node<'vec3'> | null = null
    let emUniform: UniformNode<'float', number> | null = null
    const baseExtension: GlyphVertexExtension = dilates
      ? (...vertex) => {
          const em = new LazyFloatNode((builder) => {
            const g = (builder as { geometry?: { hasAttribute(n: string): boolean } | null })
              .geometry
            const base =
              !g || g.hasAttribute('sdfMeta')
                ? abs(
                    (metaAttr ??= (() => {
                      const a = attribute<'vec3'>('sdfMeta', 'vec3')
                      a.getHash = () => String(a.id)
                      return a
                    })()).z,
                  )
                : (emUniform ??= uniform(0).onObjectUpdate(function (
                    this: UniformNode<'float', number>,
                    frame,
                  ) {
                    this.value = Math.abs(
                      ((frame as { object?: { geometry?: Record<symbol, unknown> } | null }).object
                        ?.geometry?.[UNIFORM_EM] as number | undefined) ?? 0,
                    )
                  }))
            return hasPaintLayers ? base.mul(step(layer!.w, 0.25)) : base
          }) as unknown as Node<'float'>
          return slugVertexExtension(
            bounds,
            positionTarget,
            { law: this.tone!.dilation, em, amount: dilation! },
            setClip,
          )(...vertex)
        }
      : slugVertexExtension(bounds, positionTarget, undefined, setClip)
    const extension: GlyphVertexExtension = hasKeep
      ? (...vertex) => {
          const out = baseExtension(...vertex)
          bandTransform.assign(makeBandTransform())
          bandData.assign(slugPackBands(rawBand.xy))
          if (paintVarying) writeReadVarying(paintVarying, layer!.w)
          return out
        }
      : baseExtension
    super(options, extension, layer ? { index: layer.z, center: layer.xy } : undefined)
    this.#k = !options.vertex
    const unclipped = (this.#u = options.clipped === false && !options.fill && !options.vertex)
    this.#c = clipBox
    this.name = 'ultra-text TSL Slug text'
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))

    const { evaluateFace, evaluateShadow } = createSlugCoverage({ curves, rows })
    const multi = Boolean(paintVarying && options.paintFunctions)
    const getDy = perBuilder<Node<'vec2'>>(() =>
      multi ? dFdy(glyphPosition).toVar() : dFdy(glyphPosition).toConst(),
    )
    const getMetrics = perBuilder<Node<'vec4'>>((builder) => {
      const m = slugPixelMetrics(glyphPosition, dilation ? getDy(builder) : undefined)
      return multi ? m.toVar() : m.toConst()
    })
    const evalFace = (builder: NodeBuilder, grown: Node<'float'> | null): Node<'float'> => {
      const m = getMetrics(builder)
      if (!grown) return evaluateFace(bandTransform, bandData, glyphPosition, m)
      const amount = max(grown, 0).toConst()
      const g = amount.mul(2).add(1).toConst()
      return evaluateFace(
        bandTransform,
        bandData,
        glyphPosition.sub(getDy(builder).mul(amount)).toConst(),
        vec4(m.xy.mul(g), m.zw.mul(float(1).div(g))).toConst(),
      )
        .mul(g)
        .saturate()
    }
    const coverageOf = (grown: Node<'float'> | null): Node<'float'> =>
      Fn<Node<'float'>>((builder) => {
        if (unclipped) return evalFace(builder, grown)
        getMetrics(builder)
        if (grown) getDy(builder)
        const cov = float(0).toVar()
        If(this.insideClip, () => {
          cov.assign(evalFace(builder, grown))
        })
        return cov
      })().toConst()
    let plainCoverage: Node<'float'> | undefined
    const getPlainCoverage = (): Node<'float'> => (plainCoverage ??= coverageOf(null))
    const shadowCoverage = new LazyFloatNode(() =>
      evaluateShadow(bandTransform, bandData, glyphPosition).toConst(),
    ) as unknown as Node<'float'>
    const tone = this.tone
    const exact = tone && dilation ? coverageOf(dilation) : getPlainCoverage()
    const tableGate = dilation ? step(0, dilation) : undefined
    const inked = (ink?: Node<'vec3'>): Node<'float'> => this.toned(exact, ink, tableGate)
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
