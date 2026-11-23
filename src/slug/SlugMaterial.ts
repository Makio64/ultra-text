import { Node, type NodeBuilder, type UniformNode } from 'three/webgpu'
import {
  Fn,
  If,
  abs,
  attribute,
  clamp,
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
  GlyphTextMaterial,
  srgbAttributeToWorking,
  type GlyphVertexExtension,
} from '../text/GlyphTextMaterial.js'
import { resolveTextTone } from '../text/tone.js'
import type { SlugStorage } from '../windfoil/storage.js'
import type { WindfoilMaterialOptions, WindfoilStorage } from '../windfoil/WindfoilMaterial.js'
import {
  createSlugCoverage,
  slugPixelMetrics,
  slugVertexExtension,
  type SlugVertexClip,
} from './coverage.js'

export interface SlugMaterialOptions
  extends
    Omit<WindfoilMaterialOptions, 'curves'>,
    Pick<SlugStorage | WindfoilStorage, 'curves' | 'rows'> {}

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

class SlugClipSpaceNode extends Node {
  static readonly type = 'UltraSlugClipSpaceNode'

  constructor(
    readonly clipBox: { current?: SlugVertexClip },
    readonly fallback: Node,
  ) {
    super('vec4')
  }

  override setup(builder: NodeBuilder): Node {
    const clip = this.clipBox.current
    const mat = builder.material as { isShadowPassMaterial?: boolean; fog?: boolean }
    if (
      clip &&
      !mat.isShadowPassMaterial &&
      !((builder as { fogNode?: Node | null }).fogNode && mat.fog)
    ) {
      return clip.clip0.add(clip.colX.mul(clip.offset.x)).add(clip.colY.mul(clip.offset.y))
    }
    return this.fallback
  }
}

/** Analytic, atlas-free quadratic-outline text using the dual-ray Slug coverage evaluator. */
export class SlugMaterial extends GlyphTextMaterial {
  readonly #sc: UniformNode<'float', number> = uniform(0.5)
  readonly #canFastClip: boolean
  readonly #clipBox: { current?: SlugVertexClip }

  get shadowCutoff(): UniformNode<'float', number> {
    return this.#sc
  }

  /** @internal */
  protected override copySubclassUniforms(target: this): void {
    target.shadowCutoff.value = this.#sc.value
  }

  /**
   * Reuses `clip0 + colX * offset.x + colY * offset.y` from the skirt pass so
   * Three skips the extra `modelViewMatrix * positionLocal` and projection matrix
   * multiply when no custom `vertex`, `keepGlyph`, fog, or shadow pass overrides it.
   */
  override setupVertex(builder: NodeBuilder): Node {
    const mvp = super.setupVertex(builder)
    return this.#canFastClip ? new SlugClipSpaceNode(this.#clipBox, mvp) : mvp
  }

  constructor(options: SlugMaterialOptions) {
    const bounds = attribute<'vec4'>('windfoilBounds', 'vec4')
    const rawBand = attribute<'vec4'>('windfoilBand', 'vec4')
    const packedCounts = uint(rawBand.y)
    const hBandCount = max(float(packedCounts.bitAnd(uint(255))), 1)
    const vBandCount = max(float(packedCounts.shiftRight(uint(8))), 1)
    const band = varying(rawBand, 'vUltraWindfoilBand').setInterpolation('flat', 'either')
    const bandOrigin = varying(
      vec4(
        bounds.y.negate().mul(rawBand.w),
        bounds.z.mul(rawBand.z),
        float(16).div(hBandCount),
        float(16).div(vBandCount),
      ),
      'vUltraSlugOrigin',
    ).setInterpolation('flat', 'either')
    const glyphPosition = varyingProperty('vec2', 'vUltraWindfoilPosition')
    const layer = options.layered ? attribute<'vec4'>('windfoilLayer', 'vec4') : null
    const paintVarying = layer
      ? varying(layer.w, 'vUltraWindfoilPaint').setInterpolation('flat', 'either')
      : null
    const dilation = resolveTextTone(options.tone)?.dilationPx
      ? varyingProperty('float', 'vUltraWindfoilDilation')
      : null
    const clipBox: { current?: SlugVertexClip } = {}
    const setClip = (clip: SlugVertexClip): void => {
      clipBox.current = clip
    }
    const extension: GlyphVertexExtension = dilation
      ? (...vertex) => {
          const meta = attribute<'vec3'>('sdfMeta', 'vec3')
          meta.getHash = () => String(meta.id)
          const em = abs(meta.z)
          return slugVertexExtension(
            bounds,
            glyphPosition,
            {
              law: this.tone!.dilation,
              em: layer ? em.mul(step(layer.w, 0.25)) : em,
              amount: dilation,
            },
            setClip,
          )(...vertex)
        }
      : slugVertexExtension(bounds, glyphPosition, undefined, setClip)
    super(options, extension, layer ? { index: layer.z, center: layer.xy } : undefined)
    this.#canFastClip = !options.vertex && !options.keepGlyph
    this.#clipBox = clipBox
    this.name = 'ultra-text TSL Slug text'
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))

    const { evaluateFace, evaluateShadow } = createSlugCoverage({
      curves: options.curves,
      rows: options.rows,
    })
    let sharedDy: Node<'vec2'> | undefined
    let sharedMetrics: Node<'vec4'> | undefined
    const getDy = (): Node<'vec2'> => (sharedDy ??= dFdy(glyphPosition).toConst())
    const getMetrics = (): Node<'vec4'> =>
      (sharedMetrics ??= slugPixelMetrics(glyphPosition, dilation ? getDy() : undefined).toConst())
    const coverageOf = (grown: Node<'float'> | null): Node<'float'> => {
      const metrics = getMetrics()
      if (!grown) return evaluateFace(band, bandOrigin, glyphPosition, metrics).toConst()
      const amount = max(grown, 0).toConst()
      const growth = amount.mul(2).add(1).toConst()
      const invGrowth = float(1).div(growth).toConst()
      const halfAndInv = vec4(metrics.xy.mul(growth), metrics.zw.mul(invGrowth)).toConst()
      const center = glyphPosition.sub(getDy().mul(amount)).toConst()
      return clamp(evaluateFace(band, bandOrigin, center, halfAndInv).mul(growth), 0, 1).toConst()
    }
    let plainCoverage: Node<'float'> | undefined
    const getPlainCoverage = (): Node<'float'> => (plainCoverage ??= coverageOf(null))
    const shadowCoverage = new LazyFloatNode(() =>
      evaluateShadow(band, bandOrigin, glyphPosition).toConst(),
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
                    (toning ? inked(this.fillNode.rgb) : own).mul(clamp(this.fillNode.a, 0, 1)),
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
        .select(float(1), clamp(this.fillNode.a, 0, 1))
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
    const clip = Fn(() => {
      clipTest.not().discard()
    })()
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
    this.maskNode = stripClip(this.maskNode!).bypass(clip)
    this.maskShadowNode = stripClip(this.maskShadowNode!).bypass(clip)
  }
}
