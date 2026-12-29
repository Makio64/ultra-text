import { PROFILE_MAX_PX } from './skirt.js'
import {
  createWindfoilCoverage,
  lazyFloat,
  perBuilder,
  windfoilPixelMetrics,
  windfoilVertexExtension,
  type WindfoilVertexClip,
} from './coverage.js'
import { UNIFORM_EM } from './geometry.js'
import type { Node, NodeBuilder, StorageBufferNode, UniformNode } from 'three/webgpu'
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
  flatVaryingProperty,
  GlyphTextMaterial,
  runBeautyClipDiffuseColor,
  srgbAttributeToWorking,
  writeReadVarying,
  type GlyphTextMaterialOptions,
  type GlyphVertexExtension,
} from '../text/GlyphTextMaterial.js'
import { resolveTextTone } from '../text/tone.js'

/** Storage buffers retained by one Windfoil outline atlas. */
export interface WindfoilStorage {
  /**
   * Per-row SoA `[q1, q3] | [q2_0, q2_1]` xy-monotone quadratic pieces (`vec4f` default,
   * or `vec2f` fallback). Each row stores its pieces by descending x-maximum, followed by
   * the same pieces by ascending x-minimum.
   */
  readonly curves: StorageBufferNode<'vec4' | 'vec2'>
  /** Six uint entries per row: start, count|allLinear, density, x-min, x-max and split bits. */
  readonly rows: StorageBufferNode<'uint'>
}

export interface WindfoilMaterialOptions extends WindfoilStorage, GlyphTextMaterialOptions {
  shadowCutoff?: number
  layered?: boolean
  /**
   * Whether `windfoilLayer.w` encodes paint kinds (colour layers / paint functions). Defaults to
   * `Boolean(layered)`. Set `false` when `windfoilLayer.xyz` only carries shared motion anchors
   * and ordinals (e.g. unlayered size-switched text) so `vUltraWindfoilPaint` and fragment
   * paint-kind branching are omitted.
   */
  readonly paintLayers?: boolean
  /** @internal Set `false` when every glyph rect lies inside its clip box and no custom fill/vertex can cross it. */
  readonly clipped?: boolean
  paintFunctions?: {
    evaluatePaint(index: Node<'uint'>, point: Node<'vec2'>, foreground: Node<'vec4'>): Node<'vec4'>
  }
}

/** Analytic, atlas-free quadratic-outline text using the Windfoil coverage integral. */
export class WindfoilMaterial extends GlyphTextMaterial {
  readonly #sc: UniformNode<'float', number> = uniform(0.5)
  readonly #canFastClip: boolean
  readonly #unclipped: boolean
  readonly #clipBox: { current?: WindfoilVertexClip | undefined }

  /** @internal Skips `vUltraTextLocal` when every glyph is unclipped and no custom hook reads it. */
  protected override needsLocalVarying(builder: NodeBuilder): boolean {
    return !this.#unclipped && super.needsLocalVarying(builder)
  }

  get shadowCutoff(): UniformNode<'float', number> {
    return this.#sc
  }

  /** @internal */
  protected override copySubclassUniforms(target: this): void {
    target.shadowCutoff.value = this.#sc.value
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
    return this.#canFastClip
  }

  /** @internal */
  protected override batchedKeep(): boolean {
    return false
  }

  /** @internal */
  protected override extensionClipSpace(_builder: NodeBuilder): Node<'vec4'> | null {
    const clip = this.#canFastClip ? this.#clipBox.current : undefined
    this.#clipBox.current = undefined
    return clip
      ? clip.clip0.add(clip.colX.mul(clip.offset.x)).add(clip.colY.mul(clip.offset.y))
      : null
  }

  constructor(options: WindfoilMaterialOptions) {
    const bounds = attribute<'vec4'>('windfoilBounds', 'vec4')
    const fragmentBounds = varying(bounds, 'vUltraWindfoilBounds').setInterpolation(
      'flat',
      'either',
    )
    // The band header's first row and row count, like the paint index below, are integers the
    // fragment truncates. Interpolated, an instance's constant can arrive a hair under itself
    // (Safari's relaxed math on Apple GPUs) and read the previous row: flat keeps them exact. Any
    // vertex of the glyph gives the same value, so `either` serves compatibility-mode devices.
    const band = varying(
      attribute<'vec4'>('windfoilBand', 'vec4'),
      'vUltraWindfoilBand',
    ).setInterpolation('flat', 'either')
    const glyphPosition = varyingProperty('vec2', 'vUltraWindfoilPosition')
    const hasKeep = Boolean(options.keepGlyph)
    const layer = options.layered ? attribute<'vec4'>('windfoilLayer', 'vec4') : null
    const hasPaintLayers = Boolean(layer && (options.paintLayers ?? true))
    const paintVarying = hasPaintLayers
      ? hasKeep
        ? flatVaryingProperty('float', 'vUltraWindfoilPaint')
        : varying(layer!.w, 'vUltraWindfoilPaint').setInterpolation('flat', 'either')
      : null
    // A tone model that dilates the outline: each glyph's dilation in pixels, below zero from
    // the size where the model stops. Its em is the font size the instance carries in
    // `sdfMeta.z` (or uniform `UNIFORM_EM` when `sdfMeta` is omitted), whose sign belongs to the
    // size switch. An instance without one, and every colour layer, reads as text of no size: the
    // outline stays where it is.
    const dilation = resolveTextTone(options.tone)?.dilationPx
      ? varyingProperty('float', 'vUltraWindfoilDilation')
      : null
    const clipBox: { current?: WindfoilVertexClip | undefined } = {}
    const setClip = (clip: WindfoilVertexClip): void => {
      clipBox.current = clip
    }
    let meta: Node<'vec3'> | null = null
    let emUniform: UniformNode<'float', number> | null = null
    const baseExtension: GlyphVertexExtension = dilation
      ? (...vertex) => {
          const em = lazyFloat((builder) => {
            const geom = (builder as { geometry?: { hasAttribute(name: string): boolean } | null })
              .geometry
            const base =
              !geom || geom.hasAttribute('sdfMeta')
                ? abs(
                    (meta ??= (() => {
                      const attr = attribute<'vec3'>('sdfMeta', 'vec3')
                      // Attribute nodes are shared by name, and the shared graph may have declared this
                      // one two wide: its own identity keeps the third component.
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
            return hasPaintLayers ? base.mul(step(layer!.w, 0.25)) : base
          })
          // The tone's uniforms exist by the time a shader function first runs.
          return windfoilVertexExtension(
            bounds,
            glyphPosition,
            {
              law: this.tone!.dilation,
              em,
              amount: dilation,
            },
            setClip,
          )(...vertex)
        }
      : windfoilVertexExtension(bounds, glyphPosition, undefined, setClip)
    const extension: GlyphVertexExtension =
      hasKeep && paintVarying
        ? (...vertex) => {
            const out = baseExtension(...vertex)
            writeReadVarying(paintVarying, layer!.w)
            return out
          }
        : baseExtension
    super(options, extension, layer ? { index: layer.z, center: layer.xy } : undefined)
    this.#canFastClip = !options.vertex
    const unclipped = (this.#unclipped =
      options.clipped === false && !options.fill && !options.vertex)
    this.#clipBox = clipBox
    this.name = 'ultra-text TSL Windfoil text'
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))

    const { evaluateFace, integrateFace, profileFace } = createWindfoilCoverage(options)
    // Share derivative variables within one NodeBuilder build, never across passes/builders.
    const multiCoverage = Boolean(paintVarying && options.paintFunctions)
    const getDy = perBuilder<Node<'vec2'>>(() =>
      multiCoverage ? dFdy(glyphPosition).toVar() : dFdy(glyphPosition).toConst(),
    )
    const getMetrics = perBuilder<Node<'vec4'>>((builder) => {
      const m = windfoilPixelMetrics(glyphPosition, dilation ? getDy(builder) : undefined)
      return multiCoverage ? m.toVar() : m.toConst()
    })
    const evalFaceCov = (builder: NodeBuilder, grown: Node<'float'> | null): Node<'float'> => {
      // Screen-space derivatives must run in uniform control flow outside `If(this.insideClip)`.
      // The integration box matches the pixel footprint's spread along each outline axis.
      const metrics = getMetrics(builder)
      if (!grown) {
        return evaluateFace(
          band,
          fragmentBounds,
          glyphPosition,
          metrics.xy,
          metrics.z.mul(metrics.w),
        )
      }
      // A box 2d pixels larger, divided by one growth: a straight edge at x pixels from
      // the centre then covers clamp(0.5 + x + d), the exact coverage of the outline moved
      // out by d. Sampled d pixels lower on screen, edges facing down keep their place
      // and edges facing up rise by 2d.
      const dy = getDy(builder)
      const amount = max(grown, 0).toConst()
      const growth = amount.mul(2).add(1).toConst()
      const size = metrics.xy.mul(growth).toConst()
      const center = glyphPosition.sub(dy.mul(amount)).toConst()
      const invArea = metrics.z.mul(metrics.w).div(growth).toConst()
      const integral = float(0).toVar('windfoilIntegral')
      // Glyphs of a few pixels use their ink profile, whatever the dilation; the test keeps the pixel's own size.
      If(
        metrics.xy
          .mul(PROFILE_MAX_PX)
          .greaterThanEqual(fragmentBounds.zw.sub(fragmentBounds.xy))
          .all(),
        () => {
          integral.assign(profileFace(band, fragmentBounds, center, size))
        },
      ).Else(() => {
        integral.assign(integrateFace(band, fragmentBounds.y, center, size))
      })
      return clamp(abs(integral.mul(invArea)), 0, 1)
    }
    const coverageOf = (grown: Node<'float'> | null): Node<'float'> =>
      Fn<Node<'float'>>((builder) => {
        const geom = (builder as { geometry?: { hasAttribute(name: string): boolean } | null })
          .geometry
        if (unclipped || (geom && !geom.hasAttribute('sdfClip'))) {
          return evalFaceCov(builder, grown)
        }
        // Evaluate metrics in uniform control flow before entering `If(this.insideClip)`.
        getMetrics(builder)
        if (grown) getDy(builder)
        const cov = float(0).toVar()
        If(this.insideClip, () => {
          cov.assign(evalFaceCov(builder, grown))
        })
        return cov
      })().toConst()
    // The exact coverage: every shadow mask, and the beauty pass of the models that keep the
    // outline as it is.
    let plainCoverage: Node<'float'> | undefined
    const getPlainCoverage = (): Node<'float'> => (plainCoverage ??= coverageOf(null))
    const shadowCoverage = lazyFloat((builder) => evalFaceCov(builder, null).toConst())
    // Beauty coverage of foreground text ink, toned from the instance colour or from a fill's
    // own colour. Colour layers, paint and every shadow mask keep the exact coverage, and
    // with `tone: false` this is that same node: the graph has no trace of the conversion.
    const tone = this.tone
    // A toned graph reads the exact coverage more than once. One local keeps the integral in
    // one place; a conditional would evaluate it again in each of its branches.
    const exact = tone ? (dilation ? coverageOf(dilation) : getPlainCoverage()) : getPlainCoverage()
    // The model's table stops where its dilation does.
    const gate = dilation ? step(0, dilation) : undefined
    const inked = (ink?: Node<'vec3'>): Node<'float'> => this.toned(exact, ink, gate)
    // Layered geometry also carries solid colour layers, which stay exact.
    const foreground = (ink?: Node<'vec3'>): Node<'float'> =>
      tone && paintVarying ? mix(exact, inked(ink), step(paintVarying, 0.25)) : inked(ink)

    if (paintVarying && options.paintFunctions) {
      // `toning` false rebuilds the exact paint, whose alpha the shadow mask keeps.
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
      // A shadow pass reads the exact paint alone, so it evaluates one paint.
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
    // Clip before the analytic coverage loops on passes that use maskNode discard (depthWrite,
    // wireframe, MRT, shadow). Beauty draws gate coverage inside `If(this.insideClip, ...)` and
    // stay discard-free. Strip the redundant outer `insideClip` from `maskNode` / `maskShadowNode`.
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
