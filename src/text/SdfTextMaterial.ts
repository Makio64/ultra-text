import {
  Color,
  LinearFilter,
  NearestFilter,
  Node,
  Vector2,
  type ColorRepresentation,
  type NodeBuilder,
  type Texture,
  type UniformNode,
} from 'three/webgpu'
import {
  attribute,
  clamp,
  dFdx,
  dFdy,
  dot,
  float,
  getCurrentStack,
  max,
  min,
  mix,
  saturate,
  setCurrentStack,
  smoothstep,
  stack,
  step,
  texture,
  uniform,
  varying,
  varyingProperty,
  vec2,
  vec3,
  vec4,
} from 'three/tsl'

import type {
  SdfColorLayer,
  SdfDropShadowOptions,
  SdfOutlineOptions,
  SdfTextQuality,
} from '../types.js'
import {
  blendsWithoutDiscard,
  GlyphTextMaterial,
  runBeautyClipDiffuseColor,
  type GlyphTextMaterialOptions,
  type GlyphPaintExtension,
} from './GlyphTextMaterial.js'

// Effect composition and atlas-cell clamping adapted from pmndrs/glyph (MIT).
// Copyright (c) 2026 Poimandres. See THIRD_PARTY_NOTICES.md and licenses/GLYPH-MIT.txt.

export interface SdfTextMaterialOptions extends GlyphTextMaterialOptions {
  /** Companion colour band from SdfAtlas; omitted keeps the original shader graph. */
  colorLayer?: SdfColorLayer
  outline?: SdfOutlineOptions | undefined
  dropShadow?: SdfDropShadowOptions | undefined
  /** The single-channel distance-field texture, from `SdfAtlas.texture`. */
  atlas: Texture
  /** Atlas width in texels, from `SdfAtlas.width`. */
  atlasWidth: number
  /** Atlas height in texels, from `SdfAtlas.height`. */
  atlasHeight: number
  /** Distance-field pixel range, from `SdfAtlas.pxRange`. */
  pxRange: number
  /** Font size of the atlas bake in texels, from `SdfAtlas.bakeSize`. Defaults to `96`. */
  bakeSize?: number
  /**
   * First texel row of the atlas's monochrome shapes, from `SdfAtlas.shapeTop`: glyphs from
   * that row down keep their baked coverage where text takes a tone. Defaults to none.
   */
  shapeTop?: number | undefined
  /**
   * SDF contour in the atlas encoding. Defaults to `0.5`, the baked outline; colour glyphs
   * then keep `0.515`, which hides the faint shading around some emoji strikes.
   */
  threshold?: number
  /** Coverage required by the shadow silhouette. Defaults to `0.5`. */
  shadowCutoff?: number
  /** `'high'` adds four derivative-offset samples. Defaults to `'standard'`. */
  quality?: SdfTextQuality
  /** Extra weight in screen pixels for glyphs under 16 pixels per em. Defaults to `0`. */
  stemDarkening?: number
  /**
   * @internal Draws the outline ring and drop shadow alone, under analytic text drawn after
   * it with the same coverage: the underlay of the Windfoil and Slug backends. Needs an
   * outline or a drop shadow.
   */
  underlay?: boolean
}

type GlyphGeometry = { hasAttribute(name: string): boolean } | null

/**
 * Whether minified text samples the atlas's mipmaps, whose texels blur the field beyond the
 * support box of a slot: about a pixel of faint halo around small glyphs, which only whole
 * quads keep.
 */
const blurred = (atlas: Texture): boolean =>
  atlas.minFilter !== LinearFilter &&
  atlas.minFilter !== NearestFilter &&
  (atlas.generateMipmaps || atlas.mipmaps.length > 1)

/**
 * The position graph, with the geometry of the build it is set up in handed over first: the
 * vertex extension is JavaScript run while the graph is set up, and reads the attributes there.
 */
class GeometryProbeNode extends Node {
  static readonly type = 'UltraTextGeometryProbeNode'

  constructor(
    readonly positionNode: Node,
    readonly probe: (geometry: GlyphGeometry, builder: NodeBuilder) => void,
  ) {
    super()
  }

  override getNodeType(builder: NodeBuilder): string {
    return this.positionNode.getNodeType(builder)
  }

  override setup(builder: NodeBuilder): Node {
    this.probe((builder as { geometry?: GlyphGeometry }).geometry ?? null, builder)
    return this.positionNode
  }
}

/** Retained single-channel SDF text with TSL motion, clipping, and shadows. */
export class SdfTextMaterial extends GlyphTextMaterial {
  readonly #th: UniformNode<'float', number> = uniform(0.5)
  readonly #sc: UniformNode<'float', number> = uniform(0.5)
  readonly #sd: UniformNode<'float', number> = uniform(0)
  readonly #ur: UniformNode<'vec2', Vector2> = uniform(new Vector2())
  readonly #vc: boolean
  readonly #rl: boolean
  readonly quality: SdfTextQuality

  get threshold(): UniformNode<'float', number> {
    return this.#th
  }
  get shadowCutoff(): UniformNode<'float', number> {
    return this.#sc
  }
  get stemDarkening(): UniformNode<'float', number> {
    return this.#sd
  }
  get unitRange(): UniformNode<'vec2', Vector2> {
    return this.#ur
  }

  /** @internal */
  protected override copySubclassUniforms(target: this): void {
    target.threshold.value = this.#th.value
    target.shadowCutoff.value = this.#sc.value
    target.stemDarkening.value = this.#sd.value
  }

  /** @internal Skips `vUltraTextLocal` when vertex clipping covers the clip and fills do not read it. */
  protected override needsLocalVarying(builder: NodeBuilder): boolean {
    return !(this.#vc && !this.#rl && blendsWithoutDiscard(this, builder))
  }

  /**
   * Keeps beauty alpha-blended draws discard-free on TBDR GPUs (`insideClip` gates `colorNode.a`
   * to 0 unless already clipped in vertex), while depth-writing, wireframe, shadow, and
   * multiple-output passes keep `maskNode` early discard.
   */
  override setupDiffuseColor(builder: NodeBuilder): void {
    runBeautyClipDiffuseColor(this, builder, this.#vc ? null : this.insideClip, () => {
      super.setupDiffuseColor(builder)
    })
  }

  constructor(options: SdfTextMaterialOptions) {
    const outline = options.outline
    const shadow = options.dropShadow
    const width = outline ? (outline.width ?? 1) : 0
    const offsetX = shadow ? (shadow.offsetX ?? 2) : 0
    const offsetY = shadow ? (shadow.offsetY ?? -2) : 0
    const outlineOpacity = outline?.opacity ?? 1
    const shadowOpacity = shadow?.opacity ?? 0.5
    const outlineBlur = outline ? (outline.blur ?? 0) : 0
    const shadowBlur = shadow ? (shadow.blur ?? 0) : 0
    if (
      ![width, offsetX, offsetY, outlineOpacity, shadowOpacity, outlineBlur, shadowBlur].every(
        Number.isFinite,
      ) ||
      width < 0 ||
      outlineBlur < 0 ||
      shadowBlur < 0
    ) {
      throw new RangeError(
        'SdfTextMaterial: effects require finite values and non-negative outline width and blur',
      )
    }
    const effects = outline !== undefined || shadow !== undefined
    // Whether quads may shrink to their glyphs' support boxes (`sdfTrim`): effect quads reach
    // past the cell, run motion's vertex buffer leaves none for the trim, and mipmaps blur the
    // field past the box.
    const trimmable =
      !effects &&
      !(options.runMotion ?? options.textShaping === 'browser') &&
      !blurred(options.atlas)
    const glyphUvRect = attribute<'vec4'>('sdfUvRect', 'vec4')
    const uvVarying = varyingProperty('vec2', 'vUltraSdfUv')
    const uvBounds = effects ? varyingProperty('vec4', 'vUltraSdfUvBounds') : null
    const uvPerLocal = effects ? varyingProperty('vec2', 'vUltraSdfUvPerLocal') : null
    const layer = options.colorLayer
    const inBand = layer ? varyingProperty('float', 'vUltraColorGlyph') : null
    const bandTop = layer ? uniform((layer.top + 0.5) / options.atlasHeight) : null
    const bandMap = layer
      ? uniform(new Vector2(options.atlasHeight / layer.height, layer.top / layer.height))
      : null
    // Monochrome shapes keep their baked coverage where text takes a tone. Their rows lie
    // below the text and above the colour band, from the one the atlas names; a texture from
    // `buildSdfAtlas` repeats it for a caller that passes no `shapeTop`. Only a toned shader
    // whose atlas carries monochrome shapes emits the flag, flat from `either` vertex like
    // GlyphTextMaterial's; when `shapeTop` is undefined no `vUltraShapeGlyph` varying or
    // fragment mix is emitted.
    const shapeTop: unknown = options.shapeTop ?? options.atlas.userData['ultraShapeTop']
    const shaped = typeof shapeTop === 'number'
    const inShapes =
      options.tone !== false && shaped
        ? varying(
            step(
              uniform((shapeTop + 0.5) / options.atlasHeight),
              min(glyphUvRect.y, glyphUvRect.w),
            ),
            'vUltraShapeGlyph',
          ).setInterpolation('flat', 'either')
        : null
    const paint: GlyphPaintExtension | undefined = layer
      ? (css) => {
          const halfTexel = vec2(0.5 / options.atlasWidth, 0.5 / options.atlasHeight)
          const safeUv = uvBounds
            ? clamp(uvVarying, uvBounds.xy.add(halfTexel), uvBounds.zw.sub(halfTexel))
            : uvVarying
          const bandUv = vec2(safeUv.x, safeUv.y.mul(bandMap!.x).sub(bandMap!.y))
          const sample = texture(layer.texture, bandUv)
          const scale = vec2(1, bandMap!.x)
          const texel = (
            uvBounds ? sample.grad(dFdx(uvVarying).mul(scale), dFdy(uvVarying).mul(scale)) : sample
          ).toConst()
          const glyph = step(0.5, inBand!).toConst()
          const weight = texel.a.mul(glyph).toConst()
          return { rgb: css.mul(weight.oneMinus()).add(texel.rgb.mul(glyph)), weight }
        }
      : undefined
    // Set once constructed and per build, before the vertex extension below runs.
    const built: {
      material?: SdfTextMaterial
      geometry?: GlyphGeometry
      cast?: boolean
      clipInVertex?: boolean
    } = {}
    super(
      options,
      (quad, rect, position, _depth, motionScale, fillUv) => {
        inBand?.assign(step(bandTop!, min(glyphUvRect.y, glyphUvRect.w)))
        const uvSpan = glyphUvRect.zw.sub(glyphUvRect.xy)
        if (uvBounds && uvPerLocal) {
          const size = rect.zw.sub(rect.xy).max(1e-6)
          const blurPad = Math.max(outlineBlur, shadowBlur)
          const padding = vec2(
            width + blurPad + Math.abs(offsetX),
            width + blurPad + Math.abs(offsetY),
          )
          const extra = quad.mul(2).sub(1).mul(padding)
          uvPerLocal.assign(uvSpan.div(size))
          uvBounds.assign(
            vec4(min(glyphUvRect.xy, glyphUvRect.zw), max(glyphUvRect.xy, glyphUvRect.zw)),
          )
          const expandedQuad = quad.add(extra.div(size))
          fillUv?.assign(expandedQuad)
          uvVarying.assign(glyphUvRect.xy.add(uvSpan.mul(expandedQuad)))
          return position.add(options.motion === false ? extra : extra.mul(motionScale))
        }
        const material = built.material
        const hasTrim = !!(
          material &&
          built.geometry?.hasAttribute('sdfTrim') &&
          !blurred(options.atlas)
        )
        const clipInVertex = built.clipInVertex === true
        if (hasTrim || clipInVertex) {
          const span = hasTrim ? uvSpan.toConst() : uvSpan
          let trimLimits: Node<'vec4'> | null = null
          let inside: Node<'bool'> | null = null
          if (hasTrim) {
            // Most of a glyph's quad is empty field, which every fragment there samples to no
            // coverage. `sdfTrim` is the slot's support box in the order and units of the UV
            // rect, the macOS rise included: the quad shrinks to it, in quad units. A box outside
            // this instance's slot (a UV rect rewritten to another glyph) leaves the whole quad.
            // 'high' samples a quarter pixel around each fragment: half the field's range more
            // covers that down to about 6 pixels per em at the default bake.
            const trim = attribute<'vec4'>('sdfTrim', 'vec4')
            const bounds = trim.sub(glyphUvRect.xyxy).div(vec4(span, span)).toConst()
            const sum = bounds.xy.add(bounds.zw).sub(1).abs().toConst()
            inside = max(sum.x, sum.y).lessThan(1)
            const reach =
              !built.cast && material.quality === 'high'
                ? material.unitRange.mul(0.5).div(span.abs()).toConst()
                : null
            const rawTrimLimits = saturate(reach ? bounds.add(vec4(reach.negate(), reach)) : bounds)
            trimLimits = clipInVertex ? rawTrimLimits : rawTrimLimits.toConst()
          }
          const rectSpan = clipInVertex ? rect.zw.sub(rect.xy).toConst() : rect.zw.sub(rect.xy)
          let trimmed: Node<'vec2'>
          if (clipInVertex) {
            const safeRectSpan = rectSpan.max(1e-6).toConst()
            const clipBounds = attribute<'vec4'>('sdfClip', 'vec4')
              .sub(rect.xyxy)
              .div(vec4(safeRectSpan, safeRectSpan))
              .toConst()
            const effTrim =
              trimLimits && inside
                ? inside
                    .select(trimLimits, vec4(0, 0, 1, 1))
                    .context({ uniformFlow: true })
                    .toConst()
                : null
            const lo = saturate(effTrim ? max(effTrim.xy, clipBounds.xy) : clipBounds.xy).toConst()
            const hi = max(lo, saturate(effTrim ? min(effTrim.zw, clipBounds.zw) : clipBounds.zw))
            trimmed = mix(lo, hi, quad).toConst()
          } else {
            trimmed = inside!
              .select(mix(trimLimits!.xy, trimLimits!.zw, quad), quad)
              .context({ uniformFlow: true })
              .toConst()
          }
          fillUv?.assign(trimmed)
          uvVarying.assign(glyphUvRect.xy.add(span.mul(trimmed)))
          // The quad's own size times the motion's scale: exact for every motion mode, whose
          // centre stays the untrimmed rect's.
          if (options.motion === false) return rect.xy.add(rectSpan.mul(trimmed))
          const step = rectSpan.mul(trimmed.sub(quad))
          return position.add(step.mul(motionScale))
        }
        uvVarying.assign(glyphUvRect.xy.add(uvSpan.mul(quad)))
      },
      undefined,
      paint,
    )
    built.material = this
    this.#vc = options.motion === false && !effects && !options.vertex
    let readsLocal = false
    this.fillNode?.traverse((node) => {
      if ('name' in node && node.name === 'vUltraTextLocal') readsLocal = true
    })
    this.#rl = readsLocal
    // Where quads may be trimmed, the geometry decides: a custom geometry without `sdfTrim`
    // keeps the whole quads and the vertex stage it always had. Glyph geometry with run motion
    // has none. A shadow map samples each fragment's own UV, so its quads keep to the support
    // box itself.
    if (trimmable || this.#vc) {
      const graph = this.positionNode!
      this.positionNode = new GeometryProbeNode(graph, (geometry, builder) => {
        built.geometry = geometry
        built.cast = false
        built.clipInVertex = this.#vc && blendsWithoutDiscard(this, builder)
      })
      this.castShadowPositionNode = new GeometryProbeNode(graph, (geometry) => {
        built.geometry = geometry
        built.cast = true
        built.clipInVertex = false
      })
    }
    this.name = 'ultra-text TSL runtime SDF text'
    this.threshold.value = options.threshold ?? 0.5
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))
    this.stemDarkening.value = Math.max(0, options.stemDarkening ?? 0)
    this.quality = options.quality ?? 'standard'
    this.unitRange.value.set(
      options.pxRange / options.atlasWidth,
      options.pxRange / options.atlasHeight,
    )

    // Texels per pixel along each atlas axis: one over the length of that axis's screen
    // gradient, as Windfoil's pixel box measures it. `fwidth()` is the footprint's bounding box,
    // which reads text turned in its plane up to √2 smaller than it is: a wider ramp, and a
    // stem darkening and tone size gate that moved with the angle. Axis-aligned text gets the
    // same value. Each derivative is its own node, so the shader gains no local and the vertex
    // stage, which shares their numbering, keeps its text.
    // The floor only guards a zero footprint. A larger one, such as 1e-5 on the gradient, capped
    // the range once a texel spanned more than 1e5 / atlasWidth pixels and blurred magnified
    // edges over several pixels, unevenly on a non-square atlas.
    const uvDxFull = uvBounds ? dFdx(uvVarying).toConst() : null
    const uvDyFull = uvBounds ? dFdy(uvVarying).toConst() : null
    const squared = (derivative: typeof dFdx) => derivative(uvVarying).mul(derivative(uvVarying))
    // Colour glyphs sit a little inside the default contour; an explicit threshold moves both.
    const contour = inBand
      ? this.threshold.add(inBand.mul(uniform(options.threshold === undefined ? 0.015 : 0)))
      : this.threshold
    // A slot of the colour band can hold text beside its colour ink, as a shaped line does
    // beside its emoji. The beauty pass therefore tells the two apart per fragment, by the
    // band's own alpha: 1 around colour ink, 0 around foreground ink. Shadow maps keep the
    // row flag.
    const colour = layer ? this.colorWeight : null
    const inkContour = colour
      ? this.threshold.add(colour.mul(uniform(options.threshold === undefined ? 0.015 : 0)))
      : contour
    // 1 where the baked coverage is kept: a shape's rows or colour ink.
    const exact =
      colour && inShapes && inBand
        ? max(inShapes.mul(inBand.oneMinus()), colour)
        : (colour ?? inShapes)
    const tone = this.tone
    // Effect quads reach past the glyph's cell; samples there read nothing.
    const insideCell = (sampleUv: Node<'vec2'>, bounds: Node<'vec4'>): Node<'bool'> =>
      sampleUv.x
        .greaterThanEqual(bounds.x)
        .and(sampleUv.y.greaterThanEqual(bounds.y))
        .and(sampleUv.x.lessThanEqual(bounds.z))
        .and(sampleUv.y.lessThanEqual(bounds.w))
    // The atlas texel under one sample, read with the glyph's own footprint.
    const fieldAt = (sampleUv: Node<'vec2'>, useHoistedGrad = true): Node<'float'> => {
      const halfTexel = vec2(0.5 / options.atlasWidth, 0.5 / options.atlasHeight)
      const safeUv = uvBounds
        ? clamp(sampleUv, uvBounds.xy.add(halfTexel), uvBounds.zw.sub(halfTexel))
        : sampleUv
      const sample = texture(options.atlas, safeUv)
      // Clamping changes the implicit derivatives at a cell boundary. Preserve
      // the original footprint so mip/anisotropic filtering cannot form seams.
      return (
        useHoistedGrad && uvDxFull && uvDyFull
          ? sample.grad(uvDxFull, uvDyFull)
          : uvBounds
            ? sample.grad(dFdx(uvVarying), dFdy(uvVarying))
            : sample
      ).r
    }
    // One pixel of linear ramp across the contour: the coverage of a straight edge. Colour
    // glyphs keep the eased ramp, whose shorter foot hides the ink colour around their texels.
    const contourAt = (
      field: Node<'float'>,
      ramp: Node<'float'>,
      eased: Node<'float'> | null = colour ?? inBand,
      slope: Node<'float'>,
    ): Node<'float'> => {
      const across = slope.mul(field).add(ramp)
      const linear = saturate(across)
      return eased ? mix(linear, smoothstep(0, 1, across), eased) : linear
    }
    const distanceCoverage = (
      sampleUv: Node<'vec2'>,
      ramp: Node<'float'>,
      eased: Node<'float'> | null = colour ?? inBand,
      slope: Node<'float'>,
      useHoistedGrad = true,
    ): Node<'float'> => {
      const alpha = contourAt(fieldAt(sampleUv, useHoistedGrad), ramp, eased, slope)
      return uvBounds ? insideCell(sampleUv, uvBounds).select(alpha, 0) : alpha
    }
    const average = (taps: readonly Node<'float'>[]): Node<'float'> =>
      taps.length === 1 ? taps[0]! : taps[0]!.add(taps[1]!).add(taps[2]!).add(taps[3]!).mul(0.25)

    // Builds ramp parameters in the active TSL stack (`hoistEffects`: `.toVar()` inside an
    // active `stack()` evaluates once in uniform flow before any `insideCell` branch, keeping
    // effects shaders free of per-tap derivative/ramp duplication; non-effects keeps `.toConst()`).
    const buildRampParams = (hoistEffects: boolean, withBeauty: boolean) => {
      const local = (node: Node<'float'>): Node<'float'> =>
        hoistEffects || effects ? node.toVar() : node.toConst()
      const screenTextureSizeRaw = (
        hoistEffects && uvDxFull && uvDyFull
          ? uvDxFull.mul(uvDxFull).add(uvDyFull.mul(uvDyFull))
          : squared(dFdx).add(squared(dFdy))
      )
        .max(1e-18)
        .inverseSqrt()
      const screenTextureSize = hoistEffects ? screenTextureSizeRaw.toVar() : screenTextureSizeRaw
      const screenPxRange = local(max(dot(this.unitRange, screenTextureSize).mul(0.5), 1))
      const rawStemBoost = this.stemDarkening.mul(saturate(float(2).sub(screenPxRange)))
      // On the default static non-effects non-layer standard path, stemBoost and castRamp each have
      // a single consumer, so omitting their VarNode wrappers trims NodeBuilder graph depth.
      const singleUseScalar =
        options.motion === false &&
        !effects &&
        !hoistEffects &&
        !inBand &&
        !this.tone?.dilates &&
        this.quality !== 'high'
      const stemBoost = singleUseScalar
        ? rawStemBoost
        : local(inBand ? rawStemBoost.mul(inBand.oneMinus()) : rawStemBoost)
      const rampAtEmptyField = (
        edge: Node<'float'>,
        lift: Node<'float'> = stemBoost,
        steep?: Node<'float'>,
        scale: number | Node<'float'> = 1,
        skipLocal = false,
      ) => {
        const expr = min(
          scale === 1
            ? steep
              ? steep.mul(lift.sub(screenPxRange.mul(edge))).add(0.5)
              : lift.add(0.5).sub(screenPxRange.mul(edge))
            : steep
              ? steep
                  .mul(lift.sub(screenPxRange.mul(edge)))
                  .mul(scale)
                  .add(0.5)
              : lift.sub(screenPxRange.mul(edge)).mul(scale).add(0.5),
          0,
        )
        return skipLocal ? expr : local(expr)
      }
      const castRamp = rampAtEmptyField(contour, stemBoost, undefined, 1, singleUseScalar)
      if (!withBeauty) {
        return {
          local,
          screenPxRange,
          rampAtEmptyField,
          castRamp,
        }
      }
      // macOS font smoothing, for text ink below the size where the browser stops applying it:
      // the outline grows by d = min(dilationEm ems, dilationPx pixels) to each side, by 2 d
      // upwards and not at all downwards, which is a dilation by d and a rise by d. `smoothed`
      // is 1 where that holds, `rise` is d in screen pixels. Other models add no node here.
      let smoothed: Node<'float'> | undefined
      let rise: Node<'float'> | undefined
      if (tone?.dilates) {
        const emPx = screenPxRange
          .mul(uniform((options.bakeSize ?? 96) / options.pxRange))
          .toConst()
        const small = step(tone.dilation.z, emPx).oneMinus()
        smoothed = local(exact ? small.mul(exact.oneMinus()) : small)
        rise = local(min(emPx.mul(tone.dilation.x), tone.dilation.y).mul(smoothed))
      }
      // The ramp input where the field saturates to 0, the empty rest of the atlas cell, capped
      // at the ramp's foot so that background keeps exactly zero coverage. Uncapped, a glyph a
      // few pixels tall lifted its whole quad to ~3% alpha through stem darkening, and an outline
      // near the range limit to over a third; the mask then kept every fragment of the quad.
      // `lift` moves the contour outwards by that many screen pixels.
      const rawTapScale: number | Node<'float'> =
        this.quality === 'high'
          ? local(
              max(
                clamp(
                  min(
                    this.unitRange.x.mul(screenTextureSize.x),
                    this.unitRange.y.mul(screenTextureSize.y),
                  )
                    .sub(2.9)
                    .mul(10),
                  0,
                  1,
                ),
                clamp(float(3.2).sub(screenPxRange).mul(0.8), 0, 1),
              ).add(1),
            )
          : 1
      const tapScale: number | Node<'float'> =
        typeof rawTapScale === 'number'
          ? rawTapScale
          : colour
            ? local(mix(rawTapScale, float(1), colour))
            : rawTapScale
      // Shadow maps keep the baked contour; only the beauty contour is dilated. A distance field
      // has one offset for every edge: d, which is exact on upright and level strokes.
      const lift = rise ? stemBoost.add(rise) : stemBoost
      // The field reaches zero screenPxRange / 2 pixels outside the contour. Where that is less
      // than the half pixel of ramp plus the dilation, the ramp steepens so that it still starts
      // at the empty field and its middle still lies `rise` outside: s / (s - 2 rise) for s.
      const invClamp = rise
        ? local(float(1).div(clamp(screenPxRange.sub(rise.mul(2)), 0.25, 1)))
        : undefined
      const inkSlope = invClamp ? local(screenPxRange.mul(invClamp)) : undefined
      const beautySlope =
        tapScale === 1
          ? (inkSlope ?? screenPxRange)
          : local((inkSlope ?? screenPxRange).mul(tapScale))
      const fillRamp =
        rise || colour || tapScale !== 1
          ? rampAtEmptyField(inkContour, lift, invClamp, tapScale)
          : castRamp
      const uvDxRaw =
        this.quality === 'high'
          ? uvDxFull
            ? uvDxFull.mul(0.125)
            : dFdx(uvVarying).mul(0.125)
          : null
      const uvDyRaw =
        this.quality === 'high'
          ? uvDyFull
            ? uvDyFull.mul(0.125)
            : dFdy(uvVarying).mul(0.125)
          : null
      const uvDx = uvDxRaw ? (hoistEffects ? uvDxRaw.toVar() : uvDxRaw.toConst()) : null
      const uvDy = uvDyRaw ? (hoistEffects ? uvDyRaw.toVar() : uvDyRaw.toConst()) : null
      // The rise samples the field that many pixels lower on screen.
      const inkUvRaw = rise ? uvVarying.sub((uvDyFull ?? dFdy(uvVarying)).mul(rise)) : uvVarying
      const inkUv = rise && hoistEffects ? inkUvRaw.toVar() : inkUvRaw
      // 'high' filters a contour over a 4-rook rotated grid (±1/8, ±3/8 px) so horizontal,
      // vertical and diagonal strokes each see four distinct subpixel strata instead of two.
      const tapsAround = (sampleUv: Node<'vec2'>): Node<'vec2'>[] =>
        uvDx && uvDy
          ? [
              sampleUv.sub(uvDx).sub(uvDy.mul(3)),
              sampleUv.add(uvDx.mul(3)).sub(uvDy),
              sampleUv.sub(uvDx.mul(3)).add(uvDy),
              sampleUv.add(uvDx).add(uvDy.mul(3)),
            ]
          : [sampleUv]
      const filteredCoverage = (
        sampleUv: Node<'vec2'>,
        ramp: Node<'float'> = fillRamp,
      ): Node<'float'> =>
        average(
          tapsAround(sampleUv).map((tap) =>
            distanceCoverage(tap, ramp, colour ?? inBand, beautySlope),
          ),
        )
      // Text ink is shown at the weight a browser gives it. Shapes, colour glyphs, outline rings,
      // drop shadows and shadow maps keep the exact coverage. `fold` false where the result is
      // composed with a ring and a drop shadow before the ink's alpha.
      const ink = (baked: Node<'float'>, fold = true): Node<'float'> => {
        const toned = this.toned(baked, this.fillNode?.rgb, smoothed, fold)
        return exact && tone ? mix(toned, baked, exact) : toned
      }
      // The field encodes only half of pxRange outside the contour. Clamp the
      // requested expansion so the outline's contour stays inside it; its ramp
      // is capped at the empty field like the fill's.
      const blurRamp = (edge: Node<'float'>, blurLocal: number) => {
        const halfBlur = local(
          min(
            uvPerLocal!.x.abs().mul((options.atlasWidth * blurLocal) / options.pxRange),
            max(edge.sub(0.01), 0),
          ),
        )
        const slope = local(min(inkSlope ?? screenPxRange, float(0.5).div(max(halfBlur, 1e-6))))
        const ramp = local(min(float(0.5).sub(slope.mul(edge)), 0))
        return [slope, ramp] as const
      }
      return {
        castRamp,
        screenPxRange,
        lift,
        invClamp,
        rise,
        tapScale,
        beautySlope,
        fillRamp,
        inkUv,
        tapsAround,
        filteredCoverage,
        ink,
        blurRamp,
        rampAtEmptyField,
      }
    }

    const clamp01 = (v: number): number => Math.min(1, Math.max(0, v))
    const colorUniform = (c?: ColorRepresentation) => uniform(new Color(c ?? 0x000000))
    const expansion =
      outline && uvPerLocal
        ? min(uvPerLocal.x.abs().mul((options.atlasWidth * width) / options.pxRange), 0.49)
        : null
    const outlineEdge = expansion ? inkContour.sub(expansion) : inkContour

    if (effects && uvPerLocal) {
      const fillOpacity = this.fillNode ? saturate(this.fillNode.a) : float(1)
      const fillColor = this.fillNode?.rgb ?? this.baseColor
      const ringOpacity = clamp01(outlineOpacity)
      const shadowParams = buildRampParams(false, false)
      const shadowFill = distanceCoverage(
        uvVarying,
        shadowParams.castRamp,
        inBand,
        shadowParams.screenPxRange,
        false,
      ).toConst()
      const castOutlineRamp = expansion
        ? shadowParams.rampAtEmptyField(contour.sub(expansion))
        : shadowParams.castRamp
      const shadowRing = outline
        ? max(
            distanceCoverage(
              uvVarying,
              castOutlineRamp,
              inBand,
              shadowParams.screenPxRange,
              false,
            ).sub(shadowFill),
            0,
          ).mul(ringOpacity)
        : float(0)
      const effectsStack = stack()
      const previousStack = getCurrentStack()
      setCurrentStack(effectsStack)
      let b: ReturnType<typeof buildRampParams>
      let softOutline: ReturnType<
        NonNullable<ReturnType<typeof buildRampParams>['blurRamp']>
      > | null
      let outlineRamp: Node<'float'>
      let shadowBlurRamp: ReturnType<
        NonNullable<ReturnType<typeof buildRampParams>['blurRamp']>
      > | null
      let shadowUv: Node<'vec2'> | null
      try {
        b = buildRampParams(true, true)
        softOutline = outline && outlineBlur > 0 ? b.blurRamp!(outlineEdge, outlineBlur) : null
        outlineRamp = softOutline
          ? softOutline[1]
          : expansion
            ? b.rampAtEmptyField(outlineEdge, b.lift, b.invClamp, b.tapScale)
            : b.fillRamp!
        shadowBlurRamp =
          shadow && shadowBlur > 0 && uvBounds ? b.blurRamp!(inkContour, shadowBlur) : null
        shadowUv = shadow ? b.inkUv!.sub(uvPerLocal.mul(vec2(offsetX, offsetY))).toVar() : null
      } finally {
        setCurrentStack(previousStack)
      }

      let coverage: Node<'float'>
      let outlined: Node<'float'> | null = null
      if (expansion && uvBounds) {
        const outlineSlope = softOutline ? softOutline[0] : b.beautySlope!
        // The fill and the outline's silhouette are two contours of the same taps. Each tap is
        // read once, in the one branch that skips taps outside the glyph's cell (most of an
        // effect quad), and gives both contours: component for component the sums of
        // filteredCoverage, in the same order.
        const pairs = b.tapsAround!(b.inkUv!).map((tap) => {
          const field = fieldAt(tap)
          const out = softOutline
            ? smoothstep(0, 1, outlineSlope.mul(field).add(outlineRamp))
            : contourAt(field, outlineRamp, colour ?? inBand, outlineSlope)
          return insideCell(tap, uvBounds).select(
            vec2(contourAt(field, b.fillRamp!, colour ?? inBand, b.beautySlope!), out),
            vec2(0),
          )
        })
        const sums = (
          pairs.length === 1
            ? pairs[0]!
            : pairs[0]!.add(pairs[1]!).add(pairs[2]!).add(pairs[3]!).mul(0.25)
        ).toVar()
        coverage = sums.x
        outlined = sums.y
      } else {
        coverage = b.filteredCoverage!(b.inkUv!).toConst()
      }
      const inked = tone ? b.ink!(coverage, false).toConst() : coverage
      const fillAlpha = inked.mul(fillOpacity).toConst()
      const silhouette = outlined ? outlined.toConst() : inked
      // The ring is what the exact silhouette shows around the fill as it is drawn.
      let ring = outline ? max(silhouette.sub(inked), 0).mul(ringOpacity).toConst() : float(0)
      const glyphAlpha = outline ? fillAlpha.add(ring).toConst() : fillAlpha
      // An underlay draws the ring and shadow alone; analytic text then fills the glyph at the
      // alpha k this coverage gives, toned and folded with the ink's alpha as that fill is, and
      // hides k of whatever lies under it. Drawn over the rest, 1 - k, the two draws blend as
      // the one above does, at any ink alpha. Where k is about 1 the fill hides the underlay,
      // and the ring floods the outline's whole silhouette: it covers what an analytic edge
      // leaves bare where the field rounds a corner.
      const rest = options.underlay
        ? float(1)
            .sub(min((tone ? b.ink!(coverage) : coverage).mul(this.inkAlpha()).mul(fillOpacity), 1))
            .toConst()
        : null
      const flood = rest?.lessThan(1e-3)
      const isFlood = !!flood
      if (flood) ring = flood.select(outline ? silhouette.mul(ringOpacity) : 0, ring).toConst()
      let shadowAlpha: Node<'float'>
      if (shadow && shadowUv) {
        let shadowCov: Node<'float'>
        if (shadowBlurRamp && uvBounds) {
          const [shadowSlope, shadowRamp] = shadowBlurRamp
          shadowCov = average(
            b.tapsAround!(shadowUv).map((tap) =>
              insideCell(tap, uvBounds).select(
                smoothstep(0, 1, shadowSlope.mul(fieldAt(tap)).add(shadowRamp)),
                0,
              ),
            ),
          )
        } else {
          shadowCov = b.filteredCoverage!(shadowUv)
        }
        shadowAlpha = shadowCov
          .mul(clamp01(shadowOpacity))
          .mul(float(1).sub(flood ? flood.select(ring, glyphAlpha) : glyphAlpha))
          .toConst()
      } else {
        shadowAlpha = float(0).toConst()
      }
      const alpha = (flood ? ring : glyphAlpha).add(shadowAlpha).toConst()
      const outlineInk = outline ? colorUniform(outline.color).mul(ring) : null
      const baseRgb = flood
        ? (outlineInk ?? fillColor.mul(0))
        : outlineInk
          ? fillColor.mul(fillAlpha).add(outlineInk)
          : fillColor.mul(fillAlpha)
      const rgbSum = shadow ? baseRgb.add(colorUniform(shadow.color).mul(shadowAlpha)) : baseRgb
      const rgb = rgbSum.div(max(alpha, 1e-6))
      const effectsPaint = vec4(
        (vec3(0).bypass(effectsStack) as unknown as Node<'vec3'>).add(rgb),
        flood && rest ? alpha.div(flood.select(1, rest)) : alpha,
      )
      this.applyCoverage(
        float(0),
        shadowFill.mul(fillOpacity).add(shadowRing),
        this.shadowCutoff,
        effectsPaint,
        isFlood,
      )
    } else {
      const p = buildRampParams(false, true)
      const coverage = p.filteredCoverage!(p.inkUv!)
      const beauty = tone ? p.ink!(coverage.toConst()) : coverage
      const shadowFill = distanceCoverage(uvVarying, p.castRamp, inBand, p.screenPxRange, false)
      this.applyCoverage(beauty, shadowFill, this.shadowCutoff, undefined, !!tone)
    }
  }
}
