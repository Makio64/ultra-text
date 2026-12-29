import {
  DoubleSide,
  FrontSide,
  Material,
  MeshBasicNodeMaterial,
  Node,
  SRGBColorSpace,
  StorageBufferAttribute,
  type NodeBuilder,
  type Side,
  type StorageBufferNode,
  type UniformNode,
} from 'three/webgpu'
import {
  Fn,
  If,
  abs,
  attribute,
  bool,
  cameraProjectionMatrix,
  cameraViewMatrix,
  clamp,
  colorSpaceToWorking,
  cos,
  cross,
  dot,
  float,
  instanceIndex,
  int,
  length,
  luminance,
  max,
  min,
  mix,
  mod,
  modelViewMatrix,
  modelNormalMatrix,
  NodeUpdateType,
  normalGeometry,
  positionGeometry,
  positionLocal,
  positionPrevious,
  sin,
  time,
  uint,
  uniform,
  varying,
  varyingProperty,
  vec2,
  vec3,
  vec4,
  velocity,
  viewportSize,
} from 'three/tsl'

import { attributeStorage } from './storageNode.js'

import type {
  SdfAnimationMode,
  SdfMotionOptions,
  TextBillboardMode,
  TextFill,
  TextToneOptions,
  TextVertex,
} from '../types.js'
import { resolveTextTone, TextTone, type ResolvedTextTone } from './tone.js'
import { UNIFORM_DEPTH } from './geometryUtils.js'

/** Shared construction options for the retained SDF and Windfoil text materials. */
export interface GlyphTextMaterialOptions {
  /** Match a snapshot captured with browser shaping; enables shared run motion. */
  textShaping?: 'auto' | 'none' | 'browser'
  /** Share motion centres and ordinals supplied by geometry. */
  runMotion?: boolean
  /** Custom linear-color TSL fill; opacity is multiplied by glyph coverage and DOM opacity. */
  fill?: TextFill | undefined
  /** Custom TSL vertex position in capture-local coordinates. */
  vertex?: TextVertex | undefined
  /** Face culling side. Defaults to `FrontSide`. */
  side?: Side | undefined
  /**
   * Initial motion state; adjustable later through `setMotion()`. `false` builds static text:
   * the vertex stage has no motion graph (no clock, waves or slide timeline) and the fragment
   * no motion alpha, `animated` is false, and `setMotion()` throws. Draws like motion with
   * mode `'none'`.
   */
  motion?: SdfMotionOptions | false
  /** Largest per-line stagger index in the geometry. Defaults to `0`. */
  maxSequence?: number
  /**
   * Shows text ink at the weight a browser gives it; see `TextToneOptions`. There is no
   * source element here: an `'auto'` model is the exact outline, and an `'auto'` backdrop is
   * unknown, which tones dark ink against white and keeps light ink at its exact coverage
   * whatever the model. Name the `backdrop` colour the scene shows behind the text for the
   * full conversion. `false` leaves the conversion out of the shader graph. Defaults to on.
   */
  tone?: TextToneOptions | ResolvedTextTone | false
  /**
   * @internal Size switch. Decides from per-instance data and per-pass uniforms only, so a
   * quad's four vertices agree; `false` collapses the quad onto its motion anchor, which
   * rasterizes nothing in beauty or shadow passes. Requires `sdfMeta` as
   * (sequence, depth, switch em).
   */
  keepGlyph?: GlyphKeepHook
  /**
   * Whether this material builds shadow-pass nodes (`castShadowPositionNode`, `maskShadowNode`,
   * and shadow-pass branches). Defaults to `true`. Set to `false` when the mesh does not cast shadows.
   */
  castShadow?: boolean
  /** GPU billboarding mode (`false`, `true`, or `'y'`). Defaults to `false`. */
  billboard?: TextBillboardMode | undefined
  /** Whether screen size attenuates with perspective depth (`false` keeps constant CSS-pixel size). Defaults to `true`. */
  sizeAttenuation?: boolean | undefined
}

export type GlyphMotionSource =
  Node<'float'> | { readonly index: Node<'float'>; readonly center: Node<'vec2'> }

export type GlyphVertexExtension = (
  quad: Node<'vec2'>,
  rect: Node<'vec4'>,
  position: Node<'vec2'>,
  depth: Node<'float'>,
  motionScale: Node<'float'>,
  fillUv: Node<'vec2'> | null,
  builder?: NodeBuilder,
  // A coverage backend may only attach varyings and intentionally return nothing.
  // eslint-disable-next-line @typescript-eslint/no-invalid-void-type
) => Node<'vec2'> | void

/** @internal Shared column-form clip transform cached per `NodeBuilder` across size switch and coverage. */
export interface SharedMvpColumns {
  readonly colX: Node<'vec4'>
  readonly colY: Node<'vec4'>
  readonly colZW: Node<'vec4'>
}

const MVP_COLUMNS_KEY = Symbol.for('ultraTextMvpColumns')
const KEEP_CLIP_KEY = Symbol.for('ultraTextKeepClipOut')

/** Per-build context passed from `GlyphTextMaterial` into `GlyphKeepHook`. */
export interface GlyphKeepContext {
  readonly builder?: NodeBuilder
  readonly groupTransform?: {
    readonly pos: Node<'vec4'>
    readonly rot: Node<'vec4'>
  }
}

/** Per-glyph keep test for the size switch; see `GlyphTextMaterialOptions.keepGlyph`. */
export type GlyphKeepHook = (
  anchor: Node<'vec2'>,
  meta: Node<'vec3'>,
  context?: GlyphKeepContext,
) => Node<'bool'>

/** Fragment paint hook, evaluated before the caller's custom fill. */
export type GlyphPaintExtension = (cssColor: Node<'vec3'>) => {
  readonly rgb: Node<'vec3'>
  readonly weight: Node<'float'>
}

const MODES = 'none opacity scale offset slide-up slide-down slide-left slide-right all'.split(
  ' ',
) as readonly SdfAnimationMode[]
const modeCode = (mode: SdfAnimationMode): number => Math.max(0, MODES.indexOf(mode))

/** @internal Whether `geometry` carries batched per-text placement attributes. */
export function isBatchedGlyphGeometry(
  geometry: { hasAttribute(name: string): boolean } | null | undefined,
): boolean {
  return Boolean(
    geometry?.hasAttribute('sdfGroupIndex') && geometry.hasAttribute('sdfGroupTransforms'),
  )
}

/** @internal Whether this motion state needs the motion graph: any explicit mode other than `'none'`. */
export function isAnimatedMotion(motion: SdfMotionOptions | false | undefined): boolean {
  return motion !== false && (motion?.mode ?? 'none') !== 'none'
}

/** Convert normalized DOM sRGB attributes into Three's working colour space. */
export function srgbAttributeToWorking(node: Node<'vec3'>): Node<'vec3'> {
  // ColorSpaceNode reports vec4 in r185, so truncate with a real conversion.
  return vec3(colorSpaceToWorking(node, SRGBColorSpace) as unknown as Node<'vec3'>)
}

/** Whether `material` is the one three derives for a shadow map. */
const isShadowPass = (material: unknown): boolean =>
  (material as { isShadowPassMaterial?: boolean } | undefined)?.isShadowPassMaterial === true

class PassNode extends Node {
  static readonly type: string = 'UltraTextPassNode'

  constructor(
    readonly beautyNode: Node,
    readonly shadowNode: Node,
  ) {
    super()
  }

  // generateNodeType, not getNodeType: three caches the result per builder.
  override generateNodeType(builder: NodeBuilder): string {
    return this.setup(builder).getNodeType(builder)
  }

  override setup(builder: NodeBuilder): Node {
    return isShadowPass(builder.material) ? this.shadowNode : this.beautyNode
  }
}

/** `beauty`, giving way to `shadow` in the pass three derives for a shadow map. */
export function outsideShadowPass<T extends Node>(beauty: T, shadow: T): T {
  return new PassNode(beauty, shadow) as Node as T
}

export function blendsWithoutDiscard(
  material: { maskNode: Node | null; maskShadowNode: Node | null },
  builder: NodeBuilder,
): boolean {
  const drawn = builder.material as {
    depthWrite?: boolean
    wireframe?: boolean
    transparent?: boolean
  }
  return (
    drawn.transparent !== false &&
    !drawn.depthWrite &&
    !drawn.wireframe &&
    !isShadowPass(drawn) &&
    material.maskNode !== material.maskShadowNode &&
    !builder.renderer.getRenderTarget()?.textures[1]
  )
}

/**
 * @internal Runs `setupDiffuseColor` without `maskNode` where {@link blendsWithoutDiscard} allows
 * it, `insideClip` gating the colour alpha to 0 instead (no gate when null: the coverage already
 * holds the clip). Every other pass keeps the mask's early discard.
 */
export function runBeautyClipDiffuseColor(
  material: {
    maskNode: Node | null
    maskShadowNode: Node | null
    colorNode: Node | null
  },
  builder: NodeBuilder,
  insideClip: Node<'bool'> | null,
  runSuper: () => void,
): void {
  const dropMask = blendsWithoutDiscard(material, builder)
  const savedMask = dropMask ? material.maskNode : null
  const savedColor = dropMask ? material.colorNode : null
  if (dropMask) {
    material.maskNode = null
    if (savedColor && insideClip) {
      const color = savedColor as Node<'vec4'>
      material.colorNode = vec4(
        color.rgb,
        insideClip.select(color.a, 0).context({ uniformFlow: true }),
      )
    }
  }
  try {
    runSuper()
  } finally {
    if (dropMask) {
      material.maskNode = savedMask
      material.colorNode = savedColor
    }
  }
}

const WIREFRAME_LINE_LUMINANCE = 0.4

class ConditionalBranchNode extends Node {
  #alt: Node | null = null

  constructor(
    readonly base: Node,
    readonly makeAlt: () => Node,
    readonly useAlt: (builder: NodeBuilder) => boolean,
  ) {
    super()
  }

  override generateNodeType(builder: NodeBuilder): string {
    return this.base.getNodeType(builder)
  }

  override setup(builder: NodeBuilder): Node {
    return this.useAlt(builder) ? (this.#alt ??= this.makeAlt()) : this.base
  }

  override getChildren(): Node[] {
    return this.#alt ? [this.base, this.#alt] : [this.base]
  }
}

interface UsageLookup {
  getDataFromNode(node: Node, shaderStage: 'fragment'): { usageCount?: number }
  addLineFlowCode(code: string, node: Node): unknown
}

/**
 * Writes the varying `target` in the vertex stage only if the fragment stage reads it. Three
 * analyzes every stage before it generates any, so this also sees reads inside nodes that hide
 * their inputs from `traverse()` but analyze them, such as `@typegpu/three`'s `toTSL()`. Both
 * nodes stay out of `getChildren()`, so a build that never reads `target` produces the same shader
 * as one without this node.
 */
class ReadVaryingWriteNode extends Node {
  readonly #target: Node
  readonly #value: Node

  constructor(target: Node, value: Node) {
    super('void')
    this.#target = target
    this.#value = value
  }

  override generate(builder: NodeBuilder): string {
    const b = builder as unknown as UsageLookup
    if (b.getDataFromNode(this.#target, 'fragment').usageCount) {
      const target = this.#target.build(builder) as string
      const value = this.#value.build(builder, this.#target.getNodeType(builder)) as string
      b.addLineFlowCode(`${target} = ${value}`, this)
    }
    return ''
  }
}

/** @internal Assigns `target` in the vertex stage only when the fragment stage actually reads it. */
export function writeReadVarying(target: Node, value: Node): void {
  new ReadVaryingWriteNode(target, value).toStack()
}

/** @internal Varying property with flat `'either'` interpolation, writable conditionally inside `If()`. */
export function flatVaryingProperty<T extends string>(type: T, name: string): Node<T> {
  const prop = varyingProperty(type, name) as Node<T> & { generate(builder: NodeBuilder): string }
  prop.generate = function (builder) {
    const b = builder as unknown as {
      getVaryingFromNode(
        n: Node,
        k: string,
        t: string,
        i: string,
        s: string,
      ): { needsInterpolation: boolean }
      getPropertyName(v: unknown): string
    }
    const v = b.getVaryingFromNode(this, name, type, 'flat', 'either')
    v.needsInterpolation = true
    return b.getPropertyName(v)
  }
  return prop
}

const flatVar = <T extends string>(node: Node<T>, name: string): Node<T> =>
  varying(node, name).setInterpolation('flat', 'either')

class ClipSpaceNode extends Node {
  constructor(
    readonly resolve: (builder: NodeBuilder) => Node | null,
    readonly fallback: Node,
  ) {
    super('vec4')
  }
  override setup(builder: NodeBuilder): Node {
    return this.resolve(builder) ?? this.fallback
  }
}

/** @internal Whether the pass writes three's `velocity`, which TRAA and motion blur read. */
export const writesVelocity = (builder: NodeBuilder | undefined): boolean =>
  !!(builder as { needsPreviousData?(): boolean } | undefined)?.needsPreviousData?.()

type Columns = Node<'mat4'> & { element(i: number): Node<'vec4'> }
const mv = modelViewMatrix as unknown as Columns

/**
 * A place in view space, in the object. Both matrices stand behind the direction, which undoes them:
 * the camera's world matrix can hold a scale that its view matrix does not have.
 */
const viewToLocal = (place: Node<'vec3'>): Node<'vec3'> =>
  vec4(place.sub(mv.element(3).xyz), 0)
    .mul(cameraViewMatrix)
    .xyz.mul(modelNormalMatrix)
    .toConst()

/** Three's types leave out this method of a node. */
type Overridable = Node & { overrideNode(node: Node, by: (builder: NodeBuilder) => Node): Node }
interface OverrideContext {
  overrideNodes?: Map<Node, ((builder: NodeBuilder) => Node) | null>
}

function canUseFastClipSpace(builder: NodeBuilder | undefined, material: Material): boolean {
  const b = builder as
    | {
        readonly material?: { readonly fog?: boolean }
        readonly fogNode?: Node | null
        readonly scene?: { readonly fog?: unknown } | null
        readonly renderer?: { readonly logarithmicDepthBuffer?: boolean }
        readonly clippingContext?: {
          readonly unionPlanes: readonly unknown[]
          readonly intersectionPlanes: readonly unknown[]
        } | null
      }
    | undefined
  const m = b?.material
  const c = b?.clippingContext
  return (
    m === material &&
    !isShadowPass(m) &&
    !((b!.fogNode ?? b!.scene?.fog) && m.fog) &&
    !b!.renderer?.logarithmicDepthBuffer &&
    !(c && (c.unionPlanes.length || c.intersectionPlanes.length))
  )
}

type BuilderGeometry = {
  hasAttribute(name: string): boolean
  getAttribute?(name: string): unknown
  attributes?: Record<string, unknown>
  [UNIFORM_DEPTH]?: number
} | null

/** @internal */
export const lazy = <T>(make: () => T): (() => T) => {
  let cached: T | undefined
  return () => (cached ??= make())
}

/** @internal The `sdfGroupTransforms` buffer of whichever batched geometry draws. */
export function createGroupTransformsNode(): StorageBufferNode<'vec4'> {
  const placeholder = new StorageBufferAttribute(new Float32Array(8), 4)
  const node: StorageBufferNode<'vec4'> = attributeStorage(placeholder, 'vec4')
    .toReadOnly()
    .setName('sdfGroupTransforms')
    .onObjectUpdate(({ object }) => {
      const next =
        ((object as { geometry?: BuilderGeometry } | null)?.geometry?.attributes?.[
          'sdfGroupTransforms'
        ] as StorageBufferAttribute | undefined) ?? placeholder
      return node.value === next ? undefined : next
    })
  return node
}

const geomOf = (builder: NodeBuilder | undefined): BuilderGeometry | undefined =>
  (builder as { geometry?: BuilderGeometry } | undefined)?.geometry

const hasGeomAttr = (builder: NodeBuilder | undefined, name: string): boolean => {
  const geom = geomOf(builder)
  return !geom || geom.hasAttribute(name)
}

/** `solid`, giving way to `lines` when the material draws wireframe. */
function outsideWireframe<T extends Node>(solid: T, makeLines: () => T): T {
  return new ConditionalBranchNode(solid, makeLines, (builder) => {
    const m = builder.material as { wireframe?: boolean }
    return m.wireframe === true && !isShadowPass(m)
  }) as Node as T
}

/**
 * Shared retained-glyph vertex, motion, clipping, colour, and shadow plumbing.
 *
 * The two text backends differ only in how they produce coverage. Keeping the
 * rest in one graph makes switching backend preserve layout and animation
 * semantics, and avoids shipping the motion graph twice.
 */
export class GlyphTextMaterial extends MeshBasicNodeMaterial {
  /** Uniforms of the tone conversion; null when the material was built with `tone: false`. */
  readonly tone: TextTone | null
  /**
   * False for static text, built with `motion: false`, omitted `motion`, or `mode: 'none'`:
   * its shader has no motion graph, its motion uniforms read as disabled, and `setMotion()` throws.
   */
  readonly animated: boolean

  #m:
    | [
        UniformNode<'float', number>,
        UniformNode<'int', number>,
        UniformNode<'float', number>,
        UniformNode<'float', number>,
        UniformNode<'float', number>,
      ]
    | null = null
  readonly #maxSeq: UniformNode<'float', number> = uniform(0)
  #cv!: Node<'vec4'>
  #ic!: Node<'bool'>
  #fn: Node<'vec4'> | null = null
  #bc!: Node<'vec3'>
  #cw!: Node<'float'>
  readonly #cs: boolean
  readonly #hk: boolean
  readonly #vx: boolean
  readonly #bb: TextBillboardMode
  readonly #sa: boolean
  #pr: UniformNode<'float', number> | null = null
  #gtf:
    | ((
        builder: NodeBuilder | undefined,
      ) => { readonly pos: Node<'vec4'>; readonly rot: Node<'vec4'> } | null)
    | null = null
  #bv:
    | ((
        local: Node<'vec3'>,
        group: { readonly pos: Node<'vec4'>; readonly rot: Node<'vec4'> } | null,
      ) => Node<'vec3'>)
    | null = null
  #av = varyingProperty('float', 'vUltraTextMotionAlpha')
  #gt: Node<'vec3'> | null = null
  #ud: UniformNode<'float', number> | null = null
  #rm: (motion?: SdfMotionOptions) => this
  #bg: (() => void) | null = null

  #motion() {
    return (this.#m ??= [uniform(0), uniform(0, 'int'), uniform(18), uniform(1.35), uniform(0.045)])
  }
  /** @internal */
  protected motionNodes() {
    return this.#motion()
  }
  get motionEnabled(): UniformNode<'float', number> {
    return this.#motion()[0]
  }
  get motionMode(): UniformNode<'int', number> {
    return this.#motion()[1]
  }
  get motionStrength(): UniformNode<'float', number> {
    return this.#motion()[2]
  }
  get motionSpeed(): UniformNode<'float', number> {
    return this.#motion()[3]
  }
  get motionStagger(): UniformNode<'float', number> {
    return this.#motion()[4]
  }
  get maxSequence(): UniformNode<'float', number> {
    return this.#maxSeq
  }
  protected get colorVarying() {
    return this.#cv
  }
  protected get insideClip(): Node<'bool'> {
    return this.#ic
  }
  protected get fillNode(): Node<'vec4'> | null {
    return this.#fn
  }
  protected get baseColor(): Node<'vec3'> {
    return this.#bc
  }
  protected get colorWeight(): Node<'float'> {
    return this.#cw
  }
  protected get toneTerms(): Node<'vec3'> | null {
    return this.#gt
  }
  /** @internal Whether this material can emit clip space directly from its vertex extension. */
  protected hasFastClip(): boolean {
    return false
  }
  /** @internal Analytic materials exceed 8 VBs with batched geometry + `keepGlyph`. */
  protected batchedKeep(): boolean {
    return true
  }
  /** @internal Optional pre-computed clip-space node emitted by subclasses (Slug / Windfoil). */
  protected extensionClipSpace(_builder: NodeBuilder): Node<'vec4'> | null {
    return null
  }

  override customProgramCacheKey(): string {
    const base = super.customProgramCacheKey()
    return this.#bb || !this.#sa ? `${base}|bb:${String(this.#bb)}|sa:${this.#sa ? 1 : 0}` : base
  }

  override setupPosition(builder: NodeBuilder): Node {
    const context = builder.context as OverrideContext
    // The normals of the unit quad are all this one. Read from the geometry they take a vertex
    // buffer, the ninth of some texts, and WebGPU draws nothing with more than eight.
    const nodes = (context.overrideNodes = new Map([
      [normalGeometry, () => vec3(0, 0, 1)],
      ...(context.overrideNodes ?? []),
    ]))
    const position = super.setupPosition(builder)
    if (!writesVelocity(builder)) return position
    if (this.#bb === true) {
      // The places in the object of a label that faces the camera. Only `velocity` gets them: fog,
      // clipping or a `fill` find in `positionLocal` what they find there in other passes. And it
      // works them out itself, where it reads them. In the vertex stage they could change the last
      // digits of what is drawn, and two passes can share a depth buffer.
      const label = (b: NodeBuilder): Node => {
        const group = this.#gtf?.(b) ?? null
        const place = (local: Node<'vec3'>): [Node, Node] => [
          local,
          viewToLocal(this.#bv!(local, group)),
        ]
        return velocity.overrideNodes([
          place(positionLocal),
          // Without a hook the label was where it is.
          this.#vx ? place(positionPrevious) : [positionPrevious, positionLocal],
        ])
      }
      // An override of the app's own stays. `velocity` means that of the label in it.
      const own = nodes.get(velocity)
      nodes.set(
        velocity,
        own ? (b) => (own(b) as Overridable).overrideNode(velocity, label) : label,
      )
    }
    // Three takes the previous place of a vertex from the geometry, which is a corner of the unit
    // quad here. Text moves with its object, so its previous place in the object is this one, unless
    // a `vertex` hook wrote its own. Three loses such a write behind the size switch.
    Fn((_: unknown, b: NodeBuilder) => {
      const data = b as unknown as { getDataFromNode(node: Node): { assign?: boolean } }
      if (this.#hk || !data.getDataFromNode(positionPrevious).assign) {
        positionPrevious.assign(position)
      }
    }, 'void')()
    return position
  }

  override setupPositionView(builder: NodeBuilder): Node {
    if (
      this.#bb !== true ||
      isShadowPass(builder.material) ||
      (this.#cs && this.positionNode === this.castShadowPositionNode)
    ) {
      return super.setupPositionView(builder)
    }
    const group = this.#gtf?.(builder) ?? null
    return this.#bv!(positionLocal, group)
  }

  override setupVertex(builder: NodeBuilder): Node {
    const mvp = super.setupVertex(builder)
    if ((!this.#hk && !this.hasFastClip()) || this.#bb || !this.#sa) return mvp
    return new ClipSpaceNode(
      (b) =>
        this.#hk
          ? ((b as NodeBuilder & Record<symbol, Node<'vec4'> | undefined>)[KEEP_CLIP_KEY] ?? null)
          : canUseFastClipSpace(b, this) && !isBatchedGlyphGeometry(geomOf(b))
            ? this.extensionClipSpace(b)
            : null,
      mvp,
    )
  }

  constructor(
    options: GlyphTextMaterialOptions,
    extendVertex?: GlyphVertexExtension,
    motionIndex?: GlyphMotionSource,
    paint?: GlyphPaintExtension,
    deferGraph = false,
  ) {
    super()
    this.#rm = (motion) =>
      new (
        this.constructor as new (
          remakeOptions: GlyphTextMaterialOptions,
          remakeExtension?: GlyphVertexExtension,
          remakeIndex?: GlyphMotionSource,
          remakePaint?: GlyphPaintExtension,
        ) => this
      )(motion ? { ...options, motion } : options, extendVertex, motionIndex, paint)
    const animated = (this.animated = isAnimatedMotion(options.motion))
    this.#cs = options.castShadow !== false
    this.#hk = Boolean(options.keepGlyph)
    this.#vx = Boolean(options.vertex)
    const billboard = (this.#bb = options.billboard ?? false)
    const sizeAttenuation = (this.#sa = options.sizeAttenuation ?? true)
    const hasCustomPlacement = billboard !== false || !sizeAttenuation
    // Another material (an override, or three's shadow material) draws this graph's positions.
    const drawsShadow = (builder?: NodeBuilder): boolean =>
      !!builder && (builder.material !== this || isShadowPass(builder.material))
    if (animated) this.#motion()[0].value = 1
    this.lights = false
    this.transparent = true
    this.depthWrite = false
    this.side = this.shadowSide = options.side ?? FrontSide
    this.forceSinglePass = this.side === DoubleSide
    this.toneMapped = false
    this.maxSequence.value = options.maxSequence ?? 0
    const tone = resolveTextTone(options.tone)
    this.tone = tone && new TextTone(tone)

    const build = () => {
      this.#bg = null
      const localVarying = varyingProperty('vec2', 'vUltraTextLocal')
      const glyphRect = attribute<'vec4'>('sdfRect', 'vec4')
      const getGlyphClip = lazy(() => attribute<'vec4'>('sdfClip', 'vec4'))
      const glyphColor = attribute<'vec4'>('sdfColor', 'vec4')
      // Sequence and depth are the only per-glyph metadata. The compacted draw's
      // global index is already supplied by the GPU, including after blank glyphs.
      const keepGlyph = options.keepGlyph
      if (keepGlyph) {
        this.#cv = flatVaryingProperty('vec4', 'vUltraTextColor')
        this.#gt = this.tone ? flatVaryingProperty('vec3', 'vUltraTextTone') : null
      } else {
        const workingColor = srgbAttributeToWorking(vec3(glyphColor.rgb)).toConst()
        this.#cv = flatVar(vec4(workingColor, glyphColor.a), 'vUltraTextColor')
        this.#gt = this.tone && flatVar(this.tone.inkTerms(workingColor), 'vUltraTextTone')
      }
      const getGlyphMeta = lazy(() =>
        attribute<'vec2' | 'vec3'>('sdfMeta', keepGlyph ? 'vec3' : 'vec2'),
      )
      const getUniformDepth = () => (this.#ud ??= this.#initUniformDepth())
      const runMotion =
        (options.runMotion ?? options.textShaping === 'browser')
          ? attribute<'vec3'>('sdfRunMotion', 'vec3')
          : null
      const source = motionIndex && 'index' in motionIndex ? motionIndex : null
      const indexSource = source?.index ?? (motionIndex as Node<'float'> | undefined)
      const fillUv = options.fill ? varyingProperty('vec2', 'vUltraFillUv') : null
      const fillIndex = options.fill
        ? flatVar(
            (keepGlyph ? (runMotion?.z ?? source?.index) : source?.index) ?? float(instanceIndex),
            'vUltraFillIndex',
          )
        : null

      // Batched glyph geometry places each instance's text through per-instance `sdfGroupIndex`
      // and per-text `sdfGroupTransforms`; every other geometry keeps its capture-local position.
      // Both attributes are part of RenderObject's geometry cache key and this runs per build, so
      // unbatched geometries emit zero group-transform nodes and distinct batched meshes bind their
      // own `sdfGroupTransforms` storage buffer via `onObjectUpdate`.
      let groupIndexAttr: Node<'uint'> | null = null
      let groupTransformsNode: StorageBufferNode<'vec4'> | null = null
      const loadGroupTransform = (
        builder: NodeBuilder | undefined,
      ): { readonly pos: Node<'vec4'>; readonly rot: Node<'vec4'> } | null => {
        const geometry = geomOf(builder)
        if (!isBatchedGlyphGeometry(geometry)) return null
        const isAvailable = (builder as { isAvailable?: (name: string) => boolean } | undefined)
          ?.isAvailable
        if (isAvailable && !isAvailable.call(builder, 'storageBuffer')) {
          throw new Error('ultra-text: batched glyph geometry requires WebGPU storage buffers')
        }
        groupTransformsNode ??= createGroupTransformsNode()
        const idx = (groupIndexAttr ??= attribute<'uint'>('sdfGroupIndex', 'uint'))
        const slot = idx.mul(uint(2)).toConst()
        return {
          pos: groupTransformsNode.element(slot).toConst(),
          rot: groupTransformsNode.element(slot.add(uint(1))).toConst(),
        }
      }
      const applyGroupTransform = (
        position: Node<'vec3'>,
        group: { readonly pos: Node<'vec4'>; readonly rot: Node<'vec4'> } | null,
      ): Node<'vec3'> => {
        if (!group) return position
        // Scale, then rotate by the unit quaternion (u, w) as v + w t + u × t with t = 2 (u × v),
        // then translate: the text's capture-local position into the batch's space.
        const scaled = position.mul(group.pos.w).toConst()
        const t = cross(group.rot.xyz, scaled).mul(2).toConst()
        return scaled
          .add(group.rot.w.mul(t))
          .add(cross(group.rot.xyz, t))
          .add(group.pos.xyz)
          .toConst()
      }

      type GroupTransform = { readonly pos: Node<'vec4'>; readonly rot: Node<'vec4'> } | null
      let applyPlacement = (
        finalLocal: Node<'vec3'>,
        group: GroupTransform,
        _isShadow = false,
      ): Node<'vec3'> => applyGroupTransform(finalLocal, group)

      if (hasCustomPlacement) {
        this.#gtf = loadGroupTransform
        const proj = cameraProjectionMatrix as unknown as Columns
        const getPixelRatio = (): UniformNode<'float', number> => {
          if (!this.#pr) {
            const node = (this.#pr = uniform(1))
            node.onObjectUpdate(({ renderer }) => {
              const dpr =
                (
                  renderer as { getPixelRatio?: () => number } | null | undefined
                )?.getPixelRatio?.() ?? 1
              return node.value === dpr ? undefined : dpr
            })
          }
          return this.#pr
        }
        const computeCssScale = (centerView: Node<'vec3'>): Node<'float'> => {
          const clipCenter = cameraProjectionMatrix.mul(vec4(centerView, 1)).toConst()
          const projY = max(abs(proj.element(1).y), 1e-6)
          return clipCenter.w
            .max(1e-6)
            .mul(2)
            .mul(getPixelRatio())
            .div(projY.mul(max(viewportSize.y, 1)))
            .toConst()
        }
        const rollXY = (xy: Node<'vec2'>, rot: Node<'vec4'>): Node<'vec2'> => {
          const rx = rot.w.mul(rot.w).sub(rot.z.mul(rot.z)).toConst()
          const ry = rot.w.mul(rot.z).mul(2).toConst()
          const lenSq = rx.mul(rx).add(ry.mul(ry)).toConst()
          const hasRoll = lenSq.greaterThan(1e-8)
          const invLen = lenSq.max(1e-8).inverseSqrt().toConst()
          const c = hasRoll.select(rx.mul(invLen), float(1)).toConst()
          const s = hasRoll.select(ry.mul(invLen), float(0)).toConst()
          return vec2(xy.x.mul(c).sub(xy.y.mul(s)), xy.x.mul(s).add(xy.y.mul(c))).toConst()
        }
        const computeBillboardView = (local: Node<'vec3'>, group: GroupTransform): Node<'vec3'> => {
          const scaled = group ? local.mul(group.pos.w).toConst() : local
          const rolled = group ? rollXY(scaled.xy, group.rot) : scaled.xy
          const centerView = group
            ? mv.mul(vec4(group.pos.xyz, 1)).xyz.toConst()
            : mv.element(3).xyz
          const worldScaleX = length(mv.element(0).xyz).toConst()
          const worldScaleY = length(mv.element(1).xyz).toConst()
          const scaleFactor = !sizeAttenuation ? computeCssScale(centerView) : null
          const offX = (scaleFactor ? rolled.x.mul(scaleFactor) : rolled.x).mul(worldScaleX)
          const offY = (scaleFactor ? rolled.y.mul(scaleFactor) : rolled.y).mul(worldScaleY)
          const offZ = (scaleFactor ? scaled.z.mul(scaleFactor) : scaled.z).mul(worldScaleX)
          return centerView.add(vec3(offX, offY, offZ))
        }
        if (billboard === true) {
          this.#bv = computeBillboardView
          applyPlacement = (finalLocal, group, isShadow) =>
            isShadow ? viewToLocal(computeBillboardView(finalLocal, group)) : finalLocal
        } else if (billboard === 'y') {
          applyPlacement = (finalLocal, group) => {
            const scaled = group ? finalLocal.mul(group.pos.w).toConst() : finalLocal
            const rolled = group ? rollXY(scaled.xy, group.rot) : scaled.xy
            const centerLocal = group ? group.pos.xyz : vec3(0)
            const scaleFactor = !sizeAttenuation
              ? computeCssScale(
                  group ? mv.mul(vec4(centerLocal, 1)).xyz.toConst() : mv.element(3).xyz,
                )
              : null
            const sx = scaleFactor ? rolled.x.mul(scaleFactor) : rolled.x
            const sy = scaleFactor ? rolled.y.mul(scaleFactor) : rolled.y
            const sz = scaleFactor ? scaled.z.mul(scaleFactor) : scaled.z
            const e0 = mv
              .element(0)
              .xyz.div(max(length(mv.element(0).xyz), 1e-6))
              .toConst()
            const e1 = mv
              .element(1)
              .xyz.div(max(length(mv.element(1).xyz), 1e-6))
              .toConst()
            const e2 = mv
              .element(2)
              .xyz.div(max(length(mv.element(2).xyz), 1e-6))
              .toConst()
            const camRightLocal = vec3(e0.x, e1.x, e2.x)
            const camFwdLocal = vec3(e0.z, e1.z, e2.z)
            const xzRight = vec3(camRightLocal.x, 0, camRightLocal.z).toConst()
            const xzFallback = vec3(camFwdLocal.z, 0, camFwdLocal.x.negate()).toConst()
            const rawAxis = dot(xzRight, xzRight)
              .greaterThan(1e-8)
              .select(xzRight, xzFallback)
              .toConst()
            const rawLenSq = dot(rawAxis, rawAxis).toConst()
            const localRight = rawLenSq
              .greaterThan(1e-8)
              .select(rawAxis.mul(rawLenSq.max(1e-8).inverseSqrt()), vec3(1, 0, 0))
              .toConst()
            const localNormal = vec3(localRight.z.negate(), 0, localRight.x).toConst()
            return centerLocal
              .add(localRight.mul(sx))
              .add(vec3(0, sy, 0))
              .add(localNormal.mul(sz))
              .toConst()
          }
        } else {
          // billboard === false && sizeAttenuation === false
          applyPlacement = (finalLocal, group) => {
            const scaled = group ? finalLocal.mul(group.pos.w).toConst() : finalLocal
            const rotated = group
              ? (() => {
                  const t = cross(group.rot.xyz, scaled).mul(2).toConst()
                  return scaled.add(group.rot.w.mul(t)).add(cross(group.rot.xyz, t)).toConst()
                })()
              : scaled
            const centerLocal = group ? group.pos.xyz : vec3(0)
            const centerView = group
              ? mv.mul(vec4(centerLocal, 1)).xyz.toConst()
              : mv.element(3).xyz
            const cssScale = computeCssScale(centerView)
            return centerLocal.add(rotated.mul(cssScale)).toConst()
          }
        }
      }

      // The anchor motion scales about, and the size switch's anchor.
      const motionCenter = (): Node<'vec2'> =>
        (runMotion?.xy ?? source?.center ?? glyphRect.xy.add(glyphRect.zw).mul(0.5)).toConst()
      const basePositionOf = (quad: Node<'vec2'>): Node<'vec2'> =>
        glyphRect.xy.add(glyphRect.zw.sub(glyphRect.xy).mul(quad)).toConst()
      // What both graphs do with the moved position: the backend's extension, the size switch
      // and the shared varyings. Returns the drawn position.
      const idxOf = () => (runMotion?.z ?? indexSource ?? float(instanceIndex)).toConst()
      const metaOf = (builder?: NodeBuilder) =>
        keepGlyph || hasGeomAttr(builder, 'sdfMeta') ? getGlyphMeta() : null
      const clipOf = (builder?: NodeBuilder) =>
        hasGeomAttr(builder, 'sdfClip') ? getGlyphClip() : glyphRect
      const finishVertex = (
        quad: Node<'vec2'>,
        center: Node<'vec2'> | null,
        position: Node<'vec2'>,
        motionScale: Node<'float'>,
        glyphIndex?: Node<'float'>,
        builder?: NodeBuilder,
      ): Node<'vec3'> => {
        const metaNode = metaOf(builder)
        const depth = metaNode ? metaNode.y : getUniformDepth()
        const builderRec = builder as (NodeBuilder & Record<symbol, unknown>) | undefined
        if (builderRec) Reflect.deleteProperty(builderRec, MVP_COLUMNS_KEY)

        const isShadowPassVertex = hasCustomPlacement && drawsShadow(builder)

        const emitBody = (
          group: { readonly pos: Node<'vec4'>; readonly rot: Node<'vec4'> } | null,
          onDrawn?: (drawnPosition: Node<'vec2'>) => boolean,
        ): Node<'vec3'> | null => {
          let uvValue: Node<'vec2'> = quad
          const uvSlot =
            fillUv || options.vertex
              ? ({
                  assign(next: Node<'vec2'>) {
                    uvValue = next
                  },
                } as unknown as Node<'vec2'>)
              : null
          const drawnPosition =
            extendVertex?.(quad, glyphRect, position, depth, motionScale, uvSlot, builder) ??
            position
          if (fillUv) writeReadVarying(fillUv, uvValue)
          if (!builder || this.needsLocalVarying(builder)) localVarying.assign(drawnPosition)
          // A fill can read `position` through a node the setup-time check cannot see into.
          else if (this.#fn) writeReadVarying(localVarying, drawnPosition)
          if (onDrawn?.(drawnPosition)) return null
          const localPosition = vec3(drawnPosition, depth)
          const vertex = options.vertex
          if (!vertex) return applyPlacement(localPosition, group, isShadowPassVertex)
          const place = () =>
            vertex({
              position: localPosition,
              center: center!,
              uv: uvValue,
              glyphIndex: glyphIndex ?? idxOf(),
              sequence: metaNode ? metaNode.x : float(0),
              rect: glyphRect,
              clip: clipOf(builder),
            })
          // On r188 a nested hook must expose its return value to TSL before
          // the size-switch stack analyzes writes inside the hook's branches.
          return applyPlacement(keepGlyph ? Fn(place)() : place(), group, isShadowPassVertex)
        }

        if (!center || !keepGlyph) return emitBody(loadGroupTransform(builder))!

        const batched = isBatchedGlyphGeometry(geomOf(builder))
        if (batched && !this.batchedKeep()) {
          throw new Error(
            'ultra-text: batched glyph geometry does not support analytic size switching',
          )
        }
        const group = batched ? loadGroupTransform(builder) : null
        const fastClip = !hasCustomPlacement && canUseFastClipSpace(builder, this)
        const clipOut = fastClip ? vec4(2, 2, 2, 1).toVar() : null
        const outPosition =
          fastClip && !writesVelocity(builder) ? null : vec3(center, depth).toVar()
        if (builderRec) {
          if (clipOut) builderRec[KEEP_CLIP_KEY] = clipOut
          else Reflect.deleteProperty(builderRec, KEEP_CLIP_KEY)
        }
        // The un-animated anchor and the unscaled em decide BEFORE extendVertex and options.vertex,
        // so dropped glyphs skip skirt dilation, sdfTrim, color/tone pow, and custom vertex hooks.
        const keep = keepGlyph(center, metaNode as Node<'vec3'>, {
          ...(builder ? { builder } : {}),
          ...(group ? { groupTransform: group } : {}),
        })
        const isShadow = drawsShadow(builder)
        If(keep, () => {
          const placed = emitBody(group, (drawnPosition) => {
            if (isShadow) {
              this.#cv.assign(vec4(0, 0, 0, glyphColor.a))
            } else {
              const workingColor = srgbAttributeToWorking(vec3(glyphColor.rgb)).toConst()
              this.#cv.assign(vec4(workingColor, glyphColor.a))
              if (
                this.#gt &&
                !this.#fn &&
                !(builder?.material as { wireframe?: boolean } | undefined)?.wireframe
              ) {
                this.#gt.assign(this.tone!.inkTerms(workingColor))
              }
            }
            if (!clipOut || options.vertex) return false
            const extClip = this.extensionClipSpace(builder!)
            const cols = !extClip
              ? (builderRec?.[MVP_COLUMNS_KEY] as SharedMvpColumns | undefined)
              : undefined
            const fast =
              extClip ??
              (cols
                ? cols.colX.mul(drawnPosition.x).add(cols.colY.mul(drawnPosition.y)).add(cols.colZW)
                : null)
            if (!fast) return false
            clipOut.assign(fast)
            outPosition?.assign(vec3(drawnPosition, depth))
            return true
          })
          if (placed) {
            clipOut?.assign(cameraProjectionMatrix.mul(modelViewMatrix.mul(vec4(placed, 1))))
            outPosition?.assign(placed)
          }
        })
        return outPosition ?? vec3(0)
      }

      // Static text: the motion graph's disabled branch alone, without its clock, waves and
      // slide timeline. Only the size switch or a custom vertex hook reads the anchor.
      const staticPosition = (builder?: NodeBuilder): Node<'vec3'> => {
        const quad = positionGeometry.xy
        const center = keepGlyph || options.vertex ? motionCenter() : null
        return finishVertex(quad, center, basePositionOf(quad), float(1), undefined, builder)
      }
      // Reused expressions need shader locals as well as shared JavaScript nodes;
      // otherwise the motion/clip expressions expand repeatedly in generated WGSL.
      // Immutable intermediates use toConst(); only the accumulated position mutates.
      const animatedPosition = (builder?: NodeBuilder): Node<'vec3'> => {
        const quad = positionGeometry.xy
        const center = motionCenter()
        const basePosition = basePositionOf(quad)
        const sequence = metaOf(builder)?.x ?? float(0)
        const glyphIndex = idxOf()
        const [me, mm, mstr, mspd, mstg] = this.#motion()
        const clock = time.mul(mspd).toConst()
        const wave = sin(clock.mul(Math.PI * 2).sub(glyphIndex.mul(mstg).mul(Math.PI * 2)))
        const pulse = wave.mul(0.5).add(0.5).toConst()

        const m = (code: number) => int(mm).equal(code)
        const isOpacity = m(1)
        const isOffset = m(3)
        const isAll = m(8).toConst()

        const scale = m(2)
          .select(
            float(0.86).add(pulse.mul(0.22)),
            isAll.select(float(0.94).add(pulse.mul(0.08)), float(1)),
          )
          .toConst()
        const animated = vec2(center.add(basePosition.sub(center).mul(scale))).toVar()
        const offsetX = sin(clock.mul(3.1).add(glyphIndex.mul(0.55)))
          .mul(mstr)
          .mul(0.32)
        const offsetY = cos(clock.mul(2.7).add(glyphIndex.mul(0.45)))
          .mul(mstr)
          .mul(0.18)
        animated.x.addAssign(isOffset.select(offsetX, 0))
        animated.y.addAssign(
          isOffset.select(
            offsetY,
            isAll.select(
              sin(clock.mul(2.5).add(glyphIndex.mul(0.35)))
                .mul(mstr)
                .mul(0.16),
              0,
            ),
          ),
        )

        const enterDuration = 0.58
        const holdDuration = 1.15
        const exitDuration = 0.24
        const sequenceSpan = this.maxSequence.mul(mstg).toConst()
        const cycle = max(
          sequenceSpan.add(enterDuration + holdDuration + exitDuration),
          0.001,
        ).toConst()
        const slidePhase = mod(clock, cycle).toConst()
        const localPhase = slidePhase.sub(sequence.mul(mstg)).toConst()
        const enterT = clamp(localPhase.div(enterDuration), 0, 1)
        const inverseEnter = float(1).sub(enterT).toConst()
        const easeOut = float(1).sub(inverseEnter.mul(inverseEnter).mul(inverseEnter))
        const exitStart = sequenceSpan.add(enterDuration + holdDuration).toConst()
        const exitT = clamp(slidePhase.sub(exitStart).div(exitDuration), 0, 1).toConst()
        const travelRatio = localPhase
          .lessThan(0)
          .select(
            float(1),
            localPhase
              .lessThan(enterDuration)
              .select(
                float(1).sub(easeOut),
                slidePhase
                  .lessThan(exitStart)
                  .select(float(0), exitT.mul(exitT).mul(exitT).negate()),
              ),
          )
          .toConst()
        const clipBox = clipOf(builder)
        const clipSize = clipBox.zw.sub(clipBox.xy).toConst()
        const slideTravel = (axis: Node<'float'>) =>
          max(mstr, axis.mul(1.18)).mul(travelRatio).toConst()
        const verticalTravel = slideTravel(clipSize.y)
        const horizontalTravel = slideTravel(clipSize.x)
        animated.x.addAssign(
          m(6).select(horizontalTravel, m(7).select(horizontalTravel.negate(), 0)),
        )
        animated.y.addAssign(m(4).select(verticalTravel.negate(), m(5).select(verticalTravel, 0)))

        const animationEnabled = me.greaterThan(0.5).and(int(mm).notEqual(0)).toConst()
        const finalPosition = vec2(animationEnabled.select(animated, basePosition)).toConst()
        const animatedAlpha = isOpacity.select(
          float(0.25).add(pulse.mul(0.75)),
          isAll.select(float(0.55).add(pulse.mul(0.45)), float(1)),
        )

        const motionScale = animationEnabled.select(scale, 1)
        const drawnPosition = finishVertex(
          quad,
          center,
          finalPosition,
          motionScale,
          glyphIndex,
          builder,
        )
        this.#av.assign(animationEnabled.select(animatedAlpha, 1))
        return drawnPosition
      }
      const positionNode = Fn<Node<'vec3'>>(animated ? animatedPosition : staticPosition)()
      this.positionNode = positionNode
      if (this.#cs) {
        this.castShadowPositionNode =
          billboard === true
            ? Fn<Node<'vec3'>>((builder?: NodeBuilder) => {
                const local = positionNode
                if (drawsShadow(builder)) return local
                const group = loadGroupTransform(builder)
                return viewToLocal(this.#bv!(local, group))
              })()
            : positionNode
      }
      const painted = paint?.(this.colorVarying.rgb)
      this.#bc = painted?.rgb ?? this.colorVarying.rgb
      this.#cw = painted?.weight ?? float(0)
      this.#fn =
        options.fill && fillUv && fillIndex
          ? options.fill({
              uv: fillUv,
              position: localVarying,
              color: this.baseColor,
              colorWeight: this.colorWeight,
              glyphIndex: fillIndex,
            })
          : null

      // A quad's padding reaches past its block, so the clip would cut its wireframe's edges.
      this.#ic = new ConditionalBranchNode(
        bool(true),
        () => {
          const clipVarying = varying(getGlyphClip(), 'vUltraTextClip').setInterpolation(
            'flat',
            'either',
          )
          return outsideWireframe(
            localVarying.x
              .greaterThanEqual(clipVarying.x)
              .and(localVarying.y.greaterThanEqual(clipVarying.y))
              .and(localVarying.x.lessThanEqual(clipVarying.z))
              .and(localVarying.y.lessThanEqual(clipVarying.w)),
            () => bool(true),
          )
        },
        (builder) => hasGeomAttr(builder, 'sdfClip'),
      ) as unknown as Node<'bool'>
    }
    if (deferGraph) this.#bg = build
    else build()
    if (animated && options.motion) this.setMotion(options.motion)
  }

  /** @internal Materializes the deferred base TSL graph when a fallback build needs it. */
  protected ensureBaseGraph(): void {
    this.#bg?.()
  }

  /** @internal */
  #initUniformDepth(): UniformNode<'float', number> {
    const node = (this.#ud ??= uniform(0))
    return node.onObjectUpdate(({ object }) => {
      const z = (object as { geometry?: BuilderGeometry } | null)?.geometry?.[UNIFORM_DEPTH] ?? 0
      return node.value === z ? undefined : z
    })
  }

  /**
   * @internal Locks the shared uniform depth to a constant value (`updateType = NONE`) for
   * private single-mesh materials, or passes `null` to restore per-object updates.
   */
  lockUniformDepth(depth: number | null): void {
    if (depth === null) {
      this.#initUniformDepth()
      return
    }
    const node = (this.#ud ??= uniform(0))
    node.value = depth
    node.updateType = NodeUpdateType.NONE
  }

  /** @internal Whether the vertex stage needs to emit `vUltraTextLocal` for this build. */
  protected needsLocalVarying(builder: NodeBuilder): boolean {
    return this.#fn !== null || hasGeomAttr(builder, 'sdfClip')
  }

  /** @internal The ink's alpha: the CSS colour's, times the motion's for animated text. */
  protected inkAlpha(): Node<'float'> {
    return this.animated ? this.colorVarying.a.mul(this.#av) : this.colorVarying.a
  }

  /**
   * Attach one backend's beauty and shadow coverage to the shared graph. `folded` says the
   * beauty coverage holds the factor `toned()` returns for the ink's own alpha.
   */
  protected applyCoverage(
    coverage: Node<'float'>,
    shadowCoverage: Node<'float'>,
    shadowCutoff: Node<'float'>,
    paint?: Node<'vec4'>,
    folded = false,
  ): void {
    const fill = this.fillNode
    const paintedAlpha = paint?.a ?? (fill ? coverage.mul(clamp(fill.a, 0, 1)) : coverage)
    const castCoverage = fill && !paint ? shadowCoverage.mul(clamp(fill.a, 0, 1)) : shadowCoverage
    const inked = (covered: Node<'float'>): Node<'float'> => {
      const ink = covered.mul(this.colorVarying.a)
      return this.animated ? ink.mul(this.#av) : ink
    }
    const pass = <T extends Node>(beauty: T, shadow: T): T =>
      this.#cs ? outsideShadowPass(beauty, shadow) : beauty
    // A folded factor times the ink's alpha is the converted coverage, clamped as one.
    // Shadow passes keep the exact product.
    const alpha = (
      folded
        ? pass(min(1, inked(paintedAlpha)), inked(castCoverage))
        : inked(pass(paintedAlpha, castCoverage))
    ).toConst()
    // Wireframe lines take the ink with none of the coverage, which is zero along a quad's
    // edges. A paint's colour means nothing outside its shape, so lines keep the CSS colour,
    // lifted toward white until it reaches the line floor. Built lazily on first wireframe use.
    const getWire = lazy(() => {
      const lineAlpha = this.inkAlpha().toConst()
      const lineInk = vec3(fill?.rgb ?? this.baseColor).toConst()
      const lineInkLuminance = luminance(lineInk).toConst()
      const lineLift = clamp(
        float(WIREFRAME_LINE_LUMINANCE)
          .sub(lineInkLuminance)
          .div(max(float(1).sub(lineInkLuminance), 1e-4)),
        0,
        1,
      )
      return {
        color: vec4(mix(lineInk, vec3(1), lineLift), lineAlpha),
        alpha: lineAlpha,
      }
    })
    this.colorNode = outsideWireframe(
      vec4(pass(paint?.rgb ?? fill?.rgb ?? this.baseColor, vec3(0)), alpha),
      () => getWire().color,
    )
    this.maskNode = this.insideClip.and(
      outsideWireframe(alpha, () => getWire().alpha).greaterThan(0.001),
    )
    if (this.#cs) {
      this.maskShadowNode = this.insideClip
        .and(castCoverage.greaterThan(shadowCutoff))
        .and(this.inkAlpha().greaterThan(shadowCutoff))
    }
  }

  /**
   * Beauty coverage of text ink as a browser would show it, or the same node when the
   * material has no tone. The ink is the instance colour, whose terms reach the fragment
   * through one flat varying, unless a fill graph supplies the colour per fragment.
   * `tableGate` is for a model whose table stops at a size. Shadow masks, colour layers and
   * shape paint must keep the exact coverage.
   *
   * The ink's own alpha is part of the mask a browser blends: the CSS colour's alpha and
   * opacity, the motion's, a fill's. The result is the factor that `applyCoverage` multiplies
   * by that alpha, so the caller passes it `folded`. `fold` false converts as for opaque ink,
   * for a caller that composes the result with other coverages first.
   */
  protected toned(
    coverage: Node<'float'>,
    ink?: Node<'vec3'>,
    tableGate?: Node<'float'>,
    fold = true,
  ): Node<'float'> {
    const tone = this.tone
    if (!tone) return coverage
    let opacity: Node<'float'> | undefined
    if (fold) {
      opacity = this.inkAlpha()
      if (this.fillNode) opacity = opacity.mul(clamp(this.fillNode.a, 0, 1))
    }
    return tone.apply(coverage, ink ? tone.inkTerms(ink).toConst() : this.#gt!, tableGate, opacity)
  }

  /**
   * Follows a recaptured tone through the uniforms. False means this material was built for
   * a tone of another kind, because the conversion or a model's extra nodes would have to
   * appear or go: the caller rebuilds the material.
   */
  setTone(tone: ResolvedTextTone | null): boolean {
    const current = this.tone
    if (!current || !tone || !current.fits(tone)) return !current && !tone
    current.update(tone)
    return true
  }

  /**
   * Rebuilds an equivalent material from this one's original construction options.
   *
   * Three's `Material.clone()` constructs the concrete class with **no arguments** and
   * copies properties across. This graph cannot survive that: it closes over required
   * options — an atlas and its metrics on the SDF backend, outline tables on Windfoil —
   * so the argument-less twin threw before `copy()` ever ran, and three's generic node
   * property copy would hand the twin a graph still wired to the *source's* uniforms,
   * leaving its own knobs connected to nothing. {@link remake} re-runs the constructor
   * with the stored options instead, rebuilding a private graph over the same shared
   * resources (the atlas texture is shared on purpose); the loop then carries the current
   * value of every numeric uniform knob — this class's and any subclass's, discovered as
   * own properties — into the twin's own uniforms, and the classic scalar-flag copy brings
   * side, opacity, blending, visibility, wireframe and friends. The tone's uniforms live on
   * its own object, so its current values are handed over whole. The one non-numeric uniform
   * in the family, the SDF unit range, is derived from the options and already correct in
   * the twin. Hand edits made to the node graph after construction are deliberately not
   * carried, and subclasses inherit all of this untouched because each passes its own
   * options object through `super()`. A static material's clone is static.
   */
  override clone(): this {
    return this.withMotion()
  }

  /** @internal */
  protected copySubclassUniforms?(target: this): void

  /**
   * @internal The animated twin of a static material: rebuilt like `clone()` with the
   * motion graph and `motion`, carrying every other state. Motion knobs `motion` leaves out
   * take their defaults.
   */
  withMotion(motion?: SdfMotionOptions): this {
    const twin = this.#rm(motion)
    // The classic fixed-list scalar copy — side, opacity, blending, visibility and friends —
    // not NodeMaterial's generic property pass, which would re-wire this rebuilt graph back
    // into the source's nodes. Wireframe sits above the base list, so it rides separately.
    Material.prototype.copy.call(twin, this)
    twin.wireframe = this.wireframe
    twin.maxSequence.value = this.#maxSeq.value
    if (!motion && this.#m) {
      const target = twin.#motion()
      for (let i = 0; i < 5; i++) target[i]!.value = this.#m[i]!.value
    }
    this.copySubclassUniforms?.(twin)
    for (const key in twin) {
      const target = twin[key as keyof this] as { isUniformNode?: boolean; value: unknown } | null
      if (
        target?.isUniformNode &&
        typeof target.value === 'number' &&
        !(motion && key.startsWith('motion'))
      ) {
        target.value = (this[key as keyof this] as { value: number }).value
      }
    }
    if (this.tone) twin.tone?.update(this.tone.resolved)
    return twin
  }

  /**
   * Writes the given motion fields into the uniforms; safe to call every frame. Throws on a
   * static material (`motion: false`), which has no motion graph to drive.
   */
  setMotion(options: SdfMotionOptions): this {
    if (!this.animated) throw new Error('ultra-text: setMotion() cannot run with motion: false')
    const m = this.#m!
    if (options.enabled !== undefined) m[0].value = options.enabled ? 1 : 0
    if (options.mode !== undefined) m[1].value = modeCode(options.mode)
    if (options.strength !== undefined) m[2].value = Math.max(0, options.strength)
    if (options.speed !== undefined) m[3].value = Math.max(0, options.speed)
    if (options.stagger !== undefined) m[4].value = Math.max(0, options.stagger)
    return this
  }
}
