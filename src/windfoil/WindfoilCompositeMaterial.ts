import {
  SRGBColorSpace,
  type Node,
  type NodeBuilder,
  type StorageBufferNode,
  type UniformNode,
} from 'three/webgpu'
import {
  Fn,
  If,
  attribute,
  clamp,
  float,
  uint,
  uniform,
  varying,
  varyingProperty,
  vec4,
  wgslFn,
  workingToColorSpace,
} from 'three/tsl'

import {
  GlyphTextMaterial,
  runBeautyClipDiffuseColor,
  srgbAttributeToWorking,
  type GlyphTextMaterialOptions,
} from '../text/GlyphTextMaterial.js'
import {
  BoundStorageNode,
  createWindfoilCoverage,
  lazyFloat,
  perBuilder,
  windfoilPixelMetrics,
  windfoilVertexExtension,
  type WindfoilVertexClip,
} from './coverage.js'
import { WINDFOIL_SOLID, WINDFOIL_TREE_DEPTH } from './layerGrid.js'
import type { createWindfoilPaintFunctions } from './paintNodes.js'
import type { WindfoilMaterialOptions } from './WindfoilMaterial.js'

const clipCoverageFn = wgslFn<{
  layerCount: Node<'float'>
  pixelLow: Node<'vec2'>
  pixelHigh: Node<'vec2'>
  clipBounds: Node<'vec4'>
  invArea: Node<'float'>
}>(
  'fn windfoil_clip_coverage(layerCount: f32, pixelLow: vec2f, pixelHigh: vec2f, clipBounds: vec4f, invArea: f32) -> f32 {' +
    'if (layerCount >= 0.0) { return 1.0; }' +
    'let overlap = max(min(pixelHigh, clipBounds.zw) - max(pixelLow, clipBounds.xy), vec2f(0.0));' +
    'return overlap.x * overlap.y * invArea;}',
)
const clipCoverageNode = (clipCoverageFn({} as never) as unknown as { readonly functionNode: Node })
  .functionNode

function buildLayerKernels(layersName: string) {
  const layers = `${layersName}.value`
  const layerListFn = wgslFn<{
    layerStart: Node<'uint'>
    position: Node<'vec2'>
    pixelLow: Node<'vec2'>
    pixelHigh: Node<'vec2'>
  }>(
    `fn windfoil_layer_list(layerStart: u32, position: vec2f, pixelLow: vec2f, pixelHigh: vec2f) -> vec2u {` +
      `let windfoilGrid = ${layers}[layerStart * 12u + 11u];` +
      `var windfoilCell = windfoilGrid + 4u;` +
      `if (${layers}[windfoilGrid] > 0u) {` +
      `var origin = vec2f(bitcast<f32>(${layers}[windfoilGrid + 1u]), bitcast<f32>(${layers}[windfoilGrid + 2u]));` +
      `var side = bitcast<f32>(${layers}[windfoilGrid + 3u]);` +
      `var candidate = windfoilGrid + 8u;` +
      `let top = ${layers}[windfoilGrid + 4u];` +
      `let span = f32(1u << top);` +
      `let cellStep = side / span;` +
      `let invCellStep = span / side;` +
      `let index = clamp(floor((position - origin) * invCellStep), vec2f(0.0), vec2f(span - 1.0));` +
      `let corner = fma(index, vec2f(cellStep), origin);` +
      `let topMargin = cellStep * 0.125;` +
      `var descend = true;` +
      `if (all(pixelLow >= corner - vec2f(topMargin)) && all(pixelHigh <= corner + vec2f(cellStep + topMargin))) {` +
      `let topCell = ${layers}[${layers}[windfoilGrid + 7u] + u32(fma(index.y, span, index.x))];` +
      `windfoilCell = topCell;` +
      `let firstChild = ${layers}[topCell];` +
      `if (firstChild == 0u) { descend = false; } else {` +
      `let halfStep = cellStep * 0.5;` +
      `let stepXY = step(corner + vec2f(halfStep), position);` +
      `origin = fma(stepXY, vec2f(halfStep), corner);` +
      `side = halfStep;` +
      `candidate = firstChild + u32(fma(stepXY.y, 6.0, stepXY.x * 3.0));` +
      `}` +
      `}` +
      `if (descend) {` +
      `for (var d = 0u; d < ${WINDFOIL_TREE_DEPTH + 1}u; d++) {` +
      `let margin = side * 0.125;` +
      `if (!(all(pixelLow >= origin - vec2f(margin)) && all(pixelHigh <= origin + vec2f(side + margin)))) { break; }` +
      `windfoilCell = candidate;` +
      `let child = ${layers}[candidate];` +
      `if (child == 0u) { break; }` +
      `side *= 0.5;` +
      `let stepXY = step(origin + vec2f(side), position);` +
      `origin = fma(stepXY, vec2f(side), origin);` +
      `candidate = child + u32(fma(stepXY.y, 6.0, stepXY.x * 3.0));` +
      `}` +
      `}` +
      `}` +
      `let offset = windfoilCell + 1u;` +
      `return vec2u(${layers}[offset], ${layers}[offset + 1u]);}`,
  )
  const layerListNode = (layerListFn({} as never) as unknown as { readonly functionNode: Node })
    .functionNode
  return {
    layers,
    layerListNode,
    byFace: new WeakMap<Node, FaceCompositeKernels>(),
  }
}

function buildBeautyKernel(
  layers: string,
  layerListNode: Node,
  entryCoverageNode: Node,
  evaluatePaintNode: Node,
) {
  return wgslFn<{
    layerStart: Node<'uint'>
    layerCount: Node<'float'>
    clipBounds: Node<'vec4'>
    position: Node<'vec2'>
    metrics: Node<'vec4'>
    foreground: Node<'vec4'>
  }>(
    `fn windfoil_composite(layerStart: u32, layerCount: f32, clipBounds: vec4f, position: vec2f, metrics: vec4f, foreground: vec4f) -> vec4f {` +
      `let halfSize = metrics.xy * 0.5;` +
      `let pixelLow = position - halfSize;` +
      `let pixelHigh = position + halfSize;` +
      `let invArea = metrics.z * metrics.w;` +
      `var windfoilComposite = vec4f(0.0);` +
      `let clipped = windfoil_clip_coverage(layerCount, pixelLow, pixelHigh, clipBounds, invArea);` +
      `if (clipped >= ${1 / 1024}) {` +
      `let range = windfoil_layer_list(layerStart, position, pixelLow, pixelHigh);` +
      `for (var i = range.x; i < range.y; i++) {` +
      `let entry = ${layers}[i];` +
      `let row = (entry & ${WINDFOIL_SOLID - 1}u) * 12u;` +
      `let coverage = windfoil_entry_coverage(entry, row, position, metrics.xy, pixelLow, pixelHigh, invArea);` +
      `if (coverage < ${1 / 1024}) { continue; }` +
      `let paint = windfoil_evaluate_paint(${layers}[row + 8u], position, foreground);` +
      `windfoilComposite += paint * (coverage * (1.0 - windfoilComposite.a));` +
      `if (windfoilComposite.a > 0.998) { break; }` +
      `}` +
      `}` +
      `if (windfoilComposite.a > 0.0) {` +
      `return vec4f(windfoilComposite.rgb / windfoilComposite.a, windfoilComposite.a * clipped);` +
      `}` +
      `return vec4f(0.0);}`,
    [clipCoverageNode, layerListNode, entryCoverageNode, evaluatePaintNode],
  )
}

function buildShadowKernel(layers: string, layerListNode: Node, entryCoverageNode: Node) {
  return wgslFn<{
    layerStart: Node<'uint'>
    layerCount: Node<'float'>
    clipBounds: Node<'vec4'>
    position: Node<'vec2'>
    metrics: Node<'vec4'>
    shadowCutoff: Node<'float'>
    fgAlpha: Node<'float'>
  }>(
    `fn windfoil_composite_shadow(layerStart: u32, layerCount: f32, clipBounds: vec4f, position: vec2f, metrics: vec4f, shadowCutoff: f32, fgAlpha: f32) -> f32 {` +
      `let halfSize = metrics.xy * 0.5;` +
      `let pixelLow = position - halfSize;` +
      `let pixelHigh = position + halfSize;` +
      `let invArea = metrics.z * metrics.w;` +
      `var windfoilShadowUnion = 0.0;` +
      `let clipped = windfoil_clip_coverage(layerCount, pixelLow, pixelHigh, clipBounds, invArea);` +
      `if (clipped > shadowCutoff) {` +
      `let range = windfoil_layer_list(layerStart, position, pixelLow, pixelHigh);` +
      `let cutoff = shadowCutoff / clipped;` +
      `for (var i = range.x; i < range.y; i++) {` +
      `let entry = ${layers}[i];` +
      `let row = (entry & ${WINDFOIL_SOLID - 1}u) * 12u;` +
      `let coverage = windfoil_entry_coverage(entry, row, position, metrics.xy, pixelLow, pixelHigh, invArea);` +
      `if (coverage < ${1 / 1024}) { continue; }` +
      `var layerAlpha = bitcast<f32>(${layers}[row + 10u]);` +
      `if (fgAlpha < 1.0 && (${layers}[row + 9u] & 1u) != 0u) { layerAlpha *= fgAlpha; }` +
      `windfoilShadowUnion = fma(coverage * layerAlpha, 1.0 - windfoilShadowUnion, windfoilShadowUnion);` +
      `if (windfoilShadowUnion > cutoff) { break; }` +
      `}` +
      `}` +
      `return windfoilShadowUnion * clipped;}`,
    [clipCoverageNode, layerListNode, entryCoverageNode],
  )
}

interface FaceCompositeKernels {
  readonly entryCoverageNode: Node
  shadowFn?: ReturnType<typeof buildShadowKernel>
  readonly byPaint: WeakMap<Node, ReturnType<typeof buildBeautyKernel>>
}

type LayerKernels = ReturnType<typeof buildLayerKernels>
let defaultLayerKernels: LayerKernels | null = null

function getCompositeKernels(layersName: string, evaluateFaceNode: Node, evaluatePaintNode: Node) {
  const layerKernels =
    layersName === 'ultraWindfoilLayers'
      ? (defaultLayerKernels ??= buildLayerKernels(layersName))
      : buildLayerKernels(layersName)
  let faceKernels = layerKernels.byFace.get(evaluateFaceNode)
  if (!faceKernels) {
    const entryCoverageFn = wgslFn<{
      entry: Node<'uint'>
      row: Node<'uint'>
      position: Node<'vec2'>
      size: Node<'vec2'>
      pixelLow: Node<'vec2'>
      pixelHigh: Node<'vec2'>
      invArea: Node<'float'>
    }>(
      `fn windfoil_entry_coverage(entry: u32, row: u32, position: vec2f, size: vec2f, pixelLow: vec2f, pixelHigh: vec2f, invArea: f32) -> f32 {` +
        `if (entry >= ${WINDFOIL_SOLID}u) { return 1.0; }` +
        `let box = vec4f(` +
        `bitcast<f32>(${layerKernels.layers}[row + 4u]),` +
        `bitcast<f32>(${layerKernels.layers}[row + 5u]),` +
        `bitcast<f32>(${layerKernels.layers}[row + 6u]),` +
        `bitcast<f32>(${layerKernels.layers}[row + 7u])` +
        `);` +
        `if (any(pixelHigh < box.xy) || any(pixelLow > box.zw)) { return 0.0; }` +
        `let header = vec4f(` +
        `f32(${layerKernels.layers}[row]),` +
        `f32(${layerKernels.layers}[row + 1u]),` +
        `bitcast<f32>(${layerKernels.layers}[row + 2u]),` +
        `bitcast<f32>(${layerKernels.layers}[row + 3u])` +
        `);` +
        `let swap = (${layerKernels.layers}[row + 9u] & 2u) != 0u;` +
        `let center = select(position, position.yx, swap);` +
        `let extent = select(size, size.yx, swap);` +
        `let bounds = select(box, box.yxwz, swap);` +
        `return windfoil_evaluate_face(header, bounds, center, extent, invArea);}`,
      [evaluateFaceNode],
    )
    const entryCoverageNode = (
      entryCoverageFn({} as never) as unknown as { readonly functionNode: Node }
    ).functionNode
    faceKernels = { entryCoverageNode, byPaint: new WeakMap() }
    layerKernels.byFace.set(evaluateFaceNode, faceKernels)
  }
  let beautyFn = faceKernels.byPaint.get(evaluatePaintNode)
  if (!beautyFn) {
    beautyFn = buildBeautyKernel(
      layerKernels.layers,
      layerKernels.layerListNode,
      faceKernels.entryCoverageNode,
      evaluatePaintNode,
    )
    faceKernels.byPaint.set(evaluatePaintNode, beautyFn)
  }
  return {
    beautyFn,
    getShadowFn: () =>
      (faceKernels.shadowFn ??= buildShadowKernel(
        layerKernels.layers,
        layerKernels.layerListNode,
        faceKernels.entryCoverageNode,
      )),
  }
}

type AssignableNode<T extends string> = Node<T> & {
  toVar(name?: string): Node<T> & { setAssignable(value: boolean): Node<T> }
}

function localVar<T extends string>(node: Node<T>, name?: string): Node<T> {
  return (node as AssignableNode<T>).toVar(name).setAssignable(true)
}

export interface WindfoilCompositeMaterialOptions
  extends WindfoilMaterialOptions, GlyphTextMaterialOptions {
  readonly layers: StorageBufferNode<'uint'>
  readonly paintFunctions: ReturnType<typeof createWindfoilPaintFunctions>
  /** @internal Set `false` when every glyph rect lies inside its clip box and no custom fill/vertex can cross it. */
  readonly clipped?: boolean
}

/** Composites in encoded sRGB before the shared DOM/motion alpha multiplier. */
export class WindfoilCompositeMaterial extends GlyphTextMaterial {
  readonly shadowCutoff: UniformNode<'float', number> = uniform(0.5)
  /** The layer table with each glyph's cell index (see `appendWindfoilLayerGrids`). */
  readonly windfoilLayers: StorageBufferNode<'uint'>
  readonly #k: boolean
  readonly #u: boolean
  readonly #c: { current?: WindfoilVertexClip | undefined }

  /** @internal Skips `vUltraTextLocal` when every glyph is unclipped and no custom hook reads it. */
  protected override needsLocalVarying(_builder: NodeBuilder): boolean {
    return !this.#u
  }

  /** @internal */
  protected override copySubclassUniforms(target: this): void {
    target.shadowCutoff.value = this.shadowCutoff.value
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

  constructor(options: WindfoilCompositeMaterialOptions) {
    const bounds = attribute<'vec4'>('windfoilBounds', 'vec4')
    const fragmentBounds = varying(bounds, 'vUltraWindfoilBounds').setInterpolation(
      'flat',
      'either',
    )
    const range = attribute<'vec3'>('windfoilLayers', 'vec3')
    // The fragment truncates the first layer to an index: interpolated, that constant can arrive
    // a hair under itself (Safari's relaxed math on Apple GPUs) and walk another glyph's layer
    // list. Flat keeps it exact (from `either` vertex, all equal); the vertex stage reads the motion
    // index from `range.z`.
    const layerRange = varying(range.xy, 'vUltraWindfoilLayers').setInterpolation('flat', 'either')
    const position = varyingProperty('vec2', 'vUltraWindfoilPosition')
    const foreground = options.fill
      ? null
      : varying(
          attribute<'vec4'>('sdfColor', 'vec4').rgb,
          'vUltraWindfoilForeground',
        ).setInterpolation('flat', 'either')
    const clipBox: { current?: WindfoilVertexClip | undefined } = {}
    const extend = windfoilVertexExtension(bounds, position, undefined, (clip) => {
      clipBox.current = clip
    })
    super(options, extend, range.z)
    this.#k = !options.vertex && !options.keepGlyph
    const unclipped = (this.#u = options.clipped === false && !options.fill && !options.vertex)
    this.#c = clipBox
    this.name = 'ultra-text TSL Windfoil colour'
    this.windfoilLayers = options.layers
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))

    const { layers } = options
    const layersName = layers.name || (layers.setName('ultraWindfoilLayers'), 'ultraWindfoilLayers')
    const coverage = createWindfoilCoverage(options)
    const { evaluatePaintNode, buffers: paintBuffers } = options.paintFunctions.wgsl
    const kernels = getCompositeKernels(
      layersName,
      coverage.wgsl.evaluateFaceNode,
      evaluatePaintNode,
    )
    const shadowBuffers = [...coverage.wgsl.buffers, layers]
    const compositeBuffers = [...shadowBuffers, ...paintBuffers]

    // Screen-space derivatives must run in uniform control flow outside `If(this.insideClip)`.
    const getMetrics = perBuilder<Node<'vec4'>>(() => windfoilPixelMetrics(position).toConst())
    const getForeground = (): Node<'vec4'> =>
      this.fillNode
        ? vec4(
            (workingToColorSpace(this.fillNode.rgb, SRGBColorSpace) as unknown as Node<'vec4'>).rgb,
            clamp(this.fillNode.a, 0, 1),
          ).toConst()
        : vec4(foreground!, 1).toConst()

    const composite = Fn<Node<'vec4'>>((builder) => {
      const metrics = getMetrics(builder)
      const callComposite = () =>
        new BoundStorageNode(
          () =>
            kernels.beautyFn({
              layerStart: uint(layerRange.x),
              layerCount: layerRange.y,
              clipBounds: fragmentBounds,
              position,
              metrics,
              foreground: getForeground(),
            }),
          compositeBuffers,
          'vec4',
        ) as unknown as Node<'vec4'>
      const out = unclipped ? localVar(callComposite()) : localVar(vec4(0))
      const toneVisible = () => {
        If(out.a.greaterThan(0), () => {
          out.assign(vec4(srgbAttributeToWorking(out.rgb), out.a))
        })
      }
      if (unclipped) {
        toneVisible()
      } else {
        If(this.insideClip, () => {
          out.assign(callComposite())
          toneVisible()
        })
      }
      return out
    })().toConst()

    const shadow = lazyFloat(() =>
      Fn<Node<'float'>>((builder) => {
        const metrics = getMetrics(builder)
        return new BoundStorageNode(
          () =>
            kernels.getShadowFn()({
              layerStart: uint(layerRange.x),
              layerCount: layerRange.y,
              clipBounds: fragmentBounds,
              position,
              metrics,
              shadowCutoff: this.shadowCutoff,
              fgAlpha: this.fillNode ? clamp(this.fillNode.a, 0, 1) : float(1),
            }),
          shadowBuffers,
          'float',
        ) as unknown as Node<'float'>
      })().toConst(),
    )

    this.applyCoverage(composite.a, shadow, this.shadowCutoff, composite)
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
