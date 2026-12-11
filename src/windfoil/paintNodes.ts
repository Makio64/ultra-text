import type { Node, StorageBufferNode } from 'three/webgpu'
import { wgslFn } from 'three/tsl'
import { BoundStorageNode } from './coverage.js'

const INV_TAU = 1 / (Math.PI * 2)

function buildPaintKernel(paintsName: string, stopsName: string, solidOnly: boolean) {
  const paints = `${paintsName}.value`
  const stops = `${stopsName}.value`
  const code = solidOnly
    ? `fn windfoil_evaluate_paint(paintIndex: u32, point: vec2f, foreground: vec4f) -> vec4f {` +
      `let base = paintIndex * 16u;` +
      `let kind = ${paints}[base] & 15u;` +
      `let color = unpack4x8unorm(${paints}[base + 3u]);` +
      `let resolved = select(color, vec4f(foreground.rgb, foreground.a * color.a), kind == 1u);` +
      `return vec4f(resolved.rgb * resolved.a, resolved.a);}`
    : `fn windfoil_evaluate_paint(paintIndex: u32, point: vec2f, foreground: vec4f) -> vec4f {` +
      `let base = paintIndex * 16u;` +
      `let flags = ${paints}[base];` +
      `let kind = flags & 15u;` +
      `if (kind < 2u) {` +
      `let color = unpack4x8unorm(${paints}[base + 3u]);` +
      `let resolved = select(color, vec4f(foreground.rgb, foreground.a * color.a), kind == 1u);` +
      `return vec4f(resolved.rgb * resolved.a, resolved.a);` +
      `}` +
      `var t = 0.0;` +
      `if (kind == 2u) {` +
      `t = fma(point.x, bitcast<f32>(${paints}[base + 10u]), fma(point.y, bitcast<f32>(${paints}[base + 11u]), bitcast<f32>(${paints}[base + 12u])));` +
      `} else {` +
      `let q = vec2f(` +
      `fma(point.x, bitcast<f32>(${paints}[base + 4u]), fma(point.y, bitcast<f32>(${paints}[base + 6u]), bitcast<f32>(${paints}[base + 8u]))),` +
      `fma(point.x, bitcast<f32>(${paints}[base + 5u]), fma(point.y, bitcast<f32>(${paints}[base + 7u]), bitcast<f32>(${paints}[base + 9u])))` +
      `);` +
      `if (kind == 3u) {` +
      `let delta = vec2f(bitcast<f32>(${paints}[base + 12u]), bitcast<f32>(${paints}[base + 13u]));` +
      `let r = bitcast<f32>(${paints}[base + 14u]);` +
      `let dr = bitcast<f32>(${paints}[base + 15u]);` +
      `let a = fma(-dr, dr, dot(delta, delta));` +
      `let b = fma(r, dr, dot(q, delta));` +
      `let c = fma(-r, r, dot(q, q));` +
      `if (abs(a) < 1e-12) {` +
      `if (abs(b) < 5e-13) { return vec4f(0.0); }` +
      `t = (0.5 * c) / b;` +
      `if (fma(dr, t, r) < 0.0) { return vec4f(0.0); }` +
      `} else {` +
      `let disc = fma(-a, c, b * b);` +
      `if (disc < 0.0) { return vec4f(0.0); }` +
      `let root = sqrt(disc);` +
      `let roots = (b + vec2f(-root, root)) / a;` +
      `let hi = max(roots.x, roots.y);` +
      `t = select(min(roots.x, roots.y), hi, fma(dr, hi, r) >= 0.0);` +
      `if (fma(dr, t, r) < 0.0) { return vec4f(0.0); }` +
      `}` +
      `} else {` +
      `t = fma(fract(fma(atan2(q.y, q.x), ${INV_TAU}, 1.0)), bitcast<f32>(${paints}[base + 13u]), -bitcast<f32>(${paints}[base + 12u]));` +
      `}` +
      `}` +
      `let extend = flags >> 4u;` +
      `let tExt = select(select(1.0 - abs(fma(fract(t * 0.5), 2.0, -1.0)), fract(t), extend == 1u), clamp(t, 0.0, 1.0), extend == 0u);` +
      `let firstRow = ${paints}[base + 1u] * 2u;` +
      `let count = ${paints}[base + 2u];` +
      `if (count == 2u) {` +
      `let prev = unpack4x8unorm(${stops}[firstRow + 1u]);` +
      `let next = unpack4x8unorm(${stops}[firstRow + 3u]);` +
      `return mix(vec4f(prev.rgb * prev.a, prev.a), vec4f(next.rgb * next.a, next.a), tExt);` +
      `}` +
      `var offset = 0.0;` +
      `var prevRaw = ${stops}[firstRow + 1u];` +
      `for (var i = 1u; i < count; i++) {` +
      `let row = firstRow + i * 2u;` +
      `let nextOffset = bitcast<f32>(${stops}[row]);` +
      `let nextRaw = ${stops}[row + 1u];` +
      `if (tExt < nextOffset || i + 1u >= count) {` +
      `let prev = unpack4x8unorm(prevRaw);` +
      `let next = unpack4x8unorm(nextRaw);` +
      `let frac = select(clamp((tExt - offset) / max(nextOffset - offset, 1e-9), 0.0, 1.0), 1.0, nextOffset == offset);` +
      `return mix(vec4f(prev.rgb * prev.a, prev.a), vec4f(next.rgb * next.a, next.a), frac);` +
      `}` +
      `offset = nextOffset;` +
      `prevRaw = nextRaw;` +
      `}` +
      `return vec4f(0.0);}`

  const fn = wgslFn<{
    paintIndex: Node<'uint'>
    point: Node<'vec2'>
    foreground: Node<'vec4'>
  }>(code)
  const evaluatePaintNode = (fn({} as never) as unknown as { readonly functionNode: Node })
    .functionNode
  return { fn, evaluatePaintNode }
}

type PaintKernel = ReturnType<typeof buildPaintKernel>
const defaultKernels: [PaintKernel | null, PaintKernel | null] = [null, null]

/** Evaluate premultiplied encoded-sRGB paint without derivatives. */
export function createWindfoilPaintFunctions({
  paints,
  stops,
  solidOnly = false,
}: {
  readonly paints: StorageBufferNode<'uint'>
  readonly stops: StorageBufferNode<'uint'>
  readonly solidOnly?: boolean
}) {
  const paintsName = paints.name || (paints.setName('ultraWindfoilPaints'), 'ultraWindfoilPaints')
  const stopsName = solidOnly
    ? 'ultraWindfoilStops'
    : stops.name || (stops.setName('ultraWindfoilStops'), 'ultraWindfoilStops')
  const kernel =
    paintsName === 'ultraWindfoilPaints' && (solidOnly || stopsName === 'ultraWindfoilStops')
      ? (defaultKernels[solidOnly ? 1 : 0] ??= buildPaintKernel(paintsName, stopsName, solidOnly))
      : buildPaintKernel(paintsName, stopsName, solidOnly)
  const buffers: readonly StorageBufferNode<'uint'>[] = solidOnly ? [paints] : [paints, stops]

  const evaluatePaint = (
    paintIndex: Node<'uint'>,
    point: Node<'vec2'>,
    foreground: Node<'vec4'>,
  ): Node<'vec4'> =>
    new BoundStorageNode(
      () => kernel.fn({ paintIndex, point, foreground }),
      buffers,
      'vec4',
    ) as unknown as Node<'vec4'>

  return {
    evaluatePaint,
    wgsl: {
      evaluatePaintNode: kernel.evaluatePaintNode,
      buffers,
    },
  }
}
