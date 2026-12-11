import type { Node, NodeBuilder } from 'three/webgpu'
import {
  Fn,
  If,
  cameraProjectionMatrix,
  float,
  length,
  modelViewMatrix,
  uniform,
  vec2,
  vec3,
  viewportSize,
} from 'three/tsl'

import { isEmojiCandidate } from '../dom/clusters.js'
import { SNAPSHOT_FLAG_RUN_MOTION, snapshotFlags } from '../dom/markup.js'
import type { GlyphKeepContext, GlyphKeepHook } from '../text/GlyphTextMaterial.js'
import type {
  DomLayoutSnapshot,
  GlyphLayout,
  GlyphRequest,
  SdfAtlas,
  WindfoilGlyphOutline,
} from '../types.js'
import { fillWindfoilGlyphRect, fixedGlyphEm } from './geometry.js'
import type { WindfoilGlyphHeader } from './preprocessCore.js'

/**
 * Both batches keep a glyph whose projected em lies in [T·OVERLAP, T). The two pipelines
 * evaluate the same function on bit-identical inputs, but compilers may contract or
 * reassociate differently. Keeping the 2^-12 overlap strictly below T ensures static exact-hit
 * sizes (`em === T`, e.g. 96 px at 1x or 48 px at 2x) draw once in the analytic batch instead of
 * double-drawing every frame, while any glyph crossing the threshold is never dropped.
 */
const OVERLAP = 1 - 2 ** -12
/** Anchors on or behind the eye plane go to Windfoil; WGSL has no infinity literal. */
const BEHIND_EYE = 3e38
/** Below this floor, `threshold * OVERLAP` collapses into f32 subnormals. */
const MIN_THRESHOLD = 1e-30

const MVP_COLUMNS_KEY = Symbol.for('ultraTextMvpColumns')

const scratchRect: [number, number, number, number] = [0, 0, 0, 0]

export interface WindfoilSizeSwitch {
  /** Glyph keys drawn by the SDF companion when small and by Windfoil when large. */
  readonly keys: ReadonlySet<string>
  readonly sdf: GlyphKeepHook
  readonly windfoil: GlyphKeepHook
  /** The layout both batches draw: shared motion anchors plus each glyph's switch em. */
  layout(snapshot: DomLayoutSnapshot, fontEm?: boolean): DomLayoutSnapshot
  /** Registers newly appended switchable glyph keys and invalidates cached derived layouts. */
  addKeys(keys: Iterable<string>): void
}

export function assertThreshold(value: unknown): void {
  // Beyond the sentinel the f32 uniforms stop separating anchors behind the eye;
  // below MIN_THRESHOLD the overlap band collapses in f32.
  if (!(typeof value === 'number' && value >= MIN_THRESHOLD && value < BEHIND_EYE))
    throw new RangeError('DomSdf: sdfBelowPx must be a finite number of pixels above 0')
}

/**
 * The companion atlas as the size switch draws it: glyphs without outlines plus the
 * switchable ones. A switchable glyph whose raster came back as colour ink would change
 * artwork at the switch, so it is left to Windfoil alone. The view shares the atlas, which
 * stays owned by its builder; a null view means nothing is left to draw.
 */
export function companionView(
  atlas: SdfAtlas,
  missing: readonly string[],
  switchable: readonly GlyphRequest[],
): { readonly atlas: SdfAtlas | null; readonly keys: ReadonlySet<string> } {
  const keys = new Set(
    switchable
      .map((request) => request.key)
      .filter((key) => {
        const slot = atlas.glyphs.get(key)
        return !!slot && slot.color !== true
      }),
  )
  const kept = new Set([...missing, ...keys])
  return {
    keys,
    atlas: kept.size
      ? {
          ...atlas,
          glyphs: new Map([...atlas.glyphs].filter(([key]) => kept.has(key))),
          dispose() {
            /* Released by the builder that owns the atlas. */
          },
        }
      : null,
  }
}

/** Plain, drawable, single-paint outlines whose SDF raster shows the same artwork. */
export function switchableRequests(
  resolved: readonly {
    readonly request: GlyphRequest
    readonly outline: WindfoilGlyphOutline | null
  }[],
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
): GlyphRequest[] {
  return resolved.flatMap(({ request, outline }) => {
    if (request.shape !== undefined) return []
    const header = outline ? glyphs.get(request.key) : undefined
    return header &&
      header.monotonePieceCount > 0 &&
      !header.layers &&
      !header.clipBox &&
      !isEmojiCandidate(request.character)
      ? [request]
      : []
  })
}

export function createSizeSwitch(
  threshold: number,
  keys: ReadonlySet<string>,
  glyphs: ReadonlyMap<string, WindfoilGlyphHeader>,
  ordinalsOf: (snapshot: DomLayoutSnapshot) => Float32Array,
): WindfoilSizeSwitch {
  const keySet: Set<string> = keys instanceof Set ? (keys as Set<string>) : new Set(keys)
  const below = uniform(threshold)
  const belowWithOverlap = uniform(threshold * OVERLAP)
  // One layout function, so both pipelines compile the same WGSL for the decision.
  const projectedEm = Fn<
    [Node<'vec4'>, Node<'vec4'>, Node<'vec4'>, Node<'vec2'>, Node<'float'>],
    Node<'float'>
  >(([clip, axisX, axisY, halfViewport, em]) => {
    const w = clip.w
    const result = float(0).toVar()
    If(w.greaterThan(0), () => {
      // Scale by 1 / w before length() so extreme clip.w (w >= 1e17) cannot overflow w * w in f32.
      const invW = float(1).div(w).toConst()
      const ndc = clip.xy.mul(invW).toConst()
      const scale = halfViewport.mul(invW).toConst()
      const jx = axisX.xy.sub(ndc.mul(axisX.w)).mul(scale).toConst()
      const jy = axisY.xy.sub(ndc.mul(axisY.w)).mul(scale).toConst()
      // The largest singular value of [jx jy]: independent of roll, mirroring and shear, and
      // free of the cancellation in the eigenvalue formula.
      const stretch = length(vec2(jx.x.add(jy.y), jx.y.sub(jy.x)))
        .add(length(vec2(jx.x.sub(jy.y), jx.y.add(jy.x))))
        .mul(0.5)
      result.assign(stretch.mul(em))
    }).Else(() => {
      result.assign(float(BEHIND_EYE))
    })
    return result
  }).setLayout({
    name: 'ultraProjectedEm',
    type: 'float',
    inputs: [
      { name: 'clip', type: 'vec4' },
      { name: 'axisX', type: 'vec4' },
      { name: 'axisY', type: 'vec4' },
      { name: 'halfViewport', type: 'vec2' },
      { name: 'em', type: 'float' },
    ],
  })
  const mv = modelViewMatrix as unknown as Node<'mat4'> & { element(i: number): Node<'vec4'> }
  const emPixels = (
    anchor: Node<'vec2'>,
    meta: Node<'vec3'>,
    context?: GlyphKeepContext,
  ): Node<'float'> => {
    let colX: Node<'vec4'>
    let colY: Node<'vec4'>
    let colZW: Node<'vec4'>
    const group = context?.groupTransform
    if (group) {
      const m0 = cameraProjectionMatrix.mul(mv.element(0)).toConst()
      const m1 = cameraProjectionMatrix.mul(mv.element(1)).toConst()
      const m2 = cameraProjectionMatrix.mul(mv.element(2)).toConst()
      const m3 = cameraProjectionMatrix.mul(mv.element(3)).toConst()
      const gp = group.pos
      const gr = group.rot
      const s = gp.w
      const q2 = gr.xyz.add(gr.xyz).toConst()
      const xx = gr.x.mul(q2.x).toConst()
      const yy = gr.y.mul(q2.y).toConst()
      const zz = gr.z.mul(q2.z).toConst()
      const xy = gr.x.mul(q2.y).toConst()
      const xz = gr.x.mul(q2.z).toConst()
      const yz = gr.y.mul(q2.z).toConst()
      const wx = gr.w.mul(q2.x).toConst()
      const wy = gr.w.mul(q2.y).toConst()
      const wz = gr.w.mul(q2.z).toConst()
      colX = m0
        .mul(float(1).sub(yy).sub(zz))
        .add(m1.mul(xy.add(wz)))
        .add(m2.mul(xz.sub(wy)))
        .mul(s)
        .toConst()
      colY = m0
        .mul(xy.sub(wz))
        .add(m1.mul(float(1).sub(xx).sub(zz)))
        .add(m2.mul(yz.add(wx)))
        .mul(s)
        .toConst()
      const rz = vec3(xz.add(wy), yz.sub(wx), float(1).sub(xx).sub(yy))
        .mul(s.mul(meta.y))
        .add(gp.xyz)
        .toConst()
      colZW = m0.mul(rz.x).add(m1.mul(rz.y)).add(m2.mul(rz.z)).add(m3).toConst()
    } else {
      colX = cameraProjectionMatrix.mul(mv.element(0)).toConst()
      colY = cameraProjectionMatrix.mul(mv.element(1)).toConst()
      colZW = cameraProjectionMatrix.mul(mv.element(2).mul(meta.y).add(mv.element(3))).toConst()
    }
    const builder = context?.builder as (NodeBuilder & Record<symbol, unknown>) | undefined
    if (builder) builder[MVP_COLUMNS_KEY] = { colX, colY, colZW }
    return projectedEm(
      colX.mul(anchor.x).add(colY.mul(anchor.y)).add(colZW),
      colX,
      colY,
      viewportSize.mul(0.5),
      meta.z,
    ).toConst()
  }
  // A zero em marks glyphs that never switch: missing outlines, colour, layered and SVG glyphs.
  const fixed = (meta: Node<'vec3'>): Node<'bool'> => meta.z.lessThanEqual(0)
  let derived = new WeakMap<DomLayoutSnapshot, DomLayoutSnapshot>()
  let withFontEm: WeakMap<DomLayoutSnapshot, DomLayoutSnapshot> | undefined
  return {
    keys: keySet,
    // A NaN em compares false: the SDF batch drops it and Windfoil keeps it.
    sdf: (anchor, meta, context) => fixed(meta).or(emPixels(anchor, meta, context).lessThan(below)),
    windfoil: (anchor, meta, context) =>
      fixed(meta).or(emPixels(anchor, meta, context).lessThan(belowWithOverlap).not()),
    addKeys(added) {
      let changed = false
      for (const key of added) {
        if (!keySet.has(key)) {
          keySet.add(key)
          changed = true
        }
      }
      if (changed) {
        derived = new WeakMap()
        withFontEm = undefined
      }
    },
    layout(snapshot, fontEm = false) {
      const layouts = fontEm ? (withFontEm ??= new WeakMap()) : derived
      const cached = layouts.get(snapshot)
      if (cached) return cached
      const ordinals = ordinalsOf(snapshot)
      const srcGlyphs = snapshot.glyphs
      const outGlyphs = new Array<GlyphLayout>(srcGlyphs.length)
      let hasMotionOrigin = false
      for (let index = 0; index < srcGlyphs.length; index++) {
        const glyph = srcGlyphs[index]!
        const header =
          glyph.shapeGroup === undefined && keySet.has(glyph.glyphKey)
            ? glyphs.get(glyph.glyphKey)
            : undefined
        // Zero or below never switches; a dilating tone still reads the magnitude as the em
        // for Windfoil/Slug-only glyphs (SDF-only glyphs without headers stay 0).
        if (!header) {
          if (glyph.motionOrigin !== undefined) hasMotionOrigin = true
          const em = fontEm && glyphs.has(glyph.glyphKey) ? fixedGlyphEm(glyph) : glyph.switchEm
          outGlyphs[index] = { ...glyph, switchEm: em ? -Math.abs(em) : 0 }
          continue
        }
        hasMotionOrigin = true
        let motionOrigin = glyph.motionOrigin
        if (!motionOrigin) {
          fillWindfoilGlyphRect(glyph, header, header.bbox, scratchRect)
          motionOrigin = [
            (scratchRect[0] + scratchRect[2]) / 2,
            (scratchRect[1] + scratchRect[3]) / 2,
            ordinals[index]!,
          ]
        }
        outGlyphs[index] = {
          ...glyph,
          // Clamped above zero so a degenerate size still switches instead of meaning
          // "never", which would let both batches draw it.
          switchEm: Math.max(glyph.fontSize, 1e-30),
          motionOrigin,
        }
      }
      const result: DomLayoutSnapshot = {
        ...snapshot,
        sizeSwitched: true,
        glyphs: outGlyphs,
      }
      const flags = snapshotFlags.get(snapshot)
      if (flags !== undefined) {
        snapshotFlags.set(result, hasMotionOrigin ? flags | SNAPSHOT_FLAG_RUN_MOTION : flags)
      }
      layouts.set(snapshot, result)
      return result
    },
  }
}
