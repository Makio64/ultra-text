import type {
  DomLayoutSnapshot,
  GlyphLayout,
  RectLayout,
  TextBlockLayout,
  TextDecorationLayout,
} from '../types.js'

type Quad = readonly [number, number, number, number]

function eqVal(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a !== typeof b || !a || !b || typeof a !== 'object') return false
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false
    for (let i = 0; i < a.length; i++) if (!eqVal(a[i], b[i])) return false
    return true
  }
  const ra = a as Record<string, unknown>
  const rb = b as Record<string, unknown>
  for (const k in ra) {
    if (Object.hasOwn(ra, k) && (!Object.hasOwn(rb, k) || !eqVal(ra[k], rb[k]))) return false
  }
  for (const k in rb) {
    if (Object.hasOwn(rb, k) && !Object.hasOwn(ra, k)) return false
  }
  return true
}

const sameQuad = (a: Quad, b: Quad): boolean =>
  a === b || (a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3])

const sameTuple = (a: readonly number[] | undefined, b: readonly number[] | undefined): boolean =>
  a === b || (!!a && !!b && a.length === b.length && a.every((v, i) => v === b[i]))

export function sameDecoration(a: TextDecorationLayout, b: TextDecorationLayout): boolean {
  return (
    a === b ||
    (a.line === b.line &&
      a.offset === b.offset &&
      a.thickness === b.thickness &&
      sameQuad(a.color, b.color))
  )
}

function sameBlock(a: TextBlockLayout, b: TextBlockLayout): boolean {
  return (
    a === b ||
    (a.left === b.left &&
      a.firstBaseline === b.firstBaseline &&
      a.linePitch === b.linePitch &&
      a.width === b.width &&
      a.direction === b.direction &&
      a.textAlign === b.textAlign &&
      a.textAlignLast === b.textAlignLast &&
      sameQuad(a.clip, b.clip))
  )
}

function sameRect(a: RectLayout, b: RectLayout): boolean {
  return (
    a === b ||
    (a.radius === b.radius &&
      a.z === b.z &&
      a.receiveShadow === b.receiveShadow &&
      sameQuad(a.rect, b.rect) &&
      sameQuad(a.color, b.color))
  )
}

function sameRootKeys(a: DomLayoutSnapshot, b: DomLayoutSnapshot): boolean {
  const ra = a as unknown as Record<string, unknown>
  const rb = b as unknown as Record<string, unknown>
  for (const k in ra) {
    if (
      k !== 'requests' &&
      k !== 'glyphs' &&
      k !== 'blocks' &&
      k !== 'rects' &&
      Object.hasOwn(ra, k) &&
      (!Object.hasOwn(rb, k) || !eqVal(ra[k], rb[k]))
    ) {
      return false
    }
  }
  for (const k in rb) {
    if (
      k !== 'requests' &&
      k !== 'glyphs' &&
      k !== 'blocks' &&
      k !== 'rects' &&
      Object.hasOwn(rb, k) &&
      !Object.hasOwn(ra, k)
    ) {
      return false
    }
  }
  return true
}

/**
 * Early-exit equality check matching `layoutSignatureOf` without hashing unchanged trees.
 * Atlas requests are checked independently by the caller.
 */
export function snapshotsEqual(a: DomLayoutSnapshot, b: DomLayoutSnapshot): boolean {
  if (a === b) return true
  const ga = a.glyphs
  const gb = b.glyphs
  const ba = a.blocks
  const bb = b.blocks
  const ra = a.rects
  const rb = b.rects
  if (
    a.width !== b.width ||
    a.height !== b.height ||
    a.lineCount !== b.lineCount ||
    a.atlasSignature !== b.atlasSignature ||
    a.textShaping !== b.textShaping ||
    a.sizeSwitched !== b.sizeSwitched ||
    !sameTuple(a.snapGrid, b.snapGrid) ||
    ga.length !== gb.length ||
    ba.length !== bb.length ||
    ra.length !== rb.length ||
    !sameRootKeys(a, b)
  ) {
    return false
  }
  let previousA: GlyphLayout['decorations']
  let previousB: GlyphLayout['decorations']
  for (let i = 0, len = ga.length; i < len; i++) {
    const first = ga[i]!
    const next = gb[i]!
    if (first === next) continue
    if (
      first.glyphKey !== next.glyphKey ||
      first.originX !== next.originX ||
      first.lineBottom !== next.lineBottom ||
      first.advance !== next.advance ||
      first.fontSize !== next.fontSize ||
      first.block !== next.block ||
      first.sequence !== next.sequence ||
      first.z !== next.z ||
      first.breakBefore !== next.breakBefore ||
      first.gapBefore !== next.gapBefore ||
      first.decorationWidth !== next.decorationWidth ||
      first.baselineOffset !== next.baselineOffset ||
      first.shapeGroup !== next.shapeGroup ||
      first.switchEm !== next.switchEm ||
      !sameQuad(first.clip, next.clip) ||
      !sameQuad(first.color, next.color) ||
      !sameTuple(first.snap, next.snap) ||
      !sameTuple(first.motionOrigin, next.motionOrigin)
    ) {
      return false
    }
    // Glyphs in a run share decoration arrays, even when successive captures have fresh arrays.
    const left = first.decorations
    const right = next.decorations
    if (left !== right && (left !== previousA || right !== previousB)) {
      if (
        !left ||
        left.length !== right?.length ||
        !left.every((d, j) => sameDecoration(d, right[j]!))
      ) {
        return false
      }
      previousA = left
      previousB = right
    }
  }
  for (let i = 0, len = ba.length; i < len; i++) {
    if (!sameBlock(ba[i]!, bb[i]!)) return false
  }
  for (let i = 0, len = ra.length; i < len; i++) {
    if (!sameRect(ra[i]!, rb[i]!)) return false
  }
  return true
}
