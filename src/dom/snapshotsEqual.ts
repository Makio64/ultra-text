import type { DomLayoutSnapshot, TextDecorationLayout } from '../types.js'

type Quad = readonly [number, number, number, number]

function eqObj(a: Record<string, unknown>, b: Record<string, unknown>, skip?: string): boolean {
  for (const k in a) {
    if (k !== skip && Object.hasOwn(a, k) && !eqVal(a[k], Object.hasOwn(b, k) ? b[k] : undefined)) {
      return false
    }
  }
  for (const k in b) {
    if (k !== skip && Object.hasOwn(b, k) && b[k] !== undefined && !Object.hasOwn(a, k)) {
      return false
    }
  }
  return true
}

function eqVal(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a !== typeof b || !a || !b || typeof a !== 'object') return false
  if (Array.isArray(a)) {
    return Array.isArray(b) && a.length === b.length && a.every((v, i) => eqVal(v, b[i]))
  }
  return eqObj(a as Record<string, unknown>, b as Record<string, unknown>)
}

const sameQuad = (a: Quad, b: Quad): boolean =>
  a === b || (a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3])

export function sameDecoration(a: TextDecorationLayout, b: TextDecorationLayout): boolean {
  return (
    a === b ||
    (a.line === b.line &&
      a.offset === b.offset &&
      a.thickness === b.thickness &&
      sameQuad(a.color, b.color))
  )
}

/**
 * Early-exit equality check matching `layoutSignatureOf` without hashing unchanged trees.
 * Atlas requests are checked independently by the caller.
 */
export function snapshotsEqual(a: DomLayoutSnapshot, b: DomLayoutSnapshot): boolean {
  return (
    a === b ||
    (a.width === b.width &&
      a.height === b.height &&
      a.lineCount === b.lineCount &&
      a.atlasSignature === b.atlasSignature &&
      a.glyphs.length === b.glyphs.length &&
      eqObj(
        a as unknown as Record<string, unknown>,
        b as unknown as Record<string, unknown>,
        'requests',
      ))
  )
}
