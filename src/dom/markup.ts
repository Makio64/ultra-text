import type { DomLayoutSnapshot } from '../types.js'

/**
 * The markup contract's default selectors. The `data-text-*` names lead; the original
 * `data-sdf-*` names are still read, so existing markup keeps working.
 */
export const DEFAULT_TEXT_SELECTOR = '[data-text-block], [data-sdf-block]'
export const DEFAULT_RECT_SELECTOR = '[data-text-rect], [data-sdf-rect]'
export const DEFAULT_IGNORE_SELECTOR = '[data-text-ignore], [data-sdf-ignore]'

export const SNAPSHOT_FLAG_RUN_MOTION = 1
export const SNAPSHOT_FLAG_IMMUTABLE_DOM = 2
export const SNAPSHOT_FLAG_NO_DECORATIONS = 4
export const SNAPSHOT_FLAG_UNCLIPPED = 8

/** Per-snapshot bitmask stamped by `collectDomSnapshotSync` for O(1) motion and immutability checks. */
export const snapshotFlags = new WeakMap<DomLayoutSnapshot, number>()

/** Whether a snapshot needs shared animation centres and drawable ordinals. */
export function needsRunMotion(snapshot: DomLayoutSnapshot): boolean {
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined) return (flags & SNAPSHOT_FLAG_RUN_MOTION) !== 0
  if (snapshot.textShaping === 'browser') return true
  const glyphs = snapshot.glyphs
  for (let i = 0, len = glyphs.length; i < len; i++) {
    if (glyphs[i]!.motionOrigin !== undefined) return true
  }
  return false
}

/** Whether a snapshot came unmodified from `collectDomSnapshotSync` (safe for pointer-skip caches). */
export function isDomSnapshot(snapshot: DomLayoutSnapshot): boolean {
  return ((snapshotFlags.get(snapshot) ?? 0) & SNAPSHOT_FLAG_IMMUTABLE_DOM) !== 0
}

/** Whether every block in a captured snapshot used `overflow: visible`. */
export function isUnclippedSnapshot(snapshot: DomLayoutSnapshot): boolean {
  return (
    (snapshot as { readonly unclipped?: true }).unclipped === true ||
    ((snapshotFlags.get(snapshot) ?? 0) & SNAPSHOT_FLAG_UNCLIPPED) !== 0
  )
}

export function markUnclippedSnapshot(snapshot: DomLayoutSnapshot): void {
  snapshotFlags.set(snapshot, (snapshotFlags.get(snapshot) ?? 0) | SNAPSHOT_FLAG_UNCLIPPED)
}

/** Whether any glyph in a snapshot carries inline text decorations. */
export function hasDecorations(snapshot: DomLayoutSnapshot): boolean {
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined && (flags & SNAPSHOT_FLAG_NO_DECORATIONS) !== 0) return false
  for (const glyph of snapshot.glyphs) {
    if (glyph.decorations && glyph.decorations.length > 0) return true
  }
  return false
}

/** Lineage from an appended `glyphs` map back to the root map whose existing slots never move. */
export const atlasBaseMap = new WeakMap<
  ReadonlyMap<string, unknown>,
  ReadonlyMap<string, unknown>
>()

export const atlasRootOf = (map: ReadonlyMap<string, unknown>): ReadonlyMap<string, unknown> =>
  atlasBaseMap.get(map) ?? map

let immutableCaptureDepth = 0

export const isImmutableCapture = (): boolean => immutableCaptureDepth > 0

export function withImmutableCapture<T>(fn: () => T): T {
  immutableCaptureDepth++
  try {
    return fn()
  } finally {
    immutableCaptureDepth--
  }
}
