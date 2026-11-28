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

/** Per-snapshot bitmask stamped by `collectDomSnapshotSync` for O(1) motion and immutability checks. */
export const snapshotFlags = new WeakMap<DomLayoutSnapshot, number>()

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
