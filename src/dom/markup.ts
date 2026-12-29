import type { DomLayoutSnapshot, DomSdfOptions, TextAnchor } from '../types.js'

/**
 * The markup contract's default selectors. The `data-text-*` names lead; the original
 * `data-sdf-*` names are still read, so existing markup keeps working.
 */
export const DEFAULT_TEXT_SELECTOR = '[data-text-block], [data-sdf-block]'
export const DEFAULT_RECT_SELECTOR = '[data-text-rect], [data-sdf-rect]'
export const DEFAULT_IGNORE_SELECTOR = '[data-text-ignore], [data-sdf-ignore]'

/** @internal Listen for layout changes that can leave the root's size unchanged. */
export function observeLayoutEvents(
  source: HTMLElement,
  missedFont: boolean,
  refresh: (fontsLoaded: boolean) => void,
): () => void {
  const fonts = source.ownerDocument.fonts as FontFaceSet | undefined
  const loaded = () => refresh(true)
  // The mutation observer sees the style change before the panel opens or closes.
  const resized = ({ propertyName }: TransitionEvent) => {
    if (
      /^((min-|max-)?(width|height|inline-size|block-size)|grid-template-(rows|columns))$/.test(
        propertyName,
      )
    ) {
      refresh(false)
    }
  }
  fonts?.addEventListener('loadingdone', loaded)
  source.addEventListener('transitionend', resized)
  // A font that missed the first draw may already have loaded.
  if (missedFont && fonts && fonts.status !== 'loading') loaded()
  return () => {
    fonts?.removeEventListener('loadingdone', loaded)
    source.removeEventListener('transitionend', resized)
  }
}

/** @internal Check before scheduling a deferred import as well as when building the cache. */
export function supportsIncrementalCapture(options: DomSdfOptions): boolean {
  return (
    !options.svg &&
    options.textShaping !== 'browser' &&
    (options.layoutEngine ?? 'range') === 'range' &&
    options.outline !== 'css' &&
    options.dropShadow !== 'css' &&
    !options.pixelSnap &&
    !options.reshape
  )
}

export const SNAPSHOT_FLAG_RUN_MOTION = 1
export const SNAPSHOT_FLAG_IMMUTABLE_DOM = 2
export const SNAPSHOT_FLAG_NO_DECORATIONS = 4
export const SNAPSHOT_FLAG_UNCLIPPED = 8

/** Per-snapshot bitmask stamped by `collectDomSnapshotSync` for O(1) motion and immutability checks. */
export const snapshotFlags = new WeakMap<DomLayoutSnapshot, number>()

const flagsOf = (snapshot: DomLayoutSnapshot): number => snapshotFlags.get(snapshot) ?? 0

/** Whether a snapshot needs shared animation centres and drawable ordinals. */
export function needsRunMotion(snapshot: DomLayoutSnapshot): boolean {
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined) return (flags & SNAPSHOT_FLAG_RUN_MOTION) !== 0
  if (snapshot.textShaping === 'browser') return true
  for (const glyph of snapshot.glyphs) {
    if (glyph.motionOrigin !== undefined) return true
  }
  return false
}

/** Whether a snapshot came unmodified from `collectDomSnapshotSync` (safe for pointer-skip caches). */
export function isDomSnapshot(snapshot: DomLayoutSnapshot): boolean {
  return (flagsOf(snapshot) & SNAPSHOT_FLAG_IMMUTABLE_DOM) !== 0
}

/** Whether every block in a captured snapshot used `overflow: visible`. */
export function isUnclippedSnapshot(snapshot: DomLayoutSnapshot): boolean {
  return (
    (snapshot as { readonly unclipped?: true }).unclipped === true ||
    (flagsOf(snapshot) & SNAPSHOT_FLAG_UNCLIPPED) !== 0
  )
}

export function markUnclippedSnapshot(snapshot: DomLayoutSnapshot): void {
  snapshotFlags.set(snapshot, flagsOf(snapshot) | SNAPSHOT_FLAG_UNCLIPPED)
}

/** Whether any glyph in a snapshot carries inline text decorations. */
export function hasDecorations(snapshot: DomLayoutSnapshot): boolean {
  if ((flagsOf(snapshot) & SNAPSHOT_FLAG_NO_DECORATIONS) !== 0) return false
  for (const glyph of snapshot.glyphs) {
    if (glyph.decorations?.length) return true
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

/** @internal Resolve a `TextAnchor` preset or `[x, y]` fraction tuple to `[ax, ay]`. */
export function resolveAnchorFactor(anchor: TextAnchor = 'bottom-left'): readonly [number, number] {
  if (typeof anchor === 'string') {
    // Three rows from the bottom up, each from left to right.
    const at =
      'bottom-left bottom-center bottom-right center-left center center-right top-left top-center top-right'
        .split(' ')
        .indexOf(anchor)
    if (at < 0) throw new RangeError(`ultra-text: invalid anchor preset "${anchor}"`)
    return [(at % 3) / 2, Math.floor(at / 3) / 2]
  }
  if (
    !Array.isArray(anchor) ||
    (anchor as readonly unknown[]).length !== 2 ||
    !Number.isFinite(anchor[0]) ||
    !Number.isFinite(anchor[1])
  ) {
    throw new RangeError('ultra-text: anchor tuple must contain two finite numbers [x, y]')
  }
  return [anchor[0], anchor[1]]
}

export function withImmutableCapture<T>(fn: () => T): T {
  immutableCaptureDepth++
  try {
    return fn()
  } finally {
    immutableCaptureDepth--
  }
}
