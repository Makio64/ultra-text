import type {
  DomLayoutSnapshot,
  GlyphLayout,
  GlyphRequest,
  RectLayout,
  TextBlockLayout,
} from '../types.js'
import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_UNCLIPPED,
  snapshotFlags,
} from './markup.js'
import {
  cachedBlockTemplates,
  cachedFastGlyphs,
  cachedFastWords,
  cachedTextRuns,
  makeRangeGlyph,
} from './snapshot.js'

// Numbers of a LeanSnapshot before its originX values: width, height, clip, fontSize,
// baselineOffset, z and, for a label on one line, lineBottom.
const LEAN_HEAD = 10

/**
 * A captured label in one array of numbers, about a quarter of its glyph objects. They are made
 * again when a rebuild reads them. Holds only what the batched geometry and the atlas need.
 */
class LeanSnapshot implements DomLayoutSnapshot {
  readonly unclipped = true
  readonly atlasSignature = ''
  readonly lineCount = 1
  readonly requests: readonly GlyphRequest[]
  readonly #n: readonly number[]
  /** One character per glyph: its place in `requests`. */
  readonly #k: string
  readonly #c: GlyphLayout['color']
  #g: readonly GlyphLayout[] | undefined

  constructor(numbers: readonly number[], keys: string, source: DomLayoutSnapshot) {
    this.#n = numbers
    this.#k = keys
    this.#c = source.glyphs[0]!.color
    this.requests = source.requests.slice()
    snapshotFlags.set(this, snapshotFlags.get(source)!)
  }

  get width(): number {
    return this.#n[0]!
  }

  get height(): number {
    return this.#n[1]!
  }

  get rects(): readonly RectLayout[] {
    return []
  }

  get blocks(): readonly TextBlockLayout[] {
    return []
  }

  get glyphs(): readonly GlyphLayout[] {
    if (this.#g) return this.#g
    const n = this.#n
    const len = this.#k.length
    const lines = n.length > LEAN_HEAD + len ? LEAN_HEAD + len : 0
    const clip: [number, number, number, number] = [n[2]!, n[3]!, n[4]!, n[5]!]
    const offset = (Number.isNaN(n[7]) ? undefined : n[7])!
    const glyphs = new Array<GlyphLayout>(len)
    // Letters are counted from the start of their line.
    let sequence = 0
    let line = n[9]!
    for (let i = 0; i < len; i++) {
      const lineBottom = n[lines ? lines + i : 9]!
      if (lineBottom !== line) sequence = 0
      line = lineBottom
      glyphs[i] = makeRangeGlyph(
        this.requests[this.#k.charCodeAt(i)]!.key,
        n[6]!,
        n[LEAN_HEAD + i]!,
        lineBottom,
        0,
        0,
        'none',
        clip,
        this.#c,
        sequence++,
        n[8]!,
        offset,
      )
    }
    return (this.#g = glyphs)
  }

  /** Drops the glyph objects of the last rebuild. */
  rest(): void {
    this.#g = undefined
  }
}

const LEAN_FLAGS =
  SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED

/** The snapshot in its small form, or the same one if a glyph has something of its own. */
function leanSnapshot(snapshot: DomLayoutSnapshot): DomLayoutSnapshot {
  const { glyphs, requests, width, height } = snapshot
  const first = glyphs[0]
  if (
    !first ||
    glyphs.length > 4096 ||
    snapshotFlags.get(snapshot) !== LEAN_FLAGS ||
    snapshot.textShaping
  )
    return snapshot
  const { clip, color, fontSize, baselineOffset, z, lineBottom } = first
  const n = [width, height, ...clip, fontSize, baselineOffset ?? NaN, z, lineBottom]
  const keys: number[] = []
  let oneLine = true
  let line = lineBottom
  let sequence = 0
  for (let i = 0; i < glyphs.length; i++) {
    const g = glyphs[i]!
    if (g.lineBottom !== line) {
      oneLine = false
      line = g.lineBottom
      sequence = 0
    }
    let key = requests.length
    while (key-- > 0) if (requests[key]!.key === g.glyphKey) break
    if (
      key < 0 ||
      g.clip !== clip ||
      g.color !== color ||
      g.fontSize !== fontSize ||
      g.baselineOffset !== baselineOffset ||
      g.z !== z ||
      g.sequence !== sequence++ ||
      g.snap ||
      g.switchEm !== undefined
    )
      return snapshot
    keys[i] = key
    n.push(g.originX)
  }
  if (!oneLine) for (const g of glyphs) n.push(g.lineBottom)
  return new LeanSnapshot(n.slice(), String.fromCharCode(...keys), snapshot)
}

/** @internal The parts of a label that a quiet batch lets go of. */
export interface RestSlot {
  snapshot: DomLayoutSnapshot
  /** Null once removed. */
  readonly el: HTMLElement | null
  readonly dirty: boolean
}

/**
 * @internal Lets go of what only a rebuild needs once a batch has no edits: a glyph object per
 * letter, which the rebuild makes again. The hidden labels stay as they are for screen readers.
 */
export async function restBatch(
  slots: readonly RestSlot[],
  empty: DomLayoutSnapshot,
  quiet: () => boolean,
): Promise<void> {
  let letters = Infinity
  for (const slot of slots) {
    // A part at a time, so that a large batch never holds up a frame.
    if (letters > 9000) {
      letters = 0
      await new Promise((resolve) => setTimeout(resolve, 16))
      if (!quiet()) return
    }
    const { el, snapshot } = slot
    if (el) {
      // The element stays, and these would keep the glyphs of its last capture.
      cachedBlockTemplates.delete(el)
      const node = el.firstChild as Text
      cachedFastGlyphs.delete(node)
      cachedFastWords.delete(node)
      cachedTextRuns.delete(node)
    }
    if (snapshot instanceof LeanSnapshot) snapshot.rest()
    else {
      letters += snapshot.glyphs.length
      // A patched label is described by its patch state alone.
      slot.snapshot = slot.dirty ? empty : leanSnapshot(snapshot)
    }
  }
}
