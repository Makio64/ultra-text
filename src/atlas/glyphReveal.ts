import { MIRRORED, verticalForm } from '../dom/vertical.js'
import type { GlyphLayout, GlyphSlot } from '../types.js'

let segmenter: Intl.Segmenter | undefined

// White space, soft hyphens, break hints, joiners and direction marks have no glyph.
const UNDRAWN = /[\s\p{Default_Ignorable_Code_Point}]/u
const DRAWN = /[^\s\p{Default_Ignorable_Code_Point}]/u

// Only single-unit graphemes. Combining kana marks, variation selectors, Thai,
// surrogate pairs and CRLF all go through the browser's grapheme segmenter.
function simpleSteps(source: string): boolean {
  return (
    !/[\u0300-\uffff\r]/.test(source) ||
    /^[\t\n\x20-\u02ff\u3000-\u301f\u3041-\u3096\u30a1-\u30ff\u3400-\u9fff\uff01-\uff5e]*$/.test(
      source,
    )
  )
}

/**
 * UTF-16 end offsets for a grapheme-safe typewriter. Entry n is the boundary
 * for text.slice(0, offsets[n]) or a DOM Range after n source code points.
 * Whitespace advances the clock. A multi-code-point grapheme appears together.
 */
export function createTextReveal(source: string): Uint32Array {
  if (!simpleSteps(source)) return segmentedSteps(source)
  const offsets = new Uint32Array(source.length + 1)
  for (let i = 1; i < offsets.length; i++) offsets[i] = i
  return offsets
}

function segmentedSteps(source: string): Uint32Array {
  const offsets = new Uint32Array(source.length + 1)
  segmenter ??= new Intl.Segmenter(undefined, { granularity: 'grapheme' })
  let count = 0
  for (const { segment, index } of segmenter.segment(source)) {
    for (const _codePoint of segment) offsets[++count] = index
    offsets[count] = index + segment.length
  }
  return offsets.subarray(0, count + 1)
}

/**
 * Map packed glyphs to the source code-point counts that reveal them. Whitespace and
 * invisible characters such as soft hyphens consume time although they have no quad. Wrapped lines never restart the count.
 * A grapheme reveals as a unit, including when it spans multiple glyphs.
 *
 * Pass the displayed source in capture order. For reordered, transformed or
 * browser-tiled content that cannot be matched, supply your own monotone map
 * to the SDF pipeline instead.
 */
export function createGlyphReveal(
  source: string,
  snapshot: { readonly glyphs: readonly Pick<GlyphLayout, 'glyphKey'>[] },
  atlas: { readonly glyphs: ReadonlyMap<string, Pick<GlyphSlot, 'character'>> },
): Uint32Array {
  const offsets = simpleSteps(source) ? null : segmentedSteps(source)
  let step = 0
  const result = new Uint32Array(snapshot.glyphs.length)
  let cursor = 0
  const mismatch = () =>
    new Error(`createGlyphReveal: source and capture differ at offset ${cursor}`)
  for (let i = 0; i < result.length; i++) {
    const text = atlas.glyphs.get(snapshot.glyphs[i]!.glyphKey)?.character
    if (!text) throw mismatch()
    // Vertical text draws the corner punctuation in its vertical form, right-to-left text the
    // brackets mirrored.
    const mirrored = MIRRORED[MIRRORED.indexOf(text) ^ 1]
    while (
      !source.startsWith(text, cursor) &&
      verticalForm(source.charAt(cursor)) !== text &&
      source.charAt(cursor) !== mirrored
    ) {
      if (!UNDRAWN.test(source.charAt(cursor))) throw mismatch()
      cursor++
    }
    cursor += text.length
    if (offsets) {
      while (offsets[step]! < cursor) step++
      result[i] = step
    } else {
      result[i] = cursor
    }
  }
  if (DRAWN.test(source.slice(cursor))) throw mismatch()
  return result
}
