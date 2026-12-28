import type { GlyphLayout, GlyphSlot } from '../types.js'

let segmenter: Intl.Segmenter | undefined

/**
 * UTF-16 end offsets for a grapheme-safe typewriter. Entry n is the boundary
 * for text.slice(0, offsets[n]) or a DOM Range after n source code points.
 * Whitespace advances the clock. A multi-code-point grapheme appears together.
 */
export function createTextReveal(source: string): Uint32Array {
  const offsets = new Uint32Array(source.length + 1)
  // Latin text below the first combining mark has one step per code unit.
  // CRLF is a single grapheme, so let the segmenter handle carriage returns.
  if (!/\r|[\u0300-\uffff]/.test(source)) {
    for (let i = 1; i < offsets.length; i++) offsets[i] = i
    return offsets
  }
  segmenter ??= new Intl.Segmenter(undefined, { granularity: 'grapheme' })
  let count = 0
  for (const { segment, index } of segmenter.segment(source)) {
    for (const _codePoint of segment) offsets[++count] = index
    offsets[count] = index + segment.length
  }
  return offsets.subarray(0, count + 1)
}

/**
 * Map packed glyphs to the source code-point counts that reveal them. Whitespace
 * consumes time even when it has no quad. Wrapped lines never restart the count.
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
  const offsets = createTextReveal(source)
  let step = 0
  const result = new Uint32Array(snapshot.glyphs.length)
  let cursor = 0
  const mismatch = () =>
    new Error(`createGlyphReveal: source and capture differ at offset ${cursor}`)
  for (let i = 0; i < result.length; i++) {
    const text = atlas.glyphs.get(snapshot.glyphs[i]!.glyphKey)?.character
    if (!text) throw mismatch()
    while (
      cursor < source.length &&
      /\s/u.test(source[cursor]!) &&
      !source.startsWith(text, cursor)
    ) {
      cursor++
    }
    if (!source.startsWith(text, cursor)) throw mismatch()
    cursor += text.length
    while (offsets[step]! < cursor) step++
    result[i] = step
  }
  if (source.slice(cursor).trim()) throw mismatch()
  return result
}
