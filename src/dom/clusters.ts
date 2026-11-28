// Hint-free prose keeps the native string iterator and allocates nothing.
const EMOJI_SEQUENCE_HINT =
  /\u200D|\u20E3|\uFE0E|\uFE0F|[\u{1F1E6}-\u{1F1FF}]|[\u{1F3FB}-\u{1F3FF}]|[\u{E0020}-\u{E007F}]/u
const EMOJI_SEQUENCE = /\p{Extended_Pictographic}|\p{Regional_Indicator}|^[#*0-9]\uFE0F?\u20E3$/u
// Every adjacent pair in these BMP ranges has a grapheme break. They contain printable
// Latin text, CJK punctuation, kana, Han and complete Hangul syllables (no joining jamo).
const SIMPLE_RUN =
  /[ -~\u00c0-\u024f\u3000-\u301f\u3041-\u3096\u30a1-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3\uff01-\uff5e]{32,}/g
let graphemes: Intl.Segmenter | undefined

function appendGraphemes(result: string[], segmenter: Intl.Segmenter, text: string): void {
  for (const { segment } of segmenter.segment(text)) {
    if (segment.length > 1 && EMOJI_SEQUENCE.test(segment)) result.push(segment)
    else for (const point of segment) result.push(point)
  }
}

/** @internal Code points, except that emoji grapheme sequences stay whole. */
export function glyphClusters(text: string): Iterable<string> {
  if (!EMOJI_SEQUENCE_HINT.test(text) || typeof Intl.Segmenter !== 'function') return text
  graphemes ??= new Intl.Segmenter(undefined, { granularity: 'grapheme' })
  const result: string[] = []
  // Segment both edges with their neighbours for prepend marks, keycaps and joining jamo.
  let start = 0
  if (text.length >= 32) {
    for (const run of text.matchAll(SIMPLE_RUN)) {
      const end = run.index + run[0].length - 1
      appendGraphemes(result, graphemes, text.slice(start, run.index + 1))
      for (let i = run.index + 1; i < end; i++) result.push(text[i]!)
      start = end
    }
  }
  appendGraphemes(result, graphemes, text.slice(start))
  return result
}

const nonAscii = (text: string): boolean => text.length > 1 || text.charCodeAt(0) >= 0xa9

/** @internal Matches Pretext's emoji width-correction predicate. */
export function isEmojiGrapheme(text: string): boolean {
  return nonAscii(text) && /\p{Emoji_Presentation}|\uFE0F/u.test(text)
}

/** @internal Broad candidate predicate shared by capture and colour rasterization. */
export function isEmojiCandidate(text: string): boolean {
  return (
    nonAscii(text) && /[\p{Extended_Pictographic}\p{Regional_Indicator}\u20E3\uFE0F]/u.test(text)
  )
}
