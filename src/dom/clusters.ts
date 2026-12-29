// Hint-free prose keeps the native string iterator and allocates nothing.
const EMOJI_SEQUENCE_HINT =
  /\u200D|\u20E3|\uFE0E|\uFE0F|[\u{1F1E6}-\u{1F1FF}]|[\u{1F3FB}-\u{1F3FF}]|[\u{E0020}-\u{E007F}]/u
const SIMPLE_EMOJI_CLUSTER =
  /\p{Extended_Pictographic}(?:[\u{1F3FB}-\u{1F3FF}]|\uFE0E|\uFE0F)?|[\s\S]/gu
const COMPLEX_EMOJI_CLUSTER =
  /\u200D|\u20E3|[\u0E33\u0EB3\u0D4E\uFF9E\uFF9F\p{Cf}\u{111C2}-\u{11F02}\u{1F1E6}-\u{1F1FF}]|(?!\uFE0E|\uFE0F)\p{M}|(?:[\u{1F3FB}-\u{1F3FF}]|\uFE0E|\uFE0F){2}/u
const EMOJI_SEQUENCE = /\p{Extended_Pictographic}|\p{Regional_Indicator}|^[#*0-9]\uFE0F?\u20E3$/u
// Every adjacent pair in these BMP ranges has a grapheme break. They contain printable
// Latin text, CJK punctuation, kana, Han and complete Hangul syllables (no joining jamo).
const SIMPLE_RUN =
  /[ -~\u00c0-\u024f\u3000-\u301f\u3041-\u3096\u30a1-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3\uff01-\uff5e]{32,}/g
// What a bake of one code point at a time draws wrong: combining marks (but the emoji
// presentation selectors and the keycap), ZWNJ, conjoining jamo, and the joining scripts.
// Thai sara am and halfwidth kana voicing marks belong to the preceding grapheme
// even though their Unicode general category is Letter.
const SHAPING_MARK =
  /(?![\uFE0E\uFE0F\u20E3])\p{M}|[\u0E33\u1100-\u11FF\u200C\uA960-\uA97F\uD7B0-\uD7FF\uFF9E\uFF9F]/u
// The other joining scripts, four letters each.
const JOINING = 'SyrcNkooMongMandManiPhlpAdlmRohgSogdChrsPhag'
let needsShaping: RegExp | undefined
let otherJoining: RegExp | undefined
const ARABIC_LETTER = /^(?:(?=\p{sc=Arab})\p{L}|\u0640)/u
// Arabic letters that join only to the letter before them (joining type R)…
const ARABIC_RIGHT =
  /^[\u0622-\u0625\u0627\u0629\u062F-\u0632\u0648\u0671-\u0673\u0675-\u0677\u0688-\u0699\u06C0\u06C3-\u06CB\u06CD\u06CF\u06D2\u06D3\u06D5\u06EE\u06EF\u0759-\u075B\u076B\u076C\u0771\u0773\u0774\u0778\u0779\u0870-\u0882\u088E\u08AA-\u08AC\u08AE\u08B1\u08B2\u08B9]/
// …and to neither side (type U), with the presentation forms, which are shaped already.
const ARABIC_ALONE = /^[\u0621\u0674\u0887\u0888\u08AD\uFB50-\uFDFF\uFE70-\uFEFF]/
// Viramas and stackers that join the next consonant into one syllable, with an optional joiner.
const LINKER_END =
  /[\u094D\u09CD\u0A4D\u0ACD\u0B4D\u0BCD\u0C4D\u0CCD\u0D3B\u0D3C\u0D4D\u0DCA\u0F84\u1039\u1714\u1715\u1734\u17D2\u1A60\u1B44\u1BAA\u1BAB\u1BF2\u1BF3\uA806\uA82C\uA8C4\uA953\uA9C0\uAAF6\uABED\u{10A3F}\u{11046}\u{11070}\u{1107F}\u{110B9}\u{11133}\u{11134}\u{111C0}\u{11235}\u{112EA}\u{1134D}\u{11442}\u{114C2}\u{115BF}\u{1163F}\u{116B6}\u{1172B}\u{11839}\u{1193D}\u{1193E}\u{119E0}\u{11A34}\u{11A47}\u{11A99}\u{11C3F}\u{11D44}\u{11D45}\u{11D97}\u{11F41}\u{11F42}][\u200C\u200D]?$/u
// A cluster longer than this many graphemes is cut: atlas slots stay a word wide at most.
const MAX_UNIT = 24
let graphemes: Intl.Segmenter | undefined

function appendGraphemes(result: string[], segmenter: Intl.Segmenter, text: string): void {
  for (const { segment } of segmenter.segment(text)) {
    if (segment.length > 1 && EMOJI_SEQUENCE.test(segment)) result.push(segment)
    else for (const point of segment) result.push(point)
  }
}

const singlePoint = (text: string): boolean =>
  text.length === 1 || (text.length === 2 && (text.charCodeAt(0) & 0xfc00) === 0xd800)

// The cluster joins the one after it: a dual-joining letter, the tatweel or a trailing ZWJ.
// Only called when `kind === 1` (`ARABIC_LETTER.test(cluster)` already holds).
const joinsAfter = (cluster: string): boolean =>
  !cluster.includes('\u200C') &&
  (cluster.endsWith('\u200D') || (!ARABIC_RIGHT.test(cluster) && !ARABIC_ALONE.test(cluster)))

/**
 * Shaped clusters: an Arabic word in its connected pieces (cut where a letter joins no further,
 * so every piece is drawn as the browser draws it), a word of another joining script, a
 * syllable linked by viramas, or a grapheme with its marks. Everything else as `glyphClusters`.
 */
function appendShaped(result: string[], segmenter: Intl.Segmenter, text: string): void {
  let unit = ''
  let last = ''
  // 1: Arabic piece, 2: word of another joining script, 3: anything else.
  let kind = 0
  let count = 0
  const flush = (): void => {
    if (!unit) return
    if (
      singlePoint(unit) ||
      (count === 1 && kind === 3 && !EMOJI_SEQUENCE.test(unit) && !SHAPING_MARK.test(unit))
    )
      for (const point of unit) result.push(point)
    else result.push(unit)
    unit = ''
  }
  for (const { segment } of segmenter.segment(text)) {
    const next =
      segment.charCodeAt(0) < 0x0600
        ? 3
        : ARABIC_LETTER.test(segment)
          ? 1
          : (otherJoining ??= new RegExp(`^[${JOINING.replace(/..../g, '\\p{sc=$&}')}]`, 'u')).test(
                segment,
              )
            ? 2
            : 3
    // A virama links only a letter of its own script, which shares its 128-code-point block.
    const linker = kind === 3 ? LINKER_END.exec(last)?.[0] : undefined
    if (
      unit &&
      count < MAX_UNIT &&
      next === kind &&
      (kind === 1
        ? joinsAfter(last) && !ARABIC_ALONE.test(segment)
        : kind === 2 ||
          // Unicode cuts Burmese aa and visarga from their letter; alone they get a dotted circle.
          (/^\p{M}/u.test(segment) && /^\p{L}/u.test(unit)) ||
          (linker !== undefined &&
            /^\p{L}/u.test(segment) &&
            segment.codePointAt(0)! >> 7 === linker.codePointAt(0)! >> 7))
    ) {
      unit += segment
      last = segment
      count++
      continue
    }
    flush()
    unit = last = segment
    kind = next
    count = 1
  }
  flush()
}

const HAS_SHAPING_RANGE = /[\u0300-\uffff]/
const HAS_NON_ASCII = /[\u0080-\uffff]/

/**
 * @internal Code points, except that emoji grapheme sequences stay whole. With `shape`, text a
 * per code point bake draws wrong comes in shaped clusters (see `appendShaped`).
 */
export function glyphClusters(text: string, shape = false): Iterable<string> {
  if (!HAS_SHAPING_RANGE.test(text) || typeof Intl.Segmenter !== 'function') {
    return text
  }
  const shaped =
    shape &&
    (needsShaping ??= new RegExp(
      `${SHAPING_MARK.source}|[\\p{scx=Arab}${JOINING.replace(/..../g, '\\p{scx=$&}')}]`,
      'u',
    )).test(text)
  if (!shaped && !EMOJI_SEQUENCE_HINT.test(text)) {
    return text
  }
  if (!shaped && !COMPLEX_EMOJI_CLUSTER.test(text)) return text.match(SIMPLE_EMOJI_CLUSTER)!
  const result: string[] = []
  graphemes ??= new Intl.Segmenter(undefined, { granularity: 'grapheme' })
  const append = shaped ? appendShaped : appendGraphemes
  // Segment both edges with their neighbours for prepend marks, keycaps and joining jamo.
  let start = 0
  if (text.length >= 32) {
    for (const run of text.matchAll(SIMPLE_RUN)) {
      const end = run.index + run[0].length - 1
      append(result, graphemes, text.slice(start, run.index + 1))
      for (let i = run.index + 1; i < end; i++) result.push(text[i]!)
      start = end
    }
  }
  append(result, graphemes, text.slice(start))
  return result
}

/** @internal A cluster `glyphClusters` shaped: more than one code point, and not an emoji. */
export const isShapedCluster = (cluster: string): boolean =>
  !singlePoint(cluster) && !EMOJI_SEQUENCE.test(cluster)

/** @internal Matches Pretext's emoji width-correction predicate. */
export function isEmojiGrapheme(text: string): boolean {
  return HAS_NON_ASCII.test(text) && /\p{Emoji_Presentation}|\uFE0F/u.test(text)
}

/** @internal Broad candidate predicate shared by capture and colour rasterization. */
export function isEmojiCandidate(text: string): boolean {
  return (
    HAS_NON_ASCII.test(text) &&
    /[\p{Extended_Pictographic}\p{Regional_Indicator}\u20E3\uFE0F]/u.test(text)
  )
}
