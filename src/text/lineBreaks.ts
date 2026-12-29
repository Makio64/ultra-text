/** Han, kana, Hangul and their punctuation. */
export const CJK_BREAKABLE = /[\u2e80-\ud7ff\uf900-\uff9f\u{20000}-\u{323af}]/u
// Thai, Lao, Burmese and Khmer letters and vowel signs: no space parts their words.
const UNSPACED = /^(?=[\p{L}\p{M}])[\u0e01-\u0eff\u1000-\u109f\u1780-\u17ff]/u
const LETTERS = /^[\p{L}\p{M}\p{N}]*$/u
const EMOJI = /^\p{Emoji_Presentation}|^[^#*\d]\ufe0f/u

/** A glyph's text, and what decides where a line may end next to it. */
export type Piece = readonly [text: string, kind: 0 | 1 | 2 | 3]
/** Letters and digits: only the other side. */
export const LETTER = 0
/** Letters whose words take a dictionary to find. */
export const UNSPACED_LETTER = 2
/** Chinese, Japanese and Korean: the capture. */
export const CJK_LETTER = 3

/** @internal Reads a glyph's text back from its key. */
export const pieceOf = (key: string): Piece => {
  const text = key.split('\0').pop()!.split('\u0001').pop()!
  return [
    text,
    CJK_BREAKABLE.test(text)
      ? CJK_LETTER
      : UNSPACED.test(text)
        ? UNSPACED_LETTER
        : LETTERS.test(text)
          ? LETTER
          : 1,
  ]
}

/**
 * Whether a line may end between two characters of Chinese, Japanese or Korean text, or after a
 * zero-width space.
 *
 * @internal
 */
export const canBreakCjk = (p: string, c: string): boolean => {
  if (!p) return false
  if (p === '\u200b') return true
  const a = p.charCodeAt(0)
  const b = c.charCodeAt(0)
  if ((a | b) < 0x2e80) return false
  // Common kana, Han and Hangul are breakable and need no punctuation lookup.
  // The only exceptions in this range are ・ and ー at the start of a line.
  const left = a >= 0x3040 && a < 0xd800
  const right = b >= 0x3040 && b < 0xd800 && b !== 0x30fb && b !== 0x30fc
  return (
    (left || right || CJK_BREAKABLE.test(p) || CJK_BREAKABLE.test(c)) &&
    (right || !/[\p{Pe}\p{Pf}、。，．・！？：；ー〜…々'"!?,.:;%|/\-‐–°｡､･ｰ]/u.test(c)) &&
    (left || !/[\p{Ps}\p{Pi}'"$+¥￥]/u.test(p))
  )
}

/**
 * Whether a line may end between two characters that no space parts, as Chrome decides it: after
 * a hyphen, a dash, a question mark or an ellipsis, before a long dash, beside an emoji, and
 * between other punctuation and an opening bracket. `before` is the character before `left` in
 * the same word, or an empty string.
 *
 * @internal
 */
export const canBreakBetween = (before: string, left: string, right: string): boolean => {
  if (left === '-' && right < '\x7f') {
    return /\d/.test(right) ? /[\da-z]$/i.test(before) : !/[!$),./:;?\]}]/.test(right)
  }
  if (left === '?' && /[-|]/.test(right)) return true
  if (
    /^[!"',\-./:;?|\p{Pe}\p{Pi}\p{Pf}\u2010-\u2013\u2026]/u.test(right) ||
    /['\u2011\p{Ps}\p{Pi}\p{Pf}]$/u.test(left)
  ) {
    return false
  }
  return (
    (/[?\p{Pd}\u0f0b\u1361\u2026]$/u.test(left) &&
      (before !== '' || /[?\u2014\u2026]/.test(left))) ||
    right === '\u2014' ||
    (/[([{<]/.test(right) && /[!"#%&)*+,.:;=>\\\]|}~\xb0\u20ac]$/.test(left)) ||
    (right > '\x7f' && /[!}/|]$/.test(left)) ||
    (left !== '"' && (EMOJI.test(left) || EMOJI.test(right)))
  )
}
