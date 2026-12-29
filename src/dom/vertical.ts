// Upright in vertical text (Unicode Vertical_Orientation U and Tu): the CJK scripts, their
// symbols and punctuation, and emoji. The brackets, dashes and waves of those blocks turn with
// the text (Tr), as their vertical alternates do.
const UPRIGHT =
  /^(?![\u3008-\u3011\u3014-\u301F\u3030\u30A0\u30FC\uFF08\uFF09\uFF1A\uFF1B\uFF3B\uFF3D\uFF3F\uFF5B-\uFF60\uFFE3])[\p{scx=Han}\p{scx=Hira}\p{scx=Kana}\p{scx=Hang}\p{scx=Bopo}\p{scx=Yi}\p{Extended_Pictographic}\u2460-\u24FF\u25A0-\u27BF\u2E80-\u2FFF\u3000-\u303F\u3200-\u33FF\uFE10-\uFE1F\uFE30-\uFE4F\uFF00-\uFFEF]/u

/** Vertical forms of the commas and full stop that sit in a corner of the em square (Tu). */
const VERTICAL_FORMS: Readonly<Record<string, string>> = {
  '\u3001': '\uFE11',
  '\u3002': '\uFE12',
  '\uFF0C': '\uFE10',
}

/**
 * @internal A block's vertical writing: 0 horizontal; 1 vertical with mixed orientation, 2 with
 * upright, 3 with sideways text; 4 `sideways-lr`, whose text turns counter-clockwise.
 */
export function verticalMode(writingMode = '', textOrientation = ''): number {
  if (/^(?:vertical|tb)/.test(writingMode)) {
    return textOrientation === 'upright'
      ? 2
      : textOrientation === 'sideways' || textOrientation === 'sideways-right'
        ? 3
        : 1
  }
  return writingMode === 'sideways-rl' ? 3 : writingMode === 'sideways-lr' ? 4 : 0
}

/**
 * @internal How a cluster stands in a vertical block of `mode`: upright (0), or turned a quarter
 * turn clockwise (90) or counter-clockwise (-90).
 */
export const verticalTurn = (mode: number, cluster: string): 0 | 90 | -90 =>
  mode === 4 ? -90 : mode === 3 || (mode === 1 && !UPRIGHT.test(cluster)) ? 90 : 0

/** @internal What an upright cluster draws: its vertical form, where it has one. */
export const verticalForm = (cluster: string): string => VERTICAL_FORMS[cluster] ?? cluster

/**
 * @internal What a browser draws mirrored in right-to-left text. The two of a pair stand side by
 * side.
 */
export const MIRRORED = '()[]{}<>«»‹›≤≥'
