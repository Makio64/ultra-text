import { describe, expect, it, vi } from 'vitest'
import { glyphClusters, isEmojiCandidate, isEmojiGrapheme } from '../src/dom/clusters.js'

const sequences = [
  '👨‍👩‍👧',
  '👍🏽',
  '🇯🇵',
  '1\uFE0F\u20E3',
  '🏴\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}',
  '❤\uFE0F',
  '❤\uFE0E',
  '#\uFE0F\u20E3',
  '1\u20E3',
  '👩🏽‍💻',
]

describe('glyphClusters', () => {
  it.each(sequences)('keeps %s as one emoji cluster', (text) => {
    expect([...glyphClusters(text)]).toEqual([text])
  })
  it('groups regional indicators pairwise', () => {
    expect([...glyphClusters('🇯🇵🇺🇸🇫')]).toEqual(['🇯🇵', '🇺🇸', '🇫'])
  })
  it('segments emoji at long ASCII run boundaries without passing the prose through ICU', () => {
    const prose = 'Text with punctuation! '.repeat(60)
    const letters = Array.from(prose)
    const segment = vi.spyOn(Intl.Segmenter.prototype, 'segment')
    try {
      expect([...glyphClusters(prose + '1️⃣👩🏽‍💻🇯🇵' + prose + '#⃣\u0600😀e\u0301\r\n')]).toEqual([
        ...letters,
        '1️⃣',
        '👩🏽‍💻',
        '🇯🇵',
        ...letters,
        '#⃣',
        '\u0600😀',
        'e',
        '\u0301',
        '\r',
        '\n',
      ])
      const units = segment.mock.calls.reduce((sum, [text]) => sum + text.length, 0)
      expect(units).toBeLessThan(50)
    } finally {
      segment.mockRestore()
    }
  })
  it('keeps the joining edges of accented Latin, Japanese and Korean runs with mixed emoji', () => {
    const text = 'café 한글과 カフェ。ひらがな、日本語！'.repeat(60)
    const source = '\u1100가' + text + '가\u11a8👩🏽‍💻' + text + '1️⃣'
    const segmented = new Intl.Segmenter(undefined, { granularity: 'grapheme' })
    const expected = Array.from(segmented.segment(source)).flatMap(({ segment }) =>
      segment === '👩🏽‍💻' || segment === '1️⃣' ? [segment] : Array.from(segment),
    )
    const segment = vi.spyOn(Intl.Segmenter.prototype, 'segment')
    try {
      expect(Array.from(glyphClusters(source))).toEqual(expected)
      expect(segment.mock.calls.reduce((length, [part]) => length + part.length, 0)).toBeLessThan(
        24,
      )
    } finally {
      segment.mockRestore()
    }
  })
  it.each(['e\u0301', 'नमस्ते', 'a\uFE0F', 'a\u20E3', 'x\u200Dy', '\r\n'])(
    'keeps non-emoji %s per code point',
    (text) => {
      expect([...glyphClusters(text)]).toEqual(Array.from(text))
    },
  )
  it('returns hint-free prose without creating a segmenter', () => {
    const spy = vi.spyOn(Intl, 'Segmenter')
    expect(glyphClusters('Plain prose 日 😀')).toBe('Plain prose 日 😀')
    expect(spy).not.toHaveBeenCalled()
    spy.mockRestore()
  })
  it('falls back to code points if Segmenter is unavailable, even after first use', () => {
    glyphClusters('👍🏽')
    const descriptor = Object.getOwnPropertyDescriptor(Intl, 'Segmenter')!
    Object.defineProperty(Intl, 'Segmenter', { value: undefined, configurable: true })
    try {
      expect([...glyphClusters('👍🏽')]).toEqual(Array.from('👍🏽'))
    } finally {
      Object.defineProperty(Intl, 'Segmenter', descriptor)
    }
  })
  it('matches Pretext emoji detection and the broader colour candidate set', () => {
    for (const text of ['😀', '❤\uFE0F', '👍🏽']) expect(isEmojiGrapheme(text)).toBe(true)
    for (const text of ['❤\uFE0E', 'A']) expect(isEmojiGrapheme(text)).toBe(false)
    for (const text of ['😀', '©', '🇯', '1\u20E3', '❤\uFE0F', '\uFE0F'])
      expect(isEmojiCandidate(text)).toBe(true)
    for (const text of ['A', 'é', '日']) expect(isEmojiCandidate(text)).toBe(false)
  })
})
