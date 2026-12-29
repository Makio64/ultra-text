import { describe, expect, it, vi } from 'vitest'
import {
  glyphClusters,
  isEmojiCandidate,
  isEmojiGrapheme,
  isShapedCluster,
} from '../src/dom/clusters.js'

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
  it.each([
    ['မြန်မာစာ', ['မြ', 'န်', 'မာ', 'စာ']],
    ['သားများ', ['သား', 'များ']],
    ['ကောင်းပါတယ်', ['ကော', 'င်း', 'ပါ', 'တ', 'ယ်']],
    ['က \u102c\n\u1038', ['က', ' ', '\u102c', '\n', '\u1038']],
  ])('keeps Burmese vowels and visarga with their letter in %j', (text, clusters) => {
    expect([...glyphClusters(text, true)]).toEqual(clusters)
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

describe('glyphClusters with shaping', () => {
  const shaped = (text: string) => Array.from(glyphClusters(text, true))

  it.each([
    ['مرحبا', ['مر', 'حبا']],
    ['السلام عليكم', ['ا', 'لسلا', 'م', ' ', 'عليكم']],
    ['السَّلَامُ', ['ا', 'لسَّلَا', 'مُ']],
    ['می\u200Cنویسم', ['می\u200C', 'نو', 'یسم']],
    ['لا', ['لا']],
    ['ءا', ['ء', 'ا']],
    ['ب\u200Dا', ['ب\u200Dا']],
    ['ﻻ ﺏ', ['ﻻ', ' ', 'ﺏ']],
  ])('cuts Arabic %s into the pieces its letters join', (text, clusters) => {
    expect(shaped(text)).toEqual(clusters)
  })

  it.each([
    ['नमस्ते क्षि', ['न', 'म', 'स्ते', ' ', 'क्षि']],
    ['বাংলা ভাষা', ['বাং', 'লা', ' ', 'ভা', 'ষা']],
    ['தமிழ் க்ஷ', ['த', 'மி', 'ழ்', ' ', 'க்ஷ']],
    ['ខ្មែរ', ['ខ្មែ', 'រ']],
    ['สวัสดี', ['ส', 'วั', 'ส', 'ดี']],
    ['שָׁלוֹם', ['שָׁ', 'ל', 'וֹ', 'ם']],
    ['café', ['c', 'a', 'f', 'é']],
    ['각', ['각']],
    ['ܫܠܡܐ ܥܠܡܐ', ['ܫܠܡܐ', ' ', 'ܥܠܡܐ']],
  ])('keeps the syllables, marks and joined words of %s whole', (text, clusters) => {
    expect(shaped(text)).toEqual(clusters)
  })

  it.each([
    ['คำกำ', ['คำ', 'กำ']],
    ['ｶﾞﾊﾟ', ['ｶﾞ', 'ﾊﾟ']],
  ])('groups spacing marks with their base in %s only when shaping is enabled', (text, units) => {
    expect(shaped(text)).toEqual(units)
    expect([...glyphClusters(text, false)]).toEqual(Array.from(text))
  })

  it('links syllables where the segmenter splits conjuncts, within one script only', () => {
    // An engine without the Unicode 15.1 conjunct rule splits after each virama.
    const segment = vi.spyOn(Intl.Segmenter.prototype, 'segment').mockImplementation(
      (text: string) =>
        (text.match(/\P{M}[\p{M}\u200C\u200D]*/gu) ?? []).map((part) => ({
          segment: part,
        })) as never,
    )
    try {
      expect(shaped('क्षि')).toEqual(['क्षि'])
      expect(shaped('ខ្មែរ')).toEqual(['ខ្មែ', 'រ'])
      expect(shaped('ක්\u200Dර')).toEqual(['ක්\u200Dර'])
      expect(shaped('क्\u0995')).toEqual(['क्', '\u0995'])
    } finally {
      segment.mockRestore()
    }
  })

  it('keeps Latin, emoji and stray selectors as glyphClusters does', () => {
    for (const text of ['abc 😀 👍🏽 ❤️', 'a️', 'a⃣', 'x\u200Dy', '\r\n', 'Plain prose 日'])
      expect(shaped(text)).toEqual(Array.from(glyphClusters(text)))
    expect(shaped('abc مرحبا 😀')).toEqual(['a', 'b', 'c', ' ', 'مر', 'حبا', ' ', '😀'])
  })

  it('cuts runs that never join into atlas-sized clusters', () => {
    const run = 'ـ'.repeat(30)
    expect(shaped(run).map((cluster) => cluster.length)).toEqual([24, 6])
  })

  it('marks shaped clusters apart from code points and emoji', () => {
    for (const cluster of ['مر', 'é', 'क्षि', '가']) expect(isShapedCluster(cluster)).toBe(true)
    for (const cluster of ['a', '𝒜', '👍🏽', '1️⃣', '🇯🇵']) expect(isShapedCluster(cluster)).toBe(false)
  })
})
