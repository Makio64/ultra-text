import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'

import {
  createFontOutlineProvider,
  createTrueTypeOutlineProvider,
  parseFont,
  parseTrueTypeFont,
} from '../src/slug/truetype.js'
import type { FontStyleSnapshot, GlyphRequest, WindfoilGlyphOutline } from '../src/types.js'

const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
const latinUint8 = new Uint8Array(
  latinBytes.buffer.slice(latinBytes.byteOffset, latinBytes.byteOffset + latinBytes.byteLength),
)

const fontSnapshot: FontStyleSnapshot = {
  key: 'face',
  canvasFont: '32px "Noto Sans"',
  family: '"Noto Sans", sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 32,
}

function makeFakeWoff2(payload: Uint8Array): Uint8Array {
  const buf = new Uint8Array(12 + payload.byteLength)
  buf.set([0x77, 0x4f, 0x46, 0x32], 0) // 'wOF2'
  buf.set(payload, 12)
  return buf
}

function req(character: string, family = fontSnapshot.family): GlyphRequest {
  return {
    key: `face\u0000${character}`,
    character,
    font: { ...fontSnapshot, family },
  }
}

describe('parseFont / createFontOutlineProvider and WOFF2 decode hook', () => {
  it('aliases parseFont and createFontOutlineProvider to parseTrueTypeFont and createTrueTypeOutlineProvider', () => {
    expect(parseFont).toBe(parseTrueTypeFont)
    expect(createFontOutlineProvider).toBe(createTrueTypeOutlineProvider)
  })

  it('rejects wOF2 buffers without decodeWoff2 hook', () => {
    const woff2 = makeFakeWoff2(latinUint8)
    expect(() => createFontOutlineProvider(woff2)).toThrow(/WOFF2/i)
    expect(() => createTrueTypeOutlineProvider({ 'Noto Sans': woff2 })).toThrow(/WOFF2/i)
  })

  it('invokes synchronous decodeWoff2 hook once and resolves valid outlines', () => {
    const woff2 = makeFakeWoff2(latinUint8)
    const decodeWoff2 = vi.fn((bytes: Uint8Array) => bytes.subarray(12))
    const provider = createFontOutlineProvider(woff2, { decodeWoff2 })
    const signal = new AbortController().signal

    const a = provider(req('A'), signal)
    const b = provider(req('B'), signal)
    expect(decodeWoff2).toHaveBeenCalledTimes(1)
    expect(a).not.toBeNull()
    expect(b).not.toBeNull()
    expect((a as WindfoilGlyphOutline).quadratics.length).toBeGreaterThan(0)
  })

  it('invokes async decodeWoff2 hook once across concurrent requests and respects AbortSignal', async () => {
    const woff2 = makeFakeWoff2(latinUint8)
    let release!: (bytes: Uint8Array) => void
    const decodeWoff2 = vi.fn(
      () =>
        new Promise<Uint8Array>((resolveDecode) => {
          release = resolveDecode
        }),
    )
    const provider = createFontOutlineProvider(woff2, { decodeWoff2 })

    const live = new AbortController()
    const aborted = new AbortController()
    const pA = provider(req('A'), live.signal)
    const pB = provider(req('B'), live.signal)
    const pAborted = provider(req('C'), aborted.signal)
    expect(decodeWoff2).toHaveBeenCalledTimes(1)

    aborted.abort(new DOMException('superseded', 'AbortError'))
    release(woff2.subarray(12))

    const [outA, outB] = await Promise.all([pA, pB])
    expect(outA?.quadratics.length).toBeGreaterThan(0)
    expect(outB?.quadratics.length).toBeGreaterThan(0)
    await expect(pAborted).rejects.toThrow('superseded')

    // Subsequent requests use the cached parsed font synchronously.
    const syncOut = provider(req('D'), live.signal)
    expect(syncOut).not.toBeInstanceOf(Promise)
    expect(decodeWoff2).toHaveBeenCalledTimes(1)
  })

  it('supports mixed family maps with WOFF2 entries, wildcard fallback, and failed decode retry', async () => {
    const woff2 = makeFakeWoff2(latinUint8)
    let shouldFail = true
    const decodeWoff2 = vi.fn((bytes: Uint8Array) => {
      if (shouldFail) return Promise.reject(new Error('corrupt woff2'))
      return Promise.resolve(bytes.subarray(12))
    })

    const provider = createFontOutlineProvider(
      {
        'Primary Woff2': woff2,
        '*': latinUint8,
      },
      { decodeWoff2 },
    )
    const signal = new AbortController().signal

    // First attempt fails cleanly and does not poison cache permanently.
    await expect(provider(req('A', '"Primary Woff2", sans-serif'), signal)).rejects.toThrow(
      'corrupt woff2',
    )
    shouldFail = false
    const outline = await provider(req('A', '"Primary Woff2", sans-serif'), signal)
    expect(outline?.quadratics.length).toBeGreaterThan(0)

    // Unmatched family falls back synchronously to wildcard TTF entry.
    const fallback = provider(req('B', '"Missing Font"'), signal)
    expect(fallback).not.toBeInstanceOf(Promise)
    expect((fallback as WindfoilGlyphOutline).quadratics.length).toBeGreaterThan(0)
  })

  it('resolves format 4 cmap lazily with exact missing, boundary, and non-ASCII hits', () => {
    const font = parseTrueTypeFont(latinUint8)
    expect(font.has('A'.codePointAt(0)!)).toBe(true)
    expect(font.has('A'.codePointAt(0)!)).toBe(true)
    expect(font.has(0xffff)).toBe(false)
    expect(font.has(-1)).toBe(false)
    expect(font.has(Number.NaN)).toBe(false)
    expect(font.has(1.5)).toBe(false)
    expect(font.has(0x110000)).toBe(false)
    // Non-ASCII entry (Euro / em-dash / curly quote in latin.ttf)
    expect(font.has(0x2014)).toBe(font.outline('\u2014') !== null)
    expect(font.outlineForCodePoint(0xffff)).toBeNull()
  })
})
