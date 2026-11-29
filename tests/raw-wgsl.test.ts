import { describe, expect, it } from 'vitest'

import { COLOR_BLEED_WGSL } from '../src/atlas/gpuColorBleed.js'
import { MIP_SPD_WGSL, MIP_WGSL } from '../src/atlas/gpuMipmaps.js'
import { buildTier1JfaWgsl } from '../src/atlas/jfaWgslCore.js'
import { buildFallbackJfaWgsl } from '../src/atlas/jfaWgslFallback.js'
import { minifySlugWgsl, SLUG_WGSL } from '../src/slug/vanillaCore.js'

const CLOSES: Record<string, string> = { ')': '(', ']': '[', '}': '{' }

/** The brackets `code` leaves open, or the first one that closes nothing. */
function unbalanced(code: string): string {
  const open: string[] = []
  for (const character of code.replace(/\/\/.*/g, '')) {
    if ('([{'.includes(character)) open.push(character)
    else if (character in CLOSES && open.pop() !== CLOSES[character]) return character
  }
  return open.join('')
}

const texts: readonly (readonly [name: string, code: string])[] = [
  ['MIP_WGSL', MIP_WGSL],
  ['MIP_SPD_WGSL', MIP_SPD_WGSL],
  ['COLOR_BLEED_WGSL', COLOR_BLEED_WGSL],
  ['SLUG_WGSL', SLUG_WGSL],
  ['the minified SLUG_WGSL', minifySlugWgsl(SLUG_WGSL)],
  ...([8, 16] as const).flatMap((dim) => [
    [`the tier-1 atlas passes at ${dim}`, buildTier1JfaWgsl(dim)] as const,
    [`the wide tier-1 atlas passes at ${dim}`, buildFallbackJfaWgsl(dim, true)] as const,
    [`the core atlas passes at ${dim}`, buildFallbackJfaWgsl(dim, false)] as const,
  ]),
]

// The mock devices of the unit suite compile no shader, so a bracket lost while packing one of
// these strings shows up only in a browser: a rejected module, then a silent CPU fallback.
describe('raw WGSL', () => {
  it.each(texts)('balances the brackets of %s', (_name, code) => {
    expect(unbalanced(code)).toBe('')
  })
})
