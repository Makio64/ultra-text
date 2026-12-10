import { describe, expect, it } from 'vitest'

import { layoutSignatureOf } from '../src/dom/layoutSignature.js'
import { snapshotsEqual } from '../src/dom/snapshotsEqual.js'
import type { DomLayoutSnapshot } from '../src/types.js'

const snapshot: DomLayoutSnapshot = {
  width: 240,
  height: 120,
  glyphs: [
    {
      glyphKey: 'face\u0000A',
      fontSize: 16,
      originX: 12,
      lineBottom: 80,
      advance: 8,
      block: 0,
      breakBefore: 'none',
      clip: [0, 0, 240, 120],
      color: [0.5, 0.5, 0.5, 1],
      sequence: 0,
      z: 1,
    },
  ],
  rects: [{ rect: [0, 0, 240, 120], color: [1, 1, 1, 1], radius: 8, z: -1, receiveShadow: true }],
  blocks: [{ left: 12, firstBaseline: 80, linePitch: 20, width: 216, clip: [0, 0, 240, 120] }],
  requests: [],
  atlasSignature: 'face\u0000A',
  lineCount: 1,
}

// Exercise every scalar in the public capture contract, including tuple entries
// and reflow-only fields that do not affect the currently rendered geometry.
function mutations(value: unknown): unknown[] {
  if (typeof value === 'number') return [value + 0.125]
  if (typeof value === 'string') return [`${value}\u0000`]
  if (typeof value === 'boolean') return [!value]
  if (Array.isArray(value)) {
    return value.flatMap((item: unknown, index: number) =>
      mutations(item).map((changed) => {
        const copy = [...(value as unknown[])]
        copy[index] = changed
        return copy
      }),
    )
  }
  const record = value as Record<string, unknown>
  return Object.entries(record).flatMap(([key, item]) =>
    mutations(item).map((changed) => ({ ...record, [key]: changed })),
  )
}

describe('layoutSignatureOf', () => {
  it('distinguishes repeated string patterns and refreshes its dictionary on every call', () => {
    const capture = (keys: string[]): DomLayoutSnapshot => ({
      ...snapshot,
      glyphs: keys.map((glyphKey) => ({ ...snapshot.glyphs[0]!, glyphKey })),
    })
    const captures = [
      ['ab', 'ab', 'c', 'ab'],
      ['ab', 'c', 'ab', 'ab'],
      ['a', 'a', 'bc', 'a'],
      ['ab', 'ab', 'c', ''],
      ['', '', 'c', ''],
    ].map(capture)
    const signatures = captures.map(layoutSignatureOf)
    expect(new Set(signatures).size).toBe(captures.length)
    for (let index = captures.length - 1; index >= 0; index--) {
      expect(layoutSignatureOf(structuredClone(captures[index]!))).toBe(signatures[index])
    }
  })

  it('invalidates optional shaping, decoration and reflow fields', () => {
    const extended: DomLayoutSnapshot = {
      ...snapshot,
      textShaping: 'browser',
      glyphs: [
        {
          ...snapshot.glyphs[0]!,
          baselineOffset: 2,
          motionOrigin: [10, 20, 0],
          gapBefore: 0,
          decorationWidth: 8,
          decorations: [{ line: 'underline', color: [1, 0, 0, 1], thickness: 1, offset: 2 }],
        },
      ],
      blocks: [{ ...snapshot.blocks[0]!, direction: 'rtl' }],
    }
    const signature = layoutSignatureOf(extended)
    for (const changed of mutations(extended)) {
      expect(layoutSignatureOf(changed as DomLayoutSnapshot)).not.toBe(signature)
    }
  })

  it('recognizes identical separately allocated captures and normalizes signed zero', () => {
    const copy = structuredClone(snapshot)
    Object.setPrototypeOf(copy.glyphs[0]!, { unrelated: 42 })
    expect(layoutSignatureOf(copy)).toBe(layoutSignatureOf(snapshot))
    expect(layoutSignatureOf({ ...snapshot, width: -0 })).toBe(
      layoutSignatureOf({ ...snapshot, width: 0 }),
    )
  })

  it('invalidates every glyph, rectangle, block and capture field', () => {
    const signature = layoutSignatureOf(snapshot)
    for (const changed of mutations(snapshot)) {
      expect(layoutSignatureOf(changed as DomLayoutSnapshot)).not.toBe(signature)
    }
  })

  it('preserves double precision, glyph order and string boundaries', () => {
    expect(layoutSignatureOf({ ...snapshot, width: 240 + 1e-10 })).not.toBe(
      layoutSignatureOf(snapshot),
    )
    const glyph = snapshot.glyphs[0]!
    const capture = (keys: string[]): DomLayoutSnapshot => ({
      ...snapshot,
      glyphs: keys.map((glyphKey) => ({ ...glyph, glyphKey })),
    })
    const signatures = [
      capture(['ab', 'c']),
      capture(['a', 'bc']),
      capture(['c', 'ab']),
      capture(['abc']),
      { ...snapshot, glyphs: [] },
      snapshot,
    ].map(layoutSignatureOf)
    expect(new Set(signatures).size).toBe(signatures.length)
  })

  it('matches hashes when clip and color tuples are shared vs cloned, and distinguishes blocks/rects', () => {
    const baseGlyph = snapshot.glyphs[0]!
    const sharedClip: readonly [number, number, number, number] = [0, 0, 240, 120]
    const sharedColor: readonly [number, number, number, number] = [0.25, 0.5, 0.75, 1]
    const shared: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...baseGlyph, glyphKey: 'f\u0000A', clip: sharedClip, color: sharedColor, sequence: 0 },
        {
          ...baseGlyph,
          glyphKey: 'f\u0000B',
          originX: 20,
          clip: sharedClip,
          color: sharedColor,
          sequence: 0,
        },
        {
          ...baseGlyph,
          glyphKey: 'f\u0000C',
          originX: 28,
          clip: [0, 0, 120, 60],
          color: [1, 0, 0, 1],
          sequence: 1,
        },
      ],
      blocks: [
        ...snapshot.blocks,
        { left: 10, firstBaseline: 40, linePitch: 18, width: 100, clip: [0, 0, 120, 60] },
      ],
      rects: [
        ...snapshot.rects,
        { rect: [0, 0, 100, 50], color: [0, 0, 0, 1], radius: 4, z: 0, receiveShadow: false },
      ],
    }
    const baseHash = layoutSignatureOf(shared)
    expect(layoutSignatureOf(structuredClone(shared))).toBe(baseHash)

    const diffBlock: DomLayoutSnapshot = {
      ...shared,
      blocks: [{ ...shared.blocks[0]!, width: 200 }, shared.blocks[1]!],
    }
    expect(layoutSignatureOf(diffBlock)).not.toBe(baseHash)

    const diffRect: DomLayoutSnapshot = {
      ...shared,
      rects: [shared.rects[0]!, { ...shared.rects[1]!, radius: 5 }],
    }
    expect(layoutSignatureOf(diffRect)).not.toBe(baseHash)
  })

  it('matches layoutSignatureOf semantics in snapshotsEqual with pointer-equality fast paths', () => {
    const cloned = structuredClone(snapshot)
    expect(snapshotsEqual(snapshot, snapshot)).toBe(true)
    expect(snapshotsEqual(snapshot, cloned)).toBe(true)
    expect(
      snapshotsEqual(
        { ...snapshot, requests: [{ key: 'diff', character: 'X', font: {} as never }] },
        cloned,
      ),
    ).toBe(true)
    expect(snapshotsEqual({ ...snapshot, width: -0 }, { ...snapshot, width: 0 })).toBe(true)
    expect(snapshotsEqual(snapshot, { ...cloned, width: 241 })).toBe(false)
    expect(snapshotsEqual(snapshot, { ...cloned, snapGrid: [1, 1] })).toBe(false)
    expect(
      snapshotsEqual(snapshot, {
        ...cloned,
        glyphs: [{ ...cloned.glyphs[0]!, originX: 13 }],
      }),
    ).toBe(false)
    expect(
      snapshotsEqual(snapshot, {
        ...cloned,
        blocks: [{ ...cloned.blocks[0]!, width: 200 }],
      }),
    ).toBe(false)
    expect(
      snapshotsEqual(snapshot, {
        ...cloned,
        rects: [{ ...cloned.rects[0]!, receiveShadow: false }],
      }),
    ).toBe(false)
    expect(snapshotsEqual({ ...snapshot, customTag: 1 } as DomLayoutSnapshot, cloned)).toBe(false)

    const rich: DomLayoutSnapshot = {
      ...snapshot,
      textShaping: 'browser',
      sizeSwitched: true,
      snapGrid: [2, 1],
      glyphs: snapshot.glyphs.map((glyph) => ({
        ...glyph,
        shapeGroup: 0,
        switchEm: 16,
        gapBefore: 0,
        decorationWidth: 4,
        baselineOffset: 3,
        snap: [0.25, 0.5],
        motionOrigin: [10, 20, 0],
        decorations: [{ line: 'underline', color: [1, 0, 0, 1], offset: 0, thickness: 1 }],
      })),
      blocks: snapshot.blocks.map((block) => ({
        ...block,
        direction: 'rtl',
        textAlign: 'right',
        textAlignLast: 'center',
      })),
    }
    expect(snapshotsEqual(rich, structuredClone(rich))).toBe(true)
    expect(snapshotsEqual({ ...rich, width: -0 }, { ...rich, width: 0 })).toBe(true)
    expect(
      snapshotsEqual(rich, {
        ...rich,
        get requests(): DomLayoutSnapshot['requests'] {
          throw new Error('Atlas requests are checked independently')
        },
      }),
    ).toBe(true)
    for (const changed of mutations(rich)) {
      expect(snapshotsEqual(rich, changed as DomLayoutSnapshot)).toBe(false)
    }
    for (const key of ['rects', 'glyphs', 'blocks'] as const) {
      expect(snapshotsEqual(rich, { ...rich, [key]: [] })).toBe(false)
    }
  })
})
