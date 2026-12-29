import { describe, expect, it, vi } from 'vitest'

import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_UNCLIPPED,
  hasDecorations,
  isDomSnapshot,
  isUnclippedSnapshot,
  snapshotFlags,
} from '../src/dom/markup.js'
import { computeBlockLayout } from '../src/dom/snapshot.js'
import { reflowGlyphGeometryDirect } from '../src/text/directReflow.js'
import { UNIFORM_DEPTH } from '../src/text/geometryUtils.js'
import { createGlyphGeometry } from '../src/text/glyphGeometry.js'
import { updateGlyphGeometry } from '../src/text/glyphUpdates.js'
import {
  createReflowState,
  ensureReflowRuns,
  reflowSnapshot,
  reflowSnapshotWithState,
} from '../src/text/reflow.js'
import type { DomLayoutSnapshot, GlyphLayout, GlyphSlot, SdfAtlas } from '../src/types.js'

const ADVANCE = 10
const SPACE = 6
const PITCH = 20

/**
 * Lays out words the way a browser would at `width`, so the fixture itself is a
 * captured snapshot rather than hand-written numbers.
 */
function capture(words: readonly string[], width: number, blockLeft = 0): DomLayoutSnapshot {
  const glyphs: GlyphLayout[] = []
  const firstBaseline = 100
  let line = 0
  let penX = 0
  let lineHasWord = false

  for (const word of words) {
    const hard = word.startsWith('\n')
    const text = hard ? word.slice(1) : word
    const wordWidth = text.length * ADVANCE
    if (lineHasWord && (hard || penX + SPACE + wordWidth > width)) {
      line++
      penX = 0
      lineHasWord = false
    }
    const x = lineHasWord ? penX + SPACE : 0
    for (const [index, character] of Array.from(text).entries()) {
      glyphs.push({
        glyphKey: `face\u0000${character}`,
        fontSize: 16,
        originX: blockLeft + x + index * ADVANCE,
        lineBottom: firstBaseline - line * PITCH,
        advance: ADVANCE,
        block: 0,
        breakBefore: index === 0 ? (hard ? 'hard' : 'soft') : 'none',
        clip: [blockLeft, 0, blockLeft + width, 120],
        color: [1, 1, 1, 1],
        sequence: index,
        z: 0,
      })
    }
    penX = x + wordWidth
    lineHasWord = true
  }

  return {
    width,
    height: 120,
    glyphs,
    rects: [],
    blocks: [
      {
        left: blockLeft,
        firstBaseline,
        linePitch: PITCH,
        width,
        clip: [blockLeft, 0, blockLeft + width, 120],
      },
    ],
    requests: [],
    atlasSignature: 'face',
    lineCount: line + 1,
  }
}

function lines(snapshot: DomLayoutSnapshot): string[] {
  const byLine = new Map<number, GlyphLayout[]>()
  for (const glyph of snapshot.glyphs) {
    const bucket = byLine.get(glyph.lineBottom)
    if (bucket) bucket.push(glyph)
    else byLine.set(glyph.lineBottom, [glyph])
  }
  return [...byLine.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([, glyphs]) =>
      glyphs
        .slice()
        .sort((a, b) => a.originX - b.originX)
        .map((glyph) => glyph.glyphKey.slice(-1))
        .join(''),
    )
}

describe('reflowSnapshot', () => {
  it('preserves shaped runs at the captured width and requests a rebuild for other widths', () => {
    const snapshot = { ...capture(['hello'], 200), textShaping: 'browser' as const }
    expect(reflowSnapshot(snapshot, 200)).toBe(snapshot)
    expect(() => reflowSnapshot(snapshot, 100)).toThrow('requires a DOM rebuild')
  })
  it('reproduces the captured layout exactly when reflowed to the captured width', () => {
    const words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']
    const captured = capture(words, 200)
    const reflowed = reflowSnapshot(captured, 200)

    expect(lines(reflowed)).toEqual(lines(captured))
    expect(reflowed.height).toBe(captured.height)
    expect(reflowed.glyphs).toHaveLength(captured.glyphs.length)
    for (const [index, glyph] of reflowed.glyphs.entries()) {
      const original = captured.glyphs[index]!
      expect(glyph.originX).toBeCloseTo(original.originX, 6)
      expect(glyph.lineBottom).toBeCloseTo(original.lineBottom, 6)
    }
  })

  it('counts the captured lines by their pitch, however small the units are', () => {
    // Text of 12px/16px at 100 CSS pixels a unit: its lines are less than a quarter unit apart.
    const captured = capture(['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta'], 100)
    const small = (value: number): number => (value * 0.16) / PITCH
    const clip = captured.blocks[0]!.clip.map(small) as [number, number, number, number]
    const scaled: DomLayoutSnapshot = {
      ...captured,
      width: small(captured.width),
      height: small(captured.height),
      glyphs: captured.glyphs.map((glyph) => ({
        ...glyph,
        fontSize: 0.12,
        originX: small(glyph.originX),
        lineBottom: small(glyph.lineBottom),
        advance: small(glyph.advance),
        clip,
      })),
      blocks: [
        {
          ...captured.blocks[0]!,
          firstBaseline: small(100),
          linePitch: 0.16,
          width: small(100),
          clip,
        },
      ],
    }
    const reflowed = reflowSnapshot(scaled, scaled.width)
    expect(lines(reflowed)).toEqual(lines(captured))
    expect(reflowed.height).toBeCloseTo(scaled.height, 6)
  })

  it('measures the line pitch between lines, not between two fonts on one line', () => {
    const { glyphs, blocks, ...captured } = capture(['alpha', 'beta', 'gamma', 'delta'], 100)
    // `beta` is a smaller word: its box ends a pixel higher than the line's other letters.
    const mixed = glyphs.map((glyph, index) =>
      index >= 5 && index < 9
        ? { ...glyph, fontSize: 13, lineBottom: glyph.lineBottom + 1 }
        : glyph,
    )
    const { clip, width } = blocks[0]!
    const block = computeBlockLayout(
      mixed,
      0,
      0,
      width,
      clip,
      '20px',
      1,
      1,
      false,
      'left',
      'left',
      false,
    )
    expect(block.linePitch).toBe(PITCH)
    const snapshot = { ...captured, glyphs: mixed, blocks: [block] }
    expect(reflowSnapshot(snapshot, width).height).toBe(snapshot.height)
    expect(lines(reflowSnapshot(snapshot, 60))).toEqual(['alpha', 'beta', 'gamma', 'delta'])
  })

  it('keeps letters that sit lower than a later piece of their block', () => {
    // As a price in two sizes, a drop cap, or a badge above its line.
    const captured = capture(['alpha', '\nbeta'], 200)
    const glyphs = captured.glyphs.map((glyph, index) =>
      index < 5 ? glyph : { ...glyph, originX: glyph.originX + 60, lineBottom: 115 },
    )
    const snapshot = {
      ...captured,
      glyphs,
      blocks: [{ ...captured.blocks[0]!, firstBaseline: 115 }],
    }
    const place = ({ originX, lineBottom }: GlyphLayout) => [originX, lineBottom]
    expect(reflowSnapshot(snapshot, 200).glyphs.map(place)).toEqual(glyphs.map(place))
  })

  it.each([
    [100, [8, 75, 114, 120], 2],
    [60, [8, 75, 74, 140], 3],
    [200, [8, 75, 214, 100], 1],
  ])(
    'preserves visible text clip margins when reflowing to %s units',
    (width, expected, lineCount) => {
      const initial = capture(['alpha', 'beta', 'gamma'], 100, 10)
      const glyphClip = [8, 75, 114, 120] as const
      const captured: DomLayoutSnapshot = {
        ...initial,
        blocks: [{ ...initial.blocks[0]!, clip: [10, 77, 110, 116] }],
        glyphs: initial.glyphs.map((glyph) => ({ ...glyph, clip: glyphClip })),
      }
      const before = structuredClone(captured)

      const reflowed = reflowSnapshot(captured, width)

      expect(reflowed.lineCount).toBe(lineCount)
      expect(reflowed.glyphs[0]!.clip).toEqual(expected)
      for (const glyph of reflowed.glyphs) {
        expect(glyph.clip).toBe(reflowed.glyphs[0]!.clip)
        expect(glyph.clip.every(Number.isFinite)).toBe(true)
        expect(glyph.lineBottom).toBeGreaterThanOrEqual(glyph.clip[1])
      }
      expect(captured).toEqual(before)
    },
  )

  it('re-wraps to a narrower measure and grows the reported height', () => {
    const words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']
    const captured = capture(words, 200)
    const narrow = reflowSnapshot(captured, 110)

    expect(lines(captured).length).toBeLessThan(lines(narrow).length)
    expect(narrow.lineCount).toBe(lines(narrow).length)
    expect(narrow.height).toBeGreaterThan(captured.height)
    // Nothing is dropped and nothing overflows the new measure.
    expect(narrow.glyphs).toHaveLength(captured.glyphs.length)
    for (const glyph of narrow.glyphs) {
      expect(glyph.originX + glyph.advance).toBeLessThanOrEqual(110 + 1e-6)
    }
    // The same words, in the same order, just broken differently.
    expect(lines(narrow).join('')).toBe(lines(captured).join(''))
  })

  it('re-wraps to a wider measure and keeps the words in order', () => {
    const captured = capture(['alpha', 'beta', 'gamma', 'delta'], 110)
    const wide = reflowSnapshot(captured, 400)

    expect(lines(wide)).toEqual(['alphabetagammadelta'])
    expect(lines(wide).join('')).toBe(lines(captured).join(''))
  })

  it('keeps a forced break across re-wrapping', () => {
    const captured = capture(['alpha', '\nbeta'], 400)
    expect(lines(captured)).toEqual(['alpha', 'beta'])

    const wide = reflowSnapshot(captured, 4000)
    expect(lines(wide)).toEqual(['alpha', 'beta'])
  })

  it('keeps an oversized word intact and places a final single glyph after its measured gap', () => {
    const captured = capture(['oversized', 'x'], 400)
    const narrow = reflowSnapshot(captured, 20)
    expect(lines(narrow)).toEqual(['oversized', 'x'])
    expect(narrow.glyphs.at(-1)).toMatchObject({ originX: 0, sequence: 0 })
    const wide = reflowSnapshot(captured, 400)
    expect(wide.glyphs.at(-1)).toMatchObject({ originX: 96, sequence: 9 })
  })

  it('renumbers the stagger sequence per re-wrapped line', () => {
    const captured = capture(['alpha', 'beta', 'gamma', 'delta'], 200)
    const narrow = reflowSnapshot(captured, 110)

    // Slide staggering reads the per-line index; after moving glyphs to new
    // lines, every line must count 0..n-1 again instead of keeping the
    // captured order.
    const byLine = new Map<number, number[]>()
    for (const glyph of narrow.glyphs) {
      const bucket = byLine.get(glyph.lineBottom)
      if (bucket) bucket.push(glyph.sequence)
      else byLine.set(glyph.lineBottom, [glyph.sequence])
    }
    expect(byLine.size).toBeGreaterThan(1)
    for (const sequences of byLine.values()) {
      expect(sequences).toEqual(sequences.map((_, index) => index))
    }
  })

  it('honours each block inset instead of snapping every block to one measure', () => {
    const captured = capture(['alpha', 'beta'], 120, 40)
    const reflowed = reflowSnapshot(captured, 220)

    // The block keeps its 40-unit inset and widens by the same delta as the root.
    expect(reflowed.glyphs[0]!.originX).toBe(40)
    expect(reflowed.blocks[0]!.left).toBe(40)
  })

  it('rejects a non-positive width and still updates an empty capture width', () => {
    const captured = capture(['alpha'], 200)
    expect(() => reflowSnapshot(captured, 0)).toThrow('positive finite')
    expect(() => reflowSnapshot(captured, Number.NaN)).toThrow('positive finite')

    const empty: DomLayoutSnapshot = { ...captured, glyphs: [] }
    expect(reflowSnapshot(empty, 999)).toMatchObject({ width: 999, glyphs: [], lineCount: 0 })
  })

  it('shares one clip per block and shifts it once without mutating the capture', () => {
    const first = capture(['alpha', 'beta'], 200)
    const second = capture(['gamma', 'delta'], 200, 10)
    const captured: DomLayoutSnapshot = {
      ...first,
      glyphs: [
        ...first.glyphs,
        ...second.glyphs.map((glyph) => ({ ...glyph, block: 1, lineBottom: 60 })),
      ],
      blocks: [first.blocks[0]!, { ...second.blocks[0]!, firstBaseline: 60 }],
      lineCount: 2,
    }
    const before = structuredClone(captured)
    const narrow = reflowSnapshot(captured, 60)

    expect(narrow.lineCount).toBe(4)
    expect(narrow.height).toBe(160)
    const firstClip = narrow.glyphs[0]!.clip
    const secondClip = narrow.glyphs[first.glyphs.length]!.clip
    expect(firstClip).toEqual([0, 100, 60, 160])
    expect(secondClip).toEqual([10, 40, 70, 140])
    expect(firstClip).not.toBe(secondClip)
    for (const glyph of narrow.glyphs) {
      expect(glyph.clip).toBe(glyph.block === 0 ? firstClip : secondClip)
    }
    expect(captured).toEqual(before)
    expect(reflowSnapshot(captured, 60)).toEqual(narrow)
  })

  it('drives directReflow on default animated geometry with sdfClip and sdfMeta and skips unchanged clip/meta uploads', async () => {
    const { SNAPSHOT_FLAG_UNCLIPPED, markUnclippedSnapshot, snapshotFlags } =
      await import('../src/dom/markup.js')
    const { getDirectReflowTarget } = await import('../src/text/glyphUpdates.js')
    const { ensureReflowRuns, reflowGlyphGeometryDirect } =
      await import('../src/text/directReflow.js')
    const captured = capture(['alpha', 'beta', 'gamma', 'delta'], 200)
    markUnclippedSnapshot(captured)
    const glyphs = new Map(
      captured.glyphs.map((g) => [
        g.glyphKey,
        {
          character: g.glyphKey.slice(g.glyphKey.lastIndexOf('\u0000') + 1),
          fontKey: 'f',
          u0: 0,
          v0: 0,
          u1: 0.25,
          v1: 0.25,
          planeX0: 0,
          planeY0: -2,
          planeX1: 10,
          planeY1: 14,
          descent: 2,
          advance: 10,
        },
      ]),
    )
    const atlas = {
      texture: {} as never,
      width: 256,
      height: 256,
      bakeSize: 32,
      pxRange: 4,
      shapeTop: 0,
      mode: 'cpu' as const,
      glyphs,
      dispose: vi.fn(),
    } as unknown as Parameters<typeof createGlyphGeometry>[1]
    // Default animated DomSdf geometry includes sdfClip & sdfMeta.
    const { geometry } = createGlyphGeometry(captured, atlas, 18)
    expect(geometry.hasAttribute('sdfClip')).toBe(true)
    expect(geometry.hasAttribute('sdfMeta')).toBe(true)
    expect(geometry.instanceCount).toBe(captured.glyphs.length)
    expect(getDirectReflowTarget(geometry, captured, atlas)).not.toBeNull()

    const state = createReflowState(captured)
    const runs = ensureReflowRuns(captured, state)

    const clipAttr = geometry.getAttribute('sdfClip') as {
      clearUpdateRanges: () => void
      updateRanges: unknown[]
      array: Float32Array
    }
    const metaAttr = geometry.getAttribute('sdfMeta') as {
      clearUpdateRanges: () => void
      updateRanges: unknown[]
      array: Float32Array
      itemSize: number
    }

    // 1st direct reflow: widens sdfClip once and updates positions + line sequences in sdfMeta.
    clipAttr.clearUpdateRanges()
    metaAttr.clearUpdateRanges()
    const firstDirect = reflowGlyphGeometryDirect(geometry, captured, atlas, 80, 18, runs)
    expect(firstDirect).not.toBeNull()
    const expectedFirst = reflowSnapshot(captured, 80)
    expect(firstDirect!.width).toBeCloseTo(expectedFirst.width, 4)
    expect(firstDirect!.lines).toBe(expectedFirst.lineCount)
    expect(clipAttr.updateRanges.length).toBeGreaterThan(0)
    for (let i = 0; i < expectedFirst.glyphs.length; i++) {
      expect(metaAttr.array[i * metaAttr.itemSize]).toBeCloseTo(
        expectedFirst.glyphs[i]!.sequence,
        5,
      )
    }

    // 2nd direct reflow at slightly different width where no line breaks change: 0 sdfClip and 0 sdfMeta uploads!
    clipAttr.clearUpdateRanges()
    metaAttr.clearUpdateRanges()
    const secondDirect = reflowGlyphGeometryDirect(geometry, captured, atlas, 79, 18, runs)
    expect(secondDirect).not.toBeNull()
    expect(clipAttr.updateRanges).toHaveLength(0)
    expect(metaAttr.updateRanges).toHaveLength(0)

    // 3rd direct reflow at very wide width where everything fits on 1 line: updates sdfMeta, 0 sdfClip upload.
    clipAttr.clearUpdateRanges()
    metaAttr.clearUpdateRanges()
    const thirdDirect = reflowGlyphGeometryDirect(geometry, captured, atlas, 300, 18, runs)
    expect(thirdDirect).not.toBeNull()
    expect(clipAttr.updateRanges).toHaveLength(0)
    expect(metaAttr.updateRanges.length).toBeGreaterThan(0)
    const expectedThird = reflowSnapshot(captured, 300)
    for (let i = 0; i < expectedThird.glyphs.length; i++) {
      expect(metaAttr.array[i * metaAttr.itemSize]).toBeCloseTo(
        expectedThird.glyphs[i]!.sequence,
        5,
      )
    }
    expect((snapshotFlags.get(captured) ?? 0) & SNAPSHOT_FLAG_UNCLIPPED).toBe(
      SNAPSHOT_FLAG_UNCLIPPED,
    )
    geometry.dispose()
  })

  it('reuses ReflowGeomCache on DOM snapshots when sameGlyphMetrics holds across resizes', async () => {
    const { SNAPSHOT_FLAG_IMMUTABLE_DOM, snapshotFlags } = await import('../src/dom/markup.js')
    const base = capture(['alpha', 'beta', 'gamma'], 200)
    const domBase: DomLayoutSnapshot = {
      ...base,
      blocks: [
        {
          left: 0,
          firstBaseline: base.blocks[0]!.firstBaseline,
          linePitch: 20,
          width: 200,
          clip: [0, 0, 200, 140],
        },
      ],
    }
    snapshotFlags.set(domBase, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    const glyphs = new Map(
      domBase.glyphs.map((g) => [
        g.glyphKey,
        {
          character: g.glyphKey.slice(g.glyphKey.lastIndexOf('\u0000') + 1),
          fontKey: 'f',
          u0: 0,
          v0: 0,
          u1: 0.25,
          v1: 0.25,
          planeX0: 0,
          planeY0: -2,
          planeX1: 10,
          planeY1: 14,
          descent: 2,
          advance: 10,
        },
      ]),
    )
    const atlas = {
      texture: {} as never,
      width: 256,
      height: 256,
      bakeSize: 32,
      pxRange: 4,
      shapeTop: 0,
      mode: 'cpu' as const,
      glyphs,
      dispose: vi.fn(),
    } as unknown as Parameters<typeof createGlyphGeometry>[1]
    const { geometry } = createGlyphGeometry(domBase, atlas, 18)
    expect(geometry.instanceCount).toBe(domBase.glyphs.length)
    const rectAttr = geometry.getAttribute('sdfRect') as {
      clearUpdateRanges: () => void
      updateRanges: { start: number; count: number }[]
      array: Float32Array
    }

    // Simulated DOM resize: new clip tuple object, only trailing word shifts to line 2.
    const resizedClip: readonly [number, number, number, number] = [0, 0, 120, 160]
    const resizedSnap: DomLayoutSnapshot = {
      ...domBase,
      width: 120,
      glyphs: domBase.glyphs.map((g, i) =>
        i >= 10
          ? {
              ...g,
              originX: g.originX - 100,
              lineBottom: g.lineBottom + 20,
              sequence: i - 10,
              clip: resizedClip,
            }
          : { ...g, clip: resizedClip },
      ),
    }
    snapshotFlags.set(resizedSnap, SNAPSHOT_FLAG_IMMUTABLE_DOM)

    const firstSeq = updateGlyphGeometry(geometry, resizedSnap, atlas, 18, undefined, true)
    expect(firstSeq).not.toBeNull()

    // Second resize (same prefix 0..10 untouched, trailing glyphs moved): must skip prefix in sdfRect updateRanges!
    const movedAgain: DomLayoutSnapshot = {
      ...resizedSnap,
      glyphs: resizedSnap.glyphs.map((g, i) => (i >= 10 ? { ...g, originX: g.originX + 12 } : g)),
    }
    snapshotFlags.set(movedAgain, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    rectAttr.clearUpdateRanges()
    const secondSeq = updateGlyphGeometry(geometry, movedAgain, atlas, 18, undefined, true)
    expect(secondSeq).not.toBeNull()
    expect(rectAttr.updateRanges.length).toBeGreaterThan(0)
    expect(rectAttr.updateRanges[0]!.start).toBeGreaterThanOrEqual(10 * 4)

    geometry.dispose()
  })

  it('shifts fallback clips independently when a preceding block grows', () => {
    const first = capture(['alpha', 'beta'], 200)
    const captured: DomLayoutSnapshot = {
      ...first,
      glyphs: [
        ...first.glyphs,
        ...first.glyphs.slice(0, 2).map((glyph) => ({ ...glyph, block: 1, lineBottom: 40 })),
      ],
    }
    const before = structuredClone(captured)
    const narrow = reflowSnapshot(captured, 60)
    for (const glyph of narrow.glyphs.slice(first.glyphs.length)) {
      expect(glyph.lineBottom).toBe(60)
      expect(glyph.clip).toEqual([0, 20, 200, 140])
    }
    expect(captured).toEqual(before)
  })

  it('reuses captured block boundaries across retained width changes', () => {
    const base = capture(['alpha', 'beta', 'gamma'], 100)
    let blockReads = 0
    const captured: DomLayoutSnapshot = {
      ...base,
      glyphs: base.glyphs.map((glyph, i) => ({
        ...glyph,
        get block() {
          blockReads++
          return i < 9 ? 0 : 1
        },
      })),
      blocks: [base.blocks[0]!, { ...base.blocks[0]!, linePitch: 0 }],
    }
    const state = createReflowState(captured)
    reflowSnapshotWithState(captured, 70, state)
    for (const width of [50, 100, 200]) {
      const expected = reflowSnapshot(captured, width)
      blockReads = 0
      const next = reflowSnapshotWithState(captured, width, state)
      expect(blockReads).toBeLessThanOrEqual(captured.blocks.length)
      expect(next).toEqual(expected)
    }
  })

  it('wraps CJK characters across lines without artificial space gaps', () => {
    const glyphs: GlyphLayout[] = ['東', '京', '日', '本'].map((c, i) => ({
      glyphKey: `face\u0000${c}`,
      fontSize: 16,
      originX: i * 16,
      lineBottom: 100,
      advance: 16,
      block: 0,
      breakBefore: i === 0 ? 'none' : 'soft',
      clip: [0, 0, 100, 100],
      color: [1, 1, 1, 1],
      sequence: i,
      z: 0,
    }))
    const snapshot: DomLayoutSnapshot = {
      width: 100,
      height: 100,
      glyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 100,
          clip: [0, 0, 100, 100],
        },
      ],
      requests: [],
      atlasSignature: 'face',
      lineCount: 1,
    }

    const reflowed = reflowSnapshot(snapshot, 35)
    expect(reflowed.glyphs[0]?.originX).toBe(0)
    expect(reflowed.glyphs[1]?.originX).toBe(16)
    expect(reflowed.glyphs[2]?.originX).toBe(0)
    expect(reflowed.glyphs[3]?.originX).toBe(16)
  })

  it('lays out right-to-left blocks with inverted originX alignment', () => {
    const words = ['hello']
    const captured = capture(words, 200)
    const rtlSnapshot: DomLayoutSnapshot = {
      ...captured,
      // The browser starts the line at the right edge.
      glyphs: captured.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 150 })),
      blocks: [
        {
          ...captured.blocks[0]!,
          direction: 'rtl',
        },
      ],
    }

    expect(reflowSnapshot(rtlSnapshot, 200).glyphs[0]?.originX).toBe(150)
    expect(reflowSnapshot(rtlSnapshot, 100).glyphs[0]?.originX).toBe(50)
  })

  it('reflows captured RTL advances within the block and keeps word spacing', () => {
    const captured = capture(['اب', 'جد'], 100)
    const rtl: DomLayoutSnapshot = {
      ...captured,
      blocks: captured.blocks.map((block) => ({ ...block, direction: 'rtl' })),
      glyphs: captured.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: 90 - glyph.originX,
        decorationWidth: 10,
        advance: [-10, -16, -10, 10][index]!,
      })),
    }
    expect(reflowSnapshot(rtl, 100).glyphs.map((g) => g.originX)).toEqual([90, 80, 64, 54])
    expect(reflowSnapshot(rtl, 25).glyphs.map((g) => g.originX)).toEqual([15, 5, 15, 5])
    expect(reflowSnapshot(rtl, 25).lineCount).toBe(2)
  })

  it('removes cross-line gaps only when capture explicitly recorded a CJK break', () => {
    const captured = capture(['東', '京'], 10)
    const plain = reflowSnapshot(captured, 100)
    expect(plain.glyphs[1]!.originX).toBeCloseTo(10 + 16 * 0.26)
    const cjk: DomLayoutSnapshot = {
      ...captured,
      glyphs: captured.glyphs.map((g) => ({ ...g, gapBefore: 0 })),
    }
    expect(reflowSnapshot(cjk, 100).glyphs[1]!.originX).toBe(10)
  })

  it('reflows center, right, and justify aligned blocks without DOM re-reads', () => {
    // 'alpha' (50) + space (6) + 'beta' (40) = 96 on line 0 when width is 120; 'gamma' (50) on line 1.
    const centered = reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200, 'center'), 120)
    // Line 0 slack = 120 - 96 = 24 -> shift = +12. Line 1 slack = 120 - 50 = 70 -> shift = +35.
    expect(centered.glyphs[0]!.originX).toBeCloseTo(12)
    expect(centered.glyphs[5]!.originX).toBeCloseTo(12 + 56)
    expect(centered.glyphs[9]!.originX).toBeCloseTo(35)

    const rightAligned = reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200, 'right'), 120)
    expect(rightAligned.glyphs[0]!.originX).toBeCloseTo(24)
    expect(rightAligned.glyphs[5]!.originX).toBeCloseTo(24 + 56)
    expect(rightAligned.glyphs[9]!.originX).toBeCloseTo(70)

    // Captured on one line, which a justified block leaves at its natural spacing.
    const justified = reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200, 'justify'), 120)
    // Line 0 has 2 words ('alpha', 'beta'), slack = 24, so 'alpha' starts at 0 and 'beta' shifts by +24 -> 56 + 24 = 80 (ends at 120).
    // Line 1 is the final line ('gamma'), so it stays at 0.
    expect(justified.glyphs[0]!.originX).toBeCloseTo(0)
    expect(justified.glyphs[5]!.originX).toBeCloseTo(80)
    expect(justified.glyphs[9]!.originX).toBeCloseTo(0)
  })
})

type Side = NonNullable<DomLayoutSnapshot['blocks'][number]['textAlign']>

/**
 * Lays words out as a browser would at `width` under CSS `text-align` (`align`, a physical
 * side) and `text-align-last`, and records them as a Range capture does: each advance reaches
 * the next glyph's origin on its line, across a space and a justified line's expansion too; a
 * word's last glyph keeps its own width; and the natural space is recorded before the first
 * word of each captured line, and before every word of a justified block. A word written with
 * a leading '\n' follows a forced break. `rtl` lays the lines from the right as `rtlReflow`
 * captures them: in logical order, with every glyph's own width. `limit` is the widest line that
 * still fits.
 */
function rangeCapture(
  words: readonly string[],
  width: number,
  align: Side = 'left',
  {
    alignLast,
    rtl = false,
    limit = width,
  }: { readonly alignLast?: Side; readonly rtl?: boolean; readonly limit?: number } = {},
): DomLayoutSnapshot {
  const start: Side = rtl ? 'right' : 'left'
  const lines: { text: string; hard: boolean }[][] = [[]]
  let pen = 0
  for (const word of words) {
    const hard = word.startsWith('\n')
    const text = hard ? word.slice(1) : word
    const line = lines.at(-1)!
    if (line.length && (hard || pen + SPACE + text.length * ADVANCE > limit)) {
      lines.push([{ text, hard }])
      pen = text.length * ADVANCE
    } else {
      pen = line.length ? pen + SPACE + text.length * ADVANCE : text.length * ADVANCE
      line.push({ text, hard })
    }
  }
  const justified = align === 'justify' || alignLast === 'justify'
  const glyphs: { -readonly [K in keyof GlyphLayout]: GlyphLayout[K] }[] = []
  for (const [lineIndex, line] of lines.entries()) {
    const final = lineIndex === lines.length - 1 || lines[lineIndex + 1]![0]!.hard
    const side = final ? (alignLast ?? (align === 'justify' ? start : align)) : align
    const natural = line.reduce((sum, { text }) => sum + text.length * ADVANCE, 0)
    const slack = width - natural - (line.length - 1) * SPACE
    const gap = side === 'justify' && line.length > 1 ? SPACE + slack / (line.length - 1) : SPACE
    // Distance from the line's start edge: the left, or the right of an RTL line.
    let along = side === 'center' ? slack / 2 : side !== start && side !== 'justify' ? slack : 0
    const lineBottom = 100 - lineIndex * PITCH
    for (const [wordIndex, { text, hard }] of line.entries()) {
      for (let index = 0; index < text.length; index++) {
        const previous = glyphs.at(-1)
        const originX = rtl ? width - along - (index + 1) * ADVANCE : along + index * ADVANCE
        if (previous?.lineBottom === lineBottom) {
          if (index === 0 && !rtl) previous.decorationWidth = ADVANCE
          previous.advance = originX - previous.originX
        }
        glyphs.push({
          glyphKey: `face\u0000${text[index]}`,
          fontSize: 16,
          originX,
          lineBottom,
          advance: ADVANCE,
          block: 0,
          breakBefore: index > 0 ? 'none' : hard ? 'hard' : 'soft',
          clip: [0, 0, width, 120],
          color: [1, 1, 1, 1],
          sequence: glyphs.length,
          z: 0,
          ...(index === 0 && !hard && glyphs.length && (justified || wordIndex === 0)
            ? { gapBefore: SPACE }
            : {}),
          ...(rtl ? { decorationWidth: ADVANCE } : {}),
        })
      }
      along += text.length * ADVANCE + gap
    }
  }
  const lastSide = alignLast ?? (align === 'justify' ? start : align)
  const derived = align === 'justify' ? start : align
  return {
    width,
    height: 120,
    glyphs,
    rects: [],
    blocks: [
      {
        left: 0,
        firstBaseline: 100,
        linePitch: PITCH,
        width,
        clip: [0, 0, width, 120],
        ...(rtl ? { direction: 'rtl' as const } : {}),
        ...(lastSide !== derived
          ? { textAlign: align, textAlignLast: lastSide }
          : align !== start
            ? { textAlign: align }
            : {}),
      },
    ],
    requests: [],
    atlasSignature: 'face',
    lineCount: lines.length,
  }
}

/** The ink edges of each output line, top to bottom: every fixture glyph is ADVANCE wide. */
function lineEdges(snapshot: DomLayoutSnapshot): { left: number; right: number }[] {
  const byLine = new Map<number, number[]>()
  for (const glyph of snapshot.glyphs) {
    byLine.set(glyph.lineBottom, [...(byLine.get(glyph.lineBottom) ?? []), glyph.originX])
  }
  return [...byLine.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([, xs]) => ({ left: Math.min(...xs), right: Math.max(...xs) + ADVANCE }))
}

function expectEdges(edge: { left: number; right: number }, left: number, right: number): void {
  expect(edge.left).toBeCloseTo(left, 6)
  expect(edge.right).toBeCloseTo(right, 6)
}

/** An atlas with a slot of the same size for every letter, to draw a fixture. */
function letterAtlas(): SdfAtlas {
  const glyphs = new Map<string, GlyphSlot>()
  for (const ch of 'abcdefghijklmnopqrstuvwxyz ') {
    glyphs.set(`face\u0000${ch}`, {
      key: `face\u0000${ch}`,
      character: ch,
      fontKey: 'face',
      u0: 0,
      v0: 0,
      u1: 0.5,
      v1: 0.5,
      planeX0: 0.5,
      planeY0: -2,
      planeX1: 8.5,
      planeY1: 12,
      descent: 3,
      advance: 10,
    })
  }
  return {
    mode: 'cpu',
    bakeSize: 96,
    pxRange: 4,
    width: 64,
    height: 64,
    glyphs,
    texture: {} as SdfAtlas['texture'],
    dispose: vi.fn(),
  }
}

const PROSE = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'iota']

describe('reflowSnapshot alignment', () => {
  it.each([
    ['left', false],
    ['center', false],
    ['right', false],
    ['justify', false],
    ['left', true],
    ['center', true],
    ['right', true],
    ['justify', true],
  ] as const)(
    'reflows %s-aligned text (rtl: %s) where a capture at the new width puts it',
    (align, rtl) => {
      const captured = rangeCapture(PROSE, 200, align, { rtl })
      for (const width of [200, 130, 170, 260, 410, 90]) {
        const reflowed = reflowSnapshot(captured, width)
        const truth = rangeCapture(PROSE, width, align, { rtl })
        expect(reflowed.lineCount).toBe(truth.lineCount)
        for (const [index, glyph] of truth.glyphs.entries()) {
          // Reflow keeps the top edge where it was and lets new lines extend the bottom.
          const placed = reflowed.glyphs[index]!
          expect(reflowed.height - placed.lineBottom).toBe(truth.height - glyph.lineBottom)
          expect(placed.originX).toBeCloseTo(glyph.originX, 6)
        }
      }
    },
  )

  it('ends right-aligned lines flush and centres lines by their ink after a re-wrap', () => {
    // Most of these lines end on a word the capture had followed by a space on its line.
    for (const edge of lineEdges(reflowSnapshot(rangeCapture(PROSE, 200, 'right'), 130))) {
      expect(edge.right).toBeCloseTo(130)
    }
    const centred = lineEdges(reflowSnapshot(rangeCapture(PROSE, 200, 'center'), 130))
    expect(centred.length).toBeGreaterThan(2)
    for (const edge of centred) expect(edge.left).toBeCloseTo(130 - edge.right)
  })

  it('wraps by ink, so the space after a line-ending word hangs past the measure', () => {
    // 'alpha' (50) + space (6) + 'beta' (40) is exactly 96; the space after 'beta' is not.
    expect(lines(reflowSnapshot(rangeCapture(['alpha', 'beta', 'gamma'], 200), 96))).toEqual([
      'alphabeta',
      'gamma',
    ])
  })

  it('justifies every line edge to edge but the last, a line before a forced break and a lone word', () => {
    const words = ['alpha', 'beta', 'gamma', 'delta', '\nepsilon', 'zeta', 'longestword', 'eta']
    const reflowed = reflowSnapshot(rangeCapture(words, 200, 'justify'), 130)
    expect(lines(reflowed)).toEqual([
      'alphabeta',
      'gammadelta',
      'epsilonzeta',
      'longestword',
      'eta',
    ])
    const edges = lineEdges(reflowed)
    expectEdges(edges[0]!, 0, 130)
    expectEdges(edges[2]!, 0, 130)
    // The line before the forced break, the word alone on its line and the last line keep
    // their natural spacing on the start edge.
    expectEdges(edges[1]!, 0, 106)
    expectEdges(edges[3]!, 0, 110)
    expectEdges(edges[4]!, 0, 30)
  })

  it('aligns the last line by text-align-last', () => {
    const justifiedLast = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'justify', { alignLast: 'justify' }), 140),
    )
    expect(justifiedLast).toHaveLength(4)
    for (const edge of justifiedLast) expectEdges(edge, 0, 140)
    const centredLast = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'left', { alignLast: 'center' }), 130),
    )
    for (const edge of centredLast.slice(0, -1)) expect(edge.left).toBe(0)
    expectEdges(centredLast.at(-1)!, 45, 85)
  })

  it('aligns RTL lines to the end and the centre, and justifies them from the right', () => {
    const end = lineEdges(reflowSnapshot(rangeCapture(PROSE, 200, 'left', { rtl: true }), 130))
    for (const edge of end) expect(edge.left).toBeCloseTo(0)
    const centred = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'center', { rtl: true }), 130),
    )
    for (const edge of centred) expect(edge.left).toBeCloseTo(130 - edge.right)
    const justified = lineEdges(
      reflowSnapshot(rangeCapture(PROSE, 200, 'justify', { rtl: true }), 130),
    )
    for (const edge of justified.slice(0, -1)) expectEdges(edge, 0, 130)
    // The last line starts on the right.
    expectEdges(justified.at(-1)!, 90, 130)
  })

  it('keeps a shape glued to its words when it justifies a line', () => {
    // 'ab<svg/>cd ef' justified at 100 over 'gh': the shape's first layer and the word after it
    // are soft breaks with no space, so only the space before 'ef' takes the 18 of slack.
    const base = {
      fontSize: 16,
      block: 0,
      clip: [0, 0, 100, 120] as const,
      color: [1, 1, 1, 1] as const,
      z: 0,
      lineBottom: 100,
    }
    const glyphs: GlyphLayout[] = [
      { ...base, glyphKey: 'f\u0000a', originX: 0, advance: 10, breakBefore: 'soft', sequence: 0 },
      { ...base, glyphKey: 'f\u0000b', originX: 10, advance: 10, breakBefore: 'none', sequence: 1 },
      {
        ...base,
        glyphKey: 'svg:0',
        shapeGroup: 0,
        originX: 20,
        advance: 16,
        breakBefore: 'soft',
        sequence: 2,
      },
      { ...base, glyphKey: 'f\u0000c', originX: 36, advance: 10, breakBefore: 'soft', sequence: 3 },
      {
        ...base,
        glyphKey: 'f\u0000d',
        originX: 46,
        advance: 34,
        decorationWidth: 10,
        breakBefore: 'none',
        sequence: 4,
      },
      {
        ...base,
        glyphKey: 'f\u0000e',
        originX: 80,
        advance: 10,
        breakBefore: 'soft',
        gapBefore: SPACE,
        sequence: 5,
      },
      { ...base, glyphKey: 'f\u0000f', originX: 90, advance: 10, breakBefore: 'none', sequence: 6 },
      {
        ...base,
        glyphKey: 'f\u0000g',
        originX: 0,
        lineBottom: 80,
        advance: 10,
        breakBefore: 'soft',
        gapBefore: SPACE,
        sequence: 0,
      },
      {
        ...base,
        glyphKey: 'f\u0000h',
        originX: 10,
        lineBottom: 80,
        advance: 10,
        breakBefore: 'none',
        sequence: 1,
      },
    ]
    const snapshot: DomLayoutSnapshot = {
      width: 100,
      height: 120,
      glyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 100,
          clip: [0, 0, 100, 120],
          textAlign: 'justify',
        },
      ],
      requests: [],
      atlasSignature: 'f',
      lineCount: 2,
    }
    const at = (width: number) => reflowSnapshot(snapshot, width).glyphs.map((g) => g.originX)
    expect(at(100)).toEqual([0, 10, 20, 36, 46, 80, 90, 0, 10])
    // One line at 150: the last, at natural spacing; the measured 0 gaps stay 0.
    expect(at(150)).toEqual([0, 10, 20, 36, 46, 62, 72, 88, 98])
  })

  it.each([
    ['left to right', false, [0, 10, 26, 36, 52, 62], [0, 10, 30, 40, 0, 10]],
    ['right to left', true, [90, 80, 64, 54, 38, 28], [40, 30, 10, 0, 40, 30]],
  ])(
    'justifies a no-break space inside a word, %s, and never breaks there',
    (_, rtl, wide, narrow) => {
      // 'ab cd' over 'ef', justified at 60 with a no-break space between 'b' and 'c': a 6-unit
      // space the line widened to 20. Each glyph is 10 wide.
      const lines = [
        ['a', 'b', 'c', 'd'],
        ['e', 'f'],
      ]
      const x = rtl ? [50, 40, 10, 0, 50, 40] : [0, 10, 40, 50, 0, 10]
      const glyphs: GlyphLayout[] = lines.flat().map((character, index) => {
        const next = x[index + 1]
        const lineEnd = index === 3 || index === 5
        return {
          glyphKey: `f\u0000${character}`,
          fontSize: 16,
          originX: x[index]!,
          lineBottom: index < 4 ? 100 : 80,
          advance: lineEnd ? 10 : next! - x[index]!,
          ...(rtl || index === 1 ? { decorationWidth: 10 } : {}),
          block: 0,
          breakBefore: index === 0 || index === 4 ? 'soft' : 'none',
          ...(index === 2 || index === 4 ? { gapBefore: 6 } : {}),
          clip: [0, 0, 60, 120],
          color: [1, 1, 1, 1],
          sequence: index < 4 ? index : index - 4,
          z: 0,
        }
      })
      const snapshot: DomLayoutSnapshot = {
        width: 60,
        height: 120,
        glyphs,
        rects: [],
        blocks: [
          {
            left: 0,
            firstBaseline: 100,
            linePitch: 20,
            width: 60,
            clip: [0, 0, 60, 120],
            textAlign: 'justify',
            ...(rtl ? { direction: 'rtl' as const } : {}),
          },
        ],
        requests: [],
        atlasSignature: 'f',
        lineCount: 2,
      }
      const at = (width: number) => reflowSnapshot(snapshot, width).glyphs.map((g) => g.originX)
      expect(at(60)).toEqual(x)
      // One last line at 100, at natural spacing; at 50 'ab cd' spreads 4 into its space.
      expect(at(100)).toEqual(wide)
      expect(at(50)).toEqual(narrow)
      expect(reflowSnapshot(snapshot, 30).lineCount).toBe(2)
    },
  )

  it('justifies opt-in CJK breaks, which have no space', () => {
    const glyphs: GlyphLayout[] = Array.from('東京日本語文字漢', (character, index) => {
      const line = Math.floor(index / 6)
      const column = index % 6
      // Six 16-unit characters fill 96 of 100: the first line spreads 4 over its 5 breaks.
      const step = line === 0 ? 16.8 : 16
      return {
        glyphKey: `face\u0000${character}`,
        fontSize: 16,
        originX: column * step,
        lineBottom: 100 - line * 20,
        advance: column < 5 && line === 0 ? step : 16,
        ...(column < 5 && line === 0 ? { decorationWidth: 16 } : {}),
        block: 0,
        breakBefore: 'soft' as const,
        gapBefore: 0,
        clip: [0, 0, 100, 120] as const,
        color: [1, 1, 1, 1] as const,
        sequence: column,
        z: 0,
      }
    })
    const snapshot: DomLayoutSnapshot = {
      width: 100,
      height: 120,
      glyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 100,
          clip: [0, 0, 100, 120],
          textAlign: 'justify',
        },
      ],
      requests: [],
      atlasSignature: 'face',
      lineCount: 2,
    }
    const same = reflowSnapshot(snapshot, 100).glyphs.map((g) => g.originX)
    same.forEach((x, index) => expect(x).toBeCloseTo(glyphs[index]!.originX))
    // Four characters (64) on each line at 70: 6 over 3 breaks; the last line keeps 16.
    const narrow = reflowSnapshot(snapshot, 70).glyphs.map((g) => g.originX)
    expect(narrow.slice(0, 4).map((x) => +x.toFixed(6))).toEqual([0, 18, 36, 54])
    expect(narrow.slice(4).map((x) => +x.toFixed(6))).toEqual([0, 16, 32, 48])
  })

  it('leaves a justified capture without natural spaces at its measured spacing', () => {
    // A capture taken where Canvas cannot measure (jsdom) records no word spaces to widen.
    const plain = capture(['alpha', 'beta', 'gamma'], 200)
    const justified = { ...plain, blocks: [{ ...plain.blocks[0]!, textAlign: 'justify' as const }] }
    expect(reflowSnapshot(justified, 120).glyphs.map((g) => g.originX)).toEqual(
      reflowSnapshot(plain, 120).glyphs.map((g) => g.originX),
    )
  })

  it('reflowSnapshotWithState matches reflowSnapshot across consecutive width changes without mutating input', () => {
    const base = capture(['alpha', 'beta', 'gamma', 'delta'], 200)
    const withMotionAndSnap: DomLayoutSnapshot = {
      ...base,
      snapGrid: [2, 2],
      glyphs: base.glyphs.map((g, i) => ({
        ...g,
        snap: [0.25, -0.25] as const,
        motionOrigin: [g.originX + 5, g.lineBottom + 5, i] as const,
        ...(i === 0 ? { shapeGroup: 1 } : {}),
      })),
    }
    const frozenOrigins = withMotionAndSnap.glyphs.map((g) => g.originX)
    const state = createReflowState(withMotionAndSnap)

    for (const width of [95, 160, 75, 200]) {
      const expected = reflowSnapshot(withMotionAndSnap, width)
      const actual = reflowSnapshotWithState(withMotionAndSnap, width, state)
      expect(actual.width).toBe(expected.width)
      expect(actual.height).toBeCloseTo(expected.height, 9)
      expect(actual.lineCount).toBe(expected.lineCount)
      expect(actual.glyphs.map((g) => g.originX)).toEqual(expected.glyphs.map((g) => g.originX))
      expect(actual.glyphs.map((g) => g.lineBottom)).toEqual(
        expected.glyphs.map((g) => g.lineBottom),
      )
      expect(actual.glyphs.map((g) => g.sequence)).toEqual(expected.glyphs.map((g) => g.sequence))
      expect(actual.glyphs.map((g) => [...g.clip])).toEqual(expected.glyphs.map((g) => [...g.clip]))
      expect(actual.glyphs.map((g) => [...(g.motionOrigin ?? [])])).toEqual(
        expected.glyphs.map((g) => [...(g.motionOrigin ?? [])]),
      )
      expect(actual.glyphs.map((g) => [...(g.snap ?? [])])).toEqual(
        expected.glyphs.map((g) => [...(g.snap ?? [])]),
      )
    }
    expect(withMotionAndSnap.glyphs.map((g) => g.originX)).toEqual(frozenOrigins)
  })

  it('preserves SNAPSHOT_FLAG_NO_DECORATIONS across reflowSnapshot and reflowSnapshotWithState without snapGrid', () => {
    const base = capture(['alpha', 'beta', 'gamma', 'delta'], 120)
    snapshotFlags.set(base, SNAPSHOT_FLAG_NO_DECORATIONS)

    const once = reflowSnapshot(base, 80)
    expect((snapshotFlags.get(once) ?? 0) & SNAPSHOT_FLAG_NO_DECORATIONS).toBe(
      SNAPSHOT_FLAG_NO_DECORATIONS,
    )
    expect(hasDecorations(once)).toBe(false)

    const state = createReflowState(base)
    const stateful = reflowSnapshotWithState(base, 80, state)
    expect((snapshotFlags.get(stateful) ?? 0) & SNAPSHOT_FLAG_NO_DECORATIONS).toBe(
      SNAPSHOT_FLAG_NO_DECORATIONS,
    )
    expect(hasDecorations(stateful)).toBe(false)
    expect(stateful.glyphs.map((g) => g.originX)).toEqual(once.glyphs.map((g) => g.originX))
    expect(stateful.glyphs.map((g) => g.lineBottom)).toEqual(once.glyphs.map((g) => g.lineBottom))
  })

  it('preserves SNAPSHOT_FLAG_UNCLIPPED on unclipped reflow, omits it on clipped reflow, and never sets IMMUTABLE_DOM', () => {
    const unclipped = capture(['alpha', 'beta', 'gamma', 'delta'], 120)
    snapshotFlags.set(
      unclipped,
      SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
    )

    const once = reflowSnapshot(unclipped, 80)
    expect(isUnclippedSnapshot(once)).toBe(true)
    expect(isDomSnapshot(once)).toBe(false)

    const state = createReflowState(unclipped)
    for (const width of [80, 160, 60]) {
      const stateful = reflowSnapshotWithState(unclipped, width, state)
      expect(isUnclippedSnapshot(stateful)).toBe(true)
      expect(isDomSnapshot(stateful)).toBe(false)
    }

    const overflowClipped = capture(['alpha', 'beta', 'gamma'], 120)
    snapshotFlags.set(overflowClipped, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS)
    expect(isUnclippedSnapshot(overflowClipped)).toBe(false)

    const clippedOnce = reflowSnapshot(overflowClipped, 80)
    expect(isUnclippedSnapshot(clippedOnce)).toBe(false)
    expect(isDomSnapshot(clippedOnce)).toBe(false)

    const clippedState = createReflowState(overflowClipped)
    const clippedStateful = reflowSnapshotWithState(overflowClipped, 80, clippedState)
    expect(isUnclippedSnapshot(clippedStateful)).toBe(false)
    expect(isDomSnapshot(clippedStateful)).toBe(false)
  })

  it('matches reflowSnapshot across consecutive reflowSnapshotWithState calls for RTL, justify, snap, shapes, hard breaks, and CJK', () => {
    const rtlJustified = rangeCapture(
      ['alpha', 'beta', '\ngamma', 'delta', 'epsilon'],
      200,
      'justify',
      {
        rtl: true,
        alignLast: 'center',
      },
    )
    const cjkGlyphs: GlyphLayout[] = Array.from('東京日本語', (ch, i) => ({
      glyphKey: `face\u0000${ch}`,
      fontSize: 16,
      originX: i * 16,
      lineBottom: 100,
      advance: 16,
      block: 0,
      breakBefore: 'soft' as const,
      gapBefore: 0,
      clip: [0, 0, 200, 120] as const,
      color: [1, 1, 1, 1] as const,
      sequence: i,
      z: 0,
    }))
    const cjkSnap: DomLayoutSnapshot = {
      width: 200,
      height: 120,
      glyphs: cjkGlyphs,
      rects: [],
      blocks: [
        {
          left: 0,
          firstBaseline: 100,
          linePitch: 20,
          width: 200,
          clip: [0, 0, 200, 120],
          textAlign: 'justify',
        },
      ],
      requests: [],
      atlasSignature: 'face',
      lineCount: 1,
    }
    const baseShape = capture(['ab', 'cd', 'ef'], 120)
    const shapedSnap: DomLayoutSnapshot = {
      ...baseShape,
      snapGrid: [2, 2],
      glyphs: baseShape.glyphs.map((g, i) => ({
        ...g,
        snap: [0.25, -0.25] as const,
        motionOrigin: [g.originX + 2, g.lineBottom + 2, i] as const,
        ...(i === 2 || i === 3 ? { shapeGroup: 0 } : {}),
      })),
    }

    for (const snap of [rtlJustified, cjkSnap, shapedSnap]) {
      const state = createReflowState(snap)
      for (const width of [90, 240, 55, 130, 200]) {
        const expected = reflowSnapshot(snap, width)
        const actual = reflowSnapshotWithState(snap, width, state)
        expect(actual.width).toBe(expected.width)
        expect(actual.height).toBeCloseTo(expected.height, 9)
        expect(actual.lineCount).toBe(expected.lineCount)
        expect(actual.glyphs.map((g) => g.originX)).toEqual(expected.glyphs.map((g) => g.originX))
        expect(actual.glyphs.map((g) => g.lineBottom)).toEqual(
          expected.glyphs.map((g) => g.lineBottom),
        )
        expect(actual.glyphs.map((g) => g.sequence)).toEqual(expected.glyphs.map((g) => g.sequence))
        expect(actual.glyphs.map((g) => [...g.clip])).toEqual(
          expected.glyphs.map((g) => [...g.clip]),
        )
        expect(actual.glyphs.map((g) => [...(g.motionOrigin ?? [])])).toEqual(
          expected.glyphs.map((g) => [...(g.motionOrigin ?? [])]),
        )
        expect(actual.glyphs.map((g) => [...(g.snap ?? [])])).toEqual(
          expected.glyphs.map((g) => [...(g.snap ?? [])]),
        )
      }
    }
  })

  it('reflowDirectToRects matches reflowSnapshot + updateGlyphGeometry bit-for-bit across alignments and widths', () => {
    const atlas = letterAtlas()
    for (const align of ['left', 'center', 'right', 'justify'] as const) {
      const base = capture(['ab', 'cde', 'fg', '\nhi', 'jklm', 'no'], 160)
      let depthReads = 0
      const glyphs: GlyphLayout[] = base.glyphs.map((g) => ({
        ...g,
        glyphKey: `face\u0000${g.glyphKey.slice(-1)}`,
        get z() {
          depthReads++
          return 1.5
        },
      }))
      const snap: DomLayoutSnapshot = {
        ...base,
        glyphs,
        blocks: [
          {
            ...base.blocks[0]!,
            textAlign: align,
            ...(align === 'justify' ? { textAlignLast: 'left' as const } : {}),
          },
        ],
      }
      snapshotFlags.set(
        snap,
        SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
      )

      const refGeom = createGlyphGeometry(snap, atlas, 6, undefined, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }).geometry
      const dirGeom = createGlyphGeometry(snap, atlas, 6, undefined, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }).geometry

      const runs = ensureReflowRuns(snap, createReflowState(snap))
      // Include exact soft-break thresholds (20 + 6 + 30), fractional widths on either
      // side, and ample space around a forced break. Only the container bounds may change
      // between two widths that preserve all left-aligned breaks.
      for (const width of [70, 71, 55.999, 56, 56.001, 57, 82, 220, 219, 45, 160]) {
        if (width === 57) {
          const rect = dirGeom.getAttribute('sdfRect')
          rect.setX(0, -9999)
          rect.needsUpdate = true
        }
        const reflowed = reflowSnapshot(snap, width)
        const expectedMaxSeq = updateGlyphGeometry(refGeom, reflowed, atlas, 6)
        expect(expectedMaxSeq).not.toBeNull()

        depthReads = 0
        const direct = reflowGlyphGeometryDirect(dirGeom, snap, atlas, width, 6, runs)
        expect(direct).not.toBeNull()
        if (width !== 70) expect(depthReads).toBe(0)

        expect(direct!.width).toBe(reflowed.width)
        expect(direct!.height).toBeCloseTo(reflowed.height, 12)
        expect(direct!.lines).toBe(reflowed.lineCount)
        expect(direct!.maxSequence).toBe(expectedMaxSeq)
        expect((dirGeom as unknown as Record<symbol, unknown>)[UNIFORM_DEPTH]).toBe(
          (refGeom as unknown as Record<symbol, unknown>)[UNIFORM_DEPTH],
        )
        expect(Array.from(dirGeom.getAttribute('sdfRect').array)).toEqual(
          Array.from(refGeom.getAttribute('sdfRect').array),
        )
        expect(dirGeom.boundingBox?.min.toArray()).toEqual(refGeom.boundingBox?.min.toArray())
        expect(dirGeom.boundingBox?.max.toArray()).toEqual(refGeom.boundingBox?.max.toArray())
        expect(dirGeom.boundingSphere?.center.toArray()).toEqual(
          refGeom.boundingSphere?.center.toArray(),
        )
        expect(dirGeom.boundingSphere?.radius).toBe(refGeom.boundingSphere?.radius)
      }
    }
  })
})

/**
 * The same capture in world units, `pixelsPerUnit` pixels each, with the layout scale a capture
 * records. Chrome lays out in CSS pixels, or in device pixels (`layoutScale` to a CSS one).
 */
function inUnits(
  snapshot: DomLayoutSnapshot,
  pixelsPerUnit: number,
  layoutScale = 1,
): DomLayoutSnapshot {
  const unit = 1 / pixelsPerUnit
  const box = ([a, b, c, d]: GlyphLayout['clip']) =>
    [a * unit, b * unit, c * unit, d * unit] as const
  const scaled = {
    ...snapshot,
    width: snapshot.width * unit,
    height: snapshot.height * unit,
    glyphs: snapshot.glyphs.map((glyph) => ({
      ...glyph,
      fontSize: glyph.fontSize * unit,
      originX: glyph.originX * unit,
      lineBottom: glyph.lineBottom * unit,
      advance: glyph.advance * unit,
      clip: box(glyph.clip),
      ...(glyph.gapBefore === undefined ? {} : { gapBefore: glyph.gapBefore * unit }),
      ...(glyph.decorationWidth === undefined
        ? {}
        : { decorationWidth: glyph.decorationWidth * unit }),
    })),
    blocks: snapshot.blocks.map((block) => ({
      ...block,
      left: block.left * unit,
      firstBaseline: block.firstBaseline * unit,
      linePitch: block.linePitch * unit,
      width: block.width * unit,
      clip: box(block.clip),
    })),
    layoutScale: pixelsPerUnit * layoutScale,
  }
  return scaled
}

describe('reflowSnapshot line width', () => {
  // Chrome cuts a width to 1/64 of a layout pixel, and a line may be one more 64th wide.
  const widestLine = (width: number, layoutScale: number) =>
    (Math.floor(width * 64 * layoutScale) + 1) / 64 / layoutScale
  const SCALES = [
    [1, 1],
    [10, 1],
    [3, 1],
    [1, 2],
    [10, 1.5],
  ] as const

  it.each([
    ['left', false],
    ['center', false],
    ['right', false],
    ['justify', false],
    ['left', true],
    ['center', true],
    ['right', true],
    ['justify', true],
  ] as const)('breaks %s-aligned lines (rtl: %s) where Chrome does at any scale', (align, rtl) => {
    const natural = rangeCapture(PROSE, 200, align, { rtl })
    for (const [pixelsPerUnit, layoutScale] of SCALES) {
      const captured = inUnits(natural, pixelsPerUnit, layoutScale)
      const state = createReflowState(captured)
      // Lines of these widths fit: 'alpha beta', 'gamma delta', 'epsilon zeta', three words.
      for (const fits of [96, 106, 116, 152]) {
        for (const missing of [0, 0.004, 0.01, 0.02, 0.5]) {
          const width = fits - missing
          const limit = widestLine(width, layoutScale)
          const truth = rangeCapture(PROSE, width, align, { rtl, limit })
          const at = `${width} px, ${pixelsPerUnit} px per unit, layout at ${layoutScale}`
          for (const reflowed of [
            reflowSnapshot(captured, width / pixelsPerUnit),
            reflowSnapshotWithState(captured, width / pixelsPerUnit, state),
          ]) {
            expect(lines(reflowed), at).toEqual(lines(truth))
            expect(reflowed.lineCount, at).toBe(truth.lineCount)
            for (const [index, glyph] of truth.glyphs.entries()) {
              const placed = reflowed.glyphs[index]!.originX * pixelsPerUnit
              expect(Math.abs(placed - glyph.originX), at).toBeLessThan(0.016)
            }
          }
        }
      }
    }
  })

  it('aligns, justifies and clips by the width itself', () => {
    // 'gamma delta' is 106 wide: 0.01 too much, and still one line.
    const width = 105.99
    for (const [align, left, right] of [
      ['right', 9.99, width],
      ['center', 4.995, 100.995],
      ['justify', 0, width],
    ] as const) {
      const reflowed = reflowSnapshot(inUnits(rangeCapture(PROSE, 200, align), 1), width)
      expect(lines(reflowed).slice(0, 2)).toEqual(['alphabeta', 'gammadelta'])
      const [first, second] = lineEdges(reflowed)
      expectEdges(first!, left, right)
      expectEdges(second!, 0, 106)
      expect(reflowed.glyphs[0]!.clip[2]).toBeCloseTo(width, 9)
    }
  })

  it.each([
    ['one left-aligned block', 'left'],
    ['a right-aligned one', 'right'],
  ] as const)('breaks the drawn lines alike, retained between widths: %s', (_, align) => {
    const atlas = letterAtlas()
    const bare = { omitUnclipped: true, omitZeroMeta: true }
    for (const [pixelsPerUnit, layoutScale] of SCALES) {
      const captured = inUnits(rangeCapture(PROSE, 200, align), pixelsPerUnit, layoutScale)
      snapshotFlags.set(
        captured,
        SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
      )
      const drawn = createGlyphGeometry(captured, atlas, 6, undefined, bare).geometry
      const expected = createGlyphGeometry(captured, atlas, 6, undefined, bare).geometry
      const runs = ensureReflowRuns(captured, createReflowState(captured))
      // Down past two limits and up again. 'alpha beta' is 96 wide: from 95.996 to 95.98, only the
      // limit says whether it still fits.
      for (const width of [96, 95.996, 95.99, 95.98, 95.99, 95.996, 96.5, 152, 151.99, 151.98]) {
        const direct = reflowGlyphGeometryDirect(
          drawn,
          captured,
          atlas,
          width / pixelsPerUnit,
          6,
          runs,
        )
        const limit = widestLine(width, layoutScale)
        expect(direct!.lines).toBe(rangeCapture(PROSE, width, align, { limit }).lineCount)
        const reflowed = reflowSnapshot(captured, width / pixelsPerUnit)
        expect(updateGlyphGeometry(expected, reflowed, atlas, 6)).toBe(direct!.maxSequence)
        expect(Array.from(drawn.getAttribute('sdfRect').array)).toEqual(
          Array.from(expected.getAttribute('sdfRect').array),
        )
      }
    }
  })

  it('leaves columns of vertical text alone', () => {
    const base = rangeCapture(PROSE, 200)
    const columns: DomLayoutSnapshot = {
      ...base,
      blocks: [{ ...base.blocks[0]!, linePitch: 0, vertical: true }],
    }
    const captured = inUnits(columns, 1)
    for (const width of [96, 95.99, 30]) {
      expect(reflowSnapshot(captured, width).glyphs).toEqual(captured.glyphs)
    }
  })

  it('finds the layout scale of a snapped capture in its grid, and fits exactly without one', () => {
    const { layoutScale: _, ...unknown } = inUnits(
      rangeCapture(PROSE, 200),
      10,
    ) as DomLayoutSnapshot & {
      layoutScale: number
    }
    const firstLine = (snapshot: DomLayoutSnapshot, width: number) =>
      lines(reflowSnapshot(snapshot, width / 10))[0]
    // Two device pixels to a CSS one, ten CSS pixels to a unit.
    const snapped: DomLayoutSnapshot = { ...unknown, snapGrid: [80, 20] }
    expect(firstLine(snapped, 95.995)).toBe('alphabeta')
    expect(firstLine(snapped, 95.99)).toBe('alpha')
    expect(firstLine(unknown, 96.001)).toBe('alphabeta')
    expect(firstLine(unknown, 95.995)).toBe('alpha')
  })
})
