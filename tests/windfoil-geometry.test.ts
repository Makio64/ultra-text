import type { InstancedBufferAttribute } from 'three/webgpu'
import { describe, expect, it } from 'vitest'

import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  markUnclippedSnapshot,
  snapshotFlags,
} from '../src/dom/markup.js'
import { UNIFORM_DEPTH } from '../src/text/geometryUtils.js'
import {
  UNIFORM_EM,
  analyticGeometryFits,
  createAnalyticGeometry,
  createWindfoilGlyphGeometry,
  reflowWindfoilGlyphGeometry,
  updateAnalyticGeometry,
  updateWindfoilGlyphGeometry,
} from '../src/windfoil/geometry.js'
import { updateIncrementalAnalyticGeometry } from '../src/windfoil/mixed.js'
import type { WindfoilGlyphHeader } from '../src/windfoil/preprocess.js'
import type { DomLayoutSnapshot, GlyphLayout } from '../src/types.js'

const primaryHeader: WindfoilGlyphHeader = {
  rowBase: 7,
  bandCount: 3,
  bandH: 300,
  invH: 1 / 300,
  unitsPerEm: 1_000,
  ascent: 800,
  descent: -200,
  bbox: [-50, -200, 650, 700],
  monotonePieceCount: 12,
}

const alternateHeader: WindfoilGlyphHeader = {
  rowBase: 22,
  bandCount: 2,
  bandH: 500,
  invH: 1 / 500,
  unitsPerEm: 2_000,
  ascent: 1_500,
  descent: -500,
  bbox: [100, -400, 1_100, 1_400],
  monotonePieceCount: 4,
}

const firstGlyph: GlyphLayout = {
  glyphKey: 'face\u0000A',
  fontSize: 50,
  originX: 20,
  lineBottom: 10,
  advance: 40,
  block: 0,
  breakBefore: 'none',
  clip: [0, 0, 200, 100],
  color: [1, 0.5, 0, 0.75],
  sequence: 4,
  z: 2,
}

const snapshot: DomLayoutSnapshot = {
  width: 200,
  height: 100,
  glyphs: [
    firstGlyph,
    {
      ...firstGlyph,
      glyphKey: 'missing',
      originX: 60,
      sequence: 99,
    },
    {
      ...firstGlyph,
      glyphKey: 'face\u0000B',
      fontSize: 100,
      originX: 80,
      lineBottom: 25,
      clip: [5, 6, 190, 90],
      color: [0.25, 1, 0, 1],
      sequence: 6,
      z: 3,
    },
  ],
  rects: [],
  blocks: [{ left: 0, firstBaseline: 20, linePitch: 20, width: 200, clip: [0, 0, 200, 100] }],
  requests: [],
  atlasSignature: 'face',
  lineCount: 1,
}

const glyphs = new Map<string, WindfoilGlyphHeader>([
  ['face\u0000A', primaryHeader],
  ['face\u0000B', alternateHeader],
])

describe('Windfoil instanced geometry', () => {
  it('checks and uploads only disjoint spans when incremental analytic edits keep their counts', () => {
    const rows = Array.from({ length: 400 }, (_, i) => (i % 2 ? firstGlyph : snapshot.glyphs[2]!))
    const base = { ...snapshot, glyphs: rows }
    const { geometry } = createWindfoilGlyphGeometry(base, glyphs, 0)
    const patch = {
      dirtyStart: 0,
      dirtyOldEnd: 400,
      dirtyNewEnd: 400,
      dirtyRanges: [0, 1, 399, 400],
      prevCount: 400,
      newCount: 400,
      maxSequence: 6,
      minZ: 2,
      maxZ: 3,
      constZ: null,
      needsRequestRebuild: false,
    }
    const tracked = new Map(glyphs)
    let reads = 0
    tracked.get = (key: string) => {
      reads++
      return glyphs.get(key)
    }
    const edit = rows.slice()
    for (const i of [0, 399]) edit[i] = { ...rows[i]!, originX: 45 }
    const next = { ...base, glyphs: edit }
    expect(updateIncrementalAnalyticGeometry(geometry, base, next, tracked, 0, false, patch)).toBe(
      6,
    )
    expect(reads).toBeLessThanOrEqual(4)
    const ranges = [
      { start: 0, count: 4 },
      { start: 1596, count: 4 },
    ]
    expect((geometry.getAttribute('sdfRect') as InstancedBufferAttribute).updateRanges).toEqual(
      ranges,
    )
    const paint = edit.slice()
    for (const i of [0, 399]) paint[i] = { ...edit[i]!, color: [1, 1, 1, 1] }
    const painted = { ...next, glyphs: paint }
    expect(
      updateIncrementalAnalyticGeometry(geometry, next, painted, tracked, 0, false, {
        ...patch,
        colorOnly: true,
      }),
    ).toBe(6)
    expect((geometry.getAttribute('sdfColor') as InstancedBufferAttribute).updateRanges).toEqual(
      ranges,
    )
    const fresh = createWindfoilGlyphGeometry(painted, glyphs, 0)
    for (const k of Object.keys(geometry.attributes))
      expect(geometry.getAttribute(k).array).toEqual(fresh.geometry.getAttribute(k).array)
    fresh.geometry.dispose()
    geometry.dispose()
  })

  it('maps OpenType y-up bounds onto DOM-local quads and packs analytic headers', () => {
    const { geometry, maxSequence } = createWindfoilGlyphGeometry(snapshot, glyphs, 24)

    expect(geometry.instanceCount).toBe(2)
    expect(maxSequence).toBe(6)
    expect([...geometry.getAttribute('position').array]).toEqual([
      0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
    ])
    expect([...geometry.index!.array]).toEqual([0, 1, 2, 0, 2, 3])

    // A: scale=.05, baseline=10-(-200*.05)=20.
    // B: scale=.05, baseline=25-(-500*.05)=50.
    expect([...geometry.getAttribute('sdfRect').array]).toEqual([
      17.5, 10, 52.5, 55, 85, 30, 135, 120,
    ])
    expect([...geometry.getAttribute('windfoilBounds').array]).toEqual([
      -50, -200, 650, 700, 100, -400, 1100, 1400,
    ])
    expect([...geometry.getAttribute('windfoilBand').array]).toEqual([
      7,
      3,
      300,
      Math.fround(1 / 300),
      22,
      2,
      500,
      Math.fround(1 / 500),
    ])
    expect([...geometry.getAttribute('sdfClip').array]).toEqual([0, 0, 200, 100, 5, 6, 190, 90])
    expect(geometry.getAttribute('sdfMeta').itemSize).toBe(2)
    expect([...geometry.getAttribute('sdfMeta').array]).toEqual([4, 2, 6, 3])
    expect(geometry.getAttribute('sdfMeta').array.byteLength).toBe(geometry.instanceCount * 8)
    const color = geometry.getAttribute('sdfColor')
    expect(color.normalized).toBe(true)
    expect([...color.array]).toEqual([255, 128, 0, 191, 64, 255, 0, 255])
    expect(geometry.boundingBox?.min.toArray()).toEqual([-24, -24, -24])
    expect(geometry.boundingBox?.max.toArray()).toEqual([224, 124, 27])
    geometry.dispose()
  })

  it('updates every per-instance attribute in place when glyph order and colour change', () => {
    const { geometry } = createWindfoilGlyphGeometry(snapshot, glyphs, 24)
    const boundsAttribute = geometry.getAttribute('windfoilBounds')
    const bandAttribute = geometry.getAttribute('windfoilBand')
    const colorAttribute = geometry.getAttribute('sdfColor')
    const attributes = [
      geometry.getAttribute('sdfRect'),
      geometry.getAttribute('sdfClip'),
      colorAttribute,
      geometry.getAttribute('sdfMeta'),
      boundsAttribute,
      bandAttribute,
    ] as InstancedBufferAttribute[]
    const versions = attributes.map((attribute) => attribute.version)

    const moved: DomLayoutSnapshot = {
      ...snapshot,
      width: 300,
      height: 180,
      glyphs: [...snapshot.glyphs].reverse().map((glyph, index) => ({
        ...glyph,
        originX: glyph.originX + 10,
        lineBottom: glyph.lineBottom + 20,
        color: index === 0 ? ([0, 0.25, 1, 0.5] as const) : ([0.75, 0, 0.5, 1] as const),
        sequence: index,
        z: glyph.z + 5,
      })),
    }

    expect(updateWindfoilGlyphGeometry(geometry, moved, glyphs, 12)).toBe(2)
    const fresh = createWindfoilGlyphGeometry(moved, glyphs, 12)
    for (const name of [
      'sdfRect',
      'sdfClip',
      'sdfColor',
      'sdfMeta',
      'windfoilBounds',
      'windfoilBand',
    ]) {
      expect([...geometry.getAttribute(name).array]).toEqual([
        ...fresh.geometry.getAttribute(name).array,
      ])
    }
    expect(attributes.map((attribute) => attribute.version)).toEqual(
      versions.map((version) => version + 1),
    )
    expect(geometry.getAttribute('windfoilBounds')).toBe(boundsAttribute)
    expect(geometry.getAttribute('windfoilBand')).toBe(bandAttribute)
    expect(geometry.getAttribute('sdfColor')).toBe(colorAttribute)
    expect(geometry.boundingBox?.max.toArray()).toEqual([312, 192, 20])

    fresh.geometry.dispose()
    geometry.dispose()
  })

  it('returns null when headers are absent or the retained shape is incompatible', () => {
    const { geometry } = createWindfoilGlyphGeometry(snapshot, glyphs, 24)
    const fewer = new Map(glyphs)
    fewer.delete('face\u0000B')
    expect(updateWindfoilGlyphGeometry(geometry, snapshot, fewer, 24)).toBeNull()

    const missingAttribute = createWindfoilGlyphGeometry(snapshot, glyphs, 24).geometry
    missingAttribute.deleteAttribute('windfoilBand')
    expect(updateWindfoilGlyphGeometry(missingAttribute, snapshot, glyphs, 24)).toBeNull()
    missingAttribute.dispose()
    geometry.dispose()
  })

  it('omits blank glyph quads while preserving later instance order', () => {
    const blank: WindfoilGlyphHeader = {
      ...primaryHeader,
      bbox: [0, 0, 0, 0],
      monotonePieceCount: 0,
    }
    const withBlank = new Map(glyphs).set('face\u0000A', blank)
    const { geometry, maxSequence } = createWindfoilGlyphGeometry(snapshot, withBlank, 0)

    expect(geometry.instanceCount).toBe(1)
    expect(maxSequence).toBe(6)
    expect([...geometry.getAttribute('sdfMeta').array]).toEqual([6, 3])
    geometry.dispose()
  })

  it.each([false, true])('reflows single-layer geometry with glyph em %s', (glyphEm) => {
    const withEm = (layout: DomLayoutSnapshot): DomLayoutSnapshot =>
      glyphEm
        ? {
            ...layout,
            sizeSwitched: true,
            glyphs: layout.glyphs.map((glyph) => ({ ...glyph, switchEm: -glyph.fontSize })),
          }
        : layout
    const { geometry } = createWindfoilGlyphGeometry(withEm(snapshot), glyphs, 12)
    const backend = {
      layered: false,
      glyphs,
      updateGeometry: () => {
        throw new Error('unexpected content rebuild')
      },
    }
    for (const width of [50, 89, 220]) {
      const moved: DomLayoutSnapshot = {
        ...snapshot,
        width,
        glyphs: snapshot.glyphs.map((glyph, index) => ({
          ...glyph,
          originX: (glyph.originX + index) % width,
          lineBottom: glyph.lineBottom + width / 7,
          clip: [0, 0, width, 100],
          sequence: width % (index + 1),
        })),
      }
      const fresh = createWindfoilGlyphGeometry(withEm(moved), glyphs, 12)
      expect(reflowWindfoilGlyphGeometry(geometry, moved, backend, 12, glyphEm)).toBe(
        fresh.maxSequence,
      )
      for (const name of Object.keys(fresh.geometry.attributes)) {
        expect(geometry.getAttribute(name).array).toEqual(fresh.geometry.getAttribute(name).array)
      }
      expect(geometry.boundingBox).toEqual(fresh.geometry.boundingBox)
      expect(geometry.boundingSphere).toEqual(fresh.geometry.boundingSphere)
      for (const name of ['sdfColor', 'windfoilBand', 'windfoilBounds']) {
        expect((geometry.getAttribute(name) as InstancedBufferAttribute).version).toBe(0)
      }
      fresh.geometry.dispose()
    }
    geometry.dispose()
  })

  it('keeps the first of two edits made before a draw', () => {
    const glyph = snapshot.glyphs[0]!
    const base = { ...snapshot, glyphs: [glyph, glyph, glyph] }
    const first = { ...base, glyphs: [{ ...glyph, originX: 50 }, glyph, glyph] }
    const last = { ...base, glyphs: [first.glyphs[0]!, glyph, { ...glyph, originX: 90 }] }
    const { geometry } = createWindfoilGlyphGeometry(base, glyphs, 0)
    const rect = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
    expect(updateWindfoilGlyphGeometry(geometry, first, glyphs, 0)).not.toBeNull()
    expect(rect.updateRanges).toEqual([{ start: 0, count: 4 }])
    expect(updateWindfoilGlyphGeometry(geometry, last, glyphs, 0)).not.toBeNull()
    expect(rect.updateRanges).toEqual([{ start: 0, count: 12 }])
    geometry.dispose()
  })

  it('keeps unrounded shared motion centers and explicit origins across layered updates', () => {
    const header: WindfoilGlyphHeader = {
      ...primaryHeader,
      layers: [
        {
          ...primaryHeader,
          paintKind: 0,
          rgba: [0, 0, 0, 1],
          paint: { type: 'foreground' },
          paintLabel: 'foreground',
        },
        {
          ...primaryHeader,
          bbox: [-17.3, -91.7, 511.1, 399.3],
          paintKind: 1,
          rgba: [1, 0.25, 0, 0.5],
          paint: { type: 'solid', color: [1, 0.25, 0, 0.5] },
          paintLabel: 'solid',
        },
      ],
    }
    const glyph = {
      ...firstGlyph,
      originX: 123456.789,
      lineBottom: -17.125,
      fontSize: 13.7,
      baselineOffset: 0.37,
    }
    const input = { ...snapshot, glyphs: [glyph] }
    const headers = new Map([[glyph.glyphKey, header]])
    const { geometry } = createWindfoilGlyphGeometry(
      input,
      headers,
      0,
      true,
      new Float32Array([19]),
    )
    const scale = glyph.fontSize / header.unitsPerEm
    const center = [
      Math.fround(
        (glyph.originX + header.bbox[0] * scale + (glyph.originX + header.bbox[2] * scale)) / 2,
      ),
      Math.fround(
        (glyph.lineBottom +
          glyph.baselineOffset +
          header.bbox[1] * scale +
          (glyph.lineBottom + glyph.baselineOffset + header.bbox[3] * scale)) /
          2,
      ),
    ]
    expect([...geometry.getAttribute('windfoilLayer').array]).toEqual([
      ...center,
      19,
      0,
      ...center,
      19,
      1,
    ])
    const moved = { ...input, glyphs: [{ ...glyph, motionOrigin: [2.1, -3.2, 7] as const }] }
    expect(updateWindfoilGlyphGeometry(geometry, moved, headers, 0, new Float32Array([23]))).toBe(4)
    expect([...geometry.getAttribute('windfoilLayer').array]).toEqual([
      Math.fround(2.1),
      Math.fround(-3.2),
      23,
      0,
      Math.fround(2.1),
      Math.fround(-3.2),
      23,
      1,
    ])
    geometry.dispose()
  })

  it('skips unchanged DOM glyph pointers in updateWindfoilGlyphGeometry and resets on non-DOM updates', () => {
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [firstGlyph, snapshot.glyphs[2]!],
    }
    snapshotFlags.set(base, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    const { geometry } = createWindfoilGlyphGeometry(base, glyphs, 0)
    const rectAttr = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
    expect(updateWindfoilGlyphGeometry(geometry, base, glyphs, 0)).toBe(6)
    expect(rectAttr.version).toBe(0)

    const nextDom: DomLayoutSnapshot = {
      ...base,
      glyphs: [base.glyphs[0]!, { ...base.glyphs[1]!, originX: 120 }],
    }
    snapshotFlags.set(nextDom, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    expect(updateWindfoilGlyphGeometry(geometry, nextDom, glyphs, 0)).toBe(6)
    expect(rectAttr.version).toBe(1)
    expect(rectAttr.updateRanges).toEqual([{ start: 4, count: 4 }])

    const manual: DomLayoutSnapshot = {
      ...nextDom,
      glyphs: [{ ...base.glyphs[0]!, originX: 60 }, nextDom.glyphs[1]!],
    }
    expect(updateWindfoilGlyphGeometry(geometry, manual, glyphs, 0)).toBe(6)
    expect(rectAttr.array[0]).toBeCloseTo(60 + primaryHeader.bbox[0] * 0.05, 4)

    expect(updateWindfoilGlyphGeometry(geometry, nextDom, glyphs, 0)).toBe(6)
    expect(rectAttr.array[0]).toBeCloseTo(firstGlyph.originX + primaryHeader.bbox[0] * 0.05, 4)
    geometry.dispose()
  })

  it('omits sdfClip when omitUnclipped is true for unclipped layouts and guards clipped updates', () => {
    const unclippedLayout: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...firstGlyph, originX: 20, lineBottom: 40, clip: [0, 0, 400, 300] },
        { ...snapshot.glyphs[2]!, originX: 120, lineBottom: 40, clip: [0, 0, 400, 300] },
      ],
    }
    const { geometry } = createAnalyticGeometry(
      unclippedLayout,
      glyphs,
      0,
      false,
      undefined,
      false,
      {
        omitUnclipped: true,
      },
    )
    expect(geometry.hasAttribute('sdfClip')).toBe(false)

    const movedUnclipped: DomLayoutSnapshot = {
      ...unclippedLayout,
      glyphs: unclippedLayout.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 10 })),
    }
    expect(
      updateAnalyticGeometry(geometry, movedUnclipped, glyphs, 0, undefined, false, false, {
        omitUnclipped: true,
      }),
    ).toBe(6)
    expect(geometry.hasAttribute('sdfClip')).toBe(false)

    const clippedLayout: DomLayoutSnapshot = {
      ...unclippedLayout,
      glyphs: [
        unclippedLayout.glyphs[0]!,
        { ...unclippedLayout.glyphs[1]!, clip: [0, 0, 110, 300] },
      ],
    }
    expect(
      updateAnalyticGeometry(geometry, clippedLayout, glyphs, 0, undefined, false, false, {
        omitUnclipped: true,
      }),
    ).toBeNull()

    const withClip = createAnalyticGeometry(clippedLayout, glyphs, 0, false, undefined, false, {
      omitUnclipped: true,
    })
    expect(withClip.geometry.hasAttribute('sdfClip')).toBe(true)
    withClip.geometry.dispose()
    geometry.dispose()
  })

  it('trusts markUnclippedSnapshot even with bbox overhang and omits sdfMeta for uniform depth and em', () => {
    const overhangDom: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...firstGlyph, originX: 2, lineBottom: 1, z: 1, fontSize: 50, clip: [0, 0, 200, 100] },
        {
          ...snapshot.glyphs[2]!,
          originX: 80,
          lineBottom: 5,
          z: 1,
          fontSize: 50,
          clip: [0, 0, 200, 100],
        },
      ],
    }
    markUnclippedSnapshot(overhangDom)
    const built = createAnalyticGeometry(overhangDom, glyphs, 0, false, undefined, true, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(built.geometry.hasAttribute('sdfClip')).toBe(false)
    expect(built.geometry.hasAttribute('sdfMeta')).toBe(false)
    expect((built.geometry as unknown as Record<symbol, number>)[UNIFORM_DEPTH]).toBe(1)
    expect((built.geometry as unknown as Record<symbol, number>)[UNIFORM_EM]).toBe(-50)

    const movedUniform: DomLayoutSnapshot = {
      ...overhangDom,
      glyphs: overhangDom.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 5, z: 3 })),
    }
    markUnclippedSnapshot(movedUniform)
    expect(
      updateAnalyticGeometry(built.geometry, movedUniform, glyphs, 0, undefined, false, true, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }),
    ).toBe(6)
    expect((built.geometry as unknown as Record<symbol, number>)[UNIFORM_DEPTH]).toBe(3)

    // Reflow keeps omitted sdfClip/sdfMeta when uniform constraints still hold.
    const backend = {
      layered: false,
      glyphs,
      updateGeometry: () => {
        throw new Error('unexpected full update during reflow')
      },
    }
    expect(reflowWindfoilGlyphGeometry(built.geometry, movedUniform, backend, 0, true)).toBe(6)

    // Mixed depth or mixed em returns null when sdfMeta is omitted and rebuilds with sdfMeta.
    const mixedDepth: DomLayoutSnapshot = {
      ...movedUniform,
      glyphs: [movedUniform.glyphs[0]!, { ...movedUniform.glyphs[1]!, z: 5 }],
    }
    expect(
      updateAnalyticGeometry(built.geometry, mixedDepth, glyphs, 0, undefined, false, true, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }),
    ).toBeNull()
    const mixedBuilt = createAnalyticGeometry(mixedDepth, glyphs, 0, false, undefined, true, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(mixedBuilt.geometry.hasAttribute('sdfMeta')).toBe(true)
    expect(mixedBuilt.geometry.getAttribute('sdfMeta').itemSize).toBe(3)

    const mixedEm: DomLayoutSnapshot = {
      ...movedUniform,
      glyphs: [movedUniform.glyphs[0]!, { ...movedUniform.glyphs[1]!, fontSize: 100 }],
    }
    expect(
      updateAnalyticGeometry(built.geometry, mixedEm, glyphs, 0, undefined, false, true, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }),
    ).toBeNull()

    mixedBuilt.geometry.dispose()
    built.geometry.dispose()
  })

  it('reuses non-layered buffers within the 25% shrink window and reallocates beyond it or on layered geometry', () => {
    const baseGlyphs = Array.from({ length: 8 }, (_, index) => ({
      ...firstGlyph,
      originX: 10 + index * 20,
      sequence: index,
    }))
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: baseGlyphs,
      requests: [{ key: firstGlyph.glyphKey, character: 'A', font: snapshot.blocks[0] as never }],
    }
    snapshotFlags.set(base, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS)

    const { geometry } = createAnalyticGeometry(base, glyphs, 0, false, undefined, false)
    const rectAttr = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
    expect(geometry.instanceCount).toBe(8)
    expect(rectAttr.count).toBe(8)

    // Shrink by 25% (8 -> 6, minCount = 6): reuses buffers in place and updates instanceCount.
    const shrunk6: DomLayoutSnapshot = { ...base, glyphs: baseGlyphs.slice(0, 6) }
    snapshotFlags.set(shrunk6, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS)
    expect(analyticGeometryFits(geometry, shrunk6, glyphs, false)).toBe(true)
    expect(updateAnalyticGeometry(geometry, shrunk6, glyphs, 0, undefined, false, false)).toBe(5)
    expect(geometry.instanceCount).toBe(6)
    expect(geometry.getAttribute('sdfRect')).toBe(rectAttr)
    expect(rectAttr.count).toBe(8)

    // Reflow on shrunk geometry hits O(1) reflow fit and keeps instanceCount at 6.
    const reflowed6: DomLayoutSnapshot = {
      ...shrunk6,
      width: 150,
      glyphs: shrunk6.glyphs.map((glyph, index) => ({ ...glyph, originX: 5 + index * 18 })),
    }
    snapshotFlags.set(reflowed6, SNAPSHOT_FLAG_NO_DECORATIONS)
    const backend = {
      layered: false,
      glyphs,
      updateGeometry: () => {
        throw new Error('unexpected full update during reflow')
      },
    }
    expect(reflowWindfoilGlyphGeometry(geometry, reflowed6, backend, 0, false)).toBe(5)
    expect(geometry.instanceCount).toBe(6)

    // Grow back within capacity (6 -> 8): reuses buffers and restores instanceCount.
    expect(analyticGeometryFits(geometry, base, glyphs, false)).toBe(true)
    expect(updateAnalyticGeometry(geometry, base, glyphs, 0, undefined, false, false)).toBe(7)
    expect(geometry.instanceCount).toBe(8)
    expect(geometry.getAttribute('sdfRect')).toBe(rectAttr)

    // Grow past capacity (8 -> 9) and shrink >25% (8 -> 5): must reject and reallocate.
    const grown9: DomLayoutSnapshot = { ...base, glyphs: [...baseGlyphs, firstGlyph] }
    const shrunk5: DomLayoutSnapshot = { ...base, glyphs: baseGlyphs.slice(0, 5) }
    expect(analyticGeometryFits(geometry, grown9, glyphs, false)).toBe(false)
    expect(updateAnalyticGeometry(geometry, grown9, glyphs, 0, undefined, false, false)).toBeNull()
    expect(analyticGeometryFits(geometry, shrunk5, glyphs, false)).toBe(false)
    expect(updateAnalyticGeometry(geometry, shrunk5, glyphs, 0, undefined, false, false)).toBeNull()

    // Layered geometries never shrink in place.
    const layeredBuilt = createAnalyticGeometry(base, glyphs, 0, true, undefined, false)
    expect(analyticGeometryFits(layeredBuilt.geometry, shrunk6, glyphs, false)).toBe(false)
    expect(
      updateAnalyticGeometry(layeredBuilt.geometry, shrunk6, glyphs, 0, undefined, false, false),
    ).toBeNull()

    layeredBuilt.geometry.dispose()
    geometry.dispose()
  })

  it('skips redundant header lookups in uniformMeta when fontEm is true and detects mixed em after repeated keys', () => {
    const repeatedSame: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...firstGlyph, z: 1, fontSize: 50, clip: [0, 0, 200, 100] },
        { ...firstGlyph, originX: 60, z: 1, fontSize: 50, clip: [0, 0, 200, 100] },
        {
          ...firstGlyph,
          glyphKey: 'missing',
          originX: 90,
          z: 1,
          fontSize: 12,
          clip: [0, 0, 200, 100],
        },
      ],
    }
    let lookups = 0
    const trackedGlyphs = new Map(glyphs)
    const origGet = trackedGlyphs.get.bind(trackedGlyphs)
    trackedGlyphs.get = (key: string) => {
      lookups++
      return origGet(key)
    }

    const built = createAnalyticGeometry(repeatedSame, trackedGlyphs, 0, false, undefined, true, {
      omitZeroMeta: true,
    })
    expect(built.geometry.hasAttribute('sdfMeta')).toBe(false)
    expect((built.geometry as unknown as Record<symbol, number>)[UNIFORM_EM]).toBe(-50)
    // uniformMeta + writeGeometry each cache consecutive identical keys.
    expect(lookups).toBeLessThanOrEqual(4)

    const repeatedMixed: DomLayoutSnapshot = {
      ...repeatedSame,
      glyphs: [repeatedSame.glyphs[0]!, { ...repeatedSame.glyphs[1]!, fontSize: 60 }],
    }
    expect(
      updateAnalyticGeometry(built.geometry, repeatedMixed, glyphs, 0, undefined, false, true, {
        omitZeroMeta: true,
      }),
    ).toBeNull()
    built.geometry.dispose()
  })

  it('caches per-instance offsets in ReflowSlugGeomCache so repeat reflows skip glyphs.get()', () => {
    let lookups = 0
    const trackedGlyphs = new Map(glyphs)
    const origGet = trackedGlyphs.get.bind(trackedGlyphs)
    trackedGlyphs.get = (key: string) => {
      lookups++
      return origGet(key)
    }
    const { geometry } = createWindfoilGlyphGeometry(snapshot, glyphs, 12)
    const backend = {
      layered: false,
      glyphs: trackedGlyphs,
      updateGeometry: () => {
        throw new Error('unexpected fallback')
      },
    }
    const move = (w: number): DomLayoutSnapshot => ({
      ...snapshot,
      width: w,
      glyphs: snapshot.glyphs.map((g, i) => ({
        ...g,
        originX: g.originX + (w % 17) + i,
        lineBottom: g.lineBottom + (w % 11),
        sequence: (w + i) % 5,
      })),
    })

    const r1 = move(80)
    const max1 = reflowWindfoilGlyphGeometry(geometry, r1, backend, 12, false)
    expect(max1).toBe(createWindfoilGlyphGeometry(r1, glyphs, 12).maxSequence)
    expect(lookups).toBeGreaterThan(0)

    lookups = 0
    const r2 = move(140)
    const max2 = reflowWindfoilGlyphGeometry(geometry, r2, backend, 12, false)
    const fresh2 = createWindfoilGlyphGeometry(r2, glyphs, 12)
    expect(max2).toBe(fresh2.maxSequence)
    expect(lookups).toBe(0)
    expect(geometry.getAttribute('sdfRect').array).toEqual(
      fresh2.geometry.getAttribute('sdfRect').array,
    )
    fresh2.geometry.dispose()
    geometry.dispose()
  })

  it('reuses ReflowSlugGeomCache across fresh requests/blocks when trustedSameGlyphs is true and flushes only dirty sdfRect range', () => {
    let lookups = 0
    const trackedGlyphs = new Map(glyphs)
    const origGet = trackedGlyphs.get.bind(trackedGlyphs)
    trackedGlyphs.get = (key: string) => {
      lookups++
      return origGet(key)
    }
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [firstGlyph, snapshot.glyphs[2]!],
    }
    const { geometry } = createWindfoilGlyphGeometry(base, trackedGlyphs, 0)
    const rectAttr = geometry.getAttribute('sdfRect') as InstancedBufferAttribute
    const backend = {
      layered: false,
      glyphs: trackedGlyphs,
      updateGeometry: () => {
        throw new Error('unexpected fallback')
      },
    }

    const r1: DomLayoutSnapshot = {
      ...base,
      width: 180,
      requests: [...base.requests],
      blocks: base.blocks.map((b) => ({ ...b })),
      glyphs: [base.glyphs[0]!, { ...base.glyphs[1]!, originX: 110 }],
    }
    expect(reflowWindfoilGlyphGeometry(geometry, r1, backend, 0, false, true)).toBe(6)
    expect(rectAttr.version).toBe(1)
    expect(rectAttr.updateRanges).toEqual([{ start: 4, count: 4 }])

    // Second reflow with brand-new requests/blocks arrays still hits ReflowSlugGeomCache with 0 glyphs.get() calls.
    lookups = 0
    rectAttr.clearUpdateRanges()
    const r2: DomLayoutSnapshot = {
      ...r1,
      width: 150,
      requests: [...base.requests],
      blocks: base.blocks.map((b) => ({ ...b })),
      glyphs: [r1.glyphs[0]!, { ...r1.glyphs[1]!, originX: 95 }],
    }
    expect(reflowWindfoilGlyphGeometry(geometry, r2, backend, 0, false, true)).toBe(6)
    expect(lookups).toBe(0)
    expect(rectAttr.version).toBe(2)
    expect(rectAttr.updateRanges).toEqual([{ start: 4, count: 4 }])
    geometry.dispose()
  })

  it('skips glyphs.get() on unchanged prevOneToOne glyphs and uniform-em snapshots during updateAnalyticGeometry', () => {
    let lookups = 0
    const trackedGlyphs = new Map(glyphs)
    const origGet = trackedGlyphs.get.bind(trackedGlyphs)
    trackedGlyphs.get = (key: string) => {
      lookups++
      return origGet(key)
    }
    const baseGlyphs = Array.from({ length: 20 }, (_, i) => ({
      ...(i % 2 === 0 ? firstGlyph : snapshot.glyphs[2]!),
      originX: 10 + i * 12,
      lineBottom: 20,
      fontSize: 18,
      z: 0,
      sequence: i,
    }))
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: baseGlyphs,
      requests: [
        { key: firstGlyph.glyphKey, character: 'A', font: snapshot.blocks[0] as never },
        { key: snapshot.glyphs[2]!.glyphKey, character: 'B', font: snapshot.blocks[0] as never },
      ],
    }
    snapshotFlags.set(base, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS)
    markUnclippedSnapshot(base)

    const { geometry } = createAnalyticGeometry(base, trackedGlyphs, 0, false, undefined, true, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })

    // Mutate only glyph #10 in a 20-glyph 1:1 DOM snapshot; unchanged 19 glyphs skip glyphs.get().
    lookups = 0
    const edited: DomLayoutSnapshot = {
      ...base,
      glyphs: baseGlyphs.map((g, i) => (i === 10 ? { ...g, originX: g.originX + 3 } : g)),
    }
    snapshotFlags.set(edited, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS)
    markUnclippedSnapshot(edited)
    expect(
      updateAnalyticGeometry(geometry, edited, trackedGlyphs, 0, undefined, true, true, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }),
    ).toBe(19)
    // 1 lookup in uniformMeta (first drawable) + 1 lookup for the single changed glyph = 2 total!
    expect(lookups).toBeLessThanOrEqual(2)
    expect((geometry.getAttribute('sdfRect') as InstancedBufferAttribute).updateRanges).toEqual([
      { start: 40, count: 4 },
    ])
    geometry.dispose()
  })
})
