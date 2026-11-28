import { Texture, type BufferAttribute } from 'three/webgpu'
import { describe, expect, it } from 'vitest'

import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_RUN_MOTION,
  atlasBaseMap,
  snapshotFlags,
} from '../src/dom/markup.js'
import { createDecorationGeometry, updateDecorationGeometry } from '../src/text/decorations.js'
import {
  createGlyphGeometry,
  createRectGeometry,
  needsRunMotion,
  updateGlyphContent,
  updateGlyphGeometry,
  updateRectGeometry,
} from '../src/text/geometry.js'
import type { DomLayoutSnapshot, GlyphSlot, SdfAtlas } from '../src/types.js'

const glyphSlot: GlyphSlot = {
  key: 'face\u0000A',
  character: 'A',
  fontKey: 'face',
  u0: 0.125,
  v0: 0.25,
  u1: 0.375,
  v1: 0.75,
  planeX0: -2,
  planeY0: -3,
  planeX1: 12,
  planeY1: 15,
  descent: 3,
  advance: 10,
}

const snapshot: DomLayoutSnapshot = {
  width: 200,
  height: 100,
  glyphs: [
    {
      glyphKey: glyphSlot.key,
      fontSize: 32,
      originX: 10,
      lineBottom: 20,
      advance: 16,
      block: 0,
      breakBefore: 'soft',
      clip: [0, 0, 200, 100],
      color: [1, 0.5, 0, 0.75],
      sequence: 4,
      z: 2,
    },
    {
      glyphKey: 'missing',
      fontSize: 32,
      originX: 0,
      lineBottom: 0,
      advance: 16,
      block: 0,
      breakBefore: 'none',
      clip: [0, 0, 200, 100],
      color: [1, 1, 1, 1],
      sequence: 9,
      z: 2,
    },
    {
      glyphKey: glyphSlot.key,
      fontSize: 32,
      originX: 40,
      lineBottom: 20,
      advance: 16,
      block: 0,
      breakBefore: 'soft',
      clip: [0, 0, 200, 100],
      color: [0.5, 1, 0, 1],
      sequence: 6,
      z: 3,
    },
  ],
  rects: [
    {
      rect: [0, 0, 200, 100],
      color: [0.5, 0.25, 0.125, 1],
      radius: 12,
      z: -1,
      receiveShadow: true,
    },
    {
      rect: [5, 6, 20, 30],
      color: [1, 0, 0, 0.5],
      radius: 3,
      z: 1,
      receiveShadow: false,
    },
  ],
  blocks: [{ left: 0, firstBaseline: 20, linePitch: 20, width: 200, clip: [0, 0, 200, 100] }],
  requests: [],
  atlasSignature: 'face',
  lineCount: 1,
}

const atlas: SdfAtlas = {
  texture: new Texture(),
  width: 64,
  height: 64,
  pxRange: 8,
  bakeSize: 32,
  glyphs: new Map([[glyphSlot.key, glyphSlot]]),
  mode: 'cpu',
  dispose: () => undefined,
}

describe('instanced DOM geometry', () => {
  it('uses captured native descent for shaped runs before and after geometry updates', () => {
    const shaped: DomLayoutSnapshot = {
      ...snapshot,
      textShaping: 'browser',
      glyphs: [{ ...snapshot.glyphs[0]!, baselineOffset: 2.5, motionOrigin: [20, 30, 0] }],
    }
    const { geometry } = createGlyphGeometry(shaped, atlas, 0)
    expect(geometry.getAttribute('sdfRect').getY(0)).toBe(19.5)
    expect([...geometry.getAttribute('sdfRunMotion').array]).toEqual([20, 30, 0])
    const moved: DomLayoutSnapshot = {
      ...shaped,
      glyphs: [{ ...shaped.glyphs[0]!, lineBottom: 30, motionOrigin: [25, 35, 0] }],
    }
    updateGlyphGeometry(geometry, moved, atlas, 0)
    expect(geometry.getAttribute('sdfRect').getY(0)).toBe(29.5)
    expect([...geometry.getAttribute('sdfRunMotion').array]).toEqual([25, 35, 0])
    geometry.dispose()
  })

  it('packs visible glyphs into static normalized attributes with canvas UVs flipped', () => {
    const { geometry, maxSequence } = createGlyphGeometry(snapshot, atlas, 24)
    const uvRect = geometry.getAttribute('sdfUvRect')
    const color = geometry.getAttribute('sdfColor')
    const metadata = geometry.getAttribute('sdfMeta')

    expect(geometry.instanceCount).toBe(2)
    expect(maxSequence).toBe(6)
    expect(uvRect.normalized).toBe(true)
    expect([...uvRect.array]).toEqual([
      Math.round(0.125 * 65535),
      Math.round(0.75 * 65535),
      Math.round(0.375 * 65535),
      Math.round(0.25 * 65535),
      Math.round(0.125 * 65535),
      Math.round(0.75 * 65535),
      Math.round(0.375 * 65535),
      Math.round(0.25 * 65535),
    ])
    expect(color.normalized).toBe(true)
    expect([...color.array]).toEqual([255, 128, 0, 191, 128, 255, 0, 255])
    // Only sequence and depth are uploaded; the shader reads the instance index.
    expect(metadata.itemSize).toBe(2)
    expect([...metadata.array]).toEqual([4, 2, 6, 3])
    expect(metadata.array.byteLength).toBe(geometry.instanceCount * 8)
    expect(geometry.getAttribute('normal').count).toBe(4)
    expect(geometry.boundingBox?.min.x).toBe(-24)
    expect(geometry.boundingBox?.max.x).toBe(224)
    geometry.dispose()
  })

  it('counts grouped motion across missing slots and respects explicit ordinals', () => {
    const visible = snapshot.glyphs[0]!
    const grouped = { ...visible, shapeGroup: 0 }
    const layout: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...visible, glyphKey: 'missing' },
        { ...grouped, glyphKey: 'missing' },
        grouped,
        { ...grouped, motionOrigin: [4, 5, 12.75] },
        visible,
        grouped,
      ],
    }
    const { geometry } = createGlyphGeometry(layout, atlas, 0)
    const run = geometry.getAttribute('sdfRunMotion')
    const ordinals = () => Array.from({ length: run.count }, (_, index) => run.getZ(index))
    expect(ordinals()).toEqual([1, 12.75, 2, 3])
    const supplied = new Float32Array([0, 1, 62, 63, 64])
    updateGlyphGeometry(geometry, layout, atlas, 0, supplied)
    expect(ordinals()).toEqual([62, 12.75, 64, 5])
    updateGlyphContent(geometry, layout, atlas, 0)
    expect(ordinals()).toEqual([1, 12.75, 2, 3])
    geometry.dispose()
  })

  it('updates rects, clips and sequences in place without touching UVs or colors', () => {
    const { geometry } = createGlyphGeometry(snapshot, atlas, 24)
    const uvBefore = [...geometry.getAttribute('sdfUvRect').array]
    const colorBefore = [...geometry.getAttribute('sdfColor').array]

    // A reflow-style change: same glyphs, moved and renumbered per line.
    const moved: DomLayoutSnapshot = {
      ...snapshot,
      width: 300,
      glyphs: snapshot.glyphs.map((glyph, index) => ({
        ...glyph,
        originX: glyph.originX + 25,
        lineBottom: glyph.lineBottom + 40,
        sequence: index,
      })),
    }
    const maxSequence = updateGlyphGeometry(geometry, moved, atlas, 24)
    expect(maxSequence).toBe(2)

    // The in-place result matches a from-scratch build for what changed…
    const fresh = createGlyphGeometry(moved, atlas, 24)
    expect([...geometry.getAttribute('sdfRect').array]).toEqual([
      ...fresh.geometry.getAttribute('sdfRect').array,
    ])
    expect([...geometry.getAttribute('sdfClip').array]).toEqual([
      ...fresh.geometry.getAttribute('sdfClip').array,
    ])
    expect([...geometry.getAttribute('sdfMeta').array]).toEqual([
      ...fresh.geometry.getAttribute('sdfMeta').array,
    ])
    // …while the untouched attributes keep their original storage and bytes.
    expect([...geometry.getAttribute('sdfUvRect').array]).toEqual(uvBefore)
    expect([...geometry.getAttribute('sdfColor').array]).toEqual(colorBefore)
    expect(geometry.boundingBox?.max.x).toBe(324)

    fresh.geometry.dispose()
    geometry.dispose()
  })

  it('rewrites colours and UVs in place when the glyph count matches', () => {
    const { geometry } = createGlyphGeometry(snapshot, atlas, 24)
    const other: GlyphSlot = { ...glyphSlot, key: 'face\u0000B', character: 'B', u0: 0.5, u1: 0.75 }
    const contentAtlas: SdfAtlas = {
      ...atlas,
      glyphs: new Map([
        [glyphSlot.key, glyphSlot],
        [other.key, other],
      ]),
    }
    const moved: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...snapshot.glyphs[0]!, originX: 80, color: [0, 0, 1, 1], z: 4 },
        { ...snapshot.glyphs[2]!, glyphKey: other.key, color: [0, 1, 0, 1] },
      ],
    }
    expect(updateGlyphContent(geometry, moved, contentAtlas, 24)).toBe(6)
    const fresh = createGlyphGeometry(moved, contentAtlas, 24)
    for (const name of ['sdfRect', 'sdfUvRect', 'sdfClip', 'sdfColor', 'sdfMeta']) {
      expect([...geometry.getAttribute(name).array]).toEqual([
        ...fresh.geometry.getAttribute(name).array,
      ])
    }
    expect(
      updateGlyphContent(
        geometry,
        { ...moved, glyphs: moved.glyphs.slice(0, 1) },
        contentAtlas,
        24,
      ),
    ).toBeNull()
    expect([...geometry.getAttribute('sdfColor').array]).toEqual([
      ...fresh.geometry.getAttribute('sdfColor').array,
    ])
    fresh.geometry.dispose()
    geometry.dispose()
  })

  it('trims each quad to its slot support, rounded outwards in the UV rect’s order', () => {
    const supported: GlyphSlot = {
      ...glyphSlot,
      support: { u0: 0.15, v0: 0.3, u1: 0.35, v1: 0.6 },
    }
    const other: GlyphSlot = { ...glyphSlot, key: 'face\u0000B', character: 'B' }
    const trimmedAtlas: SdfAtlas = {
      ...atlas,
      glyphs: new Map([
        [supported.key, supported],
        [other.key, other],
      ]),
    }
    const layout: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [snapshot.glyphs[0]!, { ...snapshot.glyphs[2]!, glyphKey: other.key }],
    }
    const { geometry } = createGlyphGeometry(layout, trimmedAtlas, 0)
    const trim = geometry.getAttribute('sdfTrim')
    const uvRect = geometry.getAttribute('sdfUvRect')
    expect(trim.normalized).toBe(true)
    expect(trim.itemSize).toBe(4)
    // (u0, v1, u1, v0) like the UV rect: lower bounds floor, upper bounds ceil.
    expect([...trim.array.subarray(0, 4)]).toEqual([
      Math.floor(0.15 * 65535),
      Math.ceil(0.6 * 65535),
      Math.ceil(0.35 * 65535),
      Math.floor(0.3 * 65535),
    ])
    // A slot without a support box repeats its UV rect: the whole quad.
    expect([...trim.array.subarray(4, 8)]).toEqual([...uvRect.array.subarray(4, 8)])

    // A content rewrite keeps the trim with its glyph, as a fresh build writes it.
    const swapped: DomLayoutSnapshot = {
      ...layout,
      glyphs: [layout.glyphs[1]!, layout.glyphs[0]!],
    }
    expect(updateGlyphContent(geometry, swapped, trimmedAtlas, 0)).not.toBeNull()
    const fresh = createGlyphGeometry(swapped, trimmedAtlas, 0)
    expect([...geometry.getAttribute('sdfTrim').array]).toEqual([
      ...fresh.geometry.getAttribute('sdfTrim').array,
    ])
    // A reflow only moves positions: the trim is in atlas UV and keeps its bytes.
    const before = [...geometry.getAttribute('sdfTrim').array]
    const moved = {
      ...swapped,
      glyphs: swapped.glyphs.map((glyph) => ({ ...glyph, originX: glyph.originX + 7 })),
    }
    expect(updateGlyphGeometry(geometry, moved, trimmedAtlas, 0)).not.toBeNull()
    expect([...geometry.getAttribute('sdfTrim').array]).toEqual(before)
    fresh.geometry.dispose()
    geometry.dispose()
  })

  it('keeps whole quads, and no trim, for run motion; content fits only a matching layout', () => {
    const shaped: DomLayoutSnapshot = { ...snapshot, textShaping: 'browser' }
    const run = createGlyphGeometry(shaped, atlas, 0).geometry
    // Run motion takes a vertex buffer of its own: with the trim beside a pass that reads the
    // normal it would pass WebGPU's minimum of eight.
    expect(run.getAttribute('sdfRunMotion')).toBeDefined()
    expect(run.getAttribute('sdfTrim')).toBeUndefined()
    const plain = createGlyphGeometry(snapshot, atlas, 0).geometry
    expect(plain.getAttribute('sdfTrim')).toBeDefined()
    // Neither layout is rewritten into the other's geometry. One whose trim was deleted, to
    // draw whole quads, is rewritten in place and keeps drawing them.
    expect(updateGlyphContent(run, snapshot, atlas, 0)).toBeNull()
    expect(updateGlyphContent(plain, shaped, atlas, 0)).toBeNull()
    plain.deleteAttribute('sdfTrim')
    expect(updateGlyphContent(plain, snapshot, atlas, 0)).not.toBeNull()
    expect(plain.getAttribute('sdfTrim')).toBeUndefined()
    run.dispose()
    plain.dispose()
  })

  it('rewrites a same-count rectangle batch in place', () => {
    const geometry = createRectGeometry(snapshot, true)!
    const moved: DomLayoutSnapshot = {
      ...snapshot,
      rects: snapshot.rects.map((rect) =>
        rect.receiveShadow
          ? { ...rect, rect: [1, 2, 3, 4] as const, radius: 7, color: [0, 0, 1, 1] as const }
          : rect,
      ),
    }
    expect(updateRectGeometry(geometry, moved, true)).toBe(true)
    const fresh = createRectGeometry(moved, true)!
    expect([...geometry.getAttribute('sdfRect').array]).toEqual([
      ...fresh.getAttribute('sdfRect').array,
    ])
    expect([...geometry.getAttribute('sdfRadius').array]).toEqual([7])
    expect(updateRectGeometry(geometry, { ...moved, rects: [] }, true)).toBe(false)
    fresh.dispose()
    geometry.dispose()
  })

  it('merges rectangle edits between draws and uploads only the changed attributes', () => {
    const rect = { ...snapshot.rects[0]!, receiveShadow: false, radius: 0.1 }
    const base = { ...snapshot, rects: [rect, rect, rect] }
    const geometry = createRectGeometry(base, false)!
    const radius = geometry.getAttribute('sdfRadius') as BufferAttribute
    const color = geometry.getAttribute('sdfColor') as BufferAttribute
    expect(updateRectGeometry(geometry, base, false)).toBe(true)
    expect(radius.version).toBe(0)
    const first = { ...base, rects: [{ ...rect, radius: 3 }, rect, rect] }
    const second = { ...base, rects: [first.rects[0]!, rect, { ...rect, radius: 7 }] }
    expect(updateRectGeometry(geometry, first, false)).toBe(true)
    expect(radius.updateRanges).toEqual([{ start: 0, count: 1 }])
    expect(updateRectGeometry(geometry, second, false)).toBe(true)
    expect(radius.updateRanges).toEqual([{ start: 0, count: 3 }])
    expect(color.version).toBe(0)
    radius.clearUpdateRanges()
    const painted = { ...rect, color: [0, 0, 1, 1] as const }
    const recolored = { ...second, rects: [second.rects[0]!, painted, second.rects[2]!] }
    expect(updateRectGeometry(geometry, recolored, false)).toBe(true)
    expect(radius.updateRanges).toEqual([])
    expect(color.updateRanges).toEqual([{ start: 4, count: 4 }])
    geometry.dispose()
  })

  it('retains the exact float bytes when rectangle attributes cross between signed zeros', () => {
    const withZero = (zero: number): DomLayoutSnapshot => ({
      ...snapshot,
      rects: Array.from({ length: 4 }, (_, index) => {
        const rect: [number, number, number, number] = [1, 2, 3, 4]
        rect[index] = zero
        return { ...snapshot.rects[0]!, rect, radius: zero, z: zero, receiveShadow: false }
      }),
    })
    const geometry = createRectGeometry(withZero(0), false)!
    for (const zero of [-0, 0]) {
      const next = withZero(zero)
      expect(updateRectGeometry(geometry, next, false)).toBe(true)
      const fresh = createRectGeometry(next, false)!
      for (const name of ['sdfRect', 'sdfRadius', 'sdfZ']) {
        const attribute = geometry.getAttribute(name) as BufferAttribute
        expect(new Uint8Array(attribute.array.buffer)).toEqual(
          new Uint8Array(fresh.getAttribute(name).array.buffer),
        )
        expect(attribute.updateRanges).toEqual([{ start: 0, count: attribute.array.length }])
        attribute.clearUpdateRanges()
      }
      fresh.dispose()
    }
    geometry.dispose()
  })

  it.each([false, true])(
    'preserves a caller-marked full upload (prior draw with edits: %s)',
    (priorEdit) => {
      const rect = { ...snapshot.rects[0]!, receiveShadow: false, radius: 1 }
      const withRadii = (values: number[]): DomLayoutSnapshot => ({
        ...snapshot,
        rects: values.map((radius) => ({ ...rect, radius })),
      })
      const geometry = createRectGeometry(withRadii([1, 1, 1]), false)!
      const attribute = geometry.getAttribute('sdfRadius') as BufferAttribute
      const middle = priorEdit ? 3 : 1
      if (priorEdit) {
        expect(updateRectGeometry(geometry, withRadii([1, middle, 1]), false)).toBe(true)
        attribute.clearUpdateRanges()
      }
      attribute.setX(0, 7)
      attribute.needsUpdate = true
      expect(updateRectGeometry(geometry, withRadii([7, middle, 8]), false)).toBe(true)
      expect(attribute.updateRanges).toEqual([{ start: 0, count: 3 }])
      expect(updateRectGeometry(geometry, withRadii([7, 6, 8]), false)).toBe(true)
      expect(attribute.updateRanges).toEqual([{ start: 0, count: 3 }])
      geometry.dispose()
    },
  )

  it('preserves a pending full color upload across a no-op and a later caller range', () => {
    const rect = { ...snapshot.rects[0]!, color: [0, 0, 0, 1] as const, receiveShadow: false }
    const withColors = (red: number, blue: number): DomLayoutSnapshot => ({
      ...snapshot,
      rects: [
        { ...rect, color: [red / 255, 0, 0, 1] },
        { ...rect, color: [0, 0, blue / 255, 1] },
      ],
    })
    const geometry = createRectGeometry(withColors(0, 0), false)!
    const color = geometry.getAttribute('sdfColor') as BufferAttribute
    color.array[0] = 23
    color.needsUpdate = true
    expect(updateRectGeometry(geometry, withColors(23, 0), false)).toBe(true)
    expect(color.version).toBe(1)
    color.array[6] = 47
    color.addUpdateRange(6, 1)
    color.needsUpdate = true
    expect(updateRectGeometry(geometry, withColors(23, 47), false)).toBe(true)
    expect(color.updateRanges).toContainEqual({ start: 0, count: 8 })
    color.clearUpdateRanges()
    expect(updateRectGeometry(geometry, withColors(23, 47), false)).toBe(true)
    expect(color.updateRanges).toEqual([])
    expect(color.version).toBe(2)
    geometry.dispose()
  })

  it('refuses an in-place update when the glyph set no longer matches', () => {
    const { geometry } = createGlyphGeometry(snapshot, atlas, 24)

    const fewer: DomLayoutSnapshot = { ...snapshot, glyphs: snapshot.glyphs.slice(0, 1) }
    expect(updateGlyphGeometry(geometry, fewer, atlas, 24)).toBeNull()

    const more: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [...snapshot.glyphs, snapshot.glyphs[0]!],
    }
    expect(updateGlyphGeometry(geometry, more, atlas, 24)).toBeNull()
    geometry.dispose()
  })

  it('splits shadow receivers from plain rectangles and returns null for an empty bucket', () => {
    const receiver = createRectGeometry(snapshot, true)
    const plain = createRectGeometry(snapshot, false)
    expect(receiver?.instanceCount).toBe(1)
    expect(plain?.instanceCount).toBe(1)
    expect([...receiver!.getAttribute('sdfRadius').array]).toEqual([12])
    expect([...plain!.getAttribute('sdfZ').array]).toEqual([1])

    const empty = { ...snapshot, rects: [] }
    expect(createRectGeometry(empty, false)).toBeNull()
    receiver?.dispose()
    plain?.dispose()
  })

  it('tracks dirty element updateRanges in updateGlyphContent from the first edit and skips unchanged attributes', () => {
    const slotB: GlyphSlot = { ...glyphSlot, key: 'face\u0000B', character: 'B', u0: 0.5, u1: 0.75 }
    const twoGlyphAtlas: SdfAtlas = {
      ...atlas,
      glyphs: new Map([
        [glyphSlot.key, glyphSlot],
        [slotB.key, slotB],
      ]),
    }
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [snapshot.glyphs[0]!, snapshot.glyphs[2]!, { ...snapshot.glyphs[2]!, originX: 60 }],
    }
    const { geometry } = createGlyphGeometry(base, twoGlyphAtlas, 0)
    const names = ['sdfRect', 'sdfUvRect', 'sdfClip', 'sdfColor', 'sdfMeta', 'sdfTrim'] as const
    const attr = (name: (typeof names)[number]) => geometry.getAttribute(name) as BufferAttribute

    // An unchanged capture needs no transfer, even after drawing a version-zero attribute.
    for (const name of names) expect(attr(name).version).toBe(0)
    expect(updateGlyphContent(geometry, base, twoGlyphAtlas, 0)).not.toBeNull()
    for (const name of names) {
      expect(attr(name).version).toBe(0)
      expect(attr(name).updateRanges).toEqual([])
    }

    // An identical follow-up also leaves the pending ranges alone.
    expect(updateGlyphContent(geometry, base, twoGlyphAtlas, 0)).not.toBeNull()
    for (const name of names) expect(attr(name).version).toBe(0)

    // Modify only glyph #2's originX + character: only sdfRect, sdfUvRect, sdfTrim become dirty for [8, 4].
    const movedThird: DomLayoutSnapshot = {
      ...base,
      glyphs: [
        base.glyphs[0]!,
        base.glyphs[1]!,
        { ...base.glyphs[2]!, glyphKey: slotB.key, originX: 72 },
      ],
    }
    expect(updateGlyphContent(geometry, movedThird, twoGlyphAtlas, 0)).not.toBeNull()
    expect(attr('sdfRect').version).toBe(1)
    expect(attr('sdfRect').updateRanges).toEqual([{ start: 8, count: 4 }])
    expect(attr('sdfUvRect').version).toBe(1)
    expect(attr('sdfUvRect').updateRanges).toEqual([{ start: 8, count: 4 }])
    expect(attr('sdfTrim').version).toBe(1)
    expect(attr('sdfTrim').updateRanges).toEqual([{ start: 8, count: 4 }])
    expect(attr('sdfClip').version).toBe(0)
    expect(attr('sdfColor').version).toBe(0)
    expect(attr('sdfMeta').version).toBe(0)

    // Second update before renderer clears updateRanges must coalesce [8..12) with [0..4) -> [0, 12].
    const movedFirst: DomLayoutSnapshot = {
      ...movedThird,
      glyphs: [
        { ...movedThird.glyphs[0]!, originX: 15 },
        movedThird.glyphs[1]!,
        movedThird.glyphs[2]!,
      ],
    }
    expect(updateGlyphContent(geometry, movedFirst, twoGlyphAtlas, 0)).not.toBeNull()
    expect(attr('sdfRect').version).toBe(2)
    expect(attr('sdfRect').updateRanges).toEqual([{ start: 0, count: 12 }])
    // Unchanged on this pass still preserves its prior unflushed updateRange and version.
    expect(attr('sdfUvRect').version).toBe(1)
    expect(attr('sdfUvRect').updateRanges).toEqual([{ start: 8, count: 4 }])

    // Pending unbounded range (count < 0) expands to full attribute length when coalesced.
    attr('sdfRect').clearUpdateRanges()
    attr('sdfRect').addUpdateRange(0, -1)
    expect(updateGlyphContent(geometry, base, twoGlyphAtlas, 0)).not.toBeNull()
    expect(attr('sdfRect').updateRanges).toEqual([
      { start: 0, count: attr('sdfRect').array.length },
    ])
    geometry.dispose()
  })

  it('tracks dirty updateRanges in updateGlyphGeometry and skips unchanged clip/meta attributes', () => {
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [snapshot.glyphs[0]!, snapshot.glyphs[2]!, { ...snapshot.glyphs[2]!, originX: 60 }],
    }
    const { geometry } = createGlyphGeometry(base, atlas, 0)
    const names = ['sdfRect', 'sdfClip', 'sdfMeta'] as const
    const attr = (name: (typeof names)[number]) => geometry.getAttribute(name) as BufferAttribute

    // The geometry already holds these values from creation.
    expect(updateGlyphGeometry(geometry, base, atlas, 0)).not.toBeNull()
    for (const name of names) {
      expect(attr(name).version).toBe(0)
      expect(attr(name).updateRanges).toEqual([])
    }

    // An identical follow-up skips every upload.
    expect(updateGlyphGeometry(geometry, base, atlas, 0)).not.toBeNull()
    for (const name of names) expect(attr(name).version).toBe(0)

    // Reflowing only glyph #2 updates only sdfRect [8, 4] and skips sdfClip & sdfMeta.
    const movedThird: DomLayoutSnapshot = {
      ...base,
      glyphs: [base.glyphs[0]!, base.glyphs[1]!, { ...base.glyphs[2]!, originX: 72 }],
    }
    expect(updateGlyphGeometry(geometry, movedThird, atlas, 0)).not.toBeNull()
    expect(attr('sdfRect').version).toBe(1)
    expect(attr('sdfRect').updateRanges).toEqual([{ start: 8, count: 4 }])
    expect(attr('sdfClip').version).toBe(0)
    expect(attr('sdfMeta').version).toBe(0)
    geometry.dispose()
  })

  it('uses snapshotFlags for O(1) needsRunMotion and pointer-skip across immutable DOM snapshots', () => {
    const taggedNoMotion: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [snapshot.glyphs[0]!, snapshot.glyphs[2]!],
    }
    snapshotFlags.set(taggedNoMotion, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    expect(needsRunMotion(taggedNoMotion)).toBe(false)

    const taggedWithMotion: DomLayoutSnapshot = { ...taggedNoMotion }
    snapshotFlags.set(taggedWithMotion, SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_RUN_MOTION)
    expect(needsRunMotion(taggedWithMotion)).toBe(true)

    const { geometry } = createGlyphGeometry(taggedNoMotion, atlas, 0)
    const rectAttr = geometry.getAttribute('sdfRect') as BufferAttribute
    const uvAttr = geometry.getAttribute('sdfUvRect') as BufferAttribute
    // Unchanged DOM snapshot skips transfer at version === 0.
    expect(updateGlyphContent(geometry, taggedNoMotion, atlas, 0)).toBe(6)
    expect(rectAttr.version).toBe(0)

    // Reuse glyph[0] pointer on appended atlas derived from the same root glyph map.
    const appendedMap = new Map(atlas.glyphs)
    atlasBaseMap.set(appendedMap, atlas.glyphs)
    const appendedAtlas: SdfAtlas = { ...atlas, glyphs: appendedMap }
    const nextDom: DomLayoutSnapshot = {
      ...taggedNoMotion,
      glyphs: [taggedNoMotion.glyphs[0]!, { ...taggedNoMotion.glyphs[1]!, originX: 90 }],
    }
    snapshotFlags.set(nextDom, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    expect(updateGlyphContent(geometry, nextDom, appendedAtlas, 0)).toBe(6)
    expect(rectAttr.version).toBe(1)
    expect(rectAttr.updateRanges).toEqual([{ start: 4, count: 4 }])
    expect(uvAttr.version).toBe(0)

    // Non-DOM snapshot (reflow/manual) updates geometry and clears pointer-skip cache safely.
    const manualMutated: DomLayoutSnapshot = {
      ...nextDom,
      glyphs: [{ ...taggedNoMotion.glyphs[0]!, originX: 123 }, nextDom.glyphs[1]!],
    }
    expect(updateGlyphGeometry(geometry, manualMutated, appendedAtlas, 0)).toBe(6)
    const scale0 = taggedNoMotion.glyphs[0]!.fontSize / atlas.bakeSize
    expect(rectAttr.array[0]).toBeCloseTo(123 + glyphSlot.planeX0 * scale0, 4)

    // Subsequent DOM snapshot sharing old glyph[0] pointer must rewrite glyph[0] instead of skipping.
    expect(updateGlyphGeometry(geometry, nextDom, appendedAtlas, 0)).toBe(6)
    expect(rectAttr.array[0]).toBeCloseTo(
      taggedNoMotion.glyphs[0]!.originX + glyphSlot.planeX0 * scale0,
      4,
    )
    geometry.dispose()
  })

  it('tracks dirty updateRanges in updateDecorationGeometry and skips invariant clip/color/meta uploads', () => {
    const underline = {
      line: 'underline' as const,
      color: [1, 0, 0, 1] as const,
      thickness: 2,
      offset: 3,
    }
    const base: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [
        { ...snapshot.glyphs[0]!, decorations: [underline], decorationWidth: 12 },
        { ...snapshot.glyphs[2]!, lineBottom: 50, decorations: [underline], decorationWidth: 14 },
      ],
    }
    const { geometry: textGeometry } = createGlyphGeometry(base, atlas, 0)
    const decGeometry = createDecorationGeometry(base, textGeometry, () => true, 0)!
    const names = [
      'sdfRect',
      'decorationRect',
      'decorationIndex',
      'sdfColor',
      'sdfClip',
      'sdfMeta',
    ] as const
    const attr = (name: (typeof names)[number]) => decGeometry.getAttribute(name) as BufferAttribute

    // Unchanged capture skips upload at version === 0.
    expect(updateDecorationGeometry(decGeometry, base, textGeometry, () => true, 0)).toBe(true)
    for (const name of names) {
      expect(attr(name).version).toBe(0)
      expect(attr(name).updateRanges).toEqual([])
    }

    // Identical follow-up skips all attribute uploads.
    expect(updateDecorationGeometry(decGeometry, base, textGeometry, () => true, 0)).toBe(true)
    for (const name of names) expect(attr(name).version).toBe(0)

    // Move only glyph #1's originX: only sdfRect & decorationRect update [4, 4]; clip/color/meta/index stay at version 0.
    const movedSecond: DomLayoutSnapshot = {
      ...base,
      glyphs: [base.glyphs[0]!, { ...base.glyphs[1]!, originX: 55 }],
    }
    updateGlyphGeometry(textGeometry, movedSecond, atlas, 0)
    expect(updateDecorationGeometry(decGeometry, movedSecond, textGeometry, () => true, 0)).toBe(
      true,
    )
    expect(attr('sdfRect').version).toBe(1)
    expect(attr('sdfRect').updateRanges).toEqual([{ start: 4, count: 4 }])
    expect(attr('decorationRect').version).toBe(1)
    expect(attr('decorationRect').updateRanges).toEqual([{ start: 4, count: 4 }])
    for (const invariant of ['decorationIndex', 'sdfColor', 'sdfClip', 'sdfMeta'] as const) {
      expect(attr(invariant).version).toBe(0)
      expect(attr(invariant).updateRanges).toEqual([])
    }

    decGeometry.dispose()
    textGeometry.dispose()
  })
})
