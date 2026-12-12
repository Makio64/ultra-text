import {
  Mesh,
  OrthographicCamera,
  Scene,
  Texture,
  WebGPURenderer,
  WGSLNodeBuilder,
  type BufferAttribute,
  type Material,
} from 'three/webgpu'
import { describe, expect, it, vi } from 'vitest'

import {
  SNAPSHOT_FLAG_IMMUTABLE_DOM,
  SNAPSHOT_FLAG_NO_DECORATIONS,
  SNAPSHOT_FLAG_RUN_MOTION,
  SNAPSHOT_FLAG_UNCLIPPED,
  atlasBaseMap,
  isUnclippedSnapshot,
  snapshotFlags,
} from '../src/dom/markup.js'
import { UNIFORM_DEPTH, markUnclippedSnapshot } from '../src/text/geometryUtils.js'
import { createDecorationGeometry, updateDecorationGeometry } from '../src/text/decorations.js'
import {
  createGlyphGeometry,
  createRectGeometry,
  glyphContentFits,
  needsRunMotion,
  updateGlyphContent,
  updateGlyphGeometry,
  updateRectGeometry,
} from '../src/text/geometry.js'
import { updateIncrementalGlyphContent } from '../src/text/glyphGeometry.js'
import { SdfTextMaterial } from '../src/text/SdfTextMaterial.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'
import { createReflowState, reflowSnapshotWithState } from '../src/text/reflow.js'
import type { DomLayoutSnapshot, GlyphLayout, GlyphSlot, SdfAtlas } from '../src/types.js'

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

  it('omits sdfClip when unclipped and sdfMeta when z === 0, and guards updates when constraints break', () => {
    const flatUnclipped: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: snapshot.glyphs.map((g) => ({ ...g, z: 0 })),
    }
    const { geometry } = createGlyphGeometry(flatUnclipped, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(geometry.getAttribute('sdfClip')).toBeUndefined()
    expect(geometry.getAttribute('sdfMeta')).toBeUndefined()
    expect(
      glyphContentFits(geometry, flatUnclipped, atlas, undefined, false, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }),
    ).toBe(true)
    // Calling fits with omitUnclipped: false or omitZeroMeta: false rejects the omitted geometry.
    expect(
      glyphContentFits(geometry, flatUnclipped, atlas, undefined, false, {
        omitUnclipped: false,
      }),
    ).toBe(false)
    expect(
      glyphContentFits(geometry, flatUnclipped, atlas, undefined, false, {
        omitZeroMeta: false,
      }),
    ).toBe(false)

    // Updating with another unclipped, uniform-z layout (including z = 1) succeeds in place
    // and updates UNIFORM_DEPTH without needing sdfMeta.
    const movedFlat: DomLayoutSnapshot = {
      ...flatUnclipped,
      glyphs: flatUnclipped.glyphs.map((g) => ({ ...g, originX: g.originX + 12 })),
    }
    expect(updateGlyphGeometry(geometry, movedFlat, atlas, 0)).not.toBeNull()
    expect(updateGlyphContent(geometry, movedFlat, atlas, 0)).not.toBeNull()

    const uniformOne: DomLayoutSnapshot = {
      ...flatUnclipped,
      glyphs: flatUnclipped.glyphs.map((g) => ({ ...g, z: 1 })),
    }
    const uniformOneGeom = createGlyphGeometry(uniformOne, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect(uniformOneGeom.getAttribute('sdfMeta')).toBeUndefined()
    expect((uniformOneGeom as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBe(1)
    const uniformTwoHalf: DomLayoutSnapshot = {
      ...flatUnclipped,
      glyphs: flatUnclipped.glyphs.map((g) => ({ ...g, z: 2.5 })),
    }
    expect(updateGlyphGeometry(uniformOneGeom, uniformTwoHalf, atlas, 0)).not.toBeNull()
    expect((uniformOneGeom as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBe(2.5)
    expect(updateGlyphContent(uniformOneGeom, uniformOne, atlas, 0)).not.toBeNull()
    expect((uniformOneGeom as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBe(1)

    // Introducing clipping or mixed z returns null / false instead of corrupting buffers.
    const clipped: DomLayoutSnapshot = {
      ...flatUnclipped,
      glyphs: [{ ...flatUnclipped.glyphs[0]!, originX: 0 }, flatUnclipped.glyphs[2]!],
    }
    expect(glyphContentFits(geometry, clipped, atlas)).toBe(false)
    expect(updateGlyphGeometry(geometry, clipped, atlas, 0)).toBeNull()
    expect(updateGlyphContent(geometry, clipped, atlas, 0)).toBeNull()

    // Marking a DOM snapshot with SNAPSHOT_FLAG_UNCLIPPED skips per-glyph clip bounds checks.
    const flaggedUnclipped: DomLayoutSnapshot = { ...clipped, glyphs: [...clipped.glyphs] }
    markUnclippedSnapshot(flaggedUnclipped)
    expect((snapshotFlags.get(flaggedUnclipped) ?? 0) & SNAPSHOT_FLAG_UNCLIPPED).toBe(
      SNAPSHOT_FLAG_UNCLIPPED,
    )
    const flaggedGeom = createGlyphGeometry(flaggedUnclipped, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect(flaggedGeom.getAttribute('sdfClip')).toBeUndefined()
    expect(updateGlyphGeometry(flaggedGeom, flaggedUnclipped, atlas, 0)).not.toBeNull()

    const mixedZ: DomLayoutSnapshot = {
      ...flatUnclipped,
      glyphs: [{ ...flatUnclipped.glyphs[0]!, z: 1 }, flatUnclipped.glyphs[2]!],
    }
    expect(glyphContentFits(geometry, mixedZ, atlas)).toBe(false)
    expect(updateGlyphGeometry(geometry, mixedZ, atlas, 0)).toBeNull()
    expect(updateGlyphContent(geometry, mixedZ, atlas, 0)).toBeNull()

    // Building with a clipped glyph keeps sdfClip even when omitUnclipped is true.
    const withClipped = createGlyphGeometry(clipped, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect(withClipped.getAttribute('sdfClip')).toBeDefined()
    expect(withClipped.getAttribute('sdfMeta')).toBeUndefined()

    // Building with mixed z keeps sdfMeta even when omitZeroMeta is true.
    const withLifted = createGlyphGeometry(mixedZ, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect(withLifted.getAttribute('sdfClip')).toBeUndefined()
    expect(withLifted.getAttribute('sdfMeta')).toBeDefined()
    expect([...withLifted.getAttribute('sdfMeta').array]).toEqual([4, 1, 6, 0])

    // Combined clipped + mixed-z snapshot restores both sdfClip and sdfMeta accurately in one fallback pass.
    const clippedAndMixed: DomLayoutSnapshot = {
      ...clipped,
      glyphs: [
        { ...clipped.glyphs[0]!, z: 3 },
        { ...clipped.glyphs[1]!, z: 0 },
      ],
    }
    const withBoth = createGlyphGeometry(clippedAndMixed, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect(withBoth.getAttribute('sdfClip')).toBeDefined()
    expect(withBoth.getAttribute('sdfMeta')).toBeDefined()
    expect([...withBoth.getAttribute('sdfMeta').array]).toEqual([4, 3, 6, 0])
    expect((withBoth as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBeUndefined()

    geometry.dispose()
    uniformOneGeom.dispose()
    flaggedGeom.dispose()
    withClipped.dispose()
    withLifted.dispose()
    withBoth.dispose()
  })

  it('updates glyph content in place across small shrinks and regrows within capacity while skipping shared prefix', () => {
    const slotB: GlyphSlot = { ...glyphSlot, key: 'face\u0000B', character: 'B', u0: 0.5, u1: 0.75 }
    const twoAtlas: SdfAtlas = {
      ...atlas,
      glyphs: new Map([
        [glyphSlot.key, glyphSlot],
        [slotB.key, slotB],
      ]),
    }
    const baseGlyphs = Array.from({ length: 20 }, (_, i) => ({
      ...snapshot.glyphs[0]!,
      originX: i * 12,
      sequence: i,
    }))
    const baseSnap: DomLayoutSnapshot = {
      ...snapshot,
      width: 300,
      glyphs: baseGlyphs,
    }
    snapshotFlags.set(baseSnap, SNAPSHOT_FLAG_IMMUTABLE_DOM)

    const { geometry } = createGlyphGeometry(baseSnap, twoAtlas, 0)
    const rectAttr = geometry.getAttribute('sdfRect') as BufferAttribute
    const uvAttr = geometry.getAttribute('sdfUvRect') as BufferAttribute
    const initialArray = rectAttr.array
    expect(geometry.instanceCount).toBe(20)
    expect(rectAttr.count).toBe(20)

    // Small shrink (20 -> 19) with shared immutable prefix [0..9]: reuses buffer, skips [0..9], updates instanceCount.
    const editedGlyph = { ...baseGlyphs[10]!, glyphKey: slotB.key, originX: 121 }
    const shrunkSnap: DomLayoutSnapshot = {
      ...baseSnap,
      glyphs: [...baseGlyphs.slice(0, 10), editedGlyph, ...baseGlyphs.slice(12)],
    }
    snapshotFlags.set(shrunkSnap, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    expect(glyphContentFits(geometry, shrunkSnap, twoAtlas)).toBe(true)
    rectAttr.clearUpdateRanges()
    uvAttr.clearUpdateRanges()
    expect(updateGlyphContent(geometry, shrunkSnap, twoAtlas, 0)).toBe(19)
    expect(geometry.instanceCount).toBe(19)
    expect(rectAttr.count).toBe(20)
    expect(rectAttr.array).toBe(initialArray)
    expect(rectAttr.updateRanges[0]!.start).toBeGreaterThanOrEqual(40)
    expect(uvAttr.updateRanges).toEqual([{ start: 40, count: 4 }])

    // Reflow updateGlyphGeometry continues to work after an in-place shrink when drawable count matches instanceCount.
    const reflowedShrunk: DomLayoutSnapshot = {
      ...shrunkSnap,
      width: 320,
      glyphs: shrunkSnap.glyphs.map((g, idx) => ({ ...g, originX: idx * 13 })),
    }
    expect(updateGlyphGeometry(geometry, reflowedShrunk, twoAtlas, 0)).toBe(19)
    expect(geometry.instanceCount).toBe(19)

    // Grow back within capacity (19 -> 20): succeeds in place and matches a fresh build across [0..20).
    const regrownSnap: DomLayoutSnapshot = {
      ...baseSnap,
      glyphs: [
        ...shrunkSnap.glyphs.slice(0, 10),
        { ...editedGlyph, originX: 122 },
        ...baseGlyphs.slice(11),
      ],
    }
    snapshotFlags.set(regrownSnap, SNAPSHOT_FLAG_IMMUTABLE_DOM)
    expect(glyphContentFits(geometry, regrownSnap, twoAtlas)).toBe(true)
    expect(updateGlyphContent(geometry, regrownSnap, twoAtlas, 0)).toBe(19)
    expect(geometry.instanceCount).toBe(20)
    expect(rectAttr.array).toBe(initialArray)
    const fresh = createGlyphGeometry(regrownSnap, twoAtlas, 0).geometry
    for (const name of ['sdfRect', 'sdfUvRect', 'sdfClip', 'sdfColor', 'sdfMeta', 'sdfTrim']) {
      expect([...geometry.getAttribute(name).array]).toEqual([...fresh.getAttribute(name).array])
    }
    fresh.dispose()

    // Growing past capacity (20 -> 21) or large shrink (20 -> 10) must reject so caller reallocates.
    const oversized: DomLayoutSnapshot = {
      ...baseSnap,
      glyphs: [...baseGlyphs, baseGlyphs[0]!],
    }
    expect(glyphContentFits(geometry, oversized, twoAtlas)).toBe(false)
    expect(updateGlyphContent(geometry, oversized, twoAtlas, 0)).toBeNull()

    const largeShrink: DomLayoutSnapshot = {
      ...baseSnap,
      glyphs: baseGlyphs.slice(0, 10),
    }
    expect(glyphContentFits(geometry, largeShrink, twoAtlas)).toBe(false)
    expect(updateGlyphContent(geometry, largeShrink, twoAtlas, 0)).toBeNull()

    // Missing atlas slots: 21 total glyphs with 2 missing = 19 drawable fits capacity 20.
    const withMissing: DomLayoutSnapshot = {
      ...baseSnap,
      glyphs: [
        ...baseGlyphs.slice(0, 19),
        { ...baseGlyphs[0]!, glyphKey: 'missing' },
        { ...baseGlyphs[0]!, glyphKey: 'missing' },
      ],
    }
    expect(glyphContentFits(geometry, withMissing, twoAtlas)).toBe(true)
    expect(updateGlyphContent(geometry, withMissing, twoAtlas, 0)).toBe(18)
    expect(geometry.instanceCount).toBe(19)

    geometry.dispose()
  })

  it('keeps sdfClip omitted and matches fresh rebuilds across consecutive reflowSnapshotWithState updates', () => {
    const slotB: GlyphSlot = {
      ...glyphSlot,
      key: 'face\u0000B',
      character: 'B',
      planeX0: -1.5,
      planeY0: -2.5,
      planeX1: 11.5,
      planeY1: 14.5,
      descent: 2.5,
    }
    const twoAtlas: SdfAtlas = {
      ...atlas,
      bakeSize: 48,
      glyphs: new Map([
        [glyphSlot.key, glyphSlot],
        [slotB.key, slotB],
      ]),
    }
    const words = ['AB', 'BA', 'AB', 'BA']
    const glyphs: GlyphLayout[] = []
    let x = 0
    for (let w = 0; w < words.length; w++) {
      const word = words[w]!
      for (let c = 0; c < word.length; c++) {
        glyphs.push({
          glyphKey: `face\u0000${word[c]}`,
          fontSize: 17,
          originX: x,
          lineBottom: 100,
          advance: 12,
          block: 0,
          breakBefore: c === 0 ? 'soft' : 'none',
          ...(c === 0 && w > 0 ? { gapBefore: 6 } : {}),
          clip: [0, 0, 160, 120],
          color: [1, 1, 1, 1],
          sequence: glyphs.length,
          z: 0,
        })
        x += 12
      }
      x += 6
    }
    const baseSnap: DomLayoutSnapshot = {
      width: 160,
      height: 120,
      glyphs,
      rects: [],
      blocks: [{ left: 0, firstBaseline: 100, linePitch: 20, width: 160, clip: [0, 0, 160, 120] }],
      requests: [],
      atlasSignature: 'face',
      lineCount: 1,
    }
    snapshotFlags.set(
      baseSnap,
      SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
    )

    const { geometry } = createGlyphGeometry(baseSnap, twoAtlas, 8, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(geometry.getAttribute('sdfClip')).toBeUndefined()
    expect(geometry.getAttribute('sdfMeta')).toBeUndefined()

    const state = createReflowState(baseSnap)
    for (const width of [60, 160, 35, 110]) {
      const reflowed = reflowSnapshotWithState(baseSnap, width, state)
      expect(isUnclippedSnapshot(reflowed)).toBe(true)
      const maxSeq = updateGlyphGeometry(geometry, reflowed, twoAtlas, 8)
      expect(maxSeq).not.toBeNull()
      expect(geometry.getAttribute('sdfClip')).toBeUndefined()
      expect(geometry.getAttribute('sdfMeta')).toBeUndefined()

      const fresh = createGlyphGeometry(reflowed, twoAtlas, 8, undefined, {
        omitUnclipped: true,
        omitZeroMeta: true,
      })
      expect(maxSeq).toBe(fresh.maxSequence)
      expect([...geometry.getAttribute('sdfRect').array]).toEqual([
        ...fresh.geometry.getAttribute('sdfRect').array,
      ])
      expect(geometry.boundingBox?.min.toArray()).toEqual(fresh.geometry.boundingBox?.min.toArray())
      expect(geometry.boundingBox?.max.toArray()).toEqual(fresh.geometry.boundingBox?.max.toArray())
      fresh.geometry.dispose()
    }

    // Invalidates reflow cache when snapshot requests/blocks change (new DOM rebuild).
    const rebuiltSnap: DomLayoutSnapshot = {
      ...baseSnap,
      requests: [],
      blocks: [...baseSnap.blocks],
      glyphs: baseSnap.glyphs.map((g) => ({ ...g, fontSize: 34 })),
    }
    snapshotFlags.set(
      rebuiltSnap,
      SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
    )
    expect(updateGlyphGeometry(geometry, rebuiltSnap, twoAtlas, 8)).not.toBeNull()
    const freshRebuilt = createGlyphGeometry(rebuiltSnap, twoAtlas, 8, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect([...geometry.getAttribute('sdfRect').array]).toEqual([
      ...freshRebuilt.getAttribute('sdfRect').array,
    ])
    freshRebuilt.dispose()

    // Invalidates reflow cache when atlas bakeSize or root glyph map changes.
    const rescaledAtlas: SdfAtlas = {
      ...twoAtlas,
      bakeSize: 96,
      glyphs: new Map(twoAtlas.glyphs),
    }
    expect(updateGlyphGeometry(geometry, rebuiltSnap, rescaledAtlas, 8)).not.toBeNull()
    const freshRescaled = createGlyphGeometry(rebuiltSnap, rescaledAtlas, 8, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    }).geometry
    expect([...geometry.getAttribute('sdfRect').array]).toEqual([
      ...freshRescaled.getAttribute('sdfRect').array,
    ])
    freshRescaled.dispose()

    geometry.dispose()
  })

  it('matches fresh rebuilds across consecutive reflowSnapshotWithState updates when sdfClip and sdfMeta are present', () => {
    const glyphs: GlyphLayout[] = ['A', 'A', 'A', 'A'].map((ch, i) => ({
      glyphKey: `face\u0000${ch}`,
      fontSize: 16,
      originX: i * 16,
      lineBottom: 100,
      advance: 12,
      block: 0,
      breakBefore: i % 2 === 0 ? 'soft' : 'none',
      ...(i === 2 ? { gapBefore: 6 } : {}),
      clip: [0, 0, 100, 120],
      color: [1, 1, 1, 1],
      sequence: i,
      z: i * 0.5,
    }))
    const baseSnap: DomLayoutSnapshot = {
      width: 100,
      height: 120,
      glyphs,
      rects: [],
      blocks: [{ left: 0, firstBaseline: 100, linePitch: 20, width: 100, clip: [0, 0, 100, 120] }],
      requests: [],
      atlasSignature: 'face',
      lineCount: 1,
    }
    const { geometry } = createGlyphGeometry(baseSnap, atlas, 4)
    expect(geometry.getAttribute('sdfClip')).toBeDefined()
    expect(geometry.getAttribute('sdfMeta')).toBeDefined()

    const state = createReflowState(baseSnap)
    for (const width of [40, 100, 28]) {
      const reflowed = reflowSnapshotWithState(baseSnap, width, state)
      const maxSeq = updateGlyphGeometry(geometry, reflowed, atlas, 4)
      const fresh = createGlyphGeometry(reflowed, atlas, 4)
      expect(maxSeq).toBe(fresh.maxSequence)
      expect([...geometry.getAttribute('sdfRect').array]).toEqual([
        ...fresh.geometry.getAttribute('sdfRect').array,
      ])
      expect([...geometry.getAttribute('sdfClip').array]).toEqual([
        ...fresh.geometry.getAttribute('sdfClip').array,
      ])
      expect([...geometry.getAttribute('sdfMeta').array]).toEqual([
        ...fresh.geometry.getAttribute('sdfMeta').array,
      ])
      fresh.geometry.dispose()
    }
    geometry.dispose()
  })

  it('preflights all sparse edits before writing, then skips the gaps for text and paint', () => {
    const glyphs = Array.from({ length: 400 }, () => snapshot.glyphs[0]!)
    const base = { ...snapshot, glyphs }
    const { geometry } = createGlyphGeometry(base, atlas, 0)
    const patch = {
      dirtyStart: 0,
      dirtyOldEnd: 400,
      dirtyNewEnd: 400,
      dirtyRanges: [0, 1, 399, 400],
      prevCount: 400,
      newCount: 400,
      motionPadding: 0,
      atlas,
      maxSequence: 4,
      minZ: 2,
      maxZ: 2,
    }
    const edited = glyphs.slice()
    edited[0] = { ...glyphs[0]!, originX: 18 }
    edited[399] = { ...glyphs[399]!, glyphKey: 'missing' }
    const rect = geometry.getAttribute('sdfRect') as BufferAttribute
    const before = rect.array.slice()
    const apply = (changes = edited, colorOnly = false) => {
      const next = { ...base, glyphs: changes }
      snapshotFlags.set(next, SNAPSHOT_FLAG_IMMUTABLE_DOM)
      return updateIncrementalGlyphContent(geometry, { ...patch, snapshot: next, colorOnly })
    }
    expect(apply()).toBeNull()
    expect(rect.array).toEqual(before)
    expect(rect.version).toBe(0)

    edited[399] = { ...glyphs[399]!, originX: 35 }
    const readGap = vi.fn(() => glyphs[200]!)
    Object.defineProperty(edited, 200, { get: readGap })
    expect(apply()).toBe(4)
    expect(readGap).not.toHaveBeenCalled()
    expect(rect.updateRanges).toEqual([
      { start: 0, count: 4 },
      { start: 1596, count: 4 },
    ])
    const painted = glyphs.slice()
    Object.defineProperty(painted, 200, { get: readGap })
    for (const i of [0, 399]) painted[i] = { ...edited[i]!, color: [0, 1, 0, 1] }
    expect(apply(painted, true)).toBe(4)
    expect(readGap).not.toHaveBeenCalled()
    expect((geometry.getAttribute('sdfColor') as BufferAttribute).updateRanges).toEqual(
      rect.updateRanges,
    )
    const fresh = createGlyphGeometry({ ...base, glyphs: painted }, atlas, 0)
    for (const k of Object.keys(geometry.attributes))
      expect(geometry.getAttribute(k).array).toEqual(fresh.geometry.getAttribute(k).array)
    fresh.geometry.dispose()
    geometry.dispose()
  })

  it('incrementally updates localized edits across delta=0, delta<0, and delta>0 with copyWithin parity', () => {
    const slotB: GlyphSlot = { ...glyphSlot, key: 'face\u0000B', character: 'B', u0: 0.5, u1: 0.75 }
    const multiAtlas: SdfAtlas = {
      ...atlas,
      glyphs: new Map([
        [glyphSlot.key, glyphSlot],
        [slotB.key, slotB],
      ]),
    }
    const makeGlyph = (i: number, ch: 'A' | 'B' = 'A', z = 0): GlyphLayout => ({
      glyphKey: ch === 'A' ? glyphSlot.key : slotB.key,
      fontSize: 24,
      originX: i * 16,
      lineBottom: 40,
      advance: 14,
      block: Math.floor(i / 3),
      breakBefore: i % 3 === 0 ? 'soft' : 'none',
      clip: [0, 0, 400, 100],
      color: ch === 'A' ? [1, 0, 0, 1] : [0, 1, 0, 1],
      sequence: i,
      z,
    })
    const makeSnap = (glyphs: GlyphLayout[], width = 400, height = 100): DomLayoutSnapshot => {
      const s: DomLayoutSnapshot = {
        width,
        height,
        glyphs,
        rects: [],
        blocks: [{ left: 0, firstBaseline: 40, linePitch: 24, width, clip: [0, 0, width, height] }],
        requests: [],
        atlasSignature: 'face',
        lineCount: 1,
      }
      snapshotFlags.set(
        s,
        SNAPSHOT_FLAG_IMMUTABLE_DOM | SNAPSHOT_FLAG_NO_DECORATIONS | SNAPSHOT_FLAG_UNCLIPPED,
      )
      return s
    }
    const assertMatchesFull = (
      geom: ReturnType<typeof createGlyphGeometry>['geometry'],
      snap: DomLayoutSnapshot,
      padding: number,
      omitClipMeta: boolean,
    ) => {
      const fresh = createGlyphGeometry(snap, multiAtlas, padding, undefined, {
        omitUnclipped: omitClipMeta,
        omitZeroMeta: omitClipMeta,
      })
      expect(geom.instanceCount).toBe(fresh.geometry.instanceCount)
      const names = omitClipMeta
        ? ['sdfRect', 'sdfUvRect', 'sdfColor', 'sdfTrim']
        : ['sdfRect', 'sdfUvRect', 'sdfClip', 'sdfColor', 'sdfMeta', 'sdfTrim']
      for (const name of names) {
        const len = geom.instanceCount * geom.getAttribute(name).itemSize
        expect([...geom.getAttribute(name).array.subarray(0, len)]).toEqual([
          ...fresh.geometry.getAttribute(name).array.subarray(0, len),
        ])
      }
      expect(geom.boundingBox?.min.toArray()).toEqual(fresh.geometry.boundingBox?.min.toArray())
      expect(geom.boundingBox?.max.toArray()).toEqual(fresh.geometry.boundingBox?.max.toArray())
      fresh.geometry.dispose()
    }

    // 1. Omitted clip/meta path (DomSdf default static path): delta === 0, delta < 0, delta > 0.
    const baseGlyphs = Array.from({ length: 12 }, (_, i) => makeGlyph(i, 'A', 0))
    const baseSnap = makeSnap(baseGlyphs)
    const { geometry } = createGlyphGeometry(baseSnap, multiAtlas, 8, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })

    // delta === 0 mid-array edit [3, 6): only [3, 6) dirty range is marked.
    const sameLenGlyphs = baseGlyphs.map((g, i) => (i >= 3 && i < 6 ? makeGlyph(i, 'B', 0) : g))
    const sameLenSnap = makeSnap(sameLenGlyphs)
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: sameLenSnap,
        atlas: multiAtlas,
        motionPadding: 8,
        dirtyStart: 3,
        dirtyOldEnd: 6,
        dirtyNewEnd: 6,
        prevCount: 12,
        newCount: 12,
      }),
    ).toBe(11)
    expect((geometry.getAttribute('sdfColor') as BufferAttribute).updateRanges).toEqual([
      { start: 12, count: 12 },
    ])
    expect((geometry.getAttribute('sdfRect') as BufferAttribute).updateRanges).toEqual([])
    assertMatchesFull(geometry, sameLenSnap, 8, true)
    ;(geometry.getAttribute('sdfColor') as BufferAttribute).clearUpdateRanges()

    // delta < 0 mid-array shrink (12 -> 10): copyWithin shifts [6, 12) -> [4, 10).
    const shrunkGlyphs = [
      ...sameLenGlyphs.slice(0, 3),
      { ...makeGlyph(3, 'B', 0), originX: 52 },
      ...sameLenGlyphs.slice(6),
    ]
    const shrunkSnap = makeSnap(shrunkGlyphs, 420, 110)
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: shrunkSnap,
        atlas: multiAtlas,
        motionPadding: 8,
        dirtyStart: 3,
        dirtyOldEnd: 6,
        dirtyNewEnd: 4,
        prevCount: 12,
        newCount: 10,
      }),
    ).toBe(11)
    expect((geometry.getAttribute('sdfRect') as BufferAttribute).updateRanges).toEqual([
      { start: 12, count: 28 },
    ])
    assertMatchesFull(geometry, shrunkSnap, 8, true)

    // delta > 0 mid-array grow within capacity (10 -> 11): copyWithin shifts [4, 10) -> [5, 11).
    const grownGlyphs = [
      ...shrunkGlyphs.slice(0, 4),
      makeGlyph(4, 'A', 0),
      ...shrunkGlyphs.slice(4),
    ]
    const grownSnap = makeSnap(grownGlyphs, 420, 110)
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: grownSnap,
        atlas: multiAtlas,
        motionPadding: 8,
        dirtyStart: 4,
        dirtyOldEnd: 4,
        dirtyNewEnd: 5,
        prevCount: 10,
        newCount: 11,
      }),
    ).toBe(11)
    assertMatchesFull(geometry, grownSnap, 8, true)

    // Fallbacks leave geometry untouched and return null:
    const rectBefore = [...geometry.getAttribute('sdfRect').array]
    // Overflow beyond capacity (11 -> 13 > capacity 12).
    const overflowSnap = makeSnap([...grownGlyphs, makeGlyph(11), makeGlyph(12)])
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: overflowSnap,
        atlas: multiAtlas,
        motionPadding: 8,
        dirtyStart: 11,
        dirtyOldEnd: 11,
        dirtyNewEnd: 13,
        prevCount: 11,
        newCount: 13,
      }),
    ).toBeNull()
    expect(geometry.instanceCount).toBe(11)
    expect([...geometry.getAttribute('sdfRect').array]).toEqual(rectBefore)

    // Missing atlas slot fallback.
    const missingSnap = makeSnap(
      grownGlyphs.map((g, i) => (i === 2 ? { ...g, glyphKey: 'missing' } : g)),
    )
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: missingSnap,
        atlas: multiAtlas,
        motionPadding: 8,
        dirtyStart: 2,
        dirtyOldEnd: 3,
        dirtyNewEnd: 3,
        prevCount: 11,
        newCount: 11,
      }),
    ).toBeNull()

    // Non-constant depth fallback when sdfMeta is omitted.
    const variedZSnap = makeSnap(grownGlyphs.map((g, i) => (i === 2 ? { ...g, z: 5 } : g)))
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: variedZSnap,
        atlas: multiAtlas,
        motionPadding: 8,
        dirtyStart: 2,
        dirtyOldEnd: 3,
        dirtyNewEnd: 3,
        prevCount: 11,
        newCount: 11,
      }),
    ).toBeNull()
    expect((geometry as unknown as { [UNIFORM_DEPTH]: number })[UNIFORM_DEPTH]).toBe(0)

    // 2. Full clip + meta path: varying z, bounds update, and precomputed maxSequence/minZ/maxZ.
    const metaGlyphs = Array.from({ length: 10 }, (_, i) => makeGlyph(i, 'A', i * 0.5))
    const metaBase = makeSnap(metaGlyphs)
    const { geometry: metaGeom } = createGlyphGeometry(metaBase, multiAtlas, 4)
    const metaEdited = [
      ...metaGlyphs.slice(0, 2),
      { ...makeGlyph(2, 'B', -3), sequence: 42 },
      ...metaGlyphs.slice(5),
    ]
    const metaNext = makeSnap(metaEdited, 450, 120)
    expect(
      updateIncrementalGlyphContent(metaGeom, {
        snapshot: metaNext,
        atlas: multiAtlas,
        motionPadding: 4,
        dirtyStart: 2,
        dirtyOldEnd: 5,
        dirtyNewEnd: 3,
        prevCount: 10,
        newCount: 8,
        maxSequence: 42,
        minZ: -3,
        maxZ: 4.5,
      }),
    ).toBe(42)
    assertMatchesFull(metaGeom, metaNext, 4, false)

    metaGeom.dispose()
    geometry.dispose()
  })

  it('locks uniformDepth on private SdfTextMaterial without changing WGSL', () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    const baseSnap: DomLayoutSnapshot = {
      ...snapshot,
      glyphs: [{ ...snapshot.glyphs[0]!, z: 0 }],
    }
    const { geometry } = createGlyphGeometry(baseSnap, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })

    const buildWith = (lockZ: number | null) => {
      const material = new SdfTextMaterial({
        atlas: atlas.texture,
        atlasWidth: 64,
        atlasHeight: 64,
        pxRange: 8,
        motion: false,
        tone: false,
      })
      if (lockZ !== null) material.lockUniformDepth(lockZ)
      const mesh = new Mesh(geometry, material)
      const scene = new Scene()
      scene.add(mesh)
      const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera
        material: Material
        context: { material: Material }
        build(): void
        vertexShader: string
        fragmentShader: string
        updateNodes: { updateType?: string; isUniformNode?: boolean; value?: unknown }[]
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
      builder.material = material
      builder.context.material = material
      builder.build()
      return { material, builder }
    }

    const unlocked = buildWith(null)
    const locked = buildWith(0)

    expect(locked.builder.vertexShader).toBe(unlocked.builder.vertexShader)
    expect(locked.builder.fragmentShader).toBe(unlocked.builder.fragmentShader)
    expect(
      unlocked.builder.updateNodes.some((n) => n.updateType === 'object' && n.isUniformNode),
    ).toBe(true)
    expect(
      locked.builder.updateNodes.some((n) => n.updateType === 'object' && n.isUniformNode),
    ).toBe(false)

    unlocked.material.dispose()
    locked.material.dispose()
    geometry.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  })
})
