import {
  Box3,
  Mesh,
  OrthographicCamera,
  Scene,
  StorageBufferAttribute,
  Texture,
  Vector3,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
} from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { attributeStorage } from '../src/text/storageNode.js'
import { SlugMaterial } from '../src/slug/SlugMaterial.js'
import { SdfTextMaterial } from '../src/text/SdfTextMaterial.js'
import { WindfoilMaterial } from '../src/windfoil/WindfoilMaterial.js'
import {
  createBatchedGlyphGeometry,
  createGlyphGeometry,
  refitBatchedGlyphBounds,
  updateBatchedGlyphPlacement,
} from '../src/text/geometry.js'
import { updateBatchedGlyphPositions } from '../src/index.js'
import { UNIFORM_DEPTH } from '../src/text/geometryUtils.js'
import type {
  BatchedGlyphPlacement,
  DomLayoutSnapshot,
  GlyphLayout,
  GlyphSlot,
  SdfAtlas,
} from '../src/types.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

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

const glyph = (originX: number, sequence: number): GlyphLayout => ({
  glyphKey: glyphSlot.key,
  fontSize: 32,
  originX,
  lineBottom: 20,
  advance: 16,
  block: 0,
  breakBefore: 'none',
  clip: [0, 0, 200, 100],
  color: [1, 0.5, 0, 0.75],
  sequence,
  z: 2,
})

const snapshot = (
  glyphs: readonly GlyphLayout[],
  width = 200,
  height = 100,
): DomLayoutSnapshot => ({
  width,
  height,
  glyphs,
  rects: [],
  blocks: [{ left: 0, firstBaseline: 20, linePitch: 20, width, clip: [0, 0, width, height] }],
  requests: [],
  atlasSignature: 'face',
  lineCount: 1,
})

// Two drawn glyphs and one whose atlas slot is missing, as a capture can hold.
const first = snapshot([glyph(10, 4), { ...glyph(20, 5), glyphKey: 'missing' }, glyph(40, 6)])
const second = snapshot([glyph(0, 1), glyph(16, 2)], 80, 40)

function placementTransform(
  geometry: ReturnType<typeof createBatchedGlyphGeometry>['geometry'],
  index: number,
) {
  const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
  const array = transforms.array as Float32Array
  const at = index * 8
  return Array.from(array.subarray(at, at + 8))
}

function bruteForceCornerBox(
  snap: DomLayoutSnapshot,
  minZ: number,
  maxZ: number,
  padding: number,
  placement: BatchedGlyphPlacement,
): Box3 {
  const [px, py, pz] = placement.position ?? [0, 0, 0]
  const scale = placement.scale ?? 1
  const q = placement.quaternion ?? [0, 0, 0, 1]
  const len = Math.hypot(q[0], q[1], q[2], q[3])
  const qx = q[0] / len
  const qy = q[1] / len
  const qz = q[2] / len
  const qw = q[3] / len
  const box = new Box3()
  const cornerVec = new Vector3()
  for (let corner = 0; corner < 8; corner++) {
    const x = (corner & 1 ? snap.width + padding : -padding) * scale
    const y = (corner & 2 ? snap.height + padding : -padding) * scale
    const z = (corner & 4 ? maxZ + padding : minZ - padding) * scale
    const tx = 2 * (qy * z - qz * y)
    const ty = 2 * (qz * x - qx * z)
    const tz = 2 * (qx * y - qy * x)
    cornerVec.set(
      x + qw * tx + (qy * tz - qz * ty) + px,
      y + qw * ty + (qz * tx - qx * tz) + py,
      z + qw * tz + (qx * ty - qy * tx) + pz,
    )
    box.expandByPoint(cornerVec)
  }
  return box
}

describe('batched glyph geometry', () => {
  it("concatenates the texts' glyphs and indexes each instance into per-text transforms", () => {
    const batch = createBatchedGlyphGeometry(
      [first, second],
      atlas,
      [{ position: [10, 20, 3] }, { position: [-5, 0, 0], scale: 2 }],
      0,
      { omitUnclipped: false, omitZeroMeta: false },
    )
    const a = createGlyphGeometry(first, atlas, 0)
    const b = createGlyphGeometry(second, atlas, 0)
    const aCount = a.geometry.instanceCount
    const bCount = b.geometry.instanceCount
    expect(aCount).toBe(2)
    expect(bCount).toBe(2)
    expect(batch.geometry.instanceCount).toBe(aCount + bCount)
    expect(batch.maxSequence).toBe(Math.max(a.maxSequence, b.maxSequence))

    for (const name of ['sdfRect', 'sdfUvRect', 'sdfClip', 'sdfColor', 'sdfMeta'] as const) {
      const batched = batch.geometry.getAttribute(name).array
      const firstText = a.geometry.getAttribute(name).array
      const secondText = b.geometry.getAttribute(name).array
      expect(Array.from(batched.subarray(0, firstText.length))).toEqual(Array.from(firstText))
      expect(
        Array.from(batched.subarray(firstText.length, firstText.length + secondText.length)),
      ).toEqual(Array.from(secondText))
    }

    const indices = batch.geometry.getAttribute('sdfGroupIndex')
    const transforms = batch.geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    expect(indices.itemSize).toBe(1)
    expect(indices.array).toBeInstanceOf(Uint32Array)
    expect(transforms.isStorageBufferAttribute).toBe(true)
    expect(transforms.itemSize).toBe(4)
    expect(transforms.count).toBe(4)

    for (let index = 0; index < aCount; index++) {
      expect(indices.getX(index)).toBe(0)
    }
    for (let index = aCount; index < aCount + bCount; index++) {
      expect(indices.getX(index)).toBe(1)
    }
    expect(placementTransform(batch.geometry, 0)).toEqual([10, 20, 3, 1, 0, 0, 0, 1])
    expect(placementTransform(batch.geometry, 1)).toEqual([-5, 0, 0, 2, 0, 0, 0, 1])
  })

  it('uploads a full transform when a translation resets rotation or scale', () => {
    const { geometry } = createBatchedGlyphGeometry([first], atlas, [{ scale: 2 }])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    updateBatchedGlyphPlacement(geometry, 0, { position: [10, 0, 0] })
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 8 }])
    geometry.dispose()
  })

  it('normalizes a placement quaternion', () => {
    const { geometry } = createBatchedGlyphGeometry([second], atlas, [{ quaternion: [0, 0, 0, 4] }])
    const [, , , , qx, qy, qz, qw] = placementTransform(geometry, 0)
    expect(qw).toBeCloseTo(1)
    expect(qx).toBeCloseTo(0)
    expect(qy).toBeCloseTo(0)
    expect(qz).toBeCloseTo(0)
  })

  it('moves one text without touching the others and coalesces per-frame upload ranges', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second], atlas, [{}, {}])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [100, 0, 0] })).toBe(true)
    expect(placementTransform(geometry, 0)).toEqual([0, 0, 0, 1, 0, 0, 0, 1])
    expect(placementTransform(geometry, 1)).toEqual([100, 0, 0, 1, 0, 0, 0, 1])
    expect(transforms.updateRanges).toEqual([{ start: 8, count: 3 }])
    expect(transforms.version).toBe(1)

    // Three retains pre-draw ranges on its initial upload. A new write must invalidate that upload.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [5, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 11 }])
    expect(transforms.version).toBe(2)

    // Unchanged placement skips dirtying the buffer.
    transforms.clearUpdateRanges()
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [5, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([])

    // Not a batch, or outside it.
    expect(updateBatchedGlyphPlacement(createGlyphGeometry(first, atlas, 0).geometry, 0, {})).toBe(
      false,
    )
    expect(updateBatchedGlyphPlacement(geometry, 2, {})).toBe(false)
    expect(updateBatchedGlyphPlacement(geometry, -1, {})).toBe(false)
  })

  it('skips uploads and leaves bounds uncorrupted when moving an empty text', () => {
    const { geometry } = createBatchedGlyphGeometry([first, snapshot([], 500, 300)], atlas, [
      { position: [10, 20, 0] },
      {},
    ])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const initialMin = geometry.boundingBox!.min.clone()
    const initialMax = geometry.boundingBox!.max.clone()
    const initialRadius = geometry.boundingSphere!.radius

    expect(
      updateBatchedGlyphPlacement(geometry, 1, { position: [5000, -4000, 100], scale: 10 }),
    ).toBe(true)
    expect(transforms.updateRanges).toEqual([])
    expect(geometry.boundingBox!.min.toArray()).toEqual(initialMin.toArray())
    expect(geometry.boundingBox!.max.toArray()).toEqual(initialMax.toArray())
    expect(geometry.boundingSphere!.radius).toBe(initialRadius)
  })

  it('bounds every placed text and matches exact rotated/scaled AABB corners', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second], atlas, [
      { position: [1000, 0, 0] },
      { scale: 2 },
    ])
    expect(geometry.boundingBox!.max.x).toBeGreaterThanOrEqual(1000 + first.width)
    expect(geometry.boundingBox!.max.y).toBeGreaterThanOrEqual(2 * second.height)
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    updateBatchedGlyphPlacement(geometry, 1, { position: [-2000, 0, 0] })
    expect(geometry.boundingBox!.min.x).toBeLessThanOrEqual(-2000)
    expect(refitBatchedGlyphBounds(geometry)).toBe(true)
    expect(geometry.boundingBox!.min.x).toBeLessThanOrEqual(-2000)
    expect(refitBatchedGlyphBounds(createGlyphGeometry(first, atlas, 0).geometry)).toBe(false)

    // Compare Arvo rotated-AABB against brute-force 8-corner transformation, including negative scale.
    const placements: BatchedGlyphPlacement[] = [
      { position: [12, -34, 56], quaternion: [0.3, -0.4, 0.5, 0.7], scale: 1.75 },
      { position: [-8, 19, -4], quaternion: [-0.2, 0.6, -0.1, 0.5], scale: -1.5 },
    ]
    const rotated = createBatchedGlyphGeometry([first, second], atlas, placements, 6)
    const expected = bruteForceCornerBox(first, 0, 2, 6, placements[0]!)
    expected.union(bruteForceCornerBox(second, 0, 2, 6, placements[1]!))
    for (let i = 0; i < 3; i++) {
      expect(rotated.geometry.boundingBox!.min.getComponent(i)).toBeCloseTo(
        expected.min.getComponent(i),
        4,
      )
      expect(rotated.geometry.boundingBox!.max.getComponent(i)).toBeCloseTo(
        expected.max.getComponent(i),
        4,
      )
    }
  })

  it('keeps one layout for the whole batch', () => {
    const switched: DomLayoutSnapshot = { ...second, sizeSwitched: true }
    const withSwitch = createBatchedGlyphGeometry([second, switched], atlas, [{}, {}])
    expect(withSwitch.geometry.getAttribute('sdfMeta').itemSize).toBe(3)
    const runMotion: DomLayoutSnapshot = { ...second, textShaping: 'browser' }
    const withRun = createBatchedGlyphGeometry([second, runMotion], atlas, [{}, {}])
    expect(withRun.geometry.getAttribute('sdfRunMotion').itemSize).toBe(3)
    expect(withRun.geometry.getAttribute('sdfTrim')).toBeUndefined()
  })

  it('rejects mismatched or invalid placements', () => {
    expect(() => createBatchedGlyphGeometry([first], atlas, [])).toThrow(RangeError)
    expect(() =>
      createBatchedGlyphGeometry([first], atlas, [{ position: [Number.NaN, 0, 0] }]),
    ).toThrow(RangeError)
    expect(() =>
      createBatchedGlyphGeometry([first], atlas, [{ quaternion: [0, 0, 0, 0] }]),
    ).toThrow(RangeError)
    const { geometry } = createBatchedGlyphGeometry([first], atlas, [{}])
    expect(() =>
      updateBatchedGlyphPlacement(geometry, 0, { scale: Number.POSITIVE_INFINITY }),
    ).toThrow(RangeError)
  })

  it('rejects placements that overflow float32 before changing transforms or bounds', () => {
    const position = [1e40, 0, 0] as const
    expect(() => createBatchedGlyphGeometry([first], atlas, [{ position }])).toThrow(RangeError)
    const { geometry } = createBatchedGlyphGeometry([first], atlas, [{}])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const box = geometry.boundingBox!.clone()
    for (const placement of [{ position }, { scale: 1e40 }]) {
      expect(() => updateBatchedGlyphPlacement(geometry, 0, placement)).toThrow(RangeError)
      expect(placementTransform(geometry, 0)).toEqual([0, 0, 0, 1, 0, 0, 0, 1])
      expect(transforms.version).toBe(0)
      expect(geometry.boundingBox!.equals(box)).toBe(true)
    }
    geometry.dispose()
  })

  it('builds an empty batch with a valid non-empty storage buffer', () => {
    const { geometry, maxSequence } = createBatchedGlyphGeometry([], atlas, [])
    expect(geometry.instanceCount).toBe(0)
    expect(maxSequence).toBe(0)
    expect(geometry.boundingBox!.isEmpty()).toBe(false)
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    expect(transforms.array.byteLength).toBeGreaterThan(0)
  })

  it('builds WGSL storage lookup only on batched geometries and binds distinct buffers per mesh', () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    const material = new SdfTextMaterial({
      atlas: atlas.texture,
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 8,
      motion: false,
      tone: false,
    })

    const buildFor = (geometry: ReturnType<typeof createGlyphGeometry>['geometry']) => {
      const mesh = new Mesh(geometry, material)
      const scene = new Scene()
      scene.add(mesh)
      const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera
        material: Material
        context: { material: Material }
        object: Mesh
        build(): void
        vertexShader: string
        updateNodes: { update(frame: { object: Mesh }): void }[]
        getBindings(): { bindings: { isStorageBuffer?: boolean; attribute?: unknown }[] }[]
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
      builder.material = material
      builder.context.material = material
      builder.build()
      return { mesh, builder }
    }

    // 1. Unbatched geometry emits zero group-transform storage/attribute nodes.
    const unbatched = createGlyphGeometry(first, atlas, 0).geometry
    const { builder: unbatchedBuilder } = buildFor(unbatched)
    expect(unbatchedBuilder.vertexShader).not.toContain('sdfGroupIndex')
    expect(unbatchedBuilder.vertexShader).not.toContain('sdfGroupTransforms')

    // 2. Same SdfTextMaterial shared with two batched geometries emits storage lookup and switches
    // `StorageBufferNode.value` per rendered mesh via `onObjectUpdate`.
    const batch1 = createBatchedGlyphGeometry([first], atlas, [{ position: [10, 0, 0] }]).geometry
    const batch2 = createBatchedGlyphGeometry([second], atlas, [{ position: [50, 0, 0] }]).geometry
    const { mesh: mesh1, builder: batch1Builder } = buildFor(batch1)
    expect(batch1Builder.vertexShader).toContain('sdfGroupIndex')
    expect(batch1Builder.vertexShader).toContain('sdfGroupTransforms')
    expect(batch1Builder.vertexShader).toMatch(/var<storage,\s*read>/)

    const storageBindings = batch1Builder
      .getBindings()
      .flatMap((g) => g.bindings)
      .filter((b) => b.isStorageBuffer)
    expect(storageBindings).toHaveLength(1)
    const storageBinding = storageBindings[0]!

    // Simulate Three.js `Nodes.updateForRender(renderObject)` running `onObjectUpdate` per mesh:
    const camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    const scene = new Scene()
    const runObjectUpdates = (object: Mesh) => {
      for (const node of batch1Builder.updateNodes) {
        if ((node as { updateType?: string }).updateType === 'object') {
          node.update({ object, camera, scene, renderer } as unknown as { object: Mesh })
        }
      }
    }
    runObjectUpdates(mesh1)
    expect(storageBinding.attribute).toBe(batch1.getAttribute('sdfGroupTransforms'))

    const mesh2 = new Mesh(batch2, material)
    runObjectUpdates(mesh2)
    expect(storageBinding.attribute).toBe(batch2.getAttribute('sdfGroupTransforms'))
    // Switch back to mesh1:
    runObjectUpdates(mesh1)
    expect(storageBinding.attribute).toBe(batch1.getAttribute('sdfGroupTransforms'))
  })

  it('disables Slug fast-clip bypass when rendering a batched geometry', () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    const curves = new StorageBufferAttribute(new Float32Array(12), 2)
    const rows = new StorageBufferAttribute(new Uint32Array([0, 1, 0, 0, 0, 0]), 1)
    const material = new SlugMaterial({
      curves: attributeStorage(curves, 'vec2').toReadOnly(),
      rows: attributeStorage(rows, 'uint').toReadOnly(),
      motion: false,
      tone: false,
    })

    const batch = createBatchedGlyphGeometry([first], atlas, [{ position: [25, 0, 0] }]).geometry
    // Add dummy Slug attributes required by SlugMaterial.
    const zero = new Float32Array(batch.instanceCount * 4)
    batch.setAttribute('windfoilBounds', batch.getAttribute('sdfRect'))
    batch.setAttribute(
      'windfoilBand',
      new (batch.getAttribute('sdfRect').constructor as typeof StorageBufferAttribute)(zero, 4),
    )

    const mesh = new Mesh(batch, material)
    const scene = new Scene()
    scene.add(mesh)
    const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
      scene: Scene
      camera: OrthographicCamera
      material: Material
      context: { material: Material }
      build(): void
      vertexShader: string
    }
    builder.scene = scene
    builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    builder.material = material
    builder.context.material = material
    builder.build()
    expect(builder.vertexShader).toContain('sdfGroupIndex')
    expect(builder.vertexShader).toContain('sdfGroupTransforms')

    const windfoil = new WindfoilMaterial({
      curves: attributeStorage(curves, 'vec2').toReadOnly(),
      rows: attributeStorage(rows, 'uint').toReadOnly(),
      motion: false,
      tone: false,
    })
    const wfMesh = new Mesh(batch, windfoil)
    const wfScene = new Scene()
    wfScene.add(wfMesh)
    const wfBuilder = new WGSLNodeBuilder(wfMesh, renderer) as unknown as typeof builder
    wfBuilder.scene = wfScene
    wfBuilder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    wfBuilder.material = windfoil
    wfBuilder.context.material = windfoil
    wfBuilder.build()
    expect(wfBuilder.vertexShader).toContain('sdfGroupIndex')
    expect(wfBuilder.vertexShader).toContain('sdfGroupTransforms')
  })

  it('omits sdfClip and constant-z sdfMeta automatically on zero-padding batches and keeps <= 8 vertex attributes', () => {
    const unclippedSnap = snapshot([glyph(10, 0), glyph(40, 1)], 200, 100)
    const { geometry } = createBatchedGlyphGeometry([unclippedSnap], atlas, [
      { position: [0, 0, 0] },
    ])
    expect(geometry.getAttribute('sdfClip')).toBeUndefined()
    expect(geometry.getAttribute('sdfMeta')).toBeUndefined()
    expect((geometry as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBe(2)
    expect(
      Object.keys(geometry.attributes).filter((k) => k !== 'sdfGroupTransforms').length,
    ).toBeLessThanOrEqual(8)

    // With omitZeroMeta: false or mixed z across glyphs, sdfMeta is retained.
    const mixedZ = snapshot([glyph(10, 0), { ...glyph(40, 1), z: 5 }], 200, 100)
    const mixedBatch = createBatchedGlyphGeometry([mixedZ], atlas, [{}]).geometry
    expect(mixedBatch.getAttribute('sdfClip')).toBeUndefined()
    expect(mixedBatch.getAttribute('sdfMeta')).toBeDefined()
    expect((mixedBatch as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBeUndefined()

    const explicitMeta = createBatchedGlyphGeometry([unclippedSnap], atlas, [{}], 0, {
      omitZeroMeta: false,
    }).geometry
    expect(explicitMeta.getAttribute('sdfMeta')).toBeDefined()

    // Non-zero motionPadding retains sdfClip and sdfMeta by default.
    const paddedBatch = createBatchedGlyphGeometry([unclippedSnap], atlas, [{}], 4).geometry
    expect(paddedBatch.getAttribute('sdfClip')).toBeDefined()
    expect(paddedBatch.getAttribute('sdfMeta')).toBeDefined()

    // Clipped batch keeps sdfClip and still stays <= 8 non-storage attributes (7 instanced + position, normal skipped by SdfTextMaterial).
    const clippedBatch = createBatchedGlyphGeometry([second], atlas, [{}]).geometry
    expect(clippedBatch.getAttribute('sdfClip')).toBeDefined()
    const indices = clippedBatch.getAttribute('sdfGroupIndex')
    expect(indices.array).toBeInstanceOf(Uint32Array)

    // Empty leading snapshot followed by constant non-zero z keeps UNIFORM_DEPTH; cross-snapshot mixed z restores sdfMeta.
    const emptySnap = snapshot([], 0, 0)
    const zFiveSnap = snapshot([{ ...glyph(10, 0), z: 5 }], 200, 100)
    const emptyPlusConst = createBatchedGlyphGeometry([emptySnap, zFiveSnap], atlas, [
      {},
      {},
    ]).geometry
    expect(emptyPlusConst.getAttribute('sdfMeta')).toBeUndefined()
    expect((emptyPlusConst as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBe(5)
    expect(emptyPlusConst.instanceCount).toBe(1)

    const crossMixed = createBatchedGlyphGeometry([unclippedSnap, zFiveSnap], atlas, [
      {},
      {},
    ]).geometry
    expect(crossMixed.getAttribute('sdfMeta')).toBeDefined()
    expect([...crossMixed.getAttribute('sdfMeta').array]).toEqual([0, 2, 1, 2, 0, 5])
    expect((crossMixed as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBeUndefined()

    geometry.dispose()
    mixedBatch.dispose()
    explicitMeta.dispose()
    paddedBatch.dispose()
    clippedBatch.dispose()
    emptyPlusConst.dispose()
    crossMixed.dispose()
  })

  it('keeps boundingSphere accurate across burst translation-only placement updates', () => {
    const unclippedSnap = snapshot([glyph(10, 0)], 200, 100)
    const { geometry } = createBatchedGlyphGeometry([unclippedSnap, unclippedSnap], atlas, [
      { position: [0, 0, 0] },
      { position: [10, 0, 0] },
    ])
    const sqrtSpy = vi.spyOn(Math, 'sqrt')
    // Burst of 100 expanding translation-only moves should not recompute boundingSphere on each call.
    for (let step = 1; step <= 100; step++) {
      expect(
        updateBatchedGlyphPlacement(geometry, 1, { position: [10 + step * 5, step * 2, step] }),
      ).toBe(true)
    }
    expect(sqrtSpy).not.toHaveBeenCalled()
    // Reading boundingSphere recomputes it once accurately.
    const sphere = geometry.boundingSphere!
    expect(sqrtSpy).toHaveBeenCalledTimes(1)
    expect(sphere.center.x).toBeCloseTo((-0 + (510 + 200)) * 0.5, 4)
    expect(sphere.radius).toBeGreaterThan(300)
    // Subsequent read does not recompute when bounds have not grown.
    expect(geometry.boundingSphere!.radius).toBe(sphere.radius)
    expect(sqrtSpy).toHaveBeenCalledTimes(1)
    geometry.dispose()
  })

  it('reuses a single updateRange object across frames and preserves external version/range updates', () => {
    const unclippedSnap = snapshot([glyph(10, 0)], 200, 100)
    const { geometry } = createBatchedGlyphGeometry([unclippedSnap, unclippedSnap], atlas, [
      { position: [0, 0, 0] },
      { position: [20, 0, 0] },
    ])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute

    // Adjacent moves extend the batch's own range in place, without removing and replacing it.
    const splice = vi.spyOn(transforms.updateRanges, 'splice')
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [30, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toHaveLength(1)
    const pooledRange = transforms.updateRanges[0]!
    expect(pooledRange).toEqual({ start: 8, count: 3 })
    expect(transforms.version).toBe(1)

    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [5, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toHaveLength(1)
    expect(transforms.updateRanges[0]).toBe(pooledRange)
    expect(pooledRange).toEqual({ start: 0, count: 11 })
    expect(transforms.version).toBe(2)
    expect(splice).not.toHaveBeenCalled()
    splice.mockRestore()

    // Frame 2 after WebGPUBackend.updateAttribute clears updateRanges: same object reference is reused!
    transforms.clearUpdateRanges()
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [35, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toHaveLength(1)
    expect(transforms.updateRanges[0]).toBe(pooledRange)
    expect(pooledRange).toEqual({ start: 8, count: 3 })
    expect(transforms.version).toBe(3)

    // External caller bumps attr.needsUpdate = true with empty updateRanges: uploads whole buffer via pooled range.
    transforms.clearUpdateRanges()
    transforms.needsUpdate = true
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [40, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toHaveLength(1)
    expect(transforms.updateRanges[0]).toBe(pooledRange)
    expect(pooledRange).toEqual({ start: 0, count: transforms.array.length })

    // External caller pushes a custom updateRange: safely coalesces, then returns to pooled object next frame.
    transforms.clearUpdateRanges()
    transforms.addUpdateRange(0, 4)
    const external = transforms.updateRanges[0]!
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [45, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 11 }])
    expect(external).toEqual({ start: 0, count: 4 })

    transforms.clearUpdateRanges()
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [6, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toHaveLength(1)
    expect(transforms.updateRanges[0]).toBe(pooledRange)
    expect(pooledRange).toEqual({ start: 0, count: 3 })

    geometry.dispose()
  })

  it('handles Vector3-like position objects, envelope checks, swapped boxes, and refit resync', () => {
    const unclippedSnap = snapshot([glyph(10, 0)], 200, 100)
    const { geometry } = createBatchedGlyphGeometry([unclippedSnap, unclippedSnap], atlas, [
      { position: [0, 0, 0] },
      { position: [500, 0, 0] },
    ])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const sqrtSpy = vi.spyOn(Math, 'sqrt')

    // Move text 0 inside the existing [0..700] x [0..100] envelope via { x, y, z }: no sphere dirtying.
    expect(
      updateBatchedGlyphPlacement(geometry, 0, {
        position: new Vector3(100, 0, 0) as unknown as readonly [number, number, number],
      }),
    ).toBe(true)
    expect(placementTransform(geometry, 0)).toEqual([100, 0, 0, 1, 0, 0, 0, 1])
    expect(geometry.boundingSphere).not.toBeNull()
    expect(sqrtSpy).not.toHaveBeenCalled()

    // Non-finite { x, y, z } throws RangeError.
    expect(() =>
      updateBatchedGlyphPlacement(geometry, 0, {
        position: { x: Number.NaN, y: 0, z: 0 } as unknown as readonly [number, number, number],
      }),
    ).toThrow(RangeError)

    // Refit tightens bounds to [100..700]; moving text 0 back to [0, 0, 0] must expand and dirty sphere.
    expect(refitBatchedGlyphBounds(geometry)).toBe(true)
    expect(geometry.boundingBox!.min.x).toBe(100)
    sqrtSpy.mockClear()
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [0, 0, 0] })).toBe(true)
    expect(geometry.boundingBox!.min.x).toBe(0)
    expect(geometry.boundingSphere).not.toBeNull()
    expect(sqrtSpy).toHaveBeenCalledTimes(1)

    // External swap of geometry.boundingBox triggers expandTextBounds fallback and resyncs cache.
    geometry.boundingBox = new Box3(new Vector3(0, 0, 0), new Vector3(1, 1, 1))
    transforms.clearUpdateRanges()
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [600, 10, 0] })).toBe(true)
    expect(geometry.boundingBox.max.x).toBe(800)
    expect(geometry.boundingBox.max.y).toBe(110)

    // Scaled placement on index 0 falls back to resolvePlacement and keeps bounds accurate.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [0, 0, 0], scale: 2 })).toBe(true)
    expect(geometry.boundingBox.max.y).toBe(200)
    expect(placementTransform(geometry, 0)[3]).toBe(2)

    geometry.dispose()
  })

  it('rejects non-integer, NaN, infinite, negative, out-of-range, and non-number indices identically', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second], atlas, [{}, {}])
    for (const bad of [
      Number.NaN,
      0.5,
      -0.5,
      -1,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      2 ** 32,
      2,
      undefined,
      null,
      '0',
      {},
      true,
    ]) {
      expect(updateBatchedGlyphPlacement(geometry, bad as number, { position: [1, 2, 3] })).toBe(
        false,
      )
    }
    expect(updateBatchedGlyphPlacement(geometry, -0, { position: [7, 8, 9] })).toBe(true)
    expect(placementTransform(geometry, 0)).toEqual([7, 8, 9, 1, 0, 0, 0, 1])

    const empty = createBatchedGlyphGeometry([], atlas, []).geometry
    expect(updateBatchedGlyphPlacement(empty, 0, { position: [1, 2, 3] })).toBe(false)
    expect(updateBatchedGlyphPlacement(empty, -1, { position: [1, 2, 3] })).toBe(false)

    geometry.dispose()
    empty.dispose()
  })

  it('maintains conservative envelope, heterogeneous sizes, z bounds, negative scale, and refit resync', () => {
    const deepA = snapshot([{ ...glyph(10, 0), z: -3 }], 200, 100)
    const deepB = snapshot([{ ...glyph(0, 1), z: 4 }], 50, 20)
    const { geometry } = createBatchedGlyphGeometry([deepA, deepB], atlas, [
      { position: [0, 0, 0] },
      { position: [500, 0, 0] },
    ])
    // Initial bounds: x in [0, 550], y in [0, 100], z in [-3, 4].
    // Conservative envelope: maxLocalW=200, maxLocalH=100, minLocalZ=-3, maxLocalZ=4 ->
    // safeMinZ = -3 - (-3) = 0, safeMaxX = 550 - 200 = 350, safeMaxY = 100 - 100 = 0, safeMaxZ = 4 - 4 = 0.
    expect(geometry.boundingBox!.min.toArray()).toEqual([0, 0, -3])
    expect(geometry.boundingBox!.max.toArray()).toEqual([550, 100, 4])

    const sqrtSpy = vi.spyOn(Math, 'sqrt')

    // Move smaller text 1 outside safeMaxX (400 > 350) yet within actual maxX (400 + 50 = 450 <= 550):
    // must NOT expand box or dirty boundingSphere.
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [400, 0, 0] })).toBe(true)
    expect(geometry.boundingBox!.max.x).toBe(550)
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    expect(sqrtSpy).not.toHaveBeenCalled()

    // Move smaller text 1 past actual maxX (520 + 50 = 570 > 550): grows maxX and updates safeMaxX=370.
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [520, 0, 0] })).toBe(true)
    expect(geometry.boundingBox!.max.x).toBe(570)
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    expect(sqrtSpy).toHaveBeenCalledTimes(1)
    sqrtSpy.mockClear()

    // Now text 0 moving to x=370 sits on exact safeMaxX boundary (370 + 200 = 570): fast path, no sphere dirty.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [370, 0, 0] })).toBe(true)
    expect(geometry.boundingBox!.max.x).toBe(570)
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    expect(sqrtSpy).not.toHaveBeenCalled()

    // Moving z below safeMinZ (fz=-2 -> z0=-5 < -3) and above safeMaxZ (fz=3 -> z1=7 > 4) grows z bounds.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [370, 0, -2] })).toBe(true)
    expect(geometry.boundingBox!.min.z).toBe(-5)
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [520, 0, 3] })).toBe(true)
    expect(geometry.boundingBox!.max.z).toBe(7)
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    expect(sqrtSpy).toHaveBeenCalledTimes(1)
    sqrtSpy.mockClear()

    // Negative scale clears allUnitIdentity and updates bounds via expandTextBounds + syncBatchedBoxCache.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [10, 10, 0], scale: -2 })).toBe(
      true,
    )
    expect(geometry.boundingBox!.min.x).toBe(-390)
    expect(geometry.boundingBox!.min.y).toBe(-190)

    // Remaining unit-identity text 1 still translates accurately via fast path.
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [100, 20, 0] })).toBe(true)
    expect(placementTransform(geometry, 1)).toEqual([100, 20, 0, 1, 0, 0, 0, 1])

    // Refit tightens bounds and resyncs safe* envelope; subsequent move outside tightened box expands it.
    expect(refitBatchedGlyphBounds(geometry)).toBe(true)
    expect(geometry.boundingBox!.max.x).toBe(150)
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [200, 20, 0] })).toBe(true)
    expect(geometry.boundingBox!.max.x).toBe(250)

    geometry.dispose()
  })

  it('merges dirty ranges <= 1024 B, preserves disjoint ranges > 1024 B up to 8, and coalesces > 8', async () => {
    const { BufferAttribute } = await import('three/webgpu')
    const { flushAttributeUpdate } = await import('../src/text/geometryUtils.js')

    const attr = new BufferAttribute(new Float32Array(4096 * 4), 4) // 16 B per vec4, gap limit = 256 floats
    // Gap = 200 floats = 800 B <= 1024 B -> merges to 1 range
    flushAttributeUpdate(attr, 0, 16)
    flushAttributeUpdate(attr, 216, 232)
    expect(attr.updateRanges).toEqual([{ start: 0, count: 232 }])

    // Gap = 300 floats = 1200 B > 1024 B -> stays 2 disjoint ranges
    attr.clearUpdateRanges()
    flushAttributeUpdate(attr, 0, 16)
    flushAttributeUpdate(attr, 316, 332)
    expect(attr.updateRanges).toEqual([
      { start: 0, count: 16 },
      { start: 316, count: 16 },
    ])

    // > 8 disjoint islands (> 1024 B apart): 8 islands stay separate, 9th coalesces existing 8+1 -> 1 span!
    attr.clearUpdateRanges()
    for (let i = 0; i < 8; i++) {
      flushAttributeUpdate(attr, i * 320, i * 320 + 8)
    }
    expect(attr.updateRanges).toHaveLength(8)
    flushAttributeUpdate(attr, 8 * 320, 8 * 320 + 8)
    expect(attr.updateRanges).toEqual([{ start: 0, count: 8 * 320 + 8 }])

    // StorageBufferAttribute gap-aware multi-range upload via updateBatchedGlyphPlacement (> 1024 B apart)
    const count = 9 * 39
    const texts = Array.from({ length: count }, () => first)
    const placements = Array.from({ length: count }, (_, i) => ({
      position: [i * 100, 0, 0] as const,
    }))
    const { geometry } = createBatchedGlyphGeometry(texts, atlas, placements)
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    transforms.clearUpdateRanges()
    // Index 0 (floats 0..8) and index 39 (floats 312..320) have gap 304 floats = 1216 B > 1024 B -> 2 ranges!
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [5, 0, 0] })).toBe(true)
    const pooled = transforms.updateRanges[0]!
    expect(updateBatchedGlyphPlacement(geometry, 39, { position: [3905, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([
      { start: 0, count: 3 },
      { start: 39 * 8, count: 3 },
    ])
    // The ninth scattered edit collapses the ranges. Subsequent moves inside that
    // span should use the same object, just as consecutive moves do.
    for (let i = 2; i <= 8; i++) {
      updateBatchedGlyphPlacement(geometry, i * 39, { position: [i, 5, 0] })
    }
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 8 * 39 * 8 + 3 }])
    expect(transforms.updateRanges[0]).toBe(pooled)
    updateBatchedGlyphPlacement(geometry, 4, { position: [10, 5, 0] })
    expect(transforms.updateRanges[0]).toBe(pooled)
    geometry.dispose()
  })

  it('updates sdfColor exclusively on colorOnly and ref-skips untouched delta=0 spans in updateIncrementalGlyphContent', async () => {
    const { createGlyphGeometry } = await import('../src/text/glyphGeometry.js')
    const { updateIncrementalGlyphContent } = await import('../src/text/glyphUpdates.js')

    const baseGlyphs = Array.from({ length: 120 }, (_, i) => ({
      ...glyph(i * 12, i),
      color: [0.2, 0.4, 0.6, 1] as const,
      clip: [0, 0, 2000, 100] as const,
      z: 0,
    }))
    const initial = snapshot(baseGlyphs, 2000, 100)
    const { geometry } = createGlyphGeometry(initial, atlas, 18)

    const rectAttr = geometry.getAttribute('sdfRect') as {
      clearUpdateRanges: () => void
      updateRanges: { start: number; count: number }[]
    }
    const colorAttr = geometry.getAttribute('sdfColor') as {
      clearUpdateRanges: () => void
      updateRanges: { start: number; count: number }[]
      array: Uint8Array
    }
    const uvAttr = geometry.getAttribute('sdfUvRect') as {
      clearUpdateRanges: () => void
      updateRanges: { start: number; count: number }[]
    }
    const metaAttr = geometry.getAttribute('sdfMeta') as {
      clearUpdateRanges: () => void
      updateRanges: { start: number; count: number }[]
    }
    const clearAll = () => {
      rectAttr.clearUpdateRanges()
      colorAttr.clearUpdateRanges()
      uvAttr.clearUpdateRanges()
      metaAttr.clearUpdateRanges()
    }

    // 1) Color-only upload writes ONLY sdfColor in [10..15)
    const recolored = snapshot(
      baseGlyphs.map((g, i) => (i >= 10 && i < 15 ? { ...g, color: [1, 0, 0.5, 1] as const } : g)),
      2000,
      100,
    )
    const boxBefore = geometry.boundingBox!.clone()
    clearAll()
    expect(
      updateIncrementalGlyphContent(geometry, {
        snapshot: recolored,
        atlas,
        motionPadding: 18,
        dirtyStart: 10,
        dirtyOldEnd: 15,
        dirtyNewEnd: 15,
        prevCount: 120,
        newCount: 120,
        colorOnly: true,
      }),
    ).not.toBeNull()
    expect(colorAttr.updateRanges).toEqual([{ start: 10 * 4, count: 5 * 4 }])
    expect(rectAttr.updateRanges).toHaveLength(0)
    expect(uvAttr.updateRanges).toHaveLength(0)
    expect(metaAttr.updateRanges).toHaveLength(0)
    expect(geometry.boundingBox).toEqual(boxBefore)
    expect(colorAttr.array[10 * 4]).toBe(255)
    expect(colorAttr.array[10 * 4 + 1]).toBe(0)

    // 2) delta === 0 prevGlyphs ref-skipping on disjoint dirty blocks separated by > 1024 B
    const disjointGlyphs = recolored.glyphs.map((g, i) =>
      i < 2 || (i >= 110 && i < 112) ? { ...g, originX: g.originX + 3 } : g,
    )
    const disjointSnap = snapshot(disjointGlyphs, 2000, 100)
    clearAll()
    const seq = updateIncrementalGlyphContent(geometry, {
      snapshot: disjointSnap,
      atlas,
      motionPadding: 18,
      dirtyStart: 0,
      dirtyOldEnd: 112,
      dirtyNewEnd: 112,
      prevCount: 120,
      newCount: 120,
      constZ: 0,
    })
    expect(seq).not.toBeNull()
    expect(rectAttr.updateRanges).toEqual([
      { start: 0, count: 2 * 4 },
      { start: 110 * 4, count: 2 * 4 },
    ])

    geometry.dispose()
  })

  it('restricts SPD mipmaps on dirtyRect and skips DataTexture staging when targetGpu is absent', async () => {
    const { encodeSpdMips } = await import('../src/atlas/gpuMipmaps.js')
    const { encodeGpuColorBleedPatch } = await import('../src/atlas/gpuColorBleed.js')
    const { applyDataTextureRuns } = await import('../src/atlas/appendAtlas.js')
    const { DataTexture, RGBAFormat, UnsignedByteType } = await import('three/webgpu')

    const dispatches: { x: number; y: number }[] = []
    const uploadTexSpy = vi.fn(() => ({
      createView: () => ({}),
      destroy: vi.fn(),
    }))
    const createTexSpy = vi.fn()
    const device = {
      queue: {
        writeBuffer: vi.fn(),
        writeTexture: vi.fn(),
      },
      createShaderModule: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createBindGroup: () => ({}),
      createTexture: createTexSpy,
    } as unknown as GPUDevice
    const spd = {
      pipeline: {},
      layout: {},
      sampler: {},
      dummyViews: [{}, {}, {}, {}],
    }
    const pool = {
      ringAlloc: () => ({ buffer: { destroy: vi.fn() }, offset: 0 }),
      uploadTexture: uploadTexSpy,
      buffer: () => ({ destroy: vi.fn() }),
    }
    const passMock = {
      setPipeline: vi.fn(),
      setBindGroup: vi.fn(),
      dispatchWorkgroups: (x: number, y: number) => {
        dispatches.push({ x, y })
      },
      draw: vi.fn(),
      end: vi.fn(),
    }
    const encoder = {
      beginComputePass: () => passMock,
      beginRenderPass: () => passMock,
      copyTextureToTexture: vi.fn(),
    } as unknown as GPUCommandEncoder
    const tex = {
      createView: () => ({}),
    } as unknown as GPUTexture
    encodeSpdMips(
      device as unknown as Parameters<typeof encodeSpdMips>[0],
      encoder as unknown as Parameters<typeof encodeSpdMips>[1],
      tex,
      512,
      512,
      10,
      spd as never,
      pool,
      {
        x0: 0,
        y0: 0,
        x1: 64,
        y1: 64,
      },
    )
    // Full 512x512 needs 16x16=256 workgroups on k=1 (32 texels/wg); dirtyRect 0..64 needs 2x2=4!
    expect(dispatches[0]!.x).toBe(2)
    expect(dispatches[0]!.y).toBe(2)
    expect(dispatches.length).toBeGreaterThan(1)

    // encodeGpuColorBleedPatch pools patchTex via pool.uploadTexture instead of device.createTexture
    const transient: { destroy(): void }[] = []
    encodeGpuColorBleedPatch(
      device as never,
      encoder as never,
      {
        white: new Uint8ClampedArray(64 * 16 * 4),
        black: new Uint8ClampedArray(64 * 16 * 4),
        width: 64,
        height: 16,
        pxRange: 4,
      },
      pool as never,
      transient,
      tex,
      0,
      0,
      [{ x: 0, y: 0, top: 0, width: 16, height: 16 }],
      undefined,
    )
    expect(createTexSpy).not.toHaveBeenCalled()
    expect(uploadTexSpy).toHaveBeenCalledTimes(3) // patchTex, wTex, bTex
    expect(transient).toHaveLength(4) // and the seeds

    // applyDataTextureRuns skips new DataTexture + copyTextureToTexture when backend has no targetGpu yet
    const target = new DataTexture(
      new Uint8Array(64 * 64 * 4),
      64,
      64,
      RGBAFormat,
      UnsignedByteType,
    )
    const vBefore = target.version
    const copySpy = vi.fn()
    const webgpuRenderer = {
      backend: {
        get: () => undefined,
      },
      copyTextureToTexture: copySpy,
    } as unknown as WebGPURenderer
    const updated = applyDataTextureRuns(
      webgpuRenderer,
      target,
      new Uint8Array(16 * 16 * 4),
      16,
      16,
      [{ x: 0, y: 0, top: 0, width: 16, height: 16, glyphs: [] }],
      4,
      0,
      64,
      64,
      0,
    )
    expect(updated).toBe(true)
    expect(target.version).toBe(vBefore + 1)
    expect(copySpy).not.toHaveBeenCalled()
    target.dispose()
  })

  it('exercises live incremental DomSdf: reflowable hydration, parent-Element #dh, #nextDh concurrency, style colorOnly, and O(dirty) colorLayer stats', async () => {
    vi.useFakeTimers()
    const prevGetClientRects = Object.getOwnPropertyDescriptor(Range.prototype, 'getClientRects')
    const prevRangeBcr = Object.getOwnPropertyDescriptor(Range.prototype, 'getBoundingClientRect')
    const prevGetContext = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )
    const prevCanvas2d = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
    const prevOffscreen = Object.getOwnPropertyDescriptor(window, 'OffscreenCanvas')
    const prevFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    try {
      const { DomSdf } = await import('../src/dom/DomSdf.js')
      const { collectDomSnapshot } = await import('../src/dom/snapshot.js')
      const snapIncMod = await import('../src/dom/snapshotIncremental.js')
      const { hasIncrementalCache } = snapIncMod
      const appendMod = await import('../src/atlas/appendAtlas.js')
      const rasterizeMod = await import('../src/atlas/rasterize.js')
      const buildAtlasMod = await import('../src/atlas/buildAtlas.js')
      const { DataTexture, RGBAFormat, UnsignedByteType } = await import('three/webgpu')

      const measureCtx = {
        font: '',
        letterSpacing: '0px',
        wordSpacing: '0px',
        measureText: (t: string) => ({ width: t.length * 10 }),
      } as unknown as CanvasRenderingContext2D
      const boundGetContext = (() => measureCtx).bind(null)
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
        configurable: true,
        writable: true,
        value: boundGetContext,
      })
      Object.defineProperty(window, 'CanvasRenderingContext2D', {
        configurable: true,
        writable: true,
        value: vi.fn(),
      })
      Object.defineProperty(window, 'OffscreenCanvas', {
        configurable: true,
        writable: true,
        value: function () {
          return { getContext: boundGetContext }
        }.bind(null),
      })
      Object.defineProperty(document, 'fonts', {
        configurable: true,
        value: {
          status: 'loaded',
          size: 0,
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          [Symbol.iterator]: () => [].values(),
        },
      })

      const root = document.body.appendChild(document.createElement('div'))
      root.style.width = '400px'
      root.style.fontFamily = 'sans-serif'
      root.style.fontSize = '16px'
      root.style.lineHeight = '20px'
      root.style.color = 'rgb(255, 255, 255)'
      const p1 = root.appendChild(document.createElement('p'))
      p1.setAttribute('data-text-block', '')
      p1.textContent = 'hello'

      // Minimal DOM measurement stubs so real collectDomSnapshot + collectDomSnapshotIncremental work in jsdom.
      const box = (left: number, top: number, width: number, height: number) =>
        ({
          left,
          top,
          right: left + width,
          bottom: top + height,
          width,
          height,
          x: left,
          y: top,
          toJSON() {
            return {}
          },
        }) as DOMRect
      vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(() =>
        box(0, 0, 400, 20),
      )
      Object.defineProperty(Range.prototype, 'getClientRects', {
        configurable: true,
        writable: true,
        value: function (this: Range) {
          const len = Math.max(1, this.endOffset - this.startOffset)
          return [box(this.startOffset * 10, 0, len * 10, 20)] as unknown as DOMRectList
        },
      })
      Object.defineProperty(Range.prototype, 'getBoundingClientRect', {
        configurable: true,
        writable: true,
        value: function (this: Range) {
          const len = Math.max(1, this.endOffset - this.startOffset)
          return box(this.startOffset * 10, 0, len * 10, 20)
        },
      })

      // Shared atlas covering all characters used AND having a colorLayer so countSpanStats is exercised!
      const colorLayer = new DataTexture(new Uint8Array(64), 4, 4, RGBAFormat, UnsignedByteType)
      const sharedGlyphs = new Map(atlas.glyphs)
      const templateSlot = atlas.glyphs.values().next().value!
      const preview = collectDomSnapshot(root)
      const fontKey = preview.requests[0]!.font.key
      for (const ch of 'helowrdabcxyzv ') {
        sharedGlyphs.set(`${fontKey}\u0000${ch}`, {
          ...templateSlot,
          character: ch,
          fontKey,
          advance: 10,
        })
      }
      const sharedAtlas = {
        ...atlas,
        colorLayer,
        glyphs: sharedGlyphs,
      } as unknown as Parameters<typeof createBatchedGlyphGeometry>[1]

      const roCallbacks: ResizeObserverCallback[] = []
      vi.stubGlobal(
        'ResizeObserver',
        class {
          constructor(cb: ResizeObserverCallback) {
            roCallbacks.push(cb)
          }
          observe = vi.fn()
          disconnect = vi.fn()
        },
      )

      const rafQueue: FrameRequestCallback[] = []
      vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
        rafQueue.push(cb)
        return rafQueue.length
      })
      vi.spyOn(rasterizeMod, 'rasterizeGlyphAtlas').mockResolvedValue({
        glyphs: new Map(),
        canvas: { width: 0, height: 0 } as HTMLCanvasElement,
        width: 256,
        height: 256,
        bakeSize: 32,
        pxRange: 4,
      })
      vi.spyOn(buildAtlasMod, 'buildSdfAtlas').mockResolvedValueOnce({
        ...sharedAtlas,
        dispose: vi.fn(),
      })
      const gpu = {
        initialized: true,
        backend: { isWebGPUBackend: false },
      } as unknown as WebGPURenderer

      const domSdf = await DomSdf.create(gpu, root, {
        reflowable: true,
        motion: { mode: 'none' },
      })
      const snap1 = (domSdf as unknown as { snapshot: DomLayoutSnapshot }).snapshot
      expect(snap1).not.toBeNull()
      expect(snap1.blocks).toHaveLength(1)
      expect(snap1.glyphs).toHaveLength(5)

      // Advance 100ms timer so #hy(false) hydrates reflowable snapshot.
      await vi.advanceTimersByTimeAsync(100)
      await vi.dynamicImportSettled()
      expect(hasIncrementalCache(snap1)).toBe(true)

      // Edit p1 text via characterData (MutationObserver delivers record, runs #rr() in rAF).
      const incSpy = vi.spyOn(snapIncMod, 'collectDomSnapshotIncremental')
      p1.firstChild!.nodeValue = 'abcde'
      await Promise.resolve()
      expect(rafQueue.length).toBe(1)
      rafQueue.shift()!(16)
      await Promise.resolve()
      await Promise.resolve()

      const snap2 = (domSdf as unknown as { snapshot: DomLayoutSnapshot }).snapshot
      expect(snap2).not.toBe(snap1)
      expect(snapIncMod.isIncrementalSnapshot(snap2)).toBe(true)
      expect(domSdf.stats.glyphs).toBe(5)
      // Re-hydration for reflowable edit finished via queueMicrotask off the #rr() edit turn!
      expect(hasIncrementalCache(snap2)).toBe(true)

      // Concurrent mutation during in-flight rebuild is buffered into #nextDh (not dropped/poisoned):
      // Trigger an async appendGlyphs suspension mid-rebuild after DOM capture (via unseen 'q'),
      // mutate p1 -> 'vwxyz' while suspended, resolve append, and verify next rAF uses incremental #dh!
      let resolveAppend!: (patched: typeof sharedAtlas | null) => void
      const qKey = `${fontKey}\u0000q`
      const appendSpy = vi.spyOn(appendMod, 'appendGlyphs').mockImplementation(
        () =>
          new Promise((resolve) => {
            sharedGlyphs.set(qKey, { ...templateSlot, character: 'q', fontKey, advance: 10 })
            resolveAppend = resolve
          }),
      )
      p1.firstChild!.nodeValue = 'qbcde'
      await Promise.resolve()
      expect(rafQueue).toHaveLength(1)
      rafQueue.shift()!(20) // runs #rb up to `await appendGlyphs` with #inFlightGen active!
      await vi.waitFor(() => expect(appendSpy).toHaveBeenCalledOnce())

      // Concurrent mutation while #inFlightGen !== 0 buffers into #nextDh and queues rafQueue[0]:
      p1.firstChild!.nodeValue = 'vwxyz'
      await Promise.resolve()
      expect(rafQueue).toHaveLength(1)

      // Finish the in-flight append build; #nextDh -> #dh is promoted in finally:
      resolveAppend({ ...sharedAtlas, glyphs: new Map(sharedGlyphs) })
      await vi.waitFor(() =>
        expect(
          (domSdf as unknown as { snapshot: DomLayoutSnapshot }).snapshot.glyphs
            .map((g) => g.glyphKey.slice(-1))
            .join(''),
        ).toBe('qbcde'),
      )

      incSpy.mockClear()
      rafQueue.shift()!(24)
      await Promise.resolve()
      await Promise.resolve()
      const snap3 = (domSdf as unknown as { snapshot: DomLayoutSnapshot }).snapshot
      expect(snap3.glyphs.map((g) => g.glyphKey.slice(-1)).join('')).toBe('vwxyz')
      expect(incSpy).toHaveBeenCalledOnce()
      // #nextDh preserved Set([p1]) cleanly across the concurrent in-flight append without #dhInvalid poisoning!
      expect(Array.from(incSpy.mock.calls[0]![3] ?? [])).toEqual([p1])
      expect(hasIncrementalCache(snap3)).toBe(true)

      // Next mutation on hydrated snap3 runs purely incrementally:
      p1.firstChild!.nodeValue = 'abczz'
      await Promise.resolve()
      rafQueue.shift()!(28)
      await Promise.resolve()
      await Promise.resolve()
      const snap4 = (domSdf as unknown as { snapshot: DomLayoutSnapshot }).snapshot
      expect(snapIncMod.isIncrementalSnapshot(snap4)).toBe(true)

      // Style color attribute mutation uses 80ms debounce and triggers colorOnly path!
      const mesh = domSdf.children[0] as Mesh
      const rectAttr = mesh.geometry.getAttribute('sdfRect') as {
        clearUpdateRanges: () => void
        updateRanges: unknown[]
      }
      const colorAttr = mesh.geometry.getAttribute('sdfColor') as {
        clearUpdateRanges: () => void
        updateRanges: { start: number; count: number }[]
      }
      rectAttr.clearUpdateRanges()
      colorAttr.clearUpdateRanges()
      p1.style.color = 'rgb(0, 128, 255)'
      await Promise.resolve()
      // 80ms debounce calls #rr() directly on timeout (must NOT update before 80ms).
      await vi.advanceTimersByTimeAsync(79)
      expect(colorAttr.updateRanges).toHaveLength(0)
      await vi.advanceTimersByTimeAsync(1)
      await Promise.resolve()
      await Promise.resolve()

      expect(colorAttr.updateRanges.length).toBeGreaterThan(0)
      expect(rectAttr.updateRanges).toHaveLength(0)

      // Direct rebuild supersede still works (retains await Promise.resolve() on direct rebuild).
      const r1 = domSdf.rebuild()
      const r2 = domSdf.rebuild()
      await expect(r1).rejects.toMatchObject({ name: 'AbortError' })
      await r2

      expect(roCallbacks.length).toBe(1)
      domSdf.dispose()
      colorLayer.dispose()
    } finally {
      if (prevGetClientRects)
        Object.defineProperty(Range.prototype, 'getClientRects', prevGetClientRects)
      else delete (Range.prototype as { getClientRects?: unknown }).getClientRects
      if (prevRangeBcr)
        Object.defineProperty(Range.prototype, 'getBoundingClientRect', prevRangeBcr)
      else delete (Range.prototype as { getBoundingClientRect?: unknown }).getBoundingClientRect
      if (prevGetContext)
        Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', prevGetContext)
      if (prevCanvas2d) Object.defineProperty(window, 'CanvasRenderingContext2D', prevCanvas2d)
      else delete (window as { CanvasRenderingContext2D?: unknown }).CanvasRenderingContext2D
      if (prevOffscreen) Object.defineProperty(window, 'OffscreenCanvas', prevOffscreen)
      else delete (window as { OffscreenCanvas?: unknown }).OffscreenCanvas
      if (prevFonts) Object.defineProperty(document, 'fonts', prevFonts)
      else delete (document as { fonts?: unknown }).fonts
      vi.unstubAllGlobals()
      vi.restoreAllMocks()
      vi.useRealTimers()
    }
  })

  it('bulk-updates unit-identity positions and merges pending uploads', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second, second], atlas, [
      { position: [0, 0, 0] },
      { position: [200, 0, 0] },
      { position: [400, 0, 0] },
    ])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const sqrtSpy = vi.spyOn(Math, 'sqrt')

    // Prime a partial update, then expand the same pending range over the full buffer.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [1, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 3 }])
    const versionBefore = transforms.version

    // Positions inside safe envelope do not grow box or dirty boundingSphere.
    const pos = new Float32Array([10, 0, 0, 150, 0, 0, 280, 0, 0])
    expect(updateBatchedGlyphPositions(geometry, pos)).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 24 }])
    expect(transforms.version).toBe(versionBefore + 1)
    expect(placementTransform(geometry, 0)).toEqual([10, 0, 0, 1, 0, 0, 0, 1])
    expect(placementTransform(geometry, 1)).toEqual([150, 0, 0, 1, 0, 0, 0, 1])
    expect(placementTransform(geometry, 2)).toEqual([280, 0, 0, 1, 0, 0, 0, 1])
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    expect(sqrtSpy).not.toHaveBeenCalled()

    // Partial slice (startIndex + count) updates only target slots and expands bounds when exceeded.
    expect(updateBatchedGlyphPositions(geometry, [600, 80, 3], 1, 1)).toBe(true)
    expect(placementTransform(geometry, 0)).toEqual([10, 0, 0, 1, 0, 0, 0, 1])
    expect(placementTransform(geometry, 1)).toEqual([600, 80, 3, 1, 0, 0, 0, 1])
    expect(placementTransform(geometry, 2)).toEqual([280, 0, 0, 1, 0, 0, 0, 1])
    expect(geometry.boundingBox!.max.x).toBe(600 + second.width)
    expect(geometry.boundingBox!.max.y).toBe(80 + second.height)
    expect(geometry.boundingBox!.max.z).toBe(5)
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0)
    expect(sqrtSpy).toHaveBeenCalledTimes(1)

    // Subsequent updateBatchedGlyphPlacement in the same frame preserves full buffer upload.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [12, 20, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 24 }])

    // Resets non-unit scale/quaternion placements back to unit identity.
    expect(
      updateBatchedGlyphPlacement(geometry, 1, {
        position: [0, 0, 0],
        scale: 3,
        quaternion: [0, 0, 1, 1],
      }),
    ).toBe(true)
    expect(updateBatchedGlyphPositions(geometry, [5, 6, 7], 1, 1)).toBe(true)
    expect(placementTransform(geometry, 1)).toEqual([5, 6, 7, 1, 0, 0, 0, 1])
    // Full-range update restores allUnitIdentity fast path.
    expect(updateBatchedGlyphPositions(geometry, [0, 0, 0, 10, 0, 0, 20, 0, 0])).toBe(true)
    expect(placementTransform(geometry, 2)).toEqual([20, 0, 0, 1, 0, 0, 0, 1])

    // Validation & edge cases.
    expect(updateBatchedGlyphPositions(createGlyphGeometry(first, atlas, 0).geometry, pos)).toBe(
      false,
    )
    expect(updateBatchedGlyphPositions(geometry, [1, 2])).toBe(false)
    expect(updateBatchedGlyphPositions(geometry, [1, 2, 3], -1, 1)).toBe(false)
    expect(updateBatchedGlyphPositions(geometry, [1, 2, 3], 3, 1)).toBe(false)
    expect(updateBatchedGlyphPositions(geometry, [1, 2, 3], 0, 2)).toBe(false)
    expect(updateBatchedGlyphPositions(geometry, [1, 2, 3], 0, 0)).toBe(true)
    expect(() => updateBatchedGlyphPositions(geometry, [Number.NaN, 0, 0], 0, 1)).toThrow(
      RangeError,
    )

    // Empty-text batch skips dirtying transforms and preserves bounds.
    const emptyBatch = createBatchedGlyphGeometry([first, snapshot([], 500, 300)], atlas, [
      { position: [10, 20, 0] },
      {},
    ]).geometry
    const emptyTransforms = emptyBatch.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const minBefore = emptyBatch.boundingBox!.min.toArray()
    const maxBefore = emptyBatch.boundingBox!.max.toArray()
    expect(updateBatchedGlyphPositions(emptyBatch, [5000, -4000, 100], 1, 1)).toBe(true)
    expect(emptyTransforms.version).toBe(0)
    expect(emptyBatch.boundingBox!.min.toArray()).toEqual(minBefore)
    expect(emptyBatch.boundingBox!.max.toArray()).toEqual(maxBefore)

    emptyBatch.dispose()
    geometry.dispose()
  })

  it('uploads partial bulk writes as a single span and resumes narrow uploads after a draw', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second, first, second], atlas, [
      {},
      {},
      {},
      {},
    ])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    updateBatchedGlyphPositions(geometry, [10, 0, 0], 2)
    expect(transforms.updateRanges).toEqual([{ start: 16, count: 8 }])
    updateBatchedGlyphPositions(geometry, [20, 0, 0, 30, 0, 0], 0, 2)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 24 }])
    transforms.clearUpdateRanges()
    updateBatchedGlyphPositions(geometry, [40, 0, 0], 3)
    expect(transforms.updateRanges).toEqual([{ start: 24, count: 8 }])
    expect(() => updateBatchedGlyphPositions(geometry, [800, 0, 0, NaN, 0, 0], 0)).toThrow(
      RangeError,
    )
    expect(placementTransform(geometry, 0).slice(0, 3)).toEqual([800, 0, 0])
    expect(placementTransform(geometry, 1).slice(0, 3)).toEqual([30, 0, 0])
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 32 }])
    expect(geometry.boundingBox!.max.x).toBe(800 + first.width)
    geometry.dispose()
  })

  it.each([0, 18])('skips unchanged typed positions with %i px of motion padding', (pad) => {
    const count = 128
    const { geometry } = createBatchedGlyphGeometry(
      Array(count).fill(first),
      atlas,
      Array(count).fill({}),
      pad,
    )
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const xyz = Float32Array.from({ length: 3 * count }, (_, i) => i + 1)
    updateBatchedGlyphPositions(geometry, xyz)
    const version = transforms.version
    expect(transforms.updateRanges).toEqual([{ start: 0, count: count * 8 }])

    // A replay before the draw must retain pending changes. After the draw it is a no-op.
    updateBatchedGlyphPositions(geometry, xyz.slice())
    expect(transforms.updateRanges).toEqual([{ start: 0, count: count * 8 }])
    transforms.clearUpdateRanges()
    updateBatchedGlyphPositions(geometry, xyz)
    expect(transforms.version).toBe(version)
    expect(transforms.updateRanges).toEqual([])

    // The same packet may be edited in place, sliced or include a signed zero.
    xyz[3 * 64] = -0
    updateBatchedGlyphPositions(geometry, xyz.subarray(24), 8, count - 16)
    expect(transforms.updateRanges).toEqual([{ start: 64 * 8, count: 8 }])
    expect(placementTransform(geometry, 64)[0]).toBe(-0)
    transforms.clearUpdateRanges()
    xyz[3 * 64] = 0
    xyz[3 * 90 + 1] = NaN
    xyz[3 * 100] = 800
    expect(() => updateBatchedGlyphPositions(geometry, xyz)).toThrow(RangeError)
    expect(transforms.updateRanges).toEqual([{ start: 64 * 8, count: (90 - 64) * 8 }])
    expect(placementTransform(geometry, 64)[0]).toBe(0)
    expect(placementTransform(geometry, 100)[0]).toBe(301)

    // Restoring unit identity still matters when every XYZ component already matches.
    xyz[3 * 90 + 1] = 272
    xyz[3 * 100] = 301
    updateBatchedGlyphPlacement(geometry, 0, { position: [1, 2, 3], scale: 2 })
    transforms.clearUpdateRanges()
    updateBatchedGlyphPositions(geometry, xyz)
    expect(placementTransform(geometry, 0)[3]).toBe(1)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: count * 8 }])
    geometry.dispose()
  })

  it('keeps distant bulk edits separate, merges pending writes and caps upload ranges', () => {
    const { geometry } = createBatchedGlyphGeometry(
      Array(513).fill(first),
      atlas,
      Array(513).fill({}),
    )
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const ids = new Uint32Array([512, 0, 65, 64, 512])
    const xyz = Float32Array.from({ length: 15 }, (_, i) => i + 1)
    updateBatchedGlyphPositions(geometry, xyz, ids)
    expect(transforms.version).toBe(1)
    expect(placementTransform(geometry, 512).slice(0, 3)).toEqual([13, 14, 15])
    expect([...transforms.updateRanges].sort((a, b) => a.start - b.start)).toEqual([
      { start: 0, count: 3 },
      { start: 64 * 8, count: 11 },
      { start: 512 * 8, count: 3 },
    ])
    updateBatchedGlyphPositions(geometry, [3, 2, 1, 4, 5, 6], [66, 0])
    expect(transforms.version).toBe(2)
    expect(transforms.updateRanges).toContainEqual({ start: 64 * 8, count: 19 })
    transforms.clearUpdateRanges()

    // Flush only successful writes when a later position is invalid.
    xyz[6] = Infinity
    expect(() => updateBatchedGlyphPositions(geometry, xyz, ids)).toThrow(RangeError)
    expect(transforms.version).toBe(3)
    expect(transforms.updateRanges).toEqual([
      { start: 512 * 8, count: 3 },
      { start: 0, count: 3 },
    ])
    transforms.clearUpdateRanges()
    const scattered = Uint32Array.from({ length: 9 }, (_, i) => i * 64)
    const moves = new Float32Array(27).fill(7)
    updateBatchedGlyphPositions(geometry, moves, scattered, 8)
    expect(transforms.updateRanges).toHaveLength(8)
    expect(transforms.version).toBe(4)
    transforms.clearUpdateRanges()
    updateBatchedGlyphPositions(geometry, moves, scattered)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 512 * 8 + 3 }])
    transforms.clearUpdateRanges()
    transforms.needsUpdate = true
    updateBatchedGlyphPositions(geometry, moves, scattered, 8)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: transforms.array.length }])
    geometry.dispose()
  })

  it('bulk-writes scattered positions in packet order and keeps unselected transforms intact', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second, first, second], atlas, [
      {},
      {},
      { position: [100, 0, 0] },
      {},
    ])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const ids = new Uint32Array([3, 1, 3])
    const xyz = new Float32Array([400, 10, 2, 200, 30, -5, 300, 20, 4])
    expect(updateBatchedGlyphPositions(geometry, xyz, ids)).toBe(true)
    expect(placementTransform(geometry, 0).slice(0, 3)).toEqual([0, 0, 0])
    expect(placementTransform(geometry, 1).slice(0, 3)).toEqual([200, 30, -5])
    expect(placementTransform(geometry, 2).slice(0, 3)).toEqual([100, 0, 0])
    expect(placementTransform(geometry, 3).slice(0, 3)).toEqual([300, 20, 4])
    expect(transforms.updateRanges).toEqual([{ start: 8, count: 19 }])
    expect(transforms.version).toBe(1)
    expect(geometry.boundingBox!.max.x).toBeGreaterThanOrEqual(300 + second.width)
    expect(geometry.boundingBox!.min.z).toBeLessThanOrEqual(-5)
    expect(refitBatchedGlyphBounds(geometry)).toBe(true)
    expect(geometry.boundingBox!.max.x).toBe(300 + second.width)
    geometry.dispose()
  })

  it('validates index lists before modifying storage and flushes valid positions before a malformed triple', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second, first], atlas, [{}, {}, {}])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    const xyz = [200, 0, 0, 800, 0, 0]
    for (const ids of [[1, 3], [1, -1], [1, 0.5], [1, NaN], [1], [1, 2, 0]]) {
      expect(updateBatchedGlyphPositions(geometry, xyz, ids)).toBe(false)
    }
    expect(updateBatchedGlyphPositions(geometry, xyz, [1], 2)).toBe(false)
    expect(updateBatchedGlyphPositions(geometry, [], [])).toBe(true)
    expect(updateBatchedGlyphPositions(geometry, [], null as unknown as number[])).toBe(false)
    expect(transforms.version).toBe(0)
    expect(placementTransform(geometry, 1)[0]).toBe(0)
    expect(updateBatchedGlyphPositions(geometry, xyz, [2, 999], 1)).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 16, count: 3 }])
    transforms.clearUpdateRanges()
    expect(() => updateBatchedGlyphPositions(geometry, [700, 0, 0, 1, NaN, 0], [1, 0])).toThrow(
      RangeError,
    )
    expect(placementTransform(geometry, 0)[0]).toBe(0)
    expect(placementTransform(geometry, 1)[0]).toBe(700)
    expect(geometry.boundingBox!.max.x).toBe(700 + second.width)
    expect(transforms.updateRanges).toEqual([{ start: 8, count: 3 }])
    geometry.dispose()
  })

  it('applies the indices that were validated despite accessors or aliasing', () => {
    const { geometry } = createBatchedGlyphGeometry([first, second, first], atlas, [{}, {}, {}])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    let reads = 0
    const ids = {
      length: 1,
      get 0() {
        return ++reads === 1 ? 1 : 99
      },
    }
    expect(updateBatchedGlyphPositions(geometry, [300, 0, 0], ids)).toBe(true)
    expect(reads).toBe(1)
    expect(placementTransform(geometry, 1)[0]).toBe(300)
    expect(transforms.updateRanges).toEqual([{ start: 8, count: 3 }])
    transforms.clearUpdateRanges()

    // Both views start at the first transform. Moving label zero overwrites the second ID.
    const aliasedIds = new Uint32Array(transforms.array.buffer, transforms.array.byteOffset, 2)
    aliasedIds.set([0, 2])
    expect(
      updateBatchedGlyphPositions(geometry, new Float32Array([10, 20, 30, 400, 0, 0]), aliasedIds),
    ).toBe(true)
    expect(placementTransform(geometry, 2)[0]).toBe(400)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 19 }])
    // An indexed destination may also overwrite XYZ input belonging to a later label.
    const packed = transforms.array.subarray(6, 12)
    packed.set([0, 1, 70, 80, 90, 1])
    expect(updateBatchedGlyphPositions(geometry, packed, new Uint32Array([1, 0]))).toBe(true)
    expect(placementTransform(geometry, 0).slice(0, 3)).toEqual([80, 90, 1])
    geometry.dispose()
  })

  it('keeps the valid prefix synchronized when reading a position throws', () => {
    const error = new Error('position unavailable')
    const positions = {
      length: 6,
      0: 700,
      1: 0,
      2: 0,
      get 3(): number {
        throw error
      },
    }
    for (const target of [1, [1, 2]]) {
      const { geometry } = createBatchedGlyphGeometry([first, second, first], atlas, [{}, {}, {}])
      const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
      expect(() => updateBatchedGlyphPositions(geometry, positions, target)).toThrow(error)
      expect(placementTransform(geometry, 1)[0]).toBe(700)
      expect(placementTransform(geometry, 2)[0]).toBe(0)
      expect(transforms.updateRanges).toEqual([
        { start: 8, count: typeof target === 'number' ? 8 : 3 },
      ])
      expect(transforms.version).toBe(1)
      expect(geometry.boundingBox!.max.x).toBe(700 + second.width)
      expect(geometry.boundingSphere!.containsPoint(geometry.boundingBox!.max)).toBe(true)
      geometry.dispose()
    }
  })

  it('resets scattered rotations and scaling with padding while empty texts stay outside the bounds', () => {
    const { geometry } = createBatchedGlyphGeometry(
      [first, second, snapshot([], 200, 300)],
      atlas,
      [{ position: [20, 0, 0], scale: 2 }, { quaternion: [0, 0, 1, 1] }, {}],
      5,
    )
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    updateBatchedGlyphPositions(geometry, [5000, 0, 0], [2])
    expect(transforms.version).toBe(0)
    updateBatchedGlyphPositions(geometry, [400, 30, 20, 7000, 0, 0], [1, 2])
    expect(placementTransform(geometry, 0)[3]).toBe(2)
    expect(placementTransform(geometry, 1)).toEqual([400, 30, 20, 1, 0, 0, 0, 1])
    expect(geometry.boundingBox!.max.toArray()).toEqual([
      400 + second.width + 5,
      2 * (first.height + 5),
      27,
    ])
    expect(transforms.updateRanges).toEqual([{ start: 8, count: 8 }])
    geometry.dispose()
  })

  it('preserves tight padded bounds for mixed labels, repeated indices and a replaced box', () => {
    const padding = 18.12
    const small = snapshot([{ ...glyph(0, 0), z: -7 }], 30, 25)
    const { geometry } = createBatchedGlyphGeometry(
      [first, small, second],
      atlas,
      [{}, { position: [10, 10, 0] }, { position: [300, 40, 2] }],
      padding,
    )
    const initial = geometry.boundingBox!.clone()
    // The small label fits even where the largest label would protrude.
    updateBatchedGlyphPositions(geometry, [5, 10, 0, 340, 10, 0], [1, 1])
    expect(geometry.boundingBox).toEqual(initial)
    // The earlier write still expands the conservative box until the next refit.
    updateBatchedGlyphPositions(geometry, [-8, -12, -10, 20, 10, 0], [1, 1])
    expect(geometry.boundingBox!.min.toArray()).toEqual([
      -8 - padding,
      -12 - padding,
      -10 + (-7 - padding),
    ])
    refitBatchedGlyphBounds(geometry)
    expect(geometry.boundingBox).toEqual(initial)

    // The safe envelope cached for the previous box must not suppress this expansion.
    geometry.boundingBox = new Box3()
    updateBatchedGlyphPositions(geometry, [20, 10, 0], 1)
    expect(geometry.boundingBox.min.toArray()).toEqual([20 - padding, 10 - padding, -7 - padding])
    expect(geometry.boundingBox.max.toArray()).toEqual([
      20 + (small.width + padding),
      10 + (small.height + padding),
      padding, // The local depth interval also includes the baseline at z = 0.
    ])
    geometry.dispose()
  })

  it('expands bounds when a bulk translation resets a scaled placement', () => {
    const { geometry } = createBatchedGlyphGeometry([first], atlas, [{ scale: 0.5 }])
    expect(updateBatchedGlyphPositions(geometry, [500, 300, 20])).toBe(true)
    expect(geometry.boundingBox!.max.toArray()).toEqual([500 + first.width, 300 + first.height, 22])
    geometry.dispose()
  })

  it('skips dirtying in updateBatchedGlyphPlacement when sub-float32 changes round to stored float32', () => {
    const { geometry } = createBatchedGlyphGeometry([first], atlas, [{ position: [1.5, 2.5, 3.5] }])
    const transforms = geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
    expect(transforms.version).toBe(0)
    // Value within <1e-9 of 1.5 coerces to identical float32 bit pattern.
    expect(
      updateBatchedGlyphPlacement(geometry, 0, { position: [1.5 + 1e-12, 2.5 - 1e-12, 3.5] }),
    ).toBe(true)
    expect(transforms.updateRanges).toEqual([])
    expect(transforms.version).toBe(0)
    geometry.dispose()
  })
})
