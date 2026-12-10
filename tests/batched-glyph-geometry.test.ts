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
import { storage } from 'three/tsl'
import { afterEach, describe, expect, it, vi } from 'vitest'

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
      curves: storage(curves, 'vec2', curves.count).toReadOnly(),
      rows: storage(rows, 'uint', rows.count).toReadOnly(),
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
      curves: storage(curves, 'vec2', curves.count).toReadOnly(),
      rows: storage(rows, 'uint', rows.count).toReadOnly(),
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

    geometry.dispose()
    mixedBatch.dispose()
    explicitMeta.dispose()
    paddedBatch.dispose()
    clippedBatch.dispose()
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

    // Frame 1: first update allocates/pushes the pooled range object, second coalesces in place.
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
    expect(updateBatchedGlyphPlacement(geometry, 1, { position: [45, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 11 }])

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
