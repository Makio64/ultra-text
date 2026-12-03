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
    const batch = createBatchedGlyphGeometry([first, second], atlas, [
      { position: [10, 20, 3] },
      { position: [-5, 0, 0], scale: 2 },
    ])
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
    expect(transforms.updateRanges).toEqual([{ start: 8, count: 8 }])
    expect(transforms.version).toBe(1)

    // Subsequent update in the same frame merges into the single update range without bumping version.
    expect(updateBatchedGlyphPlacement(geometry, 0, { position: [5, 0, 0] })).toBe(true)
    expect(transforms.updateRanges).toEqual([{ start: 0, count: 16 }])
    expect(transforms.version).toBe(1)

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
})
