import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import {
  type BufferAttribute,
  DoubleSide,
  type Material,
  Mesh,
  MeshBasicNodeMaterial,
  type Node,
  OrthographicCamera,
  Scene,
  StorageBufferAttribute,
  Texture,
  WebGPUBackend,
  WebGPURenderer,
  WGSLNodeBuilder,
} from 'three/webgpu'
import {
  Fn,
  attribute,
  bitcast,
  max,
  float,
  uint,
  uvec4,
  varying,
  varyingProperty,
  vec2,
  vec3,
  vec4,
} from 'three/tsl'
import { describe, expect, it, vi } from 'vitest'

import type {
  DomLayoutSnapshot,
  FontStyleSnapshot,
  GlyphRequest,
  GlyphSlot,
  SdfAtlas,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
} from '../src/types.js'
import { createSlugCoverage } from '../src/slug/coverage.js'
import * as windfoilStorage from '../src/windfoil/storage.js'
import {
  precomputeVec4SlugGlyphBands,
  preprocessSlugGlyphs,
  preprocessSlugGlyphsBatch,
  SLUG_ROW_STRIDE,
  SLUG_TARGET_PIECES_PER_BAND,
  type PrecomputedSlugBands,
} from '../src/slug/preprocessCore.js'
import { SlugMaterial } from '../src/slug/SlugMaterial.js'
import { APPEND_FAST, buildStandaloneSlugBackend } from '../src/slug/standaloneRuntime.js'
import { buildSlugBackend } from '../src/slug/runtime.js'
import { parseTrueTypeFont } from '../src/slug/truetype.js'
import {
  UNIFORM_EM,
  createWindfoilGlyphGeometry,
  updateWindfoilGlyphGeometry,
} from '../src/windfoil/geometry.js'
import { createSlugStorage, createWindfoilStorage } from '../src/windfoil/storage.js'
import { createTracedOutlineProvider } from '../src/windfoil/tracedOutlines.js'
import { installFakeFonts, installFakeGlyphCanvas } from './helpers/fake-glyph-canvas.js'
import { drawInto } from './helpers/multi-target.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

const font = {
  key: 'test-font',
  canvasFont: '16px Test',
  family: 'Test',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 16,
} satisfies FontStyleSnapshot

function line(x0: number, y0: number, x1: number, y1: number): readonly number[] {
  return [x0, y0, (x0 + x1) / 2, (y0 + y1) / 2, x1, y1]
}

function outline(
  quadratics: ArrayLike<number>,
  bbox: WindfoilBoundingBox = [0, 0, 10, 10],
): WindfoilGlyphOutline {
  return {
    unitsPerEm: 1000,
    ascent: 800,
    descent: -200,
    bbox,
    quadratics,
  }
}

function rectangle(): readonly number[] {
  return [
    ...line(0, 0, 10, 0),
    ...line(10, 0, 10, 10),
    ...line(10, 10, 0, 10),
    ...line(0, 10, 0, 0),
  ]
}

function rendererHarness(webgpu = true): WebGPURenderer {
  const backend = (webgpu ? Object.create(WebGPUBackend.prototype) : {}) as {
    has(attribute: object): boolean
    destroyAttribute(attribute: BufferAttribute): void
  }
  Object.assign(backend, {
    has: vi.fn(() => true),
    destroyAttribute: vi.fn(),
  })
  return {
    backend,
    info: { destroyAttribute: vi.fn() },
    init: vi.fn(() => Promise.resolve()),
  } as unknown as WebGPURenderer
}

function snapshot(glyphKey = 'test-font\u0000A'): DomLayoutSnapshot {
  return {
    width: 100,
    height: 40,
    glyphs: [
      {
        glyphKey,
        fontSize: 20,
        originX: 4,
        lineBottom: 2,
        advance: 12,
        block: 0,
        breakBefore: 'none',
        clip: [0, 0, 100, 40],
        color: [1, 1, 1, 1],
        sequence: 0,
        z: 1,
      },
    ],
    rects: [],
    blocks: [
      {
        left: 0,
        firstBaseline: 20,
        linePitch: 24,
        width: 100,
        clip: [0, 0, 100, 40],
      },
    ],
    requests: [{ key: glyphKey, character: 'A', font }],
    atlasSignature: glyphKey,
    lineCount: 1,
  }
}

describe('Ultra-Slug preprocessing and runtime', () => {
  it('culls orthogonal degenerate segments and packs SoA [p1, p3] | [p2] bidirectional bands', () => {
    const request: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const prepared = preprocessSlugGlyphs([{ request, outline: outline(rectangle()) }], {
      targetPiecesPerBand: 2,
    })

    const header = prepared.glyphs.get(request.key)!
    expect(header).toBeDefined()
    expect(header.monotonePieceCount).toBe(4)

    // 1 horizontal band and 1 vertical band packed into bandCount (1 | (1 << 8) = 257).
    const hBandCount = header.bandCount & 0xff
    const vBandCount = header.bandCount >> 8
    expect(hBandCount).toBe(1)
    expect(vBandCount).toBe(1)
    expect(prepared.rows.length).toBe((hBandCount + vBandCount) * SLUG_ROW_STRIDE)

    // A 4-edge axis-aligned rectangle has 2 horizontal edges and 2 vertical edges:
    // - Horizontal band culls the 2 horizontal edges -> only 2 vertical edges remain!
    // - Vertical band culls the 2 vertical edges -> only 2 horizontal edges remain!
    // - Both bands are pure-linear (allLinear bit 14 = 1), so zero c2 vec4s are emitted.
    const hPacked = prepared.rows[0]!
    const hCurveStart = hPacked >>> 15
    const hAllLinear = (hPacked >>> 14) & 1
    const hCurveCount = hPacked & 0x3f
    expect(hCurveStart).toBe(0)
    expect(hAllLinear).toBe(1)
    expect(hCurveCount).toBe(2)

    const vPacked = prepared.rows[SLUG_ROW_STRIDE]!
    const vCurveStart = vPacked >>> 15
    const vAllLinear = (vPacked >>> 14) & 1
    const vCurveCount = vPacked & 0x3f
    expect(vCurveStart).toBe(2)
    expect(vAllLinear).toBe(1)
    expect(vCurveCount).toBe(2)

    // Horizontal band vec4f [c1, c3] layout (8 floats = 2 vec4f, zero c2 entries)
    expect(Array.from(prepared.curves.slice(0, 8))).toEqual([10, 0, 10, 10, 0, 10, 0, 0])
    // Vertical band in rotated frame (x', y') = (y, -x), vec4f [c1, c3] layout
    expect(Array.from(prepared.curves.slice(8, 16))).toEqual([10, -10, 10, -0, 0, -0, 0, -10])
    expect(prepared.curves.length).toBe(16)

    // Indented band [6, 0, 7, 10] inside bbox [0, 0, 10, 10] packs non-zero qMin (bits 6..9) and qMax (bits 10..13).
    const indented = [
      ...line(6, 0, 7, 0),
      ...line(7, 0, 7, 10),
      ...line(7, 10, 6, 10),
      ...line(6, 10, 6, 0),
    ]
    const indentedPrepared = preprocessSlugGlyphs(
      [{ request, outline: outline(indented, [0, 0, 10, 10]) }],
      { targetPiecesPerBand: 1 },
    )
    const indentedHRow = indentedPrepared.rows[0]!
    expect(indentedHRow & 0x3f).toBe(2)
    expect((indentedHRow >>> 6) & 0xf).toBeGreaterThan(0)
    expect((indentedHRow >>> 10) & 0xf).toBeGreaterThan(3)
  })

  it('keeps the first 63 curves in stable ray order for crowded bands', () => {
    const request: GlyphRequest = { key: 'bars', character: 'A', font }
    for (const curvedX of [0, 15]) {
      const strokes = Array.from({ length: 96 }, (_, i) => {
        const x = i % 16
        return x === curvedX
          ? [x, i, x + 0.5, i + 1, x + 0.5, i + 4]
          : [x, i, x + 0.25, i + 2, x + 0.5, i + 4]
      })
      const kept = [...strokes].sort((a, b) => b[0]! - a[0]!).slice(0, 63)
      for (const vec4Curves of [true, false]) {
        const packed = preprocessSlugGlyphs(
          [{ request, outline: outline(strokes.flat(), [0, 0, 15.5, 99]) }],
          { targetPiecesPerBand: 128, vec4Curves },
        )
        expect(packed.rows[0]! & 63).toBe(63)
        expect(Array.from(packed.curves.slice(0, 63 * 4))).toEqual(
          kept.flatMap((q) => [q[0], q[1], q[4], q[5]]),
        )
        const hasControls = !vec4Curves || curvedX === 15
        if (vec4Curves) expect(Boolean(packed.rows[0]! & 0x4000)).toBe(!hasControls)
        if (hasControls) {
          expect(Array.from(packed.curves.slice(63 * 4, 63 * 6))).toEqual(
            kept.flatMap((q) => [q[2], q[3]]),
          )
        }
      }
    }
  })

  it('builds a retained Slug backend, creates SlugMaterial & geometry, and disposes cleanly', async () => {
    const renderer = rendererHarness(true)
    const key = 'test-font\u0000A'
    const req: GlyphRequest = { key, character: 'A', font }
    const backend = await buildSlugBackend(
      renderer,
      [req],
      {
        outlineProvider: () => outline(rectangle()),
      },
      new AbortController().signal,
    )

    expect(backend).not.toBeNull()
    expect(backend!.kind).toBe('slug')
    expect(backend!.covers(key)).toBe(true)
    expect(backend!.primaryCovers(key)).toBe(true)

    const layout = snapshot(key)
    const { geometry, maxSequence } = backend!.createGeometry(layout, 18)
    expect(maxSequence).toBe(0)
    expect(backend!.contentFits(geometry, layout)).toBe(true)
    expect(backend!.updateGeometry(geometry, layout, 18)).toBe(0)

    const material = backend!.createMaterial({
      motion: false,
      maxSequence: 0,
      tone: false,
    })
    expect(material).toBeInstanceOf(SlugMaterial)

    geometry.dispose()
    material.dispose()
    backend!.dispose()
  })

  it('handles empty outlines and subdivides non-monotone quadratics across multiple bands', () => {
    const emptyReq: GlyphRequest = { key: 'test-font\u0000 ', character: ' ', font }
    const curveReq: GlyphRequest = { key: 'test-font\u0000S', character: 'S', font }
    // Arch with interior X and Y extrema: (0,0) -> control (12, 12) -> (4, 8), plus closing edges
    const arch = [0, 0, 12, 12, 4, 8, ...line(4, 8, 0, 8), ...line(0, 8, 0, 0)]
    const prepared = preprocessSlugGlyphs(
      [
        { request: emptyReq, outline: outline([], [0, 0, 0, 0]) },
        { request: curveReq, outline: outline(arch, [0, 0, 10, 10]) },
      ],
      { targetPiecesPerBand: 1 },
    )

    const emptyHeader = prepared.glyphs.get(emptyReq.key)!
    expect(emptyHeader.monotonePieceCount).toBe(0)
    expect(emptyHeader.bandCount).toBe(1 | (1 << 8))

    const curveHeader = prepared.glyphs.get(curveReq.key)!
    expect(curveHeader.monotonePieceCount).toBeGreaterThan(3)
    expect(curveHeader.bandCount & 0xff).toBeGreaterThan(1)
    expect(curveHeader.bandCount >> 8).toBeGreaterThan(1)
  })

  it('respects AbortSignal cancellation', () => {
    const controller = new AbortController()
    controller.abort()
    const request: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    expect(() =>
      preprocessSlugGlyphs([{ request, outline: outline(rectangle()) }], {
        signal: controller.signal,
      }),
    ).toThrow()
  })

  it('quantizes qMin and qMax across the full glyph span without multi-band saturation and enforces strict Float32 monotonicity', () => {
    const request: GlyphRequest = { key: 'test-font\u0000I', character: 'I', font }
    // Narrow vertical stem at x in [50, 75] inside a [0, 0, 100, 100] glyph bbox,
    // subdivided into 12 vertical pairs (24 active vertical pieces) so hBandCount = 24.
    const stem: number[] = []
    for (let i = 0; i < 12; i++) {
      const y0 = (i * 100) / 12
      const y1 = ((i + 1) * 100) / 12
      stem.push(75, y0, 75, y1 - 1e-4, 75, y1)
      stem.push(...line(50, y1, 50, y0))
    }
    stem.push(...line(50, 0, 75, 0), ...line(75, 100, 50, 100))
    const prepared = preprocessSlugGlyphs([{ request, outline: outline(stem, [0, 0, 100, 100]) }], {
      targetPiecesPerBand: 1,
    })

    const header = prepared.glyphs.get(request.key)!
    const hBandCount = header.bandCount & 0xff
    const vBandCount = header.bandCount >> 8
    expect(hBandCount).toBe(24)
    expect(vBandCount).toBe(2)

    // In horizontal band 0, uMin = 50 (50% of 100) and uMax = 75 (75% of 100, margin 25%).
    // Conservative full-span quantization (-1e-3 margin): qMin = floor((0.5 * 16) - 1e-3) = 7 (not saturated at 15!),
    // qMax = floor((0.25 * 16) - 1e-3) = 3 (not saturated at 15!).
    const hRow0 = prepared.rows[0]!
    const qMin = (hRow0 >>> 6) & 0xf
    const qMax = (hRow0 >>> 10) & 0xf
    expect(qMin).toBe(7)
    expect(qMax).toBe(3)

    // Verify all emitted vec4f [c1, c3] + packed [c2] control points satisfy min(c1, c3) <= c2 <= max(c1, c3) in Float32.
    expect(prepared.curves.length % 4).toBe(0)
    const totalBands = hBandCount + vBandCount
    for (let r = 0; r < totalBands; r++) {
      const packed = prepared.rows[r * SLUG_ROW_STRIDE]!
      const count = packed & 0x3f
      const allLinear = ((packed >>> 14) & 1) !== 0
      const curveStart = (packed >>> 15) * 4
      const c2Base = curveStart + count * 4
      for (let i = 0; i < count; i++) {
        const pairIdx = curveStart + i * 4
        const c1x = prepared.curves[pairIdx]!
        const c1y = prepared.curves[pairIdx + 1]!
        const c3x = prepared.curves[pairIdx + 2]!
        const c3y = prepared.curves[pairIdx + 3]!
        const c2Idx = c2Base + (i >> 1) * 4 + (i & 1) * 2
        const c2x = allLinear ? (c1x + c3x) * 0.5 : prepared.curves[c2Idx]!
        const c2y = allLinear ? (c1y + c3y) * 0.5 : prepared.curves[c2Idx + 1]!
        expect(c2x).toBeGreaterThanOrEqual(Math.min(c1x, c3x))
        expect(c2x).toBeLessThanOrEqual(Math.max(c1x, c3x))
        expect(c2y).toBeGreaterThanOrEqual(Math.min(c1y, c3y))
        expect(c2y).toBeLessThanOrEqual(Math.max(c1y, c3y))
      }
    }
  })

  it('solves curved quadratic straddle intersections with exact second-difference a = (c3 - c2) + b and emits isolated beauty/shadow WGSL', async () => {
    // Verify the Citardauq quadratic root math used in slug_solve_straddle on a curved monotone segment:
    // Segment from p1 = (0, -4) via control p2 = (2, -3) to p3 = (10, 6), crossing y = 0.
    // True B_y(t) = (y1 - 2*y2 + y3)*t^2 - 2*(y1 - y2)*t + y1 = 8*t^2 + 2*t - 4 = 0 => t = 4 / (1 + sqrt(33)).
    // At t = 0.59307033, true B_x(t) = 6*t^2 + 4*t = 4.48267583 (whereas the buggy a = c3 - c1 gave 4.196).
    const c1 = { x: 0, y: -4 }
    const c2 = { x: 2, y: -3 }
    const c3 = { x: 10, y: 6 }
    const bx = c1.x - c2.x
    const by = c1.y - c2.y
    const ax = c3.x - c2.x + bx
    const ay = c3.y - c2.y + by
    const s = c1.y < 0 ? -1 : 1
    const d = Math.sqrt(Math.max(by * by - ay * c1.y, 0))
    const t = c1.y / (s * d + by)
    const xHit = (ax * t - 2 * bx) * t + c1.x
    const residualY = (ay * t - 2 * by) * t + c1.y
    expect(residualY).toBeCloseTo(0, 6)
    expect(xHit).toBeCloseTo(4.48267583, 6)

    // Generate WGSL for both the beauty pass and shadow pass of SlugMaterial.
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    try {
      const key = 'test-font\u0000A'
      const req: GlyphRequest = { key, character: 'A', font }
      const backend = await buildSlugBackend(
        renderer,
        [req],
        { outlineProvider: () => outline(rectangle()) },
        new AbortController().signal,
      )
      const layout = snapshot(key)
      const { geometry } = backend!.createGeometry(layout, 18)
      const material = backend!.createMaterial({
        motion: false,
        maxSequence: 0,
        tone: false,
      })

      const buildWgsl = (mat: Material) => {
        const mesh = new Mesh(geometry, mat)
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
        }
        builder.scene = scene
        builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
        builder.material = mat
        builder.context.material = mat
        builder.build()
        // Reflection, shadow and camera passes build separate programs on the same renderer.
        // Cached function code must still register the buffers with each new builder.
        expect(builder.fragmentShader).toMatch(/var<storage, read> ultraWindfoilRows\b/)
        expect(builder.fragmentShader).toMatch(/var<storage, read> ultraWindfoilCurves\b/)
        return {
          vertexShader: builder.vertexShader,
          fragmentShader: builder.fragmentShader,
        }
      }

      const beauty = buildWgsl(material)
      const beautySecond = buildWgsl(material)
      for (const beautyFragment of [beauty.fragmentShader, beautySecond.fragmentShader]) {
        expect(beauty.vertexShader).toContain('16.0')
        expect(beautyFragment).toContain('vec4<f32>')
        expect(beautyFragment).toContain('fn slug_gather_band')
        expect(beautyFragment).toContain('fn slug_evaluate_face')
        expect(beautyFragment).toContain('let a = (c3 - c2) + b;')
        expect(beautyFragment).toContain('rx = fma(fma(a.x, t, -2.0 * b.x), t, c1.x - xLo);')
        expect(beautyFragment).toContain('let u = saturate(rx * invDiam);')
        expect(beautyFragment).toContain('saturate(fma(xc.y-yc.y,16.0,0.5))')
        expect(beautyFragment).toContain('select(min(ax,ay),mix(ay,ax,w),max(xc.y,yc.y)>0.0)')
        expect(beautyFragment).not.toContain('16.0 /')
        expect(beautyFragment).not.toContain('* 4.0')
        expect(beautyFragment).not.toContain('slug_evaluate_shadow')
        expect(beautyFragment).not.toContain('discard;')
      }

      // Three blends only the picture of a pass with several outputs: there the discard stays.
      for (const outputs of [1, 2] as const) {
        const target = drawInto(renderer, outputs)
        const { fragmentShader } = buildWgsl(material)
        if (outputs === 2) expect(fragmentShader).toContain('discard;')
        else expect(fragmentShader).not.toContain('discard;')
        renderer.setRenderTarget(null)
        renderer.setMRT(null)
        target.dispose()
      }

      const depthMaterial = material.clone()
      depthMaterial.depthWrite = true
      const depthWgsl = buildWgsl(depthMaterial)
      expect(depthWgsl.fragmentShader).toContain('discard;')
      depthMaterial.dispose()

      const shadowMaterial = new MeshBasicNodeMaterial()
      shadowMaterial.positionNode = material.castShadowPositionNode
      shadowMaterial.maskNode = material.maskShadowNode
      shadowMaterial.colorNode = vec4(1)
      const shadow = buildWgsl(shadowMaterial)
      const shadowSecond = buildWgsl(shadowMaterial)
      for (const shadowFragment of [shadow.fragmentShader, shadowSecond.fragmentShader]) {
        expect(shadow.vertexShader).toContain('16.0')
        expect(shadowFragment).toContain('fn slug_evaluate_shadow')
        expect(shadowFragment).toContain('let a = (c3 - c2) + b;')
        expect(shadowFragment).not.toContain('slug_evaluate_face')
        expect(shadowFragment).not.toContain('slug_gather_band')
      }

      const wireStorage = createSlugStorage(
        renderer,
        preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }]),
      )
      const wireframeMaterial = new SlugMaterial({
        curves: wireStorage.curves,
        rows: wireStorage.rows,
      })
      wireframeMaterial.wireframe = true
      const wireframeMesh = new Mesh(geometry, wireframeMaterial)
      const wireframeScene = new Scene()
      wireframeScene.add(wireframeMesh)
      const wireframeBuilder = new WGSLNodeBuilder(wireframeMesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera
        material: Material
        context: { material: Material }
        build(): void
        fragmentShader: string
      }
      wireframeBuilder.scene = wireframeScene
      wireframeBuilder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
      wireframeBuilder.material = wireframeMaterial
      wireframeBuilder.context.material = wireframeMaterial
      wireframeBuilder.build()
      expect(wireframeBuilder.fragmentShader).toContain('discard;')
      expect(wireframeBuilder.fragmentShader).not.toContain('slug_evaluate_face')
      wireframeMaterial.dispose()
      wireStorage.dispose()

      // Omitted sdfMeta + dilationPx reads em from lazy uniform updated from geometry[UNIFORM_EM].
      backend!.setGlyphEm(true)
      const omitted = backend!.createGeometry(layout, 18, undefined, true, true)
      expect(omitted.geometry.hasAttribute('sdfClip')).toBe(false)
      expect(omitted.geometry.hasAttribute('sdfMeta')).toBe(false)
      expect((omitted.geometry as unknown as Record<symbol, number>)[UNIFORM_EM]).toBe(-20)
      const dilatedMaterial = backend!.createMaterial({
        motion: false,
        maxSequence: 0,
        clipped: false,
        tone: { model: 'macos' },
      })
      const dilationMesh = new Mesh(omitted.geometry, dilatedMaterial)
      const dilationScene = new Scene()
      dilationScene.add(dilationMesh)
      const dilationBuilder = new WGSLNodeBuilder(dilationMesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera
        material: Material
        context: { material: Material }
        updateNodes: readonly {
          updateType?: string
          value?: unknown
          update?(frame: unknown): void
        }[]
        build(): void
        vertexShader: string
      }
      dilationBuilder.scene = dilationScene
      dilationBuilder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
      dilationBuilder.material = dilatedMaterial
      dilationBuilder.context.material = dilatedMaterial
      dilationBuilder.build()
      expect(dilationBuilder.vertexShader).not.toMatch(/sdfMeta\s*:\s*vec3<f32>/)
      for (const node of dilationBuilder.updateNodes) {
        if (node.updateType === 'object') node.update?.({ object: dilationMesh })
      }
      expect(dilationBuilder.updateNodes.some((node) => node.value === 20)).toBe(true)
      dilatedMaterial.dispose()
      omitted.geometry.dispose()

      shadowMaterial.dispose()
      material.dispose()
      geometry.dispose()
      backend!.dispose()
    } finally {
      await renderer.dispose()
      vi.unstubAllGlobals()
    }
  })

  it('builds Slug from traced outlines and routes colour ink to the SDF companion', async () => {
    installFakeGlyphCanvas({
      Z: {
        boxes: [
          [0.1, 0, 0.6, 0.1],
          [0.3, 0.1, 0.4, 0.6],
          [0.1, 0.6, 0.6, 0.7],
        ],
        advance: 0.7,
      },
      '🚀': { boxes: [[0.05, -0.1, 0.95, 0.8]], advance: 1, color: [220, 60, 40] },
    })
    const fonts = installFakeFonts()
    try {
      const z: GlyphRequest = { key: 'test-font\u0000Z', character: 'Z', font }
      const rocket: GlyphRequest = { key: 'test-font\u0000🚀', character: '🚀', font }
      const companion = {
        texture: new Texture(),
        width: 4,
        height: 4,
        pxRange: 2,
        bakeSize: 16,
        mode: 'cpu' as const,
        glyphs: new Map([[rocket.key, {} as GlyphSlot]]),
        dispose: vi.fn(),
      }
      const build = vi.fn(() => Promise.resolve(companion))
      const traced = createTracedOutlineProvider(document)
      const backend = await buildSlugBackend(
        rendererHarness(true),
        [z, rocket],
        { outlineProvider: traced.provider, fallback: 'sdf-glyphs' },
        new AbortController().signal,
        { build },
      )
      expect(backend!.primaryCovers(z.key)).toBe(true)
      expect(backend!.glyphs.get(z.key)!.monotonePieceCount).toBeGreaterThanOrEqual(4)
      expect(build).toHaveBeenCalledWith([rocket], expect.any(AbortSignal))
      expect(backend!.covers(rocket.key)).toBe(true)
      expect(backend!.primaryCovers(rocket.key)).toBe(false)
      backend!.dispose()
      expect(companion.dispose).toHaveBeenCalledOnce()
    } finally {
      fonts.restore()
    }
  })

  it('guards 18-bit curveStart limit and supports incremental headroom buffer appending', async () => {
    const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const reqB: GlyphRequest = { key: 'test-font\u0000B', character: 'B', font }
    expect(() =>
      preprocessSlugGlyphsBatch([{ request: reqA, outline: outline(rectangle()) }], {}, 1 << 19, 0),
    ).toThrow(RangeError)

    const renderer = rendererHarness(true)
    const provider = vi.fn(() => outline(rectangle()))
    const backend = await buildSlugBackend(
      renderer,
      [reqA],
      { outlineProvider: provider },
      new AbortController().signal,
      { build: () => Promise.reject(new Error('unused')), headroom: true },
    )
    expect(backend).not.toBeNull()
    expect(provider).toHaveBeenCalledTimes(1)

    const addRangeSpy = vi.spyOn(StorageBufferAttribute.prototype, 'addUpdateRange')
    const ok = await backend!.append!([reqA, reqB], new AbortController().signal)
    expect(ok).toBe(true)
    expect(provider).toHaveBeenCalledTimes(2)
    expect(provider).toHaveBeenLastCalledWith(reqB, expect.any(AbortSignal))
    expect(backend!.primaryCovers(reqB.key)).toBe(true)
    expect(addRangeSpy).toHaveBeenCalledTimes(2)
    addRangeSpy.mockRestore()
    backend!.dispose()

    const standalone = await buildStandaloneSlugBackend(
      renderer,
      [reqA],
      { outlineProvider: provider },
      new AbortController().signal,
      true,
    )
    const fastAppend = (
      standalone as unknown as Record<symbol, (r: GlyphRequest[], s: AbortSignal) => unknown>
    )[APPEND_FAST]!
    expect(fastAppend([reqA, reqB], new AbortController().signal)).toBe(true)
    expect(standalone.covers(reqB.key)).toBe(true)
    const asyncRet = standalone.append!([reqA, reqB], new AbortController().signal)
    expect(asyncRet).toBeInstanceOf(Promise)
    expect(await asyncRet).toBe(true)
    standalone.dispose()
  })

  it('pads odd curved vec4f bands, compiles vec2 composite fallback, and tracks per-attribute dirty updateRanges', () => {
    // Odd curved count (3 curved segments + 1 horizontal segment dropped from H-band):
    // 3 * [c1, c3] vec4fs (12 floats) + ceil(3 / 2) = 2 vec4fs of packed c2 pairs (8 floats) -> 20 floats.
    const curvedTriangle: readonly number[] = [
      0, 0, 1, 5, 3, 10, 3, 10, 4, 8, 7, 3, 7, 3, 9, 2, 10, 0, 10, 0, 5, 0, 0, 0,
    ]
    const req: GlyphRequest = { key: 'test-font\u0000T', character: 'T', font }
    const oddPrepared = preprocessSlugGlyphs([{ request: req, outline: outline(curvedTriangle) }], {
      targetPiecesPerBand: 4,
    })
    expect(oddPrepared.curves.length % 4).toBe(0)
    const hPacked = oddPrepared.rows[0]!
    expect((hPacked >>> 14) & 1).toBe(0)
    expect(hPacked & 0x3f).toBe(3)
    const hStart = (hPacked >>> 15) * 4
    const c2Base = hStart + 3 * 4
    // Trailing padded half-vec4 at c2Base + 6..8 must be zeroed.
    expect(oddPrepared.curves[c2Base + 6]).toBe(0)
    expect(oddPrepared.curves[c2Base + 7]).toBe(0)

    // vec4Curves: false emits Windfoil-compatible vec2f curves and bit-14 curveStart for composite paths.
    const vec2Prepared = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }], {
      targetPiecesPerBand: 2,
      vec4Curves: false,
    })
    expect(vec2Prepared.curves.length).toBe(24)
    expect(vec2Prepared.rows[SLUG_ROW_STRIDE]! >>> 14).toBe(6)
    const vec2Storage = createWindfoilStorage(rendererHarness(true), vec2Prepared)
    expect(() => {
      const mat = new SlugMaterial({ curves: vec2Storage.curves, rows: vec2Storage.rows })
      mat.dispose()
    }).not.toThrow()
    vec2Storage.dispose()

    // Element-level dirty tracking in updateWindfoilGlyphGeometry after version > 0:
    const makeTestSnapshot = (x1: number, alpha0: number): DomLayoutSnapshot => ({
      width: 100,
      height: 40,
      glyphs: [
        {
          glyphKey: req.key,
          fontSize: 16,
          originX: 0,
          lineBottom: 0,
          advance: 10,
          block: 0,
          breakBefore: 'none',
          color: [1, 1, 1, alpha0],
          clip: [0, 0, 100, 40],
          z: 0,
          sequence: 0,
        },
        {
          glyphKey: req.key,
          fontSize: 16,
          originX: x1,
          lineBottom: 0,
          advance: 10,
          block: 0,
          breakBefore: 'none',
          color: [1, 1, 1, 1],
          clip: [0, 0, 100, 40],
          z: 0,
          sequence: 1,
        },
      ],
      rects: [],
      blocks: [{ left: 0, firstBaseline: 16, linePitch: 20, width: 100, clip: [0, 0, 100, 40] }],
      requests: [req],
      atlasSignature: req.key,
      lineCount: 1,
    })

    const initialSnap = makeTestSnapshot(12.345, 1)
    const { geometry } = createWindfoilGlyphGeometry(initialSnap, oddPrepared.glyphs, 0)
    const attrNames = [
      'sdfRect',
      'sdfClip',
      'sdfColor',
      'sdfMeta',
      'windfoilBounds',
      'windfoilBand',
    ]
    // Creation already populated the CPU arrays used for the initial upload.
    updateWindfoilGlyphGeometry(geometry, makeTestSnapshot(12.345, 1), oddPrepared.glyphs, 0)
    for (const name of attrNames) {
      const attr = geometry.getAttribute(name) as BufferAttribute
      expect(attr.version).toBe(0)
      expect(attr.updateRanges).toEqual([])
    }

    // Mutate only glyph 0 alpha (sdfColor[0..4)) and glyph 1 originX (sdfRect[4..8)).
    updateWindfoilGlyphGeometry(geometry, makeTestSnapshot(25, 0.5), oddPrepared.glyphs, 0)
    expect((geometry.getAttribute('sdfRect') as BufferAttribute).version).toBe(1)
    expect((geometry.getAttribute('sdfRect') as BufferAttribute).updateRanges).toEqual([
      { start: 4, count: 4 },
    ])
    expect((geometry.getAttribute('sdfColor') as BufferAttribute).version).toBe(1)
    expect((geometry.getAttribute('sdfColor') as BufferAttribute).updateRanges).toEqual([
      { start: 0, count: 4 },
    ])
    for (const unchanged of ['sdfClip', 'sdfMeta', 'windfoilBounds', 'windfoilBand']) {
      const attr = geometry.getAttribute(unchanged) as BufferAttribute
      expect(attr.version).toBe(0)
      expect(attr.updateRanges).toEqual([])
    }
    geometry.dispose()
  })

  it('matches vec4/vec2 band outputs across Float64Array, collinear bands, and odd curve counts while rejecting overflow', () => {
    const collinearTri: readonly number[] = [
      ...line(0, 0, 5, 10),
      ...line(5, 10, 10, 0),
      ...line(10, 0, 0, 0),
    ]
    const twoQuads: readonly number[] = [0, 0, 2, 8, 10, 0, 10, 0, 8, -4, 0, 0]
    const f64Mixed: readonly number[] = [...line(0, 0, 4, 8), 4, 8, 7, 4, 10, 0, 10, 0, 5, -3, 0, 0]
    const req1: GlyphRequest = { key: 'test-font\u00001', character: '1', font }
    const req2: GlyphRequest = { key: 'test-font\u00002', character: '2', font }
    const req3: GlyphRequest = { key: 'test-font\u00003', character: '3', font }

    for (const vec4Curves of [true, false]) {
      const f64Out = preprocessSlugGlyphsBatch(
        [
          { request: req1, outline: outline(new Float64Array(collinearTri)) },
          { request: req2, outline: outline(new Float64Array(twoQuads), [0, -4, 10, 8]) },
          { request: req3, outline: outline(new Float64Array(f64Mixed), [0, -3, 10, 8]) },
        ],
        { targetPiecesPerBand: 1, vec4Curves },
      )
      const arrOut = preprocessSlugGlyphsBatch(
        [
          { request: req1, outline: outline(collinearTri) },
          { request: req2, outline: outline(twoQuads, [0, -4, 10, 8]) },
          { request: req3, outline: outline(f64Mixed, [0, -3, 10, 8]) },
        ],
        { targetPiecesPerBand: 1, vec4Curves },
      )
      expect(f64Out.curves).toEqual(arrOut.curves)
      expect(f64Out.rows).toEqual(arrOut.rows)
      expect(f64Out.stats).toEqual(arrOut.stats)
      if (vec4Curves) {
        // Collinear-only H bands carry SLUG_ALL_LINEAR_BIT (0x4000).
        const h1 = f64Out.rows[f64Out.glyphs.get(req1.key)!.rowBase]!
        expect((h1 >>> 14) & 1).toBe(1)
        expect(f64Out.curves.length % 4).toBe(0)
      }
    }

    expect(() =>
      preprocessSlugGlyphsBatch([
        { request: req1, outline: outline(new Float64Array([0, 0, 1e39, 5, 10, 10])) },
      ]),
    ).toThrow(RangeError)
  })

  it('keeps 100% dual-ray coverage parity for boxTouched V-ray skip across horizontal bars, curved fonts, tilted/stretched bounds, and 63u-clamped bands', () => {
    const f32View = new Float32Array(1)
    const u32View = new Uint32Array(f32View.buffer)
    const straddleSignCpu = (dy1: number, dy3: number): number => {
      f32View[0] = Math.fround(dy1)
      const u1 = u32View[0]!
      f32View[0] = Math.fround(dy3)
      const u3 = u32View[0]!
      if ((u1 ^ u3) >>> 0 < 0x80000000) return 0
      u32View[0] = ((u1 & 0x80000000) | 0x3f800000) >>> 0
      return f32View[0]
    }
    const bandActiveCpu = (
      packedRow: number,
      bf: number,
      halfB: number,
      scale16: number,
      flip: boolean,
    ): boolean => {
      if ((packedRow & 63) === 0) return false
      const sA = (bf + halfB) * scale16
      const sB = (halfB - bf) * scale16 + 16
      const qMin = (packedRow >>> 6) & 15
      const qMax = (packedRow >>> 10) & 15
      return flip ? sB > qMin && sA > qMax : sA > qMin && sB > qMax
    }
    const gatherBandCpu = (
      curves: Float32Array,
      packedRow: number,
      rcX: number,
      rcY: number,
      halfPx: number,
      invDiam: number,
      halfPy: number,
    ): { x: number; y: number; touched: boolean } => {
      let cwX = 0
      let cwY = 0
      let touched = false
      const xLo = rcX - halfPx
      const xHi = rcX + halfPx
      const count = packedRow & 63
      const start = packedRow >>> 15
      const c2Base = start + count
      const allLinear = (packedRow & 0x4000) !== 0
      for (let i = 0; i < count; i++) {
        const idx = (start + i) * 4
        const c1x = curves[idx]!
        const c1y = curves[idx + 1]!
        const c3x = curves[idx + 2]!
        const c3y = curves[idx + 3]!
        if (Math.max(c1x, c3x) <= xLo) break
        const dy1 = c1y - rcY
        const dy3 = c3y - rcY
        const s = straddleSignCpu(dy1, dy3)
        const nearY = Math.min(Math.abs(dy1), Math.abs(dy3)) <= halfPy
        if (s === 0) {
          touched ||= nearY
          continue
        }
        const cMinX = Math.min(c1x, c3x)
        if (cMinX >= xHi) {
          touched ||= nearY
          cwX += s
          continue
        }
        touched = true
        let u: number
        if (allLinear) {
          const t = dy1 / (dy1 - dy3)
          u = Math.min(Math.max(((c3x - c1x) * t + (c1x - xLo)) * invDiam, 0), 1)
        } else {
          const c2Idx = (c2Base + (i >> 1)) * 4 + (i & 1) * 2
          const c2x = curves[c2Idx]!
          const c2y = curves[c2Idx + 1]!
          const bx = c1x - c2x
          const by = c1y - c2y
          const ax = c3x - c2x + bx
          const ay = c3y - c2y + by
          const d = Math.sqrt(Math.max(by * by - ay * dy1, 1e-24))
          const t = dy1 / (s * d + by)
          u = Math.min(Math.max(((ax * t - 2 * bx) * t + (c1x - xLo)) * invDiam, 0), 1)
        }
        cwX += s * u
        cwY = Math.max(cwY, u * (1 - u))
      }
      return { x: cwX, y: cwY, touched }
    }
    const evalCpu = (
      prepared: ReturnType<typeof preprocessSlugGlyphs>,
      key: string,
      cx: number,
      cy: number,
      halfPx: number,
      halfPy: number,
      useSkip: boolean,
    ): { cov: number; skipped: boolean } => {
      const h = prepared.glyphs.get(key)!
      const hCount = Math.max(h.bandCount & 255, 1)
      const vCount = Math.max(h.bandCount >>> 8, 1)
      const hRowBase = h.rowBase
      const vRowBase = hRowBase + hCount
      const invDiamX = 0.5 / halfPx
      const invDiamY = 0.5 / halfPy
      const originX = -h.bbox[1] * h.invH
      const originY = h.bbox[2] * h.bandH
      const scale16H = 16 / hCount
      const scale16V = 16 / vCount
      const bfH = cy * h.invH + originX
      const bfV = originY - cx * h.bandH
      const halfBandH = halfPy * h.invH + 1e-4
      const halfBandV = halfPx * h.bandH + 1e-4

      let xcX = 0
      let xcY = 0
      let skipV = false
      if (bfH >= -1e-4 && bfH <= hCount + 1e-4) {
        const bi = Math.min(
          Math.max(Math.trunc(Math.min(Math.max(bfH, 0), hCount - 1)), 0),
          hCount - 1,
        )
        const packedRow = prepared.rows[hRowBase + bi]!
        const earlyOut = Math.abs(bfH - bi - 0.5) <= 0.5 - halfBandH
        if (bandActiveCpu(packedRow, bfV, halfBandV, scale16V, true)) {
          const res = gatherBandCpu(prepared.curves, packedRow, cx, cy, halfPx, invDiamX, halfPy)
          xcX = res.x
          xcY = res.y
          if (useSkip && earlyOut && !res.touched && (packedRow & 63) < 63) {
            skipV = true
          }
        } else if (useSkip && earlyOut) {
          skipV = true
        }
      }
      if (skipV) {
        return { cov: Math.min(Math.abs(xcX), 1), skipped: true }
      }
      let ycX = 0
      let ycY = 0
      if (bfV >= -1e-4 && bfV <= vCount + 1e-4) {
        const bi = Math.min(
          Math.max(Math.trunc(Math.min(Math.max(bfV, 0), vCount - 1)), 0),
          vCount - 1,
        )
        const packedRow = prepared.rows[vRowBase + bi]!
        if (bandActiveCpu(packedRow, bfH, halfBandH, scale16H, false)) {
          const res = gatherBandCpu(prepared.curves, packedRow, cy, -cx, halfPy, invDiamY, halfPx)
          ycX = res.x
          ycY = res.y
        }
      }
      const ax = Math.abs(xcX)
      const ay = Math.abs(ycX)
      const weight = Math.min(1, Math.max(0, 0.5 + 16 * (xcY - ycY)))
      const coverage = xcY || ycY ? ay + weight * (ax - ay) : Math.min(ax, ay)
      return { cov: Math.min(coverage, 1), skipped: false }
    }

    // Multi-bar capital E with horizontal edges spanning the interior + exterior.
    const capE = [
      ...line(0, 0, 10, 0),
      ...line(10, 0, 10, 2),
      ...line(10, 2, 2, 2),
      ...line(2, 2, 2, 4),
      ...line(2, 4, 8, 4),
      ...line(8, 4, 8, 6),
      ...line(8, 6, 2, 6),
      ...line(2, 6, 2, 8),
      ...line(2, 8, 10, 8),
      ...line(10, 8, 10, 10),
      ...line(10, 10, 0, 10),
      ...line(0, 10, 0, 0),
    ]
    const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
    const latin = parseTrueTypeFont(
      latinBytes.buffer.slice(latinBytes.byteOffset, latinBytes.byteOffset + latinBytes.byteLength),
    )

    const cases: { key: string; prep: ReturnType<typeof preprocessSlugGlyphs>; scale: number }[] = [
      {
        key: 'test-font\u0000R',
        prep: preprocessSlugGlyphs([
          {
            request: { key: 'test-font\u0000R', character: 'R', font },
            outline: outline(rectangle()),
          },
        ]),
        scale: 1,
      },
      {
        key: 'test-font\u0000E',
        prep: preprocessSlugGlyphs([
          { request: { key: 'test-font\u0000E', character: 'E', font }, outline: outline(capE) },
        ]),
        scale: 1,
      },
    ]
    for (const ch of ['A', 'E', 'H', 'O', 'S', 'g', '_']) {
      const req: GlyphRequest = { key: `latin\u0000${ch}`, character: ch, font }
      cases.push({
        key: req.key,
        prep: preprocessSlugGlyphs([{ request: req, outline: latin.outline(ch)! }]),
        scale: 100,
      })
    }

    let totalSkips = 0
    for (const { key, prep, scale } of cases) {
      const [bx0, by0, bx1, by1] = prep.glyphs.get(key)!.bbox
      const pad = 0.08 * (bx1 - bx0)
      // Test isotropic, anisotropic/tilted/stretched, and dilated filter bounds.
      for (const [hx, hy] of [
        [0.05 * scale, 0.05 * scale],
        [0.09 * scale, 0.03 * scale],
        [0.03 * scale, 0.08 * scale],
        [0.075 * scale, 0.075 * scale],
      ]) {
        for (let iy = 0; iy <= 24; iy++) {
          const cy = by0 - pad + ((by1 - by0 + 2 * pad) * iy) / 24
          for (let ix = 0; ix <= 24; ix++) {
            const cx = bx0 - pad + ((bx1 - bx0 + 2 * pad) * ix) / 24
            const base = evalCpu(prep, key, cx, cy, hx!, hy!, false)
            const opt = evalCpu(prep, key, cx, cy, hx!, hy!, true)
            expect(opt.cov, `${key} @ (${cx}, ${cy}) [${hx}, ${hy}]`).toBeCloseTo(base.cov, 6)
            if (opt.skipped) totalSkips++
          }
        }
      }
      // Explicitly verify the horizontal-edge pixel rows on E (`y = 3.8` / `y = 4.2`).
      if (key === 'test-font\u0000E') {
        const below = evalCpu(prep, key, 5.0, 3.8, 0.5, 0.5, true)
        const above = evalCpu(prep, key, 5.0, 4.2, 0.5, 0.5, true)
        expect(below.cov).toBeCloseTo(0.3, 6)
        expect(above.cov).toBeCloseTo(0.7, 6)
      }
    }
    expect(totalSkips).toBeGreaterThan(0)

    // Verify 63u clamped band guard forces V-ray fallback when an H-band saturates at 63 pieces.
    const denseQuads: number[] = []
    for (let i = 0; i < 66; i++) {
      const x = 10 + i * 2
      denseQuads.push(
        ...line(x, 0, x, 10),
        ...line(x, 10, x + 1, 10),
        ...line(x + 1, 10, x + 1, 0),
        ...line(x + 1, 0, x, 0),
      )
    }
    const denseReq: GlyphRequest = { key: 'test-font\u0000#', character: '#', font }
    const densePrep = preprocessSlugGlyphs(
      [{ request: denseReq, outline: outline(denseQuads, [0, 0, 200, 10]) }],
      { targetPiecesPerBand: 1000 },
    )
    expect(densePrep.rows[0]! & 63).toBe(63)
    const clampedAtLeft = evalCpu(densePrep, denseReq.key, 10.5, 5, 0.25, 0.25, true)
    expect(clampedAtLeft.skipped).toBe(false)
    expect(clampedAtLeft.cov).toBeGreaterThan(0)
  })

  it('shares slug_gather_band WGSL across H/V rays, emits boxTouched + 63u guard, and skips slug_band_info with pre-unpacked bandRows', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    try {
      const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
      const prep = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }])
      const storage = createSlugStorage(renderer, prep)
      const { geometry } = createWindfoilGlyphGeometry(snapshot(req.key), prep.glyphs, 0)

      // 1. Default SlugMaterial shares one slug_gather_band and keeps pixel metrics outside insideClip.
      const mat = new SlugMaterial({
        curves: storage.curves,
        rows: storage.rows,
        motion: false,
        tone: false,
      })
      const buildFrag = (material: Material) => {
        const mesh = new Mesh(geometry, material)
        const scene = new Scene()
        scene.add(mesh)
        const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
          scene: Scene
          camera: OrthographicCamera
          material: Material
          context: { material: Material }
          build(): void
          fragmentShader: string
        }
        builder.scene = scene
        builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
        builder.material = material
        builder.context.material = material
        builder.build()
        return builder.fragmentShader
      }
      const frag = buildFrag(mat)
      expect(frag.match(/\bslug_gather_band\b/g)?.length).toBe(2)
      expect(frag.match(/\bslug_gather_band_v\b/g)?.length).toBe(2)
      expect(frag.match(/\bslug_evaluate_face\b/g)?.length).toBe(2)
      expect(frag).toContain('63u')
      expect(frag).toContain('min(abs(xc.x), 1.0)')
      const mainBodyStart = frag.indexOf('// code')
      expect(frag.indexOf('slug_pixel_metrics_auto(', mainBodyStart)).toBeGreaterThan(-1)
      expect(frag.indexOf('slug_pixel_metrics_auto(', mainBodyStart)).toBeLessThan(
        frag.indexOf('vUltraTextLocal.x >= vUltraTextClip.x', mainBodyStart),
      )

      // 2. Pre-unpacked bandData (uvec4) + bandTransform (vec4) bind rows and curves in every pass.
      const { evaluateFace, evaluateShadow } = createSlugCoverage({
        curves: storage.curves,
        rows: storage.rows,
      })
      const bounds = attribute<'vec4'>('windfoilBounds', 'vec4')
      const rawBand = attribute<'vec4'>('windfoilBand', 'vec4')
      const packed = uint(rawBand.y)
      const uintMax = max as unknown as (a: Node<'uint'>, b: Node<'uint'>) => Node<'uint'>
      const hCount = uintMax(packed.bitAnd(uint(255)), uint(1))
      const vCount = uintMax(packed.shiftRight(uint(8)), uint(1))
      const hCountF = float(hCount)
      const vCountF = float(vCount)
      const hRow = uint(rawBand.x)
      const bandTransform = varying(
        vec4(rawBand.z, rawBand.w, bounds.y.negate().mul(rawBand.w), bounds.z.mul(rawBand.z)),
        'vBandTransform',
      ).setInterpolation('flat', 'either')
      const bandData = varying(
        uvec4(
          hRow.bitOr(hCount.sub(1).shiftLeft(24)),
          hRow.add(hCount).bitOr(vCount.sub(1).shiftLeft(24)),
          bitcast(float(16).div(hCountF), 'uint') as unknown as Node<'uint'>,
          bitcast(float(16).div(vCountF), 'uint') as unknown as Node<'uint'>,
        ),
        'vBandData',
      ).setInterpolation('flat', 'either')
      const preMat = new MeshBasicNodeMaterial()
      const faceCov = evaluateFace(bandTransform, bandData, vec2(5, 5), vec4(0.5, 0.5, 1, 1))
      const shadowCov = evaluateShadow(bandTransform, bandData, vec2(5, 5))
      preMat.colorNode = vec4(faceCov, shadowCov, 0, 1)

      const preFrag1 = buildFrag(preMat)
      const preFrag2 = buildFrag(preMat)
      for (const f of [preFrag1, preFrag2]) {
        expect(f).toMatch(/var<storage, read> ultraWindfoilRows\b/)
        expect(f).toMatch(/var<storage, read> ultraWindfoilCurves\b/)
      }

      preMat.dispose()
      mat.dispose()
      geometry.dispose()
      storage.dispose()
    } finally {
      await renderer.dispose()
      vi.unstubAllGlobals()
    }
  })

  it('optimizes preprocessCore constant-u vertical segments, Float32 midpoints, and out-of-band boundary pruning', () => {
    // Non-uniform vertical quadratic (x constant = 5, control y = 1 != 5) still marks allLinear (bit 14 = 1).
    const nonUniformRect = [
      5,
      0,
      5,
      1,
      5,
      10,
      ...line(5, 10, 0, 10),
      ...line(0, 10, 0, 0),
      ...line(0, 0, 5, 0),
    ]
    const req: GlyphRequest = { key: 'test-font\u0000V', character: 'V', font }
    const prep = preprocessSlugGlyphs([
      { request: req, outline: outline(nonUniformRect, [0, 0, 5, 10]) },
    ])
    const hRow = prep.rows[0]!
    expect((hRow >>> 14) & 1).toBe(1)
    expect(hRow & 63).toBe(2)

    // Fractional Float32Array line midpoints stay collinear/allLinear without losing precision.
    const f32Lines = new Float32Array([
      100.3,
      200.7,
      Math.fround((100.3 + 300.9) * 0.5),
      Math.fround((200.7 + 400.1) * 0.5),
      300.9,
      400.1,
      300.9,
      400.1,
      Math.fround((300.9 + 100.3) * 0.5),
      Math.fround((400.1 + 200.7) * 0.5),
      100.3,
      200.7,
    ])
    const f32Prep = preprocessSlugGlyphs([
      { request: req, outline: outline(f32Lines, [100.3, 200.7, 300.9, 400.1]) },
    ])
    expect((f32Prep.rows[0]! >>> 14) & 1).toBe(1)

    // Multi-band piece touching adjacent band only via guard epsilon (yMax === vLo) is pruned (zero out-of-band curves).
    // With bbox [0, 0, 10, 10] and targetPiecesPerBand: 1, 2 H-pieces -> hBandCount = 2, band 1 vLo = 5 - 1e-3 = 4.999.
    const boundaryTouching = [
      ...line(2, 0, 2, 4.999),
      ...line(2, 4.999, 8, 4.999),
      ...line(8, 4.999, 8, 10),
      ...line(8, 10, 0, 10),
      ...line(0, 10, 0, 0),
      ...line(0, 0, 2, 0),
    ]
    const bPrep = preprocessSlugGlyphs(
      [{ request: req, outline: outline(boundaryTouching, [0, 0, 10, 10]) }],
      { targetPiecesPerBand: 1 },
    )
    const hCount = bPrep.glyphs.get(req.key)!.bandCount & 255
    for (let b = 0; b < hCount; b++) {
      const p = bPrep.rows[b]!
      const cnt = p & 63
      const start = (p >>> 15) * 4
      const vLo = b * (10 / hCount) - 1e-3
      const vHi = (b + 1) * (10 / hCount) + 1e-3
      for (let i = 0; i < cnt; i++) {
        const y1 = bPrep.curves[start + i * 4 + 1]!
        const y3 = bPrep.curves[start + i * 4 + 3]!
        expect(Math.max(y1, y3)).toBeGreaterThan(vLo - 1e-6)
        expect(Math.min(y1, y3)).toBeLessThan(vHi + 1e-6)
      }
    }
  })

  it('declares fn slug_straddle_sign whenever slug_straddle_sign( is called across custom vertex/fill hooks and multiple builds', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    try {
      const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
      const prep = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }])
      const storage = createSlugStorage(renderer, prep)
      const { geometry } = createWindfoilGlyphGeometry(
        {
          ...snapshot(req.key),
          sizeSwitched: true,
          glyphs: [{ ...snapshot(req.key).glyphs[0]!, switchEm: 20 }],
        },
        prep.glyphs,
        0,
      )
      const shown = varyingProperty('float', 'vTestShown')
      const liftFill = Fn(([pos, ink, isShown]: [Node<'vec2'>, Node<'vec3'>, Node<'float'>]) =>
        vec4(ink.add(pos.x.mul(0.001)), isShown),
      )
      const mat = new SlugMaterial({
        curves: storage.curves,
        rows: storage.rows,
        side: DoubleSide,
        motion: false,
        tone: { model: 'macos' },
        vertex: ({ position }) => {
          shown.assign(1)
          return vec3(position.xy, position.z.add(4))
        },
        fill: ({ position, color }) => liftFill(position, color, shown).toConst(),
      })

      const buildFrag = (material: Material) => {
        const mesh = new Mesh(geometry, material)
        const scene = new Scene()
        scene.add(mesh)
        const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
          scene: Scene
          camera: OrthographicCamera
          material: Material
          context: { material: Material }
          build(): void
          fragmentShader: string
        }
        builder.scene = scene
        builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
        builder.material = material
        builder.context.material = material
        builder.build()
        return builder.fragmentShader
      }

      const assertSlugHelpersDeclared = (wgsl: string) => {
        for (const helper of [
          'slug_gather_band',
          'slug_evaluate_face',
          'slug_evaluate_shadow',
          'slug_pixel_metrics',
          'slug_pixel_metrics_auto',
        ]) {
          if (wgsl.includes(`${helper}(`) || wgsl.includes(`${helper} (`)) {
            const decls = wgsl.match(new RegExp(`\\bfn ${helper}\\b`, 'g'))
            expect(decls?.length, `${helper} declaration count`).toBe(1)
          }
        }
      }

      // First and second beauty passes (e.g. main + soft RT on the same backend) plus shadow pass.
      const frag1 = buildFrag(mat)
      const frag2 = buildFrag(mat)
      expect(frag1).toContain('slug_evaluate_face(')
      expect(frag2).toBe(frag1)
      const metricsAt = frag2.indexOf('slug_pixel_metrics(', frag2.indexOf('// code'))
      expect(metricsAt).toBeGreaterThan(-1)
      expect(metricsAt).toBeLessThan(
        frag2.indexOf('vUltraTextLocal.x >= vUltraTextClip.x', frag2.indexOf('// code')),
      )
      assertSlugHelpersDeclared(frag1)
      assertSlugHelpersDeclared(frag2)

      // Fractional targetPiecesPerBand (1.5) packs tighter bands without throwing.
      const fractional = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }], {
        targetPiecesPerBand: 1.5,
      })
      expect(fractional.glyphs.get(req.key)!.bandCount & 255).toBe(2)

      const shadowMat = new MeshBasicNodeMaterial()
      shadowMat.positionNode = mat.castShadowPositionNode
      shadowMat.maskNode = mat.maskShadowNode
      shadowMat.colorNode = vec4(1)
      const shadowFrag1 = buildFrag(shadowMat)
      const shadowFrag2 = buildFrag(shadowMat)
      expect(shadowFrag1).toContain('slug_evaluate_shadow(')
      expect(shadowFrag2).toBe(shadowFrag1)
      assertSlugHelpersDeclared(shadowFrag1)
      assertSlugHelpersDeclared(shadowFrag2)

      shadowMat.dispose()
      mat.dispose()
      geometry.dispose()
      storage.dispose()
    } finally {
      await renderer.dispose()
      vi.unstubAllGlobals()
    }
  })

  it('omits vUltraTextLocal, vUltraTextClip, and insideClip branch when clipped is false', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    try {
      const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
      const prep = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }])
      const storage = createSlugStorage(renderer, prep)
      const { geometry } = createWindfoilGlyphGeometry(snapshot(req.key), prep.glyphs, 0)
      const unclippedMat = new SlugMaterial({
        curves: storage.curves,
        rows: storage.rows,
        motion: false,
        tone: false,
        clipped: false,
      })
      const mesh = new Mesh(geometry, unclippedMat)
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
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
      builder.material = unclippedMat
      builder.context.material = unclippedMat
      builder.build()

      expect(builder.vertexShader).not.toContain('vUltraTextLocal')
      expect(builder.vertexShader).not.toContain('vUltraTextClip')
      expect(builder.fragmentShader).not.toContain('vUltraTextLocal')
      expect(builder.fragmentShader).not.toContain('vUltraTextClip')
      expect(builder.fragmentShader).not.toContain('discard;')
      expect(builder.fragmentShader).toContain('slug_pixel_metrics_auto(')

      unclippedMat.dispose()
      geometry.dispose()
      storage.dispose()
    } finally {
      await renderer.dispose()
      vi.unstubAllGlobals()
    }
  })

  it('compiles static SlugMaterial (motion: false, castShadow: false) across plain, toned, dilated, clipped, unclipped, omitted-meta, and MRT/depthWrite passes', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)

    try {
      const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
      const prep = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }])
      const storage = createSlugStorage(renderer, prep)
      const { geometry } = createWindfoilGlyphGeometry(snapshot(req.key), prep.glyphs, 0)
      const omitted = createWindfoilGlyphGeometry(snapshot(req.key), prep.glyphs, 0)
      omitted.geometry.deleteAttribute('sdfClip')
      omitted.geometry.deleteAttribute('sdfMeta')
      ;(omitted.geometry as unknown as Record<symbol, number>)[UNIFORM_EM] = -24

      const build = (mat: Material, geom = geometry) => {
        const mesh = new Mesh(geom, mat)
        const scene = new Scene()
        scene.add(mesh)
        const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
          scene: Scene
          camera: OrthographicCamera
          material: Material
          context: { material: Material }
          updateNodes: readonly {
            updateType?: string
            value?: unknown
            update?(frame: unknown): void
          }[]
          build(): void
          vertexShader: string
          fragmentShader: string
        }
        builder.scene = scene
        builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
        builder.material = mat
        builder.context.material = mat
        builder.build()
        return builder
      }

      for (const [label, opts, geom, expectClip, expectMac] of [
        ['plain-clip', { motion: false, castShadow: false, tone: false }, geometry, true, false],
        [
          'plain-unclipped',
          { motion: false, castShadow: false, tone: false, clipped: false },
          omitted.geometry,
          false,
          false,
        ],
        [
          'toned-outline',
          { motion: false, castShadow: false, tone: { model: 'outline' as const } },
          geometry,
          true,
          false,
        ],
        [
          'dilated-omitted-meta',
          {
            motion: false,
            castShadow: false,
            clipped: false,
            tone: { model: 'macos' as const },
          },
          omitted.geometry,
          false,
          true,
        ],
        [
          'dilated-clipped',
          { motion: false, castShadow: false, tone: { model: 'macos' as const } },
          geometry,
          true,
          true,
        ],
      ] as const) {
        const mat = new SlugMaterial({ curves: storage.curves, rows: storage.rows, ...opts })
        const b = build(mat, geom)
        expect(b.fragmentShader, label).toMatch(/var<storage, read> ultraWindfoilRows\b/)
        expect(b.fragmentShader, label).toMatch(/var<storage, read> ultraWindfoilCurves\b/)
        expect(b.fragmentShader, label).toContain('fn slug_evaluate_face')
        expect(b.fragmentShader, label).not.toContain('discard;')
        expect(b.fragmentShader, label).not.toContain('slug_evaluate_shadow')
        expect(b.vertexShader, label).toContain('ultraWindfoilSkirt')
        expect(b.vertexShader, label).not.toContain('[object')
        expect(b.vertexShader.includes('vUltraTextClip'), label).toBe(expectClip)
        expect(b.fragmentShader.includes('slug_pixel_metrics('), label).toBe(expectMac)
        if (label === 'dilated-omitted-meta') {
          for (const node of b.updateNodes) {
            if (node.updateType === 'object') node.update?.({ object: new Mesh(geom, mat) })
          }
          expect(b.updateNodes.some((n) => n.value === 24)).toBe(true)
        }
        if (label === 'plain-clip') {
          const mrtTarget = drawInto(renderer, 2)
          const mrtBuilt = build(mat, geom)
          expect(mrtBuilt.fragmentShader).toContain('discard;')
          renderer.setRenderTarget(null)
          renderer.setMRT(null)
          mrtTarget.dispose()

          const dw = mat.clone()
          dw.depthWrite = true
          expect(build(dw, geom).fragmentShader).toContain('discard;')
          dw.dispose()
        }
        mat.dispose()
      }

      omitted.geometry.dispose()
      geometry.dispose()
      storage.dispose()
    } finally {
      await renderer.dispose()
      vi.unstubAllGlobals()
    }
  })

  it('overlaps windfoil/requests loading with outline resolution when no shapes are present', async () => {
    const spy = vi.spyOn(windfoilStorage, 'resolveOutlineRequestsFast')
    try {
      const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
      const noShapeBackend = await buildSlugBackend(
        rendererHarness(true),
        [reqA],
        { outlineProvider: () => outline(rectangle()), fallback: 'sdf-glyphs' },
        new AbortController().signal,
        { build: () => Promise.reject(new Error('unused')) },
      )
      expect(noShapeBackend).not.toBeNull()
      expect(spy).toHaveBeenCalledTimes(1)
      expect(spy.mock.calls[0]![3]).toBeNull()
      noShapeBackend!.dispose()

      const shapeReq: GlyphRequest = {
        key: 'shape\u00000',
        character: '',
        font,
        shape: {
          box: [10, 10],
          bounds: [0, 0, 10, 10],
          paths: [{ d: 'M0 0 H10 V10 H0 Z', transform: [1, 0, 0, 1, 0, 0] }],
        },
      }
      const shapeBackend = await buildSlugBackend(
        rendererHarness(true),
        [shapeReq],
        { outlineProvider: () => null, fallback: 'sdf-glyphs' },
        new AbortController().signal,
        { build: () => Promise.reject(new Error('unused')) },
      )
      expect(shapeBackend).not.toBeNull()
      expect(spy).toHaveBeenCalledTimes(2)
      expect(spy.mock.calls[1]![3]).toEqual(
        expect.objectContaining({
          resolveShapeRequest: expect.any(Function) as unknown,
        }),
      )
      shapeBackend!.dispose()
    } finally {
      spy.mockRestore()
    }
  })

  it('overlaps SDF companion build with in-flight outline resolution and reuses it on success', async () => {
    const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const reqRocket: GlyphRequest = { key: 'test-font\u0000🚀', character: '🚀', font }
    let resolveA!: (value: WindfoilGlyphOutline | null) => void
    const hookState: { listener: ((missing: readonly GlyphRequest[]) => void) | null } = {
      listener: null,
    }
    const outlineProvider = vi.fn((req: GlyphRequest) => {
      if (req.key === reqRocket.key) return null
      return new Promise<WindfoilGlyphOutline | null>((resolve) => {
        resolveA = resolve
      })
    })
    Object.defineProperty(outlineProvider, Symbol.for('ultraTextEarlyMissing'), {
      value: (
        _signal: AbortSignal,
        listener: ((missing: readonly GlyphRequest[]) => void) | null,
      ) => {
        hookState.listener = listener
      },
    })

    const companion = {
      texture: new Texture(),
      width: 4,
      height: 4,
      pxRange: 2,
      bakeSize: 16,
      mode: 'cpu' as const,
      glyphs: new Map([[reqRocket.key, {} as GlyphSlot]]),
      dispose: vi.fn(),
    }
    const build = vi.fn(() => Promise.resolve(companion))
    const backendPromise = buildSlugBackend(
      rendererHarness(true),
      [reqA, reqRocket],
      { outlineProvider, fallback: 'sdf-glyphs' },
      new AbortController().signal,
      { build },
    )

    for (let i = 0; i < 6 && !hookState.listener; i++) await Promise.resolve()
    expect(hookState.listener).not.toBeNull()
    hookState.listener!([reqRocket])

    for (let i = 0; i < 10 && build.mock.calls.length === 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
    expect(build).toHaveBeenCalledTimes(1)
    expect(build).toHaveBeenCalledWith([reqRocket], expect.any(AbortSignal))

    resolveA(outline(rectangle()))
    const backend = await backendPromise
    expect(backend).not.toBeNull()
    expect(build).toHaveBeenCalledTimes(1)
    expect(backend!.covers(reqRocket.key)).toBe(true)
    expect(backend!.primaryCovers(reqA.key)).toBe(true)
    expect(companion.dispose).not.toHaveBeenCalled()
    backend!.dispose()
    expect(companion.dispose).toHaveBeenCalledOnce()
  })

  it('disposes overlapped SDF companion resources on abort, fallback, and key mismatch', async () => {
    const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const reqB: GlyphRequest = { key: 'test-font\u0000B', character: 'B', font }
    const reqRocket: GlyphRequest = { key: 'test-font\u0000🚀', character: '🚀', font }

    const makeHookProvider = () => {
      let resolveA!: (value: WindfoilGlyphOutline | null) => void
      let listener: ((missing: readonly GlyphRequest[]) => void) | null = null
      const provider = vi.fn((req: GlyphRequest) => {
        if (req.key === reqRocket.key) return null
        if (req.key === reqB.key) return outline(rectangle())
        return new Promise<WindfoilGlyphOutline | null>((resolve) => {
          resolveA = resolve
        })
      })
      Object.defineProperty(provider, Symbol.for('ultraTextEarlyMissing'), {
        value: (_signal: AbortSignal, cb: ((missing: readonly GlyphRequest[]) => void) | null) => {
          listener = cb
        },
      })
      return {
        provider,
        getListener: () => listener,
        resolveA: (val: WindfoilGlyphOutline | null) => resolveA(val),
      }
    }

    const makeAtlas = (keys: string[]) => ({
      texture: new Texture(),
      width: 4,
      height: 4,
      pxRange: 2,
      bakeSize: 16,
      mode: 'cpu' as const,
      glyphs: new Map(keys.map((k) => [k, {} as GlyphSlot])),
      dispose: vi.fn(),
    })

    // 1. Abort after early companion build completes -> companion is disposed.
    const abortCase = makeHookProvider()
    const abortController = new AbortController()
    const abortAtlas = makeAtlas([reqRocket.key])
    const abortBuild = vi.fn(() => Promise.resolve(abortAtlas))
    const abortPromise = buildSlugBackend(
      rendererHarness(true),
      [reqA, reqRocket],
      { outlineProvider: abortCase.provider, fallback: 'sdf-glyphs' },
      abortController.signal,
      { build: abortBuild },
    )
    for (let i = 0; i < 6 && !abortCase.getListener(); i++) await Promise.resolve()
    abortCase.getListener()!([reqRocket])
    for (let i = 0; i < 10 && abortBuild.mock.calls.length === 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
    expect(abortBuild).toHaveBeenCalledTimes(1)
    await Promise.resolve()
    abortController.abort(new DOMException('aborted early', 'AbortError'))
    await expect(abortPromise).rejects.toThrow('aborted early')
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(abortAtlas.dispose).toHaveBeenCalledOnce()

    // 2. Fallback to SDF (all glyphs turn out null -> buildSlugBackend returns null) -> early companion disposed.
    const fallbackCase = makeHookProvider()
    const fallbackAtlas = makeAtlas([reqRocket.key])
    const fallbackBuild = vi.fn(() => Promise.resolve(fallbackAtlas))
    const fallbackPromise = buildSlugBackend(
      rendererHarness(true),
      [reqA, reqRocket],
      { outlineProvider: fallbackCase.provider, fallback: 'sdf-glyphs' },
      new AbortController().signal,
      { build: fallbackBuild },
    )
    for (let i = 0; i < 6 && !fallbackCase.getListener(); i++) await Promise.resolve()
    fallbackCase.getListener()!([reqRocket])
    for (let i = 0; i < 10 && fallbackBuild.mock.calls.length === 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
    fallbackCase.resolveA(null)
    expect(await fallbackPromise).toBeNull()
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(fallbackAtlas.dispose).toHaveBeenCalledOnce()

    // 3. Mismatch (missing list grows after early hook) -> early companion disposed, full companion rebuilt.
    const mismatchCase = makeHookProvider()
    const earlyAtlas = makeAtlas([reqRocket.key])
    const fullAtlas = makeAtlas([reqA.key, reqRocket.key])
    const mismatchBuild = vi.fn().mockResolvedValueOnce(earlyAtlas).mockResolvedValueOnce(fullAtlas)
    const mismatchPromise = buildSlugBackend(
      rendererHarness(true),
      [reqA, reqB, reqRocket],
      { outlineProvider: mismatchCase.provider, fallback: 'sdf-glyphs' },
      new AbortController().signal,
      { build: mismatchBuild },
    )
    for (let i = 0; i < 6 && !mismatchCase.getListener(); i++) await Promise.resolve()
    mismatchCase.getListener()!([reqRocket])
    for (let i = 0; i < 10 && mismatchBuild.mock.calls.length === 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
    mismatchCase.resolveA(null)
    const mismatchBackend = await mismatchPromise
    expect(mismatchBackend).not.toBeNull()
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(earlyAtlas.dispose).toHaveBeenCalledOnce()
    expect(mismatchBuild).toHaveBeenCalledTimes(2)
    expect(mismatchBuild).toHaveBeenLastCalledWith([reqA, reqRocket], expect.any(AbortSignal))
    expect(fullAtlas.dispose).not.toHaveBeenCalled()
    mismatchBackend!.dispose()
    expect(fullAtlas.dispose).toHaveBeenCalledOnce()
  })

  it('reuses precomputed vec4 Slug bands with exact parity, validates inputs, enforces 17-bit limits, and registers precompute hook in runtime', async () => {
    const precomputedSym = Symbol.for('ultraTextPrecomputedSlugMap')
    const root = globalThis as Record<symbol, WeakMap<object, PrecomputedSlugBands> | undefined>
    const map = (root[precomputedSym] ??= new WeakMap())

    const arch = [0, 0, 12, 12, 4, 8, ...line(4, 8, 0, 8), ...line(0, 8, 0, 0)]
    const crowded = Array.from({ length: 70 }, (_, i) => [
      i % 8,
      i,
      (i % 8) + 0.5,
      i + 1,
      (i % 8) + 0.5,
      i + 4,
    ]).flat()
    const outRect = outline(new Float32Array(rectangle()))
    const outArch = outline(new Float32Array(arch), [0, 0, 10, 10])
    const outEmpty = outline(new Float32Array(0), [0, 0, 0, 0])
    const outCrowded = outline(new Float32Array(crowded), [0, 0, 8.5, 73])

    const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const reqS: GlyphRequest = { key: 'test-font\u0000S', character: 'S', font }
    const reqSpace: GlyphRequest = { key: 'test-font\u0000 ', character: ' ', font }
    const reqCrowd: GlyphRequest = { key: 'test-font\u0000#', character: '#', font }
    const sources = [
      { request: reqS, outline: outArch },
      { request: reqSpace, outline: outEmpty },
      { request: reqA, outline: outRect },
      { request: reqCrowd, outline: outCrowded },
    ]

    const baseline = preprocessSlugGlyphsBatch(sources, { targetPiecesPerBand: 1.5 }, 16, 4)

    for (const o of [outRect, outArch, outEmpty, outCrowded]) {
      map.set(o, precomputeVec4SlugGlyphBands(o.quadratics as Float32Array, o.bbox, 1.5))
    }
    const reused = preprocessSlugGlyphsBatch(sources, { targetPiecesPerBand: 1.5 }, 16, 4)
    expect(reused.curves).toEqual(baseline.curves)
    expect(reused.rows).toEqual(baseline.rows)
    expect(reused.stats).toEqual(baseline.stats)
    expect(reused.glyphs).toEqual(baseline.glyphs)

    // Mismatched targetPiecesPerBand recomputes without error and matches baseline.
    const mismatchTarget = preprocessSlugGlyphsBatch(sources, { targetPiecesPerBand: 4 }, 16, 4)
    const baselineTarget4 = preprocessSlugGlyphsBatch(
      sources.map((s) => ({
        request: s.request,
        outline: { ...s.outline },
      })),
      { targetPiecesPerBand: 4 },
      16,
      4,
    )
    expect(mismatchTarget.curves).toEqual(baselineTarget4.curves)
    expect(mismatchTarget.rows).toEqual(baselineTarget4.rows)
    expect(mismatchTarget.glyphs).toEqual(baselineTarget4.glyphs)

    // Validation still throws even when WeakMap holds an entry for the outline object.
    const badOutline = { ...outRect, unitsPerEm: -1 }
    map.set(
      badOutline,
      precomputeVec4SlugGlyphBands(outRect.quadratics as Float32Array, outRect.bbox, 1.5),
    )
    expect(() =>
      preprocessSlugGlyphsBatch([{ request: reqA, outline: badOutline }], {
        targetPiecesPerBand: 1.5,
      }),
    ).toThrow(/unitsPerEm must be positive/)

    // 17-bit band start limit still throws RangeError when relocating precomputed rows, with advice.
    expect(() =>
      preprocessSlugGlyphsBatch(
        [{ request: reqA, outline: outRect }],
        { targetPiecesPerBand: 1.5 },
        (1 << 17) * 4,
        0,
      ),
    ).toThrow(/17-bit band start limit \(\d+\): too many .* Split it into several texts/)

    // Empty glyph past 17-bit offset clamps empty row to 0 without throwing, matching buildSlugBands.
    const emptyPastLimit = preprocessSlugGlyphsBatch(
      [{ request: reqSpace, outline: outEmpty }],
      { targetPiecesPerBand: 1.5 },
      (1 << 17) * 4,
      0,
    )
    expect(Array.from(emptyPastLimit.rows)).toEqual([0, 0])

    // Runtime registers SLUG_PRECOMPUTE_HOOK during resolveOutlineRequestsFast and clears in finally.
    const hookCalls: (number | null)[] = []
    const hookProvider = vi.fn(() => outline(rectangle()))
    Object.defineProperty(hookProvider, Symbol.for('ultraTextSlugPrecompute'), {
      value: (_signal: AbortSignal, target: number | null) => {
        hookCalls.push(target)
      },
    })
    const backend = await buildSlugBackend(
      rendererHarness(true),
      [reqA],
      { outlineProvider: hookProvider, targetPiecesPerBand: 2.25 },
      new AbortController().signal,
    )
    expect(hookCalls).toEqual([2.25, null])
    backend?.dispose()

    // With compositing: 'shader', runtime does not register a precompute target.
    hookCalls.length = 0
    const shaderBackend = await buildSlugBackend(
      rendererHarness(true),
      [reqA],
      { outlineProvider: hookProvider, compositing: 'shader' },
      new AbortController().signal,
    )
    expect(hookCalls).toEqual([null])
    expect(SLUG_TARGET_PIECES_PER_BAND).toBe(3)
    shaderBackend?.dispose()
  })

  it('deduplicates identical band curve sets across bands in both vec4 and vec2 modes', () => {
    // Tall vertical H-shape: top/bottom vertical stems repeat identical curve sets across interior bands.
    const hShape = [
      ...line(0, 0, 2, 0),
      ...line(2, 0, 2, 4),
      ...line(2, 4, 6, 4),
      ...line(6, 4, 6, 0),
      ...line(6, 0, 8, 0),
      ...line(8, 0, 8, 10),
      ...line(8, 10, 6, 10),
      ...line(6, 10, 6, 6),
      ...line(6, 6, 2, 6),
      ...line(2, 6, 2, 10),
      ...line(2, 10, 0, 10),
      ...line(0, 10, 0, 0),
    ]
    const req: GlyphRequest = { key: 'test-font\u0000H', character: 'H', font }
    for (const vec4Curves of [true, false]) {
      const prepared = preprocessSlugGlyphs(
        [{ request: req, outline: outline(hShape, [0, 0, 8, 10]) }],
        { targetPiecesPerBand: 1, vec4Curves },
      )
      const header = prepared.glyphs.get(req.key)!
      const hCount = header.bandCount & 0xff
      const vCount = header.bandCount >> 8
      expect(hCount).toBeGreaterThanOrEqual(4)
      expect(vCount).toBeGreaterThanOrEqual(4)
      const shift = vec4Curves ? 15 : 14
      const hStarts = new Set<number>()
      for (let b = 0; b < hCount; b++) {
        const row = prepared.rows[b]!
        if ((row & 63) > 0) hStarts.add(row >>> shift)
      }
      // Identical lower/upper stem bands share curveStart instead of emitting duplicate curves.
      expect(hStarts.size).toBeLessThan(hCount)
    }

    // Real TrueType font: verify every band's curves match un-deduplicated piece invariants and shrink buffer.
    const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
    const parsed = parseTrueTypeFont(
      latinBytes.buffer.slice(latinBytes.byteOffset, latinBytes.byteOffset + latinBytes.byteLength),
    )
    const chars = ['I', 'H', 'E', 'F', 'L', 'T', 'B', 'O', 'g', '8']
    const prep = preprocessSlugGlyphs(
      chars.map((ch) => ({
        request: { key: `latin\u0000${ch}`, character: ch, font },
        outline: parsed.outline(ch)!,
      })),
      { targetPiecesPerBand: 1.5 },
    )
    const iHeader = prep.glyphs.get('latin\u0000I')!
    const iHCount = iHeader.bandCount & 0xff
    const iStarts = new Set<number>()
    for (let b = 0; b < iHCount; b++) {
      const row = prep.rows[iHeader.rowBase + b]!
      if ((row & 63) > 0) iStarts.add(row >>> 15)
    }
    expect(iStarts.size).toBeLessThan(iHCount)
  })

  it('checks fragment storage buffer limits before building Slug and falls back cleanly', async () => {
    const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const noFrag = rendererHarness(true)
    Object.assign(noFrag.backend, {
      device: { limits: { maxVertexBuffers: 8, maxStorageBuffersInFragmentStage: 0 } },
    })
    expect(
      await buildSlugBackend(
        noFrag,
        [req],
        { outlineProvider: () => outline(rectangle()), fallback: 'sdf' },
        new AbortController().signal,
      ),
    ).toBeNull()
    await expect(
      buildSlugBackend(
        noFrag,
        [req],
        { outlineProvider: () => outline(rectangle()) },
        new AbortController().signal,
      ),
    ).rejects.toThrow('two fragment storage buffers')

    const compatFour = rendererHarness(true)
    Object.assign(compatFour.backend, {
      device: { limits: { maxVertexBuffers: 8, maxStorageBuffersInFragmentStage: 4 } },
    })
    expect(
      await buildSlugBackend(
        compatFour,
        [req],
        {
          compositing: 'shader',
          fallback: 'sdf',
          outlineProvider: () => ({
            ...outline([]),
            layers: [
              {
                quadratics: rectangle(),
                paint: { type: 'solid', color: [1, 0, 0, 1] },
              },
            ],
          }),
        },
        new AbortController().signal,
      ),
    ).toBeNull()
  })

  it('skips vUltraWindfoilPaint and fragment paint branching when layered with paintLayers: false, and omits unread vUltraFillUv', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const storage = createSlugStorage(
      renderer,
      preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }]),
    )
    const layout: DomLayoutSnapshot = {
      width: 100,
      height: 40,
      glyphs: [
        {
          glyphKey: req.key,
          fontSize: 20,
          originX: 4,
          lineBottom: 20,
          advance: 12,
          block: 0,
          breakBefore: 'none',
          clip: [0, 0, 100, 40],
          color: [0, 0, 0, 1],
          sequence: 0,
          z: 0,
        },
      ],
      rects: [],
      blocks: [],
      requests: [req],
      atlasSignature: '',
      lineCount: 1,
    }
    const backend = (await buildSlugBackend(
      renderer,
      [req],
      { outlineProvider: () => outline(rectangle()), fallback: 'sdf-glyphs', sdfBelowPx: 96 },
      new AbortController().signal,
      {
        build: () =>
          Promise.resolve({
            texture: new Texture(),
            width: 64,
            height: 64,
            pxRange: 12,
            bakeSize: 16,
            mode: 'cpu',
            glyphs: new Map(),
            dispose: () => undefined,
          }),
      },
    ))!
    const geom = backend.createGeometry(layout, 0).geometry
    expect(geom.hasAttribute('windfoilLayer')).toBe(true)
    const build = (mat: SlugMaterial) => {
      const mesh = new Mesh(geom, mat)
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
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
      builder.material = mat
      builder.context.material = mat
      builder.build()
      return { vertex: builder.vertexShader, fragment: builder.fragmentShader }
    }

    const noPaintLayers = new SlugMaterial({
      curves: storage.curves,
      rows: storage.rows,
      layered: true,
      paintLayers: false,
      motion: false,
      tone: { model: 'windows', backdrop: 1 },
      fill: ({ color }) => vec4(color.mul(0.5), 1),
    })
    const withPaintLayers = new SlugMaterial({
      curves: storage.curves,
      rows: storage.rows,
      layered: true,
      paintLayers: true,
      motion: false,
      tone: { model: 'windows', backdrop: 1 },
      fill: ({ uv, color }) => vec4(color.mul(uv.x), 1),
    })
    const a = build(noPaintLayers)
    const b = build(withPaintLayers)

    // `layered: true, paintLayers: false` keeps `windfoilLayer` without paint varying or branching.
    expect(a.vertex).not.toContain('vUltraWindfoilPaint')
    expect(a.fragment).not.toContain('vUltraWindfoilPaint')
    expect(a.vertex).not.toContain('vUltraFillUv')
    expect(a.fragment).not.toContain('vUltraFillUv')

    // `paintLayers: true` and `uv`-reading fill emit both varyings as expected.
    expect(b.vertex).toContain('vUltraWindfoilPaint')
    expect(b.fragment).toContain('vUltraWindfoilPaint')
    expect(b.vertex).toContain('vUltraFillUv')
    expect(b.fragment).toContain('vUltraFillUv')

    noPaintLayers.dispose()
    withPaintLayers.dispose()
    geom.dispose()
    storage.dispose()
    backend.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
    vi.unstubAllGlobals()
  })

  it('grows tight standalone Slug storage buffers in place on append and preserves existing glyphs', async () => {
    const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const reqB: GlyphRequest = { key: 'test-font\u0000B', character: 'B', font }
    const reqC: GlyphRequest = { key: 'test-font\u0000C', character: 'C', font }
    const renderer = rendererHarness(true)
    const destroySpy = vi.spyOn(
      renderer.backend as unknown as { destroyAttribute(a: unknown): void },
      'destroyAttribute',
    )
    const provider = vi.fn((r: GlyphRequest) =>
      outline(r.character === 'A' ? rectangle() : [0, 0, 2, 8, 10, 0, 10, 0, 5, -2, 0, 0]),
    )

    const standalone = await buildStandaloneSlugBackend(
      renderer,
      [reqA],
      { outlineProvider: provider },
      new AbortController().signal,
      false,
    )
    const initialBytes = standalone.storageBytes
    const mat = standalone.createMaterial({ motion: false, maxSequence: 0 }) as unknown as {
      dispose(): void
    }
    const fastAppend = (
      standalone as unknown as Record<symbol, (r: GlyphRequest[], s: AbortSignal) => unknown>
    )[APPEND_FAST]!

    // First append past tight initial capacity grows in place with headroom and destroys old attributes.
    expect(fastAppend([reqA, reqB], new AbortController().signal)).toBe(true)
    expect(standalone.covers(reqA.key)).toBe(true)
    expect(standalone.covers(reqB.key)).toBe(true)
    expect(standalone.storageBytes).toBeGreaterThan(initialBytes)
    expect(destroySpy).toHaveBeenCalledTimes(2)

    // Subsequent append fits inside the grown headroom without reallocating or destroying buffers.
    const grownBytes = standalone.storageBytes
    const addRangeSpy = vi.spyOn(StorageBufferAttribute.prototype, 'addUpdateRange')
    expect(fastAppend([reqA, reqB, reqC], new AbortController().signal)).toBe(true)
    expect(standalone.covers(reqC.key)).toBe(true)
    expect(standalone.storageBytes).toBe(grownBytes)
    expect(destroySpy).toHaveBeenCalledTimes(2)
    expect(addRangeSpy).toHaveBeenCalledTimes(2)

    addRangeSpy.mockRestore()
    destroySpy.mockRestore()
    mat.dispose()
    standalone.dispose()

    // Exceeding device maxStorageBufferBindingSize returns false cleanly without corrupting state.
    const tinyLimitRenderer = rendererHarness(true)
    Object.assign(tinyLimitRenderer.backend, {
      device: { limits: { maxVertexBuffers: 8, maxStorageBufferBindingSize: 64 } },
    })
    const bounded = await buildStandaloneSlugBackend(
      tinyLimitRenderer,
      [reqA],
      { outlineProvider: provider },
      new AbortController().signal,
      false,
    )
    const boundedFast = (
      bounded as unknown as Record<symbol, (r: GlyphRequest[], s: AbortSignal) => unknown>
    )[APPEND_FAST]!
    expect(boundedFast([reqA, reqB], new AbortController().signal)).toBe(false)
    expect(bounded.covers(reqA.key)).toBe(true)
    expect(bounded.covers(reqB.key)).toBe(false)
    bounded.dispose()
  })

  it('emits lean TBDR-coherent WGSL with slug_pack_bands, right-side skipV guard, and single-exit slug_evaluate_face', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    try {
      const req: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
      const prep = preprocessSlugGlyphs([{ request: req, outline: outline(rectangle()) }])
      const storage = createSlugStorage(renderer, prep)
      const { geometry } = createWindfoilGlyphGeometry(snapshot(req.key), prep.glyphs, 0)
      const mat = new SlugMaterial({
        curves: storage.curves,
        rows: storage.rows,
        motion: false,
        clipped: false,
        tone: { model: 'macos' },
      })
      const mesh = new Mesh(geometry, mat)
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
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 100, 40, 0, 0.1, 10)
      builder.material = mat
      builder.context.material = mat
      builder.build()

      // Vertex packs bandData through one WgslCallNode (slug_pack_bands) into flat vUltraSlugBands.
      expect(builder.vertexShader).toContain('fn slug_pack_bands(')
      expect(builder.vertexShader).toContain('vUltraSlugBands')
      // Both gather loops check min(c1.x,c3.x)>=xh before !ht so right-of-pixel curves keep skipV & SIMD coherence.
      const gatherH = builder.fragmentShader.slice(
        builder.fragmentShader.indexOf('fn slug_gather_band('),
        builder.fragmentShader.indexOf('fn slug_gather_band_v('),
      )
      expect(gatherH.indexOf('min(c1.x,c3.x)>=xh')).toBeGreaterThan(-1)
      expect(gatherH.indexOf('min(c1.x,c3.x)>=xh')).toBeLessThan(gatherH.indexOf('if(!ht)'))
      const gatherV = builder.fragmentShader.slice(
        builder.fragmentShader.indexOf('fn slug_gather_band_v('),
        builder.fragmentShader.indexOf('fn slug_evaluate_face('),
      )
      expect(gatherV.indexOf('min(c1.x,c3.x)>=xh')).toBeGreaterThan(-1)
      expect(gatherV.indexOf('min(c1.x,c3.x)>=xh')).toBeLessThan(gatherV.indexOf('if(!ht)'))
      // slug_evaluate_face keeps single-exit reconvergent control flow for TBDR SIMD32 efficiency.
      const faceFn = builder.fragmentShader.slice(
        builder.fragmentShader.indexOf('fn slug_evaluate_face('),
        builder.fragmentShader.indexOf('@fragment'),
      )
      expect(faceFn).toContain('if(sv){cv=min(abs(xc.x), 1.0);}else{')
      expect(faceFn).toContain('return cv;')

      mat.dispose()
      geometry.dispose()
      storage.dispose()
    } finally {
      await renderer.dispose()
      vi.unstubAllGlobals()
    }
  })

  it('hardens append/dispose cleanup in buildStandaloneSlugBackend and buildSlugBackend', async () => {
    const renderer = rendererHarness()
    const rectOutline = outline(rectangle())
    const reqA: GlyphRequest = { key: 'test-font\u0000A', character: 'A', font }
    const reqB: GlyphRequest = { key: 'test-font\u0000B', character: 'B', font }

    // 1. Standalone Slug append() returns rejected Promise on pre-aborted signal & bails on dispose during async append.
    let resolveB!: (o: WindfoilGlyphOutline) => void
    const provider = vi.fn((req: GlyphRequest) =>
      req.key === reqA.key
        ? rectOutline
        : new Promise<WindfoilGlyphOutline>((resolve) => {
            resolveB = resolve
          }),
    )
    const standalone = await buildStandaloneSlugBackend(
      renderer,
      [reqA],
      { outlineProvider: provider },
      new AbortController().signal,
      true,
    )
    const preAbort = new AbortController()
    preAbort.abort(new DOMException('stopped', 'AbortError'))
    const appendPromise = standalone.append!([reqB], preAbort.signal)
    await expect(appendPromise).rejects.toThrow('stopped')

    const inflight = standalone.append!([reqB], new AbortController().signal)
    standalone.dispose()
    resolveB(rectOutline)
    await expect(inflight).resolves.toBe(false)

    // 2. buildSlugBackend append() disposes replacement companion atlas on abort & dispose() runs companionResource even if retained throws.
    const nextTex = new Texture()
    const disposeNextCompanion = vi.fn()
    const disposeBaseCompanion = vi.fn()
    const appendCtrl = new AbortController()
    const reqMissing: GlyphRequest = { key: 'test-font\u0000M', character: 'M', font }
    const baseAtlas: SdfAtlas = {
      texture: new Texture(),
      width: 16,
      height: 16,
      pxRange: 4,
      bakeSize: 32,
      glyphs: new Map<string, GlyphSlot>(),
      mode: 'cpu',
      dispose: disposeBaseCompanion,
    }
    const nextAtlas: SdfAtlas = {
      texture: nextTex,
      width: 16,
      height: 16,
      pxRange: 4,
      bakeSize: 32,
      glyphs: new Map<string, GlyphSlot>(),
      mode: 'cpu',
      dispose: disposeNextCompanion,
    }
    const companionBuilder = {
      build: vi.fn(() => Promise.resolve(baseAtlas)),
      append: vi.fn(() => {
        appendCtrl.abort(new DOMException('append aborted', 'AbortError'))
        return Promise.resolve(nextAtlas)
      }),
    }
    const reqMissing2: GlyphRequest = { key: 'test-font\u0000N', character: 'N', font }
    const slug = await buildSlugBackend(
      renderer,
      [reqA, reqMissing],
      {
        outlineProvider: (req) => (req.key === reqA.key ? rectOutline : null),
        fallback: 'sdf-glyphs',
      },
      new AbortController().signal,
      companionBuilder,
    )
    await expect(slug!.append!([reqMissing2], appendCtrl.signal)).rejects.toThrow('append aborted')
    expect(disposeNextCompanion).toHaveBeenCalledOnce()

    const backendObj = renderer.backend as unknown as { destroyAttribute: ReturnType<typeof vi.fn> }
    backendObj.destroyAttribute.mockImplementationOnce(() => {
      throw new Error('destroy boom')
    })
    expect(() => slug!.dispose()).toThrow('destroy boom')
    expect(disposeBaseCompanion).toHaveBeenCalledOnce()
  })
})
