import {
  GLSLNodeBuilder,
  LinearFilter,
  Mesh,
  MeshBasicNodeMaterial,
  OrthographicCamera,
  Scene,
  Texture,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
  type NodeMaterial,
} from 'three/webgpu'
import { float, vec4 } from 'three/tsl'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type * as Rasterize from '../src/atlas/rasterize.js'
import type {
  DomLayoutSnapshot,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
  SdfAtlas,
} from '../src/types.js'
import { createColorLayer } from '../src/atlas/colorTexture.js'
import { createGlyphGeometry } from '../src/text/geometry.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'
import { count, disposeShaderRenderer, fragmentWgsl, shaderRenderer } from './helpers/wgsl-build.js'

const mocks = vi.hoisted(() => ({ snapshot: vi.fn(), raster: vi.fn(), atlas: vi.fn() }))
vi.mock('../src/dom/snapshot.js', () => ({ collectDomSnapshot: mocks.snapshot }))
vi.mock('../src/atlas/rasterize.js', async (original) => ({
  ...(await original<typeof Rasterize>()),
  rasterizeGlyphAtlas: mocks.raster,
}))
vi.mock('../src/atlas/buildAtlas.js', () => ({ buildSdfAtlas: mocks.atlas }))
import { DomSdf } from '../src/dom/DomSdf.js'
import { SdfTextMaterial, type SdfTextMaterialOptions } from '../src/text/SdfTextMaterial.js'

const request: GlyphRequest = {
  key: 'emoji',
  character: '👍🏽',
  font: {
    key: 'face',
    family: 'sans-serif',
    canvasFont: '32px sans-serif',
    weight: '400',
    style: 'normal',
    stretch: 'normal',
    variant: 'normal',
    kerning: 'auto',
    featureSettings: 'normal',
    variationSettings: 'normal',
    opticalSizing: 'auto',
    size: 32,
  },
}
const snapshot: DomLayoutSnapshot = {
  width: 100,
  height: 100,
  lineCount: 1,
  atlasSignature: 'emoji',
  requests: [request],
  blocks: [],
  rects: [],
  glyphs: [0, 1].map((sequence) => ({
    glyphKey: 'emoji',
    originX: sequence * 20,
    lineBottom: 20,
    advance: 20,
    fontSize: 32,
    block: 0,
    breakBefore: 'none',
    clip: [0, 0, 100, 100],
    color: [1, 0, 0, 1],
    sequence,
    z: 1,
  })),
}
const slot: GlyphSlot = {
  key: 'emoji',
  character: '👍🏽',
  fontKey: 'face',
  u0: 0.1,
  v0: 0.5,
  u1: 0.9,
  v1: 0.9,
  planeX0: 0,
  planeY0: 0,
  planeX1: 20,
  planeY1: 20,
  descent: 2,
  advance: 20,
}
function atlas(
  color?: boolean,
): Omit<SdfAtlas, 'dispose'> & { dispose: ReturnType<typeof vi.fn<() => void>> } {
  return {
    texture: new Texture(),
    width: 8,
    height: 8,
    bakeSize: 32,
    pxRange: 4,
    mode: 'cpu',
    glyphs: new Map([['emoji', { ...slot, ...(color === undefined ? {} : { color }) }]]),
    ...(color ? { colorLayer: { texture: new Texture(), top: 4, height: 4 } } : {}),
    dispose: vi.fn<() => void>(),
  }
}
const raster: RasterAtlas = {
  canvas: document.createElement('canvas'),
  width: 8,
  height: 8,
  bakeSize: 32,
  pxRange: 4,
  glyphs: new Map(),
}
const renderer = {} as WebGPURenderer

beforeEach(() => {
  mocks.snapshot.mockReturnValue(snapshot)
  mocks.raster.mockReset().mockResolvedValue(raster)
  mocks.atlas.mockReset().mockResolvedValue(atlas(true))
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('DomSdf colour atlas integration', () => {
  it('releases both owned textures once when a custom fill rejects construction', async () => {
    const owned = atlas(true)
    const sdfDispose = vi.spyOn(owned.texture, 'dispose')
    const colorDispose = vi.spyOn(owned.colorLayer!.texture, 'dispose')
    owned.dispose.mockImplementation(() => {
      owned.texture.dispose()
      owned.colorLayer!.texture.dispose()
    })
    mocks.atlas.mockResolvedValue(owned)
    await expect(
      DomSdf.create(renderer, document.createElement('div'), {
        observe: false,
        fill: () => {
          throw new Error('reject colour fill')
        },
      }),
    ).rejects.toThrow('reject colour fill')
    expect(owned.dispose).toHaveBeenCalledOnce()
    expect(sdfDispose).toHaveBeenCalledOnce()
    expect(colorDispose).toHaveBeenCalledOnce()
  })
  it('requires candidate slots to have been tested before reusing a shared atlas', async () => {
    const untested = atlas()
    const dom = await DomSdf.create(renderer, document.createElement('div'), {
      observe: false,
      sharedAtlas: untested,
    })
    expect(mocks.raster).toHaveBeenCalledOnce()
    expect(dom.stats.colorGlyphs).toBe(2)
    expect(dom.stats.textStorageBytes).toBe(64 + 8 * 4 * 4)
    expect(dom.options.colorGlyphs).toBeUndefined()
    dom.dispose()
    expect(untested.dispose).not.toHaveBeenCalled()
  })
  it.each([true, false])('reuses a verified shared slot with colour=%s', async (color) => {
    const shared = atlas(color)
    const dom = await DomSdf.create(renderer, document.createElement('div'), {
      observe: false,
      sharedAtlas: shared,
    })
    expect(mocks.raster).not.toHaveBeenCalled()
    expect(dom.stats.colorGlyphs).toBe(color ? 2 : 0)
    dom.dispose()
    expect(shared.dispose).not.toHaveBeenCalled()
  })
  it('allows monochrome mode to reuse an untested shared atlas and forwards explicit modes', async () => {
    const dom = await DomSdf.create(renderer, document.createElement('div'), {
      observe: false,
      sharedAtlas: atlas(),
      colorGlyphs: 'none',
    })
    expect(mocks.raster).not.toHaveBeenCalled()
    dom.dispose()
    const fresh = await DomSdf.create(renderer, document.createElement('div'), {
      observe: false,
      colorGlyphs: 'all',
    })
    expect(mocks.raster.mock.calls[0]![2]).toHaveProperty('colorGlyphs', 'all')
    fresh.dispose()
  })
  it('counts the opacity of see-through glyphs in the storage', async () => {
    const seeThrough = atlas(true)
    mocks.atlas.mockResolvedValue({
      ...seeThrough,
      colorLayer: { ...seeThrough.colorLayer!, opacity: () => float(0.5) },
    })
    const dom = await DomSdf.create(renderer, document.createElement('div'), { observe: false })
    expect(dom.stats.textStorageBytes).toBe(64 + 8 * 4 * (4 + 1))
    dom.dispose()
  })
  it('counts colour mip storage and retains the graph across an in-place update', async () => {
    const retained = atlas(true)
    mocks.atlas.mockResolvedValue(retained)
    const dom = await DomSdf.create(renderer, document.createElement('div'), {
      observe: false,
      quality: 'high',
    })
    expect(dom.stats.textStorageBytes).toBe(85 + 4 * (32 + 8 + 2 + 1))
    const meshes: Mesh[] = []
    dom.traverse((object) => {
      if (object instanceof Mesh && object.material instanceof SdfTextMaterial)
        meshes.push(object as Mesh)
    })
    const material = meshes[0]!.material
    await dom.rebuild()
    expect(meshes[0]!.material).toBe(material)
    expect(mocks.atlas).toHaveBeenCalledOnce()
    dom.dispose()
    dom.dispose()
    expect(retained.dispose).toHaveBeenCalledOnce()
  })
  it('revalidates previously untested shared emoji slots when a subset expands', async () => {
    const plain = { ...request, key: 'plain', character: 'A' }
    const shared = {
      ...atlas(),
      glyphs: new Map([
        ['plain', { ...slot, key: 'plain', character: 'A' }],
        ['emoji', slot],
      ]),
    }
    mocks.snapshot.mockReturnValue({
      ...snapshot,
      atlasSignature: 'plain',
      requests: [plain],
      glyphs: [{ ...snapshot.glyphs[0]!, glyphKey: 'plain' }],
    })
    const dom = await DomSdf.create(renderer, document.createElement('div'), {
      observe: false,
      sharedAtlas: shared,
    })
    expect(mocks.raster).not.toHaveBeenCalled()
    mocks.snapshot.mockReturnValue({
      ...snapshot,
      atlasSignature: 'plain+emoji',
      requests: [plain, request],
      glyphs: [{ ...snapshot.glyphs[0]!, glyphKey: 'plain' }, snapshot.glyphs[1]!],
    })
    await dom.rebuild()
    expect(mocks.raster).toHaveBeenCalledOnce()
    expect(dom.atlasTexture).not.toBe(shared.texture)
    dom.dispose()
    expect(shared.dispose).not.toHaveBeenCalled()
  })

  it.each([true, false])(
    'updates the colour shader when a shared subset gains bitmap SVG (text colour=%s)',
    async (textColor) => {
      const shape: GlyphRequest = {
        ...request,
        key: 'bitmap',
        character: '\ufffc',
        shape: { bitmap: true, paths: [], box: [1000, 1000], bounds: [0, 0, 1000, 1000] },
      }
      const shared = {
        ...atlas(true),
        glyphs: new Map([
          ['emoji', { ...slot, color: textColor }],
          ['bitmap', { ...slot, key: 'bitmap', character: '\ufffc', color: true }],
        ]),
      }
      const fresh = {
        ...atlas(true),
        glyphs: new Map([
          ['emoji', slot],
          ['bitmap', { ...slot, key: 'bitmap', character: '\ufffc', color: true }],
        ]),
      }
      mocks.atlas.mockResolvedValue(fresh)
      const textMaterial = (dom: DomSdf): SdfTextMaterial | undefined => {
        let result: SdfTextMaterial | undefined
        dom.traverse((object) => {
          if (object instanceof Mesh && object.material instanceof SdfTextMaterial)
            result = object.material
        })
        return result
      }
      const dom = await DomSdf.create(renderer, document.createElement('div'), {
        observe: false,
        sharedAtlas: shared,
        colorGlyphs: 'none',
        svg: true,
      })
      expect(mocks.raster).not.toHaveBeenCalled()
      const original = textMaterial(dom)
      mocks.snapshot.mockReturnValue({
        ...snapshot,
        atlasSignature: 'emoji+bitmap',
        requests: [request, shape],
        glyphs: [
          ...snapshot.glyphs,
          { ...snapshot.glyphs[0]!, glyphKey: 'bitmap', shapeGroup: 0, sequence: 2 },
        ],
      })
      await dom.rebuild()
      if (textColor) {
        expect(mocks.raster).toHaveBeenCalledOnce()
        expect(dom.atlasTexture).toBe(fresh.texture)
      } else {
        expect(mocks.raster).not.toHaveBeenCalled()
        expect(dom.atlasTexture).toBe(shared.texture)
      }
      expect(textMaterial(dom)).not.toBe(original)
      dom.dispose()
      expect(shared.dispose).not.toHaveBeenCalled()
    },
  )

  it('reads the opacity of see-through glyphs for the ink, its outline, drop and cast shadow', async () => {
    const renderer = shaderRenderer()
    const data = new Uint8Array(8 * 4 * 4)
    const reads = (material: NodeMaterial): readonly [textures: number, samples: number] => {
      const wgsl = fragmentWgsl(renderer, material)
      return [count(wgsl, /: texture_2d<f32>;/g), count(wgsl, /textureSample\w*\(/g)]
    }
    const shaders = (opacity: boolean, options: Partial<SdfTextMaterialOptions>) => {
      const { colorLayer: _, ...built } = atlas(true)
      const material = new SdfTextMaterial({
        atlas: built.texture,
        atlasWidth: built.width,
        atlasHeight: built.height,
        pxRange: built.pxRange,
        colorLayer: createColorLayer(
          { top: 4, height: 4, data, ...(opacity ? { opacity: new Uint8Array(8 * 4) } : {}) },
          8,
          {},
          1,
        ),
        ...options,
      })
      const { colorNode, positionNode } = (
        renderer as unknown as {
          _getShadowNodes(source: NodeMaterial): Pick<NodeMaterial, 'colorNode' | 'positionNode'>
        }
      )._getShadowNodes(material)
      const shadow = Object.assign(new MeshBasicNodeMaterial(), {
        colorNode,
        positionNode,
        isShadowPassMaterial: true,
      })
      const result = { beauty: reads(material), shadow: reads(shadow) }
      material.dispose()
      shadow.dispose()
      return result
    }
    const toned = { model: 'macos', backdrop: '#ffffff' } as const
    for (const [options, extra] of [
      [{}, 1],
      [{ tone: false }, 1],
      [{ tone: toned }, 1],
      [{ fill: ({ color }) => vec4(color, 0.5) }, 1],
      [{ outline: { width: 1 } }, 2],
      [{ dropShadow: {} }, 2],
      [{ outline: { width: 1 }, dropShadow: {} }, 3],
    ] satisfies [Partial<SdfTextMaterialOptions>, number][]) {
      const solid = shaders(false, options)
      const glass = shaders(true, options)
      expect(glass.beauty).toEqual([solid.beauty[0] + 1, solid.beauty[1] + extra])
      // A light's shadow map takes the exact opacity, which needs neither colour nor tone.
      expect(glass.shadow[0]).toBe(solid.shadow[0] + 1)
      expect(glass.shadow[1]).toBeGreaterThan(solid.shadow[1])
    }
    await disposeShaderRenderer(renderer)
  })

  it('guards colour-band texture fetches with flat vUltraColorGlyph and hoisted gradients in WGSL and GLSL', () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const redeclared = (shader: string): string[] => {
      const scopes = [new Set<string>()]
      const duplicates: string[] = []
      for (const token of shader.matchAll(/[{}]|\blet\s+([A-Za-z_]\w*)/g)) {
        if (token[0] === '{') scopes.push(new Set())
        else if (token[0] === '}') scopes.pop()
        else {
          const scope = scopes.at(-1)!
          if (scope.has(token[1]!)) duplicates.push(token[1]!)
          scope.add(token[1]!)
        }
      }
      return duplicates
    }

    const compile = (opts: Partial<SdfTextMaterialOptions>, withLayer: boolean, webgl: boolean) => {
      const r = readyForShaderGeneration(
        new WebGPURenderer({ canvas: document.createElement('canvas'), forceWebGL: webgl }),
      )
      vi.spyOn(r, 'hasFeature').mockReturnValue(false)
      const built = atlas(true)
      built.texture.minFilter = LinearFilter
      built.texture.generateMipmaps = false
      const colorTex = new Texture()
      colorTex.minFilter = LinearFilter
      colorTex.generateMipmaps = false
      const { geometry } = createGlyphGeometry(
        {
          ...snapshot,
          glyphs: [snapshot.glyphs[0]!],
        },
        built,
        0,
      )
      const material = new SdfTextMaterial({
        atlas: built.texture,
        atlasWidth: built.width,
        atlasHeight: built.height,
        pxRange: built.pxRange,
        ...(withLayer ? { colorLayer: { texture: colorTex, top: 4, height: 4 } } : {}),
        ...opts,
      })
      const mesh = new Mesh(geometry, material)
      const scene = new Scene()
      scene.add(mesh)
      const Builder = webgl ? GLSLNodeBuilder : WGSLNodeBuilder
      const builder = new Builder(mesh, r) as unknown as {
        scene: Scene
        camera: OrthographicCamera
        material: Material
        context: { material: Material }
        build(): void
        vertexShader: string
        fragmentShader: string
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
      builder.material = material
      builder.context.material = material
      builder.build()
      const result = { vertex: builder.vertexShader, fragment: builder.fragmentShader }
      geometry.dispose()
      material.dispose()
      built.texture.dispose()
      colorTex.dispose()
      vi.spyOn(r, 'setAnimationLoop').mockResolvedValue(undefined)
      void r.dispose()
      return result
    }

    for (const webgl of [false, true]) {
      const noLayer = compile({ motion: false }, false, webgl)
      expect(`${noLayer.vertex}\n${noLayer.fragment}`).not.toContain('vUltraColorGlyph')

      for (const opts of [
        { motion: false as const },
        { quality: 'high' as const },
        { outline: { width: 1 }, dropShadow: {} },
        { tone: { model: 'macos' as const, backdrop: '#ffffff' }, shapeTop: 2 },
      ]) {
        const shader = compile(opts, true, webgl)
        if (!webgl) {
          expect(redeclared(shader.vertex)).toEqual([])
          expect(redeclared(shader.fragment)).toEqual([])
          expect(shader.fragment).not.toMatch(/^\s*node(?:Const|Var)\d+\s*;/m)
          expect(shader.fragment).toContain('@interpolate( flat, either ) vUltraColorGlyph')
        } else {
          expect(shader.fragment).toMatch(/^flat +in float vUltraColorGlyph;/m)
        }
        const gradCall = webgl ? 'textureGrad(' : 'textureSampleGrad('
        const sampleAt = shader.fragment.indexOf(gradCall)
        expect(sampleAt).toBeGreaterThan(-1)
        const guardMatch = /if \(\s*\(?\s*vUltraColorGlyph > 0\.5\s*\)?\s*\)\s*\{/.exec(
          shader.fragment.slice(0, sampleAt),
        )
        expect(
          guardMatch,
          shader.fragment.slice(Math.max(0, sampleAt - 400), sampleAt),
        ).not.toBeNull()
        const branchAt = guardMatch!.index
        let depth = 0
        let branchEnd = -1
        for (let i = shader.fragment.indexOf('{', branchAt); i < shader.fragment.length; i++) {
          const ch = shader.fragment[i]
          if (ch === '{') depth++
          else if (ch === '}' && --depth === 0) {
            branchEnd = i
            break
          }
        }
        expect(branchEnd).toBeGreaterThan(sampleAt)
        // Explicit derivatives used for the guarded colour-band fetch must sit before the `if (` branch.
        const derivPattern = webgl ? /dFd[xy]\( vUltraSdfUv \)/g : /dpd[xy]\( vUltraSdfUv \)/g
        const firstDerivs = [...shader.fragment.matchAll(derivPattern)].slice(0, 2)
        expect(firstDerivs).toHaveLength(2)
        for (const match of firstDerivs) {
          expect(match.index).toBeLessThan(branchAt)
        }
      }
    }
  })
})
