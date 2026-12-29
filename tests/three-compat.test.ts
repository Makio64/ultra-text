/// <reference types="node" />

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import type * as ThreeWebGpu from 'three/webgpu'
import {
  BundleGroup,
  Group,
  LinearFilter,
  LinearSRGBColorSpace,
  Mesh,
  MeshBasicNodeMaterial,
  Node,
  OrthographicCamera,
  Scene,
  SRGBColorSpace,
  StorageBufferAttribute,
  Texture,
  VarNode,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
  type NodeBuilder,
} from 'three/webgpu'
import { colorSpaceToWorking, Var, vec3, vec4 } from 'three/tsl'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { buildGpuSdfAtlas, generateAtlasMips } from '../src/atlas/gpuEncode.js'
import { atlasDevice } from '../src/atlas/gpuAtlas.js'
import { buildSlugBackend } from '../src/slug/runtime.js'
import { createBatchedGlyphGeometry, createGlyphGeometry } from '../src/text/geometry.js'
import { SdfTextMaterial, type SdfTextMaterialOptions } from '../src/text/SdfTextMaterial.js'
import type { DomLayoutSnapshot, GlyphRequest, SdfAtlas } from '../src/types.js'
import { buildWindfoilBackend } from '../src/windfoil/runtime.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.doUnmock('three/webgpu')
})

function makeAtlas(): SdfAtlas {
  return {
    texture: Object.assign(new Texture(), { generateMipmaps: false, minFilter: LinearFilter }),
    width: 64,
    height: 64,
    bakeSize: 32,
    pxRange: 12,
    mode: 'cpu',
    dispose: () => undefined,
    glyphs: new Map([
      [
        'A',
        {
          key: 'A',
          character: 'A',
          fontKey: 'face',
          u0: 0,
          v0: 0,
          u1: 1,
          v1: 1,
          planeX0: 0,
          planeY0: 0,
          planeX1: 24,
          planeY1: 32,
          descent: 0,
          advance: 24,
        },
      ],
    ]),
  }
}

function makeSnapshot(): DomLayoutSnapshot {
  return {
    width: 64,
    height: 64,
    lineCount: 1,
    atlasSignature: 'A',
    glyphs: [
      {
        glyphKey: 'A',
        fontSize: 32,
        originX: 0,
        lineBottom: 0,
        advance: 24,
        block: 0,
        breakBefore: 'none',
        clip: [0, 0, 64, 64],
        color: [1, 1, 1, 1],
        sequence: 0,
        z: 0,
      },
    ],
    blocks: [],
    rects: [],
    requests: [],
  }
}

interface FlowStackNode extends Node {
  outputNode?: { type?: string }
}

interface BuilderLike extends WGSLNodeBuilder {
  scene: Scene
  camera: OrthographicCamera
  material: Material
  objectSpecific: boolean
  context: { material: Material }
  flowNodes: { vertex: FlowStackNode[]; fragment: FlowStackNode[] }
  observer: unknown
  build(): void
}

function createMaterialHarness({
  batched,
  ...options
}: Partial<SdfTextMaterialOptions> & { batched?: boolean } = {}) {
  vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
  const renderer = readyForShaderGeneration(
    new WebGPURenderer({ canvas: document.createElement('canvas') }),
  )
  vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
  const atlas = makeAtlas()
  const flags = { omitUnclipped: true, omitZeroMeta: true }
  const { geometry } = batched
    ? createBatchedGlyphGeometry([makeSnapshot()], atlas, [{}], 0, flags)
    : createGlyphGeometry(makeSnapshot(), atlas, 0, undefined, flags)
  const material = new SdfTextMaterial({
    atlas: atlas.texture,
    atlasWidth: 64,
    atlasHeight: 64,
    pxRange: 12,
    bakeSize: 32,
    motion: false,
    castShadow: false,
    tone: false,
    ...options,
  })
  const mesh = new Mesh(geometry, material)
  const scene = new Scene()
  scene.add(mesh)
  const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as BuilderLike
  builder.scene = scene
  builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
  builder.material = material
  builder.context.material = material
  return {
    renderer,
    atlas,
    geometry,
    material,
    builder,
    dispose() {
      geometry.dispose()
      material.dispose()
      atlas.texture.dispose()
      vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
      void renderer.dispose()
    },
  }
}

describe('Three.js compatibility boundary', () => {
  it('preserves the streamlined customProgramCacheKey when streamlined setup runs', () => {
    const h = createMaterialHarness({ tone: { model: 'macos', backdrop: '#ffffff' } })
    try {
      const beforeKey = h.material.customProgramCacheKey()
      expect(beforeKey).toBe('MeshBasicNodeMaterial:0:s:d')
      expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe('function')

      h.builder.build()

      expect(h.builder.objectSpecific).toBe(false)
      expect(h.material.customProgramCacheKey()).toBe(beforeKey)
      expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe('function')
      expect(
        h.builder.flowNodes.vertex.some((n) => n.outputNode?.type === 'UltraSdfStreamVertexNode'),
      ).toBe(true)
      expect(
        h.builder.flowNodes.fragment.some(
          (n) => n.outputNode?.type === 'UltraSdfStreamFragmentNode',
        ),
      ).toBe(true)
    } finally {
      h.dispose()
    }
  })

  it.each([
    { batched: false, shadowMaps: true, local: true },
    { batched: true, shadowMaps: true, local: false },
    { batched: false, shadowMaps: false, local: false },
  ])(
    'keeps atlas bindings local when shadow casting forces a fallback ($batched, $shadowMaps)',
    ({ batched, shadowMaps, local }) => {
      const h = createMaterialHarness({ castShadow: true, batched })
      try {
        h.renderer.shadowMap.enabled = shadowMaps
        // Three chooses its cache key before setup. Only the streamlined graph switches
        // textures per draw, so a fallback cached here would reuse the first atlas.
        const initialKey = h.material.customProgramCacheKey()
        h.builder.build()
        expect(h.builder.objectSpecific).toBe(local)
        expect(h.material.customProgramCacheKey() !== initialKey).toBe(local)

        // Three caches the initial key by material version. A second mesh can still
        // use that key after the fallback graph has already been materialized, or after
        // an app turned shadow maps on.
        h.renderer.shadowMap.enabled = true
        const mesh = new Mesh(h.geometry, h.material)
        const second = new WGSLNodeBuilder(mesh, h.renderer) as unknown as BuilderLike
        second.scene = h.builder.scene
        second.camera = h.builder.camera
        second.material = h.material
        second.context.material = h.material
        second.build()
        expect(second.objectSpecific).toBe(!batched)
      } finally {
        h.dispose()
      }
    },
  )

  it.each([
    ['plain', false],
    ['an outline tone', { model: 'outline', backdrop: '#ffffff' }],
    ['the macOS tone', { model: 'macos', backdrop: '#ffffff' }],
  ] as const)('fades with material.opacity after the first draw: %s', (_name, tone) => {
    const h = createMaterialHarness({ tone })
    try {
      const builder = h.builder as unknown as {
        fragmentShader: string
        updateNodes: { isTextureNode?: boolean; update(frame: object): unknown }[]
        uniforms: { fragment: { name: string; node: { value: { w?: number } } }[] }
      }
      h.material.customProgramCacheKey()
      h.builder.build()
      const factor = /let out=vec4f\([^;]*\*\s*[\w.]*?(\w+)\.w\);/.exec(builder.fragmentShader)?.[1]
      const seen = [1, 0.25, 0, 1].map((opacity) => {
        h.material.opacity = opacity
        // The atlas node hands the program the values of the material that draws.
        for (const node of builder.updateNodes) {
          if (node.isTextureNode) node.update({ material: h.material })
        }
        return builder.uniforms.fragment.find((u) => u.name === factor)?.node.value.w
      })
      expect(seen).toEqual([1, 0.25, 0, 1])
    } finally {
      h.dispose()
    }
  })

  it.each([
    'addLineFlowCode',
    'getVaryingFromNode',
    'getPropertyName',
    'getNodeProperties',
  ] as const)('falls back to the public TSL graph when NodeBuilder lacks %s', (missingMethod) => {
    const h = createMaterialHarness()
    try {
      const superSetup = vi.spyOn(MeshBasicNodeMaterial.prototype, 'setup')
      Object.defineProperty(h.builder, missingMethod, {
        value: undefined,
        configurable: true,
      })

      // Three asks for the program key before setup.
      h.material.customProgramCacheKey()
      expect(() => h.material.setup(h.builder as unknown as NodeBuilder)).not.toThrow()
      expect(superSetup).toHaveBeenCalledOnce()
      expect(h.builder.objectSpecific).toBe(true)
      expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe('undefined')
      expect(h.material.positionNode).toBeInstanceOf(Node)
      expect(h.material.colorNode).toBeInstanceOf(Node)
      expect(h.material.maskNode).toBeInstanceOf(Node)
      expect(
        h.builder.flowNodes.vertex.some((n) => n.outputNode?.type === 'UltraSdfStreamVertexNode'),
      ).toBe(false)
      expect(
        h.builder.flowNodes.fragment.some(
          (n) => n.outputNode?.type === 'UltraSdfStreamFragmentNode',
        ),
      ).toBe(false)
      expect(h.material.customProgramCacheKey()).toBe(
        MeshBasicNodeMaterial.prototype.customProgramCacheKey.call(h.material),
      )
    } finally {
      h.dispose()
    }
  })

  it('falls back to the public TSL graph for toned materials when NodeBuilder lacks addLineFlowCode', () => {
    const h = createMaterialHarness({ tone: { model: 'macos', backdrop: '#ffffff' } })
    try {
      Object.defineProperty(h.builder, 'addLineFlowCode', {
        value: undefined,
        configurable: true,
      })

      expect(() => h.material.setup(h.builder as unknown as NodeBuilder)).not.toThrow()
      expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe('undefined')
      expect(h.material.positionNode).toBeInstanceOf(Node)
      expect(h.material.colorNode).toBeInstanceOf(Node)
      expect(h.material.maskNode).toBeInstanceOf(Node)
    } finally {
      h.dispose()
    }
  })

  it.each(['addStack', 'removeStack', 'addFlow', 'context', 'stack'] as const)(
    'falls back to #ef() and super.setup when NodeBuilder lacks %s',
    (missingMember) => {
      const h = createMaterialHarness()
      try {
        const superSetup = vi
          .spyOn(MeshBasicNodeMaterial.prototype, 'setup')
          .mockImplementation(() => undefined)
        Object.defineProperty(h.builder, missingMember, {
          value: undefined,
          configurable: true,
        })

        expect(() => h.material.setup(h.builder as unknown as NodeBuilder)).not.toThrow()
        expect(superSetup).toHaveBeenCalledOnce()
        expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe(
          'undefined',
        )
        expect(h.material.positionNode).toBeInstanceOf(Node)
        expect(h.material.colorNode).toBeInstanceOf(Node)
        expect(h.material.maskNode).toBeInstanceOf(Node)
      } finally {
        h.dispose()
      }
    },
  )

  it('falls back to #ef() and super.setup when setupObserver is unavailable', () => {
    const h = createMaterialHarness()
    try {
      const superSetup = vi
        .spyOn(MeshBasicNodeMaterial.prototype, 'setup')
        .mockImplementation(() => undefined)
      Object.defineProperty(h.material, 'setupObserver', {
        value: undefined,
        configurable: true,
      })

      expect(() => h.material.setup(h.builder as unknown as NodeBuilder)).not.toThrow()
      expect(superSetup).toHaveBeenCalledOnce()
      expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe('undefined')
      expect(h.material.positionNode).toBeInstanceOf(Node)
      expect(h.material.colorNode).toBeInstanceOf(Node)
      expect(h.material.maskNode).toBeInstanceOf(Node)
    } finally {
      h.dispose()
    }
  })

  it('handles setupObserver missing from customProgramCacheKey without throwing', () => {
    const h = createMaterialHarness()
    try {
      Object.defineProperty(h.material, 'setupObserver', {
        value: undefined,
        configurable: true,
      })
      const key = h.material.customProgramCacheKey()
      expect(key).toBe(MeshBasicNodeMaterial.prototype.customProgramCacheKey.call(h.material))
      expect(typeof Object.getOwnPropertyDescriptor(h.material, 'colorNode')?.get).toBe('undefined')
    } finally {
      h.dispose()
    }
  })

  it.each([null, undefined, {}])(
    'guards unexpected setupObserver return value (%o) in streamlined #su()',
    (observerValue) => {
      const h = createMaterialHarness()
      try {
        vi.spyOn(h.material, 'setupObserver').mockReturnValue(
          observerValue as ReturnType<MeshBasicNodeMaterial['setupObserver']>,
        )

        expect(() => h.material.setup(h.builder as unknown as NodeBuilder)).not.toThrow()
        expect(h.builder.observer).toBe(observerValue)
        expect(
          h.builder.flowNodes.vertex.some((n) => n.outputNode?.type === 'UltraSdfStreamVertexNode'),
        ).toBe(true)
        expect(
          h.builder.flowNodes.fragment.some(
            (n) => n.outputNode?.type === 'UltraSdfStreamFragmentNode',
          ),
        ).toBe(true)
      } finally {
        h.dispose()
      }
    },
  )

  it('falls back to Group in DomSdf when BundleGroup is unavailable under renderBundle: true', async () => {
    vi.resetModules()
    vi.doMock('three/webgpu', async (importOriginal) => {
      const mod = await importOriginal<typeof ThreeWebGpu>()
      return {
        ...mod,
        BundleGroup: undefined,
      }
    })
    try {
      const { DomSdf } = await import('../src/dom/DomSdf.js')
      const source = document.body.appendChild(document.createElement('div'))
      vi.spyOn(source, 'getBoundingClientRect').mockReturnValue({
        left: 0,
        top: 0,
        right: 64,
        bottom: 32,
        width: 64,
        height: 32,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      })
      const sharedAtlas = makeAtlas()
      const gpu = {
        initialized: true,
        backend: { isWebGPUBackend: true },
      } as unknown as WebGPURenderer

      const domSdf = await DomSdf.create(gpu, source, {
        renderBundle: true,
        sharedAtlas,
        observe: false,
        motion: { mode: 'none' },
      })

      const bundleFallback = domSdf.children[0]
      expect(bundleFallback).toBeInstanceOf(Group)
      expect((bundleFallback as { isBundleGroup?: boolean } | undefined)?.isBundleGroup).not.toBe(
        true,
      )
      domSdf.dispose()
      source.remove()
      sharedAtlas.texture.dispose()
    } finally {
      vi.doUnmock('three/webgpu')
      vi.resetModules()
    }
  })

  it('falls back to Group in DomSdf when BundleGroup throws during construction', async () => {
    vi.resetModules()
    vi.doMock('three/webgpu', async (importOriginal) => {
      const mod = await importOriginal<typeof ThreeWebGpu>()
      return {
        ...mod,
        BundleGroup: function ThrowingBundleGroup() {
          throw new Error('BundleGroup unsupported')
        },
      }
    })
    try {
      const { DomSdf } = await import('../src/dom/DomSdf.js')
      const source = document.body.appendChild(document.createElement('div'))
      vi.spyOn(source, 'getBoundingClientRect').mockReturnValue({
        left: 0,
        top: 0,
        right: 64,
        bottom: 32,
        width: 64,
        height: 32,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      })
      const sharedAtlas = makeAtlas()
      const gpu = {
        initialized: true,
        backend: { isWebGPUBackend: true },
      } as unknown as WebGPURenderer

      const domSdf = await DomSdf.create(gpu, source, {
        renderBundle: true,
        sharedAtlas,
        observe: false,
        motion: { mode: 'none' },
      })

      const bundleFallback = domSdf.children[0]
      expect(bundleFallback).toBeInstanceOf(Group)
      expect((bundleFallback as { isBundleGroup?: boolean } | undefined)?.isBundleGroup).not.toBe(
        true,
      )
      domSdf.dispose()
      source.remove()
      sharedAtlas.texture.dispose()
    } finally {
      vi.doUnmock('three/webgpu')
      vi.resetModules()
    }
  })

  it('guards null or incomplete renderer.backend in gpuAtlas, slug, and windfoil runtimes', async () => {
    const bareRenderer = {
      initialized: true,
      backend: undefined,
      init: vi.fn(() => Promise.resolve()),
      initTexture: vi.fn(),
    } as unknown as WebGPURenderer

    expect(atlasDevice(bareRenderer)).toBeUndefined()
    expect(atlasDevice({ backend: null } as unknown as WebGPURenderer)).toBeUndefined()

    const tex = new Texture()
    await expect(generateAtlasMips(bareRenderer, tex)).resolves.toBeUndefined()
    tex.dispose()

    const textureUtilsGenerate = vi.fn()
    const nestedMipsRenderer = {
      initialized: true,
      backend: { textureUtils: { generateMipmaps: textureUtilsGenerate } },
      initTexture: vi.fn(),
    } as unknown as WebGPURenderer
    const tex2 = new Texture()
    await generateAtlasMips(nestedMipsRenderer, tex2)
    expect(textureUtilsGenerate).toHaveBeenCalledWith(tex2)
    tex2.dispose()

    const canvas = document.createElement('canvas')
    canvas.width = 4
    canvas.height = 4
    await expect(
      buildGpuSdfAtlas(bareRenderer, {
        canvas,
        width: 4,
        height: 4,
        bakeSize: 32,
        pxRange: 4,
        glyphs: new Map(),
      }),
    ).rejects.toThrow('requires the WebGPU backend')

    const req: GlyphRequest = {
      key: 'face\u0000A',
      character: 'A',
      font: {
        key: 'face',
        canvasFont: '32px sans-serif',
        family: 'sans-serif',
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
    const outlineProvider = () => null
    await expect(
      buildSlugBackend(
        bareRenderer,
        [req],
        { outlineProvider, fallback: 'sdf' },
        new AbortController().signal,
      ),
    ).resolves.toBeNull()
    await expect(
      buildWindfoilBackend(
        bareRenderer,
        [req],
        { outlineProvider, fallback: 'sdf' },
        new AbortController().signal,
      ),
    ).resolves.toBeNull()
  })

  it('asserts the required Three.js API surface ultra-text depends on', () => {
    expect(typeof WebGPURenderer).toBe('function')
    expect(typeof WebGPURenderer.prototype.init).toBe('function')
    expect(typeof WebGPURenderer.prototype.initTexture).toBe('function')
    expect(typeof WebGPURenderer.prototype.getRenderTarget).toBe('function')
    expect(typeof WebGPURenderer.prototype.getMRT).toBe('function')
    expect(typeof WebGPURenderer.prototype.getMaxAnisotropy).toBe('function')

    expect(typeof MeshBasicNodeMaterial).toBe('function')
    expect(typeof MeshBasicNodeMaterial.prototype.setup).toBe('function')
    expect(typeof MeshBasicNodeMaterial.prototype.setupObserver).toBe('function')
    expect(typeof MeshBasicNodeMaterial.prototype.customProgramCacheKey).toBe('function')

    expect(typeof StorageBufferAttribute).toBe('function')
    const storageAttr = new StorageBufferAttribute(new Float32Array(8), 4)
    expect(storageAttr.count).toBe(2)

    expect(typeof BundleGroup).toBe('function')
    const bundle = new BundleGroup()
    expect(bundle).toBeInstanceOf(Group)
    expect(bundle.isBundleGroup).toBe(true)
    const needsUpdateDesc = Object.getOwnPropertyDescriptor(BundleGroup.prototype, 'needsUpdate')
    expect(typeof needsUpdateDesc?.set).toBe('function')

    expect(typeof VarNode).toBe('function')
    expect(typeof Var).toBe('function')
    const varNode = vec4(0).toVar().setAssignable(true)
    expect(varNode.isVarNode).toBe(true)
    expect(varNode.getAssignable()).toBe(true)

    const tex = new Texture()
    expect('mipmapsAutoUpdate' in tex).toBe(true)
    expect((tex as Texture & { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate).toBe(true)
    ;(tex as Texture & { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate = false
    expect((tex as Texture & { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate).toBe(false)
    tex.dispose()

    expect(typeof colorSpaceToWorking).toBe('function')
    expect(LinearSRGBColorSpace).toBe('srgb-linear')
    const converted = colorSpaceToWorking(vec3(1, 1, 1), SRGBColorSpace)
    expect(converted).toBeInstanceOf(Node)
  })

  it('keeps package.json peerDependencies.three at r187 and later', () => {
    const pkg = JSON.parse(readFileSync(resolve(process.cwd(), 'package.json'), 'utf8')) as {
      peerDependencies?: Record<string, string>
      peerDependenciesMeta?: Record<string, { optional?: boolean }>
      scripts?: Record<string, string>
    }
    expect(pkg.peerDependencies?.['three']).toBe('>=0.187.0')
    expect(pkg.peerDependenciesMeta?.['three']?.optional).toBe(true)
    expect(pkg.scripts?.['compat:three']).toBe('node scripts/check-three-compat.js')
  })

  // Every SDF text of one configuration has the same program key. Three may share a graph under
  // that key only if the graph looks its atlas up per draw, which the fallback graph does not:
  // sharing it drew the second text of a scene with the letters of the first one.
  it.each([
    ['shadow maps', { castShadow: true }, {}, { shadowMap: { enabled: true } }],
    ['fog', {}, { fogNode: vec4(1) }, {}],
    ['clipping planes', {}, { clippingContext: { unionPlanes: [{}], intersectionPlanes: [] } }, {}],
    ['several render targets', {}, {}, { getRenderTarget: () => ({ textures: [1, 2] }) }],
    ['the WebGL2 backend', {}, {}, { backend: { isWebGPUBackend: false } }],
    ['a logarithmic depth buffer', {}, {}, { logarithmicDepthBuffer: true }],
  ])('keeps the graph of each text private with %s', (_route, options, onBuilder, onRenderer) => {
    const h = createMaterialHarness(options)
    try {
      vi.spyOn(MeshBasicNodeMaterial.prototype, 'setup').mockImplementation(() => undefined)
      const sharedKey = h.material.customProgramCacheKey()
      const renderer = Object.assign(Object.create(h.renderer) as object, onRenderer)
      const builder = Object.assign(h.builder, onBuilder, { renderer })
      h.material.setup(builder)
      expect(sharedKey).toMatch(/^MeshBasicNodeMaterial:[01]:s:/)
      expect(builder).toHaveProperty('objectSpecific', true)
    } finally {
      h.dispose()
    }
  })

  it('keeps the graph private when a shadow pass built the nodes after a shared first draw', () => {
    const h = createMaterialHarness({ castShadow: true })
    try {
      expect(h.material.customProgramCacheKey()).toMatch(/:s:/)
      h.builder.build()
      expect(h.builder).toHaveProperty('objectSpecific', false)
      // Three reads the mask for the shadow pass, then rebuilds the beauty pass with the key it
      // already holds.
      expect(h.material.maskNode).toBeInstanceOf(Node)
      vi.spyOn(MeshBasicNodeMaterial.prototype, 'setup').mockImplementation(() => undefined)
      h.material.setup(h.builder)
      expect(h.builder).toHaveProperty('objectSpecific', true)
    } finally {
      h.dispose()
    }
  })

  it('lets the meshes of one material share a graph that has its own key', () => {
    const h = createMaterialHarness({ outline: { width: 2 } })
    try {
      vi.spyOn(MeshBasicNodeMaterial.prototype, 'setup').mockImplementation(() => undefined)
      expect(h.material.customProgramCacheKey()).not.toMatch(/:s:/)
      h.material.setup(h.builder)
      expect(h.builder).toHaveProperty('objectSpecific', false)
    } finally {
      h.dispose()
    }
  })

  it.each([
    ['without shadow casting', false],
    ['with the default shadow casting while shadow maps are off', true],
  ])('shares the streamlined graph %s', (_case, castShadow) => {
    const h = createMaterialHarness({ castShadow })
    try {
      h.builder.build()
      expect(h.builder).toHaveProperty('objectSpecific', false)
      expect(
        h.builder.flowNodes.fragment.some(
          (n) => n.outputNode?.type === 'UltraSdfStreamFragmentNode',
        ),
      ).toBe(true)
    } finally {
      h.dispose()
    }
  })
})
