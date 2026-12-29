import {
  GLSLNodeBuilder,
  LinearFilter,
  Mesh,
  OrthographicCamera,
  Scene,
  Texture,
  WebGPUBackend,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
} from 'three/webgpu'
import { vec4 } from 'three/tsl'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { collectDomSnapshot } from '../src/dom/snapshot.js'
import { DomSdf } from '../src/dom/DomSdf.js'
import { SdfTextMaterial, type SdfTextMaterialOptions } from '../src/text/SdfTextMaterial.js'
import { createGlyphGeometry } from '../src/text/geometry.js'
import type { DomLayoutSnapshot, SdfAtlas } from '../src/types.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

const rangeRectDescriptor = Object.getOwnPropertyDescriptor(
  Range.prototype,
  'getBoundingClientRect',
)

function createAtlas(): SdfAtlas {
  return {
    texture: Object.assign(new Texture(), { generateMipmaps: false, minFilter: LinearFilter }),
    width: 64,
    height: 64,
    bakeSize: 32,
    pxRange: 12,
    mode: 'cpu',
    dispose: vi.fn(),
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

function generateShader(
  options: Partial<SdfTextMaterialOptions>,
  variant: { webgl?: boolean; shadow?: boolean } = {},
) {
  vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
  const renderer = readyForShaderGeneration(
    new WebGPURenderer({
      canvas: document.createElement('canvas'),
      forceWebGL: variant.webgl === true,
    }),
  )
  vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
  const atlas = createAtlas()
  const layout: DomLayoutSnapshot = {
    width: 64,
    height: 64,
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
        z: 1,
      },
    ],
    rects: [],
    blocks: [],
    requests: [],
    atlasSignature: '',
    lineCount: 1,
  }
  const geometry = createGlyphGeometry(layout, atlas, 0).geometry
  const material = new SdfTextMaterial({
    atlas: atlas.texture,
    atlasWidth: atlas.width,
    atlasHeight: atlas.height,
    pxRange: atlas.pxRange,
    bakeSize: atlas.bakeSize,
    ...options,
  })
  if (variant.shadow) {
    material.colorNode = vec4(1)
    material.maskNode = material.maskShadowNode
    material.positionNode = material.castShadowPositionNode
  }
  const mesh = new Mesh(geometry, material)
  const scene = new Scene()
  scene.add(mesh)
  const Builder = variant.webgl ? GLSLNodeBuilder : WGSLNodeBuilder
  const builder = new Builder(mesh, renderer) as unknown as {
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
  try {
    builder.build()
    return { vertex: builder.vertexShader, fragment: builder.fragmentShader }
  } finally {
    geometry.dispose()
    material.dispose()
    atlas.texture.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  }
}

function redeclaredLocals(shader: string): string[] {
  const counts = new Map<string, number>()
  for (const match of shader.matchAll(/^\s*var\s+(nodeVar\d+)\s*:/gm)) {
    counts.set(match[1]!, (counts.get(match[1]!) ?? 0) + 1)
  }
  return [...counts.entries()].filter(([, n]) => n > 1).map(([name]) => name)
}

function mockRangeBoxes(element: Element) {
  vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 120, 40))
  Object.defineProperty(Range.prototype, 'getBoundingClientRect', {
    configurable: true,
    value: () => new DOMRect(0, 0, 14, 24),
  })
}

function stubCanvas2d() {
  const ctx = {
    font: '',
    textAlign: 'start',
    textBaseline: 'alphabetic',
    fillStyle: '#000',
    strokeStyle: '#000',
    globalAlpha: 1,
    letterSpacing: '0px',
    wordSpacing: '0px',
    direction: 'ltr',
    clearRect: () => undefined,
    fillRect: () => undefined,
    fillText: () => undefined,
    save: () => undefined,
    restore: () => undefined,
    translate: () => undefined,
    scale: () => undefined,
    setTransform: () => undefined,
    measureText: () => ({
      width: 16,
      actualBoundingBoxLeft: 0,
      actualBoundingBoxRight: 16,
      actualBoundingBoxAscent: 24,
      actualBoundingBoxDescent: 6,
      fontBoundingBoxAscent: 26,
      fontBoundingBoxDescent: 6,
    }),
    getImageData: (_x: number, _y: number, width: number, height: number) => {
      const data = new Uint8ClampedArray(width * height * 4)
      for (let i = 0; i < data.length; i += 4) data[i + 3] = 255
      return { data, width, height }
    },
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    () => ctx as unknown as RenderingContext,
  )
}

afterEach(() => {
  document.body.replaceChildren()
  if (rangeRectDescriptor) {
    Object.defineProperty(Range.prototype, 'getBoundingClientRect', rangeRectDescriptor)
  } else {
    Reflect.deleteProperty(Range.prototype, 'getBoundingClientRect')
  }
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('Soft SDF outline & dropShadow blur', () => {
  it('validates finite non-negative blur on outline and dropShadow', () => {
    const atlas = createAtlas()
    const base = {
      atlas: atlas.texture,
      atlasWidth: atlas.width,
      atlasHeight: atlas.height,
      pxRange: atlas.pxRange,
    }
    for (const bad of [-0.1, NaN, Infinity, -Infinity]) {
      expect(() => new SdfTextMaterial({ ...base, dropShadow: { blur: bad } })).toThrow(RangeError)
      expect(() => new SdfTextMaterial({ ...base, outline: { blur: bad } })).toThrow(RangeError)
    }
    const zero = new SdfTextMaterial({
      ...base,
      outline: { width: 1, blur: 0 },
      dropShadow: { blur: 0 },
    })
    zero.dispose()
    atlas.texture.dispose()
  })

  it('emits identical WGSL and GLSL graphs when blur is 0 or omitted', () => {
    for (const webgl of [false, true]) {
      for (const quality of ['standard', 'high'] as const) {
        const omitted = generateShader(
          { quality, outline: { width: 1 }, dropShadow: { offsetX: 2, offsetY: -2 } },
          { webgl },
        )
        const zero = generateShader(
          {
            quality,
            outline: { width: 1, blur: 0 },
            dropShadow: { offsetX: 2, offsetY: -2, blur: 0 },
          },
          { webgl },
        )
        expect(zero.vertex).toBe(omitted.vertex)
        expect(zero.fragment).toBe(omitted.fragment)
      }
    }
  })

  it('expands quad padding and softens SDF ramps safely within pxRange when blur > 0', () => {
    for (const webgl of [false, true]) {
      for (const quality of ['standard', 'high'] as const) {
        const softShadow = generateShader(
          { quality, dropShadow: { offsetX: 2, offsetY: -3, blur: 5 } },
          { webgl },
        )
        // Padding expands by blur: |2| + 5 = 7, |-3| + 5 = 8
        expect(softShadow.vertex).toContain('7.0')
        expect(softShadow.vertex).toContain('8.0')
        expect(softShadow.fragment).toContain('smoothstep(')
        expect(softShadow.fragment).not.toContain('discard')
        if (!webgl) expect(redeclaredLocals(softShadow.fragment)).toEqual([])

        const softOutline = generateShader({ quality, outline: { width: 1, blur: 4 } }, { webgl })
        // Padding expands by width + blur: 1 + 4 = 5
        expect(softOutline.vertex).toContain('5.0')
        expect(softOutline.fragment).toContain('smoothstep(')
        expect(softOutline.fragment).not.toContain('discard')
        if (!webgl) expect(redeclaredLocals(softOutline.fragment)).toEqual([])

        // Pure halo: width 0 + blur > 0
        const halo = generateShader(
          { quality, outline: { width: 0, blur: 3 }, underlay: true },
          { webgl },
        )
        expect(halo.vertex).toContain('3.0')
        expect(halo.fragment).toContain('smoothstep(')
        if (!webgl) expect(redeclaredLocals(halo.fragment)).toEqual([])
      }
    }
    // Shadow-map silhouette stays crisp even when outline has blur
    const crispCast = generateShader({ outline: { width: 1 } }, { shadow: true })
    const blurredCast = generateShader({ outline: { width: 1, blur: 4 } }, { shadow: true })
    expect(blurredCast.fragment).toBe(crispCast.fragment)
  })
})

describe("CSS text-shadow and -webkit-text-stroke auto-capture ('css')", () => {
  it('leaves snapshot unchanged with zero overhead when css effects are not requested', () => {
    const el = document.body.appendChild(document.createElement('div'))
    el.setAttribute('data-text-block', '')
    el.textContent = 'Hi'
    el.style.cssText =
      'font-size: 32px; text-shadow: 2px 4px 6px #ff0000; -webkit-text-stroke: 2px #00ff00;'
    mockRangeBoxes(el)
    const snap = collectDomSnapshot(el)
    expect(snap.dropShadow).toBeUndefined()
    expect(snap.outline).toBeUndefined()
  })

  it('captures computed text-shadow (inverted Y, blur, primary shadow) and -webkit-text-stroke scaled by pixelsPerUnit', async () => {
    const el = document.body.appendChild(document.createElement('div'))
    el.setAttribute('data-text-block', '')
    el.textContent = 'Hi'
    el.style.cssText =
      'font-size: 32px; text-shadow: 4px 6px 8px rgba(16, 32, 48, 0.5), 1px 1px 2px #ffffff; -webkit-text-stroke: 2px rgb(255, 0, 128);'
    mockRangeBoxes(el)

    const snap = await collectDomSnapshot(el, {
      dropShadow: 'css',
      outline: 'css',
      pixelsPerUnit: 2,
    })
    expect(snap.dropShadow).toEqual({
      offsetX: 2,
      offsetY: -3,
      blur: 4,
      color: 0x102030,
      opacity: 0.5,
    })
    expect(snap.outline).toEqual({
      width: 1,
      color: 0xff0080,
      opacity: 1,
    })

    // Also verify Chromium canonical color-first computed text-shadow order
    const realGetComputedStyle = window.getComputedStyle.bind(window)
    vi.spyOn(window, 'getComputedStyle').mockImplementation((target) => {
      const style = realGetComputedStyle(target)
      return new Proxy(style, {
        get(obj, prop) {
          if (prop === 'textShadow') {
            return 'rgba(16, 32, 48, 0.5) 4px 6px 8px, rgb(255, 255, 255) 1px 1px 2px'
          }
          const value = Reflect.get(obj, prop, obj) as unknown
          return typeof value === 'function'
            ? (value as (...args: unknown[]) => unknown).bind(obj)
            : value
        },
      })
    })
    const chromeSnap = await collectDomSnapshot(el, { dropShadow: 'css', pixelsPerUnit: 2 })
    expect(chromeSnap.dropShadow).toEqual({
      offsetX: 2,
      offsetY: -3,
      blur: 4,
      color: 0x102030,
      opacity: 0.5,
    })
  })

  it('falls back to child block style and handles length-first text-shadow without blur', async () => {
    const wrapper = document.body.appendChild(document.createElement('section'))
    const block = wrapper.appendChild(document.createElement('p'))
    block.setAttribute('data-text-block', '')
    block.textContent = 'Child'
    block.style.cssText = 'font-size: 24px; text-shadow: 3px -5px rgb(10, 20, 30);'
    mockRangeBoxes(wrapper)
    mockRangeBoxes(block)

    const snap = await collectDomSnapshot(wrapper, { dropShadow: 'css', outline: 'css' })
    expect(snap.dropShadow).toEqual({
      offsetX: 3,
      offsetY: 5,
      color: 0x0a141e,
      opacity: 1,
    })
    expect(snap.outline).toBeUndefined()
  })

  it('feeds resolved css effects to SdfTextMaterial and updates when CSS changes on rebuild', async () => {
    stubCanvas2d()
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        unobserve = vi.fn()
        disconnect = vi.fn()
      },
    )
    const renderer = {} as WebGPURenderer
    const source = document.body.appendChild(document.createElement('div'))
    source.setAttribute('data-text-block', '')
    source.textContent = 'Glow'
    source.style.cssText = 'font-size: 32px; text-shadow: 2px 4px 6px rgb(255, 0, 0);'
    mockRangeBoxes(source)

    const domSdf = await DomSdf.create(renderer, source, {
      observe: false,
      atlasMode: 'cpu',
      cpuWorker: false,
      dropShadow: 'css',
      outline: 'css',
    })
    const firstMat = ((domSdf.children[0]!.children[0] ?? domSdf.children[0]) as Mesh).material
    expect(firstMat).toBeInstanceOf(SdfTextMaterial)
    expect(domSdf.options.dropShadow).toBe('css')

    source.style.textShadow = '6px 8px 10px rgb(0, 255, 0)'
    await domSdf.rebuild()
    const secondMat = ((domSdf.children[0]!.children[0] ?? domSdf.children[0]) as Mesh).material
    expect(secondMat).not.toBe(firstMat)
    domSdf.dispose()
  })
})

describe("Hybrid SDF<->Slug backend (textBackend: 'auto')", () => {
  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        unobserve = vi.fn()
        disconnect = vi.fn()
      },
    )
  })

  it('cleanly resolves to sdf on non-WebGPU / WebGL2 fallback renderers without throwing', async () => {
    stubCanvas2d()
    const source = document.body.appendChild(document.createElement('div'))
    source.setAttribute('data-text-block', '')
    source.textContent = 'Auto'
    mockRangeBoxes(source)

    const webglRenderer = {
      initialized: true,
      backend: { isWebGLBackend: true },
    } as unknown as WebGPURenderer

    const domSdf = await DomSdf.create(webglRenderer, source, {
      textBackend: 'auto',
      atlasMode: 'cpu',
      cpuWorker: false,
      observe: false,
    })
    expect(domSdf.options.textBackend).toBe('auto')
    expect(domSdf.stats.textBackend).toBe('sdf')
    expect(domSdf.stats.atlasMode).toBe('cpu')
    domSdf.dispose()

    // Also falls back cleanly when WebGPU reports < 7 vertex buffers
    const lowLimitsRenderer = {
      initialized: true,
      backend: { isWebGPUBackend: true, device: { limits: { maxVertexBuffers: 6 } } },
    } as unknown as WebGPURenderer
    const low = await DomSdf.create(lowLimitsRenderer, source, {
      textBackend: 'auto',
      atlasMode: 'cpu',
      cpuWorker: false,
      observe: false,
    })
    expect(low.stats.textBackend).toBe('sdf')
    low.dispose()
  })

  it('resolves to hybrid slug with sdfBelowPx and sdf-glyphs fallback when WebGPU is active', async () => {
    stubCanvas2d()
    const source = document.body.appendChild(document.createElement('div'))
    source.setAttribute('data-text-block', '')
    source.textContent = 'AB'
    mockRangeBoxes(source)

    const webgpuRenderer = {
      initialized: true,
      init: () => Promise.resolve(),
      backend: Object.assign(Object.create(WebGPUBackend.prototype) as object, {
        isWebGPUBackend: true,
        has: () => false,
        destroyAttribute: () => undefined,
      }),
      info: { destroyAttribute: () => undefined },
    } as unknown as WebGPURenderer

    const square = [
      0, 0, 5, 0, 10, 0, 10, 0, 10, 5, 10, 10, 10, 10, 5, 10, 0, 10, 0, 10, 0, 5, 0, 0,
    ]
    const domSdf = await DomSdf.create(webgpuRenderer, source, {
      textBackend: 'auto',
      bakeSize: 64,
      atlasMode: 'cpu',
      cpuWorker: false,
      observe: false,
      slug: {
        outlineProvider: () => ({
          unitsPerEm: 10,
          ascent: 10,
          descent: 0,
          bbox: [0, 0, 10, 10],
          quadratics: square,
        }),
      },
    })
    expect(domSdf.options.textBackend).toBe('auto')
    expect(domSdf.stats.textBackend).toBe('slug')
    expect(domSdf.stats.switchableGlyphs).toBe(2)
    expect(domSdf.atlasTexture).not.toBeNull()
    domSdf.dispose()
  })

  it.each([
    [32, 64, 'sdf'],
    [63.999, 64, 'slug'], // In the transition overlap, keep both.
    [64, 64, 'slug'],
    [80, 64, 'slug'],
    [80, 96, 'sdf'],
  ] as const)(
    'resolves a %ipx upper bound with a %ipx switch to %s',
    async (maxProjectedEmPx, sdfBelowPx, expected) => {
      stubCanvas2d()
      const source = document.body.appendChild(document.createElement('div'))
      source.setAttribute('data-text-block', '')
      source.textContent = 'AB'
      mockRangeBoxes(source)
      const backend = Object.assign(Object.create(WebGPUBackend.prototype) as object, {
        isWebGPUBackend: true,
        has: () => false,
        destroyAttribute: () => undefined,
      })
      const gpu = {
        initialized: true,
        backend,
        info: { destroyAttribute: () => undefined },
      } as unknown as WebGPURenderer
      const provider = vi.fn(() => ({
        unitsPerEm: 10,
        ascent: 10,
        descent: 0,
        bbox: [0, 0, 10, 10] as const,
        quadratics: [
          0, 0, 5, 0, 10, 0, 10, 0, 10, 5, 10, 10, 10, 10, 5, 10, 0, 10, 0, 10, 0, 5, 0, 0,
        ],
      }))
      const text = await DomSdf.create(gpu, source, {
        textBackend: 'auto',
        maxProjectedEmPx,
        bakeSize: 128,
        windfoil: { sdfBelowPx: 160 },
        slug: { outlineProvider: provider, sdfBelowPx },
        atlasMode: 'cpu',
        cpuWorker: false,
        observe: false,
      })
      expect(text.options.textBackend).toBe('auto')
      expect(text.stats.textBackend).toBe(expected)
      expect(text.atlasTexture).not.toBeNull()
      await text.rebuild({ atlas: true })
      expect(text.stats.textBackend).toBe(expected)
      expect(provider.mock.calls.length > 0).toBe(expected === 'slug')
      text.dispose()
    },
  )

  it('validates the maximum only for auto and respects an explicit Slug backend', async () => {
    stubCanvas2d()
    const source = document.body.appendChild(document.createElement('div'))
    source.setAttribute('data-text-block', '')
    source.textContent = 'A'
    mockRangeBoxes(source)
    const backend = Object.assign(Object.create(WebGPUBackend.prototype) as object, {
      isWebGPUBackend: true,
      has: () => false,
      destroyAttribute: () => undefined,
    })
    const gpu = {
      initialized: true,
      backend,
      info: { destroyAttribute: () => undefined },
    } as unknown as WebGPURenderer
    for (const maxProjectedEmPx of [0, -2, NaN, Infinity]) {
      await expect(
        DomSdf.create(gpu, source, {
          textBackend: 'auto',
          maxProjectedEmPx,
          observe: false,
          atlasMode: 'cpu',
          cpuWorker: false,
        }),
      ).rejects.toThrow(/maxProjectedEmPx/)
    }
    const provider = vi.fn(() => null)
    const text = await DomSdf.create(gpu, source, {
      textBackend: 'slug',
      maxProjectedEmPx: 1,
      slug: { outlineProvider: provider, fallback: 'sdf-glyphs' },
      atlasMode: 'cpu',
      cpuWorker: false,
      observe: false,
    })
    expect(provider).toHaveBeenCalled()
    text.dispose()
  })

  it('probes WebGPU and initializes uninitialized renderer before resolving auto to slug or sdf', async () => {
    stubCanvas2d()
    const source = document.body.appendChild(document.createElement('div'))
    source.setAttribute('data-text-block', '')
    source.textContent = 'Auto'
    mockRangeBoxes(source)

    const init = vi.fn(() => {
      lazyState.initialized = true
      lazyState.backend = { isWebGLBackend: true }
      return Promise.resolve()
    })
    const lazyState = {
      initialized: false,
      backend: Object.create(WebGPUBackend.prototype) as object,
      init,
    }
    const lazyWebgl = lazyState as unknown as WebGPURenderer

    const domSdf = await DomSdf.create(lazyWebgl, source, {
      textBackend: 'auto',
      atlasMode: 'cpu',
      cpuWorker: false,
      observe: false,
    })
    expect(init).toHaveBeenCalledOnce()
    expect(domSdf.stats.textBackend).toBe('sdf')
    domSdf.dispose()
  })

  it('matches toned whole-SDF effects and underlay+analytic compositing for translucent and opaque ink', () => {
    const tone = { model: 'windows' as const, backdrop: 1 }
    const whole = generateShader({
      outline: { width: 1, color: 0xff0000 },
      dropShadow: { offsetX: 2, offsetY: -2, opacity: 0.5 },
      tone,
      motion: false,
    })
    const underlay = generateShader({
      outline: { width: 1, color: 0xff0000 },
      dropShadow: { offsetX: 2, offsetY: -2, opacity: 0.5 },
      tone,
      motion: false,
      underlay: true,
    })
    // Both shaders fold `vUltraTextColor.w` into the tone polynomial and clamp final alpha to 1.
    expect(whole.fragment).toMatch(/vUltraTextTone\.x \* \( \w+ \* vUltraTextColor\.w \)/)
    expect(whole.fragment).toMatch(/min\( 1\.0, \( \w+\.w \* vUltraTextColor\.w \) \)/)
    expect(underlay.fragment).toMatch(/vUltraTextTone\.x \* \( \w+ \* vUltraTextColor\.w \)/)
    expect(redeclaredLocals(whole.fragment)).toEqual([])
    expect(redeclaredLocals(underlay.fragment)).toEqual([])

    // Verify numerical luminance parity: black ink (L=0) on white backdrop (B=1) with
    // DirectWrite cubic tone polynomial across translucent (0.25, 0.5) and opaque (1.0) ink.
    const C1 = 0.012522878
    const C2 = 0.682171111
    const C3 = 0.305306011
    const backdrop = 1
    const delta = 0 - backdrop
    const k1 = backdrop * 3 * C3 + C2
    const slope = backdrop * (k1 + C2) + C1 + delta * (k1 + delta * C3)
    const cx = backdrop * (backdrop * (3 * C3) + 2 * C2) + C1
    const cy = backdrop * (3 * C3) + C2
    const toned = (cov: number, op?: number): number => {
      const y = delta * (op !== undefined ? cov * op : cov)
      const val = cov * ((1 / slope) * (cx + y * (cy + y * C3)))
      return op !== undefined ? val : Math.min(1, val)
    }
    const bg = 1
    const fillRgb = 0
    const outlineRgb = 0.8
    const shadowRgb = 0.2
    for (const inkAlpha of [0.25, 0.5, 1.0]) {
      for (const [cov, sil, shCov] of [
        [1, 1, 0],
        [0.5, 1, 0.4],
        [0, 0.7, 0.8],
      ] as const) {
        const inked = toned(cov)
        const ring = Math.max(sil - inked, 0)
        const glyphAlpha = inked + ring
        const shadowAlpha = shCov * 0.5 * (1 - glyphAlpha)
        // Whole SDF with folded tone:
        const compositeFill = toned(cov, inkAlpha)
        const wholeAlphaPre = compositeFill + ring + shadowAlpha
        const wholeRgb =
          wholeAlphaPre > 1e-6
            ? (fillRgb * compositeFill + outlineRgb * ring + shadowRgb * shadowAlpha) /
              wholeAlphaPre
            : 0
        const wholeFinalAlpha = Math.min(1, wholeAlphaPre * inkAlpha)
        const wholeOut = wholeRgb * wholeFinalAlpha + bg * (1 - wholeFinalAlpha)

        // Underlay + Slug analytic over:
        const k = Math.min(1, toned(cov, inkAlpha) * inkAlpha)
        const rest = 1 - k
        const uAlphaPre = (rest < 1e-3 ? sil : ring) + shadowAlpha
        const uRgb =
          uAlphaPre > 1e-6
            ? (outlineRgb * (rest < 1e-3 ? sil : ring) + shadowRgb * shadowAlpha) / uAlphaPre
            : 0
        const uFinalAlpha = Math.min(1, (uAlphaPre / (rest < 1e-3 ? 1 : rest)) * inkAlpha)
        const afterUnderlay = uRgb * uFinalAlpha + bg * (1 - uFinalAlpha)
        const slugOverUnderlay = fillRgb * k + afterUnderlay * (1 - k)

        expect(wholeOut).toBeCloseTo(slugOverUnderlay, 6)
      }
    }
  })
})
