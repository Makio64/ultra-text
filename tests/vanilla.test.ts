import { readFileSync } from 'node:fs'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as RasterModule from '../src/atlas/rasterize.js'
import type { RasterizeOptions } from '../src/atlas/rasterize.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphLayout,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
} from '../src/types.js'

const domMocks = vi.hoisted(() => ({
  snapshot:
    vi.fn<
      (root: HTMLElement, options?: DomSdfOptions) => DomLayoutSnapshot | Promise<DomLayoutSnapshot>
    >(),
  rasterize:
    vi.fn<
      (
        document: Document,
        requests: readonly GlyphRequest[],
        options?: RasterizeOptions,
      ) => Promise<RasterAtlas>
    >(),
  takeSlices: vi.fn<typeof RasterModule.takeRasterSlices>(),
}))

vi.mock('../src/dom/snapshot.js', () => ({
  collectDomSnapshot: domMocks.snapshot,
}))

vi.mock('../src/atlas/rasterize.js', async (importOriginal) => {
  const actual = await importOriginal<typeof RasterModule>()
  domMocks.takeSlices.mockImplementation(actual.takeRasterSlices)
  return {
    ...actual,
    rasterizeGlyphAtlas: domMocks.rasterize,
    takeRasterSlices: domMocks.takeSlices,
  }
})

import { gpuAtlasDevices } from '../src/atlas/coldAtlas.js'
import {
  registerDeferredColorBleed,
  SEED_RING_BYTES,
  TILED_MAX_TEXELS,
} from '../src/atlas/gpuCommon.js'
import {
  destroyDeviceGpuPool,
  getDeviceGpuPool,
  getGpuPoolStats,
  POOL_RING_BYTES,
  trimDeviceGpuPool,
} from '../src/atlas/gpuUpload.js'
import { canUseSpdMips, encodeSpdMips, getSpdMips } from '../src/atlas/gpuMipmaps.js'
import * as vanilla from '../src/vanilla.js'
import { getGlyphDirtyRanges } from '../src/atlas/vanillaCore.js'
import { isImmutableCapture, markUnclippedSnapshot } from '../src/dom/markup.js'
import {
  buildSdfAtlas,
  buildVanillaCpuSdfAtlas,
  buildVanillaGpuSdfAtlas,
  buildVanillaSdfAtlas,
  computeInstanceBounds,
  DomSdf,
  DomText,
  packDecorationInstances,
  packGlyphInstances,
  packRectInstances,
  Text,
  UNIT_QUAD_INDICES,
  UNIT_QUAD_NORMALS,
  UNIT_QUAD_POSITIONS,
  updateDecorationInstances,
  updateGlyphContentInstances,
  updateGlyphInstances,
  updateRectInstances,
  VanillaDomText,
  VanillaText,
  type VanillaGpuDevice,
  type VanillaGpuTexture,
} from '../src/vanilla.js'
import { FakeFontSet } from './helpers/fake-fonts.js'

const font = {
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
} as const

function makeSlot(key: string, color?: boolean): GlyphSlot {
  return {
    key,
    character: key.split('\u0000')[1] ?? 'A',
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
    ...(color ? { color: true } : {}),
  }
}

function makeRaster(withColor = false): RasterAtlas {
  const width = 16
  const height = 16
  const rgba = new Uint8ClampedArray(width * height * 4)
  for (let y = 4; y < 12; y++) {
    for (let x = 4; x < 12; x++) {
      rgba[(y * width + x) * 4 + 3] = 255
    }
  }
  const canvas = {
    width,
    height,
    getContext: () => ({
      getImageData: () => ({ data: rgba }),
      // What a GPU upload does to the canvas before it copies it.
      save: () => undefined,
      restore: () => undefined,
      resetTransform: () => undefined,
      fillRect: () => undefined,
    }),
  } as unknown as HTMLCanvasElement

  const glyphs = new Map<string, GlyphSlot>([
    ['face\u0000A', makeSlot('face\u0000A')],
    ['face\u0000B', makeSlot('face\u0000B', withColor)],
    ['shape\u00000', makeSlot('shape\u00000')],
  ])
  return {
    canvas,
    width,
    height,
    bakeSize: 32,
    pxRange: 4,
    glyphs,
    ...(withColor
      ? {
          colorBand: {
            top: 0,
            height: 8,
            data: new Uint8Array(width * 8 * 4),
          },
        }
      : {}),
  }
}

function makeSnapshot(text = 'AB', width = 200): DomLayoutSnapshot {
  const glyphs = Array.from(text, (ch, idx): GlyphLayout => ({
    glyphKey: `face\u0000${ch}`,
    fontSize: 32,
    originX: idx * 16,
    lineBottom: 24,
    advance: 16,
    block: 0,
    breakBefore: idx === 0 ? 'none' : 'soft',
    clip: [0, 0, width, 60],
    color: [0.1, 0.2, 0.3, 1],
    sequence: idx,
    z: idx === 0 ? -1 : 2,
    decorations: [
      {
        line: 'underline',
        color: [0.1, 0.2, 0.3, 1],
        thickness: 2,
        offset: 3,
      },
    ],
    decorationWidth: 14,
  }))
  const requests: GlyphRequest[] = [...new Set(text)].map((ch) => ({
    key: `face\u0000${ch}`,
    character: ch,
    font,
  }))
  return {
    width,
    height: 60,
    lineCount: 1,
    atlasSignature: `face:${text}`,
    requests,
    glyphs,
    rects: [
      {
        rect: [0, 0, width, 60],
        color: [0.9, 0.9, 0.9, 1],
        radius: 6,
        z: -2,
        receiveShadow: false,
      },
      {
        rect: [4, 4, width - 4, 56],
        color: [1, 1, 1, 1],
        radius: 4,
        z: -1,
        receiveShadow: true,
      },
    ],
    blocks: [
      {
        left: 0,
        firstBaseline: 20,
        linePitch: 24,
        width,
        clip: [0, 0, width, 60],
      },
    ],
  }
}

function makeMockGpuDevice(
  options: {
    rejectScope?: string
    limits?: Partial<NonNullable<VanillaGpuDevice['limits']>>
  } = {},
): {
  device: VanillaGpuDevice
  textures: (VanillaGpuTexture & { destroyed: boolean })[]
  buffers: { destroyed: boolean }[]
} {
  const textures: (VanillaGpuTexture & { destroyed: boolean })[] = []
  const buffers: { destroyed: boolean }[] = []

  const device: VanillaGpuDevice = {
    limits: {
      maxTextureDimension2D: 4096,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxBufferSize: 64 * 1024 * 1024,
      ...options.limits,
    },
    queue: {
      writeBuffer: vi.fn(),
      writeTexture: vi.fn(),
      copyExternalImageToTexture: vi.fn(),
      submit: vi.fn(),
    },
    createShaderModule: vi.fn(() => ({})),
    createComputePipeline: vi.fn(() => ({
      getBindGroupLayout: vi.fn(() => ({})),
    })),
    createRenderPipeline: vi.fn(() => ({
      getBindGroupLayout: vi.fn(() => ({})),
    })),
    createSampler: vi.fn(() => ({})),
    createBuffer: vi.fn(() => {
      const buf = {
        destroyed: false,
        destroy() {
          buf.destroyed = true
        },
      }
      buffers.push(buf)
      return buf
    }),
    createTexture: vi.fn((desc: Parameters<VanillaGpuDevice['createTexture']>[0]) => {
      const [w, h] = desc.size
      const tex = {
        width: w,
        height: h,
        depthOrArrayLayers: 1,
        mipLevelCount: desc.mipLevelCount ?? 1,
        sampleCount: 1,
        dimension: '2d',
        format: desc.format,
        usage: desc.usage,
        label: desc.label ?? '',
        destroyed: false,
        createView: vi.fn(() => ({})),
        destroy: vi.fn(() => {
          tex.destroyed = true
        }),
      }
      textures.push(tex)
      return tex
    }),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(() => ({
      copyTextureToBuffer: vi.fn(),
      beginComputePass: vi.fn(() => ({
        setPipeline: vi.fn(),
        setBindGroup: vi.fn(),
        dispatchWorkgroups: vi.fn(),
        end: vi.fn(),
      })),
      beginRenderPass: vi.fn(() => ({
        setPipeline: vi.fn(),
        setBindGroup: vi.fn(),
        draw: vi.fn(),
        end: vi.fn(),
      })),
      finish: vi.fn(() => ({})),
    })),
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn(() =>
      Promise.resolve(options.rejectScope ? { message: options.rejectScope } : null),
    ),
  }

  return { device, textures, buffers }
}

describe('ultra-text/vanilla module boundary', () => {
  it('has zero runtime imports from three, three/webgpu, or three/tsl', () => {
    for (const file of [
      'src/vanilla.ts',
      'src/atlas/coldAtlas.ts',
      'src/atlas/vanillaCore.ts',
      'src/atlas/vanillaCpuAtlas.ts',
      'src/atlas/vanillaExtras.ts',
      'src/atlas/vanillaBounds.ts',
      'src/atlas/vanillaRects.ts',
      'src/atlas/vanillaGpuHelpers.ts',
      'src/atlas/gpuCommon.ts',
    ]) {
      const source = readFileSync(file, 'utf8')
      expect(source).not.toMatch(/from\s+['"]three(?:\/[^'"]*)?['"]/)
      expect(source).not.toMatch(/import\s*\(\s*['"]three(?:\/[^'"]*)?['"]\s*\)/)
    }
    const core = readFileSync('src/atlas/vanillaCore.ts', 'utf8')
    expect(core).not.toMatch(/from\s+['"]\.\/cpuSdf\.js['"]/)
    expect(core).not.toMatch(/^\s*import\s*\{[^}]*\}\s*from\s+['"]\.\.\/text\/reflow\.js['"]/m)
  })

  it('exports the complete engine-agnostic API and aliases', () => {
    expect(DomText).toBe(VanillaDomText)
    expect(DomSdf).toBe(VanillaDomText)
    expect(Text).toBe(VanillaText)
    expect(buildSdfAtlas).toBe(buildVanillaSdfAtlas)
    expect(UNIT_QUAD_POSITIONS).toHaveLength(12)
    expect(UNIT_QUAD_NORMALS).toHaveLength(12)
    expect(UNIT_QUAD_INDICES).toEqual(new Uint16Array([0, 1, 2, 0, 2, 3]))
    expect(typeof vanilla.encodeSdfFromAlpha).toBe('function')
    expect(typeof vanilla.resolveDomTextTone).toBe('function')
    expect(typeof vanilla.svgToWindfoilOutlines).toBe('function')
  })
})

describe('buildVanillaCpuSdfAtlas, buildVanillaGpuSdfAtlas, and buildVanillaSdfAtlas', () => {
  it('builds a CPU SDF atlas without a GPUDevice and uploads when a device is provided', async () => {
    const raster = makeRaster(true)
    const cpuOnly = await buildVanillaCpuSdfAtlas(raster, { cpuWorker: false })
    expect(cpuOnly.mode).toBe('cpu')
    expect(cpuOnly.data).toBeInstanceOf(Uint8Array)
    expect(cpuOnly.data?.byteLength).toBe(raster.width * raster.height)
    expect(cpuOnly.gpuTexture).toBeUndefined()
    expect(cpuOnly.colorLayer?.data).toBeInstanceOf(Uint8Array)
    cpuOnly.dispose()
    cpuOnly.dispose()

    const { device, textures } = makeMockGpuDevice()
    const withDevice = await buildVanillaCpuSdfAtlas(raster, {
      cpuWorker: false,
      device: { device },
      mipmaps: true,
      anisotropy: 4,
    })
    expect(withDevice.mode).toBe('cpu')
    expect(withDevice.gpuTexture).toBeDefined()
    expect(withDevice.colorLayer?.gpuTexture).toBeDefined()
    expect(withDevice.anisotropy).toBe(4)
    withDevice.dispose()
    expect(textures.every((t) => t.destroyed)).toBe(true)
  })

  it('builds a GPU JFA SDF atlas on a raw GPUDevice and cleans up scratch buffers', async () => {
    const raster = makeRaster(true)
    const { device, textures, buffers } = makeMockGpuDevice()
    const atlas = await buildVanillaGpuSdfAtlas(device, raster, {
      mipmaps: true,
      anisotropy: 8,
    })
    expect(atlas.mode).toBe('gpu')
    expect(atlas.gpuTexture).toBeDefined()
    expect(atlas.colorLayer?.gpuTexture).toBeDefined()
    expect(atlas.mipmaps).toBe(true)
    expect(atlas.anisotropy).toBe(8)
    // Cold Build #1 cleans up all scratch buffers and ring immediately; Build #2 activates pooling.
    expect(buffers.every((b) => b.destroyed)).toBe(true)
    expect(getGpuPoolStats(device)?.idle).toBe(0)
    const atlas2 = await buildVanillaGpuSdfAtlas(device, raster, {
      mipmaps: true,
      anisotropy: 8,
    })
    expect(getGpuPoolStats(device)?.idle).toBeGreaterThan(0)
    trimDeviceGpuPool(device)
    destroyDeviceGpuPool(device)
    expect(buffers.every((b) => b.destroyed)).toBe(true)

    atlas.dispose()
    atlas2.dispose()
    atlas.dispose()
    expect(textures.every((t) => t.destroyed)).toBe(true)

    vi.stubGlobal('GPUTextureUsage', {
      COPY_SRC: 1,
      COPY_DST: 2,
      TEXTURE_BINDING: 4,
      STORAGE_BINDING: 8,
      RENDER_ATTACHMENT: 16,
    })
    vi.stubGlobal('GPUBufferUsage', { COPY_DST: 8, UNIFORM: 64, STORAGE: 128 })
    try {
      const tier1 = makeMockGpuDevice({ limits: { maxComputeInvocationsPerWorkgroup: 256 } })
      Object.assign(tier1.device, {
        features: { has: (name: string) => name === 'texture-formats-tier1' },
      })
      const tier1Atlas = await buildVanillaGpuSdfAtlas(tier1.device, raster, { mipmaps: true })
      expect(tier1Atlas.mode).toBe('gpu')
      // Small tier-1 atlases use 1-pass tiledStoreMain + SPD compute mipmaps (uniform ring only).
      const createBufSizes = (
        tier1.device.createBuffer as unknown as { mock: { calls: [{ size: number }][] } }
      ).mock.calls.map(([desc]) => desc.size)
      expect(createBufSizes).toContain(POOL_RING_BYTES)
      expect(
        (tier1.device.createCommandEncoder as unknown as { mock: { calls: unknown[] } }).mock.calls,
      ).toHaveLength(2)
      // Medium tier-1 atlases (64 Ki < texels <= 1 Mi) run the strip kernel over one full-size
      // one-channel upload (the pool rounds its width up; the field itself is 1968 wide).
      const stripRaster = { ...raster, width: 1968, height: 192 }
      const stripAtlas = await buildVanillaGpuSdfAtlas(tier1.device, stripRaster, {
        mipmaps: false,
      })
      const stripTexSizes = (
        tier1.device.createTexture as unknown as {
          mock: { calls: [{ size: [number, number]; format: string }][] }
        }
      ).mock.calls
        .filter(([desc]) => desc.format === 'r8unorm')
        .map(([desc]) => desc.size)
      expect(stripTexSizes).toContainEqual([1984, 192])

      // Headroom atlases up to 1_048_576 texels (e.g. 1988x352 = 699,776) stay on tiled12 strip.
      const headroomRaster = { ...raster, width: 1988, height: 352 }
      const headroomAtlas = await buildVanillaGpuSdfAtlas(tier1.device, headroomRaster, {
        mipmaps: false,
      })

      // Larger tier-1 atlases (> 1_048_576 texels) use sepHorizPx12 + sepVertStoreMain with pooled seed buffer.
      const largeRaster = { ...raster, width: 1024, height: 1088 }
      const largeAtlas = await buildVanillaGpuSdfAtlas(tier1.device, largeRaster, {
        mipmaps: false,
      })
      const largeBufSizes = (
        tier1.device.createBuffer as unknown as { mock: { calls: [{ size: number }][] } }
      ).mock.calls.map(([desc]) => desc.size)
      expect(largeBufSizes).toContain(SEED_RING_BYTES)
      destroyDeviceGpuPool(tier1.device)
      expect(tier1.buffers.every((b) => b.destroyed)).toBe(true)
      tier1Atlas.dispose()
      stripAtlas.dispose()
      headroomAtlas.dispose()
      largeAtlas.dispose()
      expect(
        tier1.textures.filter((t) => !t.label?.includes('spd-scratch')).every((t) => t.destroyed),
      ).toBe(true)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('rejects oversized GPU atlases and device error scope failures, and falls back in auto mode', async () => {
    const raster = makeRaster(false)
    const smallDevice = makeMockGpuDevice({ limits: { maxTextureDimension2D: 8 } }).device
    await expect(buildVanillaGpuSdfAtlas(smallDevice, raster)).rejects.toThrow(
      /maxTextureDimension2D/,
    )

    const rejecting = makeMockGpuDevice({ rejectScope: 'validation failed' })
    await expect(buildVanillaGpuSdfAtlas(rejecting.device, raster)).rejects.toThrow(
      /validation failed/,
    )
    expect(rejecting.textures.every((t) => t.destroyed)).toBe(true)

    const fallback = await buildVanillaSdfAtlas(rejecting.device, raster, {
      mode: 'auto',
      cpuWorker: false,
    })
    expect(fallback.mode).toBe('cpu')
    fallback.dispose()

    await expect(buildVanillaSdfAtlas(null, raster, { mode: 'gpu' })).rejects.toThrow(
      /requires a WebGPU GPUDevice/,
    )
  })

  it.each(['cpu', 'gpu'] as const)(
    'releases every texture on %s colour upload failure',
    async (mode) => {
      const raster = makeRaster(true)
      for (const failure of ['allocation', 'write', 'mip']) {
        const { device, textures, buffers } = makeMockGpuDevice()
        const createTexture = vi.spyOn(device, 'createTexture')
        const allocate = createTexture.getMockImplementation()!
        const error = new Error(failure)
        createTexture.mockImplementation((descriptor) => {
          if (descriptor.format === 'rgba8unorm-srgb' && failure === 'allocation') throw error
          const texture = allocate(descriptor)
          if (descriptor.format === 'rgba8unorm-srgb' && failure === 'mip') {
            vi.spyOn(texture, 'createView').mockImplementationOnce(() => {
              throw error
            })
          }
          return texture
        })
        vi.spyOn(device.queue, 'writeTexture').mockImplementation(({ texture }) => {
          if (texture.format === 'rgba8unorm-srgb' && failure === 'write') throw error
        })

        await expect(
          buildVanillaSdfAtlas(device, raster, { mode, mipmaps: true, cpuWorker: false }),
        ).rejects.toBe(error)
        expect(textures.some((texture) => texture.format === 'r8unorm')).toBe(true)
        for (const texture of textures)
          expect(vi.spyOn(texture, 'destroy')).toHaveBeenCalledTimes(1)
        expect(buffers.every((buffer) => buffer.destroyed)).toBe(true)
        destroyDeviceGpuPool(device)
      }
    },
  )

  it('keeps only the fallback textures when a GPU colour upload fails in auto mode', async () => {
    const raster = makeRaster(true)
    const { device, textures } = makeMockGpuDevice()
    vi.spyOn(device.queue, 'writeTexture').mockImplementationOnce(() => {
      throw new Error('colour upload failed')
    })
    const atlas = await buildVanillaSdfAtlas(device, raster, { cpuWorker: false, mipmaps: true })
    expect(atlas.mode).toBe('cpu')
    expect(textures.filter((texture) => !texture.destroyed)).toEqual([
      atlas.gpuTexture,
      atlas.colorLayer!.gpuTexture,
    ])
    atlas.dispose()
    atlas.dispose()
    for (const texture of textures) expect(vi.spyOn(texture, 'destroy')).toHaveBeenCalledTimes(1)
    destroyDeviceGpuPool(device)
  })
})

describe('typed-array instance buffer packing and in-place updates', () => {
  it('preserves shape-group motion ordinals across missing glyphs and explicit overrides', () => {
    const raster = makeRaster(false)
    const base = makeSnapshot('AXBAA')
    const layout = {
      ...base,
      glyphs: base.glyphs.map((glyph, i) => ({
        ...glyph,
        ...(i < 4 ? { shapeGroup: i === 1 ? 9 : 7 } : {}),
        ...(i === 0 ? { motionOrigin: [4, 5, 19] as const } : {}),
      })),
    }
    const packed = packGlyphInstances(layout, raster)
    const ordinals = (): number[] => Array.from(packed.runMotion!).filter((_, i) => i % 3 === 2)
    expect(ordinals()).toEqual([19, 2, 2, 3])
    const explicit = new Float32Array([0, 11, 12])
    updateGlyphInstances(packed, layout, raster, 0, explicit)
    expect(ordinals()).toEqual([19, 12, 3, 4])
    updateGlyphContentInstances(packed, layout, raster)
    expect(ordinals()).toEqual([19, 2, 2, 3])
  })

  it('rechecks drawable membership and keeps decoration writes transactional', () => {
    const snapshot = makeSnapshot('AB')
    const source = new Float32Array([0, 1, 2, 3, 4, 5, 6, 7])
    const included = new Set(snapshot.glyphs.map((glyph) => glyph.glyphKey))
    const drawable = vi.fn((key: string) => included.has(key))
    const packed = packDecorationInstances(snapshot, source, drawable)!
    expect(drawable).toHaveBeenCalledTimes(2)
    const before = packDecorationInstances(snapshot, source, () => true)
    included.delete(snapshot.glyphs[0]!.glyphKey)
    expect(updateDecorationInstances(packed, snapshot, source, drawable)).toBe(false)
    expect(drawable).toHaveBeenCalledTimes(4)
    expect(packed).toEqual(before)
    const remaining = packDecorationInstances(snapshot, source, drawable)!
    expect(remaining.count).toBe(1)
    expect(Array.from(remaining.rects)).toEqual([0, 1, 2, 3])
    expect(Array.from(remaining.decorationIndices)).toEqual([0])
  })

  it('clears a previous decoration motion origin when it moves to a different glyph', () => {
    const base = makeSnapshot('AB')
    const source = new Float32Array(8)
    const motionOrigin = [1, 2, 3] as const
    const first = { ...base, glyphs: [{ ...base.glyphs[0]!, motionOrigin }, base.glyphs[1]!] }
    const second = { ...base, glyphs: [base.glyphs[0]!, { ...base.glyphs[1]!, motionOrigin }] }
    const drawable = () => true
    const packed = packDecorationInstances(first, source, drawable)!
    expect(updateDecorationInstances(packed, second, source, drawable)).toBe(true)
    expect(packed).toEqual(packDecorationInstances(second, source, drawable))
  })
  it('packs and updates glyph, rect, and decoration buffers in place', async () => {
    const raster = makeRaster(true)
    const atlas = await buildVanillaCpuSdfAtlas(raster, { cpuWorker: false })
    const snap = makeSnapshot('AB', 200)

    const glyphs = packGlyphInstances(snap, atlas, 10)
    expect(glyphs.count).toBe(2)
    expect(glyphs.maxSequence).toBe(1)
    expect(glyphs.bounds.max).toEqual([210, 70, 12])

    const widerSnap = makeSnapshot('AB', 260)
    expect(updateGlyphInstances(glyphs, widerSnap, atlas, 12)).toBe(1)
    expect(glyphs.bounds.max[0]).toBe(272)

    expect(updateGlyphContentInstances(glyphs, snap, atlas, 8)).toBe(1)
    const longerSnap = makeSnapshot('ABA', 200)
    expect(updateGlyphInstances(glyphs, longerSnap, atlas, 8)).toBeNull()
    expect(updateGlyphContentInstances(glyphs, longerSnap, atlas, 8)).toBeNull()

    const plainRects = packRectInstances(snap, false)
    const litRects = packRectInstances(snap, true)
    expect(plainRects?.count).toBe(1)
    expect(litRects?.count).toBe(1)
    expect(plainRects && updateRectInstances(plainRects, widerSnap, false)).toBe(true)

    const drawable = (key: string) => atlas.glyphs.has(key)
    const decorations = packDecorationInstances(snap, glyphs.rects, drawable, 10)
    expect(decorations?.count).toBe(2)
    expect(
      decorations && updateDecorationInstances(decorations, widerSnap, glyphs.rects, drawable, 10),
    ).toBe(true)

    expect(computeInstanceBounds(100, 50, 5, -2, 3)).toEqual({
      min: [-5, -5, -7],
      max: [105, 55, 8],
      center: [50, 25, 0.5],
      radius: Math.hypot(55, 30, 7.5),
    })

    atlas.dispose()
  })

  it('packs and updates repeated consecutive glyphs identically using 1-slot lookup caches', () => {
    const slotA: GlyphSlot = {
      ...makeSlot('face\u0000A'),
      support: { u0: 0.14, v0: 0.28, u1: 0.35, v1: 0.72 },
    }
    const slotB = makeSlot('face\u0000B')
    const lookup = {
      bakeSize: 32,
      glyphs: new Map<string, GlyphSlot>([
        ['face\u0000A', slotA],
        ['face\u0000B', slotB],
      ]),
    }
    const getSpy = vi.spyOn(lookup.glyphs, 'get')
    const hasSpy = vi.spyOn(lookup.glyphs, 'has')
    const snap = makeSnapshot('AAABBB', 200)
    const packed = packGlyphInstances(snap, lookup)
    // 1 lookup for 'A', 1 lookup for 'B' (consecutive repeats reuse 1-slot cache).
    expect(getSpy).toHaveBeenCalledTimes(2)
    expect(Array.from(packed.uvRects.subarray(0, 4))).toEqual(
      Array.from(packed.uvRects.subarray(4, 8)),
    )
    expect(Array.from(packed.uvRects.subarray(4, 8))).toEqual(
      Array.from(packed.uvRects.subarray(8, 12)),
    )
    expect(Array.from(packed.trims!.subarray(0, 4))).toEqual(
      Array.from(packed.trims!.subarray(4, 8)),
    )
    expect(Array.from(packed.colors.subarray(0, 4))).toEqual(
      Array.from(packed.colors.subarray(12, 16)),
    )
    getSpy.mockClear()
    const nextSnap = makeSnapshot('AAABBB', 260)
    expect(updateGlyphContentInstances(packed, nextSnap, lookup)).toBe(5)
    expect(hasSpy).toHaveBeenCalledTimes(2)
    expect(getSpy).toHaveBeenCalledTimes(2)
  })

  it('omits unclipped clips and constant-z zero metadata when opted in, and bails out cleanly on clip or depth changes', () => {
    const lookup = {
      glyphs: new Map([
        ['face\u0000A', makeSlot('face\u0000A')],
        ['face\u0000B', makeSlot('face\u0000B')],
      ]),
      width: 256,
      height: 256,
      bakeSize: 96,
    }
    const base = makeSnapshot('AB', 200)
    const staticSnap: DomLayoutSnapshot = {
      ...base,
      glyphs: base.glyphs.map((g) => ({ ...g, z: 3 })),
    }
    markUnclippedSnapshot(staticSnap)

    // Backward-compatible default allocates clips and metadata
    const defaultPacked = packGlyphInstances(staticSnap, lookup)
    expect(defaultPacked.clips).toBeInstanceOf(Float32Array)
    expect(defaultPacked.metadata).toBeInstanceOf(Float32Array)
    expect(defaultPacked.uniformZ).toBeUndefined()

    // Opted-in omitUnclipped + omitZeroMeta saves 6 floats per glyph (-40% instance buffer)
    const slimPacked = packGlyphInstances(staticSnap, lookup, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(slimPacked.clips).toBeNull()
    expect(slimPacked.metadata).toBeNull()
    expect(slimPacked.uniformZ).toBe(3)
    expect(slimPacked.bounds.min[2]).toBe(0)
    expect(slimPacked.bounds.max[2]).toBe(3)

    // In-place update preserves omitted buffers when clip/depth invariants still hold
    const nextBase = makeSnapshot('BA', 220)
    const nextStatic: DomLayoutSnapshot = {
      ...nextBase,
      glyphs: nextBase.glyphs.map((g) => ({ ...g, z: 5 })),
    }
    markUnclippedSnapshot(nextStatic)
    expect(
      updateGlyphContentInstances(slimPacked, nextStatic, lookup, 0, undefined, {
        omitUnclipped: true,
        omitZeroMeta: true,
      }),
    ).toBe(1)
    expect(slimPacked.uniformZ).toBe(5)

    // Variable z or clipped glyph forces fallback (null on in-place update, allocated on pack)
    const mixedZ: DomLayoutSnapshot = {
      ...staticSnap,
      glyphs: staticSnap.glyphs.map((g, i) => ({ ...g, z: i })),
    }
    expect(updateGlyphInstances(slimPacked, mixedZ, lookup)).toBeNull()

    const clippedSnap: DomLayoutSnapshot = {
      ...base,
      glyphs: [
        { ...base.glyphs[0]!, z: 0 },
        { ...base.glyphs[1]!, z: 0, originX: 198, advance: 20 },
      ],
    }
    expect(updateGlyphInstances(slimPacked, clippedSnap, lookup)).toBeNull()
    const repackedClipped = packGlyphInstances(clippedSnap, lookup, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(repackedClipped.clips).toBeInstanceOf(Float32Array)
    expect(repackedClipped.metadata).toBeNull()
    expect(repackedClipped.uniformZ).toBe(0)
  })
})

describe('VanillaDomText and VanillaText lifecycle', () => {
  let element: HTMLElement

  beforeEach(() => {
    element = document.createElement('div')
    document.body.appendChild(element)
    domMocks.snapshot.mockReset()
    domMocks.rasterize.mockReset()
    domMocks.snapshot.mockImplementation((_el, opts) =>
      makeSnapshot('AB', 200 + (opts?.padding ?? 0)),
    )
    domMocks.rasterize.mockImplementation(() => Promise.resolve(makeRaster(true)))
  })

  afterEach(() => {
    element.remove()
  })

  it('draws its own atlas again, from nothing, when a web font arrives late', async () => {
    const fonts = FakeFontSet.install()
    const frames: FrameRequestCallback[] = []
    vi.stubGlobal('requestAnimationFrame', (run: FrameRequestCallback) => frames.push(run))
    try {
      const { device } = makeMockGpuDevice()
      const instance = await VanillaDomText.create(element, { device })
      const { atlas } = instance
      await instance.rebuild()
      expect(domMocks.rasterize).toHaveBeenCalledOnce()

      fonts.settle(fonts.request('Late'), 'loaded')
      frames.shift()!(0)
      await vi.waitFor(() => {
        expect(instance.atlas).not.toBe(atlas)
      })
      expect(domMocks.rasterize).toHaveBeenCalledTimes(2)
      expect(domMocks.rasterize.mock.calls[1]![2]?.previousAtlas).toBeUndefined()
      await instance.rebuild()
      expect(domMocks.rasterize).toHaveBeenCalledTimes(2)
      instance.dispose()
    } finally {
      vi.unstubAllGlobals()
      Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('reads its first layout in the web font that laying it out asks for', async () => {
    const fonts = FakeFontSet.install()
    try {
      const { device } = makeMockGpuDevice()
      fonts.settle(fonts.request('Unused'), 'error')
      const asked: ReturnType<FakeFontSet['request']>[] = []
      vi.spyOn(element, 'getBoundingClientRect').mockImplementation(() => {
        if (!asked.length) asked.push(fonts.request('Web'))
        return new DOMRect()
      })
      const created = VanillaDomText.create(element, { device }, { observe: false })
      await vi.waitFor(() => {
        expect(asked).toHaveLength(1)
      })
      await new Promise((resolve) => setTimeout(resolve, 5))
      expect(domMocks.snapshot).not.toHaveBeenCalled()
      fonts.settle(asked[0]!, 'loaded')
      const instance = await created
      expect(domMocks.snapshot).toHaveBeenCalledOnce()
      instance.dispose()
    } finally {
      Reflect.deleteProperty(document, 'fonts')
    }
  })

  it('uses packed geometry as the baseline after exposing a snapshot to JavaScript', async () => {
    const instance = await VanillaDomText.create(element, null, {
      cpuWorker: false,
      observe: false,
    })
    expect(domMocks.rasterize.mock.calls[0]![2]).toHaveProperty('trimSideBearings', true)
    const originalX = instance.glyphs.rects[0]!
    const snapshot = instance.snapshot!
    Object.assign(snapshot.glyphs[0]!, { originX: snapshot.glyphs[0]!.originX + 17 })
    domMocks.snapshot.mockImplementation(() => snapshot)
    await instance.rebuild()
    expect(instance.glyphs.rects[0]).toBeCloseTo(originalX + 17)
    Object.assign(snapshot.glyphs[0]!, { originX: snapshot.glyphs[0]!.originX + 6 })
    await instance.rebuild()
    expect(instance.glyphs.rects[0]).toBeCloseTo(originalX + 23)
    instance.dispose()
  })

  it('preserves the last successful reflow snapshot across an interrupted pack', async () => {
    const instance = await VanillaDomText.create(element, null, {
      reflowable: true,
      cpuWorker: false,
    })
    const initial = instance.snapshot!
    const expected = vanilla.reflowSnapshot(initial, 160)
    instance.reflow(160)
    vi.spyOn(instance.atlas.glyphs, 'get').mockImplementationOnce(() => {
      throw new Error('atlas lookup failed')
    })
    expect(() => instance.reflow(20)).toThrow('atlas lookup failed')
    expect(instance.width).toBe(160)
    expect(instance.snapshot).toEqual(expected)
    instance.reflow(20)
    expect(instance.snapshot).toEqual(vanilla.reflowSnapshot(initial, 20))
    instance.dispose()
  })

  it('creates, observes, reflows, updates motion, reuses atlases, and disposes idempotently', async () => {
    const { device } = makeMockGpuDevice()
    const events: string[] = []
    const domText = await VanillaDomText.create(
      element,
      { device },
      {
        selectable: true,
        reflowable: true,
        quality: 'high',
        onChange: (_inst, reason) => events.push(reason),
      },
    )

    expect(domMocks.rasterize.mock.calls[0]![2]).toHaveProperty('trimSideBearings', false)
    expect(element.classList.contains('sdf-selectable')).toBe(true)
    expect(domText.width).toBe(200)
    expect(domText.height).toBe(60)
    expect(domText.stats.glyphs).toBe(2)
    expect(domText.stats.colorGlyphs).toBe(1)
    expect(domText.stats.atlasMode).toBe('gpu')
    expect(events).toEqual(['create'])

    domText.setMotion({ strength: 24, speed: 2 })
    expect(domText.motion.strength).toBe(24)
    expect(domText.glyphs.bounds.max[0]).toBe(224)
    expect(events.at(-1)).toBe('motion')

    const expected = vanilla.reflowSnapshot(domText.snapshot!, 160)
    const staticReflow = vi.spyOn(await import('../src/text/reflow.js'), 'reflowSnapshot')
    domText.reflow(160)
    const observed = domText.snapshot
    expect(observed).toEqual(expected)
    expect(domText.snapshot).toBe(observed)
    domText.reflow(96)
    expect(domText.snapshot?.width).toBe(96)
    expect(observed).toEqual(expected)
    expect(staticReflow).not.toHaveBeenCalled()
    expect(events.at(-1)).toBe('reflow')

    // Rebuild with identical snapshot reuses layout signature and private atlas
    await domText.rebuild()
    expect(domText.stats.atlasBuildMs).toBe(0)
    expect(events.at(-1)).toBe('rebuild')

    domText.dispose()
    domText.dispose()
    expect(domText.isDisposed).toBe(true)
    expect(element.classList.contains('sdf-selectable')).toBe(false)
    expect(events.at(-1)).toBe('dispose')
  })

  it('omits static unclipped clips/metadata by default in VanillaDomText, reflows without glyph map lookups, and repacks when motion activates', async () => {
    const { device } = makeMockGpuDevice()
    domMocks.snapshot.mockImplementation(() => {
      const base = makeSnapshot('AB', 200)
      const snap: DomLayoutSnapshot = {
        ...base,
        glyphs: base.glyphs.map((g) => ({ ...g, z: 0 })),
      }
      markUnclippedSnapshot(snap)
      return snap
    })

    const domText = await VanillaDomText.create(
      element,
      { device },
      { reflowable: true, motion: { mode: 'none' } },
    )
    expect(domText.glyphs.clips).toBeNull()
    expect(domText.glyphs.metadata).toBeNull()
    expect(domText.glyphs.uniformZ).toBe(0)

    domText.reflow(120)
    const mapGetSpy = vi.spyOn(domText.atlas.glyphs, 'get')
    domText.reflow(96)
    expect(mapGetSpy).not.toHaveBeenCalled()
    expect(domText.glyphs.clips).toBeNull()
    expect(domText.glyphs.metadata).toBeNull()

    domText.setMotion({ mode: 'slide-up', strength: 20, speed: 1.5 })
    expect(domText.glyphs.metadata).toBeInstanceOf(Float32Array)
    expect(domText.glyphs.uniformZ).toBeUndefined()

    domText.dispose()
  })

  it('manages an owned hidden DOM element in VanillaText', async () => {
    const text = await VanillaText.create('Hello Vanilla', {
      css: { fontSize: 28, lineHeight: 1.4, '--accent': '#ff0080' },
      cssClass: { headline: true, active: true, hidden: false },
      cpuWorker: false,
    })

    expect(text.text).toBe('Hello Vanilla')
    expect(text.element.isConnected).toBe(true)
    // hidden by a clip: the capture skips an element that is `visibility: hidden`
    expect(text.element.style.visibility).toBe('')
    expect(text.element.style.getPropertyValue('clip-path')).toBe('inset(100%)')
    expect(text.element.style.getPropertyValue('-webkit-text-size-adjust')).toBe('none')
    expect(text.element.style.getPropertyValue('text-size-adjust')).toBe('none')
    expect(text.element.style.fontSize).toBe('28px')
    expect(text.element.style.lineHeight).toBe('1.4')
    expect(text.element.classList.contains('headline')).toBe(true)
    expect(text.element.classList.contains('active')).toBe(true)
    expect(text.element.classList.contains('hidden')).toBe(false)

    await text.setText('Updated')
    expect(text.text).toBe('Updated')
    await text.setCss('font-size: 20px')
    expect(text.element.style.fontSize).toBe('20px')
    expect(text.element.style.getPropertyValue('clip-path')).toBe('inset(100%)')
    expect(text.element.style.getPropertyValue('-webkit-text-size-adjust')).toBe('none')
    expect(text.element.style.getPropertyValue('text-size-adjust')).toBe('none')
    await text.setClass('next-class')
    expect(text.element.classList.contains('next-class')).toBe(true)
    expect(text.element.classList.contains('headline')).toBe(false)

    text.dispose()
    expect(text.element.isConnected).toBe(false)
  })

  it('compiles mip render pipelines lazily only for required mip formats and avoids JFA compute on CPU mipmaps', async () => {
    const plainRaster = makeRaster(false)
    const mipFormats = (dev: ReturnType<typeof makeMockGpuDevice>['device']): string[] =>
      (
        dev.createRenderPipeline as unknown as {
          mock: {
            calls: [{ fragment: { entryPoint: string; targets: [{ format: string }] } }][]
          }
        }
      ).mock.calls
        .filter(([desc]) => desc.fragment.entryPoint === 'mipFrag')
        .map(([desc]) => desc.fragment.targets[0].format)

    const noMip = makeMockGpuDevice({ limits: { maxStorageBuffersPerShaderStage: 4 } })
    const noMipAtlas = await buildVanillaGpuSdfAtlas(noMip.device, plainRaster, { mipmaps: false })
    expect(mipFormats(noMip.device)).toEqual([])
    noMipAtlas.dispose()

    const r8Mip = makeMockGpuDevice({ limits: { maxStorageBuffersPerShaderStage: 4 } })
    const r8MipAtlas = await buildVanillaGpuSdfAtlas(r8Mip.device, plainRaster, { mipmaps: true })
    expect(mipFormats(r8Mip.device)).toEqual(['r8unorm'])
    r8MipAtlas.dispose()

    const cpuMip = makeMockGpuDevice()
    const cpuAtlas = await buildVanillaCpuSdfAtlas(plainRaster, {
      cpuWorker: false,
      device: { device: cpuMip.device },
      mipmaps: true,
    })
    expect(
      (cpuMip.device.createComputePipeline as unknown as { mock: { calls: unknown[] } }).mock.calls,
    ).toHaveLength(0)
    expect(mipFormats(cpuMip.device)).toEqual(['r8unorm'])
    const mipViews = vi.spyOn(cpuAtlas.gpuTexture!, 'createView')
    expect(mipViews.mock.calls.map(([view]) => view?.baseMipLevel)).toEqual([0, 1, 2, 3, 4])
    cpuAtlas.dispose()
  })

  it('packs SPD compute mipmap dispatches for power-of-two and odd NPOT atlases', () => {
    const { device } = makeMockGpuDevice({ limits: { maxStorageTexturesPerShaderStage: 4 } })
    expect(canUseSpdMips(device, { directStore: false, workgroupDim: 16 })).toBe(false)
    expect(canUseSpdMips(device, { directStore: true, workgroupDim: 8 })).toBe(false)
    expect(canUseSpdMips(device, { directStore: true, workgroupDim: 16 })).toBe(true)

    const lowTexDevice = makeMockGpuDevice({
      limits: { maxStorageTexturesPerShaderStage: 2 },
    }).device
    expect(canUseSpdMips(lowTexDevice, { directStore: true, workgroupDim: 16 })).toBe(false)

    const spd = getSpdMips(device)
    const pool = getDeviceGpuPool(device)
    const uniforms: number[][] = []
    device.queue.writeBuffer = vi.fn((_b: unknown, _o: number, data: ArrayBufferView) => {
      uniforms.push([...new Uint32Array(data.buffer, data.byteOffset, 3)])
    })
    const tex = device.createTexture({
      size: [2048, 2048],
      mipLevelCount: 12,
      format: 'r8unorm',
      usage: 15,
    })
    const dispatches: [number, number][] = []
    const pass = {
      setPipeline: vi.fn(),
      setBindGroup: vi.fn(),
      dispatchWorkgroups: vi.fn((x: number, y: number) => void dispatches.push([x, y])),
      end: vi.fn(),
    }
    const encoder = {
      beginComputePass: vi.fn(() => pass),
      beginRenderPass: vi.fn(),
      copyTextureToBuffer: vi.fn(),
      finish: vi.fn(() => ({})),
    } as unknown as ReturnType<VanillaGpuDevice['createCommandEncoder']>

    encodeSpdMips(device, encoder, tex, 2048, 2048, 12, spd, pool)
    // 2048->128 (4 mips), 128->8 (4 mips), 8->1 (3 mips) in one compute pass.
    expect(
      (encoder.beginComputePass as unknown as { mock: { calls: unknown[] } }).mock.calls,
    ).toHaveLength(1)
    expect(dispatches).toEqual([
      [64, 64],
      [4, 4],
      [1, 1],
    ])
    expect(uniforms).toEqual([
      [2048, 2048, 4],
      [128, 128, 4],
      [8, 8, 3],
    ])

    // NPOT 980x184 (10 mips): 980->245x46 (count=2), then 7 single-level polyphase odd dispatches.
    dispatches.length = 0
    uniforms.length = 0
    encodeSpdMips(device, encoder, tex, 980, 184, 10, spd, pool)
    expect(uniforms).toHaveLength(8)
    expect(uniforms).toEqual([
      [980, 184, 2],
      [245, 46, 0],
      [122, 23, 0],
      [61, 11, 0],
      [30, 5, 0],
      [15, 2, 0],
      [7, 1, 0],
      [3, 1, 0],
    ])
    destroyDeviceGpuPool(device)
  })

  it('encodes deferred colour-band bleed on GPU in buildVanillaGpuSdfAtlas and flushes CPU fallback on rejection', async () => {
    const base = makeRaster(true)
    const data = base.colorBand!.data
    const applyCpu = vi.fn(() => {
      data[3] = 255
    })
    registerDeferredColorBleed(data, {
      white: new Uint8ClampedArray(base.width * 8 * 4),
      black: new Uint8ClampedArray(base.width * 8 * 4),
      width: base.width,
      height: 8,
      pxRange: 4,
      applyCpu,
    })
    const { device, textures } = makeMockGpuDevice()
    const gpuAtlas = await buildVanillaGpuSdfAtlas(device, base, { mipmaps: true })
    expect(applyCpu).not.toHaveBeenCalled()
    expect(gpuAtlas.colorLayer?.gpuTexture).toBeDefined()
    expect(textures.some((t) => t.format === 'rgba8unorm-srgb')).toBe(true)
    gpuAtlas.dispose()
    destroyDeviceGpuPool(device)

    const cpuFallbackData = new Uint8Array(base.width * 8 * 4)
    const fallbackApply = vi.fn(() => {
      cpuFallbackData[3] = 255
    })
    registerDeferredColorBleed(cpuFallbackData, {
      white: new Uint8ClampedArray(base.width * 8 * 4),
      black: new Uint8ClampedArray(base.width * 8 * 4),
      width: base.width,
      height: 8,
      pxRange: 4,
      applyCpu: fallbackApply,
    })
    const { device: badDevice } = makeMockGpuDevice({ rejectScope: 'bleed fail' })
    const cpuAtlas = await buildVanillaSdfAtlas(
      badDevice,
      { ...base, colorBand: { top: 0, height: 8, data: cpuFallbackData } },
      { mode: 'auto', cpuWorker: false },
    )
    expect(cpuAtlas.mode).toBe('cpu')
    expect(fallbackApply).toHaveBeenCalledOnce()
    expect(cpuFallbackData[3]).toBe(255)
    cpuAtlas.dispose()
    destroyDeviceGpuPool(badDevice)
  })

  it('compiles JFA, SPD mipmaps, and colour bleed passes asynchronously when *PipelineAsync exists', async () => {
    vi.stubGlobal('GPUTextureUsage', {
      COPY_SRC: 1,
      COPY_DST: 2,
      TEXTURE_BINDING: 4,
      STORAGE_BINDING: 8,
      RENDER_ATTACHMENT: 16,
    })
    vi.stubGlobal('GPUBufferUsage', { COPY_DST: 8, UNIFORM: 64, STORAGE: 128 })
    try {
      const base = makeRaster(true)
      const data = base.colorBand!.data
      registerDeferredColorBleed(data, {
        white: new Uint8ClampedArray(base.width * 8 * 4),
        black: new Uint8ClampedArray(base.width * 8 * 4),
        width: base.width,
        height: 8,
        pxRange: 4,
        applyCpu: vi.fn(),
      })
      const { device } = makeMockGpuDevice({ limits: { maxComputeInvocationsPerWorkgroup: 256 } })
      const syncCompute: string[] = []
      const asyncCompute: string[] = []
      const syncRender: string[] = []
      const asyncRender: string[] = []
      type ComputeDesc = Parameters<typeof device.createComputePipeline>[0]
      type RenderDesc = Parameters<typeof device.createRenderPipeline>[0]
      const origCompute = device.createComputePipeline.bind(device)
      const origRender = device.createRenderPipeline.bind(device)
      Object.assign(device, {
        features: { has: (name: string) => name === 'texture-formats-tier1' },
        createComputePipeline: vi.fn((desc: ComputeDesc) => {
          syncCompute.push(desc.compute.entryPoint)
          return origCompute(desc)
        }),
        createRenderPipeline: vi.fn((desc: RenderDesc) => {
          syncRender.push(desc.fragment.entryPoint)
          return origRender(desc)
        }),
        createComputePipelineAsync: vi.fn(async (desc: ComputeDesc) => {
          asyncCompute.push(desc.compute.entryPoint)
          await Promise.resolve()
          return origCompute(desc)
        }),
        createRenderPipelineAsync: vi.fn(async (desc: RenderDesc) => {
          asyncRender.push(desc.fragment.entryPoint)
          await Promise.resolve()
          return origRender(desc)
        }),
      })
      const atlas = await buildVanillaGpuSdfAtlas(device, base, { mipmaps: true })
      expect(syncCompute).toEqual([])
      expect(syncRender).toEqual([])
      expect(asyncCompute).toContain('tiledStoreMain')
      expect(asyncCompute).toContain('mipSpdMain')
      expect(asyncCompute).toContain('horizMain')
      expect(asyncRender).toContain('bleedResolveFrag')
      expect(asyncRender).toContain('mipFrag')
      atlas.dispose()
      destroyDeviceGpuPool(device)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('flushes deferred CPU color bleed in vanilla GPU mode when fragment storage buffers are 0', async () => {
    vi.stubGlobal('GPUBufferUsage', { COPY_DST: 8, UNIFORM: 64, STORAGE: 128 })
    vi.stubGlobal('GPUTextureUsage', {
      COPY_SRC: 1,
      COPY_DST: 2,
      TEXTURE_BINDING: 4,
      STORAGE_BINDING: 8,
      RENDER_ATTACHMENT: 16,
    })
    try {
      const { buildVanillaGpuSdfAtlas } = await import('../src/atlas/vanillaCore.js')
      const { registerDeferredColorBleed } = await import('../src/atlas/gpuCommon.js')
      const { destroyDeviceGpuPool } = await import('../src/atlas/gpuUpload.js')
      const base = makeRaster(true)
      const data = base.colorBand!.data
      const applyCpu = vi.fn()
      registerDeferredColorBleed(data, {
        white: new Uint8ClampedArray(base.width * 8 * 4),
        black: new Uint8ClampedArray(base.width * 8 * 4),
        width: base.width,
        height: 8,
        pxRange: 4,
        applyCpu,
      })
      const { device } = makeMockGpuDevice({
        limits: {
          maxComputeInvocationsPerWorkgroup: 256,
          maxStorageBuffersInFragmentStage: 0,
        },
      })
      Object.assign(device, {
        features: { has: (name: string) => name === 'texture-formats-tier1' },
      })
      const renderSpy = vi.spyOn(device, 'createRenderPipeline')
      const atlas = await buildVanillaGpuSdfAtlas(device, base, { mipmaps: true })
      expect(applyCpu).toHaveBeenCalledTimes(1)
      expect(renderSpy.mock.calls.map(([desc]) => desc.fragment.entryPoint)).toEqual(['mipFrag'])
      expect(atlas.colorLayer).toBeTruthy()
      atlas.dispose()
      destroyDeviceGpuPool(device)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('selects CPU for small cold monochrome Windows atlases in auto mode and honors overrides', async () => {
    const platformSpy = vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    const nvidia = {
      vendor: 'nvidia',
      architecture: 'blackwell',
      device: '',
      description: '',
      isFallbackAdapter: false,
    }
    const amd = {
      vendor: 'amd',
      architecture: 'rdna-3',
      device: '',
      description: '',
      isFallbackAdapter: false,
    }
    try {
      for (const info of [
        nvidia,
        amd,
        { ...nvidia, device: '0x2d59' },
        { ...amd, description: 'AMD Radeon(TM) 780M Graphics' },
      ]) {
        const { device } = makeMockGpuDevice()
        Object.assign(device, { adapterInfo: info })
        const autoAtlas = await buildVanillaSdfAtlas(device, makeRaster(false), {
          cpuWorker: false,
        })
        expect(autoAtlas.mode).toBe('cpu')
        autoAtlas.dispose()

        const forcedGpu = await buildVanillaSdfAtlas(device, makeRaster(false), { mode: 'gpu' })
        expect(forcedGpu.mode).toBe('gpu')
        forcedGpu.dispose()
        // GPU build marks the device so subsequent auto calls stay on GPU.
        const subsequentAuto = await buildVanillaSdfAtlas(device, makeRaster(false))
        expect(subsequentAuto.mode).toBe('gpu')
        subsequentAuto.dispose()
        destroyDeviceGpuPool(device)
      }

      // Unprofiled adapter, prewarmed symbol, non-Windows, mipmaps, wide padding, shapes, colour, >TILED_MAX_TEXELS stay GPU.
      for (const info of [
        { ...nvidia, device: '0x2b85' },
        { ...amd, description: 'Radeon RX 7700 XT' },
        { ...nvidia, architecture: 'ampere' },
        { ...nvidia, vendor: 'intel' },
      ]) {
        const { device } = makeMockGpuDevice()
        Object.assign(device, { adapterInfo: info })
        const atlas = await buildVanillaSdfAtlas(device, makeRaster(false))
        expect(atlas.mode).toBe('gpu')
        atlas.dispose()
        destroyDeviceGpuPool(device)
      }

      const prewarmed = makeMockGpuDevice().device
      Object.assign(prewarmed, {
        adapterInfo: nvidia,
        [Symbol.for('ultraTextPrewarmedAtlas')]: {},
      })
      const prewarmedAtlas = await buildVanillaSdfAtlas(prewarmed, makeRaster(false))
      expect(prewarmedAtlas.mode).toBe('gpu')
      prewarmedAtlas.dispose()
      destroyDeviceGpuPool(prewarmed)

      const tracked = makeMockGpuDevice().device
      Object.assign(tracked, { adapterInfo: amd })
      gpuAtlasDevices.add(tracked)
      const trackedAtlas = await buildVanillaSdfAtlas(tracked, makeRaster(false))
      expect(trackedAtlas.mode).toBe('gpu')
      trackedAtlas.dispose()
      destroyDeviceGpuPool(tracked)

      const fresh = makeMockGpuDevice().device
      Object.assign(fresh, { adapterInfo: nvidia })
      expect(1025 * 1024).toBeGreaterThan(TILED_MAX_TEXELS)
      for (const [mask, opts] of [
        [{ ...makeRaster(false), pxRange: 13 }, {}],
        [{ ...makeRaster(false), shapeTop: 0 } as RasterAtlas, {}],
        [makeRaster(true), {}],
        [{ ...makeRaster(false), width: 1025, height: 1024 }, {}],
        [makeRaster(false), { mipmaps: true }],
      ] as const) {
        const { device } = makeMockGpuDevice()
        Object.assign(device, { adapterInfo: nvidia })
        const atlas = await buildVanillaSdfAtlas(device, mask, opts)
        expect(atlas.mode).toBe('gpu')
        atlas.dispose()
        destroyDeviceGpuPool(device)
      }

      platformSpy.mockReturnValue('Linux x86_64')
      const linuxAtlas = await buildVanillaSdfAtlas(fresh, makeRaster(false))
      expect(linuxAtlas.mode).toBe('gpu')
      linuxAtlas.dispose()
      destroyDeviceGpuPool(fresh)
    } finally {
      platformSpy.mockRestore()
    }
  })

  it('uses zero-copy takeRasterSlices in buildVanillaCpuSdfAtlas and skips GPU passes in VanillaDomText cold Windows auto', async () => {
    const platformSpy = vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    const base = makeRaster(false)
    const half = (base.width * base.height * 4) / 2
    const top = new Uint8ClampedArray(half)
    const bottom = new Uint8ClampedArray(half)
    top[3] = 255
    domMocks.takeSlices.mockReturnValueOnce({ top, bottom })
    try {
      const slicedAtlas = await buildVanillaCpuSdfAtlas(
        {
          ...base,
          canvas: {
            width: base.width,
            height: base.height,
            getContext: () => {
              throw new Error('unexpected getImageData readback')
            },
          } as unknown as HTMLCanvasElement,
        },
        { cpuWorker: false },
      )
      expect(slicedAtlas.mode).toBe('cpu')
      expect(slicedAtlas.data).toHaveLength(base.width * base.height)
      slicedAtlas.dispose()

      const { device } = makeMockGpuDevice()
      const shaderSpy = vi.spyOn(device, 'createShaderModule')
      Object.assign(device, {
        adapterInfo: {
          vendor: 'amd',
          architecture: 'rdna-3',
          device: '',
          description: '',
          isFallbackAdapter: false,
        },
      })
      const el = document.createElement('div')
      el.textContent = 'Hello Windows vanilla cold start'
      document.body.appendChild(el)
      domMocks.snapshot.mockReturnValueOnce(makeSnapshot('AB', 200))
      domMocks.rasterize.mockResolvedValueOnce(makeRaster(false))
      const text = await VanillaDomText.create(el, device, {
        cpuWorker: false,
        observe: false,
      })
      expect(text.stats.atlasMode).toBe('cpu')
      expect(shaderSpy).not.toHaveBeenCalled()
      expect(domMocks.rasterize).toHaveBeenCalledWith(
        document,
        expect.any(Array),
        expect.objectContaining({ gpuUpload: false }),
      )
      text.dispose()
      el.remove()
      destroyDeviceGpuPool(device)

      // When DOM capture discovers a colour emoji candidate, VanillaDomText re-enables GPU upload/passes.
      const colorDev = makeMockGpuDevice().device
      const colorShaderSpy = vi.spyOn(colorDev, 'createShaderModule')
      Object.assign(colorDev, {
        adapterInfo: {
          vendor: 'nvidia',
          architecture: 'blackwell',
          device: '',
          description: '',
          isFallbackAdapter: false,
        },
      })
      const emojiEl = document.createElement('div')
      emojiEl.textContent = 'Hello 🎨'
      document.body.appendChild(emojiEl)
      domMocks.snapshot.mockReturnValueOnce(makeSnapshot('🎨', 200))
      domMocks.rasterize.mockResolvedValueOnce(makeRaster(true))
      const emojiText = await VanillaDomText.create(emojiEl, colorDev, {
        cpuWorker: false,
        observe: false,
      })
      expect(emojiText.stats.atlasMode).toBe('gpu')
      expect(colorShaderSpy).toHaveBeenCalled()
      expect(domMocks.rasterize).toHaveBeenLastCalledWith(
        document,
        expect.any(Array),
        expect.objectContaining({ gpuUpload: true, deferColorBleed: true }),
      )
      emojiText.dispose()
      emojiEl.remove()
      destroyDeviceGpuPool(colorDev)
    } finally {
      platformSpy.mockRestore()
    }
  })

  it('updates VanillaGlyphInstances in place within capacity, tracks dirty ranges, and shrinks past threshold', async () => {
    const raster = makeRaster(true)
    const atlas = await buildVanillaCpuSdfAtlas(raster, { cpuWorker: false })
    const snap2 = makeSnapshot('AB', 200)
    const packed = packGlyphInstances(snap2, atlas, 10, undefined, { capacity: 16 })
    expect(packed.count).toBe(2)

    // Grow within capacity (2 -> 3): only slot 2 is marked dirty.
    const snap3: DomLayoutSnapshot = {
      ...snap2,
      glyphs: [
        snap2.glyphs[0]!,
        snap2.glyphs[1]!,
        { ...snap2.glyphs[0]!, originX: 32, sequence: 2 },
      ],
    }
    expect(updateGlyphContentInstances(packed, snap3, atlas, 10)).toBe(2)
    expect(packed.count).toBe(3)
    expect(packed.rects.length).toBe(12)
    const growDirty = getGlyphDirtyRanges(packed)!
    expect(growDirty.rects).toEqual([8, 12])
    expect(growDirty.colors).toEqual([8, 12])

    // Color-only edit on slot 1 leaves rects, uvRects, clips, metadata unchanged.
    const recolored: DomLayoutSnapshot = {
      ...snap3,
      glyphs: [
        snap3.glyphs[0]!,
        { ...snap3.glyphs[1]!, color: [0.9, 0.1, 0.2, 1] },
        snap3.glyphs[2]!,
      ],
    }
    expect(updateGlyphContentInstances(packed, recolored, atlas, 10)).toBe(2)
    const colorDirty = getGlyphDirtyRanges(packed)!
    expect(colorDirty.colors).toEqual([4, 8])
    expect(colorDirty.rects).toEqual([0, -1])
    expect(colorDirty.uvRects).toEqual([0, -1])
    expect(colorDirty.metadata).toEqual([0, -1])

    // Reflow position move on glyph 2 only updates rects dirty span [8, 12) and leaves colors/uvRects clean.
    const reflowed: DomLayoutSnapshot = {
      ...recolored,
      width: 240,
      glyphs: [
        recolored.glyphs[0]!,
        recolored.glyphs[1]!,
        { ...recolored.glyphs[2]!, originX: 48 },
      ],
    }
    expect(updateGlyphInstances(packed, reflowed, atlas, 10)).toBe(2)
    const reflowDirty = getGlyphDirtyRanges(packed)!
    expect(reflowDirty.rects).toEqual([8, 12])
    expect(reflowDirty.colors).toEqual([0, -1])
    expect(reflowDirty.uvRects).toEqual([0, -1])

    // Overflow beyond capacity returns null without mutating count.
    const overSnap = makeSnapshot('A'.repeat(17), 400)
    expect(updateGlyphContentInstances(packed, overSnap, atlas, 10)).toBeNull()
    expect(packed.count).toBe(3)
    atlas.dispose()
  })

  it('wraps collectDomSnapshot with withImmutableCapture, uses snapshotsEqual, and zeros raster.canvas in finally', async () => {
    const captureDepths: boolean[] = []
    domMocks.snapshot.mockImplementation(() => {
      captureDepths.push(isImmutableCapture())
      return makeSnapshot('AB', 200)
    })
    const instance = await VanillaDomText.create(element, null, {
      cpuWorker: false,
      observe: false,
    })
    expect(captureDepths).toEqual([true])

    // Identical fresh snapshot object skips atlas/geometry rebuild via snapshotsEqual.
    await instance.rebuild()
    expect(captureDepths).toEqual([true, true])
    expect(instance.stats.atlasBuildMs).toBe(0)
    expect(instance.stats.geometryBuildMs).toBe(0)

    // Growing once overflows initial tight capacity (2 -> 3) and activates headroom for +1 (3 -> 4).
    domMocks.snapshot.mockImplementation(() => makeSnapshot('ABA', 240))
    await instance.rebuild()
    const grownGlyphs = instance.glyphs
    expect(grownGlyphs.count).toBe(3)

    domMocks.snapshot.mockImplementation(() => makeSnapshot('ABAB', 260))
    await instance.rebuild()
    expect(instance.glyphs).toBe(grownGlyphs)
    expect(instance.glyphs.count).toBe(4)
    instance.dispose()

    // raster.canvas dimensions are zeroed in finally even if atlas build aborts/fails.
    const failingRaster = makeRaster(false)
    const abortCtrl = new AbortController()
    domMocks.rasterize.mockImplementationOnce(() => {
      abortCtrl.abort(new Error('atlas aborted'))
      return Promise.resolve(failingRaster)
    })
    const brokenEl = document.body.appendChild(document.createElement('div'))
    await expect(
      VanillaDomText.create(brokenEl, null, {
        cpuWorker: false,
        observe: false,
        signal: abortCtrl.signal,
      }),
    ).rejects.toThrow()
    expect(failingRaster.canvas.width).toBe(0)
    expect(failingRaster.canvas.height).toBe(0)
    brokenEl.remove()
  })

  it('disposes preparedWorker on aborts/errors, swallows failed preloads on abort, and removes element on VanillaText cssClass throw', async () => {
    // 1. buildVanillaCpuSdfAtlas & buildVanillaSdfAtlas dispose preparedWorker on pre-aborted signals and aborted gpuMipmaps import.
    const abortCtrl = new AbortController()
    abortCtrl.abort(new DOMException('stopped early', 'AbortError'))
    const worker1 = { error: undefined, take: vi.fn(), dispose: vi.fn() }
    await expect(
      buildVanillaCpuSdfAtlas(makeRaster(false), { signal: abortCtrl.signal }, worker1),
    ).rejects.toThrow('stopped early')
    expect(worker1.dispose).toHaveBeenCalledOnce()

    const worker2 = { error: undefined, take: vi.fn(), dispose: vi.fn() }
    await expect(
      buildVanillaSdfAtlas(null, makeRaster(false), { signal: abortCtrl.signal }, worker2),
    ).rejects.toThrow('stopped early')
    expect(worker2.dispose).toHaveBeenCalledOnce()

    // Abort during gpuMipmaps import before createTexture.
    const { device, textures } = makeMockGpuDevice()
    const abortMips = new AbortController()
    vi.resetModules()
    vi.doMock('../src/atlas/gpuMipmaps.js', async (orig) => {
      abortMips.abort(new DOMException('mip abort', 'AbortError'))
      return orig()
    })
    try {
      const { buildVanillaCpuSdfAtlas: IsoCpu } = await import('../src/atlas/vanillaCpuAtlas.js')
      await expect(
        IsoCpu(makeRaster(false), {
          cpuWorker: false,
          device,
          mipmaps: true,
          signal: abortMips.signal,
        }),
      ).rejects.toThrow('mip abort')
      expect(textures).toHaveLength(0)
    } finally {
      vi.doUnmock('../src/atlas/gpuMipmaps.js')
      vi.resetModules()
    }

    // 2. VanillaDomText.rebuild() produces 0 unhandledRejection when reflow/extras fail during an aborted rebuild.
    const unhandled: unknown[] = []
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason)
    }
    process.on('unhandledRejection', onUnhandled)
    vi.resetModules()
    vi.doMock('../src/text/reflow.js', () => Promise.reject(new Error('reflow chunk fail')))
    vi.doMock('../src/atlas/vanillaExtras.js', () => Promise.reject(new Error('extras chunk fail')))
    vi.doMock('../src/dom/snapshot.js', () => ({ collectDomSnapshot: domMocks.snapshot }))
    vi.doMock('../src/atlas/rasterize.js', async (orig) => ({
      ...(await orig<typeof RasterModule>()),
      rasterizeGlyphAtlas: domMocks.rasterize,
    }))
    const abortedEl = document.body.appendChild(document.createElement('div'))
    try {
      const { VanillaDomText: IsoVanillaDom } = await import('../src/atlas/vanillaCore.js')
      domMocks.snapshot.mockReturnValue(makeSnapshot('AB', 200))
      const ac2 = new AbortController()
      const p2 = IsoVanillaDom.create(abortedEl, null, {
        observe: false,
        reflowable: true,
        cpuWorker: false,
        signal: ac2.signal,
      })
      ac2.abort(new DOMException('vanilla aborted', 'AbortError'))
      await expect(p2).rejects.toMatchObject({ name: 'AbortError' })
      await new Promise((r) => setTimeout(r, 20))
      expect(unhandled).toHaveLength(0)
    } finally {
      process.off('unhandledRejection', onUnhandled)
      abortedEl.remove()
      vi.doUnmock('../src/text/reflow.js')
      vi.doUnmock('../src/atlas/vanillaExtras.js')
      vi.resetModules()
    }

    // 3. VanillaText removes its owned DOM element if cssClass processing throws synchronously.
    const childrenBefore = document.body.children.length
    const badClass = {
      get bad() {
        throw new Error('bad cssClass getter')
      },
    } as unknown as Record<string, boolean>
    expect(() => new VanillaText('Fail', { cssClass: badClass })).toThrow('bad cssClass getter')
    expect(document.body.children).toHaveLength(childrenBefore)
  })
})
