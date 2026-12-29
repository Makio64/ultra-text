import { existsSync, readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  FontStyleSnapshot,
  GlyphRequest,
} from '../src/types.js'
import { FakeFontSet } from './helpers/fake-fonts.js'
import { installFakeFonts, installFakeGlyphCanvas } from './helpers/fake-glyph-canvas.js'

const domMocks = vi.hoisted(() => ({
  snapshot:
    vi.fn<
      (root: HTMLElement, options?: DomSdfOptions) => DomLayoutSnapshot | Promise<DomLayoutSnapshot>
    >(),
}))

vi.mock('../src/dom/snapshot.js', () => ({
  collectDomSnapshot: domMocks.snapshot,
}))

import { createVanillaSlugPipelineAsync, minifySlugWgsl } from '../src/slug/vanillaCore.js'
import * as slugVanilla from '../src/slug-vanilla.js'
import {
  buildSlugAtlas,
  buildVanillaSlugAtlas,
  createTrueTypeOutlineProvider,
  createVanillaSlugPipeline,
  DomSlug,
  DomText,
  packDecorationInstances,
  packRectInstances,
  packSlugGlyphInstances,
  reflowSnapshot,
  SLUG_WGSL,
  SlugText,
  Text,
  updateSlugGlyphInstances,
  uploadSlugGlyphBuffers,
  VanillaDomSlug,
  VanillaDomText,
  VanillaSlugText,
  VanillaText,
  type VanillaGpuBuffer,
  type VanillaSlugGpuDevice,
  type VanillaSlugGpuRenderPass,
} from '../src/slug-vanilla.js'

const font: FontStyleSnapshot = {
  key: 'face',
  canvasFont: '32px "Noto Sans"',
  family: '"Noto Sans", sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 32,
}

function makeSnapshot(chars = ['A', 'B']): DomLayoutSnapshot {
  const requests: GlyphRequest[] = []
  const seen = new Set<string>()
  for (const ch of chars) {
    const key = `face\u0000${ch}`
    if (seen.has(key)) continue
    seen.add(key)
    requests.push({ key, character: ch, font })
  }
  return {
    width: 240,
    height: 80,
    rects: [
      {
        rect: [0, 0, 240, 80],
        radius: 6,
        color: [0.1, 0.12, 0.16, 1],
        z: -1,
        receiveShadow: false,
      },
    ],
    blocks: [
      {
        left: 10,
        firstBaseline: 48,
        linePitch: 36,
        width: 220,
        clip: [0, 0, 240, 80],
      },
    ],
    glyphs: chars.map((ch, index) => ({
      glyphKey: `face\u0000${ch}`,
      fontSize: 32,
      originX: 10 + index * 22,
      lineBottom: 42,
      baselineOffset: 6,
      advance: 20,
      decorationWidth: 20,
      ...(index === 0
        ? {
            decorations: [
              {
                line: 'underline' as const,
                color: [1, 1, 1, 1] as const,
                thickness: 2,
                offset: -4,
              },
            ],
          }
        : {}),
      block: 0,
      breakBefore: index === 1 ? ('soft' as const) : ('none' as const),
      clip: [0, 0, 240, 80] as const,
      color: [1, 1, 1, 1] as const,
      sequence: 0,
      z: 1,
    })),
    requests,
    atlasSignature: requests.map((r) => r.key).join('|'),
    lineCount: 1,
  }
}

function makeFakeDevice() {
  const buffers: (VanillaGpuBuffer & { destroyed: boolean; writes: number })[] = []
  const shaders: string[] = []
  const bindGroups: { entries: readonly { binding: number; resource: unknown }[] }[] = []

  const device: VanillaSlugGpuDevice = {
    limits: {
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxBufferSize: 64 * 1024 * 1024,
      maxVertexBuffers: 8,
    },
    createBuffer(descriptor) {
      const buf: VanillaGpuBuffer & { destroyed: boolean; writes: number } = {
        ...(descriptor.label === undefined ? {} : { label: descriptor.label }),
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: false,
        writes: 0,
        destroy() {
          buf.destroyed = true
        },
      }
      buffers.push(buf)
      return buf
    },
    createShaderModule(descriptor) {
      shaders.push(descriptor.code)
      return { label: descriptor.label }
    },
    createRenderPipeline(descriptor) {
      return {
        descriptor,
        getBindGroupLayout(index: number) {
          return { index }
        },
      }
    },
    createBindGroup(descriptor) {
      bindGroups.push({ entries: descriptor.entries })
      return { label: descriptor.label, entries: descriptor.entries }
    },
    queue: {
      writeBuffer(buffer) {
        const tracked = buffer as VanillaGpuBuffer & { writes?: number }
        tracked.writes = (tracked.writes ?? 0) + 1
      },
    },
  }

  return { device, buffers, shaders, bindGroups }
}

describe('ultra-text/slug-vanilla module boundary', () => {
  it('has zero Three.js runtime imports and zero SDF atlas imports', () => {
    const visited = new Set<string>()
    const visit = (filePath: string): void => {
      if (visited.has(filePath)) return
      visited.add(filePath)
      const source = readFileSync(filePath, 'utf8')
      expect(source).not.toMatch(
        /(?:import|export)\s+(?!type\b)[\s\S]*?from\s*['"]three(?:\/|['"])/,
      )
      for (const match of source.matchAll(
        /(?:import|export)\s+(?!type\b)[\s\S]*?from\s*['"]([^'"]+)['"]|import\s*['"]([^'"]+)['"]/g,
      )) {
        const spec = match[1] ?? match[2]
        if (!spec?.startsWith('.')) continue
        const target = resolve(dirname(filePath), spec.replace(/\.js$/, '.ts'))
        if (existsSync(target)) visit(target)
      }
    }
    visit(resolve('src/slug-vanilla.ts'))

    for (const mod of visited) {
      expect(mod).not.toMatch(
        /[\\/]atlas[\\/](?:buildAtlas|gpu\w+|jfaWgsl\w*|cpuAtlas|cpuSdf|cpuWorker|rasterize|appendAtlas|shapeRaster)\.ts$/,
      )
      expect(mod).not.toMatch(
        /[\\/]text[\\/](?:SdfTextMaterial|GlyphTextMaterial|RectMaterial)\.ts$/,
      )
      expect(mod).not.toMatch(/[\\/]slug[\\/]SlugMaterial\.ts$/)
    }

    if (existsSync(resolve('dist/slug-vanilla.d.ts'))) {
      const dts = readFileSync(resolve('dist/slug-vanilla.d.ts'), 'utf8')
      expect(dts).not.toMatch(/from\s*['"]three/)
    }
  })

  it('exports all Three-free Slug classes, aliases, packers, and WGSL pipeline helpers', () => {
    expect(DomSlug).toBe(VanillaDomSlug)
    expect(DomText).toBe(VanillaDomSlug)
    expect(VanillaDomText).toBe(VanillaDomSlug)
    expect(SlugText).toBe(VanillaSlugText)
    expect(Text).toBe(VanillaSlugText)
    expect(VanillaText).toBe(VanillaSlugText)
    expect(buildSlugAtlas).toBe(buildVanillaSlugAtlas)
    expect(typeof SLUG_WGSL).toBe('string')
    expect(SLUG_WGSL).toMatch(/@vertex\s+fn slugVert/)
    expect(SLUG_WGSL).toMatch(/@fragment\s+fn slugFrag/)
    expect(typeof slugVanilla.createVanillaSlugPipeline).toBe('function')
    expect(typeof slugVanilla.uploadSlugGlyphBuffers).toBe('function')
  })
})

describe('buildVanillaSlugAtlas, packers, and createVanillaSlugPipeline', () => {
  const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
  const latinBuffer = latinBytes.buffer.slice(
    latinBytes.byteOffset,
    latinBytes.byteOffset + latinBytes.byteLength,
  )

  it('builds curve/row GPU buffers, packs & updates instances, and records draw commands', async () => {
    const { device, buffers, shaders, bindGroups } = makeFakeDevice()
    const snap = makeSnapshot(['A', 'B'])

    const atlas = await buildVanillaSlugAtlas(device, snap.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })

    expect(atlas.curves.length).toBeGreaterThan(0)
    expect(atlas.rows.length).toBeGreaterThan(0)
    expect(atlas.curvesBuffer).toBeDefined()
    expect(atlas.rowsBuffer).toBeDefined()
    expect(atlas.covers('face\u0000A')).toBe(true)
    expect(atlas.covers('face\u0000Z')).toBe(false)
    expect(atlas.byteLength).toBe(atlas.curves.byteLength + atlas.rows.byteLength)

    const glyphs = packSlugGlyphInstances(snap, atlas)
    expect(glyphs.count).toBe(2)
    expect(glyphs.drawableCount).toBe(2)
    expect(glyphs.bounds).not.toBeNull()
    expect(glyphs.glyphRects).toHaveLength(8)
    expect(glyphs.glyphBounds).toHaveLength(8)
    expect(glyphs.bands).toHaveLength(8)

    const reflowed = reflowSnapshot(snap, 80)
    expect(updateSlugGlyphInstances(glyphs, reflowed, atlas)).toBeGreaterThanOrEqual(0)

    const modified = {
      ...snap,
      glyphs: [
        ...snap.glyphs,
        { ...snap.glyphs[0]!, glyphKey: 'missing', motionOrigin: [3, 4, 5] as const, switchEm: 16 },
      ],
    }
    // Each captured glyph contributes to the attribute layout, even when it isn't drawable.
    const packed = packSlugGlyphInstances(modified, atlas)
    expect(packed.count).toBe(2)
    expect(packed.metaItemSize).toBe(3)
    expect(packed.layered).toBe(true)
    const previous = glyphs.rects.slice()
    expect(updateSlugGlyphInstances(glyphs, modified, atlas)).toBeNull()
    expect(glyphs.rects).toEqual(previous)

    const rects = packRectInstances(snap, false)
    expect(rects?.count).toBe(1)
    const decos = packDecorationInstances(
      snap,
      glyphs.glyphRects,
      (key) => (atlas.glyphs.get(key)?.monotonePieceCount ?? 0) > 0,
    )
    expect(decos?.count).toBe(1)

    const gpuGlyphs = uploadSlugGlyphBuffers(device, glyphs)
    expect(gpuGlyphs.count).toBe(2)

    const pipeline = createVanillaSlugPipeline(device, { format: 'bgra8unorm' })
    const bindGroup = pipeline.createBindGroup(atlas)
    expect(shaders).toHaveLength(1)
    expect(bindGroups).toHaveLength(1)

    // Uniform write with identity 4x4 MVP
    const mvp = new Float32Array(16)
    mvp[0] = 1
    mvp[5] = 1
    mvp[10] = 1
    mvp[15] = 1
    pipeline.writeUniforms({ mvp, viewportWidth: 800, viewportHeight: 600, opacity: 0.9 })

    const calls: string[] = []
    const pass: VanillaSlugGpuRenderPass = {
      setPipeline() {
        calls.push('setPipeline')
      },
      setBindGroup(index) {
        calls.push(`setBindGroup:${String(index)}`)
      },
      setVertexBuffer(slot) {
        calls.push(`setVertexBuffer:${String(slot)}`)
      },
      draw(vertexCount, instanceCount) {
        calls.push(`draw:${String(vertexCount)}:${String(instanceCount)}`)
      },
    }
    pipeline.draw(pass, bindGroup, gpuGlyphs)
    expect(calls).toEqual([
      'setPipeline',
      'setBindGroup:0',
      'setVertexBuffer:0',
      'setVertexBuffer:1',
      'setVertexBuffer:2',
      'setVertexBuffer:3',
      'setVertexBuffer:4',
      'setVertexBuffer:5',
      'draw:6:2',
    ])

    gpuGlyphs.dispose()
    pipeline.dispose()
    atlas.dispose()
    expect(buffers.every((b) => b.destroyed)).toBe(true)
  })

  it.each([0, 2])('rejects a cached metadata width change with %i glyphs', async (count) => {
    const source = makeSnapshot()
    const atlas = await buildVanillaSlugAtlas(null, source.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })
    const plain = { ...source, glyphs: source.glyphs.slice(0, count) }
    const switched = { ...plain, sizeSwitched: true as const }
    const packed = packSlugGlyphInstances(switched, atlas)
    expect(packed.metaItemSize).toBe(3)
    expect(updateSlugGlyphInstances(packed, switched, atlas)).not.toBeNull()
    expect(updateSlugGlyphInstances(packed, plain, atlas)).toBeNull()
    expect(packed).toEqual(packSlugGlyphInstances(switched, atlas))

    const narrow = packSlugGlyphInstances(plain, atlas)
    expect(narrow.metaItemSize).toBe(2)
    expect(updateSlugGlyphInstances(narrow, plain, atlas)).not.toBeNull()
    expect(updateSlugGlyphInstances(narrow, switched, atlas)).toBeNull()
    atlas.dispose()
  })

  it('keeps three metadata values when a glyph still specifies switchEm after a flag change', async () => {
    const source = makeSnapshot()
    const atlas = await buildVanillaSlugAtlas(null, source.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })
    const explicit = { ...source, glyphs: source.glyphs.map((g) => ({ ...g, switchEm: 0 })) }
    const switched = { ...explicit, sizeSwitched: true as const }
    const packed = packSlugGlyphInstances(switched, atlas)
    expect(updateSlugGlyphInstances(packed, switched, atlas)).not.toBeNull()
    expect(updateSlugGlyphInstances(packed, explicit, atlas)).not.toBeNull()
    expect(packed).toEqual(packSlugGlyphInstances(explicit, atlas))
    atlas.dispose()
  })

  it('keeps cached fractional glyph rectangles byte-exact and uploads only changed glyphs', async () => {
    const { device } = makeFakeDevice()
    const source = makeSnapshot(Array.from({ length: 100 }, (_, i) => (i % 2 ? 'B' : 'A')))
    const atlas = await buildVanillaSlugAtlas(null, source.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })
    const snapshot = {
      ...source,
      glyphs: source.glyphs.map((g, i) => ({
        ...g,
        fontSize: 19.5,
        originX: i * 10.211,
        lineBottom: i * 19.483 + 2.119,
        baselineOffset: 1.25,
      })),
    }
    const instances = packSlugGlyphInstances(snapshot, atlas)
    const gpu = uploadSlugGlyphBuffers(device, instances)
    const write = vi.spyOn(device.queue, 'writeBuffer')
    const update = (next: DomLayoutSnapshot) => {
      write.mockClear()
      const fresh = packSlugGlyphInstances(next, atlas)
      expect(updateSlugGlyphInstances(instances, next, atlas)).not.toBeNull()
      gpu.update(instances)
      expect(instances.rects).toEqual(fresh.rects)
      expect(instances.glyphRects).toEqual(fresh.glyphRects)
      expect(instances.colors).toEqual(fresh.colors)
    }

    update(snapshot)
    update(snapshot)
    expect(write).not.toHaveBeenCalled()
    // New glyph objects can share both requests and block layout with a prior snapshot.
    const glyphs = snapshot.glyphs.slice()
    glyphs[7] = { ...glyphs[7]!, color: [1, 0, 0, 1] }
    update({ ...snapshot, glyphs })
    expect(write).toHaveBeenCalledTimes(1)
    expect(write).toHaveBeenCalledWith(gpu.colors, 28, new Uint8Array([255, 0, 0, 255]))
    update({ ...snapshot, glyphs })
    expect(write).not.toHaveBeenCalled()

    const moved = glyphs.slice()
    moved[8] = { ...moved[8]!, originX: 12.34 }
    update({ ...snapshot, glyphs: moved })
    expect(write).toHaveBeenCalledTimes(1)
    expect(write).toHaveBeenCalledWith(gpu.rects, 128, instances.rects.slice(32, 36))
    gpu.dispose()
    atlas.dispose()
  })

  it('keeps skipped indices, variable sizes and baseline offsets aligned across cached updates', async () => {
    const source = makeSnapshot(['A', 'B', 'A', 'A'])
    const atlas = await buildVanillaSlugAtlas(null, source.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })
    const glyphs = [
      { ...source.glyphs[0]!, glyphKey: 'missing' },
      source.glyphs[1]!,
      { ...source.glyphs[2]!, fontSize: 21.125 },
      { ...source.glyphs[3]!, fontSize: 12.375 },
    ]
    const snapshot = { ...source, glyphs }
    const instances = packSlugGlyphInstances(snapshot, atlas)
    expect(instances.count).toBe(3)
    expect(updateSlugGlyphInstances(instances, snapshot, atlas)).not.toBeNull()

    const next = {
      ...snapshot,
      glyphs: glyphs.map(({ baselineOffset: _offset, ...g }, i) => ({
        ...g,
        lineBottom: 2.119 + i * 1.175,
        ...(i === 2 ? {} : { baselineOffset: i * 0.235 }),
      })),
    }
    expect(updateSlugGlyphInstances(instances, next, atlas)).not.toBeNull()
    expect(instances).toEqual(packSlugGlyphInstances(next, atlas))
    atlas.dispose()
  })

  it('emits no-discard structured WGSL when depthWriteEnabled is false and keeps cutout discard when depthWriteEnabled is true', () => {
    const { device, shaders } = makeFakeDevice()
    const blendPipeline = createVanillaSlugPipeline(device, { format: 'bgra8unorm' })
    const depthPipeline = createVanillaSlugPipeline(device, {
      format: 'bgra8unorm',
      depthFormat: 'depth24plus',
      depthWriteEnabled: true,
    })
    expect(shaders).toHaveLength(2)
    expect(shaders[0]).not.toContain('discard;')
    expect(shaders[0]).toContain('var earlyZero = false;')
    expect(shaders[0]).toContain('if (!earlyZero)')
    expect(shaders[0]).not.toContain('for (var axis')
    expect(shaders[0]!.indexOf('slug_pixel_metrics_auto(input.glyphPos)')).toBeLessThan(
      shaders[0]!.indexOf('let insideClip'),
    )
    expect(shaders[0]).toContain('bandRows: vec2u')
    expect(shaders[0]).toContain('bandScale: vec4f')
    expect(shaders[0]).toContain('min(abs(dy1), abs(dy3)) <= halfPy')
    expect(shaders[0]).toContain('(hPackedRow & 63u) < 63u')
    expect(shaders[0]).toContain('coverage = saturate(abs(xc.x));')
    expect(shaders[0]).toContain('fma(orthoHalf - orthoBf, orthoScale16, 16.0)')
    expect(shaders[0]).not.toMatch(/clamp\([^)]*,\s*0\.0,\s*1\.0\)/)
    const fragBody = shaders[0]!.slice(shaders[0]!.indexOf('fn slugFrag'))
    expect(fragBody).not.toContain('packedCounts')
    expect(shaders[1]).toContain('discard;')
    expect(shaders[1]).toContain('if (alpha < 0.001953125)')
    expect(shaders[1]!.indexOf('discard;')).toBeGreaterThan(
      shaders[1]!.indexOf('let alpha = coverage * input.color.a;'),
    )
    blendPipeline.dispose()
    depthPipeline.dispose()
  })

  it('supports createVanillaSlugPipelineAsync and WGSL minification', async () => {
    const { device, shaders } = makeFakeDevice()
    const asyncSpy = vi.fn((descriptor: Parameters<typeof device.createRenderPipeline>[0]) =>
      Promise.resolve(device.createRenderPipeline(descriptor)),
    )
    device.createRenderPipelineAsync = asyncSpy
    const asyncPipeline = await createVanillaSlugPipelineAsync(device, { format: 'bgra8unorm' })
    expect(asyncSpy).toHaveBeenCalledTimes(1)
    expect(shaders[0]!.length).toBeLessThan(SLUG_WGSL.length)
    expect(shaders[0]).not.toContain('//')
    // Sync fallback when createRenderPipelineAsync is absent and minifyWgsl: false preserves raw WGSL
    delete device.createRenderPipelineAsync
    const fallbackPipeline = await createVanillaSlugPipelineAsync(device, { minifyWgsl: false })
    expect(shaders[0]).toBe(minifySlugWgsl(shaders[1]!))
    expect(shaders[1]!.length).toBeGreaterThan(shaders[0]!.length)
    asyncPipeline.dispose()
    fallbackPipeline.dispose()
  })

  it('caches explicit bind-group/pipeline layouts per device and reuses uploadSlugGlyphBuffers staging on update', async () => {
    const { device, buffers } = makeFakeDevice()
    const explicitBgl = { tag: 'explicit-bgl' }
    const explicitPl = { tag: 'explicit-pl' }
    const createBindGroupLayout = vi.fn(() => explicitBgl)
    const createPipelineLayout = vi.fn(() => explicitPl)
    const origCreateRenderPipeline = (
      descriptor: Parameters<typeof device.createRenderPipeline>[0],
    ) => ({
      descriptor,
      getBindGroupLayout(index: number) {
        return { index }
      },
    })
    const createRenderPipeline = vi.fn(origCreateRenderPipeline)
    const createBindGroup = vi.fn((descriptor: Parameters<typeof device.createBindGroup>[0]) => ({
      layout: descriptor.layout,
      entries: descriptor.entries,
    }))
    const writtenMeta: number[] = []
    const writeBuffer = vi.fn(
      (buffer: VanillaGpuBuffer, _bufferOffset: number, data: ArrayBufferView) => {
        const tracked = buffer as VanillaGpuBuffer & { writes?: number }
        tracked.writes = (tracked.writes ?? 0) + 1
        if (buffer.label === 'ultra-slug-meta' && data instanceof Float32Array) {
          writtenMeta.length = 0
          for (const v of data) writtenMeta.push(v)
        }
      },
    )

    device.createBindGroupLayout = createBindGroupLayout
    device.createPipelineLayout = createPipelineLayout
    device.createRenderPipeline = createRenderPipeline
    device.createBindGroup = createBindGroup
    device.queue.writeBuffer = writeBuffer

    const snap = makeSnapshot(['A', 'B'])
    const atlas = await buildVanillaSlugAtlas(device, snap.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })

    const pipelineA = createVanillaSlugPipeline(device, { format: 'bgra8unorm' })
    const pipelineB = createVanillaSlugPipeline(device, {
      format: 'bgra8unorm',
      depthFormat: 'depth24plus',
      depthWriteEnabled: true,
    })

    expect(createBindGroupLayout).toHaveBeenCalledTimes(1)
    expect(createPipelineLayout).toHaveBeenCalledTimes(1)
    expect(createRenderPipeline.mock.calls[0]?.[0].layout).toBe(explicitPl)
    expect(createRenderPipeline.mock.calls[1]?.[0].layout).toBe(explicitPl)

    pipelineA.createBindGroup(atlas)
    expect(createBindGroup).toHaveBeenCalledTimes(1)
    expect(createBindGroup.mock.calls[0]?.[0].layout).toBe(explicitBgl)

    const packed = packSlugGlyphInstances(snap, atlas)
    const meta1Glyphs = {
      ...packed,
      metaItemSize: 1 as unknown as 2,
      metadata: new Float32Array([3, 7]),
    }
    const buffersBeforeUpload = buffers.length
    const gpuGlyphs = uploadSlugGlyphBuffers(device, meta1Glyphs)
    expect(buffers.length).toBe(buffersBeforeUpload + 6)
    const writesAfterInit = writeBuffer.mock.calls.length

    gpuGlyphs.update({
      ...packed,
      metaItemSize: 1 as unknown as 2,
      metadata: new Float32Array([11, 19]),
    })
    expect(buffers.length).toBe(buffersBeforeUpload + 6)
    const lastMetaWrite = writeBuffer.mock.calls.at(-1)
    expect(lastMetaWrite?.[0]).toBe(gpuGlyphs.metadata)
    expect(writtenMeta).toEqual([11, 0, 19, 0])
    expect(writeBuffer.mock.calls.length).toBe(writesAfterInit + 6)

    gpuGlyphs.dispose()
    pipelineA.dispose()
    pipelineB.dispose()
    atlas.dispose()
  })
})

describe('VanillaDomSlug and VanillaSlugText lifecycle', () => {
  const latinBytes = readFileSync(resolve('tests/fixtures/fonts/latin.ttf'))
  const latinBuffer = latinBytes.buffer.slice(
    latinBytes.byteOffset,
    latinBytes.byteOffset + latinBytes.byteLength,
  )

  beforeEach(() => {
    domMocks.snapshot.mockReset()
    installFakeFonts()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    document.body.innerHTML = ''
  })

  it('reads its outlines again when a web font arrives late, also right after a resize', async () => {
    const fonts = FakeFontSet.install()
    const frames: FrameRequestCallback[] = []
    let resize!: () => void
    vi.stubGlobal('requestAnimationFrame', (run: FrameRequestCallback) => frames.push(run))
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: () => void) {
          resize = callback
        }
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )
    try {
      const { device } = makeFakeDevice()
      domMocks.snapshot.mockImplementation(() => makeSnapshot(['A']))
      const root = document.body.appendChild(document.createElement('div'))
      const outlineProvider = vi.fn(createTrueTypeOutlineProvider(latinBuffer))
      const instance = await DomText.create(root, device, { outlineProvider })
      const { atlas } = instance
      await instance.rebuild()
      expect(outlineProvider).toHaveBeenCalledOnce()

      resize()
      fonts.settle(fonts.request('Late'), 'loaded')
      expect(frames).toHaveLength(1)
      frames.shift()!(0)
      await vi.waitFor(() => {
        expect(instance.atlas).not.toBe(atlas)
      })
      expect(outlineProvider).toHaveBeenCalledTimes(2)
      instance.dispose()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('reads its first layout in the web font that laying it out asks for', async () => {
    const fonts = FakeFontSet.install()
    fonts.settle(fonts.request('Unused'), 'error')
    const { device } = makeFakeDevice()
    domMocks.snapshot.mockImplementation(() => makeSnapshot(['A']))
    const root = document.body.appendChild(document.createElement('div'))
    const asked: ReturnType<FakeFontSet['request']>[] = []
    vi.spyOn(root, 'getBoundingClientRect').mockImplementation(() => {
      if (!asked.length) asked.push(fonts.request('Web'))
      return new DOMRect()
    })
    const created = DomText.create(root, device, {
      observe: false,
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })
    await vi.waitFor(() => {
      expect(asked).toHaveLength(1)
    })
    await new Promise((resolve) => setTimeout(resolve, 5))
    expect(domMocks.snapshot).not.toHaveBeenCalled()
    fonts.settle(asked[0]!, 'loaded')
    const instance = await created
    expect(domMocks.snapshot).toHaveBeenCalledOnce()
    instance.dispose()
  })

  it('compares an exposed snapshot against the geometry already packed for drawing', async () => {
    const { device } = makeFakeDevice()
    const snapshot = makeSnapshot(['A'])
    domMocks.snapshot.mockImplementation(() => snapshot)
    const root = document.body.appendChild(document.createElement('div'))
    const instance = await DomText.create(root, device, {
      observe: false,
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })
    const originalX = instance.glyphs.rects[0]!
    const exposed = instance.snapshot!
    Object.assign(exposed.glyphs[0]!, { originX: exposed.glyphs[0]!.originX + 17 })
    await instance.rebuild()
    expect(instance.glyphs.rects[0]).toBeCloseTo(originalX + 17)
    instance.dispose()
  })

  it('manages retained VanillaDomSlug updates, sharedAtlas ownership, reflow, and disposal', async () => {
    const { device } = makeFakeDevice()
    const root = document.createElement('div')
    document.body.append(root)
    const initialSnap = makeSnapshot(['A', 'B'])
    domMocks.snapshot.mockImplementation(() => initialSnap)

    const shared = await buildVanillaSlugAtlas(device, initialSnap.requests, {
      outlineProvider: createTrueTypeOutlineProvider(latinBuffer),
    })

    const events: string[] = []
    const instance = await DomText.create(
      root,
      { device },
      {
        observe: false,
        reflowable: true,
        sharedAtlas: shared,
        onChange(_inst, reason) {
          events.push(reason)
        },
      },
    )

    expect(events).toEqual(['create'])
    expect(instance.atlas).toBe(shared)
    expect(instance.glyphs.count).toBe(2)
    expect(instance.stats.textBackend).toBe('slug')

    const expected = reflowSnapshot(initialSnap, 100)
    const staticReflow = vi.spyOn(await import('../src/text/reflow.js'), 'reflowSnapshot')
    instance.reflow(100)
    expect(events).toEqual(['create', 'reflow'])
    expect(instance.width).toBe(100)
    const observed = instance.snapshot
    expect(observed).toEqual(expected)
    expect(instance.snapshot).toBe(observed)
    instance.reflow(35)
    expect(instance.snapshot?.width).toBe(35)
    expect(observed).toEqual(expected)
    expect(staticReflow).not.toHaveBeenCalled()

    instance.reflow(100)
    vi.spyOn(shared.glyphs, 'get').mockImplementationOnce(() => {
      throw new Error('atlas lookup failed')
    })
    expect(() => instance.reflow(25)).toThrow('atlas lookup failed')
    expect(instance.width).toBe(100)
    expect(instance.snapshot).toEqual(expected)
    instance.reflow(25)
    expect(instance.snapshot).toEqual(reflowSnapshot(initialSnap, 25))

    instance.dispose()
    // sharedAtlas belongs to caller and must NOT be destroyed by consumer dispose()
    expect((shared.curvesBuffer as VanillaGpuBuffer & { destroyed: boolean }).destroyed).toBe(false)
    shared.dispose()
    expect((shared.curvesBuffer as VanillaGpuBuffer & { destroyed: boolean }).destroyed).toBe(true)
  })

  it('supports zero-config traced outlines and VanillaSlugText string mutations', async () => {
    installFakeGlyphCanvas({
      A: { boxes: [[0.08, 0, 0.56, 0.72]], advance: 0.64 },
      B: { boxes: [[0.08, 0, 0.58, 0.72]], advance: 0.66 },
    })
    const { device } = makeFakeDevice()
    let step = 0
    domMocks.snapshot.mockImplementation(() => makeSnapshot(step++ === 0 ? ['A'] : ['A', 'B']))

    const text = new Text('A', {
      device,
      observe: false,
      css: { fontSize: 32, color: '#ffffff' },
    })
    await text.ready
    expect(text.glyphs.count).toBe(1)

    text.text = 'AB'
    await text.rebuild()
    expect(text.glyphs.count).toBe(2)

    text.dispose()
    expect(text.source.isConnected).toBe(false)
  })

  it('invokes outlineProvider across all requests concurrently before awaiting and uses vec4f/allLinear WGSL', async () => {
    expect(SLUG_WGSL).toContain('>> 15u')
    expect(SLUG_WGSL).toContain('0x4000u')
    expect(SLUG_WGSL).toContain('array<vec4f>')
    expect(SLUG_WGSL).toContain('slug_solve_linear_straddle')
    expect(SLUG_WGSL).toContain('abs((bf.x - f32(hBi)) - 0.5)')
    expect(SLUG_WGSL).not.toContain('struct SlugVSIn')
    expect(SLUG_WGSL).toContain('& 15u')
    expect(SLUG_WGSL).toContain('16.0')
    expect(SLUG_WGSL).toContain('saturate(fma(xc.y - yc.y, 16.0, 0.5))')
    expect(SLUG_WGSL).toContain('select(min(ax, ay), mix(ay, ax, w), max(xc.y, yc.y) > 0.0)')
    expect(SLUG_WGSL).toContain('let emptyClip = clip.x > clip.z || clip.y > clip.w;')
    expect(SLUG_WGSL).not.toContain('slugUniforms.mvp * vec4f')
    expect(SLUG_WGSL).not.toContain('* 4.0')

    const latinOutline = createTrueTypeOutlineProvider(latinBuffer)
    const { device } = makeFakeDevice()
    const resolvers: (() => void)[] = []
    const requested: string[] = []
    const provider = vi.fn((req: GlyphRequest, signal: AbortSignal) => {
      requested.push(req.character)
      if (req.character === 'B') return latinOutline(req, signal)
      return new Promise<Awaited<ReturnType<typeof latinOutline>>>((resolve) => {
        resolvers.push(() => {
          resolve(latinOutline(req, signal))
        })
      })
    })
    const reqs: GlyphRequest[] = ['A', 'B', 'C'].map((ch) => ({
      key: `face\u0000${ch}`,
      character: ch,
      font,
    }))

    const promise = buildVanillaSlugAtlas(device, reqs, { outlineProvider: provider })
    expect(requested).toEqual(['A', 'B', 'C'])
    for (const resolve of resolvers.reverse()) resolve()
    const atlas = await promise
    expect([...atlas.glyphs.keys()]).toEqual(reqs.map((r) => r.key))
    atlas.dispose()
  })

  it('keeps initial VanillaDomSlug buffers tight, upgrades with headroom on first miss, and appends via writeBuffer thereafter', async () => {
    const latinOutline = createTrueTypeOutlineProvider(latinBuffer)
    const outlineProvider = vi.fn((req: GlyphRequest, signal: AbortSignal) =>
      latinOutline(req, signal),
    )
    const { device, buffers } = makeFakeDevice()
    const root = document.body.appendChild(document.createElement('div'))
    let step = 0
    domMocks.snapshot.mockImplementation(() => {
      if (step === 0) return makeSnapshot(['A', 'B'])
      if (step === 1) return makeSnapshot(['A', 'B', 'C'])
      return makeSnapshot(['A', 'B', 'C', 'D'])
    })

    const instance = await DomText.create(
      root,
      { device },
      { observe: false, reflowable: true, outlineProvider },
    )
    expect(outlineProvider).toHaveBeenCalledTimes(2)
    const tightCurveSize = instance.atlas.curvesBuffer!.size ?? 0
    const tightRowSize = instance.atlas.rowsBuffer!.size ?? 0

    step = 1
    await instance.rebuild()
    expect(instance.glyphs.count).toBe(3)
    const headroomBufferCount = buffers.length
    const curvesBuf = instance.atlas.curvesBuffer as VanillaGpuBuffer & { writes: number }
    const rowsBuf = instance.atlas.rowsBuffer as VanillaGpuBuffer & { writes: number }
    const headroomCurveSize = curvesBuf.size ?? 0
    const headroomRowSize = rowsBuf.size ?? 0
    expect(headroomCurveSize).toBeGreaterThan(tightCurveSize)
    expect(headroomRowSize).toBeGreaterThan(tightRowSize)
    const curveWritesBefore = curvesBuf.writes
    const rowWritesBefore = rowsBuf.writes
    const callsAfterHeadroom = outlineProvider.mock.calls.length

    step = 2
    await instance.rebuild()
    expect(outlineProvider).toHaveBeenCalledTimes(callsAfterHeadroom + 1)
    expect(outlineProvider.mock.calls.at(-1)![0].character).toBe('D')
    expect(buffers.length).toBe(headroomBufferCount)
    expect(instance.atlas.curvesBuffer).toBe(curvesBuf)
    expect(instance.atlas.rowsBuffer).toBe(rowsBuf)
    expect(curvesBuf.size).toBe(headroomCurveSize)
    expect(rowsBuf.size).toBe(headroomRowSize)
    expect(curvesBuf.writes).toBeGreaterThan(curveWritesBefore)
    expect(rowsBuf.writes).toBeGreaterThan(rowWritesBefore)
    expect(instance.glyphs.count).toBe(4)

    instance.reflow(90)
    expect(instance.width).toBe(90)
    expect(instance.snapshot?.width).toBe(90)
    instance.dispose()
  })

  it('lazy-loads SVG shape conversion and traced outline providers when needed while keeping static re-exports', async () => {
    expect(typeof slugVanilla.svgToWindfoilOutlines).toBe('function')
    expect(typeof slugVanilla.createTracedOutlineProvider).toBe('function')
    expect(typeof slugVanilla.createSvgEmojiOutlineProvider).toBe('function')
    expect(typeof slugVanilla.windfoilOutlineFromSvgPaths).toBe('function')

    const { device } = makeFakeDevice()
    const shapeReq: GlyphRequest = {
      key: 'shape:box',
      character: '\ufffd',
      font,
      shape: {
        box: [20, 20],
        bounds: [2, 2, 18, 18],
        paths: [
          {
            d: 'M 2 2 L 18 2 L 18 18 L 2 18 Z',
            transform: [1, 0, 0, 1, 0, 0],
            fillRule: 'nonzero',
          },
        ],
      },
    }
    const shapeAtlas = await buildVanillaSlugAtlas(device, [shapeReq], {
      outlineProvider: () => null,
    })
    expect(shapeAtlas.glyphs.has(shapeReq.key)).toBe(true)
    expect(shapeAtlas.curves.length % 4).toBe(0)
    shapeAtlas.dispose()

    installFakeGlyphCanvas({
      Z: {
        boxes: [[0.1, 0.1, 0.8, 0.8]],
        advance: 0.9,
      },
    })
    const fonts = installFakeFonts()
    try {
      const reqZ: GlyphRequest = { key: 'face\u0000Z', character: 'Z', font }
      const tracedAtlas = await buildVanillaSlugAtlas(device, [reqZ])
      expect(tracedAtlas.glyphs.has(reqZ.key)).toBe(true)
      expect(tracedAtlas.curves.length % 4).toBe(0)
      tracedAtlas.dispose()
    } finally {
      fonts.restore()
    }
  })

  it('avoids writes after dispose in slugAtlasAppenders, handles aborted extras preload, and disposes tracedOutlines', async () => {
    const unhandled: unknown[] = []
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason)
    }
    process.on('unhandledRejection', onUnhandled)

    // 1. Async append resolving after dispose returns false cleanly without calling queue.writeBuffer.
    const { device } = makeFakeDevice()
    const writeSpy = vi.spyOn(device.queue, 'writeBuffer')
    let step = 0
    let resolveD!: () => void
    const reqSnap = (chars: string[]) => makeSnapshot(chars)
    domMocks.snapshot.mockImplementation(() => reqSnap(step === 0 ? ['A'] : ['A', 'B']))
    const outlineProvider = vi.fn((req: GlyphRequest) => {
      const quad = [
        0, 0, 5, 0, 10, 0, 10, 0, 10, 5, 10, 10, 10, 10, 5, 10, 0, 10, 0, 10, 0, 5, 0, 0,
      ]
      if (req.character === 'A') {
        return {
          unitsPerEm: 1000,
          ascent: 800,
          descent: -200,
          bbox: [0, 0, 10, 10] as [number, number, number, number],
          quadratics: quad,
        }
      }
      return new Promise<{
        unitsPerEm: number
        ascent: number
        descent: number
        bbox: [number, number, number, number]
        quadratics: number[]
      }>((resolve) => {
        resolveD = () =>
          resolve({
            unitsPerEm: 1000,
            ascent: 800,
            descent: -200,
            bbox: [0, 0, 10, 10],
            quadratics: quad,
          })
      })
    })
    const el = document.body.appendChild(document.createElement('div'))
    try {
      const inst = await VanillaDomSlug.create(el, device, { observe: false, outlineProvider })
      const writesBefore = writeSpy.mock.calls.length
      step = 1
      const rebuildPromise = inst.rebuild()
      await vi.waitFor(() => {
        expect(typeof resolveD).toBe('function')
      })
      inst.dispose()
      resolveD()
      await expect(rebuildPromise).rejects.toThrow()
      expect(writeSpy).toHaveBeenCalledTimes(writesBefore)
    } finally {
      el.remove()
    }

    // 2. VanillaDomSlug.dispose() calls dispose() on owned tracedOutlines & aborted extras preload causes zero unhandled rejections.
    vi.resetModules()
    const clearSpy = vi.fn()
    const disposeSpy = vi.fn()
    vi.doMock('../src/windfoil/tracedOutlines.js', () => ({
      prewarmTraceWorkers: vi.fn(() => ({ dispose: vi.fn() })),
      createTracedOutlineProvider: vi.fn(() => ({
        provider: vi.fn(() => ({
          unitsPerEm: 1000,
          ascent: 800,
          descent: -200,
          bbox: [0, 0, 10, 10],
          quadratics: [
            0, 0, 5, 0, 10, 0, 10, 0, 10, 5, 10, 10, 10, 10, 5, 10, 0, 10, 0, 10, 0, 5, 0, 0,
          ],
        })),
        retain: vi.fn(),
        clear: clearSpy,
        dispose: disposeSpy,
      })),
    }))
    const el2 = document.body.appendChild(document.createElement('div'))
    try {
      const { VanillaDomSlug: IsoDomSlug } = await import('../src/slug/vanillaCore.js')
      vi.doMock('../src/atlas/vanillaExtras.js', () => Promise.reject(new Error('extras failed')))
      domMocks.snapshot.mockReturnValue(makeSnapshot(['A']))
      await expect(
        IsoDomSlug.create(el2, device, {
          observe: false,
          outlineProvider: () => Promise.reject(new Error('provider fail')),
        }),
      ).rejects.toThrow('provider fail')
      await new Promise((r) => setTimeout(r, 20))
      expect(unhandled).toHaveLength(0)

      vi.doUnmock('../src/atlas/vanillaExtras.js')
      const baseSnap = makeSnapshot(['A'])
      domMocks.snapshot.mockReturnValue({
        ...baseSnap,
        rects: [],
        glyphs: baseSnap.glyphs.map((g) => {
          const copy = { ...g }
          delete copy.decorations
          return copy
        }),
      })
      const live = await IsoDomSlug.create(el2, device, { observe: false })
      live.dispose()
      expect(clearSpy).toHaveBeenCalledOnce()
      expect(disposeSpy).toHaveBeenCalledOnce()
    } finally {
      process.off('unhandledRejection', onUnhandled)
      el2.remove()
      vi.doUnmock('../src/windfoil/tracedOutlines.js')
      vi.doUnmock('../src/atlas/vanillaExtras.js')
      vi.resetModules()
    }
  })
})
