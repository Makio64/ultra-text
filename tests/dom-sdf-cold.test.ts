import type { WebGPURenderer } from 'three/webgpu'
import { expect, it, vi } from 'vitest'
import type * as Rasterize from '../src/atlas/rasterize.js'
import { DomSdf } from '../src/dom/DomSdf.js'
import type { DomLayoutSnapshot } from '../src/types.js'

const cold = vi.hoisted(() => ({
  snapshot: vi.fn<() => Promise<DomLayoutSnapshot>>(),
  mixed: vi.fn(),
  slug: vi.fn(),
  color: vi.fn(),
  rasterize: vi.fn(),
}))
vi.mock('../src/dom/snapshot.js', () => ({ collectDomSnapshot: cold.snapshot }))
vi.mock('../src/slug/runtime.js', () => {
  cold.slug()
  return { buildSlugBackend: vi.fn() }
})
vi.mock('../src/windfoil/mixed.js', () => {
  cold.mixed()
  return {}
})
vi.mock('../src/atlas/colorTexture.js', () => {
  cold.color()
  return {}
})
vi.mock('../src/atlas/rasterize.js', async (original) => ({
  ...(await original<typeof Rasterize>()),
  rasterizeGlyphAtlas: cold.rasterize,
}))

const renderer = {} as WebGPURenderer

it('loads analytic geometry during capture even for supplied outlines without a companion', async () => {
  let reject!: (error: Error) => void
  cold.snapshot.mockReturnValue(new Promise((_, fail) => (reject = fail)))
  const pending = DomSdf.create(renderer, document.createElement('div'), {
    textBackend: 'slug',
    slug: { outlineProvider: () => null },
  })
  await Promise.resolve()
  const started = cold.snapshot.mock.calls.length
  await vi.dynamicImportSettled()
  reject(new Error('stop capture'))
  await expect(pending).rejects.toThrow('stop capture')
  expect(cold.mixed).toHaveBeenCalledOnce()
  expect(cold.slug).toHaveBeenCalledOnce()
  expect(started).toBe(1)
  expect(cold.color).not.toHaveBeenCalled()
})

it('loads the colour texture helper while rasterizing an emoji', async () => {
  let reject!: (error: Error) => void
  cold.rasterize.mockReturnValue(new Promise((_, fail) => (reject = fail)))
  cold.snapshot.mockResolvedValue({
    width: 20,
    height: 20,
    lineCount: 1,
    blocks: [],
    rects: [],
    glyphs: [],
    requests: [
      {
        key: 'emoji',
        character: '🚀',
        font: {
          key: 'face',
          canvasFont: '20px sans-serif',
          family: 'sans-serif',
          size: 20,
          weight: '400',
          style: 'normal',
          stretch: 'normal',
          variant: 'normal',
          kerning: 'auto',
          featureSettings: 'normal',
          variationSettings: 'normal',
          opticalSizing: 'auto',
        },
      },
    ],
    atlasSignature: 'emoji',
  })
  const pending = DomSdf.create(renderer, document.createElement('div'), { tone: false })
  await vi.dynamicImportSettled()
  reject(new Error('stop raster'))
  await expect(pending).rejects.toThrow('stop raster')
  expect(cold.color).toHaveBeenCalledOnce()
  expect(cold.mixed).not.toHaveBeenCalled()
  expect(cold.slug).not.toHaveBeenCalled()
})
