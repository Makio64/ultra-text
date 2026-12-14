import { Texture, type WebGPURenderer } from 'three/webgpu'
import { expect, it, vi } from 'vitest'
import type * as RasterModule from '../src/atlas/rasterize.js'
import { DomSdf } from '../src/dom/DomSdf.js'
import type { DomLayoutSnapshot, SdfAtlas } from '../src/types.js'

const mocks = vi.hoisted(() => ({
  uploadLoaded: false,
  patchLoaded: false,
  capture: vi.fn<() => DomLayoutSnapshot>(),
  rasterize: vi.fn<() => Promise<never>>(),
}))
vi.mock('../src/atlas/gpuUpload.js', (original) => {
  mocks.uploadLoaded = true
  return original()
})
vi.mock('../src/atlas/gpuPatch.js', (original) => {
  mocks.patchLoaded = true
  return original()
})
vi.mock('../src/dom/snapshot.js', () => ({ collectDomSnapshot: mocks.capture }))
vi.mock('../src/atlas/rasterize.js', async (importOriginal) => ({
  ...(await importOriginal<typeof RasterModule>()),
  rasterizeGlyphAtlas: mocks.rasterize,
}))
vi.mock('../src/text/directReflow.js', () => {
  throw new Error('reflow')
})
vi.mock('../src/dom/svgCapture.js', () => {
  throw new Error('svg')
})
vi.mock('../src/dom/domExtras.js', () => {
  throw new Error('extras')
})

const renderer = {} as WebGPURenderer
const empty: DomLayoutSnapshot = {
  width: 20,
  height: 20,
  lineCount: 0,
  blocks: [],
  glyphs: [],
  requests: [],
  rects: [],
  atlasSignature: '',
}
const withRect: DomLayoutSnapshot = {
  ...empty,
  rects: [{ rect: [0, 0, 20, 20], color: [1, 1, 1, 1], radius: 0, z: 0, receiveShadow: false }],
}

it('loads the GPU upload code with DomSdf and leaves incremental patches for edits', () => {
  expect(mocks.uploadLoaded).toBe(true)
  expect(mocks.patchLoaded).toBe(false)
})

it('observes failed preloads even when rasterization fails before joining them', async () => {
  mocks.capture.mockReturnValue(withRect)
  let fail!: (error: Error) => void
  mocks.rasterize.mockReturnValue(new Promise((_, reject) => (fail = reject)))
  const pending = DomSdf.create(renderer, document.createElement('div'), {
    tone: false,
    svg: true,
    reflowable: true,
  })
  // Let all three imports reject while rasterization is pending. Vitest fails on unhandled rejections.
  await vi.dynamicImportSettled()
  fail(new Error('raster failed'))
  await expect(pending).rejects.toThrow('raster failed')
})

it.each(['reflow', 'svg', 'extras'])('propagates a required %s import failure', async (name) => {
  const sharedAtlas = {
    texture: new Texture(),
    width: 1,
    height: 1,
    pxRange: 12,
    bakeSize: 96,
    glyphs: new Map(),
    mode: 'cpu',
    dispose: vi.fn(),
  } satisfies SdfAtlas
  mocks.capture.mockReturnValue(name === 'extras' ? withRect : empty)
  await expect(
    DomSdf.create(renderer, document.createElement('div'), {
      tone: false,
      sharedAtlas,
      svg: name === 'svg',
      reflowable: name === 'reflow',
    }),
  ).rejects.toMatchObject({ cause: { message: name } })
  expect(sharedAtlas.dispose).not.toHaveBeenCalled()
})
