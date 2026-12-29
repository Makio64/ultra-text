import {
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  UnsignedByteType,
  type DataTexture,
} from 'three/webgpu'
import { describe, expect, it, vi } from 'vitest'

import { buildCpuSdfAtlas } from '../src/atlas/cpuAtlas.js'
import { alphaOfRgba, encodeSdfFromAlpha } from '../src/atlas/cpuSdf.js'
import { disposeCpuWorkerPool } from '../src/atlas/cpuWorker.js'
import {
  rasterizeGlyphAtlas,
  rasterRgbaCache,
  type MagnifiedSlots,
} from '../src/atlas/rasterize.js'
import { refineContour } from '../src/atlas/shapeRaster.js'
import { buildVanillaCpuSdfAtlas } from '../src/atlas/vanillaCpuAtlas.js'
import type { GlyphRequest, RasterAtlas } from '../src/types.js'

function rasterWithAlpha(alpha: readonly number[], contextAvailable = true): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = alpha.length
  canvas.height = 1
  const rgba = new Uint8ClampedArray(alpha.length * 4)
  for (const [index, value] of alpha.entries()) rgba[index * 4 + 3] = value
  vi.spyOn(canvas, 'getContext').mockReturnValue(
    contextAvailable
      ? ({
          getImageData: () => ({ data: rgba }),
        } as unknown as GPUCanvasContext)
      : null,
  )
  return {
    canvas,
    width: alpha.length,
    height: 1,
    bakeSize: 32,
    pxRange: 4,
    glyphs: new Map(),
  }
}

describe('buildCpuSdfAtlas', () => {
  it('creates a compact linear-filtered R8 texture and owns its disposal', async () => {
    const atlas = await buildCpuSdfAtlas(rasterWithAlpha([0, 0, 255, 255, 0]))
    const texture = atlas.texture as DataTexture
    const dispose = vi.spyOn(texture, 'dispose')

    expect(atlas.mode).toBe('cpu')
    expect(atlas.width).toBe(5)
    expect(texture.format).toBe(RedFormat)
    expect(texture.type).toBe(UnsignedByteType)
    expect(texture.colorSpace).toBe(NoColorSpace)
    expect(texture.minFilter).toBe(LinearFilter)
    expect(texture.magFilter).toBe(LinearFilter)
    expect(texture.generateMipmaps).toBe(false)
    expect(texture.flipY).toBe(false)
    expect([...(texture.image.data as Uint8Array)]).toHaveLength(5)

    atlas.dispose()
    atlas.dispose()
    expect(dispose).toHaveBeenCalledOnce()
  })

  it('carries the rows of monochrome shapes from the raster to the atlas', async () => {
    // What `rasterizeGlyphAtlas` returns beside the public raster fields, when it packed shapes.
    const raster = { ...rasterWithAlpha([0, 255, 255, 0]), shapeTop: 0 }
    for (const cpuWorker of [false, true]) {
      const atlas = await buildCpuSdfAtlas(raster, { cpuWorker })
      expect(atlas.shapeTop).toBe(0)
      atlas.dispose()
    }
    const plain = await buildCpuSdfAtlas(rasterWithAlpha([0, 255, 255, 0]))
    expect('shapeTop' in plain).toBe(false)
    plain.dispose()
  })

  it('fails clearly when Canvas 2D is unavailable', async () => {
    const raster = rasterWithAlpha([0], false)
    await expect(buildCpuSdfAtlas(raster)).rejects.toThrow('Canvas 2D is unavailable')
  })

  it('keeps mipmaps and anisotropy behind explicit texture options', async () => {
    const atlas = await buildCpuSdfAtlas(rasterWithAlpha([0, 255, 0]), {
      mipmaps: true,
      anisotropy: 4,
    })
    const texture = atlas.texture as DataTexture

    expect(texture.generateMipmaps).toBe(true)
    expect(texture.minFilter).toBe(LinearMipmapLinearFilter)
    expect(texture.magFilter).toBe(LinearFilter)
    expect(texture.anisotropy).toBe(4)
    atlas.dispose()
  })

  it('preserves caller-owned raster canvas dimensions and reuses one pooled worker across sequential bakes', async () => {
    let constructions = 0
    class InlineFakeWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn(
        (payload: { rgba: Uint8ClampedArray; width: number; height: number; pxRange: number }) => {
          const sdf = encodeSdfFromAlpha(
            alphaOfRgba(payload.rgba, payload.width * payload.height),
            payload.width,
            payload.height,
            payload.pxRange,
          )
          queueMicrotask(() => {
            this.onmessage?.(new MessageEvent('message', { data: sdf }))
          })
        },
      )
      constructor() {
        constructions++
      }
    }
    vi.stubGlobal('Worker', InlineFakeWorker)

    try {
      const firstRaster = rasterWithAlpha([0, 255, 0])
      const secondRaster = rasterWithAlpha([255, 0, 255])

      const firstAtlas = await buildCpuSdfAtlas(firstRaster, { cpuWorker: true })
      const secondAtlas = await buildCpuSdfAtlas(secondRaster, { cpuWorker: true })

      expect(constructions).toBe(1)
      expect(firstRaster.canvas.width).toBe(3)
      expect(firstRaster.canvas.height).toBe(1)
      expect(secondRaster.canvas.width).toBe(3)
      expect(secondRaster.canvas.height).toBe(1)

      firstAtlas.dispose()
      secondAtlas.dispose()
    } finally {
      disposeCpuWorkerPool()
      vi.unstubAllGlobals()
    }
  })

  it('refines the slots of magnified glyphs, on the main thread and after a worker', async () => {
    const width = 24
    const textRows = 12
    const height = 16
    const pxRange = 4
    const rgba = new Uint8ClampedArray(width * height * 4)
    for (let y = 2; y < textRows - 2; y++) {
      for (let x = 2; x < width - 2; x++) {
        if (x > 9 && x < 14) continue
        rgba[(y * width + x) * 4 + 3] = Math.max(0, Math.min(255, ((x % 12) - 3 - y / 4) * 170))
      }
    }
    const canvas = document.createElement('canvas')
    const read = vi.fn(() => ({ data: rgba.slice() }))
    vi.spyOn(canvas, 'getContext').mockReturnValue({
      getImageData: read,
    } as unknown as GPUCanvasContext)
    const plain = { canvas, width, height, bakeSize: 32, pxRange, glyphs: new Map() }
    const refine: MagnifiedSlots['refine'] = (field, pixels, range) => {
      refineContour(field, pixels, width, range, [{ x: 0, y: 0, width: 12, height: textRows }])
    }
    const raster = { ...plain, magnified: { glyphs: [], refine } } as RasterAtlas
    class TakingWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn((payload: { rgba: Uint8ClampedArray }) => {
        const alpha = alphaOfRgba(payload.rgba, width * height)
        structuredClone(payload.rgba, { transfer: [payload.rgba.buffer] })
        const data = encodeSdfFromAlpha(alpha, width, height, pxRange)
        queueMicrotask(() => this.onmessage?.(new MessageEvent('message', { data })))
      })
    }
    vi.stubGlobal('Worker', TakingWorker)
    const bytes = async (from: RasterAtlas, cpuWorker: boolean): Promise<Uint8Array> => {
      const atlas = await buildCpuSdfAtlas(from, { cpuWorker })
      const { data } = (atlas.texture as DataTexture).image
      atlas.dispose()
      return data as Uint8Array
    }
    try {
      const field = encodeSdfFromAlpha(alphaOfRgba(rgba, width * height), width, height, pxRange)
      expect(await bytes(plain, false)).toEqual(field)
      const refined = field.slice()
      refine(refined, rgba, pxRange)
      expect(refined).not.toEqual(field)
      expect(await bytes(raster, false)).toEqual(refined)
      expect(await bytes(raster, true)).toEqual(refined)
      // The pixels of an atlas with emoji come in two parts, all its text in the first.
      read.mockClear()
      const cut = textRows * width * 4
      for (const cpuWorker of [false, true]) {
        rasterRgbaCache.set(canvas, { top: rgba.slice(0, cut), bottom: rgba.slice(cut) })
        expect(await bytes(raster, cpuWorker)).toEqual(refined)
      }
      expect(read).not.toHaveBeenCalled()
      // The other slot keeps the plain field.
      for (let y = 0; y < height; y++) {
        const row = [y * width + 13, (y + 1) * width] as const
        expect(refined.slice(...row)).toEqual(field.slice(...row))
      }
    } finally {
      disposeCpuWorkerPool()
      vi.unstubAllGlobals()
    }
  })

  const mockEmojiRasterHarness = () => {
    const emoji: GlyphRequest = {
      key: 'face\u0000😀',
      character: '😀',
      font: {
        key: 'face',
        canvasFont: '600 32px sans-serif',
        family: 'sans-serif',
        weight: '600',
        style: 'normal',
        stretch: '100%',
        variant: 'normal',
        kerning: 'auto',
        featureSettings: 'normal',
        variationSettings: 'normal',
        opticalSizing: 'auto',
        size: 16,
      },
    }
    const read = vi.fn((_x: number, _y: number, width: number, height: number) => {
      const data = new Uint8ClampedArray(width * height * 4)
      data.set([40, 120, 220, 255], (2 * width + 2) * 4)
      return { data }
    })
    const context = {
      font: '',
      fontKerning: 'auto',
      fontStretch: 'normal',
      fontVariantCaps: 'normal',
      textAlign: 'start',
      textBaseline: 'alphabetic',
      fillStyle: '',
      clearRect: vi.fn(),
      fillText: vi.fn(),
      measureText: vi.fn(() => ({
        width: 10,
        actualBoundingBoxLeft: 0,
        actualBoundingBoxRight: 10,
        actualBoundingBoxAscent: 12,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 12,
        fontBoundingBoxDescent: 2,
      })),
      getImageData: read,
    } as unknown as CanvasRenderingContext2D
    const spy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)
    return { emoji, read, spy }
  }

  it('consumes cached raster RGBA without an extra getImageData and falls back to getImageData if a worker detaches the buffer', async () => {
    const { emoji, read, spy } = mockEmojiRasterHarness()

    class DetachingFailingWorker {
      onmessage: ((event: MessageEvent<unknown>) => void) | null = null
      onerror: ((event: ErrorEvent) => void) | null = null
      onmessageerror: (() => void) | null = null
      terminate = vi.fn()
      postMessage = vi.fn((payload: { rgba: Uint8ClampedArray }) => {
        // Simulate transferring the ArrayBuffer to the worker before failing.
        structuredClone(payload.rgba, { transfer: [payload.rgba.buffer] })
        queueMicrotask(() => {
          this.onerror?.(new ErrorEvent('error', { message: 'worker crashed' }))
        })
      })
    }
    vi.stubGlobal('Worker', DetachingFailingWorker)

    try {
      // The canvas of an atlas with letters was read whole. Emoji alone are kept apart from it.
      const letter = { ...emoji, key: 'face\u0000A', character: 'A' }
      const raster = await rasterizeGlyphAtlas(document, [letter, emoji], { padding: 4 })
      const reads = read.mock.calls.length

      const atlas = await buildCpuSdfAtlas(raster, { cpuWorker: true })
      // Initial readPixels consumed cached RGBA (0 extra reads), then fallback recaptured once.
      expect(read).toHaveBeenCalledTimes(reads + 1)
      const data = (atlas.texture as DataTexture).image.data as Uint8Array
      expect(data).toHaveLength(raster.width * raster.height)
      expect(data[2 * raster.width + 2]).toBeGreaterThan(128)
      atlas.dispose()
    } finally {
      spy.mockRestore()
      disposeCpuWorkerPool()
      vi.unstubAllGlobals()
    }
  })

  it('reuses cached raster RGBA in buildVanillaCpuSdfAtlas without re-reading Canvas 2D', async () => {
    const { emoji, read, spy } = mockEmojiRasterHarness()

    try {
      const raster = await rasterizeGlyphAtlas(document, [emoji], { padding: 4 })
      // Two color-probe reads (black & white passes) during rasterization.
      expect(read).toHaveBeenCalledTimes(2)

      const atlas = await buildVanillaCpuSdfAtlas(raster, { cpuWorker: false })
      // Consumed cached RGBA from takeRasterRgba with zero extra getImageData calls.
      expect(read).toHaveBeenCalledTimes(2)
      expect(atlas.data).toHaveLength(raster.width * raster.height)
      expect(atlas.data![2 * raster.width + 2]).toBeGreaterThan(128)
      atlas.dispose()
    } finally {
      spy.mockRestore()
    }
  })

  it('consumes split takeRasterSlices in buildCpuSdfAtlas without re-reading Canvas 2D', async () => {
    const { takeRasterSlices } = await import('../src/atlas/rasterize.js')
    const glyphA: GlyphRequest = {
      key: 'face\u0000A',
      character: 'A',
      font: {
        key: 'face',
        canvasFont: '600 32px sans-serif',
        family: 'sans-serif',
        weight: '600',
        style: 'normal',
        stretch: '100%',
        variant: 'normal',
        kerning: 'auto',
        featureSettings: 'normal',
        variationSettings: 'normal',
        opticalSizing: 'auto',
        size: 16,
      },
    }
    const emoji: GlyphRequest = { ...glyphA, key: 'face\u0000😀', character: '😀' }
    const { encodeSdfFromRgba } = await import('../src/atlas/cpuSdf.js')
    const width = 4
    const height = 6
    const top = new Uint8ClampedArray(width * 2 * 4)
    top[3] = 255
    const bottom = new Uint8ClampedArray(width * 4 * 4)
    bottom[2 * width * 4 + 3] = 255
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const getCtxSpy = vi.spyOn(canvas, 'getContext').mockImplementation(() => {
      throw new Error('unexpected getContext readback')
    })

    // Seed split cache via mocked rasterizeGlyphAtlas? Verify direct buildCpuSdfAtlas consumption:
    const full = new Uint8ClampedArray(width * height * 4)
    full.set(top, 0)
    full.set(bottom, top.byteLength)
    const expected = encodeSdfFromRgba(full, width, height, 4)

    // Populate rasterSlices via real rasterizeGlyphAtlas on mocked GPU+CPU canvas
    const navGpuDesc = Object.getOwnPropertyDescriptor(navigator, 'gpu')
    const getContextDesc = Object.getOwnPropertyDescriptor(
      HTMLCanvasElement.prototype,
      'getContext',
    )!
    const imageDataDesc = Object.getOwnPropertyDescriptor(globalThis, 'ImageData')
    const mainReads: [number, number, number, number][] = []
    let fill = ''
    let calls = 0
    Object.defineProperty(navigator, 'gpu', { configurable: true, value: {} })
    Object.defineProperty(globalThis, 'ImageData', {
      configurable: true,
      writable: true,
      value: class FakeImageData {
        constructor(
          public data: Uint8ClampedArray,
          public width: number,
          public height: number,
        ) {}
      },
    })
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement) {
        const idx = calls++
        return {
          font: '',
          fontKerning: 'auto',
          fontStretch: 'normal',
          fontVariantCaps: 'normal',
          textAlign: 'left',
          textBaseline: 'alphabetic',
          get fillStyle() {
            return fill
          },
          set fillStyle(v: string) {
            fill = v
          },
          measureText: vi.fn(() => ({
            width: 10,
            actualBoundingBoxLeft: 0,
            actualBoundingBoxRight: 10,
            actualBoundingBoxAscent: 12,
            actualBoundingBoxDescent: 2,
            fontBoundingBoxAscent: 12,
            fontBoundingBoxDescent: 2,
          })),
          clearRect: vi.fn(),
          drawImage: vi.fn(),
          putImageData: vi.fn(),
          fillText: vi.fn(),
          getImageData: vi.fn((x: number, y: number, w: number, h: number) => {
            mainReads.push([x, y, w, h])
            const data = new Uint8ClampedArray(w * h * 4)
            if (idx === 0 && h < 40) data.set([40, 120, 220, 255], 8)
            else data[3] = 240
            return { data }
          }),
        }
      },
    })
    try {
      const raster = await rasterizeGlyphAtlas(document, [glyphA, emoji], {
        padding: 4,
        gpuUpload: false,
      })
      const readsBefore = mainReads.length
      const atlas = await buildCpuSdfAtlas(raster, { cpuWorker: false })
      expect(mainReads.length).toBe(readsBefore)
      expect(takeRasterSlices(raster.canvas)).toBeUndefined()
      expect((atlas.texture as DataTexture).image.data).toHaveLength(raster.width * raster.height)
      expect(expected).toHaveLength(width * height)
      atlas.dispose()
      getCtxSpy.mockRestore()
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', getContextDesc)
      if (navGpuDesc) Object.defineProperty(navigator, 'gpu', navGpuDesc)
      else delete (navigator as unknown as { gpu?: unknown }).gpu
      if (imageDataDesc) Object.defineProperty(globalThis, 'ImageData', imageDataDesc)
      else delete (globalThis as unknown as { ImageData?: unknown }).ImageData
    }
  })

  // The emoji come from the pixels that were read to tell their colours, not from the canvas.
  it.each([
    ['beside text', 'A😀', true, false],
    ['with room for later ones, as an edit leaves', 'A😀', 'headroom', false],
    ['when a worker takes the pixels and fails', 'A😀', true, true],
    ['alone when a worker takes the pixels and fails', '😀', true, true],
  ] as const)('encodes an emoji %s', async (_, text, appendable, cpuWorker) => {
    const original = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'getContext')!
    class FailingWorker {
      onerror: ((event: ErrorEvent) => void) | null = null
      postMessage(message: unknown, transfer: Transferable[]): void {
        structuredClone(message, { transfer })
        queueMicrotask(() => this.onerror?.(new ErrorEvent('error')))
      }
      terminate(): void {
        this.onerror = null
      }
    }
    vi.stubGlobal('Worker', FailingWorker)
    // No mock, as in a browser: a canvas gives back what was drawn on it, an emoji as one blue dot.
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      configurable: true,
      writable: true,
      value: function (this: HTMLCanvasElement & { ctx?: object }) {
        let dots: [number, number][] = []
        let { width } = this
        if (!this.ctx)
          Object.defineProperty(this, 'width', {
            get: () => width,
            // A new size clears a canvas.
            set: (value: number) => {
              width = value
              dots = []
            },
          })
        return (this.ctx ??= {
          measureText: () => ({
            width: 30,
            actualBoundingBoxLeft: 0,
            actualBoundingBoxRight: 30,
            actualBoundingBoxAscent: 30,
            actualBoundingBoxDescent: 2,
            fontBoundingBoxAscent: 30,
            fontBoundingBoxDescent: 2,
          }),
          clearRect: () => (dots = []),
          fillText: (text: string, x: number, y: number) => {
            if (text === '😀') dots.push([Math.round(x) + 10, Math.round(y) - 10])
          },
          getImageData: (x0: number, y0: number, w: number, h: number) => {
            const data = new Uint8ClampedArray(w * h * 4)
            for (const [x, y] of dots)
              if (x >= x0 && x < x0 + w && y >= y0 && y < y0 + h)
                data.set([40, 120, 220, 255], ((y - y0) * w + x - x0) * 4)
            return { data }
          },
        })
      },
    })
    try {
      const font = { key: 'face', canvasFont: '400 32px serif', family: 'serif', size: 16 }
      const requests = Array.from(text, (character) => ({
        key: `face\u0000${character}`,
        character,
        font: font as GlyphRequest['font'],
      }))
      const raster = await rasterizeGlyphAtlas(document, requests, { padding: 4, appendable })
      const { v0, v1, color } = raster.glyphs.get('face\u0000😀')!
      expect(color).toBe(true)
      const atlas = await buildCpuSdfAtlas(raster, { cpuWorker })
      const field = (atlas.texture as DataTexture).image.data as Uint8Array
      const rows = field.subarray(
        Math.floor(v0 * raster.height) * raster.width,
        Math.ceil(v1 * raster.height) * raster.width,
      )
      expect(Math.max(...rows)).toBeGreaterThan(127)
      atlas.dispose()
    } finally {
      Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', original)
      vi.unstubAllGlobals()
      disposeCpuWorkerPool()
    }
  })

  it('disposes preparedWorker on early abort, readPixels throw, and worker module load failure', async () => {
    const earlyAbort = new AbortController()
    earlyAbort.abort(new DOMException('aborted before encode', 'AbortError'))
    const earlyPrepared = { error: undefined, take: vi.fn(), dispose: vi.fn() }
    await expect(
      buildCpuSdfAtlas(
        rasterWithAlpha([0, 255, 0]),
        { signal: earlyAbort.signal },
        earlyPrepared as never,
      ),
    ).rejects.toThrow('aborted before encode')
    expect(earlyPrepared.dispose).toHaveBeenCalledOnce()

    // Throw inside readPixels after worker usage check passes.
    vi.stubGlobal(
      'Worker',
      vi.fn(() => undefined),
    )
    const badCanvas = document.createElement('canvas')
    badCanvas.width = 4
    badCanvas.height = 1
    vi.spyOn(badCanvas, 'getContext').mockReturnValue({
      getImageData: () => {
        throw new Error('readPixels failure')
      },
    } as unknown as CanvasRenderingContext2D)
    const badRaster: RasterAtlas = {
      canvas: badCanvas,
      width: 4,
      height: 1,
      bakeSize: 32,
      pxRange: 4,
      glyphs: new Map(),
    }
    const readFailPrepared = { error: undefined, take: vi.fn(), dispose: vi.fn() }
    try {
      await expect(
        buildCpuSdfAtlas(badRaster, { cpuWorker: true }, readFailPrepared as never),
      ).rejects.toThrow('readPixels failure')
      expect(readFailPrepared.dispose).toHaveBeenCalledOnce()

      // Worker module import failure falls back to sync encoder and still disposes preparedWorker.
      vi.resetModules()
      vi.doMock('../src/atlas/cpuWorker.js', () =>
        Promise.reject(new Error('worker module blocked')),
      )
      const freshCpuAtlas = await import('../src/atlas/cpuAtlas.js')
      const fallbackPrepared = { error: undefined, take: vi.fn(), dispose: vi.fn() }
      const built = await freshCpuAtlas.buildCpuSdfAtlas(
        rasterWithAlpha([0, 0, 255, 255, 0]),
        { cpuWorker: true },
        fallbackPrepared,
      )
      expect(fallbackPrepared.dispose).toHaveBeenCalledOnce()
      built.dispose()
    } finally {
      vi.doUnmock('../src/atlas/cpuWorker.js')
      vi.resetModules()
      vi.unstubAllGlobals()
    }
  })
})
