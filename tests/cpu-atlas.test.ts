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
import type { RasterAtlas } from '../src/types.js'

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

      const firstAtlas = await buildCpuSdfAtlas(firstRaster)
      const secondAtlas = await buildCpuSdfAtlas(secondRaster)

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
})
