import {
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RedFormat,
  UnsignedByteType,
} from 'three/webgpu'

import type { BuildSdfAtlasOptions, RasterAtlas, SdfAtlas } from '../types.js'
import { takeRasterRgba, type MagnifiedRaster, type ShapeRows } from './rasterize.js'

// The SIMD kernel and reproducible build command are in cpuSmall.c.
const GUSTAVSON_WASM_B64 =
  'AGFzbQEAAAABCgFgBn9/f399fwACCAEBZQFtAgAAAwIBAAcFAQFlAAAKpw4BpA4DFX8Eewd9IAAgAWwiB0ECdCEIIAMgA2whEwJAIAUNACAHQQBMDQAgB0EBa0ECdkEBaiIDQQNxIQkgE/0RIRsgB0ENTwRAIANB/P///wdxIgZBAnQhCiAIIQMDQCADIBv9CwIAIANBMGogG/0LAgAgA0EgaiAb/QsCACADQRBqIBv9CwIAIANBQGshAyAGQQRrIgYNAAsgCUUNAQsgCUEEdCEGIAggCkECdGohAwNAIAMgG/0LAgAgA0EQaiEDIAZBEGsiBg0ACwsCQCABIAVGBEAgB0EATA0BIAT9EyEbIASM/RMhHEEAIQNBACEGA0AgAyAI/QACAP36Af3jASAbIBwgBv0ABABBH/2sAf1S/eYB/QwAAAA/AAAAPwAAAD8AAAA//eQB/QwAAH9DAAB/QwAAf0MAAH9D/eYB/QwAAAA/AAAAPwAAAD8AAAA//eQB/fgB/QwAAAAAAAAAAAAAAAAAAAAA/YUB/QwAAAAAAAAAAAAAAAAAAAAA/Wb9WgIAACAIQRBqIQggBkEQaiEGIANBBGoiAyAHSA0ACwwBCyAAQQBMDQAgCCAIaiAAIAVsIg0gAGshCyAAQQAgBSABQQFrIhRIGyEMIABBAWtBAnZBAWoiAUEDcSEGQQAhCgJAIABBDU8EQCABQfz///8HcSIBQQJ0IQogB0ECdCAIakHQAGohAwNAIAP9DABAAEAAQABAAEAAQABAAED9CwIAIANBEGv9DABAAEAAQABAAEAAQABAAED9CwIAIANBIGv9DABAAEAAQABAAEAAQABAAED9CwIAIANBMGv9DABAAEAAQABAAEAAQABAAED9CwIAIANBQGshAyABQQRrIgENAAsgBkUNAQsgB0ECdCAKQQJ0aiAIakEgaiEDA0AgA/0MAEAAQABAAEAAQABAAEAAQP0LAgAgA0EQaiEDIAZBAWsiBg0ACwtBIGohFSALQQAgBRshESAMIA1qIRIgB0ECdCACQQJ0ayAIakEgaiEKIAJBF3QhFiAAQQFrIRdBACEGA0ACQCAGIA1qQQJ0LAADIgtFDQAgBiASakECdC0AAyEMIAYgEWpBAnQtAAMhDiAGIAYgF0hqIgcgEmpBAnQtAAMhASAGIAZBAEdrIgkgEmpBAnQtAAMhAyAHIA1qQQJ0LQADIQ8gCSANakECdC0AAyEQIAcgEWpBAnQtAAMhByAJIBFqQQJ0LQADIQkCQCALQQBOIhhFBEAgCSAOcSAHcSAQcSAPcSADcSAMcSABcUGAAUkNAQwCCyAJIA5yIAdyIBByIA9yIANyIAxyIAFyQYABcUUNAQsgC0F/RyIZQQEgAUEBaiAMQQFqIANBAWogD0EBaiAQQQFqIAdBAWogDkEBaiAJQQFqcnJycnJyckH+AXEiGhtFDQAgDyAQa7JD8wS1P5QgByADIAlqayABarKSIiEgIZQgDCAOa7JD8wS1P5QgAyAHIAlqayABarKSIiIgIpSSIh+RISACQAJAIAtBf0YNACAgQwAAzEJgRQ0AAn0gC0H/AXGzQwAAf0OVIh9DAACAPyAfkyAfQwAAAD9dIgEbIiUgIYsiBCAiiyIjIAQgI10bICCVIiRDAAAAP5QgBCAjIAQgI14bICCVIgSVXQRAIAQgJJJDAAAAP5QgBCAEkiAlICSUlJGTIgQgBIwgARsMAQtDAAAAPyAfkyAElAtDAAAAQ5QgIJUhBAwBCyAYDQEgGg0BQwAAAAAhBCAZDQAgH0MAAAAAXkUNAEMAAIDCICCVIQQLIAJBAEgNACACIAZqIQcgISAElJD8AEEQdCAWaiAiIASUkPwAQf//A3Fy/RH9DAAAAAAAAID/AAAA/wAAgP79rgEhGyAGIAJrIQEgCiEDA0AgAyAbIAP9AAIAIhwgGyAb/boBIBwgHP26Af05/VL9CwIAIANBEGohAyAb/QwAAAD+AAAA/gAAAP4AAAD+/a4BIRsgAUEEaiIBIAdMDQALCyAKQQRqIQogBkEBaiIGIABHDQALIAIgBWoiASAUIAEgFEgbIABsIQpBACEBIAggBSACayIDQQAgA0EAShsgAGwiB0ECdGohCCAAQQJ0IQkgBSACIAIgBUobQQd0/REhHiAT/REhHANAIBUgASICQQJ0av0AAgAiGyAb/boBIR0CQCAAIAFBBGoiAU4EeyAdIBz9OQUgACACa/0R/QwAAAAAAQAAAAIAAAADAAAA/TsgHSAc/Tn9TgtBH/2rAUEf/awBIh39U0UNACAHIApKDQAgAiAKaiEFIBv9DABAAEAAQABAAEAAQABAAEAgHf1SIB79jgEhGyACIAdqIQYgCCEDA0AgAyAD/QACACAbIBv9ugH9tgH9CwIAIAMgCWohAyAb/QyA/wAAgP8AAID/AACA/wAA/Y4BIRsgACAGaiIGIAVMDQALCyAIQRBqIQggACABSg0ACwsLAJ0BD3RhcmdldF9mZWF0dXJlcwkrD211dGFibGUtZ2xvYmFscysTbm9udHJhcHBpbmctZnB0b2ludCsHc2ltZDEyOCsLYnVsay1tZW1vcnkrCHNpZ24tZXh0Kw9yZWZlcmVuY2UtdHlwZXMrCm11bHRpdmFsdWUrD2J1bGstbWVtb3J5LW9wdCsWY2FsbC1pbmRpcmVjdC1vdmVybG9uZw=='

type GustavsonWasmFn = (
  w: number,
  h: number,
  r: number,
  maxD: number,
  invRange: number,
  y: number,
) => void

interface SmallEncoder {
  readonly memory: WebAssembly.Memory
  readonly encode: GustavsonWasmFn
}

let compiled: WebAssembly.Module | null | undefined
let encoder: SmallEncoder | undefined
let release: ReturnType<typeof setTimeout> | undefined

/** Retain the compiled kernel. Its workspace grows with the atlas and expires after ten idle seconds. */
export function prepareSmallEncoder(pages: number): SmallEncoder | null {
  if (
    compiled === null ||
    pages > 1024 ||
    typeof WebAssembly === 'undefined' ||
    typeof atob !== 'function'
  )
    return null
  try {
    if (!compiled) {
      const bytes = Uint8Array.from(atob(GUSTAVSON_WASM_B64), (c) => c.charCodeAt(0))
      compiled = new WebAssembly.Module(bytes)
    }
    if (!encoder) {
      const memory = new WebAssembly.Memory({ initial: Math.max(4, pages), maximum: 1024 })
      const wasm = new WebAssembly.Instance(compiled, { e: { m: memory } })
      encoder = { memory, encode: wasm.exports['e'] as GustavsonWasmFn }
    } else {
      const current = encoder.memory.buffer.byteLength >>> 16
      if (pages > current) encoder.memory.grow(pages - current)
    }
    clearTimeout(release)
    release = setTimeout(() => {
      encoder = undefined
    }, 10_000)
    ;(release as { unref?: () => void }).unref?.()
    return encoder
  } catch {
    compiled = null
    encoder = undefined
    return null
  }
}

/** @internal Share the GPU patch kernel with small monochrome cold builds. It uses
 * the subpixel seeds and separable distance transform of `jfaWgslCore.ts` up to radius 7.
 * A blocked WebAssembly compile leaves the raster's cached pixels for the full encoder. */
export function encodeGustavsonSdfPatch(
  source: Uint8ClampedArray | RasterAtlas,
  w: number,
  h: number,
  pxRange: number,
): Uint8Array<ArrayBuffer> | null {
  const n = w * h
  // RGBA input, squared distances and one row of offsets padded for SIMD spreads.
  const kernel = prepareSmallEncoder(Math.max(1, Math.ceil((n * 8 + w * 4 + 128) / 65_536)))
  if (!kernel) return null
  const mem = new Uint8Array(kernel.memory.buffer)
  mem.set('canvas' in source ? readPixels(source) : source, 0)
  const radius = Math.max(1, Math.min(7, Math.ceil(pxRange * 0.5) + 1))
  const maxD = Math.ceil(64 * pxRange) + 2
  const inv = 0.0078125 / pxRange
  // Row calls let the engine switch to optimized code during the first atlas.
  // The last call converts the accumulated distances to bytes in the input area.
  for (let y = 0; y <= h; ++y) kernel.encode(w, h, radius, maxD, inv, y)
  return mem.slice(0, n)
}

export function readPixels(raster: RasterAtlas): Uint8ClampedArray {
  const cached = takeRasterRgba(raster.canvas)
  if (cached?.byteLength === raster.width * raster.height * 4) return cached
  const context = raster.canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('buildCpuSdfAtlas: Canvas 2D is unavailable')
  return context.getImageData(0, 0, raster.width, raster.height).data
}

/** The retained atlas around a field that the CPU encoded. */
export function cpuAtlasOf(
  sdf: Uint8Array,
  raster: RasterAtlas & ShapeRows,
  { mipmaps = false, anisotropy = 1 }: Pick<BuildSdfAtlasOptions, 'mipmaps' | 'anisotropy'>,
): SdfAtlas {
  const { width, height, pxRange, bakeSize, glyphs, shapeTop } = raster
  const texture = new DataTexture(sdf, width, height, RedFormat, UnsignedByteType)
  texture.name = 'ultra-text runtime SDF atlas (CPU EDT)'
  texture.colorSpace = NoColorSpace
  texture.flipY = false
  texture.generateMipmaps = mipmaps
  texture.minFilter = mipmaps ? LinearMipmapLinearFilter : LinearFilter
  texture.magFilter = LinearFilter
  texture.anisotropy = mipmaps ? Math.max(1, anisotropy) : 1
  texture.needsUpdate = true

  let disposed = false
  return {
    ...(shapeTop === undefined ? {} : { shapeTop }),
    texture,
    width,
    height,
    pxRange,
    bakeSize,
    glyphs,
    mode: 'cpu',
    dispose(): void {
      if (disposed) return
      disposed = true
      texture.dispose()
    },
  }
}

/** Retained CPU edits use the encoder that produced their atlas. */
export interface SmallField {
  encodeSmall?: typeof encodeGustavsonSdfPatch
}

export function encodeSmallCpuAtlas(
  raster: RasterAtlas,
  options: BuildSdfAtlasOptions,
): SdfAtlas | null {
  const { width, height, pxRange } = raster
  if (
    (raster as RasterAtlas & MagnifiedRaster).magnified ||
    width <= 0 ||
    height <= 0 ||
    !(pxRange >= 2 && pxRange <= 12 && width * height <= 1 << 20)
  )
    return null
  const field = encodeGustavsonSdfPatch(raster, width, height, pxRange)
  if (!field) return null
  const atlas = cpuAtlasOf(field, raster, options)
  ;(atlas.texture as SmallField).encodeSmall = encodeGustavsonSdfPatch
  return atlas
}
