import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import * as cpu from '../src/atlas/vanillaCpuAtlas.js'
import * as raster from '../src/atlas/rasterize.js'
import { bakeSdfLines } from '../src/vanilla.js'
import { decodeBakedSdf } from '../src/sdf.js'
import { installFakeFonts, installFakeGlyphCanvas } from './helpers/fake-glyph-canvas.js'

const options = { bakeSize: 32, padding: 4, cpuWorker: false }

function line(text: string, css = '') {
  const el = document.body.appendChild(document.createElement('div'))
  el.style.cssText = 'font:20px/24px monospace; color:#ff0000; white-space:pre-line;' + css
  el.textContent = text
  vi.spyOn(el, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 140, 48))
  return el
}

beforeEach(() => {
  const ink = { boxes: [[0, 0, 0.4, 0.7]], advance: 0.5 } as const
  installFakeGlyphCanvas({ A: ink, B: ink, C: ink })
  const create = document.createRange.bind(document)
  vi.spyOn(document, 'createRange').mockImplementation(() => {
    const range = create()
    Object.defineProperty(range, 'getBoundingClientRect', {
      value: () => {
        const before = range.startContainer.textContent?.slice(0, range.startOffset) ?? ''
        const row = before.split('\n')
        return new DOMRect(row.at(-1)!.length * 10, (row.length - 1) * 24, 10, 24)
      },
    })
    return range
  })
})
afterEach(() => {
  document.body.replaceChildren()
  vi.restoreAllMocks()
})

describe('bakeSdfLines', () => {
  it('captures each layout in order with a single atlas, including off-screen text and empty pauses', async () => {
    const encode = vi.spyOn(cpu, 'buildVanillaCpuSdfAtlas')
    const release = vi.spyOn(raster, 'releaseCanvas')
    const first = line('A B\nA', 'position:fixed;clip-path:inset(100%)')
    first.setAttribute('aria-hidden', 'true')
    const second = line('A\u00a0C', 'color:#0000ff')
    const styled = line('A', 'font:700 20px/24px monospace')
    const pause = line('  ')
    const original = document.body.innerHTML
    const bytes = await bakeSdfLines([first, pause, second, styled], options)
    expect(document.body.innerHTML).toBe(original)
    expect(encode).toHaveBeenCalledOnce()
    const mask = encode.mock.calls[0]![0]
    expect([...mask.glyphs.values()].map((g) => g.character).sort()).toEqual(['A', 'A', 'B', 'C'])
    expect(release).toHaveBeenCalledOnce()
    expect(mask.canvas.width).toBe(0)
    expect(mask.canvas.height).toBe(0)
    const { atlas, layouts } = decodeBakedSdf(bytes)
    expect(atlas.bakeSize).toBe(32)
    expect(atlas.pxRange).toBe(4)
    expect(atlas.data.some((v) => v > 127)).toBe(true)
    expect(layouts.map((l) => [...l.reveal!])).toEqual([[1, 3, 5], [], [1, 3], [1]])
    expect(layouts.map((l) => l.glyphs.count)).toEqual([3, 0, 2, 1])
    expect(layouts[0]!.glyphs.colors.slice(0, 4)).toEqual(Uint8Array.of(255, 0, 0, 255))
    expect(layouts[2]!.glyphs.colors.slice(0, 4)).toEqual(Uint8Array.of(0, 0, 255, 255))
  })

  it('identifies invisible, disconnected, transformed and cross-document lines before rasterization', async () => {
    const rasterize = vi.spyOn(raster, 'rasterizeGlyphAtlas')
    const visible = line('A')
    await expect(bakeSdfLines([])).rejects.toThrow(/at least one/)
    await expect(bakeSdfLines([line(' ')])).rejects.toThrow(/visible text/)
    const detached = line('B')
    detached.remove()
    await expect(bakeSdfLines([visible, detached])).rejects.toThrow(/layout 1.*connected/)
    const foreign = document.implementation.createHTMLDocument().body
    await expect(bakeSdfLines([visible, foreign])).rejects.toThrow(/layout 1.*document/)
    for (const style of ['visibility:hidden', 'opacity:0', 'text-transform:lowercase']) {
      await expect(bakeSdfLines([visible, line('A', style)])).rejects.toThrow(/layout 1.*source/)
    }
    const typing = line('A')
    const rest = typing.appendChild(document.createElement('span'))
    rest.style.visibility = 'hidden'
    rest.textContent = 'C'
    await expect(bakeSdfLines([typing])).rejects.toThrow(/layout 0.*source/)
    expect(rasterize).not.toHaveBeenCalled()
  })

  it('cancels promptly while web fonts are pending', async () => {
    const fonts = installFakeFonts()
    Object.assign(fonts.fonts, { ready: new Promise(() => undefined) })
    try {
      const signal = new AbortController()
      const pending = bakeSdfLines([line('A')], { signal: signal.signal })
      signal.abort()
      await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    } finally {
      fonts.restore()
    }
  })

  it('rejects a web font that failed instead of keeping its fallback in the file', async () => {
    const fonts = installFakeFonts()
    const rasterize = vi.spyOn(raster, 'rasterizeGlyphAtlas')
    const failure = new DOMException('A network error occurred.', 'NetworkError')
    fonts.fonts.load.mockRejectedValueOnce(failure)
    try {
      await expect(bakeSdfLines([line('AB'), line('CA')], options)).rejects.toBe(failure)
      expect(fonts.fonts.load).toHaveBeenCalledExactlyOnceWith(expect.any(String), 'ABC')
      expect(rasterize).not.toHaveBeenCalled()
    } finally {
      fonts.restore()
    }
  })

  it('rejects glyphs that do not fit the atlas instead of baking them smaller', async () => {
    const encode = vi.spyOn(cpu, 'buildVanillaCpuSdfAtlas')
    const small = { ...options, bakeSize: 96, maxAtlasSize: 64 }
    await expect(bakeSdfLines([line('ABC')], small)).rejects.toThrow(/exceed the 64×64 atlas/)
    expect(encode).not.toHaveBeenCalled()
  })

  it('releases the raster on encoding failure and the atlas if a glyph is missing', async () => {
    const release = vi.spyOn(raster, 'releaseCanvas')
    const source = line('A')
    const original = cpu.buildVanillaCpuSdfAtlas
    const encode = vi.spyOn(cpu, 'buildVanillaCpuSdfAtlas')
    encode.mockRejectedValueOnce(new Error('Encoding failed'))
    await expect(bakeSdfLines([source], options)).rejects.toThrow('Encoding failed')
    expect(release).toHaveBeenCalledOnce()
    const dispose = vi.fn()
    encode.mockImplementationOnce(async (r, opts) => ({
      ...(await original(r, opts)),
      glyphs: new Map(),
      dispose,
    }))
    await expect(bakeSdfLines([source], options)).rejects.toThrow(/layout 0.*missing/)
    expect(dispose).toHaveBeenCalledOnce()
    expect(release).toHaveBeenCalledTimes(2)
  })

  it('disposes an atlas if cancellation races the final CPU encode', async () => {
    const abort = new AbortController()
    const dispose = vi.fn()
    const original = cpu.buildVanillaCpuSdfAtlas
    vi.spyOn(cpu, 'buildVanillaCpuSdfAtlas').mockImplementationOnce(async (r, opts) => {
      const atlas = await original(r, opts)
      abort.abort()
      return { ...atlas, dispose }
    })
    await expect(
      bakeSdfLines([line('A')], { ...options, signal: abort.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' })
    expect(dispose).toHaveBeenCalledOnce()
  })
})
