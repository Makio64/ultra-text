import { vec4 } from 'three/tsl'
import {
  type BufferAttribute,
  BundleGroup,
  DataTexture,
  Group,
  InstancedBufferGeometry,
  Mesh,
  MeshBasicNodeMaterial,
  OrthographicCamera,
  PerspectiveCamera,
  Scene,
  Texture,
  WebGPURenderer,
  WGSLNodeBuilder,
  type Material,
  type StorageBufferAttribute,
} from 'three/webgpu'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as AppendAtlasModule from '../src/atlas/appendAtlas.js'
import type * as BuildAtlasModule from '../src/atlas/buildAtlas.js'
import * as gpuLoader from '../src/atlas/gpuLoader.js'
import type * as RasterModule from '../src/atlas/rasterize.js'
import type { RasterizeOptions } from '../src/atlas/rasterize.js'
import type * as SnapshotModule from '../src/dom/snapshot.js'
import * as glyphGeometry from '../src/text/glyphGeometry.js'
import type {
  BuildSdfAtlasOptions,
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphLayout,
  GlyphRequest,
  GlyphSlot,
  RasterAtlas,
  SdfAtlas,
} from '../src/types.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

const mocks = vi.hoisted(() => ({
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
  buildAtlas:
    vi.fn<
      (
        renderer: WebGPURenderer,
        raster: RasterAtlas,
        options?: BuildSdfAtlasOptions,
        hook?: BuildAtlasModule.ProvisionalAtlasHook,
      ) => Promise<SdfAtlas>
    >(),
  appendGlyphs: vi.fn<typeof AppendAtlasModule.appendGlyphs>(),
}))

vi.mock('../src/dom/snapshot.js', async (importOriginal) => ({
  ...(await importOriginal<typeof SnapshotModule>()),
  collectDomSnapshot: mocks.snapshot,
}))

vi.mock('../src/atlas/rasterize.js', async (importOriginal) => ({
  ...(await importOriginal<typeof RasterModule>()),
  rasterizeGlyphAtlas: mocks.rasterize,
}))

vi.mock('../src/atlas/buildAtlas.js', async (importOriginal) => ({
  ...(await importOriginal<typeof BuildAtlasModule>()),
  buildSdfAtlas: mocks.buildAtlas,
}))

vi.mock('../src/atlas/appendAtlas.js', () => ({
  appendGlyphs: mocks.appendGlyphs,
}))

import { SdfTextMaterial, TextBatch } from '../src/index.js'

const font = {
  key: 'face',
  canvasFont: '16px sans-serif',
  family: 'sans-serif',
  weight: '400',
  style: 'normal',
  stretch: 'normal',
  variant: 'normal',
  kerning: 'auto',
  featureSettings: 'normal',
  variationSettings: 'normal',
  opticalSizing: 'auto',
  size: 16,
}

function makeSlot(character: string): GlyphSlot {
  return {
    key: `face\u0000${character}`,
    character,
    fontKey: 'face',
    u0: 0,
    v0: 0,
    u1: 1,
    v1: 1,
    planeX0: 0,
    planeY0: 0,
    planeX1: 10,
    planeY1: 16,
    descent: 0,
    advance: 10,
  }
}

function makeSnapshot(text: string, width = text.length * 10, height = 20): DomLayoutSnapshot {
  const uniqueChars = [...new Set(Array.from(text).filter((ch) => !/^\s$/u.test(ch)))].sort()
  const requests: GlyphRequest[] = uniqueChars.map((character) => ({
    key: `face\u0000${character}`,
    character,
    font,
  }))
  const glyphs: GlyphLayout[] = Array.from(text).map((character, index) => ({
    glyphKey: `face\u0000${character}`,
    fontSize: 16,
    originX: index * 10,
    lineBottom: 2,
    advance: 10,
    block: 0,
    breakBefore: 'none',
    clip: [0, 0, width, height],
    color: [1, 1, 1, 1],
    sequence: index,
    z: 1,
  }))
  return {
    width,
    height,
    glyphs,
    rects: [],
    blocks: [{ left: 0, firstBaseline: 2, linePitch: 20, width, clip: [0, 0, width, height] }],
    requests,
    atlasSignature: requests.map((r) => r.key).join('\u0001'),
    lineCount: text.length > 0 ? 1 : 0,
  }
}

function makeAtlas(chars: string[] = ['A', 'B', 'C', 'D']): SdfAtlas & {
  glyphs: Map<string, GlyphSlot>
  dispose: ReturnType<typeof vi.fn<() => void>>
} {
  const glyphs = new Map<string, GlyphSlot>()
  for (const ch of chars) glyphs.set(`face\u0000${ch}`, makeSlot(ch))
  return {
    texture: new Texture(),
    width: 64,
    height: 64,
    pxRange: 8,
    bakeSize: 32,
    glyphs,
    mode: 'cpu',
    dispose: vi.fn<() => void>(),
  }
}

function makeRaster(requests: readonly GlyphRequest[] = []): RasterAtlas {
  const canvas = document.createElement('canvas')
  canvas.width = 4
  canvas.height = 4
  const glyphs = new Map<string, GlyphSlot>()
  for (const r of requests) glyphs.set(r.key, makeSlot(r.character))
  return {
    canvas,
    width: 64,
    height: 64,
    bakeSize: 32,
    pxRange: 8,
    glyphs,
  }
}

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

function makeRenderer(): WebGPURenderer {
  return {
    initialized: true,
    backend: { isWebGPUBackend: true },
    getMaxAnisotropy: () => 1,
  } as unknown as WebGPURenderer
}

function digitMetrics(width = (text: string) => text.length * 10) {
  const context = {
    font: '',
    measureText: vi.fn((text: string) => ({ width: width(text) })),
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
    context as unknown as CanvasRenderingContext2D,
  )
  return context
}

const tabular = {
  layout: 'tabular',
  extraGlyphs: '0123456789',
  css: 'font:16px sans-serif',
} as const

function transformAt(batch: TextBatch, index: number): number[] {
  const attr = batch.mesh.geometry.getAttribute('sdfGroupTransforms') as StorageBufferAttribute
  const arr = attr.array as Float32Array
  const at = index * 8
  return Array.from(arr.subarray(at, at + 8))
}

function redeclared(shader: string): string[] {
  const scopes = [new Set<string>()]
  const duplicates: string[] = []
  for (const token of shader.matchAll(/[{}]|\blet\s+([A-Za-z_]\w*)/g)) {
    if (token[0] === '{') scopes.push(new Set())
    else if (token[0] === '}') scopes.pop()
    else {
      const scope = scopes.at(-1)!
      if (scope.has(token[1]!)) duplicates.push(token[1]!)
      scope.add(token[1]!)
    }
  }
  return duplicates
}

beforeEach(() => {
  Object.defineProperty(document, 'fonts', { configurable: true, value: undefined })
  mocks.snapshot.mockReset().mockImplementation((el) => {
    const text = el.textContent
    return makeSnapshot(text, Math.max(text.length * 10, 10), 20)
  })
  mocks.rasterize
    .mockReset()
    .mockImplementation((_doc, requests) => Promise.resolve(makeRaster(requests)))
  mocks.buildAtlas.mockReset().mockImplementation((_renderer, raster) => {
    const atlas = makeAtlas([])
    for (const [k, v] of raster.glyphs) atlas.glyphs.set(k, v)
    return Promise.resolve(atlas)
  })
  mocks.appendGlyphs.mockReset().mockResolvedValue(null)
})

afterEach(() => {
  document.body.replaceChildren()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('TextBatch', () => {
  it.each([
    ['骨', '7', 'Arial'],
    ['7', '骨', 'Arial'],
    ['骨A', '7骨', 'Arial'],
    ['骨A', '7骨', 'sans-serif'],
  ])('shares reserved keys across scripts when editing %s to %s (%s)', async (text, next, face) => {
    const { collectDomSnapshot } =
      await vi.importActual<typeof SnapshotModule>('../src/dom/snapshot.js')
    mocks.snapshot.mockImplementation((el) =>
      collectDomSnapshot(el, { includeRootBackground: false }),
    )
    const parent = document.body.appendChild(document.createElement('section'))
    parent.lang = 'ja'
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(
      () => new DOMRect(0, 0, 300, 50),
    )
    const create = document.createRange.bind(document)
    vi.spyOn(document, 'createRange').mockImplementation(() => {
      const range = create()
      range.getBoundingClientRect = () =>
        new DOMRect(range.startOffset * 10, 0, (range.endOffset - range.startOffset) * 10, 16)
      return range
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text }], {
      parent,
      extraGlyphs: next,
      css: `font: 16px ${face}`,
    })
    try {
      const reserved = mocks.rasterize.mock.calls[0]![1]
      expect(reserved).toHaveLength(new Set(text + next).size)
      expect(reserved.find((r) => r.character === '骨')?.font.language).toBe('ja')
      // The language picks the font of a generic family for every letter.
      expect(reserved.find((r) => r.character === '7')?.font.language).toBe(
        face === 'Arial' ? undefined : 'ja',
      )
      await batch.setText(0, next)
      expect(mocks.appendGlyphs).not.toHaveBeenCalled()
      expect(mocks.rasterize).toHaveBeenCalledTimes(1)
    } finally {
      batch.dispose()
    }
  })

  // The text of a page as a screen reader meets it.
  const readLabels = (host: Element) =>
    [...host.querySelectorAll('[data-text-block]')].map((el) => el.textContent)
  const quiet = async () => {
    await vi.advanceTimersByTimeAsync(3000)
    await vi.dynamicImportSettled()
    await vi.advanceTimersByTimeAsync(1000)
  }

  it.each([3, 200, 600])(
    'keeps all %i labels readable and in order, and leaves the page alone at rest',
    async (length) => {
      vi.useFakeTimers()
      const texts = Array.from({ length }, (_, i) => 'ABCD'[i % 4]! + 'ABCD'[(i >> 2) % 4]!)
      const batch = await TextBatch.create(
        makeRenderer(),
        texts.map((text) => ({ text })),
      )
      const host = document.querySelector('[data-ultra-text-host]')!
      const changes = new MutationObserver(() => undefined)
      changes.observe(document, { attributes: true, childList: true, subtree: true })
      try {
        await quiet()
        expect(readLabels(host)).toEqual(texts)
        await batch.setText(1, (texts[1] = 'DC'))
        expect(readLabels(host)).toEqual(texts)
        await batch.setTexts([
          [2, (texts[2] = 'BB')],
          [length - 1, (texts[length - 1] = 'CD')],
        ])
        await quiet()
        expect(readLabels(host)).toEqual(texts)
        expect(changes.takeRecords()).toEqual([])
      } finally {
        changes.disconnect()
        vi.useRealTimers()
        batch.dispose()
      }
    },
  )

  it('lays out the labels after the first 250 in groups of their own', async () => {
    const parent = document.body.appendChild(document.createElement('section'))
    const texts = Array.from({ length: 600 }, (_, i) => 'ABCD'[i % 4]! + 'ABCD'[(i >> 2) % 4]!)
    const batch = await TextBatch.create(
      makeRenderer(),
      texts.map((text, i) => (i === 300 ? { text, cssClass: 'own', css: 'color: red' } : { text })),
      { parent, cssClass: 'base', css: 'font-size: 16px' },
    )
    const host = parent.querySelector<HTMLElement>('[data-ultra-text-host]')!
    const boxes = [...host.children].slice(250) as HTMLElement[]
    const sizes = () => boxes.map((box) => box.querySelectorAll('[data-text-block]').length)
    expect(sizes()).toEqual([250, 100])
    const box = boxes[0]!
    expect(box.style.position).toBe('absolute')
    // Without a width of its own, every label in it would wrap at its spaces.
    expect([box.style.width, box.style.height]).toEqual(['100%', '100vh'])
    // Only the box has a fixed height. Its content is laid out like that of the host.
    const group = box.firstElementChild as HTMLElement
    expect([group.style.position, group.style.height]).toEqual(['static', ''])
    // With style containment, labels numbered by the page would start again at 1.
    expect([box.style.contain, group.style.contain]).toEqual(['size layout paint', 'layout'])
    // A page rule like `div { font-size: 90% }` counts once, for the host, and not again for these.
    for (const el of [box, group]) {
      expect([el.style[0], el.style.getPropertyValue('all')]).toEqual(['all', 'unset'])
      expect(el.style.getPropertyPriority('all')).toBe('important')
    }
    for (const key of ['display', 'flexDirection', 'alignItems', 'width', 'whiteSpace'] as const)
      expect(group.style[key], key).toBe(host.style[key])
    expect(host.innerHTML).not.toMatch(/content-visibility|aria-hidden|hidden|inert/)

    // An edit is measured in its place.
    const own = host.querySelector('.own')!
    const markup = own.outerHTML
    let measured = ''
    mocks.snapshot.mockImplementationOnce((el) => {
      measured = `${el.parentElement === group}${el.outerHTML}`
      return makeSnapshot(el.textContent)
    })
    const before = texts[300]!
    await batch.setText(300, (texts[300] = 'DC'))
    expect(measured).toBe(`true${markup.replace(before, 'DC')}`)

    expect(await batch.add({ text: 'DDD', cssClass: 'own' })).toBe(600)
    expect(sizes()).toEqual([250, 101])
    expect(batch.stats).toMatchObject({ items: 601, visibleItems: 601, glyphs: 1203 })
    expect(await batch.remove(0)).toBe(true)
    expect(await batch.remove(0)).toBe(false)
    await expect(batch.setText(0, 'A')).rejects.toThrow('removed')
    expect(readLabels(host)).toEqual([...texts.slice(1), 'DDD'])
    batch.dispose()
    expect(parent.childElementCount).toBe(0)
  })

  it('starts a group with the 251st label, once, also when adding it fails', async () => {
    const batch = await TextBatch.create(
      makeRenderer(),
      Array.from({ length: 249 }, () => ({ text: 'AB' })),
    )
    const host = document.querySelector('[data-ultra-text-host]')!
    await batch.add({ text: 'B' })
    expect(host.childElementCount).toBe(250)
    for (let i = 0; i < 2; i++) {
      mocks.snapshot.mockImplementationOnce(() => {
        throw new Error('no layout')
      })
      await expect(batch.add({ text: 'C' })).rejects.toThrow('no layout')
    }
    expect(await batch.add({ text: 'D' })).toBe(250)
    expect(host.childElementCount).toBe(251)
    expect(host.lastElementChild!.firstElementChild!.childElementCount).toBe(1)
    expect(readLabels(host).slice(248)).toEqual(['AB', 'B', 'D'])
    batch.dispose()
  })

  it('puts the old text back when the first edit after a rest fails', async () => {
    vi.useFakeTimers()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }, { text: 'CD' }])
    try {
      await quiet()
      const host = document.querySelector('[data-ultra-text-host]')!
      mocks.snapshot.mockImplementationOnce(() => {
        throw new Error('no layout')
      })
      await expect(batch.setText(1, 'DD')).rejects.toThrow('no layout')
      expect(readLabels(host)).toEqual(['AB', 'CD'])
      expect(batch.stats.glyphs).toBe(4)
    } finally {
      vi.useRealTimers()
      batch.dispose()
    }
  })

  it('leaves no timer behind when the first onChange fails', async () => {
    vi.useFakeTimers()
    try {
      const onChange = () => {
        throw new Error('no')
      }
      const created = TextBatch.create(makeRenderer(), [{ text: 'AB' }], { onChange })
      await expect(created).rejects.toThrow('no')
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it.each([
    ['an edit', (batch: TextBatch) => batch.setText(0, 'BA')],
    ['turning on motion', (batch: TextBatch) => batch.setMotion({ mode: 'slide-up' })],
  ])('rests again three seconds after %s', async (_, change) => {
    vi.useFakeTimers()
    try {
      const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }])
      await quiet()
      expect(vi.getTimerCount()).toBe(0)
      await change(batch)
      await vi.advanceTimersByTimeAsync(2900)
      expect(vi.getTimerCount()).toBe(1)
      await quiet()
      expect(vi.getTimerCount()).toBe(0)
      batch.dispose()
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps ordinary DOM measurement by default and validates the layout mode', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: '12' }], {
      extraGlyphs: tabular.extraGlyphs,
    })
    await batch.setText(0, '34')
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    batch.dispose()
    await expect(
      TextBatch.create(makeRenderer(), [], { layout: 'fixed' as 'tabular' }),
    ).rejects.toThrow('layout')
  })

  it('changes tabular glyphs together with no new captures and keeps placement and notification order', async () => {
    const ctx = digitMetrics()
    const atlas = makeAtlas(Array.from(tabular.extraGlyphs))
    atlas.glyphs.set('face\u00009', { ...makeSlot('9'), u0: 0.5 })
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: '01' }, { text: '34' }], {
      ...tabular,
      onChange,
    })
    onChange.mockClear()
    mocks.snapshot.mockClear()
    const old = batch.mesh.geometry
    const group = batch.setTexts([
      [0, '00'],
      [1, '09'],
      [0, '91'],
    ])
    batch.setPosition(0, 7, 8, 9)
    await group
    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect(ctx.font).toContain('16px')
    expect(ctx.measureText).toHaveBeenCalledWith('89')
    expect(batch.mesh.geometry).toBe(old)
    const uv = old.getAttribute('sdfUvRect')
    const half = 32768 / 65535 // Normalized Uint16 UVs.
    expect([0, 1, 2, 3].map((i) => uv.getX(i))).toEqual([half, 0, 0, half])
    expect(transformAt(batch, 0).slice(0, 3)).toEqual([7, 8, 9])
    expect(onChange).toHaveBeenCalledExactlyOnceWith(batch, 'setText')
    ctx.measureText.mockClear()
    await batch.setText(0, '19')
    expect(ctx.measureText).not.toHaveBeenCalled()
    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect([uv.getX(0), uv.getX(1)]).toEqual([0, half])
    batch.dispose()
  })

  it('shares digit coverage within an edit group and checks it again on the next edit', async () => {
    digitMetrics()
    const atlas = makeAtlas(Array.from(tabular.extraGlyphs))
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const batch = await TextBatch.create(makeRenderer(), [{ text: '1' }, { text: '2' }], tabular)
    const has = vi.spyOn(atlas.glyphs, 'has')
    mocks.snapshot.mockClear()
    await batch.setTexts([
      [0, '3'],
      [1, '4'],
    ])
    expect(has).toHaveBeenCalledTimes(10)
    expect(mocks.snapshot).not.toHaveBeenCalled()
    atlas.glyphs.delete('face\u00009')
    await batch.setText(1, '5')
    expect(mocks.snapshot).toHaveBeenCalledTimes(1)
    batch.dispose()
  })

  it('reuses anchored digit cells without drift and recaptures a mutated tuple once', async () => {
    digitMetrics()
    const anchor: [number, number] = [0.25, 0.5]
    const batch = await TextBatch.create(
      makeRenderer(),
      [
        { text: '1', anchor: 'top-right' },
        { text: '2', anchor },
      ],
      tabular,
    )
    const rects = () => Array.from(batch.mesh.geometry.getAttribute('sdfRect').array)
    const initial = rects()
    mocks.snapshot.mockClear()
    for (const text of ['3', '4', '5']) {
      await batch.setTexts([
        [0, text],
        [1, text],
      ])
      expect(rects()).toEqual(initial)
    }
    expect(mocks.snapshot).not.toHaveBeenCalled()
    anchor[0] = 1
    await batch.setText(1, '6')
    await batch.setText(1, '7')
    expect(mocks.snapshot).toHaveBeenCalledTimes(1)
    expect(rects()).toEqual([-10, -18, -5, -10, -10, -8, -5, 0])
    batch.dispose()
  })

  it('restores deferred digits before fallback, including mixed groups, failure and additions', async () => {
    digitMetrics()
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: '12' }, { text: '34' }], {
      ...tabular,
      onChange,
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    onChange.mockImplementationOnce(() => {
      throw Error('consumer')
    })
    await expect(batch.setText(0, '56')).rejects.toThrow('consumer')
    await batch.setText(1, '78')
    mocks.snapshot.mockClear().mockImplementationOnce(() => {
      expect(host.textContent).toBe('56123')
      throw Error('failed')
    })
    await expect(batch.setText(1, '123')).rejects.toThrow('failed')
    expect(host.textContent).toBe('5678')
    mocks.snapshot.mockClear()
    await batch.setTexts([
      [0, '11'],
      [1, 'A'],
    ])
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    expect(host.textContent).toBe('11A')
    await batch.setText(0, '33')
    mocks.snapshot.mockImplementationOnce((el) => {
      expect(host.textContent).toBe('33A44')
      return makeSnapshot(el.textContent)
    })
    await batch.add({ text: '44' })
    await batch.setText(2, '66')
    await batch.remove(2)
    await batch.setText(1, '')
    expect(host.textContent).toBe('33')
    batch.dispose()
  })

  it('empties a label that is empty already as the first edit of a page', async () => {
    vi.resetModules()
    const { TextBatch: Fresh } = await import('../src/dom/TextBatch.js')
    const batch = await Fresh.create(makeRenderer(), [{ text: 'A' }, { text: '' }])
    await batch.setText(1, '')
    await batch.setText(1, 'B')
    expect(batch.stats.glyphs).toBe(2)
    batch.dispose()
  })

  it.each(['1', '09'])(
    'falls back for a proportional digit or kerned pair (%s)',
    async (sample) => {
      digitMetrics((text) => text.length * 10 - (text === sample ? 1 : 0))
      const batch = await TextBatch.create(makeRenderer(), [{ text: '88' }], tabular)
      await batch.setText(0, '09')
      expect(mocks.snapshot).toHaveBeenCalledTimes(2)
      batch.dispose()
    },
  )

  it('probes each layout size once across distinct snapshots sharing an atlas font', async () => {
    const ctx = digitMetrics()
    mocks.snapshot.mockImplementation((el) => {
      const raw = makeSnapshot(el.textContent)
      const size = parseFloat(el.style.fontSize)
      return {
        ...raw,
        glyphs: raw.glyphs.map((glyph) => ({ ...glyph, fontSize: size })),
        requests: raw.requests.map((r) => ({
          ...r,
          font: { ...font, size, canvasFont: '96px sans-serif' },
        })),
      }
    })
    const batch = await TextBatch.create(
      makeRenderer(),
      [{ text: '11' }, { text: '12' }, { text: '13', css: { fontSize: 20 } }],
      { ...tabular, css: { fontFamily: 'sans-serif', fontSize: 16 } },
    )
    expect(ctx.font).toContain('20px')
    expect(ctx.measureText.mock.calls.filter(([text]) => text === '88')).toHaveLength(2)
    mocks.snapshot.mockClear()
    await batch.setTexts([
      [0, '55'],
      [1, '44'],
      [2, '33'],
    ])
    expect(mocks.snapshot).not.toHaveBeenCalled()
    batch.dispose()
  })

  it('recaptures when a loaded font is replaced and retries validation for the new face', async () => {
    const ctx = digitMetrics()
    const face = { status: 'unloaded' }
    const fonts = Object.assign(new Set([face]), { status: 'loaded', ready: Promise.resolve() })
    Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })
    const batch = await TextBatch.create(makeRenderer(), [{ text: '10' }], tabular)
    await batch.setText(0, '20')
    expect(mocks.snapshot).toHaveBeenCalledTimes(1)
    fonts.clear()
    const replacement = { status: 'unloaded' }
    fonts.add(replacement)
    ctx.measureText.mockClear()
    await batch.setText(0, '30')
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    expect(ctx.measureText).toHaveBeenCalledWith('89')
    await batch.setText(0, '40')
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    replacement.status = 'loaded'
    await batch.setText(0, '50')
    expect(mocks.snapshot).toHaveBeenCalledTimes(3)
    batch.dispose()
  })

  it('recaptures after in-place font descriptor changes without a new loading cycle', async () => {
    digitMetrics()
    const face = { status: 'loaded', weight: '400', sizeAdjust: '100%', unicodeRange: 'U+0-FF' }
    const fonts = Object.assign(new Set([face]), { status: 'loaded', ready: Promise.resolve() })
    Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })
    const batch = await TextBatch.create(makeRenderer(), [{ text: '10' }], tabular)
    mocks.snapshot.mockClear()
    await batch.setText(0, '20')
    expect(mocks.snapshot).not.toHaveBeenCalled()
    face.weight = '700'
    await batch.setText(0, '30')
    face.sizeAdjust = '90%'
    await batch.setText(0, '40')
    face.unicodeRange = 'U+30-39'
    await batch.setText(0, '50')
    expect(mocks.snapshot).toHaveBeenCalledTimes(3)
    batch.dispose()
  })

  it('remeasures fixed-size counters when CSS changes the content box, wrapping or display', async () => {
    digitMetrics()
    const rules = document.body.appendChild(document.createElement('style'))
    rules.textContent = [
      '.inset .counter { box-sizing: border-box; }',
      '.wrapped .counter { word-break: break-all; }',
      '.centered .counter { display: flex; justify-content: center; }',
    ].join('\n')
    const batch = await TextBatch.create(makeRenderer(), [{ text: '12345' }], {
      ...tabular,
      cssClass: 'counter',
      css: 'font:16px sans-serif; width:38px; height:48px; padding:5px',
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    mocks.snapshot.mockClear()
    await batch.setText(0, '12346')
    expect(mocks.snapshot).not.toHaveBeenCalled()
    host.classList.add('inset')
    await batch.setText(0, '12347')
    host.classList.add('wrapped')
    await batch.setText(0, '12348')
    host.classList.add('centered')
    await batch.setText(0, '12349')
    await batch.setText(0, '12350')
    expect(mocks.snapshot).toHaveBeenCalledTimes(4)
    batch.dispose()
  })

  it.each(['scale: 1.25', 'rotate: 90deg', 'translate: 5px'])(
    'remeasures counters with an independent CSS transform (%s)',
    async (declaration) => {
      digitMetrics()
      const batch = await TextBatch.create(makeRenderer(), [{ text: '10' }], tabular)
      const el = document.querySelector<HTMLElement>('[data-ultra-text-host] > div')!
      mocks.snapshot.mockClear()
      await batch.setText(0, '20')
      el.style.cssText += ';' + declaration
      await batch.setText(0, '30')
      await batch.setText(0, '40')
      expect(mocks.snapshot).toHaveBeenCalledTimes(2)
      batch.dispose()
    },
  )

  it('uses ordinary capture if the browser cannot probe the font', async () => {
    const ctx = digitMetrics()
    ctx.measureText.mockImplementationOnce(() => {
      throw Error('unsupported font')
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text: '88' }], tabular)
    await batch.setText(0, '55')
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    batch.dispose()
  })

  it('measures the complete group if a style, fonts or glyph coverage changes', async () => {
    digitMetrics()
    const partial = await TextBatch.create(makeRenderer(), [{ text: '12' }], { layout: 'tabular' })
    await partial.setText(0, '21')
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    partial.dispose()
    const batch = await TextBatch.create(makeRenderer(), [{ text: '01' }, { text: '12' }], tabular)
    const host = document.querySelector('[data-ultra-text-host]')!
    const el = host.children[1] as HTMLElement
    mocks.snapshot.mockClear()
    el.style.color = 'red'
    await batch.setTexts([
      [0, '66'],
      [1, '55'],
    ])
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    await batch.setText(1, '99')
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    el.style.letterSpacing = '1px'
    await batch.setText(1, '11')
    expect(mocks.snapshot).toHaveBeenCalledTimes(3)
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: Object.assign(new Set(), { status: 'loaded', ready: Promise.resolve() }),
    })
    await batch.setText(0, '22')
    expect(mocks.snapshot).toHaveBeenCalledTimes(4)
    batch.dispose()
  })

  it('reuses colour classifications only when repacking the same fonts', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }])
    const atlas = (await mocks.buildAtlas.mock.results[0]!.value) as SdfAtlas
    await batch.setText(0, 'Ω')
    expect(mocks.rasterize.mock.calls.at(-1)![2]?.previousAtlas).toBe(atlas)
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: Object.assign(new Set(), { status: 'loaded', ready: Promise.resolve() }),
    })
    await batch.setText(0, 'Ж')
    expect(mocks.rasterize.mock.calls.at(-1)![2]?.previousAtlas).toBeUndefined()
    Object.defineProperty(document, 'fonts', { configurable: true, value: undefined })
    await batch.setText(0, 'Я')
    expect(mocks.rasterize.mock.calls.at(-1)![2]?.previousAtlas).toBeUndefined()
    batch.dispose()
  })

  it('starts GPU preparation before capture, respecting CPU and cold Windows auto choices', async () => {
    const prepare = vi.spyOn(gpuLoader, 'prepareGpuAtlas').mockImplementation(() => undefined)
    const renderer = makeRenderer()
    const entries = [{ text: 'A' }]
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    Object.assign(renderer.backend, {
      device: { adapterInfo: { vendor: 'nvidia', architecture: 'blackwell' } },
    })
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'auto' })).dispose()
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'cpu', quality: 'high' })).dispose()
    expect(prepare).not.toHaveBeenCalled()

    mocks.snapshot.mockClear()
    const pending = TextBatch.create(renderer, entries, { quality: 'high', padding: 10 })
    expect(prepare).toHaveBeenCalledOnce()
    expect(prepare).toHaveBeenCalledWith(
      renderer,
      10,
      true,
      expect.any(AbortSignal),
      expect.any(Number),
    )
    expect(mocks.snapshot).not.toHaveBeenCalled()
    ;(await pending).dispose()
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'gpu' })).dispose()
    expect(prepare).toHaveBeenCalledTimes(2)
    Object.assign(renderer, { initialized: false })
    ;(await TextBatch.create(renderer, entries, { atlasMode: 'gpu' })).dispose()
    expect(prepare).toHaveBeenCalledTimes(2)
  })

  it('adopts staged geometry only after its GPU atlas validates', async () => {
    const pack = vi.spyOn(glyphGeometry, 'createBatchedGlyphGeometry')
    const candidate = { ...makeAtlas(), mode: 'gpu' as const }
    const onChange = vi.fn()
    mocks.buildAtlas.mockImplementationOnce((_renderer, _raster, _options, hook) => {
      hook?.stage(candidate)
      expect(pack).toHaveBeenCalledOnce()
      expect(onChange).not.toHaveBeenCalled()
      return Promise.resolve(candidate)
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }], { onChange })
    expect(pack).toHaveBeenCalledOnce()
    expect(pack).toHaveReturnedWith(expect.objectContaining({ geometry: batch.mesh.geometry }))
    expect(onChange).toHaveBeenCalledOnce()
    batch.dispose()
  })

  it('releases staged geometry on rollback and repacks against the fallback atlas', async () => {
    const pack = vi.spyOn(glyphGeometry, 'createBatchedGlyphGeometry')
    const dispose = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
    const fallback = makeAtlas(['A'])
    mocks.buildAtlas.mockImplementationOnce((_renderer, _raster, _options, hook) => {
      hook?.stage({ ...makeAtlas(), mode: 'gpu' })
      hook?.rollback()
      expect(dispose).toHaveBeenCalledOnce()
      return Promise.resolve(fallback)
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }])
    expect(pack).toHaveBeenCalledTimes(2)
    expect(batch.mesh.geometry.instanceCount).toBe(1)
    expect(batch.atlasTexture).toBe(fallback.texture)
    batch.dispose()
  })

  it('cleans up both staged geometry and the returned atlas when creation aborts', async () => {
    const controller = new AbortController()
    const dispose = vi.spyOn(InstancedBufferGeometry.prototype, 'dispose')
    const candidate = { ...makeAtlas(), mode: 'gpu' as const }
    mocks.buildAtlas.mockImplementationOnce((_renderer, _raster, _options, hook) => {
      hook?.stage(candidate)
      controller.abort(new Error('cancel validation'))
      return Promise.resolve(candidate)
    })
    await expect(
      TextBatch.create(makeRenderer(), [{ text: 'A' }], { signal: controller.signal }),
    ).rejects.toThrow('cancel validation')
    expect(candidate.dispose).toHaveBeenCalledOnce()
    expect(dispose).toHaveBeenCalledOnce()
    expect(document.querySelector('[data-ultra-text-host]')).toBeNull()
  })

  it('builds a single-draw-call Group with clipped DOM host, literal text, and static motion defaults', async () => {
    const renderer = makeRenderer()
    const onChange = vi.fn()
    const batch = await TextBatch.create(
      renderer,
      [
        { text: '<b>AB</b>', position: [10, 20, 30] },
        { text: 'CD', position: [-5, 5, 0], css: { color: '#ff0000' }, cssClass: 'accent' },
      ],
      {
        css: { fontSize: 14, color: '#222222' },
        cssClass: 'label',
        onChange,
      },
    )
    expect(batch).toBeInstanceOf(Group)
    expect(batch.count).toBe(2)
    expect(batch.stats.items).toBe(2)
    expect(batch.stats.visibleItems).toBe(2)
    expect(batch.stats.draws).toBe(1)
    expect(batch.stats.glyphs).toBe(11)
    expect(batch.mesh).toBeInstanceOf(Mesh)
    expect(batch.mesh.castShadow).toBe(false)
    expect(batch.mesh.frustumCulled).toBe(false)
    expect(batch.mesh.material.animated).toBe(false)
    expect(onChange).toHaveBeenCalledWith(batch, 'init')

    const host = document.body.querySelector<HTMLElement>('[data-ultra-text-host]')!
    expect(host).not.toBeNull()
    expect(host.style.clipPath).toBe('inset(100%)')
    expect(host.style.getPropertyValue('-webkit-text-size-adjust')).toBe('none')
    expect(host.style.getPropertyValue('text-size-adjust')).toBe('none')
    expect(host.style.getPropertyPriority('text-size-adjust')).toBe('important')
    const blocks = host.querySelectorAll('[data-text-block]')
    expect(blocks).toHaveLength(2)
    expect(blocks[0]!.textContent).toBe('<b>AB</b>')
    expect(blocks[0]!.children).toHaveLength(0)
    expect(blocks[0]!.classList.contains('label')).toBe(true)
    expect(blocks[1]!.classList.contains('label')).toBe(true)
    expect(blocks[1]!.classList.contains('accent')).toBe(true)
    expect((blocks[1] as HTMLElement).style.color).toBe('rgb(255, 0, 0)')

    expect(transformAt(batch, 0)).toEqual([10, 20, 30, 1, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([-5, 5, 0, 1, 0, 0, 0, 1])

    batch.dispose()
    batch.dispose()
    expect(host.isConnected).toBe(false)
    expect(batch.atlasTexture).toBeNull()
    expect(batch.stats.items).toBe(0)
  })

  it('applies per-item and default anchor offsets around (0, 0)', async () => {
    const renderer = makeRenderer()
    const batch = await TextBatch.create(
      renderer,
      [
        { text: 'A', position: [0, 0, 0] }, // default 'center' on 10x20 -> dx=-5, dy=-10
        { text: 'B', position: [0, 0, 0], anchor: 'bottom-left' }, // dx=0, dy=0
        { text: 'C', position: [0, 0, 0], anchor: 'top-right' }, // dx=-10, dy=-20
        { text: 'D', position: [0, 0, 0], anchor: [0.25, 0.5] }, // dx=-2.5, dy=-10
      ],
      { anchor: 'center' },
    )
    const rects = batch.mesh.geometry.getAttribute('sdfRect').array as Float32Array
    // Glyph slot is plane [0, 0, 10, 16] at scale 16/32 = 0.5 -> glyph box [0..5, 0..8],
    // snapshot originX=0, lineBottom=2 -> unanchored rect [0, 2, 5, 10].
    expect(Array.from(rects.subarray(0, 4))).toEqual([-5, -8, 0, 0])
    expect(Array.from(rects.subarray(4, 8))).toEqual([0, 2, 5, 10])
    expect(Array.from(rects.subarray(8, 12))).toEqual([-10, -18, -5, -10])
    expect(Array.from(rects.subarray(12, 16))).toEqual([-2.5, -8, 2.5, 0])
    batch.dispose()
  })

  it('performs zero DOM reads on setPosition, setPlacement, setPositions, setVisible, and refitBounds', async () => {
    const renderer = makeRenderer()
    const batch = await TextBatch.create(renderer, [
      { text: 'AA', position: [0, 0, 0] },
      { text: 'BB', position: [10, 0, 0], scale: 2 },
      { text: 'CC', position: [20, 0, 0], visible: false, scale: 3 },
    ])

    expect(batch.stats.visibleItems).toBe(2)
    expect(transformAt(batch, 2)).toEqual([20, 0, 0, 0, 0, 0, 0, 1])

    mocks.snapshot.mockClear()
    const rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect')

    batch.setPosition(0, 100, 200, 300)
    expect(transformAt(batch, 0)).toEqual([100, 200, 300, 1, 0, 0, 0, 1])

    // Moving a hidden item updates its position while keeping GPU scale 0.
    batch.setPosition(2, 50, 60, 70)
    expect(transformAt(batch, 2)).toEqual([50, 60, 70, 0, 0, 0, 0, 1])

    // Showing restores stored scale (3).
    batch.setVisible(2, true)
    expect(transformAt(batch, 2)).toEqual([50, 60, 70, 3, 0, 0, 0, 1])
    expect(batch.stats.visibleItems).toBe(3)

    // Hiding sets GPU scale to 0 without losing stored scale (2).
    batch.setVisible(1, false)
    expect(transformAt(batch, 1)).toEqual([10, 0, 0, 0, 0, 0, 0, 1])
    expect(batch.stats.visibleItems).toBe(2)

    // Bulk positions preserve hidden items at scale 0 and custom scales.
    batch.setPositions(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]))
    expect(transformAt(batch, 0)).toEqual([1, 2, 3, 1, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([4, 5, 6, 0, 0, 0, 0, 1])
    expect(transformAt(batch, 2)).toEqual([7, 8, 9, 3, 0, 0, 0, 1])

    batch.setVisible(1, true)
    expect(transformAt(batch, 1)).toEqual([4, 5, 6, 2, 0, 0, 0, 1])

    batch.setPlacement(0, { position: [9, 8, 7], scale: 1.5, quaternion: [0, 0, 0, 2] })
    expect(transformAt(batch, 0)).toEqual([9, 8, 7, 1.5, 0, 0, 0, 1])
    batch.refitBounds()

    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect(rectSpy).not.toHaveBeenCalled()
    batch.dispose()
  })

  it('updates text via setText using lazy appendGlyphs or full rebuild while preserving transforms', async () => {
    const renderer = makeRenderer()
    const onChange = vi.fn()
    const batch = await TextBatch.create(
      renderer,
      [
        { text: 'AB', position: [10, 20, 30], scale: 2 },
        { text: 'CD', position: [40, 50, 60], visible: false },
      ],
      { onChange },
    )
    const initialAtlas = batch.atlasTexture
    const initialMaterial = batch.mesh.material

    // 1. Seen glyphs: zero atlas build or append calls, only 1 snapshot call.
    mocks.snapshot.mockClear()
    await batch.setText(0, 'BA')
    expect(mocks.snapshot).toHaveBeenCalledTimes(1)
    expect(mocks.appendGlyphs).not.toHaveBeenCalled()
    expect(mocks.buildAtlas).toHaveBeenCalledTimes(1)
    expect(batch.atlasTexture).toBe(initialAtlas)
    expect(batch.mesh.material).toBe(initialMaterial)
    expect(transformAt(batch, 0)).toEqual([10, 20, 30, 2, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([40, 50, 60, 0, 0, 0, 0, 1])
    expect(onChange).toHaveBeenLastCalledWith(batch, 'setText')

    // 2. Unseen glyph patched via lazy appendGlyphs keeps the same texture and material.
    mocks.appendGlyphs.mockImplementationOnce((_r, _d, atlas, reqs) => {
      const nextGlyphs = new Map(atlas.glyphs)
      for (const req of reqs) nextGlyphs.set(req.key, makeSlot(req.character))
      return Promise.resolve({ ...atlas, glyphs: nextGlyphs })
    })
    await batch.setText(0, 'AΩ')
    expect(mocks.appendGlyphs).toHaveBeenCalledTimes(1)
    expect(mocks.buildAtlas).toHaveBeenCalledTimes(1)
    expect(batch.atlasTexture).toBe(initialAtlas)
    expect(batch.mesh.material).toBe(initialMaterial)

    // 3. Overflow / null from appendGlyphs triggers full atlas rebuild + old disposal.
    const oldDispose = vi.spyOn(initialMaterial, 'dispose')
    mocks.appendGlyphs.mockResolvedValueOnce(null)
    await batch.setText(0, 'AΨ')
    expect(mocks.buildAtlas).toHaveBeenCalledTimes(2)
    expect(batch.atlasTexture).not.toBe(initialAtlas)
    expect(batch.mesh.material).not.toBe(initialMaterial)
    expect(oldDispose).toHaveBeenCalledOnce()
    expect(transformAt(batch, 0)).toEqual([10, 20, 30, 2, 0, 0, 0, 1])
    expect(transformAt(batch, 1)).toEqual([40, 50, 60, 0, 0, 0, 0, 1])

    batch.dispose()
  })

  it.each(['setText', 'add'] as const)(
    'retains placements changed by a replacement fill during %s',
    async (method) => {
      const fill = vi.fn(() => vec4(1))
      const batch = await TextBatch.create(
        makeRenderer(),
        [{ text: 'A' }, { text: '', scale: 2 }],
        {
          motion: method === 'add' ? { mode: 'slide-up' } : false,
          fill,
        },
      )
      const original = batch.mesh.material
      fill.mockImplementationOnce(() => {
        batch.setPosition(0, 9, 7, 2)
        batch.setPosition(1, 42, 5, 0)
        return vec4(1)
      })
      if (method === 'add') await batch.add({ text: 'BBB', position: [3, 4, 5] })
      else await batch.setText(1, 'BBB')

      expect(batch.mesh.material).not.toBe(original)
      expect(transformAt(batch, 0)).toEqual([9, 7, 2, 1, 0, 0, 0, 1])
      expect(transformAt(batch, 1)).toEqual([42, 5, 0, 2, 0, 0, 0, 1])
      if (method === 'add') {
        expect(transformAt(batch, 2).slice(0, 3)).toEqual([3, 4, 5])
        expect(batch.mesh.material.maxSequence.value).toBe(2)
      }
      batch.dispose()
    },
  )

  it('batches DOM writes, keeps the last edit per index, and snapshots caller input', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      onChange,
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    const edits: [number, string][] = [
      [1, 'Ω'],
      [0, 'BB'],
      [1, 'AA'],
    ]
    mocks.snapshot.mockClear().mockImplementation((el) => {
      expect(host.textContent).toBe('BBAA')
      return makeSnapshot(el.textContent)
    })
    onChange.mockClear()
    const pending = batch.setTexts(edits)
    edits[1]![1] = 'wrong'
    edits.length = 0
    expect(await pending).toBe(batch)
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    expect(mocks.appendGlyphs).not.toHaveBeenCalled()
    expect(batch.stats.glyphs).toBe(4)
    expect(onChange).toHaveBeenCalledExactlyOnceWith(batch, 'setText')
    await batch.setTexts([])
    expect(onChange).toHaveBeenCalledOnce()
    batch.dispose()
    await expect(batch.setTexts([])).rejects.toThrow('disposed')
  })

  it('recaptures unchanged labels without rewriting their text nodes', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      onChange,
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    const write = vi.spyOn(CharacterData.prototype, 'data', 'set')
    mocks.snapshot.mockClear()
    onChange.mockClear()
    await batch.setTexts([
      [0, 'B'],
      [1, 'A'],
      [0, 'A'],
    ])
    expect(host.textContent).toBe('AA')
    expect(write).toHaveBeenCalledOnce()
    expect(mocks.snapshot).toHaveBeenCalledTimes(2)
    expect(onChange).toHaveBeenCalledExactlyOnceWith(batch, 'setText')
    batch.dispose()
  })

  it('validates the queued batch before writing and restores every item on capture failure', async () => {
    const batch = await TextBatch.create(makeRenderer(), [
      { text: 'A' },
      { text: 'B' },
      { text: 'C' },
    ])
    const host = document.querySelector('[data-ultra-text-host]')!
    const removal = batch.remove(2)
    const invalid = batch.setTexts([
      [0, 'wrong'],
      [2, 'removed'],
    ])
    await removal
    await expect(invalid).rejects.toThrow('removed')
    await expect(
      batch.setTexts([
        [1, 'wrong'],
        [1.2, 'bad'],
      ]),
    ).rejects.toThrow(RangeError)
    expect(host.textContent).toBe('AB')
    const original = batch.mesh.geometry
    mocks.snapshot
      .mockImplementationOnce(() => makeSnapshot('B'))
      .mockImplementationOnce(() => {
        throw Error('read failed')
      })
    await expect(
      batch.setTexts([
        [0, 'B'],
        [1, 'A'],
      ]),
    ).rejects.toThrow('read failed')
    expect(host.textContent).toBe('AB')
    expect(batch.mesh.geometry).toBe(original)
    await batch.setTexts([
      [0, ''],
      [1, 'A'],
    ])
    expect(batch.stats.glyphs).toBe(1)
    batch.dispose()
  })

  it('grows the atlas in edit order, publishing only after all replacements are ready', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      onChange,
    })
    const prev = batch.atlasTexture
    const tmp = makeAtlas(['C', 'B'])
    const started = deferred<undefined>()
    const last = deferred<SdfAtlas>()
    mocks.buildAtlas.mockResolvedValueOnce(tmp).mockImplementationOnce(() => {
      started.resolve(undefined)
      return last.promise
    })
    const pending = batch.setTexts([
      [0, 'discarded'],
      [1, 'D'],
      [0, 'CC'],
    ])
    await started.promise
    const keys = mocks.rasterize.mock.calls.map(([, reqs]) => reqs.map((r) => r.character))
    expect(keys).toEqual([
      ['A', 'B'],
      ['C', 'B'],
      ['C', 'D'],
    ])
    expect(batch.atlasTexture).toBe(prev)
    expect(onChange).toHaveBeenCalledOnce()
    batch.setMotion({ mode: 'slide-up' })
    expect(batch.mesh.geometry.instanceCount).toBe(2)
    batch.setPosition(1, 4, 5, 6)
    last.resolve(makeAtlas(['C', 'D']))
    await pending
    expect(tmp.dispose.mock.calls).toHaveLength(1)
    expect(batch.mesh.geometry.instanceCount).toBe(3)
    expect(transformAt(batch, 1).slice(0, 3)).toEqual([4, 5, 6])
    expect(onChange).toHaveBeenCalledTimes(2)
    batch.dispose()
  })

  it('releases provisional atlases and keeps the old batch when the last edit fails', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }])
    const prev = batch.atlasTexture
    const tmp = makeAtlas(['C', 'B'])
    mocks.buildAtlas.mockResolvedValueOnce(tmp).mockRejectedValueOnce(Error('overflow'))
    await expect(
      batch.setTexts([
        [0, 'C'],
        [1, 'D'],
      ]),
    ).rejects.toThrow('overflow')
    expect(tmp.dispose.mock.calls).toHaveLength(1)
    expect(batch.atlasTexture).toBe(prev)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('AB')
    await batch.setText(0, 'B')
    expect(batch.atlasTexture).toBe(prev)
    batch.dispose()
  })

  it.each(['setText', 'setTexts', 'add'] as const)(
    'notifies %s subscribers before disposal queued during capture',
    async (method) => {
      const events: [string, number][] = []
      const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }], {
        onChange: (current, reason) => events.push([reason, current.stats.glyphs]),
      })
      mocks.snapshot.mockImplementationOnce((el) => {
        queueMicrotask(() => batch.dispose())
        return makeSnapshot(el.textContent)
      })
      if (method === 'add') await batch.add({ text: 'A' })
      else if (method === 'setText') await batch.setText(0, 'BA')
      else await batch.setTexts([[0, 'B']])
      expect(events).toEqual([
        ['init', 2],
        method === 'add' ? ['add', 3] : ['setText', method === 'setText' ? 2 : 1],
      ])
      expect(batch.atlasTexture).toBeNull()
    },
  )

  it('leaves the published replacement intact if onChange throws', async () => {
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }], { onChange })
    const next = makeAtlas(['B'])
    mocks.buildAtlas.mockResolvedValueOnce(next)
    onChange.mockImplementationOnce(() => {
      throw Error('consumer')
    })
    await expect(batch.setTexts([[0, 'BB']])).rejects.toThrow('consumer')
    expect(batch.atlasTexture).toBe(next.texture)
    expect(batch.stats.glyphs).toBe(2)
    expect(next.dispose.mock.calls).toHaveLength(0)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('BB')
    batch.dispose()
    expect(next.dispose.mock.calls).toHaveLength(1)
  })

  it('aborts a group waiting on fonts without swapping live content', async () => {
    const controller = new AbortController()
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }], {
      signal: controller.signal,
    })
    const previous = batch.mesh.geometry
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: { ready: deferred<undefined>().promise },
    })
    const pending = batch.setTexts([
      [0, 'B'],
      [1, 'A'],
    ])
    await Promise.resolve()
    controller.abort()
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    expect(batch.mesh.geometry).toBe(previous)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('AB')
    batch.dispose()
  })

  it('retains compatible buffers, preserving pending edits and moving only changed glyphs', async () => {
    const atlas = makeAtlas()
    atlas.glyphs.set('face\u0000B', { ...makeSlot('B'), u0: 0.5, planeX0: 2 })
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const batch = await TextBatch.create(
      makeRenderer(),
      Array.from({ length: 100 }, () => ({ text: 'A' })),
    )
    const geometry = batch.mesh.geometry
    const disposed = vi.spyOn(geometry, 'dispose')
    const transforms = geometry.getAttribute('sdfGroupTransforms')
    const rects = geometry.getAttribute('sdfRect') as StorageBufferAttribute
    const uv = geometry.getAttribute('sdfUvRect') as StorageBufferAttribute
    const before = rects.array.slice()
    batch.setPosition(15, 1, 2, 3)
    await batch.setTexts([
      [99, 'B'],
      [0, 'B'],
    ])
    await batch.setText(98, 'B')
    expect(batch.mesh.geometry).toBe(geometry)
    expect(geometry.getAttribute('sdfGroupTransforms')).toBe(transforms)
    expect(transformAt(batch, 15).slice(0, 3)).toEqual([1, 2, 3])
    expect(rects.array[0]).toBe(before[0]! + 1)
    expect(rects.array.slice(4, 98 * 4)).toEqual(before.slice(4, 98 * 4))
    expect(rects.array[99 * 4]).toBe(before[99 * 4]! + 1)
    for (const attr of [rects, uv]) {
      expect(attr.updateRanges).toEqual(
        expect.arrayContaining([
          { start: 392, count: 8 },
          { start: 0, count: 4 },
        ]),
      )
    }
    expect(disposed).not.toHaveBeenCalled()
    await batch.setTexts([
      [0, 'AA'],
      [99, 'A'],
    ])
    expect(batch.mesh.geometry).not.toBe(geometry)
    expect(disposed).toHaveBeenCalledOnce()
    expect(batch.stats.glyphs).toBe(101)
    batch.dispose()
  })

  it('falls back before touching the geometry when a packed attribute is missing', async () => {
    const atlas = makeAtlas()
    atlas.glyphs.set('face\u0000B', { ...makeSlot('B'), planeX0: 2 })
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }])
    const old = batch.mesh.geometry
    const rects = old.getAttribute('sdfRect').array.slice()
    old.deleteAttribute('sdfColor')
    await batch.setText(0, 'B')
    expect(batch.mesh.geometry).not.toBe(old)
    expect(old.getAttribute('sdfRect').array).toEqual(rects)
    expect(batch.mesh.geometry.hasAttribute('sdfColor')).toBe(true)
    batch.dispose()
  })

  it('keeps a published replacement alive when an old geometry disposal listener throws', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }])
    const next = makeAtlas(['B'])
    mocks.buildAtlas.mockResolvedValueOnce(next)
    batch.mesh.geometry.addEventListener('dispose', () => {
      throw Error('listener')
    })
    await expect(batch.setText(0, 'BB')).rejects.toThrow('listener')
    expect(batch.atlasTexture).toBe(next.texture)
    expect(next.dispose.mock.calls).toHaveLength(0)
    expect(batch.stats.glyphs).toBe(2)
    expect(document.querySelector('[data-ultra-text-host]')!.textContent).toBe('BB')
    batch.dispose()
    expect(next.dispose.mock.calls).toHaveLength(1)
  })

  it('preflights every label before a changed depth forces a full rebuild', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }, { text: 'B' }])
    const original = batch.mesh.geometry
    const oldRects = original.getAttribute('sdfRect').array.slice()
    mocks.snapshot.mockImplementation((el) => {
      const s = makeSnapshot(el.textContent)
      return {
        ...s,
        glyphs: s.glyphs.map((g) => ({
          ...g,
          originX: g.originX + 1,
          z: el.textContent === 'A' ? 2 : 1,
        })),
      }
    })
    await batch.setTexts([
      [0, 'B'],
      [1, 'A'],
    ])
    expect(batch.mesh.geometry).not.toBe(original)
    expect(original.getAttribute('sdfRect').array).toEqual(oldRects)
    expect(batch.mesh.geometry.hasAttribute('sdfMeta')).toBe(true)
    batch.dispose()
  })

  it('supports add(), remove(), concurrent setText(), empty batches, extraGlyphs, and renderBundle', async () => {
    const renderer = makeRenderer()
    const empty = await TextBatch.create(renderer, [], { extraGlyphs: '012', renderBundle: true })
    expect(empty.count).toBe(0)
    expect(empty.stats.draws).toBe(0)
    expect(empty.mesh.visible).toBe(false)
    expect(empty.children[0]).toBeInstanceOf(BundleGroup)

    const idx0 = await empty.add({ text: '01', position: [1, 2, 3] })
    const idx1 = await empty.add({ text: '2', position: [4, 5, 6] })
    expect(idx0).toBe(0)
    expect(idx1).toBe(1)
    expect(empty.count).toBe(2)
    expect(empty.stats.draws).toBe(1)
    expect(empty.mesh.visible).toBe(true)

    await Promise.all([empty.setText(0, '10'), empty.setText(1, '02')])
    const host = document.body.querySelector('[data-ultra-text-host]')!
    expect(host.children[0]!.textContent).toBe('10')
    expect(host.children[1]!.textContent).toBe('02')

    expect(await empty.remove(0)).toBe(true)
    expect(await empty.remove(0)).toBe(false)
    expect(await empty.remove(99)).toBe(false)
    expect(empty.count).toBe(1)
    expect(transformAt(empty, 1)).toEqual([4, 5, 6, 1, 0, 0, 0, 1])

    empty.dispose()
  })

  it('serializes item CSS once per insertion and rejects invalid styles before mounting', async () => {
    const renderer = makeRenderer()
    const badItem = { text: 'B', css: { fontSize: Number.NaN } }
    await expect(TextBatch.create(renderer, [{ text: 'A' }, badItem])).rejects.toThrow('finite')
    expect(document.body.children).toHaveLength(0)
    const fontSize = vi.fn(() => 18)
    const item = {
      text: 'AB',
      css: {
        get fontSize() {
          return fontSize()
        },
      },
    }
    const batch = await TextBatch.create(renderer, [{ text: 'A' }, item], {
      css: { color: 'red', fontSize: 14 },
    })
    const host = document.querySelector('[data-ultra-text-host]')!
    expect(fontSize).toHaveBeenCalledOnce()
    expect((host.children[0] as HTMLElement).style.fontSize).toBe('14px')
    expect((host.children[1] as HTMLElement).style.fontSize).toBe('18px')
    await expect(batch.add(badItem)).rejects.toThrow('finite')
    expect(host.children).toHaveLength(2)
    await batch.add(item)
    expect(fontSize).toHaveBeenCalledTimes(2)
    expect((host.children[2] as HTMLElement).style.color).toBe('red')
    batch.dispose()
  })

  it('rejects invalid input and cleans up on abort or disposal', async () => {
    const renderer = makeRenderer()
    const detached = document.createElement('div')
    await expect(TextBatch.create(renderer, [], { parent: detached })).rejects.toThrow(
      'parent must be connected',
    )
    await expect(TextBatch.create(renderer, [], { pixelsPerUnit: 0 })).rejects.toThrow(RangeError)
    await expect(TextBatch.create(renderer, [], { anchor: [Number.NaN, 0] })).rejects.toThrow(
      RangeError,
    )
    expect(document.body.children).toHaveLength(0)

    const controller = new AbortController()
    controller.abort(new Error('cancelled'))
    await expect(
      TextBatch.create(renderer, [{ text: 'A' }], { signal: controller.signal }),
    ).rejects.toThrow('cancelled')
    expect(document.body.children).toHaveLength(0)

    const batch = await TextBatch.create(renderer, [{ text: 'A' }])
    batch.dispose()
    expect(() => batch.setPosition(0, 1, 2, 3)).toThrow('disposed')
    expect(() => batch.setVisible(0, false)).toThrow('disposed')
    await expect(batch.setText(0, 'B')).rejects.toThrow('disposed')
    await expect(batch.add({ text: 'C' })).rejects.toThrow('disposed')
    await expect(batch.remove(0)).rejects.toThrow('disposed')
  })

  it('compiles billboard and sizeAttenuation: false WGSL shaders across Perspective and Orthographic cameras', async () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    vi.spyOn(renderer, 'getPixelRatio').mockReturnValue(2)

    const batch = await TextBatch.create(
      renderer,
      [{ text: 'AB', position: [10, 20, 30], quaternion: [0, 0, 0.3826834, 0.9238795] }],
      { billboard: true, sizeAttenuation: false },
    )
    const geometry = batch.mesh.geometry

    const compileShader = (
      opts: { billboard?: boolean | 'y'; sizeAttenuation?: boolean; castShadow?: boolean },
      options: { ortho?: boolean; shadowPass?: boolean } = {},
    ) => {
      const mat = new SdfTextMaterial({
        atlas: batch.atlasTexture!,
        atlasWidth: 64,
        atlasHeight: 64,
        pxRange: 8,
        motion: false,
        ...opts,
      })
      let target: Material = mat
      if (options.shadowPass) {
        const nodes = (
          renderer as unknown as {
            _getShadowNodes(m: Material): { colorNode: Material; positionNode: Material }
          }
        )._getShadowNodes(mat)
        const pass = new MeshBasicNodeMaterial()
        ;(pass as { isShadowPassMaterial?: boolean }).isShadowPassMaterial = true
        pass.colorNode = nodes.colorNode as never
        pass.positionNode = nodes.positionNode as never
        target = pass
      }
      const mesh = new Mesh(geometry, target)
      const scene = new Scene()
      scene.add(mesh)
      const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera | PerspectiveCamera
        material: Material
        context: { material: Material }
        build(): void
        vertexShader: string
        fragmentShader: string
        updateNodes: {
          updateType?: string
          isUniformNode?: boolean
          value?: unknown
          update?(frame: unknown): void
        }[]
      }
      builder.scene = scene
      builder.camera = options.ortho
        ? new OrthographicCamera(-400, 400, 300, -300, 0.1, 1000)
        : new PerspectiveCamera(35, 1.6, 1, 10000)
      builder.material = target
      builder.context.material = target
      builder.build()
      return { mat, target, builder, mesh, scene }
    }

    const keys = new Set<string>()
    for (const opts of [
      { billboard: false as const, sizeAttenuation: true },
      { billboard: true as const, sizeAttenuation: true },
      { billboard: 'y' as const, sizeAttenuation: true },
      { billboard: false as const, sizeAttenuation: false },
      { billboard: true as const, sizeAttenuation: false },
      { billboard: 'y' as const, sizeAttenuation: false },
    ]) {
      for (const ortho of [false, true]) {
        const { mat, builder, mesh } = compileShader(opts, { ortho })
        expect(redeclared(builder.vertexShader)).toEqual([])
        expect(redeclared(builder.fragmentShader)).toEqual([])
        if (opts.billboard || !opts.sizeAttenuation) {
          expect(builder.vertexShader).toContain('sdfGroupTransforms')
        }
        if (!opts.sizeAttenuation) {
          for (const node of builder.updateNodes) {
            if (node.updateType === 'object' && node.isUniformNode) {
              node.update?.({
                object: mesh,
                camera: builder.camera,
                scene: builder.scene,
                renderer,
              })
            }
          }
          const dprNode = builder.updateNodes.find(
            (n) => n.updateType === 'object' && n.isUniformNode && n.value === 2,
          )
          expect(dprNode).toBeDefined()
        }
        if (!ortho) keys.add(mat.customProgramCacheKey())
        mat.dispose()
      }
    }
    expect(keys.size).toBe(6)

    // Shadow passes with billboard: true/'y' + sizeAttenuation: false compile cleanly without errors.
    for (const shadowOpts of [
      { billboard: true as const, castShadow: true },
      { billboard: 'y' as const, castShadow: true },
      { billboard: true as const, sizeAttenuation: false, castShadow: true },
    ]) {
      const shadowRes = compileShader(shadowOpts, { shadowPass: true })
      expect(redeclared(shadowRes.builder.vertexShader)).toEqual([])
      expect(redeclared(shadowRes.builder.fragmentShader)).toEqual([])
      shadowRes.mat.dispose()
      shadowRes.target.dispose()
    }

    batch.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  })

  it('deduplicates tabular style reads per class/style group and falls back on non-shareable CSS, fontVariantPosition, or animations', async () => {
    digitMetrics()
    const origGetCS = window.getComputedStyle.bind(window)
    const removedStyles = [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]
    for (const s of removedStyles) s.remove()
    const benignStyle = document.head.appendChild(document.createElement('style'))
    benignStyle.textContent = '.tag { font: 16px sans-serif; color: #111; }'
    let gcsCalls = 0
    window.getComputedStyle = function (el: Element, pseudo?: string | null) {
      gcsCalls++
      return origGetCS(el, pseudo)
    }
    let badStyle: HTMLStyleElement | null = null
    try {
      const batch = await TextBatch.create(
        makeRenderer(),
        [{ text: '10' }, { text: '20' }, { text: '30' }, { text: '40' }, { text: '50' }],
        tabular,
      )
      gcsCalls = 0
      await batch.setTexts([
        [0, '11'],
        [1, '22'],
        [2, '33'],
        [3, '44'],
        [4, '55'],
      ])
      expect(gcsCalls).toBe(1)

      badStyle = document.head.appendChild(document.createElement('style'))
      badStyle.textContent = '[data-ultra-text-host] div:nth-child(99) { opacity: 0.9; }'
      gcsCalls = 0
      await batch.setTexts([
        [0, '12'],
        [1, '23'],
        [2, '34'],
        [3, '45'],
        [4, '56'],
      ])
      expect(gcsCalls).toBe(5)
      badStyle.remove()
      badStyle = null

      const origGetAnimations = (document as { getAnimations?: () => Animation[] }).getAnimations
      Object.defineProperty(document, 'getAnimations', {
        configurable: true,
        value: () => [{} as Animation],
      })
      try {
        gcsCalls = 0
        await batch.setTexts([
          [0, '13'],
          [1, '24'],
          [2, '35'],
          [3, '46'],
          [4, '57'],
        ])
        expect(gcsCalls).toBe(5)
      } finally {
        if (origGetAnimations) {
          Object.defineProperty(document, 'getAnimations', {
            configurable: true,
            value: origGetAnimations,
          })
        } else {
          Reflect.deleteProperty(document, 'getAnimations')
        }
      }

      const host = document.querySelector('[data-ultra-text-host]')!
      const child2 = host.children[2] as HTMLElement
      benignStyle.textContent = ''
      child2.className = 'tag'
      await batch.setTexts([[2, '35']]) // Group 'tag' recaptured once without changing computed styles.
      gcsCalls = 0
      await batch.setTexts([
        [0, '14'],
        [1, '25'],
        [2, '36'],
        [3, '47'],
        [4, '58'],
      ])
      expect(gcsCalls).toBe(2)

      mocks.snapshot.mockClear()
      child2.style.fontVariantPosition = 'sub'
      await batch.setText(2, '39')
      expect(mocks.snapshot).toHaveBeenCalledTimes(1)
      batch.dispose()
    } finally {
      window.getComputedStyle = origGetCS
      benignStyle.remove()
      badStyle?.remove()
      for (const s of removedStyles) document.head.appendChild(s)
    }
  })

  it('materializes lazy tabular snapshots across add, remove, motion changes, and atlas repack', async () => {
    digitMetrics()
    const atlas = makeAtlas(Array.from('0123456789'))
    for (let d = 0; d < 10; d++) {
      atlas.glyphs.set(`face\u0000${d}`, { ...makeSlot(`${d}`), u0: d / 10 })
    }
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const batch = await TextBatch.create(
      makeRenderer(),
      [{ text: '12' }, { text: '34' }, { text: '56' }],
      tabular,
    )
    const uvX = (glyphIndex: number) =>
      Math.round(batch.mesh.geometry.getAttribute('sdfUvRect').getX(glyphIndex) * 10)

    mocks.snapshot.mockClear()
    await batch.setTexts([
      [0, '98'],
      [1, '76'],
    ])
    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect([uvX(0), uvX(1), uvX(2), uvX(3)]).toEqual([9, 8, 7, 6])

    await batch.add({ text: '11' })
    expect([uvX(0), uvX(1), uvX(2), uvX(3), uvX(4), uvX(5), uvX(6), uvX(7)]).toEqual([
      9, 8, 7, 6, 5, 6, 1, 1,
    ])

    await batch.setText(2, '43')
    await batch.remove(3)
    expect([uvX(0), uvX(1), uvX(2), uvX(3), uvX(4), uvX(5)]).toEqual([9, 8, 7, 6, 4, 3])

    await batch.setText(1, '21')
    batch.setMotion({ mode: 'slide-up' })
    expect([uvX(0), uvX(1), uvX(2), uvX(3), uvX(4), uvX(5)]).toEqual([9, 8, 2, 1, 4, 3])

    batch.setMotion({ mode: 'none' })
    await batch.setText(0, '05')
    const repackedAtlas = makeAtlas(Array.from('0123456789Ω'))
    for (let d = 0; d < 10; d++) {
      repackedAtlas.glyphs.set(`face\u0000${d}`, { ...makeSlot(`${d}`), u0: d / 10 })
    }
    mocks.buildAtlas.mockResolvedValueOnce(repackedAtlas)
    await batch.setText(2, 'Ω')
    expect([uvX(0), uvX(1), uvX(2), uvX(3), uvX(4)]).toEqual([0, 5, 2, 1, 0])
    batch.dispose()
  })

  it.each([
    ['a batch created still', undefined],
    ['a batch created moving', { mode: 'offset', strength: 4 } as const],
  ])('takes motion again when new letters came while it was off, in %s', async (_name, motion) => {
    const batch = await TextBatch.create(
      makeRenderer(),
      [{ text: 'A' }, { text: 'B' }],
      motion ? { motion } : {},
    )
    if (!motion) batch.setMotion({ mode: 'offset', strength: 4 })
    batch.setMotion({ mode: 'none' })

    const repacked = makeAtlas(['A', 'B', 'C'])
    mocks.buildAtlas.mockResolvedValueOnce(repacked)
    await batch.setText(0, 'C')
    expect(batch.atlasTexture).toBe(repacked.texture)
    // The new material is a still one, and the batch treats it so: edits patch in place again.
    const still = batch.mesh.geometry
    await batch.setText(1, 'A')
    expect(batch.mesh.geometry).toBe(still)

    batch.setMotion({ strength: 6 })
    batch.setMotion({ mode: 'slide-up' })
    let { material } = batch.mesh
    expect(material.animated).toBe(true)
    expect(material.motionMode.value).toBe(4)
    expect(material.motionStrength.value).toBe(6)
    expect(batch.mesh.geometry.hasAttribute('sdfClip')).toBe(true)

    // Letters that come while it moves keep it moving, and it can still change.
    mocks.buildAtlas.mockResolvedValueOnce(makeAtlas(['A', 'B', 'C', 'D']))
    await batch.setText(1, 'D')
    batch.setMotion({ mode: 'scale' })
    material = batch.mesh.material
    expect(material.animated).toBe(true)
    expect(material.motionMode.value).toBe(2)
    batch.dispose()
  })

  it('patches only changed digit attributes without touching sdfColor and recovers after onChange throw', async () => {
    digitMetrics()
    const atlas = makeAtlas(Array.from('0123456789'))
    for (let d = 0; d < 10; d++) {
      atlas.glyphs.set(`face\u0000${d}`, { ...makeSlot(`${d}`), u0: d / 10 })
    }
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    const onChange = vi.fn()
    const batch = await TextBatch.create(makeRenderer(), [{ text: '12' }], {
      ...tabular,
      onChange,
    })
    const geom = batch.mesh.geometry
    const uvAttr = geom.getAttribute('sdfUvRect') as BufferAttribute
    const colorAttr = geom.getAttribute('sdfColor') as BufferAttribute
    uvAttr.clearUpdateRanges()
    colorAttr.clearUpdateRanges()
    const colorVersionBefore = colorAttr.version

    await batch.setText(0, '19')
    expect(uvAttr.updateRanges).toEqual([{ start: 4, count: 4 }])
    expect(colorAttr.updateRanges).toEqual([])
    expect(colorAttr.version).toBe(colorVersionBefore)

    onChange.mockImplementationOnce(() => {
      throw Error('listener')
    })
    await expect(batch.setText(0, '18')).rejects.toThrow('listener')
    await batch.setText(0, '28')
    expect(Math.round(uvAttr.getX(0) * 10)).toBe(2)
    expect(Math.round(uvAttr.getX(1) * 10)).toBe(8)
    batch.dispose()
  })

  it('uses CPU raster and skips provisional hook on cold Windows auto, while using GPU upload when forced', async () => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
    const renderer = makeRenderer()
    Object.assign(renderer.backend, {
      device: { adapterInfo: { vendor: 'nvidia', architecture: 'blackwell' } },
    })

    const autoBatch = await TextBatch.create(renderer, [{ text: 'AB' }], { atlasMode: 'auto' })
    expect(mocks.rasterize.mock.calls[0]![2]).toMatchObject({ gpuUpload: false })
    expect(mocks.buildAtlas.mock.calls[0]![3]).toBeUndefined()
    autoBatch.dispose()

    const gpuBatch = await TextBatch.create(renderer, [{ text: 'AB' }], { atlasMode: 'gpu' })
    expect(mocks.rasterize.mock.calls[1]![2]).toMatchObject({
      gpuUpload: true,
      deferColorBleed: true,
    })
    const gpuHook = mocks.buildAtlas.mock.calls[1]![3]
    expect(typeof gpuHook?.stage).toBe('function')
    expect(typeof gpuHook?.rollback).toBe('function')
    gpuBatch.dispose()
  })

  it('invalidates the tabular fast path when text-decoration: underline is added dynamically', async () => {
    digitMetrics()
    const batch = await TextBatch.create(makeRenderer(), [{ text: '10' }, { text: '20' }], tabular)
    const host = document.querySelector('[data-ultra-text-host]')!
    const el0 = host.children[0] as HTMLElement
    mocks.snapshot.mockClear()

    await batch.setText(0, '11')
    expect(mocks.snapshot).not.toHaveBeenCalled()

    el0.style.textDecorationLine = 'underline'
    el0.style.textDecoration = 'underline'
    await batch.setText(0, '12')
    expect(mocks.snapshot).toHaveBeenCalledTimes(1)
    batch.dispose()
  })

  it('reuses tabular prototypes on create for identical numeric rects, collects all digits without extraGlyphs, and falls back on mismatches', async () => {
    digitMetrics()
    const origGetCS = window.getComputedStyle.bind(window)
    const removedStyles = [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]
    for (const s of removedStyles) s.remove()
    window.getComputedStyle = function (el: Element, pseudo?: string | null) {
      return origGetCS(el, pseudo)
    }
    const rectSpy = vi
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(() => ({
        left: 0,
        top: 0,
        right: 50,
        bottom: 20,
        width: 50,
        height: 20,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      }))
    let nthStyle: HTMLStyleElement | null = null
    mocks.snapshot.mockImplementation((el) => {
      const text = el.textContent
      return { ...makeSnapshot(text, Math.max(text.length * 10, 10), 20), unclipped: true }
    })
    try {
      const batch = await TextBatch.create(
        makeRenderer(),
        [{ text: '10' }, { text: '23' }, { text: '45' }],
        { layout: 'tabular', css: 'font:16px sans-serif' },
      )
      expect(mocks.snapshot).toHaveBeenCalledTimes(1)
      const requestedChars = new Set(mocks.rasterize.mock.calls[0]![1].map((r) => r.character))
      expect(['0', '1', '2', '3', '4', '5'].every((d) => requestedChars.has(d))).toBe(true)
      expect(requestedChars.has('6')).toBe(false)
      batch.dispose()

      // When initial numeric items already cover 0..9, subsequent tabular edits stay allocation-free even without extraGlyphs.
      mocks.snapshot.mockClear()
      const fullDigits = await TextBatch.create(
        makeRenderer(),
        [{ text: '10' }, { text: '23' }, { text: '45' }, { text: '67' }, { text: '89' }],
        { layout: 'tabular', css: 'font:16px sans-serif' },
      )
      expect(mocks.snapshot).toHaveBeenCalledTimes(1)
      mocks.snapshot.mockClear()
      await fullDigits.setTexts([
        [0, '41'],
        [1, '02'],
        [2, '35'],
      ])
      expect(mocks.snapshot).not.toHaveBeenCalled()
      fullDigits.dispose()

      // Different length, different inline CSS, and different rect width/left all trigger fresh captures.
      rectSpy.mockImplementation(function (this: HTMLElement) {
        const t = this.textContent
        const l = t === '11' ? 4 : 0
        const w = t === '12' ? 60 : 50
        return {
          left: l,
          top: 0,
          right: l + w,
          bottom: 20,
          width: w,
          height: 20,
          x: l,
          y: 0,
          toJSON: () => ({}),
        }
      })
      mocks.snapshot.mockClear()
      const mixed = await TextBatch.create(
        makeRenderer(),
        [
          { text: '10' },
          { text: '11' }, // diff left -> fallback capture
          { text: '12' }, // diff width -> fallback capture
          { text: '123' }, // diff length -> fallback capture
          { text: '45', css: { color: 'red' } }, // diff style -> fallback capture
        ],
        { layout: 'tabular', css: 'font:16px sans-serif' },
      )
      expect(mocks.snapshot).toHaveBeenCalledTimes(5)
      mixed.dispose()

      // :nth-child rule disables prototype sharing across all siblings.
      nthStyle = document.head.appendChild(document.createElement('style'))
      nthStyle.textContent = '[data-ultra-text-host] div:nth-child(2) { color: red; }'
      rectSpy.mockReturnValue({
        left: 0,
        top: 0,
        right: 50,
        bottom: 20,
        width: 50,
        height: 20,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      })
      mocks.snapshot.mockClear()
      const guarded = await TextBatch.create(
        makeRenderer(),
        [{ text: '10' }, { text: '23' }, { text: '45' }],
        { layout: 'tabular', css: 'font:16px sans-serif' },
      )
      expect(mocks.snapshot).toHaveBeenCalledTimes(3)
      guarded.dispose()
    } finally {
      window.getComputedStyle = origGetCS
      nthStyle?.remove()
      for (const s of removedStyles) document.head.appendChild(s)
    }
  })

  it('mutates Text.data in place on fallback setTexts, clears empty text, and rolls back on failure', async () => {
    const batch = await TextBatch.create(makeRenderer(), [{ text: 'Hello' }, { text: 'World' }])
    const host = document.querySelector('[data-ultra-text-host]')!
    const el0 = host.children[0] as HTMLElement
    const el1 = host.children[1] as HTMLElement
    const node0 = el0.firstChild
    expect(node0).toBeInstanceOf(Text)

    await batch.setTexts([
      [0, 'Updated'],
      [1, ''],
    ])
    expect(el0.firstChild).toBe(node0)
    expect((node0 as Text).data).toBe('Updated')
    expect(el1.textContent).toBe('')

    mocks.snapshot.mockImplementationOnce(() => {
      throw Error('capture boom')
    })
    await expect(
      batch.setTexts([
        [0, 'Broken'],
        [1, 'Again'],
      ]),
    ).rejects.toThrow('capture boom')
    expect(el0.firstChild).toBe(node0)
    expect(el0.textContent).toBe('Updated')
    expect(el1.textContent).toBe('')
    batch.dispose()
  })

  it('falls back to full repack when appendAtlas fails to load and asks for it once', async () => {
    let loads = 0
    vi.doMock('../src/atlas/appendAtlas.js', () => {
      loads++
      throw new TypeError('Failed to fetch dynamically imported module')
    })
    try {
      const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }])
      await batch.setText(0, 'AΩ')
      expect(loads).toBe(1)
      expect(mocks.buildAtlas).toHaveBeenCalledTimes(2)

      await batch.setText(0, 'AΨ')
      expect(loads).toBe(1)
      expect(mocks.buildAtlas).toHaveBeenCalledTimes(3)
      expect(mocks.appendGlyphs).not.toHaveBeenCalled()
      batch.dispose()
    } finally {
      vi.doMock('../src/atlas/appendAtlas.js', () => ({ appendGlyphs: mocks.appendGlyphs }))
    }
  })

  it('removes external AbortSignal listeners on dispose and when onChange throws during init', async () => {
    const controller = new AbortController()
    const addSpy = vi.spyOn(controller.signal, 'addEventListener')
    const removeSpy = vi.spyOn(controller.signal, 'removeEventListener')

    const batch = await TextBatch.create(makeRenderer(), [{ text: 'A' }], {
      signal: controller.signal,
    })
    expect(addSpy.mock.calls.length).toBeGreaterThanOrEqual(2)

    batch.dispose()
    expect(removeSpy).toHaveBeenCalledTimes(addSpy.mock.calls.length)
    for (const [type, listener] of addSpy.mock.calls) {
      expect(removeSpy).toHaveBeenCalledWith(type, listener)
    }
    expect(() => controller.abort(new Error('late abort'))).not.toThrow()

    const queuedCtrl = new AbortController()
    const queuedBatch = await TextBatch.create(makeRenderer(), [{ text: 'A' }], {
      signal: queuedCtrl.signal,
    })
    queuedCtrl.abort(new Error('aborted live'))
    await expect(queuedBatch.setText(0, 'B')).rejects.toThrow('aborted live')
    queuedBatch.dispose()

    const failCtrl = new AbortController()
    const failAdd = vi.spyOn(failCtrl.signal, 'addEventListener')
    const failRemove = vi.spyOn(failCtrl.signal, 'removeEventListener')
    await expect(
      TextBatch.create(makeRenderer(), [{ text: 'A' }], {
        signal: failCtrl.signal,
        onChange: (_b, reason) => {
          if (reason === 'init') throw Error('init boom')
        },
      }),
    ).rejects.toThrow('init boom')
    expect(failRemove).toHaveBeenCalledTimes(failAdd.mock.calls.length)
    for (const [type, listener] of failAdd.mock.calls) {
      expect(failRemove).toHaveBeenCalledWith(type, listener)
    }
  })

  it('clones homogeneous elements accurately across empty strings, literal HTML, and per-item overrides', async () => {
    const cloneSpy = vi.spyOn(HTMLElement.prototype, 'cloneNode')
    const batch = await TextBatch.create(
      makeRenderer(),
      [
        { text: '' },
        { text: '<b>12</b>' },
        { text: 'Custom', css: { color: 'red' }, cssClass: 'extra' },
      ],
      { css: { fontSize: '18px' }, cssClass: 'base' },
    )
    const host = document.querySelector('[data-ultra-text-host]')!
    const [el0, el1, el2] = Array.from(host.children) as HTMLDivElement[]
    expect(cloneSpy).toHaveBeenCalled()
    expect(el0!.hasAttribute('data-text-block')).toBe(true)
    expect(el0!.className).toBe('base')
    expect(el0!.style.fontSize).toBe('18px')
    expect(el0!.textContent).toBe('')
    expect(el0!.firstChild).toBeNull()

    expect(el1!.className).toBe('base')
    expect(el1!.style.fontSize).toBe('18px')
    expect(el1!.textContent).toBe('<b>12</b>')
    expect(el1!.children.length).toBe(0)

    expect(el2!.className).toBe('base extra')
    expect(el2!.style.fontSize).toBe('18px')
    expect(el2!.style.color).toBe('red')
    expect(el2!.textContent).toBe('Custom')
    batch.dispose()
  })

  it('preserves tabularDigits across add() so subsequent edits materialize cleanly on remove()', async () => {
    digitMetrics()
    const atlas = makeAtlas(Array.from('0123456789'))
    for (let d = 0; d < 10; d++) {
      atlas.glyphs.set(`face\u0000${d}`, { ...makeSlot(`${d}`), u0: d / 10 })
    }
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    mocks.snapshot.mockImplementation((el) => {
      const text = el.textContent
      return { ...makeSnapshot(text, Math.max(text.length * 10, 10), 20), unclipped: true }
    })
    const batch = await TextBatch.create(makeRenderer(), [{ text: '10' }], tabular)
    const addedIdx = await batch.add({ text: '42', position: [5, 6, 0] })
    expect(addedIdx).toBe(1)

    mocks.snapshot.mockClear()
    await batch.setText(addedIdx, '97')
    expect(mocks.snapshot).not.toHaveBeenCalled()
    expect(transformAt(batch, addedIdx).slice(0, 3)).toEqual([5, 6, 0])

    // Materialize dirty tabular slots by removing item 0; item 1 must retain '97', not revert to '42'.
    await batch.remove(0)
    const uvAttr = batch.mesh.geometry.getAttribute('sdfUvRect') as BufferAttribute
    expect([Math.round(uvAttr.getX(0) * 10), Math.round(uvAttr.getX(1) * 10)]).toEqual([9, 7])
    batch.dispose()
  })

  it('skips awaiting document.fonts.ready when allFontsLoaded is true and awaits it when any face is loading', async () => {
    const atlas = makeAtlas(['A', 'B', 'C', 'D', 'E', 'F'])
    mocks.buildAtlas.mockResolvedValueOnce(atlas)
    mocks.snapshot.mockImplementation((el) => makeSnapshot(el.textContent))

    let faceStatus: FontFaceLoadStatus = 'loaded'
    let readyAwaited = 0
    const fakeReady = {
      then(onFulfilled?: () => void) {
        readyAwaited++
        return Promise.resolve().then(onFulfilled)
      },
    }
    const fakeFonts = {
      status: 'loaded' as FontFaceSetLoadStatus,
      ready: fakeReady,
      load() {
        return Promise.resolve([])
      },
      check() {
        return true
      },
      [Symbol.iterator]: function* () {
        yield { status: faceStatus }
      },
    }
    const prevFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
    Object.defineProperty(document, 'fonts', { configurable: true, value: fakeFonts })

    try {
      const batch = await TextBatch.create(makeRenderer(), [{ text: 'AB' }, { text: 'CD' }])
      await batch.setTexts([
        [0, 'EF'],
        [1, 'BA'],
      ])
      await batch.add({ text: 'DF' })
      expect(readyAwaited).toBe(0)

      faceStatus = 'loading'
      await batch.setTexts([
        [0, 'AC'],
        [1, 'BD'],
      ])
      expect(readyAwaited).toBe(1)

      await batch.add({ text: 'AE' })
      expect(readyAwaited).toBe(2)
      batch.dispose()
    } finally {
      if (prevFonts) Object.defineProperty(document, 'fonts', prevFonts)
      else Object.defineProperty(document, 'fonts', { configurable: true, value: undefined })
    }
  })

  it('falls back to ordinary capture cleanly if loading tabular helpers fails', async () => {
    vi.resetModules()
    vi.doMock('../src/dom/tabular.js', () => {
      throw new TypeError('Failed to fetch tabular module')
    })
    try {
      const { TextBatch: FreshTextBatch } = await import('../src/dom/TextBatch.js')
      const batch = await FreshTextBatch.create(
        makeRenderer(),
        [{ text: '10' }, { text: '20' }],
        tabular,
      )
      expect(batch.count).toBe(2)
      expect(mocks.snapshot).toHaveBeenCalledTimes(2)

      await batch.setTexts([
        [0, '30'],
        [1, '40'],
      ])
      expect(mocks.snapshot).toHaveBeenCalledTimes(4)
      batch.dispose()
    } finally {
      vi.doUnmock('../src/dom/tabular.js')
      vi.resetModules()
    }
  })
})

describe('TextBatch without storage buffers in vertex shaders (WebGPU compatibility mode)', () => {
  /** A renderer whose device lets a vertex shader read this many storage buffers. */
  function deviceRenderer(maxStorageBuffersInVertexStage?: number): WebGPURenderer {
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'init').mockResolvedValue(renderer)
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    Object.assign(renderer.backend, { device: { limits: { maxStorageBuffersInVertexStage } } })
    return renderer
  }

  /** A mesh's first draw as three does it: builds the shader, then runs the updates of an object. */
  function firstDraw(renderer: WebGPURenderer, mesh: Mesh) {
    const material = mesh.material as Material
    const scene = new Scene()
    const camera = new OrthographicCamera(-400, 400, 300, -300, 0.1, 1000)
    const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
      scene: Scene
      camera: OrthographicCamera
      material: Material
      context: { material: Material }
      build(): void
      getBindings(): {
        bindings: { isSampledTexture?: boolean; textureNode?: { value: Texture } }[]
      }[]
      updateNodes: { updateType?: string; update(frame: object): void }[]
      vertexShader: string
      fragmentShader: string
    }
    Object.assign(builder, { scene, camera, material })
    builder.context.material = material
    builder.build()
    /** Draws `object` with this shader and returns the texture its transforms come from. */
    const draw = (object: Mesh = mesh): DataTexture | undefined => {
      for (const node of builder.updateNodes) {
        if (node.updateType === 'object') {
          node.update({ renderer, object, material: object.material, camera, scene })
        }
      }
      return builder
        .getBindings()
        .flatMap((group) => group.bindings)
        .filter((binding) => binding.isSampledTexture)
        .map((binding) => binding.textureNode!.value)
        .find((texture) => texture instanceof DataTexture)
    }
    return { shader: builder.vertexShader, draw }
  }

  const texels = (map: DataTexture | undefined, label: number): number[] =>
    Array.from((map!.image.data as Float32Array).subarray(label * 8, label * 8 + 8))

  beforeEach(() => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
  })

  it.each([
    ['still text', {}],
    ['labels that face the camera', { billboard: true, sizeAttenuation: false }],
    ['text in motion', { motion: { mode: 'slide-up' } }],
  ] as const)('reads the transforms of %s from a texture that follows them', async (_, options) => {
    const renderer = deviceRenderer(0)
    const batch = await TextBatch.create(
      renderer,
      [
        { text: 'AB', position: [1, 2, 3] },
        { text: 'CD', scale: 2 },
      ],
      options,
    )
    const { shader, draw } = firstDraw(renderer, batch.mesh)
    expect(shader).not.toContain('var<storage')
    expect(shader).toContain('textureLoad')

    const map = draw()
    expect([map!.image.width, map!.image.height]).toEqual([4, 1])
    expect(texels(map, 0)).toEqual([1, 2, 3, 1, 0, 0, 0, 1])
    expect(texels(map, 1)).toEqual(transformAt(batch, 1))

    // It uploads what moved, once.
    const { version } = map!
    expect(draw()).toBe(map)
    expect(map!.version).toBe(version)
    batch.setPosition(1, 4, 5, 6)
    batch.setVisible(0, false)
    expect(draw()).toBe(map)
    expect(map!.version).toBe(version + 1)
    expect(texels(map, 0)).toEqual([1, 2, 3, 0, 0, 0, 0, 1])
    expect(texels(map, 1)).toEqual([4, 5, 6, 2, 0, 0, 0, 1])

    // An edit can need another geometry: its texture goes with it.
    const disposed = vi.fn()
    map!.addEventListener('dispose', disposed)
    await batch.add({ text: 'A', position: [7, 8, 9] })
    const grown = draw()
    expect(grown).not.toBe(map)
    expect(disposed).toHaveBeenCalledOnce()
    expect(texels(grown, 1)).toEqual([4, 5, 6, 2, 0, 0, 0, 1])
    expect(texels(grown, 2)).toEqual([7, 8, 9, 1, 0, 0, 0, 1])
    batch.dispose()
  })

  it('keeps reading the texture after motion starts on still text', async () => {
    const renderer = deviceRenderer(0)
    const batch = await TextBatch.create(renderer, [{ text: 'AB', position: [1, 2, 3] }])
    const still = batch.mesh.material
    batch.setMotion({ mode: 'slide-up' })
    expect(batch.mesh.material).not.toBe(still)
    const { shader, draw } = firstDraw(renderer, batch.mesh)
    expect(shader).not.toContain('var<storage')
    expect(texels(draw(), 0)).toEqual([1, 2, 3, 1, 0, 0, 0, 1])
    batch.dispose()
  })

  it('gives more than 1,024 labels further rows, and each batch its own texture', async () => {
    const renderer = deviceRenderer(0)
    const many = await TextBatch.create(
      renderer,
      Array.from({ length: 1500 }, (_, i) => ({ text: 'A', position: [i, 0, 0] as const })),
    )
    const one = await TextBatch.create(renderer, [{ text: 'B', position: [-5, 0, 0] }])
    const { draw } = firstDraw(renderer, many.mesh)
    const map = draw()!
    expect([map.image.width, map.image.height]).toEqual([2048, 2])
    expect(texels(map, 1400)).toEqual([1400, 0, 0, 1, 0, 0, 0, 1])
    // Batches of one style share a shader, so the texture has to be that of the mesh drawn.
    const other = draw(one.mesh)
    expect(texels(other, 0)).toEqual([-5, 0, 0, 1, 0, 0, 0, 1])
    expect(draw(many.mesh)).toBe(map)
    many.dispose()
    one.dispose()
  })

  it('leaves a renderer that cannot start to report that itself', async () => {
    const init = vi.fn(() => Promise.reject(new Error('no adapter')))
    const renderer = Object.assign(makeRenderer(), { initialized: false, init })
    const batch = await TextBatch.create(renderer, [{ text: 'AB' }], { atlasMode: 'cpu' })
    expect(init).toHaveBeenCalled()
    expect(batch.stats.glyphs).toBe(2)
    batch.dispose()
  })

  it.each([undefined, 8])('keeps the storage buffer of a full device (limit %s)', async (limit) => {
    const renderer = deviceRenderer(limit)
    const batch = await TextBatch.create(renderer, [{ text: 'AB', position: [1, 2, 3] }])
    const { shader, draw } = firstDraw(renderer, batch.mesh)
    expect(shader).toContain('var<storage')
    expect(shader).not.toContain('textureLoad')
    expect(draw()).toBeUndefined()
    batch.dispose()
  })
})
