import { Texture, type InstancedBufferAttribute, type WebGPURenderer } from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as AppendAtlasModule from '../src/atlas/appendAtlas.js'
import type * as BuildAtlasModule from '../src/atlas/buildAtlas.js'
import type * as RasterModule from '../src/atlas/rasterize.js'
import type * as SnapshotModule from '../src/dom/snapshot.js'
import { markUnclippedSnapshot } from '../src/dom/markup.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphLayout,
  GlyphRequest,
  GlyphSlot,
  SdfAtlas,
  TextAnchor,
} from '../src/types.js'

const batchMocks = vi.hoisted(() => ({
  snapCount: 0,
  rasterize: vi.fn<typeof RasterModule.rasterizeGlyphAtlas>(),
  buildAtlas: vi.fn<typeof BuildAtlasModule.buildSdfAtlas>(),
  appendGlyphs: vi.fn<typeof AppendAtlasModule.appendGlyphs>(),
}))

vi.mock('../src/dom/snapshot.js', async (importOriginal) => {
  const mod = await importOriginal<typeof SnapshotModule>()
  return {
    ...mod,
    // Keep collectDomSnapshot plain (no `.mock` property) so BatchFlatCapture stays enabled.
    collectDomSnapshot: (...args: Parameters<typeof SnapshotModule.collectDomSnapshot>) => {
      batchMocks.snapCount++
      return mod.collectDomSnapshot(...args)
    },
  }
})

vi.mock('../src/atlas/rasterize.js', async (importOriginal) => ({
  ...(await importOriginal<typeof RasterModule>()),
  rasterizeGlyphAtlas: batchMocks.rasterize,
}))

vi.mock('../src/atlas/buildAtlas.js', async (importOriginal) => ({
  ...(await importOriginal<typeof BuildAtlasModule>()),
  buildSdfAtlas: batchMocks.buildAtlas,
}))

vi.mock('../src/atlas/appendAtlas.js', () => ({
  appendGlyphs: batchMocks.appendGlyphs,
}))

import { TextBatch } from '../src/index.js'
import { restBatch } from '../src/dom/batchRest.js'
import { BatchFlatCapture } from '../src/dom/tabular.js'
import {
  hasDecorations,
  isDomSnapshot,
  isUnclippedSnapshot,
  resolveAnchorFactor,
  snapshotFlags,
  withImmutableCapture,
} from '../src/dom/markup.js'
import {
  cachedBlockTemplates,
  cachedFastGlyphs,
  cachedFastWords,
  cachedTextRuns,
  collectDomSnapshot,
} from '../src/dom/snapshot.js'
import { capturedRootStyles } from '../src/dom/tone.js'
import {
  createBatchedGlyphGeometry,
  patchFlatBatchedGlyphs,
  type FlatBatchGroupDesc,
  type FlatBatchPatchSlot,
} from '../src/text/glyphGeometry.js'

function domRect(left: number, top: number, width: number, height: number): DOMRect {
  return {
    x: left,
    y: top,
    left,
    top,
    width,
    height,
    right: left + width,
    bottom: top + height,
    toJSON: () => ({ left, top, width, height }),
  }
}

function applyTestAnchor(snapshot: DomLayoutSnapshot, anchor: TextAnchor): DomLayoutSnapshot {
  const [ax, ay] = resolveAnchorFactor(anchor)
  if (ax === 0 && ay === 0) return snapshot
  const dx = -snapshot.width * ax
  const dy = -snapshot.height * ay
  if (dx === 0 && dy === 0) return snapshot
  const shifted: DomLayoutSnapshot = {
    ...snapshot,
    glyphs: snapshot.glyphs.map((g) => ({
      ...g,
      originX: g.originX + dx,
      lineBottom: g.lineBottom + dy,
      clip: [g.clip[0] + dx, g.clip[1] + dy, g.clip[2] + dx, g.clip[3] + dy],
    })),
  }
  const flags = snapshotFlags.get(snapshot)
  if (flags !== undefined) snapshotFlags.set(shifted, flags)
  return shifted
}

function installNativeBatchEnv(options?: { readonly kernPair?: boolean; readonly dpr?: number }) {
  const originalFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
  const originalCanvas2D = Object.getOwnPropertyDescriptor(window, 'CanvasRenderingContext2D')
  const originalOffscreen = Object.getOwnPropertyDescriptor(window, 'OffscreenCanvas')
  const originalCreateRange = Object.getOwnPropertyDescriptor(document, 'createRange')
  const originalDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio')
  const origGetCS = window.getComputedStyle.bind(window)
  const removedStyles = [...document.head.querySelectorAll('style, link[rel="stylesheet"]')]
  for (const s of removedStyles) s.remove()

  const ctx = {
    canvas: { lang: '' },
    font: '',
    letterSpacing: '0px',
    measureText: (text: string) => ({
      width: Array.from(text).length * 10,
      actualBoundingBoxAscent: 8,
      actualBoundingBoxDescent: 2,
      fontBoundingBoxAscent: 8,
      fontBoundingBoxDescent: 2,
    }),
  }

  Object.defineProperty(window, 'CanvasRenderingContext2D', {
    configurable: true,
    value: function CanvasRenderingContext2D() {
      return undefined
    },
  })
  Object.defineProperty(window, 'OffscreenCanvas', {
    configurable: true,
    value: function () {
      return { getContext: () => ctx }
    }.bind(null),
  })
  Object.defineProperty(document, 'fonts', {
    configurable: true,
    get: () => ({
      status: 'loaded',
      size: 1,
      load: () => Promise.resolve([]),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }),
  })
  if (options?.dpr !== undefined) {
    Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: options.dpr })
  }
  const origCreateRange = document.createRange.bind(document)
  Object.defineProperty(document, 'createRange', {
    configurable: true,
    value: origCreateRange,
  })

  let gcsCalls = 0
  window.getComputedStyle = function (el: Element, pseudo?: string | null) {
    gcsCalls++
    return origGetCS(el, pseudo)
  }

  let boxWidth = 10
  let boxHeight = 20
  let forceLineBreakAt = -1
  let forceBadHeightAt = -1
  const rangeGetRect = function (this: Range): DOMRect {
    const node = this.startContainer
    if (!(node instanceof Text)) return domRect(0, 0, 0, 0)
    const idx = this.startOffset
    const baseTop = node.parentElement?.getBoundingClientRect().top ?? 0
    const top = forceLineBreakAt >= 0 && idx >= forceLineBreakAt ? baseTop + 24 : baseTop
    const height = forceBadHeightAt >= 0 && idx === forceBadHeightAt ? boxHeight + 4 : boxHeight
    const kernShift = options?.kernPair && idx === 1 ? 0.5 : 0
    return domRect(idx * boxWidth + kernShift, top, (this.endOffset - idx) * boxWidth, height)
  }
  const origRangeGetRect = Object.getOwnPropertyDescriptor(Range.prototype, 'getBoundingClientRect')
  Object.defineProperty(Range.prototype, 'getBoundingClientRect', {
    configurable: true,
    value: rangeGetRect,
  })

  return {
    get gcsCalls() {
      return gcsCalls
    },
    resetGcsCalls: () => {
      gcsCalls = 0
    },
    setBoxMetrics: (w: number, h: number) => {
      boxWidth = w
      boxHeight = h
    },
    setForceLineBreakAt: (idx: number) => {
      forceLineBreakAt = idx
    },
    setForceBadHeightAt: (idx: number) => {
      forceBadHeightAt = idx
    },
    restore: () => {
      window.getComputedStyle = origGetCS
      for (const s of removedStyles) document.head.appendChild(s)
      if (origRangeGetRect) {
        Object.defineProperty(Range.prototype, 'getBoundingClientRect', origRangeGetRect)
      }
      if (originalCreateRange) Object.defineProperty(document, 'createRange', originalCreateRange)
      else Reflect.deleteProperty(document, 'createRange')
      if (originalOffscreen) Object.defineProperty(window, 'OffscreenCanvas', originalOffscreen)
      else Reflect.deleteProperty(window, 'OffscreenCanvas')
      if (originalCanvas2D)
        Object.defineProperty(window, 'CanvasRenderingContext2D', originalCanvas2D)
      else Reflect.deleteProperty(window, 'CanvasRenderingContext2D')
      if (originalFonts) Object.defineProperty(document, 'fonts', originalFonts)
      else Reflect.deleteProperty(document, 'fonts')
      if (originalDpr) Object.defineProperty(window, 'devicePixelRatio', originalDpr)
      else Reflect.deleteProperty(window, 'devicePixelRatio')
    },
  }
}

function createBatchHost(
  texts: readonly string[],
  css = 'font: 16px TestFlat; line-height: 20px;',
) {
  const host = document.body.appendChild(document.createElement('div'))
  host.setAttribute('data-ultra-text-host', '')
  host.style.cssText = 'white-space: pre-wrap;'
  const items: HTMLDivElement[] = []
  for (let i = 0; i < texts.length; i++) {
    const el = document.createElement('div')
    el.setAttribute('data-text-block', '')
    el.style.cssText = `${css} display: block; white-space: pre-wrap;`
    el.textContent = texts[i]!
    host.append(el)
    const width = Math.max(texts[i]!.length * 10, 10)
    vi.spyOn(el, 'getBoundingClientRect').mockReturnValue(domRect(0, i * 24, width, 20))
    items.push(el)
  }
  return { host, items }
}

describe('BatchFlatCapture', () => {
  afterEach(() => {
    document.body.replaceChildren()
    vi.restoreAllMocks()
  })

  it('matches collectDomSnapshot bit-for-bit across ASCII items with spaces and anchors while skipping repeat getComputedStyle', () => {
    const env = installNativeBatchEnv({ dpr: 2 })
    const opts: DomSdfOptions = { includeRootBackground: false, bakeSize: 96, pixelsPerUnit: 1 }
    const { host, items } = createBatchHost(['AB CD', 'EF GH', 'IJ KL', 'MN OP'])
    const flat = new BatchFlatCapture()
    const fallback = (el: HTMLElement) =>
      withImmutableCapture(() => collectDomSnapshot(el, opts)) as DomLayoutSnapshot
    const fallbackSpy = vi.fn(fallback)
    const anchors: readonly TextAnchor[] = ['bottom-left', 'center', 'top-right', [0.25, 0.5]]

    try {
      flat.beginBatch(host, opts)
      env.resetGcsCalls()
      const fastResults = items.map((el, i) =>
        flat.capture(el, el.textContent, anchors[i]!, fallbackSpy, applyTestAnchor),
      )
      expect(fallbackSpy).toHaveBeenCalledTimes(1)
      expect(env.gcsCalls).toBe(1)

      for (let i = 1; i < items.length; i++) {
        const expected = applyTestAnchor(fallback(items[i]!), anchors[i]!)
        const actual = fastResults[i]!
        expect(actual.width).toBe(expected.width)
        expect(actual.height).toBe(expected.height)
        expect(actual.lineCount).toBe(expected.lineCount)
        expect(actual.blocks).toEqual(expected.blocks)
        expect(actual.requests).toEqual(expected.requests)
        expect(actual.atlasSignature).toBe(expected.atlasSignature)
        expect(actual.glyphs).toEqual(expected.glyphs)
        expect(isDomSnapshot(actual)).toBe(true)
        expect(isUnclippedSnapshot(actual)).toBe(true)
        expect(hasDecorations(actual)).toBe(false)
        expect(capturedRootStyles.get(actual.glyphs)?.[0]).toBe(items[i])
      }
      flat.endBatch()
      flat.endBatch()
    } finally {
      env.restore()
    }
  })

  it('reads the style of a label in a group with that of the labels in the host', () => {
    const env = installNativeBatchEnv()
    const opts: DomSdfOptions = { includeRootBackground: false, bakeSize: 96 }
    const { host, items } = createBatchHost(['AB', 'CD', 'EF', 'GH'])
    const box = host.appendChild(document.createElement('div'))
    box.appendChild(document.createElement('div')).append(items[2]!)
    // Another parent can change what a label inherits.
    host.appendChild(document.createElement('b')).append(items[3]!)
    const fallback = vi.fn(
      (el: HTMLElement) =>
        withImmutableCapture(() => collectDomSnapshot(el, opts)) as DomLayoutSnapshot,
    )
    try {
      const flat = new BatchFlatCapture()
      flat.beginBatch(host, opts)
      for (const el of items) flat.capture(el, el.textContent, 'center', fallback, applyTestAnchor)
      flat.endBatch()
      expect(fallback.mock.calls.map(([el]) => el.textContent)).toEqual(['AB', 'GH'])
    } finally {
      env.restore()
    }
  })

  it('stops packing a large batch as soon as it is used again', async () => {
    const glyphs = Array.from({ length: 5000 }, () => ({}))
    const make = () => ({ snapshot: { glyphs } as never, el: null, dirty: true })
    const slots = Array.from({ length: 5 }, make)
    const empty = {} as DomLayoutSnapshot
    let parts = 0
    await restBatch(slots, empty, () => ++parts < 3)
    expect(slots.map((slot) => slot.snapshot === empty)).toEqual([true, true, true, true, false])
  })

  it('packs captures into numbers that rebuild the same geometry and requests', async () => {
    const env = installNativeBatchEnv({ dpr: 2 })
    const opts: DomSdfOptions = { includeRootBackground: false, bakeSize: 96 }
    const { host, items } = createBatchHost(['AB BA', 'WRAP', 'Z', 'CC', 'EDIT'])
    const anchors: readonly TextAnchor[] = [
      'bottom-left',
      'bottom-left',
      'center',
      [0.3, 0.6],
      'center',
    ]
    try {
      const flat = new BatchFlatCapture()
      flat.beginBatch(host, opts)
      const captures = items.map((el, i) => {
        env.setForceLineBreakAt(i === 1 ? 2 : -1)
        return flat.capture(
          el,
          el.textContent,
          anchors[i]!,
          () => withImmutableCapture(() => collectDomSnapshot(el, opts)) as DomLayoutSnapshot,
          applyTestAnchor,
        )
      })
      flat.endBatch()
      // The third one is clipped, so it has to keep its objects.
      snapshotFlags.set(captures[2]!, 0)
      const slots = items.map((el, i) => ({ dirty: i === 4, el, snapshot: captures[i]! }))
      const empty = { ...captures[0]!, glyphs: [], requests: [] }
      // What a capture can keep for the nodes of a label.
      const caches = [cachedBlockTemplates, cachedFastGlyphs, cachedFastWords, cachedTextRuns]
      const node = (el: HTMLElement, i: number) => (i ? el.firstChild! : el) as never
      const kept = () => items.flatMap((el) => caches.filter((map, i) => map.has(node(el, i))))
      for (const el of items) caches.forEach((map, i) => map.set(node(el, i), {} as never))
      await restBatch(slots, empty, () => false)
      expect(slots.map((slot) => slot.snapshot)).toEqual(captures)
      expect(kept()).toHaveLength(20)
      await restBatch(slots, empty, () => true)
      expect(kept()).toHaveLength(0)
      expect(slots[2]!.snapshot).toBe(captures[2])
      // The patch of an edited label is all it needs.
      expect(slots[4]!.snapshot).toBe(empty)
      slots.pop()
      captures.pop()

      const packed = slots.map((slot) => slot.snapshot)
      const glyphs = new Map<string, GlyphSlot>()
      for (const { requests } of captures) {
        for (const { key, character } of requests) {
          const n = character.charCodeAt(0) / 128
          glyphs.set(key, {
            ...{ key, character, fontKey: 'f', u0: n, v0: 0, u1: 1, v1: n },
            ...{ planeX0: -n, planeY0: n, planeX1: 9, planeY1: 16 + n, descent: 1, advance: 10 },
          })
        }
      }
      const atlas = {
        width: 64,
        height: 64,
        pxRange: 8,
        bakeSize: 32,
        glyphs,
      } as unknown as SdfAtlas
      for (const i of [0, 1, 3]) {
        expect(packed[i], String(i)).not.toBe(captures[i])
        expect(packed[i]!.requests).toEqual(captures[i]!.requests)
      }
      for (const omit of [true, false]) {
        const build = (snapshots: readonly DomLayoutSnapshot[]) => {
          const { geometry, maxSequence } = createBatchedGlyphGeometry(
            snapshots,
            atlas,
            snapshots.map((_, i) => ({ position: [i, 0, 0] as const })),
            0,
            { omitUnclipped: omit, omitZeroMeta: omit },
          )
          const { attributes, instanceCount } = geometry
          const arrays = Object.entries(attributes).map(([k, a]) => [k, Array.from(a.array)])
          return { instanceCount, maxSequence, arrays, box: geometry.boundingBox }
        }
        expect(build(packed)).toEqual(build(captures))
      }

      // Read glyph objects are kept for the next rebuild, until the batch is quiet again.
      const read = packed[0]!.glyphs
      expect(packed[0]!.glyphs).toBe(read)
      await restBatch(slots, empty, () => true)
      expect(slots[0]!.snapshot).toBe(packed[0])
      expect(packed[0]!.glyphs).not.toBe(read)
      expect(packed[0]!.glyphs).toEqual(read)
    } finally {
      env.restore()
    }
  })

  it('falls back cleanly on line wraps, non-ASCII, kerning deltas, mismatched heights, spaces-only text, and disallowed options', () => {
    const env = installNativeBatchEnv({ kernPair: true })
    const opts: DomSdfOptions = { includeRootBackground: false, bakeSize: 96 }
    const { host, items } = createBatchHost(['A', 'WRAP', 'ÉLÈVE', 'AV', 'HGT', '   ', 'ABCD'])
    const flat = new BatchFlatCapture()
    const fallbackSpy = vi.fn(
      (el: HTMLElement) =>
        withImmutableCapture(() => collectDomSnapshot(el, opts)) as DomLayoutSnapshot,
    )

    try {
      // Disallowed options disable the fast capture session upfront.
      for (const badOpts of [
        { ...opts, pixelSnap: true },
        { ...opts, svg: true },
        { ...opts, layoutEngine: 'pretext' as const },
      ]) {
        flat.beginBatch(host, badOpts)
        flat.capture(items[0]!, 'A', 'center', fallbackSpy, applyTestAnchor)
        flat.endBatch()
      }
      expect(fallbackSpy).toHaveBeenCalledTimes(3)

      fallbackSpy.mockClear()
      flat.beginBatch(host, opts)
      // Item 0 initializes the flat batch group cleanly (kernPair only triggers when i === 1).
      flat.capture(items[0]!, 'A', 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      // A clean item without kernPair (length 1) uses the fast path without calling fallback.
      const cleanEl = items[6]!
      cleanEl.textContent = 'Z'
      vi.spyOn(cleanEl, 'getBoundingClientRect').mockReturnValue(domRect(0, 144, 10, 20))
      flat.capture(cleanEl, 'Z', 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      // 1. Multi-line wrap (dBottom !== firstBottom)
      env.setForceLineBreakAt(2)
      flat.capture(items[1]!, 'WRAP', 'center', fallbackSpy, applyTestAnchor)
      env.setForceLineBreakAt(-1)
      expect(fallbackSpy).toHaveBeenCalledTimes(2)

      // 2. Non-ASCII fallback
      flat.capture(items[2]!, 'ÉLÈVE', 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy).toHaveBeenCalledTimes(3)

      // 3. Kerning delta > 0.02
      flat.capture(items[3]!, 'AV', 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy).toHaveBeenCalledTimes(4)

      // 4. Mismatched glyph height
      env.setForceBadHeightAt(1)
      flat.capture(items[4]!, 'HGT', 'center', fallbackSpy, applyTestAnchor)
      env.setForceBadHeightAt(-1)
      expect(fallbackSpy).toHaveBeenCalledTimes(5)

      // 5. Spaces-only fallback
      flat.capture(items[5]!, '   ', 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy).toHaveBeenCalledTimes(6)

      flat.endBatch()
    } finally {
      env.restore()
    }
  })

  it('activates the zero-Range q64 LayoutUnit fast path for fractional widths and falls back cleanly on all boundary guards', () => {
    const env = installNativeBatchEnv({ dpr: 1.5 })
    const opts: DomSdfOptions = { includeRootBackground: false, bakeSize: 96, pixelsPerUnit: 1 }
    const texts = [
      '01234',
      '56789',
      '09876',
      '13579',
      'AV',
      'f1',
      'X1',
      '12 34',
      '24680',
      '11223',
      '99887',
    ]
    const css = 'font: 16px TestQ64; line-height: 12px;'
    const { host, items } = createBatchHost(texts, css)
    const flat = new BatchFlatCapture()
    const fallback = (el: HTMLElement) =>
      withImmutableCapture(() => collectDomSnapshot(el, opts)) as DomLayoutSnapshot
    const fallbackSpy = vi.fn(fallback)

    const charW = (ch: string): number => {
      if (ch === 'A' || ch === 'V') return 7.13
      if (ch === 'f') return 4.21
      if (ch === 'X') return 4.000001
      if (ch === ' ') return 3.5
      return 5.7199859619140625
    }
    const measureW = (text: string): number => {
      let total = 0
      for (const ch of text) total += charW(ch)
      if (text.includes('AV')) total -= 0.5
      return total
    }

    const q64Ctx = {
      canvas: { lang: '' },
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width: measureW(text),
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 8,
        fontBoundingBoxDescent: 2,
      }),
    }
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return { getContext: () => q64Ctx }
      }.bind(null),
    })

    const rectByEl = new Map<Element, DOMRect>()
    for (let i = 0; i < texts.length; i++) {
      const el = items[i]!
      const left = i === 10 ? 4 : 0
      const height = i === 8 ? 16 : 12
      const width = i === 9 ? 19 : Math.ceil(measureW(texts[i]!) * 64) / 64
      const rect = domRect(left, i * 20, width, height)
      rectByEl.set(el, rect)
      vi.spyOn(el, 'getBoundingClientRect').mockReturnValue(rect)
    }

    const rangeSpy = vi.fn(function q64RangeRect(this: Range): DOMRect {
      const node = this.startContainer
      if (!(node instanceof Text)) return domRect(0, 0, 0, 0)
      const parent = node.parentElement
      const rootRect = parent
        ? (rectByEl.get(parent) ?? parent.getBoundingClientRect())
        : domRect(0, 0, 0, 0)
      const txt = node.data
      let pen = 0
      for (let i = 0; i < this.startOffset; i++) {
        pen += charW(txt[i]!)
      }
      if (this.startOffset === 1 && txt.startsWith('AV')) pen -= 0.5
      let endPen = pen
      for (let i = this.startOffset; i < this.endOffset; i++) {
        endPen += charW(txt[i]!)
      }
      const left = Math.floor((rootRect.left + pen) * 64) / 64
      const right = Math.ceil((rootRect.left + endPen) * 64) / 64
      return domRect(left, rootRect.top - 1, right - left, 14)
    })
    Object.defineProperty(Range.prototype, 'getBoundingClientRect', {
      configurable: true,
      value: rangeSpy,
    })

    try {
      flat.beginBatch(host, opts)
      // Item 0 initializes the group via fallback and locks in Blink q64 fast path.
      flat.capture(items[0]!, texts[0]!, 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      // Items 1..3 run on the zero-Range q64 fast path (0 Range.getBoundingClientRect calls, 0 fallback calls).
      rangeSpy.mockClear()
      const fastAnchors: readonly TextAnchor[] = ['bottom-left', 'top-right', [0.25, 0.5]]
      const fastActuals = [1, 2, 3].map((idx, pos) =>
        flat.capture(items[idx]!, texts[idx]!, fastAnchors[pos]!, fallbackSpy, applyTestAnchor),
      )
      expect(rangeSpy).not.toHaveBeenCalled()
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      for (let pos = 0; pos < fastActuals.length; pos++) {
        const idx = pos + 1
        const expected = applyTestAnchor(fallback(items[idx]!), fastAnchors[pos]!)
        const actual = fastActuals[pos]!
        expect(actual.width).toBe(expected.width)
        expect(actual.height).toBe(expected.height)
        expect(actual.lineCount).toBe(expected.lineCount)
        expect(actual.blocks).toEqual(expected.blocks)
        expect(actual.requests).toEqual(expected.requests)
        expect(actual.atlasSignature).toBe(expected.atlasSignature)
        expect(actual.glyphs).toEqual(expected.glyphs)
      }

      // Kerning pair ('AV') falls back cleanly to fallbackSpy and preserves bit-for-bit parity.
      const beforeKernFallbacks = fallbackSpy.mock.calls.length
      const actualKern = flat.capture(items[4]!, texts[4]!, 'center', fallbackSpy, applyTestAnchor)
      expect(fallbackSpy.mock.calls.length).toBe(beforeKernFallbacks + 1)
      const expectedKern = applyTestAnchor(fallback(items[4]!), 'center')
      expect(actualKern.glyphs).toEqual(expectedKern.glyphs)
      expect(actualKern.blocks).toEqual(expectedKern.blocks)

      // Guarded fallbacks ('f1' ligature risk, 'X1' epsilon < 1e-3, '12 34' space, height/width/left mismatches)
      // reject q64, measure via Range, do not invoke fallbackSpy, and match collectDomSnapshot.
      const guardIndices = [5, 6, 7, 8, 9, 10] as const
      const expectedRangeCounts = [2, 2, 4, 5, 5, 5] as const
      for (let g = 0; g < guardIndices.length; g++) {
        const idx = guardIndices[g]!
        const fallbacksBefore = fallbackSpy.mock.calls.length
        rangeSpy.mockClear()
        const actual = flat.capture(
          items[idx]!,
          texts[idx]!,
          'center',
          fallbackSpy,
          applyTestAnchor,
        )
        expect(fallbackSpy).toHaveBeenCalledTimes(fallbacksBefore)
        expect(rangeSpy).toHaveBeenCalledTimes(expectedRangeCounts[g]!)

        const expected = applyTestAnchor(fallback(items[idx]!), 'center')
        expect(actual.width).toBe(expected.width)
        expect(actual.height).toBe(expected.height)
        expect(actual.blocks).toEqual(expected.blocks)
        expect(actual.requests).toEqual(expected.requests)
        expect(actual.atlasSignature).toBe(expected.atlasSignature)
        expect(actual.glyphs).toEqual(expected.glyphs)
      }

      flat.endBatch()
    } finally {
      env.restore()
    }
  })

  it('reuses cached groups across epochs with zero fallback and invalidates on inherited style, zoom, stylesheet, or font changes', () => {
    const env = installNativeBatchEnv({ dpr: 2 })
    const opts: DomSdfOptions = { includeRootBackground: false, bakeSize: 96, pixelsPerUnit: 1 }
    const { host, items } = createBatchHost(['01', '23'])
    const flat = new BatchFlatCapture()
    const fallbackSpy = vi.fn(
      (el: HTMLElement) =>
        withImmutableCapture(() => collectDomSnapshot(el, opts)) as DomLayoutSnapshot,
    )
    let fontsUnchanged = true
    const sameFonts = () => fontsUnchanged

    try {
      // Epoch 1: initializes the group via fallback for item 0, fast-captures item 1.
      flat.beginBatch(host, opts, sameFonts)
      flat.capture(items[0]!, '01', 'center', fallbackSpy, applyTestAnchor)
      flat.capture(items[1]!, '23', 'center', fallbackSpy, applyTestAnchor)
      flat.endBatch()
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      // Epoch 2 (unchanged styles/sheets/fonts): reuses persisted group with 0 fallbacks and 1 gcs check per group.
      fallbackSpy.mockClear()
      env.resetGcsCalls()
      flat.beginBatch(host, opts, sameFonts)
      flat.capture(items[0]!, '01', 'center', fallbackSpy, applyTestAnchor)
      flat.capture(items[1]!, '23', 'center', fallbackSpy, applyTestAnchor)
      flat.endBatch()
      expect(fallbackSpy).not.toHaveBeenCalled()
      expect(env.gcsCalls).toBe(1)

      // 1. Inherited ancestor color invalidation
      document.body.style.color = 'rgb(255, 0, 0)'
      flat.beginBatch(host, opts, sameFonts)
      flat.capture(items[0]!, '01', 'center', fallbackSpy, applyTestAnchor)
      flat.endBatch()
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      // 2. currentCSSZoom invalidation on element
      fallbackSpy.mockClear()
      Object.defineProperty(items[0]!, 'currentCSSZoom', { configurable: true, value: 1.5 })
      flat.beginBatch(host, opts, sameFonts)
      flat.capture(items[0]!, '01', 'center', fallbackSpy, applyTestAnchor)
      flat.endBatch()
      expect(fallbackSpy).toHaveBeenCalledTimes(1)

      // 3. Document stylesheet change invalidation
      fallbackSpy.mockClear()
      const styleEl = document.head.appendChild(document.createElement('style'))
      styleEl.textContent = '[data-text-block] { letter-spacing: 0px; }'
      try {
        flat.beginBatch(host, opts, sameFonts)
        flat.capture(items[0]!, '01', 'center', fallbackSpy, applyTestAnchor)
        flat.endBatch()
        expect(fallbackSpy).toHaveBeenCalledTimes(1)
      } finally {
        styleEl.remove()
      }

      // 4. sameFonts() returning false invalidates persisted groups
      fallbackSpy.mockClear()
      fontsUnchanged = false
      flat.beginBatch(host, opts, sameFonts)
      flat.capture(items[0]!, '01', 'center', fallbackSpy, applyTestAnchor)
      flat.endBatch()
      expect(fallbackSpy).toHaveBeenCalledTimes(1)
    } finally {
      document.body.style.color = ''
      env.restore()
    }
  })

  it('patches GPU buffers directly via tryPatchStatic with buffer parity, bounds refit, lazy materialization, and safe fallbacks', async () => {
    const env = installNativeBatchEnv({ dpr: 1 })
    const charW = (ch: string): number => (ch === 'i' ? 5 : ch === 'W' ? 14 : 10)
    const widthOf = (txt: string): number => {
      let w = 0
      for (const ch of txt) w += charW(ch)
      if (txt.includes('AV')) w -= 0.5
      return w
    }
    const varCtx = {
      canvas: { lang: '' },
      font: '',
      letterSpacing: '0px',
      measureText: (text: string) => ({
        width: widthOf(text),
        actualBoundingBoxAscent: 8,
        actualBoundingBoxDescent: 2,
        fontBoundingBoxAscent: 8,
        fontBoundingBoxDescent: 2,
      }),
    }
    Object.defineProperty(window, 'OffscreenCanvas', {
      configurable: true,
      value: function () {
        return { getContext: () => varCtx }
      }.bind(null),
    })
    Object.defineProperty(document, 'fonts', {
      configurable: true,
      value: Object.assign([], {
        status: 'loaded' as const,
        size: 0,
        ready: Promise.resolve(),
        load: () => Promise.resolve([]),
        check: () => true,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    })

    const blockRectSpy = vi
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        if (!this.hasAttribute('data-text-block')) return domRect(0, 0, 100, 100)
        const txt = this.textContent
        return domRect(0, 0, Math.max(widthOf(txt), 10), 20)
      })
    const rangeSpy = vi.fn(function varRangeRect(this: Range): DOMRect {
      const node = this.startContainer
      if (!(node instanceof Text)) return domRect(0, 0, 0, 0)
      let pen = 0
      for (let i = 0; i < this.startOffset; i++) pen += charW(node.data[i]!)
      if (this.startOffset === 1 && node.data.startsWith('AV')) pen -= 0.5
      let endPen = pen
      for (let i = this.startOffset; i < this.endOffset; i++) endPen += charW(node.data[i]!)
      return domRect(
        Math.floor(pen * 64) / 64,
        0,
        Math.ceil(endPen * 64) / 64 - Math.floor(pen * 64) / 64,
        14,
      )
    })
    Object.defineProperty(Range.prototype, 'getBoundingClientRect', {
      configurable: true,
      value: rangeSpy,
    })

    const makeVarSlot = (req: GlyphRequest): GlyphSlot => {
      const w = charW(req.character)
      const u = (req.character.charCodeAt(0) % 16) / 16
      return {
        key: req.key,
        character: req.character,
        fontKey: req.font.key,
        u0: u,
        v0: 0,
        u1: u + 0.05,
        v1: 0.5,
        planeX0: 0,
        planeY0: 0,
        planeX1: w,
        planeY1: 16,
        descent: -2,
        advance: w,
      }
    }
    const buildTestAtlas = (requests: readonly GlyphRequest[]): SdfAtlas => {
      const glyphs = new Map<string, GlyphSlot>()
      for (const req of requests) glyphs.set(req.key, makeVarSlot(req))
      return {
        texture: new Texture(),
        width: 128,
        height: 128,
        pxRange: 8,
        bakeSize: 32,
        glyphs,
        mode: 'cpu',
        dispose: vi.fn(),
      }
    }

    batchMocks.rasterize.mockImplementation((_doc, requests) => {
      const canvas = document.createElement('canvas')
      canvas.width = 4
      canvas.height = 4
      const glyphs = new Map<string, GlyphSlot>()
      for (const r of requests) glyphs.set(r.key, makeVarSlot(r))
      return Promise.resolve({ canvas, width: 4, height: 4, pxRange: 8, bakeSize: 32, glyphs })
    })
    batchMocks.buildAtlas.mockImplementation((_r, raster) =>
      Promise.resolve({
        texture: new Texture(),
        width: 128,
        height: 128,
        pxRange: 8,
        bakeSize: 32,
        glyphs: new Map(raster.glyphs),
        mode: 'cpu',
        dispose: vi.fn(),
      }),
    )
    batchMocks.appendGlyphs.mockResolvedValue(null)

    const renderer = {
      initialized: false,
      getMaxAnisotropy: () => 1,
    } as unknown as WebGPURenderer
    const extraGlyphs = '0123456789iWAV'
    const batchOpts = {
      css: 'font: 16px TestFlat; line-height: 20px; white-space: pre-wrap;',
      extraGlyphs,
      atlasMode: 'cpu' as const,
    }

    const initial = [{ text: 'ii' }, { text: '01' }, { text: '23' }]
    let batch: TextBatch | undefined
    let expectedBatch: TextBatch | undefined
    let fallbackBatch: TextBatch | undefined

    try {
      batch = await TextBatch.create(renderer, initial, batchOpts)

      // Warm q64 updates widen label 0 (`ii` -> `WW`) with 0 Range reads and 0 collectDomSnapshot calls.
      const prevGeom = batch.mesh.geometry
      batchMocks.snapCount = 0
      rangeSpy.mockClear()
      batchMocks.buildAtlas.mockClear()
      await batch.setTexts([
        [0, 'WW'],
        [1, '45'],
        [2, '67'],
      ])
      expect(batch.mesh.geometry).toBe(prevGeom)
      expect(batchMocks.snapCount).toBe(0)
      expect(rangeSpy).not.toHaveBeenCalled()
      expect(batchMocks.buildAtlas).not.toHaveBeenCalled()

      // Exact GPU buffer parity against a freshly built batch on ['WW', '45', '67'].
      expectedBatch = await TextBatch.create(
        renderer,
        [{ text: 'WW' }, { text: '45' }, { text: '67' }],
        batchOpts,
      )
      for (const attr of ['sdfRect', 'sdfUvRect', 'sdfTrim'] as const) {
        expect(
          Array.from((batch.mesh.geometry.getAttribute(attr) as InstancedBufferAttribute).array),
        ).toEqual(
          Array.from(
            (expectedBatch.mesh.geometry.getAttribute(attr) as InstancedBufferAttribute).array,
          ),
        )
      }
      expect(batch.mesh.geometry.boundingBox!.max.x).toBe(28)

      // Widening label 0 must update data.mw so subsequent setPosition expands boundingBox accurately.
      batch.setPosition(0, 5, 0, 0)
      expect(batch.mesh.geometry.boundingBox!.max.x).toBe(33)

      // Deferred dirty flat slots materialize cleanly on setMotion, add, remove, and atlas growth.
      batch.setMotion({ mode: 'offset', strength: 8 })
      expect(batch.mesh.geometry.instanceCount).toBe(6)
      await batch.setTexts([
        [0, '01'],
        [1, '23'],
      ])
      batch.dispose()
      batch = await TextBatch.create(renderer, initial, batchOpts)
      await batch.setTexts([
        [0, 'WW'],
        [1, '45'],
      ])
      const addedIdx = await batch.add({ text: '89', position: [0, 30, 0] })
      expect(addedIdx).toBe(3)
      expect(batch.count).toBe(4)
      await batch.setTexts([
        [0, '67'],
        [1, '01'],
      ])
      expect(await batch.remove(2)).toBe(true)
      expect(batch.count).toBe(3)
      expect(batch.stats.glyphs).toBe(6)

      // Missing glyph forces atlas repack/growth and materializes dirty flat slots cleanly.
      await batch.setTexts([
        [0, '89'],
        [1, 'ZZ'],
      ])
      expect(batchMocks.buildAtlas).toHaveBeenCalled()
      expect(batch.mesh.geometry.instanceCount).toBe(6)

      // Safe fallbacks in TextBatch: kerning pair ('AV'), missing glyph ('??'), and length change ('012').
      fallbackBatch = await TextBatch.create(renderer, [{ text: '01' }, { text: '23' }], batchOpts)
      await fallbackBatch.setTexts([
        [0, 'AV'],
        [1, '??'],
      ])
      expect(fallbackBatch.stats.glyphs).toBe(4)
      await fallbackBatch.setTexts([
        [0, '012'],
        [1, '45'],
      ])
      expect(fallbackBatch.stats.glyphs).toBe(5)

      // Direct patchFlatBatchedGlyphs zero-mutation validation checks.
      const fontDesc: GlyphRequest['font'] = {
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
      const makeSnap = (
        color0: [number, number, number, number],
        color1 = color0,
      ): DomLayoutSnapshot => {
        const glyphs: GlyphLayout[] = [0, 1].map((i) => ({
          glyphKey: 'face\u0000A',
          fontSize: 16,
          originX: i * 10,
          lineBottom: 2,
          advance: 10,
          block: 0,
          breakBefore: 'none',
          clip: [0, 0, 20, 20],
          color: i === 0 ? color0 : color1,
          sequence: i,
          z: 1,
        }))
        const reqs: GlyphRequest[] = [{ key: 'face\u0000A', character: 'A', font: fontDesc }]
        const snap: DomLayoutSnapshot = {
          width: 20,
          height: 20,
          glyphs,
          rects: [],
          blocks: [{ left: 0, firstBaseline: 2, linePitch: 20, width: 20, clip: [0, 0, 20, 20] }],
          requests: reqs,
          atlasSignature: 'face\u0000A',
          lineCount: 1,
        }
        markUnclippedSnapshot(snap)
        return snap
      }
      const asciiWidths = new Float64Array(128).fill(10)
      const makeGroup = (color: [number, number, number, number]): FlatBatchGroupDesc => ({
        z: 1,
        color,
        prefix: 'face',
        fontSize: 16,
        invScale: 1,
        boxBottomOff: 0,
        asciiWidths,
        bos: [0],
      })
      const baseAtlas = buildTestAtlas([
        { key: 'face\u0000A', character: 'A', font: fontDesc },
        { key: 'face\u0000B', character: 'B', font: fontDesc },
      ])
      const { geometry } = createBatchedGlyphGeometry(
        [makeSnap([1, 1, 1, 1]), makeSnap([1, 1, 1, 1])],
        baseAtlas,
        [{ scale: 1 }, { scale: 1 }],
        0,
        { omitUnclipped: true, omitZeroMeta: true },
      )
      const beforeRect = Array.from(
        (geometry.getAttribute('sdfRect') as InstancedBufferAttribute).array,
      )
      const slotsOk: FlatBatchPatchSlot[] = [
        { snapshot: makeSnap([1, 1, 1, 1]), dirty: false },
        { snapshot: makeSnap([1, 1, 1, 1]), dirty: false },
      ]
      const metrics = new Float64Array([20, 20, 0, 0, 20, 20, 0, 0])
      const bottoms = new Float64Array([20, 20])
      const boIdx = new Uint8Array([0, 0])

      // 1. colorGlyphs === 'all' rejects with zero mutations.
      expect(
        patchFlatBatchedGlyphs(
          geometry,
          baseAtlas,
          'all',
          slotsOk,
          [0, 1],
          ['AB', 'AB'],
          metrics,
          bottoms,
          boIdx,
          [makeGroup([1, 1, 1, 1]), makeGroup([1, 1, 1, 1])],
        ),
      ).toBe(-1)
      expect(
        Array.from((geometry.getAttribute('sdfRect') as InstancedBufferAttribute).array),
      ).toEqual(beforeRect)

      // 2. Patch slot 0 once so it gets cached in flatOk, then abort slot 1 with color mismatch;
      //    later color mismatch on already-cached slot 0 must still be rejected!
      expect(
        patchFlatBatchedGlyphs(
          geometry,
          baseAtlas,
          'emoji',
          slotsOk,
          [0],
          ['AB'],
          metrics,
          bottoms,
          boIdx,
          [makeGroup([1, 1, 1, 1])],
        ),
      ).toBe(1)
      slotsOk[0]!.dirty = false
      expect(
        patchFlatBatchedGlyphs(
          geometry,
          baseAtlas,
          'emoji',
          slotsOk,
          [0],
          ['AB'],
          metrics,
          bottoms,
          boIdx,
          [makeGroup([0.5, 0.5, 0.5, 1])],
        ),
      ).toBe(-1)

      // 3. Mixed-color snapshot is rejected even if glyph 0 matches group.color.
      const mixedGeom = createBatchedGlyphGeometry(
        [makeSnap([1, 1, 1, 1], [1, 0, 0, 1])],
        baseAtlas,
        [{ scale: 1 }],
        0,
        { omitUnclipped: true, omitZeroMeta: true },
      ).geometry
      expect(
        patchFlatBatchedGlyphs(
          mixedGeom,
          baseAtlas,
          'emoji',
          [{ snapshot: makeSnap([1, 1, 1, 1], [1, 0, 0, 1]), dirty: false }],
          [0],
          ['AB'],
          metrics,
          bottoms,
          boIdx,
          [makeGroup([1, 1, 1, 1])],
        ),
      ).toBe(-1)

      geometry.dispose()
      mixedGeom.dispose()
      baseAtlas.dispose()
    } finally {
      batch?.dispose()
      expectedBatch?.dispose()
      fallbackBatch?.dispose()
      blockRectSpy.mockRestore()
      env.restore()
    }
  })
})
