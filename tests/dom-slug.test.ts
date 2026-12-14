import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { Float32BufferAttribute, InstancedBufferGeometry } from 'three/webgpu'
import { afterEach, describe, expect, it, vi } from 'vitest'

describe('DomSlug lazy tracedOutlines loading', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.resetModules()
    vi.doUnmock('../src/windfoil/tracedOutlines.js')
    vi.doUnmock('../src/dom/snapshot.js')
    vi.doUnmock('../src/slug/standaloneRuntime.js')
  })

  it('does not statically import tracedOutlines in src/dom/DomSlug.ts', () => {
    const source = readFileSync(resolve(process.cwd(), 'src/dom/DomSlug.ts'), 'utf8')
    expect(source).not.toMatch(
      /^import\s+(?!type\b)[\w\s{},*]+from\s+['"][^'"]*tracedOutlines\.js['"]/m,
    )
    expect(source).toContain("import('../windfoil/tracedOutlines.js')")
  })

  it('skips loading tracedOutlines when a custom outlineProvider is provided, and lazy-loads otherwise', async () => {
    let tracedModuleEvaluations = 0
    const tracedProviderFn = vi.fn()
    const createTracedSpy = vi.fn(() => ({
      provider: tracedProviderFn,
      retain: vi.fn(),
      clear: vi.fn(),
    }))

    vi.doMock('../src/windfoil/tracedOutlines.js', () => {
      tracedModuleEvaluations++
      return { createTracedOutlineProvider: createTracedSpy }
    })

    vi.doMock('../src/dom/snapshot.js', () => ({
      collectDomSnapshot: vi.fn(() =>
        Promise.resolve({
          version: 1,
          atlasSignature: '',
          width: 100,
          height: 20,
          lineCount: 0,
          fonts: [],
          requests: [],
          glyphs: [],
          blocks: [],
          rects: [],
          decorations: [],
        }),
      ),
    }))

    const buildBackendSpy = vi.fn(
      (_renderer: unknown, _requests: unknown, _options: Record<string, unknown>) =>
        Promise.resolve({
          glyphs: new Map(),
          skippedKeys: new Set(),
          covers: vi.fn(() => true),
          setGlyphEm: vi.fn(),
          shapeCount: 0,
          colorGlyphCount: 0,
          fallbackGlyphCount: 0,
          switchableGlyphCount: 0,
          createGeometry: vi.fn(() => {
            const geometry = new InstancedBufferGeometry()
            vi.spyOn(geometry, 'dispose')
            return { geometry, maxSequence: 0 }
          }),
          createMaterial: vi.fn(() => ({
            tone: null,
            maxSequence: { value: 0 },
            setTone: vi.fn(() => true),
            setMotion: vi.fn(),
            setOpacity: vi.fn(),
            setClip: vi.fn(),
            dispose: vi.fn(),
          })),
          dispose: vi.fn(),
        }),
    )

    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      buildStandaloneSlugBackend: buildBackendSpy,
    }))

    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )
    const { DomSlug } = await import('../src/dom/DomSlug.js')
    expect(tracedModuleEvaluations).toBe(0)

    const renderer = {} as never
    const root = document.body.appendChild(document.createElement('div'))
    const customProvider = vi.fn()

    const withCustom = await DomSlug.create(renderer, root, { outlineProvider: customProvider })
    expect(tracedModuleEvaluations).toBe(0)
    expect(createTracedSpy).not.toHaveBeenCalled()
    expect(buildBackendSpy).toHaveBeenCalledTimes(1)
    expect(buildBackendSpy.mock.calls[0]?.[2]).toMatchObject({ outlineProvider: customProvider })
    withCustom.dispose()

    const withDefault = await DomSlug.create(renderer, root)
    expect(tracedModuleEvaluations).toBe(1)
    expect(createTracedSpy).toHaveBeenCalledTimes(1)
    expect(buildBackendSpy).toHaveBeenCalledTimes(2)
    expect(buildBackendSpy.mock.calls[1]?.[2]).toMatchObject({ outlineProvider: tracedProviderFn })
    withDefault.dispose()
  })

  it('short-circuits unchanged immediate rebuilds via snapshotsEqual and cancels idle signature on dispose', async () => {
    const snap = {
      atlasSignature: 'sig',
      width: 120,
      height: 24,
      lineCount: 1,
      requests: [],
      glyphs: [],
      blocks: [],
      rects: [],
    }
    const collectMock = vi.fn(() => snap)
    vi.doMock('../src/dom/snapshot.js', () => ({ collectDomSnapshot: collectMock }))
    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      buildStandaloneSlugBackend: vi.fn(() =>
        Promise.resolve({
          glyphs: new Map(),
          skippedKeys: new Set(),
          covers: vi.fn(() => true),
          setGlyphEm: vi.fn(),
          shapeCount: 0,
          colorGlyphCount: 0,
          fallbackGlyphCount: 0,
          switchableGlyphCount: 0,
          createGeometry: vi.fn(() => ({
            geometry: new InstancedBufferGeometry(),
            maxSequence: 0,
          })),
          createMaterial: vi.fn(() => ({
            tone: null,
            maxSequence: { value: 0 },
            setTone: vi.fn(() => true),
            setMotion: vi.fn(),
            setOpacity: vi.fn(),
            setClip: vi.fn(),
            dispose: vi.fn(),
          })),
          dispose: vi.fn(),
        }),
      ),
    }))
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )

    const { DomSlug } = await import('../src/dom/DomSlug.js')
    const root = document.body.appendChild(document.createElement('div'))
    const domSlug = await DomSlug.create({} as never, root, {
      observe: false,
      outlineProvider: vi.fn(),
    })
    const initialGroup = domSlug.children[0]
    await domSlug.rebuild()
    expect(collectMock).toHaveBeenCalledTimes(2)
    expect(domSlug.children[0]).toBe(initialGroup)
    expect(domSlug.stats.geometryBuildMs).toBe(0)
    domSlug.dispose()
    await new Promise((resolve) => setTimeout(resolve, 10))
  })

  it('overlaps 4-worker trace prewarm with collectDomSnapshot when no custom outlineProvider is given and disposes unclaimed handles on abort', async () => {
    const order: string[] = []
    const prewarmDispose = vi.fn()
    const prewarmSpy = vi.fn(() => {
      order.push('prewarm')
      return { dispose: prewarmDispose }
    })
    vi.doMock('../src/windfoil/tracedOutlines.js', () => ({
      prewarmTraceWorkers: prewarmSpy,
      createTracedOutlineProvider: vi.fn(() => ({
        provider: vi.fn(),
        retain: vi.fn(),
        clear: vi.fn(),
      })),
    }))
    const controller = new AbortController()
    vi.doMock('../src/dom/snapshot.js', () => ({
      collectDomSnapshot: vi.fn(async () => {
        order.push('collect-start')
        await new Promise((resolve) => setTimeout(resolve, 0))
        order.push('collect-end')
        controller.abort(new DOMException('aborted capture', 'AbortError'))
        return {
          atlasSignature: '',
          width: 100,
          height: 20,
          lineCount: 0,
          requests: [],
          glyphs: [],
          blocks: [],
          rects: [],
        }
      }),
    }))
    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      buildStandaloneSlugBackend: vi.fn(),
    }))
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )

    const { DomSlug } = await import('../src/dom/DomSlug.js')
    const root = document.body.appendChild(document.createElement('div'))
    root.textContent = 'A'.repeat(64)
    await expect(
      DomSlug.create({} as never, root, { signal: controller.signal, observe: false }),
    ).rejects.toThrow('aborted capture')
    expect(order).toEqual(['collect-start', 'prewarm', 'collect-end'])
    expect(prewarmSpy).toHaveBeenCalledWith(document, 4)
    expect(prewarmDispose).toHaveBeenCalled()
  })

  it('sizes prewarmTraceWorkers from source text length (1 on tiny nodes, up to 4 on longer text)', async () => {
    const prewarmSpy = vi.fn(() => ({ dispose: vi.fn() }))
    vi.doMock('../src/windfoil/tracedOutlines.js', () => ({
      prewarmTraceWorkers: prewarmSpy,
      createTracedOutlineProvider: vi.fn(() => ({
        provider: vi.fn(),
        retain: vi.fn(),
        clear: vi.fn(),
      })),
    }))
    vi.doMock('../src/dom/snapshot.js', () => ({
      collectDomSnapshot: vi.fn(() => ({
        atlasSignature: 'sig',
        width: 100,
        height: 20,
        lineCount: 1,
        requests: [],
        glyphs: [],
        blocks: [],
        rects: [],
      })),
    }))
    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      buildStandaloneSlugBackend: vi.fn(() =>
        Promise.resolve({
          glyphs: new Map(),
          skippedKeys: new Set(),
          covers: vi.fn(() => true),
          setGlyphEm: vi.fn(),
          storageBytes: 0,
          createGeometry: vi.fn(() => ({
            geometry: new InstancedBufferGeometry(),
            maxSequence: 0,
          })),
          createMaterial: vi.fn(() => ({
            tone: null,
            maxSequence: { value: 0 },
            setTone: vi.fn(() => true),
            setMotion: vi.fn(),
            dispose: vi.fn(),
          })),
          dispose: vi.fn(),
        }),
      ),
    }))
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )

    const { DomSlug } = await import('../src/dom/DomSlug.js')
    for (const [text, expectedWorkers] of [
      ['Hi!', 1],
      ['Hello, world 12345', 2],
      ['X'.repeat(64), 4],
    ] as const) {
      const root = document.body.appendChild(document.createElement('div'))
      root.textContent = text
      const slug = await DomSlug.create({} as never, root, { observe: false })
      expect(prewarmSpy).toHaveBeenLastCalledWith(document, expectedWorkers)
      slug.dispose()
    }
  })

  it('skips source.matches when snapshot.rects is empty and forwards capturedRootStyles to resolveDomTextTone', async () => {
    const emptyRects = {
      atlasSignature: 'sig',
      width: 100,
      height: 20,
      lineCount: 1,
      requests: [],
      glyphs: [],
      blocks: [],
      rects: [],
    }
    const withRects = {
      ...emptyRects,
      glyphs: [],
      rects: [
        { x: 0, y: 0, width: 10, height: 10, color: [0, 0, 0, 1], z: 0, receiveShadow: false },
      ],
    }
    let nextSnap: typeof emptyRects | typeof withRects = emptyRects
    const fakeStyle = {
      color: 'rgb(0, 0, 0)',
      backgroundColor: 'rgba(0, 0, 0, 0)',
    } as CSSStyleDeclaration
    const resolveToneSpy = vi.fn(() => null)
    const { capturedRootStyles } = await import('../src/dom/tone.js')
    capturedRootStyles.set(emptyRects.glyphs, [document.createElement('div'), fakeStyle])

    vi.doMock('../src/dom/tone.js', () => ({
      capturedRootStyles,
      parseCssColor: () => null,
      resolveDomTextTone: resolveToneSpy,
    }))
    vi.doMock('../src/dom/snapshot.js', () => ({
      collectDomSnapshot: vi.fn(() => nextSnap),
    }))
    vi.doMock('../src/dom/domExtras.js', () => ({
      createContentExtras: vi.fn(() => ({
        decMesh: () => null,
        setMotion: vi.fn(),
        updateDec: vi.fn(),
        fitsLayout: () => true,
        decorationsFit: () => true,
        prepare: () => ({ plain: null, receivers: null, decorations: null, dispose: vi.fn() }),
        commit: vi.fn(),
      })),
    }))
    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      buildStandaloneSlugBackend: vi.fn(() =>
        Promise.resolve({
          glyphs: new Map(),
          skippedKeys: new Set(),
          covers: vi.fn(() => true),
          setGlyphEm: vi.fn(),
          storageBytes: 0,
          createGeometry: vi.fn(() => ({
            geometry: new InstancedBufferGeometry(),
            maxSequence: 0,
          })),
          createMaterial: vi.fn(() => ({
            tone: null,
            maxSequence: { value: 0 },
            setTone: vi.fn(() => true),
            setMotion: vi.fn(),
            dispose: vi.fn(),
          })),
          dispose: vi.fn(),
        }),
      ),
    }))
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )

    const { DomSlug } = await import('../src/dom/DomSlug.js')
    const root = document.body.appendChild(document.createElement('div'))
    const matchesSpy = vi.spyOn(root, 'matches')
    const slug = await DomSlug.create({} as never, root, {
      observe: false,
      includeRootBackground: false,
      outlineProvider: vi.fn(),
    })
    expect(matchesSpy).not.toHaveBeenCalled()
    expect(resolveToneSpy).toHaveBeenLastCalledWith(
      root,
      undefined,
      expect.objectContaining({ rootRect: false, rootStyle: fakeStyle }),
    )

    nextSnap = withRects
    await slug.rebuild()
    expect(matchesSpy).toHaveBeenCalledTimes(1)
    slug.dispose()
  })

  it('transitions DomSlug from unclipped to clipped material when a later rebuild clips glyphs or enables motion', async () => {
    const makeGeometry = (clipped: boolean) => {
      const geo = new InstancedBufferGeometry()
      geo.instanceCount = 1
      geo.setAttribute(
        'sdfRect',
        new Float32BufferAttribute(clipped ? [0, 0, 120, 24] : [2, 2, 18, 20], 4),
      )
      geo.setAttribute('sdfClip', new Float32BufferAttribute([0, 0, 100, 24], 4))
      geo.setAttribute('sdfMeta', new Float32BufferAttribute([0, 1], 2))
      return geo
    }
    let clippedNext = false
    let snapVersion = 0
    vi.doMock('../src/dom/snapshot.js', () => ({
      collectDomSnapshot: vi.fn(() => {
        snapVersion++
        return {
          atlasSignature: 'sig',
          width: 100,
          height: 24,
          lineCount: 1,
          requests: [],
          glyphs: [
            {
              glyphKey: 'A',
              fontSize: 16,
              originX: snapVersion,
              lineBottom: 0,
              advance: 10,
              block: 0,
              breakBefore: 'none',
              clip: [0, 0, 100, 24],
              color: [0, 0, 0, 1],
              sequence: 0,
              z: 0,
            },
          ],
          blocks: [],
          rects: [],
        }
      }),
    }))
    const createMaterialSpy = vi.fn((opts: Record<string, unknown>) => ({
      tone: null,
      maxSequence: { value: 0 },
      setTone: vi.fn(() => true),
      setMotion: vi.fn(),
      withMotion: vi.fn(() => ({
        tone: null,
        maxSequence: { value: 0 },
        setTone: vi.fn(() => true),
        setMotion: vi.fn(),
        dispose: vi.fn(),
      })),
      setOpacity: vi.fn(),
      setClip: vi.fn(),
      dispose: vi.fn(),
      clippedOption: opts['clipped'],
    }))
    const createGeometrySpy = vi.fn(
      (_snap: unknown, _pad: unknown, omitUnclipped?: boolean, omitZeroMeta?: boolean) => {
        const geo = makeGeometry(clippedNext)
        if (omitUnclipped && !clippedNext) geo.deleteAttribute('sdfClip')
        if (omitZeroMeta) geo.deleteAttribute('sdfMeta')
        return { geometry: geo, maxSequence: 0 }
      },
    )
    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      buildStandaloneSlugBackend: vi.fn(() =>
        Promise.resolve({
          glyphs: new Map(),
          skippedKeys: new Set(),
          covers: vi.fn(() => true),
          setGlyphEm: vi.fn(),
          shapeCount: 0,
          colorGlyphCount: 0,
          fallbackGlyphCount: 0,
          switchableGlyphCount: 0,
          contentFits: vi.fn(
            (
              geo: InstancedBufferGeometry,
              _snap: unknown,
              omitUnclipped?: boolean,
              omitZeroMeta?: boolean,
            ) =>
              (omitUnclipped === true || geo.hasAttribute('sdfClip')) &&
              (omitZeroMeta === true || geo.hasAttribute('sdfMeta')),
          ),
          createGeometry: createGeometrySpy,
          updateGeometry: vi.fn((geo: InstancedBufferGeometry) => {
            if (!geo.hasAttribute('sdfClip') && clippedNext) return null
            geo.setAttribute(
              'sdfRect',
              new Float32BufferAttribute(clippedNext ? [0, 0, 120, 24] : [2, 2, 18, 20], 4),
            )
            return 0
          }),
          createMaterial: createMaterialSpy,
          dispose: vi.fn(),
        }),
      ),
    }))
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn()
        disconnect = vi.fn()
      },
    )

    const { DomSlug } = await import('../src/dom/DomSlug.js')
    const root = document.body.appendChild(document.createElement('div'))
    const domSlug = await DomSlug.create({} as never, root, {
      observe: false,
      outlineProvider: vi.fn(),
      motion: { mode: 'none' },
    })
    expect(createMaterialSpy).toHaveBeenCalledTimes(1)
    expect(createMaterialSpy.mock.calls[0]?.[0]['clipped']).toBe(false)

    // Unclipped -> clipped rebuild forces fresh SlugContentBundle with clipped: true.
    clippedNext = true
    await domSlug.rebuild()
    expect(createMaterialSpy).toHaveBeenCalledTimes(2)
    expect(createMaterialSpy.mock.calls[1]?.[0]['clipped']).toBe(true)
    domSlug.dispose()

    // Unclipped -> animated setMotion() also switches to clipped: true and restores sdfClip.
    clippedNext = false
    createGeometrySpy.mockClear()
    const domSlug2 = await DomSlug.create({} as never, root, {
      observe: false,
      outlineProvider: vi.fn(),
      motion: { mode: 'none' },
    })
    const meshGeo = () =>
      (domSlug2.children[0]?.children[0] as unknown as { geometry: InstancedBufferGeometry })
        .geometry
    expect(createGeometrySpy).toHaveBeenLastCalledWith(expect.anything(), 18, true, true)
    expect(meshGeo().hasAttribute('sdfClip')).toBe(false)
    expect(meshGeo().hasAttribute('sdfMeta')).toBe(false)
    expect(createMaterialSpy.mock.calls[2]?.[0]['clipped']).toBe(false)
    domSlug2.setMotion({ mode: 'slide-up' })
    expect(createGeometrySpy).toHaveBeenLastCalledWith(expect.anything(), 18, false, false)
    expect(meshGeo().hasAttribute('sdfClip')).toBe(true)
    expect(meshGeo().hasAttribute('sdfMeta')).toBe(true)
    expect(createMaterialSpy).toHaveBeenCalledTimes(4)
    expect(createMaterialSpy.mock.calls[3]?.[0]['clipped']).toBe(true)
    domSlug2.dispose()
  })

  it('swallows failed preload rejections on aborted rebuilds and cleanly disposes tracedOutlines & storage on errors', async () => {
    const unhandled: unknown[] = []
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason)
    }
    process.on('unhandledRejection', onUnhandled)
    const clearSpy = vi.fn()
    const disposeTracedSpy = vi.fn()
    const backendDisposeSpy = vi.fn()
    const matDisposeSpy = vi.fn()

    vi.resetModules()
    vi.doMock('../src/text/reflow.js', () => Promise.reject(new Error('reflow preload fail')))
    vi.doMock('../src/dom/svgCapture.js', () => Promise.reject(new Error('svg preload fail')))
    vi.doMock('../src/dom/domExtras.js', () => Promise.reject(new Error('extras preload fail')))
    vi.doMock('../src/windfoil/tracedOutlines.js', () => ({
      prewarmTraceWorkers: vi.fn(() => ({ dispose: vi.fn() })),
      createTracedOutlineProvider: vi.fn(() => ({
        provider: vi.fn(),
        retain: vi.fn(),
        clear: clearSpy,
        dispose: disposeTracedSpy,
      })),
    }))
    vi.doMock('../src/dom/snapshot.js', () => ({
      collectDomSnapshot: vi.fn(() =>
        Promise.resolve({
          width: 100,
          height: 20,
          lineCount: 1,
          atlasSignature: 'sig',
          requests: [],
          glyphs: [
            {
              glyphKey: 'f\u0000A',
              fontSize: 16,
              originX: 0,
              lineBottom: 0,
              advance: 10,
              block: 0,
              breakBefore: 'none',
              clip: [-Infinity, -Infinity, Infinity, Infinity],
              color: [1, 1, 1, 1],
              sequence: 0,
              z: 0,
            },
          ],
          blocks: [],
          rects: [],
        }),
      ),
    }))
    vi.doMock('../src/slug/standaloneRuntime.js', () => ({
      APPEND_FAST: Symbol.for('ultraTextSlugAppendFast'),
      buildStandaloneSlugBackend: vi.fn(() =>
        Promise.resolve({
          kind: 'slug',
          layered: false,
          glyphs: new Map(),
          skippedKeys: new Set(),
          storageBytes: 0,
          preprocessStats: {},
          covers: vi.fn(() => true),
          analyticCovers: vi.fn(() => true),
          setGlyphEm: vi.fn(),
          createGeometry: vi.fn(() => ({
            geometry: new InstancedBufferGeometry(),
            maxSequence: 0,
          })),
          createMaterial: vi.fn(() => ({
            tone: null,
            maxSequence: { value: 0 },
            setTone: vi.fn(() => true),
            dispose: matDisposeSpy,
          })),
          dispose: backendDisposeSpy,
        }),
      ),
    }))

    try {
      const { DomSlug } = await import('../src/dom/DomSlug.js')
      const { SlugText } = await import('../src/dom/SlugText.js')
      const root = document.body.appendChild(document.createElement('div'))

      // Early abort with failing preload imports must leave zero unhandled rejections.
      const abortCtrl = new AbortController()
      const p1 = DomSlug.create({} as never, root, {
        observe: false,
        reflowable: true,
        svg: true,
        signal: abortCtrl.signal,
      })
      abortCtrl.abort(new DOMException('stopped early', 'AbortError'))
      await expect(p1).rejects.toThrow('stopped early')
      await new Promise((r) => setTimeout(r, 20))
      expect(unhandled).toHaveLength(0)

      // Disposing DomSlug calls both clear() & dispose() on tracedOutlines and still runs backend.dispose() even when material.dispose() throws.
      const domSlug = await DomSlug.create({} as never, root, { observe: false })
      matDisposeSpy.mockImplementationOnce(() => {
        throw new Error('material dispose boom')
      })
      expect(() => domSlug.dispose()).toThrow('material dispose boom')
      expect(clearSpy).toHaveBeenCalledOnce()
      expect(disposeTracedSpy).toHaveBeenCalledOnce()
      expect(backendDisposeSpy).toHaveBeenCalledOnce()
      root.remove()

      // SlugText skips awaiting pending document.fonts.ready when allFontsLoaded(document) is true.
      const origFonts = Object.getOwnPropertyDescriptor(document, 'fonts')
      try {
        Object.defineProperty(document, 'fonts', {
          configurable: true,
          value: Object.assign([], {
            status: 'loaded' as const,
            ready: new Promise<void>(() => undefined),
            load: () => Promise.resolve([]),
            check: () => true,
          }),
        })
        const st = await SlugText.create('Preloaded', {
          renderer: {} as never,
          observe: false,
        })
        expect(st.text).toBe('Preloaded')
        st.dispose()
      } finally {
        if (origFonts) Object.defineProperty(document, 'fonts', origFonts)
      }
    } finally {
      process.off('unhandledRejection', onUnhandled)
      vi.doUnmock('../src/text/reflow.js')
      vi.doUnmock('../src/dom/svgCapture.js')
      vi.doUnmock('../src/dom/domExtras.js')
    }
  })
})
