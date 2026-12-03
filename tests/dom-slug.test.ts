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

  it('prewarms trace workers before collectDomSnapshot when no custom outlineProvider is given and disposes unclaimed handles on abort', async () => {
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
      collectDomSnapshot: vi.fn(() => {
        order.push('collect')
        controller.abort(new DOMException('aborted capture', 'AbortError'))
        return Promise.resolve({
          atlasSignature: '',
          width: 100,
          height: 20,
          lineCount: 0,
          requests: [],
          glyphs: [],
          blocks: [],
          rects: [],
        })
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
    await expect(
      DomSlug.create({} as never, root, { signal: controller.signal, observe: false }),
    ).rejects.toThrow('aborted capture')
    expect(order).toEqual(['prewarm', 'collect'])
    expect(prewarmSpy).toHaveBeenCalledWith(document, 2)
    expect(prewarmDispose).toHaveBeenCalled()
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
          contentFits: vi.fn(() => true),
          createGeometry: vi.fn(() => ({
            geometry: makeGeometry(clippedNext),
            maxSequence: 0,
          })),
          updateGeometry: vi.fn((geo: InstancedBufferGeometry) => {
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

    // Unclipped -> animated setMotion() also switches to clipped: true.
    clippedNext = false
    const domSlug2 = await DomSlug.create({} as never, root, {
      observe: false,
      outlineProvider: vi.fn(),
      motion: { mode: 'none' },
    })
    expect(createMaterialSpy.mock.calls[2]?.[0]['clipped']).toBe(false)
    domSlug2.setMotion({ mode: 'slide-up' })
    expect(createMaterialSpy).toHaveBeenCalledTimes(4)
    expect(createMaterialSpy.mock.calls[3]?.[0]['clipped']).toBe(true)
    domSlug2.dispose()
  })
})
