// @vitest-environment node
import { existsSync } from 'node:fs'
import { SourceMap, type SourceMapPayload } from 'node:module'
import { fileURLToPath } from 'node:url'
import { build } from 'vite'
import { describe, expect, it } from 'vitest'
import {
  COMPILE_HINT,
  FIRST_FRAME_MODULES,
  firstFrameBanner,
  unhintedFirstFrameModules,
} from '../vite.config.js'

const hintedBundle = (): Record<string, { type: string; code: string } | undefined> =>
  Object.fromEntries(
    FIRST_FRAME_MODULES.map((fileName) => [
      fileName,
      { type: 'chunk', code: `${COMPILE_HINT}\nexport {}\n` },
    ]),
  )

describe('first-frame compile hints', () => {
  it('lists each built module once, sorted, and each has its source file', () => {
    expect([...FIRST_FRAME_MODULES]).toEqual([...new Set(FIRST_FRAME_MODULES)].sort())
    for (const fileName of FIRST_FRAME_MODULES) {
      const source = new URL(`../src/${fileName.replace(/\.js$/, '.ts')}`, import.meta.url)
      expect(existsSync(fileURLToPath(source)), fileName).toBe(true)
    }
  })

  it('puts the hint on first-frame modules and nothing on the others', () => {
    expect(COMPILE_HINT).toBe('//# allFunctionsCalledOnLoad')
    for (const name of [
      'atlas/atlasField.js',
      'atlas/cpuSmall.js',
      'atlas/cpuWorkerPolicy.js',
      'atlas/gpuLoader.js',
      'atlas/gpuState.js',
      'dom/earlyPipeline.js',
    ])
      expect(firstFrameBanner(name)).toBe(COMPILE_HINT)
    expect(firstFrameBanner('atlas/gpuEncode.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('atlas/gpuUpload.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('atlas/gpuPatch.js')).toBe('')
    expect(firstFrameBanner('text/glyphUpdates.js')).toBe('')
    expect(firstFrameBanner('dom/snapshot.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('text/lineBreaks.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('text/SdfTextMaterial.js')).toBe(COMPILE_HINT)
    // Entries re-export, and optional chunks load on demand: neither runs before a first frame.
    expect(firstFrameBanner('index.js')).toBe('')
    expect(firstFrameBanner('dom/pretextLayout.js')).toBe('')
    expect(firstFrameBanner('snapshot.js')).toBe('')
  })

  it('preserves names, annotations and source locations in the compact library build', async () => {
    const result = await build({
      logLevel: 'silent',
      build: { write: false, emptyOutDir: false },
    })
    const bundle = Array.isArray(result) ? result[0]! : result
    if (!('output' in bundle)) throw new Error('Expected a single build, received a watcher')
    // The caller can still opt in to GPU preparation. A cold small atlas needs neither
    // the GPU passes nor a worker before the resolver selects its encoder.
    const imports = new Map(
      bundle.output.flatMap((file) =>
        file.type === 'chunk' ? [[file.fileName, file.imports] as const] : [],
      ),
    )
    const eager = new Set(['index.js'])
    for (const name of eager)
      for (const dependency of imports.get(name) ?? []) eager.add(dependency)
    expect(eager.has('atlas/cpuSmall.js')).toBe(true)
    for (const name of [
      'atlas/gpuEncode.js',
      'atlas/gpuAtlas.js',
      'atlas/gpuUpload.js',
      'atlas/cpuAtlas.js',
    ])
      expect(eager.has(name), name).toBe(false)
    const chunk = bundle.output.find((file) => file.fileName === 'dom/DomSdf.js')
    if (chunk?.type !== 'chunk' || !chunk.map) throw new Error('Missing DomSdf module or map')
    expect(chunk.code.startsWith(`${COMPILE_HINT}\n`)).toBe(true)
    expect(chunk.code).toContain('__PURE__')
    const at = chunk.code.indexOf('class DomSdf')
    expect(at).toBeGreaterThan(0)

    // A banner inserted after compression can put every generated line off by one.
    const lines = chunk.code.slice(0, at).split('\n')
    const map = new SourceMap(JSON.parse(chunk.map.toString()) as SourceMapPayload)
    const entry = map.findEntry(lines.length - 1, lines.at(-1)!.length)
    if (!('originalLine' in entry)) throw new Error('Missing source location for DomSdf')
    expect(entry.originalSource).toMatch(/dom\/DomSdf\.ts$/)
    expect(map.payload.sourcesContent[0]!.split('\n')[entry.originalLine]).toContain('class DomSdf')
    // A whole build takes 2 seconds, and more on a busy machine.
  }, 60_000)

  it('names the modules a build emitted without the hint', () => {
    const bundle = hintedBundle()
    expect(unhintedFirstFrameModules(bundle)).toEqual([])
    // The hint only counts as the first line; a missing chunk and an asset do not carry it.
    bundle['dom/snapshot.js'] = { type: 'chunk', code: `export {}\n${COMPILE_HINT}\n` }
    bundle['text/tone.js'] = undefined
    bundle['atlas/rasterize.js'] = { type: 'asset', code: `${COMPILE_HINT}\n` }
    expect(unhintedFirstFrameModules(bundle)).toEqual([
      'atlas/rasterize.js',
      'dom/snapshot.js',
      'text/tone.js',
    ])
  })
})
