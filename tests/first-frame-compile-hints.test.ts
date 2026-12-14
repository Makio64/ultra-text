// @vitest-environment node
import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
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
    expect(firstFrameBanner('atlas/gpuEncode.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('atlas/gpuUpload.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('atlas/gpuPatch.js')).toBe('')
    expect(firstFrameBanner('text/glyphUpdates.js')).toBe('')
    expect(firstFrameBanner('dom/snapshot.js')).toBe(COMPILE_HINT)
    expect(firstFrameBanner('text/SdfTextMaterial.js')).toBe(COMPILE_HINT)
    // Entries re-export, and optional chunks load on demand: neither runs before a first frame.
    expect(firstFrameBanner('index.js')).toBe('')
    expect(firstFrameBanner('dom/pretextLayout.js')).toBe('')
    expect(firstFrameBanner('snapshot.js')).toBe('')
  })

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
