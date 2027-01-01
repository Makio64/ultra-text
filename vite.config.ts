import { fileURLToPath, URL } from 'node:url'

import { build } from 'esbuild'
import { defineConfig, type Plugin } from 'vite'

const sourceEntry = fileURLToPath(new URL('./src/index.ts', import.meta.url))
const vanillaEntry = fileURLToPath(new URL('./src/vanilla.ts', import.meta.url))
const slugEntry = fileURLToPath(new URL('./src/slug.ts', import.meta.url))
const slugVanillaEntry = fileURLToPath(new URL('./src/slug-vanilla.ts', import.meta.url))

/**
 * Built modules whose functions run before the first text frame, found with precise coverage
 * of a cold `DomSdf.create()` and a cold `DomSlug.create()` through their first render. A file
 * that starts with V8's explicit compile hint has every function compiled while it loads, on a
 * background thread (Chrome 136+), not on the main thread at each function's first call. Other
 * engines read the line as a comment. Keep the list to that path: compiling a module nothing
 * calls early costs load time and memory for nothing.
 */
export const FIRST_FRAME_MODULES: readonly string[] = [
  'atlas/atlasField.js',
  'atlas/buildAtlas.js',
  'atlas/coldAtlas.js',
  'atlas/cpuSmall.js',
  'atlas/cpuWorkerPolicy.js',
  'atlas/gpuAtlas.js',
  'atlas/gpuCommon.js',
  'atlas/gpuEncode.js',
  'atlas/gpuLoader.js',
  'atlas/gpuState.js',
  'atlas/gpuUpload.js',
  'atlas/jfaWgslCore.js',
  'atlas/rasterize.js',
  'atlas/vanillaGpuHelpers.js',
  'dom/DomSdf.js',
  'dom/DomSlug.js',
  'dom/clusters.js',
  'dom/earlyPipeline.js',
  'dom/fontCanvas.js',
  'dom/markup.js',
  'dom/snapshot.js',
  'dom/textTransform.js',
  'dom/tone.js',
  'dom/vertical.js',
  'slug/SlugMaterial.js',
  'slug/coverage.js',
  'slug/preprocessCore.js',
  'slug/standaloneRuntime.js',
  'slug/truetype.js',
  'text/GlyphTextMaterial.js',
  'text/SdfTextMaterial.js',
  'text/geometryUtils.js',
  'text/glyphGeometry.js',
  'text/lineBreaks.js',
  'text/tone.js',
  'windfoil/abortable.js',
  'windfoil/geometry.js',
  'windfoil/outlineValidation.js',
  'windfoil/resolveOutline.js',
  'windfoil/skirt.js',
  'windfoil/storage.js',
  'windfoil/trace/traceWorker.js',
  'windfoil/tracedOutlines.js',
]
export const COMPILE_HINT = '//# allFunctionsCalledOnLoad'
const firstFrameModules: ReadonlySet<string> = new Set(FIRST_FRAME_MODULES)

/** The banner of one built chunk: the compile hint for a first-frame module, nothing otherwise. */
export function firstFrameBanner(fileName: string): string {
  return firstFrameModules.has(fileName) ? COMPILE_HINT : ''
}

/** First-frame modules that a build did not emit starting with the hint. */
export function unhintedFirstFrameModules(
  bundle: Readonly<Record<string, { readonly type: string; readonly code?: string } | undefined>>,
): string[] {
  return FIRST_FRAME_MODULES.filter((fileName) => {
    const chunk = bundle[fileName]
    return chunk?.type !== 'chunk' || chunk.code?.startsWith(`${COMPILE_HINT}\n`) !== true
  })
}

function firstFrameCompileHints(): Plugin {
  return {
    name: 'first-frame-compile-hints',
    apply: 'build',
    outputOptions(options) {
      // The compile hint must follow minification, which discards ordinary banners.
      return { ...options, postBanner: (chunk) => firstFrameBanner(chunk.fileName) }
    },
    generateBundle: {
      order: 'post',
      handler(_options, bundle) {
        // A renamed or merged module would silently lose its hint: fail the build instead.
        const missing = unhintedFirstFrameModules(bundle)
        if (missing.length) {
          this.error(
            `first-frame-compile-hints: not emitted with the hint: ${missing.join(', ')}. ` +
              'Update FIRST_FRAME_MODULES in vite.config.ts.',
          )
        }
      },
    },
  }
}

// Keep Pretext behind the dynamic layout import. Shipping the small ESM subset avoids
// installing the complete upstream package or requiring an import map in the browser.
function pretextModule(): Plugin {
  return {
    name: 'pretext-module',
    apply: 'build',
    async buildStart() {
      const { outputFiles } = await build({
        stdin: {
          contents: `export { materializeRichInlineLineRange, prepareRichInline, walkRichInlineLineRanges }
            from '@chenglou/pretext/rich-inline'`,
          resolveDir: import.meta.dirname,
        },
        bundle: true,
        format: 'esm',
        target: 'esnext',
        minify: true,
        write: false,
        banner: { js: '/*! Pretext contributors · MIT · see licenses/PRETEXT-MIT.txt */' },
      })
      const [module] = outputFiles
      if (!module || outputFiles.length !== 1) this.error('Expected one Pretext module')
      this.emitFile({ type: 'asset', fileName: 'dom/pretext.js', source: module.contents })
    },
  }
}

export default defineConfig({
  // Worker assets must resolve beside the installed package, not at the host's /assets root.
  base: './',
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  worker: { format: 'es' },
  plugins: [firstFrameCompileHints(), pretextModule()],
  build: {
    target: 'esnext',
    outDir: fileURLToPath(new URL('./dist', import.meta.url)),
    emptyOutDir: true,
    sourcemap: true,
    minify: false,
    lib: {
      entry: {
        index: sourceEntry,
        vanilla: vanillaEntry,
        sdf: fileURLToPath(new URL('./src/sdf.ts', import.meta.url)),
        'three-sdf': fileURLToPath(new URL('./src/three-sdf.ts', import.meta.url)),
        slug: slugEntry,
        'slug-vanilla': slugVanillaEntry,
        mini: fileURLToPath(new URL('./src/mini.ts', import.meta.url)),
      },
      formats: ['es'],
    },
    rollupOptions: {
      external: (id) =>
        id === 'three' || id.startsWith('three/') || id.startsWith('@chenglou/pretext/'),
      output: {
        // Compact native ESM downloads, keeping debug names and the annotations a
        // consuming bundler needs to tree-shake unused exports. Source maps stay on.
        minify: { compress: true, mangle: { keepNames: true } },
        comments: { annotation: true, legal: true, jsdoc: false },
        paths: { '@chenglou/pretext/rich-inline': './pretext.js' },
        preserveModules: true,
        preserveModulesRoot: fileURLToPath(new URL('./src', import.meta.url)),
        entryFileNames: '[name].js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash][extname]',
      },
    },
  },
})
