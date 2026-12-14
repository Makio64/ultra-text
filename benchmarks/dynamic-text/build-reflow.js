import { mkdir, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'vite'

const entry = fileURLToPath(new URL('./reflow.js', import.meta.url))
const file = fileURLToPath(new URL('../../reports/dynamic-text/reflow.html', import.meta.url))
const bundles = await build({
  configFile: false,
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: {
    write: false,
    target: 'es2022',
    lib: { entry, formats: ['es'] },
    rolldownOptions: { output: { codeSplitting: false } },
  },
})
const script = bundles.flatMap((bundle) => bundle.output).find((chunk) => chunk.isEntry).code
await mkdir(dirname(file), { recursive: true })
await writeFile(
  file,
  `<!doctype html><meta charset="utf-8"><title>Responsive text benchmark</title><pre id="results">Running…</pre><script type="module">${script.replace(/<\/script/gi, '<\\/script')}</script>`,
)
console.log(file)
