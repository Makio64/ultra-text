import { globSync, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { brotliCompressSync } from 'node:zlib'

import { build } from 'esbuild'

const pkg = JSON.parse(readFileSync('package.json', 'utf8'))
const peers = Object.keys(pkg.peerDependencies)
const checks = []
for (const { name, path, limit, import: subset, ignore = [], ...options } of pkg['size-limit']) {
  if (Object.keys(options).length || !/^\d+(\.\d+)? kB$/.test(limit)) {
    throw new Error(`Unsupported size configuration for ${name}`)
  }
  const sizeLimit = parseFloat(limit) * 1000
  const files = [path].flat().flatMap((pattern) => {
    const matches = globSync(pattern)
    if (!matches.length) throw new Error(`Missing build output: ${pattern}`)
    return matches
  })
  if (!files.length || (subset && files.length !== 1)) throw new Error(`Invalid paths for ${name}`)
  const config = {
    bundle: true,
    external: [...peers, ...ignore],
    minify: true,
    // The output path affects external import specifiers, even with writing disabled.
    outdir: resolve(tmpdir(), 'size-limit'),
    treeShaking: true,
    write: false,
  }
  if (subset) {
    const names = subset.replace(/[{}]/g, '').trim()
    const contents = `import ${subset} from ${JSON.stringify(resolve(files[0]))};console.log(${names})`
    config.stdin = { contents, resolveDir: process.cwd() }
  } else {
    config.entryPoints = files
  }
  const { outputFiles } = await build(config)
  // Retain the small-lib preset's Brotli deductions for empty bundles and named imports.
  const overhead = subset ? 30 : 16
  const size =
    outputFiles.reduce((sum, file) => sum + brotliCompressSync(file.contents).length, 0) - overhead
  checks.push({ name, passed: size <= sizeLimit, size, sizeLimit })
}
if (!checks.length) throw new Error('No size budgets configured')
if (process.argv.includes('--json')) console.log(JSON.stringify(checks, null, 2))
else console.table(checks)
if (checks.some(({ passed }) => !passed)) process.exitCode = 1
