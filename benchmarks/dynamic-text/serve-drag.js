import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const repo = resolve(here, '../..')
const ecosystemArg = process.argv[2] ?? process.env.ECOSYSTEM_BENCH_DIR
if (!ecosystemArg) {
  throw new Error('Pass the path to the ecosystem benchmark checkout (or set ECOSYSTEM_BENCH_DIR).')
}
const ecosystem = resolve(ecosystemArg)
const suite = join(ecosystem, 'benchmarks/vs-ecosystem')
const { defaultDepsDir, startServer } = await import(
  pathToFileURL(join(suite, 'lib/server.js')).href
)
const server = await startServer({
  depsDir: defaultDepsDir(),
  threeDir: join(repo, 'node_modules/three'),
  ultraDist: join(repo, 'dist'),
  outDir: here,
  fonts: {
    'NotoSans-Regular.ttf': join(ecosystem, 'e2e/fixtures/fonts/latin.ttf'),
    'NotoSans-Regular.msdf.json': join(suite, 'fixtures/NotoSans-Regular.msdf.json'),
    'NotoSans-Regular.msdf.png': join(suite, 'fixtures/NotoSans-Regular.msdf.png'),
  },
})
console.log(server.origin + '/out/drag-frames.html')
