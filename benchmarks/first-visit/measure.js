import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { brotliCompressSync } from 'node:zlib'
import pngjs from 'pngjs'
import { build } from 'vite'

const repo = fileURLToPath(new URL('../../', import.meta.url))
const args = process.argv.slice(2)
const dist = resolve(args.find((arg) => arg !== '--gpu') ?? join(repo, 'dist'))
const gpuChunks = args.includes('--gpu') ? {} : undefined
const font = join(repo, 'tests/fixtures/fonts/latin.ttf')
const baker = fileURLToPath(import.meta.resolve('msdf-bmfont-xml/cli.js'))

// W0 counts a minified entry plus each transitive static import, compressed per response.
async function staticCodeBytes(source, names, extraGpu) {
  const input = 'virtual:text-entry'
  const result = await build({
    configFile: false,
    logLevel: 'silent',
    define: { 'process.env.NODE_ENV': '"production"' },
    build: {
      target: 'es2022',
      write: false,
      minify: true,
      modulePreload: false,
      rollupOptions: { input, external: [/^three(\/|$)/] },
    },
    plugins: [
      {
        name: 'measure-text-entry',
        resolveId(id) {
          if (id === input) return '\0' + input
        },
        load(id) {
          if (id === '\0' + input)
            return `import { ${names} } from ${JSON.stringify(source)}\nconsole.log(${names})`
        },
      },
    ],
  })
  const chunks = new Map(
    result.output.filter((item) => item.type === 'chunk').map((item) => [item.fileName, item]),
  )
  const entry = [...chunks.values()].find((chunk) => chunk.isEntry)
  const visited = new Set()
  function visit(chunk, extra) {
    if (visited.has(chunk.fileName)) return 0
    visited.add(chunk.fileName)
    let bytes = brotliCompressSync(Buffer.from(chunk.code)).length
    if (extra) extra[chunk.fileName] = bytes
    for (const name of chunk.imports) if (chunks.has(name)) bytes += visit(chunks.get(name), extra)
    return bytes
  }
  const bytes = visit(entry)
  if (extraGpu) {
    // Standard monochrome GPU capture needs the encoder and upload code.
    // In 1.5.0 both were already in gpuAtlas.js in the static entry.
    const gpuModule = /[/\\]atlas[/\\]gpu(?:Atlas|Encode|Upload)\.js$/
    const gpu = [...chunks.values()].filter((chunk) =>
      Object.keys(chunk.modules).some((id) => gpuModule.test(id)),
    )
    if (!gpu.length) throw new Error('Cannot identify the GPU atlas modules in this build')
    for (const chunk of gpu) visit(chunk, extraGpu)
  }
  return bytes
}

const ultra = await staticCodeBytes(join(dist, 'index.js'), 'DomText', gpuChunks)
const blocks = await staticCodeBytes(
  fileURLToPath(import.meta.resolve('three-blocks/msdf-text')),
  'MSDFText, parseMSDFFont',
)
// Exact coverage of the ecosystem suite's seeded 1,000-visible-glyph paragraph.
const paragraphCharacters = ' ,.135679BCFGHIKMNPRSTWabcdefghijklmnopqrstuvwxyz'

function compare(scene, text, atlasEm, temp) {
  const charset = [...new Set(text)].sort()
  const codePoints = charset.map((char) => char.codePointAt(0))
  const woff2File = join(temp, 'subset.woff2')
  execFileSync('pyftsubset', [
    font,
    `--unicodes=${codePoints.map((point) => point.toString(16)).join(',')}`,
    '--no-ignore-missing-unicodes',
    '--flavor=woff2',
    `--output-file=${woff2File}`,
  ])
  const woff2 = readFileSync(woff2File).length

  writeFileSync(join(temp, 'charset.txt'), charset.join(''))
  execFileSync(
    process.execPath,
    [
      baker,
      '--filename',
      'subset',
      '--charset-file',
      'charset.txt',
      '--output-type',
      'json',
      '--field-type',
      'msdf',
      '--font-size',
      String(atlasEm),
      '--distance-range',
      String(atlasEm / 8),
      '--texture-padding',
      '2',
      '--texture-size',
      '1024,1024',
      '--smart-size',
      font,
    ],
    { cwd: temp, env: { ...process.env, NO_UPDATE_NOTIFIER: '1' } },
  )
  const metrics = JSON.parse(readFileSync(join(temp, 'latin.json'), 'utf8'))
  if (metrics.pages.length !== 1) throw new Error('Expected a single atlas page')
  const pngFile = join(temp, metrics.pages[0])
  const png = readFileSync(pngFile)
  const webpFile = join(temp, 'subset.webp')
  execFileSync('cwebp', ['-quiet', '-lossless', '-exact', '-z', '9', pngFile, '-o', webpFile])
  const webp = readFileSync(webpFile)
  const decoded = join(temp, 'roundtrip.png')
  execFileSync('dwebp', ['-quiet', webpFile, '-o', decoded])
  const original = pngjs.PNG.sync.read(png)
  const roundtrip = pngjs.PNG.sync.read(readFileSync(decoded))
  if (
    roundtrip.width !== original.width ||
    roundtrip.height !== original.height ||
    !original.data.equals(roundtrip.data)
  )
    throw new Error('MSDF image changed in transfer encoding')
  if (webp.length < png.length) metrics.pages[0] = 'subset.webp'
  const baked = new Set(metrics.chars.map(({ id }) => id))
  if (codePoints.some((point) => !baked.has(point)) || baked.size !== charset.length)
    throw new Error(`Different glyph coverage in ${scene}`)
  const metadata = brotliCompressSync(Buffer.from(JSON.stringify(metrics))).length
  const atlas = Math.min(png.length, webp.length) + metadata

  return {
    scene,
    atlasEm,
    codePoints: charset.length,
    woff2,
    msdfPng: png.length,
    msdfLosslessWebp: webp.length,
    msdfJsonBrotli: metadata,
    standalone: { ultra: ultra + woff2, blocks: blocks + atlas },
    existingPageFont: { ultra, blocks: blocks + atlas },
    allAssetsCached: { ultra: 0, blocks: 0 },
  }
}

const temp = mkdtempSync(join(tmpdir(), 'first-visit-text-'))
try {
  const ascii = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).join('')
  const russian =
    Array.from({ length: 64 }, (_, i) => String.fromCharCode(0x410 + i)).join('') + 'Ёё'
  const rows = []
  for (const atlasEm of [64, 32]) {
    rows.push(compare('Numeric counter', '0123456789', atlasEm, temp))
    rows.push(compare('1,000-glyph paragraph', paragraphCharacters, atlasEm, temp))
    rows.push(compare('Printable ASCII UI', ascii, atlasEm, temp))
    rows.push(compare('ASCII and Russian alphabet', ascii + russian, atlasEm, temp))
  }
  const result = { codeBrotli: { ultra, blocks }, bytes: rows }
  if (gpuChunks) {
    const code = ultra + Object.values(gpuChunks).reduce((sum, bytes) => sum + bytes, 0)
    result.ultraGpu = {
      extraCodeBrotli: gpuChunks,
      codeBrotli: code,
      standalone: Object.fromEntries(rows.map(({ scene, woff2 }) => [scene, code + woff2])),
    }
  }
  console.log(JSON.stringify(result, null, 2))
} finally {
  rmSync(temp, { recursive: true, force: true })
}
