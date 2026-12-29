import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

// Compile the actual Markdown samples. Package self-references resolve through the built
// exports just as in a consumer project, without the source tree's skipLibCheck.
const root = resolve(import.meta.dirname, '..')
const skill = join(root, 'skills/ultra-text')
const read = (path) => readFileSync(path, 'utf8').replaceAll('\r\n', '\n')
const guide = read(join(skill, 'SKILL.md'))
const readme = read(join(root, 'README.md'))
const quickStart = readme.split('## Quick start\n')[1]?.split('\n## ')[0]

// Only fragments that run inside an existing scene get these declarations.
const scene = `
declare const scene: import('three/webgpu').Scene
declare const renderer: import('three/webgpu').WebGPURenderer
`
const samples = new Map()
function collect(name, markdown, context = '') {
  const blocks = [...markdown.matchAll(/^```ts\n([\s\S]*?)^```$/gm)]
  if (!blocks.length) throw new Error(`No TypeScript examples found in ${name}`)
  for (const block of blocks) {
    const line = markdown.slice(0, block.index).split('\n').length
    samples.set(`${name}-L${line}.ts`, block[1] + context)
  }
}

collect('quick-start', quickStart ?? '')
collect('baked-sdf', read(join(root, 'docs/baked-sdf.md')))
for (const heading of [
  'Fast counters',
  'Static text with `ultra-text/mini`',
  'Prepare static text before a scene opens',
  'Language support',
]) {
  const section = readme.split(`### ${heading}\n`)[1]?.split('\n## ')[0]
  collect(heading.replaceAll('/', '-'), section ?? '', scene)
}
collect('SKILL', guide, scene)
const references = join(skill, 'references')
for (const name of readdirSync(references).filter((file) => file.endsWith('.md'))) {
  if (!guide.includes(`](./references/${name})`))
    throw new Error(`Unlinked skill reference: ${name}`)
  // The TSX and Vue examples need a separate app with the matching framework starter.
  if (name === 'frameworks.md') continue
  const markdown = read(join(references, name))
  if (name === 'three-tsl.md') {
    const [setup, ...examples] = markdown.split('\n## ')
    collect('three-setup', setup)
    collect(name, examples.join('\n## '), scene + 'declare const source: HTMLElement\n')
  } else {
    collect(name, markdown)
  }
}

const reports = join(root, 'reports')
mkdirSync(reports, { recursive: true })
const dir = mkdtempSync(join(reports, 'examples-'))
try {
  for (const [file, code] of samples) writeFileSync(join(dir, file), code)
  const compilerOptions = {
    target: 'ES2023',
    module: 'ESNext',
    moduleResolution: 'Bundler',
    types: [],
    strict: true,
    noEmit: true,
    noUnusedLocals: true,
    verbatimModuleSyntax: true,
  }
  writeFileSync(join(dir, 'tsconfig.json'), JSON.stringify({ compilerOptions }))
  const tsc = fileURLToPath(
    new URL('bin/tsc', import.meta.resolve('@typescript/native/package.json')),
  )
  execFileSync(process.execPath, [tsc, '-p', dir], { stdio: 'inherit' })
  console.log(`Checked ${samples.size} TypeScript examples against the built package.`)
} finally {
  rmSync(dir, { recursive: true, force: true })
}
