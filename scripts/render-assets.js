import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const packageDir = (name) => dirname(fileURLToPath(import.meta.resolve(name)))
export const dist = join(import.meta.dirname, '../dist')
export const imports = {
  'ultra-text': './dist/index.js',
  'ultra-text/slug': './dist/slug.js',
  three: './three/three.module.js',
  'three/webgpu': './three/three.webgpu.js',
  'three/tsl': './three/three.tsl.js',
  '@chenglou/pretext/rich-inline': './pretext/rich-inline.js',
}
const files = new Map([
  ['render-pixels.js', join(import.meta.dirname, 'render-pixels.js')],
  ['fixture.js', join(import.meta.dirname, 'render-fixtures.js')],
  ['latin.ttf', join(import.meta.dirname, '../tests/fixtures/fonts/latin.ttf')],
])

// Only the published modules, test page and font are needed on a device.
export function renderAssets(build, three = packageDir('three')) {
  if (!existsSync(join(build, 'index.js')))
    throw Error(`Missing build in ${build}. Run pnpm build first.`)
  const sources = {
    dist: build,
    three,
    pretext: packageDir('@chenglou/pretext'),
  }
  return (name) => {
    const match = /^(dist|three|pretext)\/((?:[\w-]+\/)*[\w.-]+\.js)$/.exec(name)
    const path = match ? join(sources[match[1]], match[2]) : files.get(name)
    return path && existsSync(path) ? path : undefined
  }
}
