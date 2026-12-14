/* global document */
import { REVISION, Texture, WebGPURenderer } from 'three/webgpu'
import { MSDFText, parseMSDFFont } from 'three-blocks/msdf-text'
import { DomText } from '../../dist/index.js'

const sample =
  'The last train crosses the river and the passengers watch the city lights appear beyond the hills '
const pitch = 24
const size = 16
const minimumSampleMs = 10

// The atlas is outside the timing. Both libraries use advances measured from the same local font.
function blocksFont(content, advance) {
  return parseMSDFFont({
    atlas: { width: 1, height: 1, size },
    glyphs: [...new Set(content)].map((character) => ({
      unicode: character.codePointAt(0),
      advance: advance / size,
      planeBounds: character === ' ' ? [0, 0, 0, 0] : [0, 0, advance / size, 1],
      atlasBounds: [0, 0, 1, 1],
    })),
  })
}

function domPositions(source, ranges) {
  const root = source.getBoundingClientRect()
  return ranges.map((range) => {
    const r = range.getBoundingClientRect()
    return [r.left - root.left, r.top - root.top]
  })
}

function contents(glyphs) {
  let text = ''
  let count = 0
  for (const char of sample.repeat(Math.ceil(glyphs / sample.replaceAll(' ', '').length))) {
    text += char
    if (char !== ' ' && ++count === glyphs) break
  }
  return text
}

async function compare(renderer, count) {
  const source = document.createElement('div')
  source.dataset.textBlock = ''
  source.style.cssText = `position:absolute;left:-20000px;top:0;margin:0;padding:0;font:${size}px/${pitch}px monospace;font-kerning:none;font-variant-ligatures:none;width:640px`
  const content = contents(count)
  source.textContent = content
  document.body.append(source)
  const ranges = []
  for (let index = 0; index < content.length; index++) {
    if (content[index] === ' ') continue
    const range = document.createRange()
    range.setStart(source.firstChild, index)
    range.setEnd(source.firstChild, index + 1)
    ranges.push(range)
  }
  const ctx = document.createElement('canvas').getContext('2d')
  ctx.font = size + 'px monospace'
  const advance = ctx.measureText('M'.repeat(64)).width / 64
  const widthAt = (step) => (55 + step / 8 + 0.06) * advance
  source.style.width = widthAt(0) + 'px'
  const texture = new Texture()
  const blocks = new MSDFText({
    font: blocksFont(content, advance),
    map: texture,
    text: content,
    fontSize: size,
    lineHeight: pitch,
  })
  const ultra = await DomText.create(renderer, source, {
    reflowable: true,
    observe: false,
    castShadow: false,
    includeRootBackground: false,
    atlasMode: 'cpu',
    cpuWorker: false,
    motion: { mode: 'none' },
  })
  try {
    const mesh = ultra.getObjectByName('ultra-text text')
    if (mesh?.geometry?.instanceCount !== count)
      throw new Error(
        `Ultra Text captured ${mesh?.geometry?.instanceCount ?? 0} of ${count} glyphs`,
      )
    const arms = [
      {
        name: 'ultra',
        resize: (width) => ultra.reflow(width),
        attribute: () => mesh.geometry.getAttribute('sdfRect'),
        count: () => mesh.geometry.instanceCount,
        yOrigin: () => ultra.height,
      },
      {
        name: 'blocks',
        resize(width) {
          blocks.maxWidth = width
          blocks.onBeforeRender()
        },
        attribute: () => blocks.geometry.getAttribute('msdfOrigin'),
        count: () => blocks.geometry.instanceCount,
        yOrigin: () => 0,
      },
    ]
    const widths = Array.from({ length: 128 }, (_, i) => widthAt(i < 64 ? i : 127 - i))
    const jumps = [widthAt(0), widthAt(128), widthAt(32), widthAt(192)]
    // Retain per-glyph atlas bearings measured in the initial layout to compare pen positions.
    const baseline = domPositions(source, ranges)
    const offsets = arms.map((arm) => {
      arm.resize(widthAt(0))
      if (arm.count() !== count)
        throw new Error(`${arm.name}: expected ${count} glyphs, found ${arm.count()}`)
      const attr = arm.attribute()
      return baseline.map(([x, y], id) => [attr.getX(id) - x, attr.getY(id) - arm.yOrigin() + y])
    })
    for (const width of new Set([...widths, ...jumps])) {
      source.style.width = width + 'px'
      const reference = domPositions(source, ranges)
      arms.forEach((arm, n) => {
        arm.resize(width)
        if (arm.count() !== count) throw new Error(arm.name + ': glyph count changed')
        const attr = arm.attribute(),
          y0 = arm.yOrigin()
        for (let id = 0; id < count; id++) {
          const [x, y] = reference[id]
          const [ox, oy] = offsets[n][id]
          if (
            Math.abs(attr.getX(id) - ox - x) > 0.25 ||
            Math.abs(attr.getY(id) - y0 - oy + y) > 0.25
          )
            throw new Error(`${arm.name} missed DOM glyph ${id} at width ${width.toFixed(2)}`)
        }
      })
    }
    const result = []
    for (const [pattern, sequence] of [
      ['drag', widths],
      ['jumps', jumps],
    ]) {
      const times = [[], []]
      const repeats = Math.ceil(128 / sequence.length)
      for (let round = 0; round < 12; round++) {
        for (const n of round % 2 ? [1, 0] : [0, 1]) {
          const arm = arms[n]
          const start = performance.now()
          let changes = 0
          let elapsed
          do {
            for (let r = 0; r < repeats; r++) for (const width of sequence) arm.resize(width)
            changes += repeats * sequence.length
            elapsed = performance.now() - start
          } while (elapsed < minimumSampleMs)
          if (round >= 4) times[n].push((1000 * elapsed) / changes)
        }
      }
      const median = (values) => {
        const sorted = [...values].sort((a, b) => a - b)
        const middle = sorted.length / 2
        return (sorted[middle - 1] + sorted[middle]) / 2
      }
      result.push({
        glyphs: count,
        pattern,
        ultraUs: median(times[0]),
        blocksUs: median(times[1]),
        samplesUs: times,
      })
    }
    return result
  } finally {
    ultra.dispose()
    blocks.dispose()
    texture.dispose()
    source.remove()
  }
}

async function run() {
  const renderer = new WebGPURenderer()
  const results = []
  for (const count of [1000, 10000]) results.push(...(await compare(renderer, count)))
  return { browser: navigator.userAgent, three: REVISION, rounds: 8, minimumSampleMs, results }
}

run()
  .then((result) => {
    document.querySelector('#results').textContent = JSON.stringify(result, null, 2)
    console.log('Responsive text ' + JSON.stringify(result))
  })
  .catch((error) => {
    document.querySelector('#results').textContent = error.stack || String(error)
    console.error('Responsive text ' + (error.stack || String(error)))
  })
  .finally(() => {
    globalThis.reflowBenchmarkDone = true
  })
